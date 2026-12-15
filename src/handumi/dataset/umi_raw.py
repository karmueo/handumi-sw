"""Vive UMI 原始录制的媒体封装、逐段持久化和读取。"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import fields
from fractions import Fraction
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import BinaryIO, Self

import av
import pyarrow as pa
import pyarrow.parquet as pq

from handumi.calibration.umi import verify
from handumi.cameras.v4l2 import MjpegFrame
from handumi.tracking.base import ControllerPairSample

RAW_SCHEMA = "handumi_umi_raw_v1"
FPS = 30
MIN_CAPTURE_FPS = 29.5
# 使用相机周期而非写盘速度判断超长帧间隔。
MAX_FRAME_GAP_NS = round(2 * 1_000_000_000 / FPS)
_CAM = "observation.images.right_wrist"
# 离线转换重建桌面、TCP 和对齐时间，不将派生列写入原始 Tracker 表。
_TRACK_FIELDS = tuple(field.name for field in fields(ControllerPairSample) if field.name not in {
    "right_controller_pose", "left_tcp_pose", "right_tcp_pose",
    "workspace_from_device_pose", "aligned_time_ns", "clock_offset_ns",
})


def iter_mjpeg_packets(path: Path, size: tuple[int, int]) -> Iterator[bytes]:
    """按文件顺序拆出 30 FPS AVI 的 JPEG 原始字节，检查宽高（像素）。"""
    with av.open(str(path)) as container:
        if container.format.name != "avi" or len(container.streams.video) != 1:
            raise ValueError(f"原始媒体要求单路 MJPEG AVI：{path}")
        stream = container.streams.video[0]
        if stream.codec_context.name != "mjpeg" or stream.average_rate != FPS:
            raise ValueError(f"原始视频要求 {FPS} FPS MJPEG：{path}")
        if (stream.width, stream.height) != size:
            raise ValueError(f"原始视频与标定尺寸不符：{path}")
        for packet in container.demux(stream):
            if packet.size:
                yield bytes(packet)


class MjpegAvi:
    """把原始 JPEG 字节作为关键帧写入固定 30 FPS 的 AVI。"""

    def __init__(self, output: str | Path | BinaryIO, *, width: int, height: int) -> None:
        """保存目标和预期图像尺寸，第一帧到达后才打开容器。"""
        self._output = str(output) if isinstance(output, Path) else output
        self._size = (width, height)
        self._container = None
        self.count = 0

    def __enter__(self) -> Self:
        """返回封装器，调用方在退出上下文时封口。"""
        return self

    def __exit__(self, *exc: object) -> None:
        """关闭 AVI 并写入索引。"""
        if self._container is not None:
            self._container.close()

    def append(self, jpeg: bytes) -> None:
        """用首包建立解码流模板，随后逐包原样封装。"""
        import io

        if self._container is None:
            with av.open(io.BytesIO(jpeg), format="mjpeg", options={"framerate": str(FPS)}) as source:
                stream = source.streams.video[0]
                if (stream.width, stream.height) != self._size:
                    raise ValueError(f"实际 JPEG 尺寸与录制配置 {self._size} 不符")
                self._container = av.open(self._output, mode="w", format="avi")
                self._stream = self._container.add_stream_from_template(stream, opaque=True)
                self._stream.time_base = Fraction(1, FPS)
        packet = av.Packet(jpeg)
        packet.stream = self._stream
        packet.time_base = Fraction(1, FPS)
        packet.pts = packet.dts = self.count
        packet.duration = 1
        packet.is_keyframe = True
        self._container.mux(packet)
        self.count += 1


class _ParquetRows:
    """用有界行缓冲写 Parquet row group。"""

    def __init__(self, path: Path, *, schema: pa.Schema | None = None) -> None:
        """批量追加行，未指定列类型时从首批数据推断。"""
        self.schema = schema
        self.path = path
        self.rows: list[dict] = []
        self.writer: pq.ParquetWriter | None = None

    def __enter__(self) -> Self:
        """返回表写入器。"""
        return self

    def __exit__(self, *exc: object) -> None:
        """正常结束时刷盘，失败时也尝试封口已写的行。"""
        try:
            if exc[0] is None:
                self.flush()
        finally:
            if self.writer is not None:
                self.writer.close()

    def append(self, row: dict) -> None:
        """缓存一行，累计 128 行时写盘。"""
        self.rows.append(row)
        if len(self.rows) >= 128:
            self.flush()

    def flush(self) -> None:
        """把当前批次写入一个 Parquet row group。"""
        if not self.rows:
            return
        table = pa.Table.from_pylist(self.rows, schema=self.writer.schema if self.writer else self.schema)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, table.schema, compression="snappy")
        self.writer.write_table(table)
        self.rows.clear()


def write_json(path: Path, data: dict) -> None:
    """先写临时文件，再原子发布 JSON 清单。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_info(root: Path, *, migrate_legacy_time: bool = False) -> dict:
    """读取并校验原始录制快照；离线转换可在内存中迁移旧版驱动时间标定。"""
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("format") != RAW_SCHEMA or info.get("fps") != FPS:
        raise ValueError(f"{root} 不是 {FPS} FPS 的 Vive UMI 原始录制目录")
    meta = info["conversion_metadata"]
    try:
        snapshot = meta["umi_calibration"]
        if migrate_legacy_time and isinstance(snapshot, dict) and "time_v4l2" in snapshot:
            # 旧录制实际使用 time_v4l2，旧 time 可能是同机测得的 OpenCV 偏移。
            legacy = snapshot["time_v4l2"]
            if not isinstance(legacy, dict) or legacy.get("accepted") is not True:
                raise ValueError("旧版 time_v4l2 缺少已通过的验收记录")
            snapshot["time"] = legacy
            if legacy.get("capture_backend") is None:
                legacy["capture_backend"] = "v4l2"
        snapshot = verify(snapshot, require_time=True, check_estimator=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{root} 的原始录制快照无法确认时间标定：{error}") from error
    meta["umi_calibration"] = snapshot
    return info


def load_episodes(root: Path) -> list[dict]:
    """仅从已原子发布的清单枚举片段，并按原始录制次序排序。"""
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in (root / "meta/episodes").glob("*.json")]
    published = {row["episode_index"] for row in rows}
    for path in (root / ".partial").iterdir() if (root / ".partial").is_dir() else ():
        if path.name.isdecimal() and int(path.name) not in published:
            rows.append({"episode_index": int(path.name), "status": "abnormal",
                         "reason": "录制中断，原始片段未提交"})
    return sorted(rows, key=lambda row: row["episode_index"])


@contextmanager
def recording_lock(root: Path, *, recording: bool) -> Iterator[None]:
    """避免同时续录或转换同一目录，进程退出时内核自动解锁。"""
    mode = "a" if recording else "r"
    with (root / ".record.lock").open(mode) as lock:
        try:
            fcntl.flock(lock, (fcntl.LOCK_EX if recording else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"录制目录正在使用：{root}") from error
        yield


class RawEpisode:
    """由专用写盘线程保存一个原始片段，队列满时采集端立即得到失败。"""

    def __init__(self, root: Path, index: int, *, size: tuple[int, int], task: str) -> None:
        """启动写盘线程，同一队列保存相机和独立 Tracker 时间线。"""
        self.root, self.index, self.task = root, index, task
        self.directory = root / ".partial" / f"{index:06d}"
        self._size = size
        self._items: Queue[tuple[MjpegFrame | None, list[ControllerPairSample]]] = Queue(maxsize=30)
        self._sealed = Event()
        self.done = Event()
        self.error: Exception | None = None
        self.result: dict | None = None
        self._reason = ""
        self._discard = False
        self._thread = Thread(target=self._write, name="umi-raw-writer")
        self._thread.start()

    def put(self, frame: MjpegFrame | None, tracking: list[ControllerPairSample]) -> bool:
        """仅尝试入队一次。False 表示队列已满或写盘已结束。"""
        if not self.accepting:
            return False
        try:
            self._items.put_nowait((frame, tracking))
        except Full:
            return False
        return True

    @property
    def accepting(self) -> bool:
        """片段仍接收数据时返回 True。"""
        return not self._sealed.is_set() and not self.done.is_set()

    def seal(self, reason: str = "", *, discard: bool = False) -> None:
        """通知写盘线程处理完队列后发布清单，主动取消会移除本次暂存。"""
        if not self._sealed.is_set():
            self._reason, self._discard = reason, discard
            self._sealed.set()

    def wait(self) -> None:
        """等待已经封口的片段提交。"""
        self._thread.join()

    def _write(self) -> None:
        """封装原始帧，写入两个表，最后以清单发布片段。"""
        first = last = None
        camera_count = tracker_count = 0
        names = {"video": "right_wrist.avi", "camera": "camera.parquet", "tracker": "tracker.parquet"}
        try:
            self.directory.mkdir(parents=True, exist_ok=False)
            with ExitStack() as stack:
                video = stack.enter_context(MjpegAvi(self.directory / names["video"],
                                                      width=self._size[0], height=self._size[1]))
                camera = stack.enter_context(_ParquetRows(self.directory / names["camera"]))
                tracker = stack.enter_context(_ParquetRows(self.directory / names["tracker"]))
                while not self._sealed.is_set() or not self._items.empty():
                    try:
                        frame, tracking = self._items.get(timeout=0.05)
                    except Empty:
                        continue
                    for track in tracking:
                        row = {name: getattr(track, name) for name in _TRACK_FIELDS}
                        tracker.append({key: value.tolist() if hasattr(value, "tolist") else value
                                        for key, value in row.items()})
                        tracker_count += 1
                    if frame is None:
                        continue
                    first = frame.capture_time_ns if first is None else first
                    last = frame.capture_time_ns
                    video.append(frame.jpeg)
                    camera.append({"frame_index": camera_count, "driver_sequence": frame.sequence,
                                   "capture_time_ns": last, "received_time_ns": frame.received_time_ns,
                                   "jpeg_size": len(frame.jpeg)})
                    camera_count += 1
            if self._discard:
                for path in self.directory.iterdir():
                    path.unlink()
                self.directory.rmdir()
                return
            self._publish(names, camera_count, tracker_count, first, last)
        except Exception as error:
            self.error = error
            # 磁盘故障时可能连清单也写不了，保留暂存前缀供诊断。
            try:
                self._publish({}, camera_count, tracker_count, first, last)
            except OSError:
                pass
        finally:
            self.done.set()

    def _publish(self, names: dict, count: int, tracks: int, first: int | None, last: int | None) -> None:
        """移动已经封口的数据文件，并在最后发布片段状态。"""
        file = Path(f"chunk-{self.index // 1000:03d}/file-{self.index % 1000:03d}")
        paths = {"video": (Path("videos") / _CAM / file).with_suffix(".avi"),
                 "camera": (Path("data") / file).with_suffix(".parquet"),
                 "tracker": (Path("data/tracking") / file).with_suffix(".parquet")}
        duration = (last - first) / 1e9 if first is not None and last is not None else 0.0
        capture_fps = (count - 1) / duration if duration > 0 else 0.0
        reason = str(self.error) if self.error else self._reason
        reason = reason or ("相机帧数不足或缺少 Tracker 数据" if count < 2 or not tracks else "")
        if not reason and duration >= 1.0 and capture_fps < MIN_CAPTURE_FPS:
            reason = f"持续采集帧率偏低：{capture_fps:.2f} FPS"
        published = {}
        for key, name in names.items():
            source = self.directory / name
            if source.exists():
                target = self.root / paths[key]
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, target)
                published[key] = paths[key].as_posix()
        manifest = {"episode_index": self.index, "task": self.task, "length": count,
                    "tracker_count": tracks, "status": "abnormal" if reason else "complete",
                    "reason": reason, "first_capture_time_ns": first, "last_capture_time_ns": last,
                    "capture_fps": capture_fps, "files": published}
        write_json(self.root / "meta/episodes" / f"{self.index:06d}.json", manifest)
        self.result = manifest
        if names:
            self.directory.rmdir()


def frame_discontinuity(previous: MjpegFrame, current: MjpegFrame) -> str:
    """区分 V4L2 帧号跳变与帧号连续时的时间戳停顿，接受 32 位回绕。"""
    if (current.sequence - previous.sequence) % (1 << 32) != 1:
        return f"相机帧号缺口或重复：{previous.sequence} → {current.sequence}"
    if not 0 < current.capture_time_ns - previous.capture_time_ns <= MAX_FRAME_GAP_NS:
        return f"相机时间戳不连续：{previous.sequence} → {current.sequence}"
    return ""
