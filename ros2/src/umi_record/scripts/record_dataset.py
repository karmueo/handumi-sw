"""原子发布腕相机与机器人采样，以及可选的独立固定相机视频和时间表。"""

from __future__ import annotations

import ctypes
import fcntl
import io
import json
import math
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from handumi.dataset.jpeg import decode_jpeg_bgr
from handumi.dataset.ros2_actions import COMMAND_SEMANTICS, LEGACY_COMMAND_SEMANTICS
from handumi.dataset.umi_raw import FPS, MjpegAvi, _ParquetRows, iter_mjpeg_packets, write_json

RAW_FORMAT = "handumi_ros2_raw_v1"
ROBOT_TYPE = "rm75b"
TCP_QUATERNION_ATOL = 1e-7  # 允许单位四元数经过浮点序列化后的范数误差。
JOINT_NAMES = [f"joint{index}.pos" for index in range(1, 8)] + [
    "right_gripper.normalized"
]


# 首个行组可能整列缺失 TCP，显式指定类型以允许后续恢复写入。
SAMPLE_SCHEMA = pa.schema([
    ("frame_index", pa.int64()), ("stamp_ns", pa.int64()), ("image_stamp_ns", pa.int64()),
    ("state", pa.list_(pa.float64())), ("command", pa.list_(pa.float64())),
    ("command_source", pa.string()),
    ("actual_tcp", pa.list_(pa.float64())), ("target_tcp", pa.list_(pa.float64())),
])

WORKSPACE_SCHEMA = pa.schema([("frame_index", pa.int64()), ("stamp_ns", pa.int64())])


def _jpeg_size(jpeg: bytes, camera: str) -> tuple[int, int]:
    """校验 JPEG 边界及图像头，返回像素宽高，避免在线解码和重新压缩。"""
    if not jpeg.startswith(b"\xff\xd8") or b"\xff\xd9" not in jpeg:
        raise ValueError(f"{camera} JPEG 不完整")
    with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as image:
        return image.size


def _tcp_pose(values: object) -> list[float] | None:
    """校验基座系米制 xyz 和四元数 xyzw，缺失或四元数非单位时返回空值。"""
    if values is None:
        return None
    if (not isinstance(values, list) or len(values) != 7
            or any(type(value) not in (int, float) for value in values)):
        raise TypeError("TCP 位姿须为七个数值")
    if not np.isfinite(values).all():
        raise ValueError("TCP 位姿包含非有限数值")
    if abs(math.hypot(*values[3:]) - 1) > TCP_QUATERNION_ATOL:
        return None
    return values


def _robot_vector(values: object) -> np.ndarray:
    """校验七个有限弧度值及归一化夹爪开度。"""
    if not isinstance(values, list) or len(values) != len(JOINT_NAMES):
        raise TypeError("关节和夹爪样本须为八个数值")
    if any(type(value) not in (int, float) for value in values):
        raise TypeError("关节和夹爪样本须为数值")
    vector = np.asarray(values, dtype=np.float32)
    if not np.isfinite(vector).all() or not 0.0 <= vector[-1] <= 1.0:
        raise ValueError("样本包含非有限数值或开度超出 0～1")
    return vector


def _atomic_publish(stage: Path, output: Path) -> None:
    """原子发布同一文件系统的完整目录，拒绝覆盖已有路径。"""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    at_fdcwd = -100
    flags = 1  # RENAME_NOREPLACE，避免覆盖并发创建的目录。
    if rename(at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(output), flags) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(stage), None, str(output))


class RecordDataset:
    """独占数据集的写会话，保存失败时保留上一次已发布的版本。"""

    def __init__(self, output: Path, repo_id: str, task: str, *, resume: bool = False) -> None:
        """检查输出路径与追加参数，并取得输出目录旁的进程写锁。"""
        if not repo_id.strip() or not task.strip():
            raise ValueError("repo-id 与 task 均须填写")
        if not output.name:
            raise ValueError("请指定数据集目录")
        self.output = output.expanduser().absolute()
        self.repo_id = repo_id
        self.task = task
        self.saved_episodes = 0
        self.saved_frames = 0
        self.size: tuple[int, int] | None = None
        self.workspace_size: tuple[int, int] | None = None
        self.workspace_indices: set[int] = set()
        # 兼容性标记和任务文本随数据集发布，用于校验下次追加。
        self._metadata = {
            "repo_id": self.repo_id,
            "task": self.task,
            "format": RAW_FORMAT,
            "fps": FPS,
            "robot_type": ROBOT_TYPE,
            "names": JOINT_NAMES,
            "command_semantics": COMMAND_SEMANTICS,
        }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.output.with_name(f".{self.output.name}.lock")
        self._lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.output.is_symlink():
                raise ValueError("数据集输出目录不能是符号链接")
            if resume:
                self._load_existing()
            elif self.output.exists():
                raise FileExistsError(f"输出已存在，请使用 --resume 或新路径：{self.output}")
        except BaseException:
            os.close(self._lock_fd)
            raise

    def __enter__(self) -> Self:
        """在数据集写入期间持续持有目录写锁。"""
        return self

    def __exit__(self, *exc: object) -> None:
        """关闭锁文件描述符。"""
        os.close(self._lock_fd)

    def episode(self, *, workspace: bool = False) -> RecordEpisode:
        """创建仅在成功保存后可见的回合，开录时锁定是否要求固定相机。"""
        return RecordEpisode(self, workspace=workspace)

    def _load_existing(self) -> None:
        """核对原始格式、分辨率和已发布回合，拒绝与 LeRobot 目录混写。"""
        info = json.loads((self.output / "meta/info.json").read_text(encoding="utf-8"))
        if info.get("format") != RAW_FORMAT:
            raise ValueError("仅支持续录 ROS 原始 MJPEG 目录，旧 LeRobot 数据请保留并另选新目录")
        size = info.pop("resolution")
        if info.get("command_semantics") == LEGACY_COMMAND_SEMANTICS:
            self._metadata["command_semantics"] = LEGACY_COMMAND_SEMANTICS
        if info != self._metadata or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
            raise ValueError("原始录制配置、repo-id 或 task 不匹配")
        self.size = tuple(size)
        for index, path in enumerate(sorted((self.output / "episodes").iterdir())):
            if path.name != f"{index:06d}" or path.is_symlink():
                raise ValueError("原始回合目录编号异常")
            self.saved_frames += verify_episode(path, self.size)
            workspace_size = verify_workspace(path, self.workspace_size)
            if workspace_size is not None:
                self.workspace_size = workspace_size
                self.workspace_indices.add(index)
            self.saved_episodes += 1
        if not self.saved_episodes:
            raise ValueError("没有已保存的原始回合")

    def publish(
        self, stage: Path, size: tuple[int, int], count: int, workspace_size: tuple[int, int] | None = None,
    ) -> None:
        """首次提交同时发布配置，之后只新增独立回合目录。"""
        if self.saved_episodes == 0:
            write_json(stage / "meta/info.json", {**self._metadata, "resolution": size})
            _atomic_publish(stage, self.output)
        else:
            if self._metadata["command_semantics"] == LEGACY_COMMAND_SEMANTICS:
                # 新语义兼容旧回合；先更新清单，避免中断后空指令被旧版读取器误用。
                updated = {**self._metadata, "command_semantics": COMMAND_SEMANTICS}
                write_json(self.output / "meta/info.json", {**updated, "resolution": size})
                self._metadata = updated
            _atomic_publish(stage / "episodes" / f"{self.saved_episodes:06d}",
                            self.output / "episodes" / f"{self.saved_episodes:06d}")
        self.size = size
        if workspace_size is not None:
            self.workspace_size = workspace_size
            self.workspace_indices.add(self.saved_episodes)
        self.saved_episodes += 1
        self.saved_frames += count


def verify_episode(path: Path, size: tuple[int, int]) -> int:
    """只读 AVI 索引和 Parquet 元数据，检查尺寸、帧数和行数。"""
    rows = pq.read_metadata(path / "samples.parquet").num_rows
    with av.open(str(path / "right_wrist.avi")) as video:
        stream = video.streams.video[0]
        if (rows < 2 or stream.frames != rows or stream.codec_context.name != "mjpeg"
                or (stream.width, stream.height) != size or stream.average_rate != FPS):
            raise ValueError(f"腕相机视频与采样表不匹配：{path.name}")
    return rows


def verify_workspace(path: Path, expected: tuple[int, int] | None) -> tuple[int, int] | None:
    """校验可选固定视角的独立时间轴及 AVI，返回像素宽高，单路回合返回空值。"""
    video = path / "workspace.avi"
    sidecar = path / "workspace.parquet"
    if not video.exists() and not sidecar.exists():
        return None
    if not video.is_file() or not sidecar.is_file():
        raise ValueError(f"固定相机视频与时间表不完整：{path.name}")
    table = pq.read_table(sidecar)
    if not table.schema.equals(WORKSPACE_SCHEMA) or not len(table) or any(c.null_count for c in table.columns):
        raise ValueError(f"固定相机时间表结构异常：{path.name}")
    stamps = table["stamp_ns"].to_numpy()
    if (not np.array_equal(table["frame_index"], np.arange(len(stamps)))
            or stamps[0] <= 0 or not np.all(stamps[1:] > stamps[:-1])):
        raise ValueError(f"固定相机帧号或时间戳异常：{path.name}")
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        size = (stream.width, stream.height)
        if (stream.frames != len(stamps) or stream.codec_context.name != "mjpeg"
                or stream.average_rate != FPS or min(size) <= 0 or (expected and size != expected)):
            raise ValueError(f"固定相机视频帧数、格式或分辨率不匹配：{path.name}")
    return size


class _WorkspaceValidator:
    """限量并行校验固定相机 JPEG，繁忙时只记帧号，封口后从 AVI 补验。"""

    def __init__(self, files: ExitStack, size: tuple[int, int]) -> None:
        """按像素宽高确定解码尺寸，线程池随回合文件一起关闭。"""
        self.shape = (size[1], size[0], 3)
        self.pool = files.enter_context(ThreadPoolExecutor(max_workers=2))
        self.pending: deque[Future[None]] = deque()
        self.deferred: set[int] = set()

    def _check(self, index: int, jpeg: bytes) -> None:
        """使用转换端相同的解码规则，避免任务结果持有整张解码图。"""
        decode_jpeg_bgr(jpeg, self.shape, f"固定相机第 {index} 帧")

    def submit(self, index: int, jpeg: bytes) -> None:
        """仅回收已完成的任务，不让解码阻塞两路视频写入。"""
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        # 两个解码线程各预留一帧，限制后台持有的压缩图像数量。
        if len(self.pending) >= 4:
            self.deferred.add(index)
        else:
            self.pending.append(self.pool.submit(self._check, index, jpeg))

    def finish(self, path: Path) -> None:
        """文件和线程池关闭后检查所有结果，任何坏帧或缺帧均阻止发布。"""
        for future in self.pending:
            future.result()
        if not self.deferred:
            return
        height, width, _ = self.shape
        for index, jpeg in enumerate(iter_mjpeg_packets(path, (width, height))):
            if index in self.deferred:
                self._check(index, jpeg)
                self.deferred.remove(index)
        if self.deferred:
            raise ValueError("固定相机视频缺少待校验帧")


class RecordEpisode:
    """逐包保存相机 JPEG 和同拍机器人数据，取消时丢弃临时目录。"""

    def __init__(self, session: RecordDataset, *, workspace: bool = False) -> None:
        """在目标目录旁暂存当前回合，避免跨文件系统移动。"""
        self.session = session
        self.work = TemporaryDirectory(prefix=f".{session.output.name}.episode-", dir=session.output.parent)
        self.stage = Path(self.work.name) / "dataset"
        self.path = self.stage / "episodes" / f"{session.saved_episodes:06d}"
        self.path.mkdir(parents=True)
        self.files = ExitStack()
        self.rows = self.files.enter_context(_ParquetRows(self.path / "samples.parquet", schema=SAMPLE_SCHEMA))
        self.video: MjpegAvi | None = None
        self.workspace_rows = self.files.enter_context(
            _ParquetRows(self.path / "workspace.parquet", schema=WORKSPACE_SCHEMA)
        ) if workspace else None
        self.workspace_video: MjpegAvi | None = None
        self.workspace_validator: _WorkspaceValidator | None = None
        self.workspace_size = session.workspace_size
        self.workspace_stamp = 0
        self.size = session.size
        self.last_stamp = 0
        self.closed = False

    def add_workspace(self, stamp_ns: int, jpeg: bytes) -> None:
        """按固定相机自身的 ROS 纳秒时间戳写入原始帧，不补帧或关联腕相机。"""
        if self.closed or self.workspace_rows is None:
            raise RuntimeError("当前回合未启用固定相机或已结束")
        if type(stamp_ns) is not int or stamp_ns <= self.workspace_stamp:
            raise ValueError("固定相机时间戳必须为递增的正整数纳秒")
        size = _jpeg_size(jpeg, "固定相机")
        if self.workspace_size is not None and size != self.workspace_size:
            raise ValueError("固定相机分辨率变化，请使用新目录")
        if self.workspace_video is None:
            self.workspace_size = size
            self.workspace_video = self.files.enter_context(
                MjpegAvi(self.path / "workspace.avi", width=size[0], height=size[1])
            )
            self.workspace_validator = _WorkspaceValidator(self.files, size)
        assert self.workspace_validator is not None
        self.workspace_validator.submit(self.workspace_video.count, jpeg)
        self.workspace_rows.append({"frame_index": self.workspace_video.count, "stamp_ns": stamp_ns})
        self.workspace_video.append(jpeg)
        self.workspace_stamp = stamp_ns

    def add(
        self, stamp_ns: int, state: object, command: object, jpeg: bytes, *,
        image_stamp_ns: int | None = None, actual_tcp: object = None, target_tcp: object = None,
    ) -> None:
        """保存 JPEG、纳秒时间戳和基座系 TCP（米制 xyz、xyzw），回位时指令与目标为空。"""
        if self.closed:
            raise RuntimeError("回合已结束")
        if image_stamp_ns is None:
            image_stamp_ns = stamp_ns
        if (type(stamp_ns) is not int or stamp_ns <= self.last_stamp or type(image_stamp_ns) is not int
                or image_stamp_ns <= 0 or image_stamp_ns not in (stamp_ns, self.last_stamp)):
            raise ValueError("相机采样或图像来源时间戳无效")
        size = _jpeg_size(jpeg, "腕部相机")
        if self.size is not None and size != self.size:
            raise ValueError("腕部相机分辨率与已有数据不同")
        self.size = size
        if self.video is None:
            self.video = self.files.enter_context(MjpegAvi(
                self.path / "right_wrist.avi", width=self.size[0], height=self.size[1],
            ))
        self.rows.append({
            "frame_index": self.video.count, "stamp_ns": stamp_ns, "image_stamp_ns": image_stamp_ns,
            "state": _robot_vector(state).tolist(),
            "command": None if command is None else _robot_vector(command).tolist(),
            "command_source": "return" if command is None else "published",
            "actual_tcp": _tcp_pose(actual_tcp),
            "target_tcp": None if command is None else _tcp_pose(target_tcp),
        })
        self.video.append(jpeg)
        self.last_stamp = stamp_ns

    def finish(self) -> None:
        """关闭回合文件，校验后一次性发布，保留末帧用于离线动作对齐。"""
        try:
            if self.closed or self.video is None or self.video.count < 2 or self.size is None:
                raise ValueError("回合至少需要两个对齐的相机采样点")
            self.files.close()
            count = verify_episode(self.path, self.size)
            if count != self.video.count:
                raise ValueError("封口帧数与写入数不同")
            workspace_size = verify_workspace(self.path, self.workspace_size)
            if self.workspace_rows is not None and workspace_size is None:
                raise ValueError("双路回合没有固定相机帧")
            if self.workspace_validator is not None:
                self.workspace_validator.finish(self.path / "workspace.avi")
            self.session.publish(self.stage, self.size, count, workspace_size)
        finally:
            self.close()

    def close(self) -> None:
        """取消时只清理未发布的暂存文件，允许重复调用。"""
        if not self.closed:
            self.closed = True
            try:
                self.files.close()
            finally:
                self.work.cleanup()
