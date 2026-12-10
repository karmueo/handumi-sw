"""将 ROS 腕相机原始录制离线转换成 LeRobot v3 数据集。"""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from record_dataset import (
    FPS,
    JOINT_NAMES,
    ROBOT_TYPE,
    RecordDataset,
    _atomic_publish,
    _robot_vector,
)
from tqdm import tqdm

from handumi.scripts._record_encoding import (
    _decoded_video_frame_count,
    _recommended_encoder_threads,
    _select_video_encoder,
    _vive_rgb_encoder_config,
)
from handumi.scripts._umi_jetson import (
    _JetsonUmiEncoder,
    _finalize_jetson_video,
    _select_jetson,
)
from handumi.scripts._umi_offline_encoding import _PreparedUmiVideo, _UmiOfflineEncoder

WRIST_KEY = "observation.images.right_wrist"
type _Encoder = _JetsonUmiEncoder | Callable[[], _UmiOfflineEncoder]


@dataclass(frozen=True)
class _Episode:
    """工作线程产出的关节样本和已校验视频，供主线程按原回合顺序写入。"""

    states: list[np.ndarray]
    actions: list[np.ndarray]
    video: _PreparedUmiVideo


def _features(image_shape: tuple[int, ...]) -> dict:
    """声明以弧度和 0～1 开度表示的八维状态、动作及 RGB 视频。"""
    vector = {"dtype": "float32", "shape": (len(JOINT_NAMES),), "names": JOINT_NAMES}
    return {
        "observation.state": dict(vector),
        "action": dict(vector),
        WRIST_KEY: {
            "dtype": "video",
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
    }


def _episode_samples(path: Path, rows: list[dict]) -> Iterator[tuple[np.ndarray, np.ndarray, av.Packet]]:
    """逐包核对时序和帧数，将当前状态和 JPEG 配对到下一拍关节指令及实测夹爪开度。"""
    previous_stamp = 0
    state = _robot_vector(rows[0]["state"])
    with av.open(str(path / "right_wrist.avi")) as video:
        packets = (packet for packet in video.demux(video=0) if packet.size)
        for index, (row, packet) in enumerate(zip(rows, packets, strict=True)):
            stamp = row["stamp_ns"]
            if (row["frame_index"] != index or stamp <= previous_stamp
                    or row["image_stamp_ns"] not in (stamp, previous_stamp)
                    or row["image_stamp_ns"] <= 0):
                raise ValueError(f"原始采样时间或序号异常：{path.name} 第 {index} 帧")
            previous_stamp = stamp
            if index + 1 < len(rows):
                next_row = rows[index + 1]
                next_state = _robot_vector(next_row["state"])
                action = _robot_vector(next_row["command"])
                action[-1] = next_state[-1]
                yield state, action, packet
                state = next_state


def _prepare_jetson_video(
    path: Path, packets: Iterator[av.Packet], encoder: _JetsonUmiEncoder, frame_count: int,
    work: Path, advance: Callable[[int], None], frame_threads: int,
) -> _PreparedUmiVideo:
    """核对所有原始采样，硬编前 N−1 帧，与 convert-umi 共用成品校验和 RGB 统计。"""
    # 消费生成器以核对包数和时间戳并收集状态、动作，JPEG 由硬件直接从 AVI 读取。
    deque(packets, maxlen=0)
    output = work / "episode.mp4"
    encoder.transcode(path / "right_wrist.avi", output, frame_limit=frame_count, advance=advance)
    stats = _finalize_jetson_video(output, encoder.width, encoder.height, frame_count, frame_threads=frame_threads)
    return _PreparedUmiVideo(WRIST_KEY, output, stats)


def _prepare_pyav_video(
    path: Path, packets: Iterator[av.Packet], encoder: _UmiOfflineEncoder, frame_count: int,
    work: Path, advance: Callable[[int], None], size: tuple[int, int], frame_threads: int,
) -> _PreparedUmiVideo:
    """同步解码 JPEG、编码 MP4，并校验实际视频帧数后移交文件。"""
    width, height = size
    output = work / "episode.mp4"
    try:
        encoder.set_episode_length(frame_count)
        encoder.start_episode([WRIST_KEY], work)
        for index, packet in enumerate(packets):
            bgr = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (height, width, 3):
                raise ValueError(f"腕相机 JPEG 解码失败或尺寸不符：{path.name} 第 {index} 帧")
            encoder.feed_frame(WRIST_KEY, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            advance(1)
        video, stats = encoder.finish_episode()[WRIST_KEY]
        actual = _decoded_video_frame_count(video, frame_threads=frame_threads)
        if actual != frame_count:
            raise ValueError(f"视频帧数不符：{path.name} 实际 {actual} 帧，预期 {frame_count} 帧")
        video.rename(output)
    finally:
        encoder.close()
    return _PreparedUmiVideo(WRIST_KEY, output, stats)


def _prepare_episode(
    path: Path, work: Path, encoder: _Encoder, size: tuple[int, int],
    frame_threads: int, advance: Callable[[int], None],
) -> _Episode:
    """在回合私有目录准备样本与视频，无需访问共享的数据集写入器。"""
    advance(0)
    work.mkdir()
    rows = pq.read_table(path / "samples.parquet").to_pylist()
    frame_count = len(rows) - 1
    states, actions = [], []

    def packets() -> Iterator[av.Packet]:
        """收集与 JPEG 包对应的状态和下一拍动作，并响应转换中止。"""
        with closing(_episode_samples(path, rows)) as samples:
            for state, action, packet in samples:
                advance(0)
                states.append(state)
                actions.append(action)
                yield packet

    with closing(packets()) as source:
        if isinstance(encoder, _JetsonUmiEncoder):
            video = _prepare_jetson_video(path, source, encoder, frame_count, work, advance, frame_threads)
        else:
            video = _prepare_pyav_video(path, source, encoder(), frame_count, work, advance, size, frame_threads)
    return _Episode(states, actions, video)


def _save_episode(dataset: LeRobotDataset, episode: _Episode, task: str) -> None:
    """使用下一个数据集回合编号，提交已通过校验的视频与对齐样本。"""
    writer = dataset.writer
    buffer = writer._create_episode_buffer()
    count = len(episode.states)
    buffer.update({
        "size": count,
        "task": [task] * count,
        "timestamp": [index / FPS for index in range(count)],
        "frame_index": list(range(count)),
        "observation.state": episode.states,
        "action": episode.actions,
        WRIST_KEY: [None] * count,
    })
    writer._streaming_encoder = episode.video
    dataset.save_episode(episode_data=buffer)


def _convert_episodes(
    raw: RecordDataset, dataset: LeRobotDataset, encoder: _Encoder, workers: int, work: Path, progress: tqdm,
) -> None:
    """并行准备有限数量的回合，按原顺序写入并在中止时回收任务。"""
    assert raw.size is not None
    size = raw.size
    frame_threads = _recommended_encoder_threads(workers)
    stopped, progress_lock = Event(), Lock()
    progress.set_postfix_str(f"并行 {workers}，已保存 0/{raw.saved_episodes}")

    def advance(count: int) -> None:
        """累加已转码帧数，收到中止请求时退出工作线程。"""
        if stopped.is_set():
            raise CancelledError()
        if count:
            with progress_lock:
                progress.update(count)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="umi-convert") as pool:
        def submit(index: int) -> Future[_Episode]:
            """为原始回合分配独立的媒体暂存目录。"""
            return pool.submit(
                _prepare_episode, raw.output / "episodes" / f"{index:06d}", work / f"episode-{index:06d}",
                encoder, size, frame_threads, advance,
            )

        pending: deque[Future[_Episode]] = deque()
        try:
            pending.extend(submit(index) for index in range(workers))
            for index in range(raw.saved_episodes):
                episode = pending.popleft().result()
                _save_episode(dataset, episode, raw.task)
                if index + workers < raw.saved_episodes:
                    pending.append(submit(index + workers))
                with progress_lock:
                    progress.set_postfix_str(f"并行 {workers}，已保存 {index + 1}/{raw.saved_episodes}")
        finally:
            stopped.set()
            for future in pending:
                future.cancel()


def _create_encoder(
    policy: str, width: int, height: int, work: Path, workers: int,
) -> tuple[_Encoder, RGBEncoderConfig]:
    """按录制宽高（像素）探测 H.264 后端，限制每路软件编码的线程数。"""
    jetson = _select_jetson(policy, width, height, work, transcode_only=True)
    if jetson is not None:
        return jetson, jetson.config()
    selected = _select_video_encoder(
        policy=policy, requested_vcodec=None, width=width, height=height, fps=FPS,
        camera_count=workers, requested_threads=None, h264_only=True,
    )
    if selected.hardware:
        config = _vive_rgb_encoder_config(selected.vcodec)
    else:
        config = RGBEncoderConfig(vcodec="h264", preset="veryfast", g=15)
    print(f"视频后端：PyAV {selected.vcodec}（{'硬件' if selected.hardware else '软件'}编码）", flush=True)
    return partial(
        _UmiOfflineEncoder,
        fps=FPS, config=config, threads=selected.threads, width=width, height=height,
    ), config


def convert(source: Path, output: Path, *, encoder: str = "auto", workers: int | None = None) -> None:
    """锁定原始录制，按编码策略转换并在全部回合校验后原子发布。"""
    source = source.expanduser().resolve()
    output = output.expanduser().absolute()
    if workers is not None and workers < 1:
        raise ValueError("--workers 必须是正整数")
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("请指定原始目录外尚不存在的输出目录")
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with RecordDataset(source, info["repo_id"], info["task"], resume=True) as raw, TemporaryDirectory(
        prefix=f".{output.name}.convert-", dir=output.parent,
    ) as work:
        work_dir = Path(work)
        stage = work_dir / "dataset"
        assert raw.size is not None
        width, height = raw.size
        worker_count = min(2 if workers is None else workers, raw.saved_episodes)
        video_encoder, config = _create_encoder(encoder, width, height, work_dir, worker_count)
        # 通用 PyAV 硬件后端可能只提供一路会话，默认保持单路。
        if workers is None and config.vcodec != "h264":
            worker_count = 1
        total_frames = raw.saved_frames - raw.saved_episodes
        dataset = LeRobotDataset.create(
            repo_id=raw.repo_id, root=stage, fps=FPS, features=_features((height, width, 3)),
            robot_type=ROBOT_TYPE, streaming_encoding=True, video_backend="pyav", rgb_encoder=config,
        )
        with tqdm(total=total_frames, desc="转换", unit="帧", dynamic_ncols=True) as progress:
            try:
                _convert_episodes(raw, dataset, video_encoder, worker_count, work_dir, progress)
                progress.set_postfix_str("发布数据集")
            finally:
                dataset.finalize()
            summary = json.loads((stage / "meta/info.json").read_text(encoding="utf-8"))
            if summary["total_episodes"] != raw.saved_episodes or summary["total_frames"] != total_frames:
                raise ValueError("转换结果的回合数或帧数不一致")
            _atomic_publish(stage, output)
            progress.set_description_str("转换完成", refresh=False)
            progress.set_postfix_str("", refresh=False)


def main() -> None:
    """解析转换参数，省略输出路径时在原始目录同级创建带 lerobot_ 前缀的目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="已退出录制的 ROS 原始目录")
    parser.add_argument("--output", type=Path, help="新建的 LeRobot 目录，默认为原始目录同级的 lerobot_<原始目录名>")
    parser.add_argument(
        "--encoder", choices=("auto", "cpu", "gpu"), default="auto",
        help="auto 优先硬件编码，cpu 使用软件编码，gpu 要求硬件编码（默认：auto）",
    )
    parser.add_argument(
        "--workers", type=int, metavar="N",
        help="并行处理的回合数（默认 2，PyAV 硬件编码默认 1）",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        output = args.output
        if output is None:
            source = args.source.expanduser()
            if source.name in ("", ".."):
                source = source.resolve()
            output = source.with_name(f"lerobot_{source.name}")
        convert(args.source, output, encoder=args.encoder, workers=args.workers)
    except BlockingIOError:
        parser.error("原始目录正在使用，请先退出 record")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, av.error.FFmpegError) as exc:
        parser.error(f"转换失败：{exc}")
    print(f"LeRobot 数据集已保存到 {output}")


if __name__ == "__main__":
    main()
