"""将 ROS 采样与腕相机原始 JPEG 离线写入 LeRobot v3。"""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Event, Lock

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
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

from handumi.dataset.jpeg import RIGHT_WRIST, decode_jpeg_bgr
from handumi.dataset.umi_raw import iter_mjpeg_packets


@dataclass(frozen=True)
class _Episode:
    """工作线程产出的关节样本和 JPEG 暂存路径，供主线程按回合写入。"""

    states: list[np.ndarray]
    actions: list[np.ndarray]
    images: list[str]


def _features(image_shape: tuple[int, ...]) -> dict:
    """声明以弧度和 0～1 开度表示的八维状态、动作及 RGB 图像。"""
    vector = {"dtype": "float32", "shape": (len(JOINT_NAMES),), "names": JOINT_NAMES}
    return {
        "observation.state": dict(vector),
        "action": dict(vector),
        RIGHT_WRIST: {
            "dtype": "image",
            "shape": image_shape,
            "names": ["height", "width", "channels"],
        },
    }


def _episode_samples(
    path: Path, rows: list[dict], size: tuple[int, int],
) -> Iterator[tuple[np.ndarray, np.ndarray, bytes]]:
    """逐包核对时序和帧数，将当前状态和 JPEG 配对到下一拍关节指令及实测夹爪开度。"""
    previous_stamp = 0
    state = _robot_vector(rows[0]["state"])
    width, height = size
    with closing(iter_mjpeg_packets(path / "right_wrist.avi", size)) as packets:
        for index, (row, jpeg) in enumerate(zip(rows, packets, strict=True)):
            stamp = row["stamp_ns"]
            if (row["frame_index"] != index or stamp <= previous_stamp
                    or row["image_stamp_ns"] not in (stamp, previous_stamp)
                    or row["image_stamp_ns"] <= 0):
                raise ValueError(f"原始采样时间或序号异常：{path.name} 第 {index} 帧")
            previous_stamp = stamp
            decode_jpeg_bgr(jpeg, (height, width, 3), f"{path.name} 第 {index} 帧")
            if index + 1 < len(rows):
                next_row = rows[index + 1]
                next_state = _robot_vector(next_row["state"])
                action = _robot_vector(next_row["command"])
                action[-1] = next_state[-1]
                yield state, action, jpeg
                state = next_state


def _prepare_episode(
    path: Path, work: Path, size: tuple[int, int], advance: Callable[[int], None],
) -> _Episode:
    """为保留的 N−1 条样本暂存原始字节，末帧仅提供动作标签。"""
    advance(0)
    work.mkdir()
    rows = pq.read_table(path / "samples.parquet").to_pylist()
    states, actions, images = [], [], []
    with closing(_episode_samples(path, rows, size)) as samples:
        for index, (state, action, jpeg) in enumerate(samples):
            advance(0)
            frame = work / f"{index:06d}.jpg"
            frame.write_bytes(jpeg)
            states.append(state)
            actions.append(action)
            images.append(str(frame))
            advance(1)
    return _Episode(states, actions, images)


def _save_episode(dataset: LeRobotDataset, episode: _Episode, task: str) -> None:
    """将原始 JPEG 和同帧样本内嵌到 Parquet。"""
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
        RIGHT_WRIST: episode.images,
    })
    dataset.save_episode(episode_data=buffer)


def _convert_episodes(
    raw: RecordDataset, dataset: LeRobotDataset, workers: int, work: Path, progress: tqdm,
) -> None:
    """并行准备有限数量的回合，按原顺序写入并在中止时回收任务。"""
    assert raw.size is not None
    size = raw.size
    stopped, progress_lock = Event(), Lock()
    progress.set_postfix_str(f"并行 {workers}，已保存 0/{raw.saved_episodes}")

    def advance(count: int) -> None:
        """累加已准备的图像帧数，收到中止请求时退出工作线程。"""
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
                size, advance,
            )

        pending: deque[Future[_Episode]] = deque()
        try:
            pending.extend(submit(index) for index in range(workers))
            for index in range(raw.saved_episodes):
                episode = pending.popleft().result()
                _save_episode(dataset, episode, raw.task)
                rmtree(work / f"episode-{index:06d}")
                if index + workers < raw.saved_episodes:
                    pending.append(submit(index + workers))
                with progress_lock:
                    progress.set_postfix_str(f"并行 {workers}，已保存 {index + 1}/{raw.saved_episodes}")
        finally:
            stopped.set()
            for future in pending:
                future.cancel()


def convert(source: Path, output: Path, *, workers: int | None = None) -> None:
    """锁定原始录制，保留原始 JPEG 并在全部回合校验后原子发布。"""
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
        total_frames = raw.saved_frames - raw.saved_episodes
        dataset = LeRobotDataset.create(
            repo_id=raw.repo_id, root=stage, fps=FPS, features=_features((height, width, 3)),
            robot_type=ROBOT_TYPE, use_videos=False, video_backend="pyav",
        )
        with tqdm(total=total_frames, desc="转换", unit="帧", dynamic_ncols=True) as progress:
            try:
                _convert_episodes(raw, dataset, worker_count, work_dir, progress)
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
    """解析转换参数，省略输出路径时在输入目录同级创建带 lerobot_ 前缀的目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="已封口的 ROS 原始目录或含 raw/ 的推理录制会话")
    parser.add_argument("--output", type=Path, help="新建的 LeRobot 目录，默认为输入目录同级的 lerobot_<输入目录名>")
    parser.add_argument(
        "--workers", type=int, metavar="N",
        help="并行准备回合数（默认 2）",
    )
    args = parser.parse_args()
    from datasets.utils.tqdm import disable_progress_bars

    disable_progress_bars()
    cv2.setNumThreads(1)
    try:
        source = args.source.expanduser()
        if source.name in ("", ".."):
            source = source.resolve()
        output = args.output if args.output is not None else source.with_name(f"lerobot_{source.name}")
        # 推理会话的原始数据在 raw/ 中，输出仍以命令行传入的会话目录命名。
        raw_source = source
        if not (source / "meta/info.json").is_file() and (source / "raw/meta/info.json").is_file():
            raw_source = source / "raw"
        convert(raw_source, output, workers=args.workers)
    except BlockingIOError:
        parser.error("原始目录正在使用，请先退出 record")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error, av.error.FFmpegError) as exc:
        parser.error(f"转换失败：{exc}")
    print(f"LeRobot 数据集已保存到 {output}")


if __name__ == "__main__":
    main()
