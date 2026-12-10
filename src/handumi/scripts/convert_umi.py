"""对齐 Vive UMI 原始录制，计算 ArUco 开度并保存原始 JPEG。"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import TYPE_CHECKING

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from handumi.calibration.umi import estimator, pose7, v4l2_timing
from handumi.dataset.jpeg import RIGHT_WRIST, decode_jpeg_bgr
from handumi.dataset.lerobot_compat import preserve_dataset_info
from handumi.dataset.raw import scalar_feature
from handumi.dataset.umi_raw import (
    FPS,
    MAX_FRAME_GAP_NS,
    iter_mjpeg_packets,
    load_episodes,
    load_info,
    recording_lock,
    write_json,
)
from handumi.grippers.base import GripperObservation
from handumi.scripts.umi_capture import _assemble_frame_fields, features, make_umi_tracker
from handumi.tracking.base import ControllerPairSample

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

_DEFAULT_WORKERS = 2
_INTERPOLATED = "observation.gripper.right.interpolated"


def interpolate_openings(
    times_ns: Sequence[int], values: Sequence[float | None], max_gap_ms: int,
) -> tuple[list[float], list[bool]]:
    """按实测前后帧的单调时间线性补齐开度，首尾和超限缺口拒收。"""
    if len(times_ns) != len(values) or not len(times_ns) or max_gap_ms < 0:
        raise ValueError("开度样本数或最大插值间隔无效")
    if any(a >= b for a, b in zip(times_ns, times_ns[1:])):
        raise ValueError("开度时间戳必须严格递增")
    result, filled = list(values), [False] * len(values)
    measured = [i for i, value in enumerate(values) if value is not None]
    if not measured:
        raise ValueError(f"ArUco 无有效开度，帧 0–{len(values) - 1}")
    if measured[0] or measured[-1] != len(values) - 1:
        invalid = []
        if measured[0]:
            invalid.append(f"0–{measured[0] - 1}")
        if measured[-1] != len(values) - 1:
            invalid.append(f"{measured[-1] + 1}–{len(values) - 1}")
        raise ValueError(f"ArUco 缺少首尾实测括点，帧 {', '.join(invalid)}")
    for left, right in zip(measured, measured[1:]):
        if right == left + 1:
            continue
        duration = times_ns[right] - times_ns[left]
        if duration > max_gap_ms * 1_000_000:
            raise ValueError(f"ArUco 插值超过 {max_gap_ms} ms，帧 {left + 1}–{right - 1}")
        for frame in range(left + 1, right):
            fraction = (times_ns[frame] - times_ns[left]) / duration
            result[frame] = float(values[left]) * (1 - fraction) + float(values[right]) * fraction
            filled[frame] = True
    return [float(value) for value in result], filled


def _episode_path(root: Path, episode: dict, key: str) -> Path:
    """仅允许访问原始录制目录内的媒体与数据表。"""
    path = (root / episode["files"][key]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"片段 {key} 路径超出原始目录")
    return path


def _align_episode(root: Path, episode: dict, meta: dict) -> tuple:
    """校验相机与 Vive 数据表，按标定的 V4L2 时间偏移对齐桌面位姿。"""
    snapshot = meta["umi_calibration"]
    offset, _ = v4l2_timing(snapshot)
    camera = pq.read_table(_episode_path(root, episode, "camera")).to_pylist()
    rows = pq.read_table(_episode_path(root, episode, "tracker")).to_pylist()
    video = _episode_path(root, episode, "video")
    if len(camera) != episode["length"] or len(camera) < 2 or len(rows) != episode["tracker_count"]:
        raise ValueError("原始片段行数与清单不符")
    times = [row["capture_time_ns"] for row in camera]
    for i, row in enumerate(camera):
        if row["frame_index"] != i:
            raise ValueError(f"原始帧索引不连续，帧 {i}")
        if i and (
            (row["driver_sequence"] - camera[i - 1]["driver_sequence"]) % (1 << 32) != 1
            or not 0 < times[i] - times[i - 1] <= MAX_FRAME_GAP_NS
        ):
            raise ValueError(f"原始相机序号或时间戳不连续，帧 {i}")
    tracker_times = [row["pc_monotonic_ns"] for row in rows]
    if any(a >= b for a, b in zip(tracker_times, tracker_times[1:])):
        raise ValueError("原始 Vive 时间戳不连续")
    tracker = make_umi_tracker(snapshot)
    if "umi_table_session" in meta:
        tracker.set_workspace_from_device_pose(pose7(meta["umi_table_session"]["table_from_device"]))
    # libsurvive 加载 desk.frame 后输出的设备位姿已经在桌面参考系中。
    empty = ControllerPairSample.empty("vive")
    raw_tracking = [replace(empty, **{
        key: np.asarray(value, dtype=np.float32) if isinstance(value, list) else value
        for key, value in row.items()
    }) for row in rows]
    aligned = []
    for i, stamp in enumerate(times):
        wanted = stamp + offset
        right = max(1, bisect_left(tracker_times, wanted))
        if right < len(raw_tracking):
            sample = tracker.interpolate_between(raw_tracking[right - 1], raw_tracking[right], wanted)
            if sample.right_tracked:
                aligned.append(sample)
                continue
        raise ValueError(f"Vive 缺少有效的时间插值括点，帧 {i}")
    return video, camera, aligned


@dataclass
class _Episode:
    """工作线程交付的相机表、对齐位姿、开度及已校验的 JPEG 暂存路径。"""

    camera: list[dict]
    tracking: list[ControllerPairSample]
    openings: list[float]
    filled: list[bool]
    images: list[str]


def _prepare_episode(
    root: Path, episode: dict, meta: dict, max_gap_ms: int,
    staging: Path, advance: Callable[[], None],
) -> _Episode:
    """用原帧检测开度并逐帧暂存原始字节，写盘失败时中止转换。"""
    video, camera, aligned = _align_episode(root, episode, meta)
    snapshot = meta["umi_calibration"]
    detector = estimator(snapshot)
    width, height = snapshot["resolution"]
    measured = []
    images = []
    with closing(iter_mjpeg_packets(video, (width, height))) as packets:
        for index, jpeg in enumerate(packets):
            if index >= len(camera):
                raise ValueError(f"原始视频帧数超过相机表，帧 {index}")
            image = decode_jpeg_bgr(jpeg, (height, width, 3), f"{video} 第 {index} 帧")
            estimate = detector.estimate(image)
            measured.append(estimate.openness if estimate is not None else None)
            path = staging / f"{index:06d}.jpg"
            try:
                path.write_bytes(jpeg)
            except OSError as error:
                raise RuntimeError(f"暂存 JPEG 失败：{error}") from error
            images.append(str(path))
            advance()
    if len(measured) != len(camera):
        raise ValueError("原始视频帧数与相机表不符")
    openings, filled = interpolate_openings([row["capture_time_ns"] for row in camera], measured, max_gap_ms)
    return _Episode(camera, aligned, openings, filled, images)


def _create_dataset(root: Path, info: dict) -> LeRobotDataset:
    """仅在首个有效回合就绪后创建带内嵌图像列的数据集。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    meta = info["conversion_metadata"]
    schema = features(meta["umi_calibration"])
    schema[_INTERPOLATED] = scalar_feature("int64")
    schema[_INTERPOLATED]["shape"] = tuple(schema[_INTERPOLATED]["shape"])
    schema[RIGHT_WRIST]["dtype"] = "image"
    dataset = LeRobotDataset.create(
        repo_id=info["repo_id"], root=root, fps=FPS, robot_type="handumi_raw",
        features=schema, use_videos=False, video_backend="pyav",
    )
    preserve_dataset_info(dataset, {"handumi": meta})
    return dataset


def _conversion_frame(row: dict, tracking: ControllerPairSample, opening: float,
                      sequence: int, filled: bool, task: str) -> dict:
    """装配离线对齐后的非视频观测及开度插值标记。"""
    target = tracking.aligned_time_ns
    grip = GripperObservation(opening, True, target, sequence)
    frame = _assemble_frame_fields(
        row["capture_time_ns"], sequence, tracking, grip, target, row["received_time_ns"], task,
    )
    frame[_INTERPOLATED] = np.array([filled], dtype=np.int64)
    return frame


def _save_episode(dataset: LeRobotDataset, episode: _Episode, task: str) -> None:
    """将原始 JPEG 路径和同帧观测交给 LeRobot，在 Parquet 中内嵌字节。"""
    camera = episode.camera
    writer = dataset.writer
    buffer = writer._create_episode_buffer()
    sequence_start = camera[0]["driver_sequence"] + 1
    for i, row in enumerate(camera):
        frame = _conversion_frame(
            row, episode.tracking[i], episode.openings[i], sequence_start + i, episode.filled[i], task,
        )
        buffer["task"].append(frame.pop("task"))
        buffer["timestamp"].append(i / FPS)
        buffer["frame_index"].append(i)
        for key, value in frame.items():
            buffer[key].append(value)
    buffer["size"] = len(camera)
    buffer[RIGHT_WRIST] = episode.images
    dataset.save_episode(episode_data=buffer)


def _episode_length(episode: dict) -> int:
    """进度只计入有效帧数，损坏的长度字段交给原始表校验并记录拒收原因。"""
    length = episode.get("length")
    return length if isinstance(length, int) and length > 0 else 0


def _ordered_episodes(
    source: Path, episodes: list[dict], meta: dict, max_gap_ms: int,
    work: Path, workers: int, progress: tqdm,
) -> Iterator[tuple[dict, _Episode | None, str]]:
    """有界并行准备片段，按清单顺序交给主线程，消费后释放对应临时文件。"""
    stopped, lock = Event(), Lock()

    def prepare(episode: dict, staging: Path) -> tuple[_Episode | None, str]:
        """独立处理一段录制，拒收时补齐该段尚未处理的进度。"""
        remaining = _episode_length(episode)

        def advance() -> None:
            """累计已检测的原始帧，并在主线程中止时关闭解码管线。"""
            nonlocal remaining
            if stopped.is_set():
                raise CancelledError()
            if remaining > 0:
                remaining -= 1
                with lock:
                    progress.update(1)

        staging.mkdir()
        try:
            data = _prepare_episode(source, episode, meta, max_gap_ms, staging, advance)
        except (ValueError, OSError, KeyError, cv2.error, av.error.FFmpegError) as error:
            with lock:
                progress.update(remaining)
            return None, str(error)
        return data, ""

    jobs = ((index, ep) for index, ep in enumerate(episodes) if ep["status"] == "complete")
    pending: deque[tuple[Path, Future[tuple[_Episode | None, str]]]] = deque()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="umi-convert") as pool:
        def submit_next() -> None:
            """每消费一项补充一个任务，限制同时暂存的原始图像。"""
            item = next(jobs, None)
            if item is not None:
                index, episode = item
                staging = work / f"episode-{index:06d}"
                pending.append((staging, pool.submit(prepare, episode, staging)))

        try:
            for _ in range(workers):
                submit_next()
            for episode in episodes:
                if episode["status"] != "complete":
                    yield episode, None, episode["reason"]
                    continue
                staging, future = pending.popleft()
                data, reason = future.result()
                submit_next()
                yield episode, data, reason
                rmtree(staging)
        finally:
            stopped.set()
            for _, future in pending:
                future.cancel()


def _write_episodes(
    prepared: Iterator[tuple[dict, _Episode | None, str]], build: Path, info: dict,
    report: dict, progress: tqdm, workers: int, episode_count: int,
) -> None:
    """按原顺序更新报告和回合编号，写入中止时先停止工作线程再关闭数据集。"""
    dataset = None
    skipped = 0

    def show_status() -> None:
        """显示已按顺序提交和跳过的片段数。"""
        progress.set_postfix_str(f"并行 {workers}，已保存 {report['converted']}/{episode_count}，跳过 {skipped}")

    show_status()
    with ExitStack() as stack, closing(prepared):
        for episode, data, reason in prepared:
            result = {"source_episode_index": episode["episode_index"]}
            report["episodes"].append(result)
            if data is None:
                result.update(status="skipped", reason=reason)
                skipped += 1
            else:
                if dataset is None:
                    dataset = _create_dataset(build, info)
                    stack.callback(dataset.finalize)
                _save_episode(dataset, data, episode["task"])
                result.update(status="converted", episode_index=report["converted"],
                              frames=len(data.camera), interpolated_frames=sum(data.filled))
                report["converted"] += 1
            show_status()
        progress.set_description_str("校验并发布")


def convert(
    source: Path, output: Path, *, max_gap_ms: int = 500, workers: int | None = None,
) -> dict:
    """按 workers 限制并行回合数，按原顺序发布数据集和跳过报告，开度插值上限单位为毫秒。"""
    from handumi.dataset.curation import validate_dataset_integrity

    if workers is not None and workers < 1:
        raise ValueError("--workers 必须是正整数")
    if max_gap_ms < 0:
        raise ValueError("--gripper-max-gap-ms 必须为非负整数")
    source, output = source.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("请指定独立且尚不存在的转换输出目录")
    info = load_info(source, migrate_legacy_time=True)
    report_path = output.with_name(output.name + ".report.json")
    report = {"source": str(source), "output": str(output), "gripper_max_gap_ms": max_gap_ms,
              "episodes": [], "converted": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    with recording_lock(source, recording=False), TemporaryDirectory(
        prefix=f".{output.name}-", dir=output.parent,
    ) as temp:
        build = Path(temp) / "dataset"
        episodes = load_episodes(source)
        meta = info["conversion_metadata"]
        complete = [ep for ep in episodes if ep["status"] == "complete"]
        if not complete:
            report["episodes"] = [
                {"source_episode_index": ep["episode_index"], "status": "skipped", "reason": ep["reason"]}
                for ep in episodes
            ]
            write_json(report_path, report)
            return report
        count = min(workers or _DEFAULT_WORKERS, len(complete))
        total = sum(map(_episode_length, complete))
        with tqdm(total=total, desc="转换", unit="帧", dynamic_ncols=True) as progress:
            prepared = _ordered_episodes(source, episodes, meta, max_gap_ms, Path(temp), count, progress)
            _write_episodes(prepared, build, info, report, progress, count, len(episodes))
            if report["converted"]:
                validate_dataset_integrity(build, repo_id=info["repo_id"])
                write_json(build / "meta/handumi_umi_conversion.json", report)
                build.rename(output)
            write_json(report_path, report)
            progress.set_description_str("转换完成")
    return report


def main(argv: list[str] | None = None) -> None:
    """运行离线转换，全部片段拒收时保留报告并返回非零。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gripper-max-gap-ms", type=int, default=500)
    parser.add_argument(
        "--workers", type=int, metavar="N",
        help=f"并行准备回合数（默认 {_DEFAULT_WORKERS}）",
    )
    args = parser.parse_args(argv)
    # CLI 只展示总进度，避免逐回合的图像嵌入进度冲掉进度条。
    from datasets.utils.tqdm import disable_progress_bars

    disable_progress_bars()
    av.logging.set_libav_level(av.logging.ERROR)
    cv2.setNumThreads(1)
    try:
        report = convert(args.source, args.output, max_gap_ms=args.gripper_max_gap_ms, workers=args.workers)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, av.error.FFmpegError) as error:
        parser.exit(1, f"{error}\n")
    print(f"转换 {report['converted']} 段，跳过 {len(report['episodes']) - report['converted']} 段。"
          f" 报告 {args.output}.report.json")
    if not report["converted"]:
        parser.exit(1)
