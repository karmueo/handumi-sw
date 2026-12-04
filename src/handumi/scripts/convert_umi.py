"""离线计算 ArUco 开度并把 Vive UMI 原始录制转换为 LeRobot v3。"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from handumi.calibration.umi import estimator, pose7, v4l2_timing
from handumi.dataset.lerobot_compat import preserve_dataset_info
from handumi.dataset.raw import scalar_feature
from handumi.dataset.umi_raw import FPS, MAX_FRAME_GAP_NS, load_episodes, load_info, recording_lock, write_json
from handumi.grippers.base import GripperObservation
from handumi.scripts._record_encoding import (
    _StrictStreamingEncoder,
    _prepare_streaming_episode,
    _select_video_encoder,
    _vive_rgb_encoder_config,
)
from handumi.scripts._umi_jetson import _JetsonUmiEncoder, _select_jetson, _validate_jetson_video
from handumi.scripts._umi_offline_encoding import _UmiOfflineEncoder
from handumi.scripts.umi_capture import _assemble_frame_fields, features, make_umi_tracker
from handumi.tracking.base import ControllerPairSample

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

_INTERPOLATED = "observation.gripper.right.interpolated"
_VIDEO = "observation.images.right_wrist"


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


def _bgr_frames(video: Path) -> Iterator[np.ndarray]:
    """顺序读取 AVI 的原始 JPEG 包，每次只解码一张。"""
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if stream.codec_context.name != "mjpeg" or stream.average_rate != FPS:
            raise ValueError("原始视频要求 30 FPS MJPEG")
        for packet in container.demux(stream):
            if not packet.size:
                continue
            image = cv2.imdecode(np.frombuffer(bytes(packet), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法解码原始视频帧 {packet.pts}")
            yield image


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


def _prepare_episode(root: Path, episode: dict, meta: dict, max_gap_ms: int) -> tuple:
    """用 CPU 解码检测夹爪开度，并按相机时间补齐有效缺口。"""
    video, camera, aligned = _align_episode(root, episode, meta)
    snapshot = meta["umi_calibration"]
    detector = estimator(snapshot)
    width, height = snapshot["resolution"]
    measured = []
    for image in _bgr_frames(video):
        if image.shape[:2] != (height, width):
            raise ValueError(f"原始视频图像尺寸有变化，帧 {len(measured)}")
        estimate = detector.estimate(image)
        measured.append(estimate.openness if estimate is not None else None)
    if len(measured) != len(camera):
        raise ValueError("原始视频帧数与相机表不符")
    openings, filled = interpolate_openings([row["capture_time_ns"] for row in camera], measured, max_gap_ms)
    return video, camera, aligned, openings, filled


def _create_dataset(
    root: Path, info: dict, encoder: str, jetson: _JetsonUmiEncoder | None = None,
) -> tuple[LeRobotDataset, _UmiOfflineEncoder | None]:
    """探测编码器，并为 CPU 写入路径安装同步直编码器。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    meta = info["conversion_metadata"]
    snapshot = meta["umi_calibration"]
    width, height = snapshot["resolution"]
    schema = features(snapshot)
    schema[_INTERPOLATED] = scalar_feature("int64")
    schema[_INTERPOLATED]["shape"] = tuple(schema[_INTERPOLATED]["shape"])
    threads = None
    direct = False
    if jetson is not None:
        rgb_encoder = jetson.config()
    else:
        selection = _select_video_encoder(policy=encoder, requested_vcodec=None, width=width, height=height,
                                          fps=FPS, camera_count=1, requested_threads=None, h264_only=True)
        rgb_encoder = _vive_rgb_encoder_config(selection.vcodec)
        threads = selection.threads
        direct = not selection.hardware
    dataset = LeRobotDataset.create(
        repo_id=info["repo_id"], root=root, fps=FPS, robot_type="handumi_raw",
        features=schema, use_videos=True, rgb_encoder=rgb_encoder,
        streaming_encoding=direct or jetson is not None, video_backend="pyav", encoder_threads=threads,
        image_writer_threads=0,
    )
    direct_encoder = None
    if direct:
        direct_encoder = _UmiOfflineEncoder(
            fps=FPS, config=rgb_encoder, threads=threads, width=width, height=height,
        )
        dataset.writer._streaming_encoder = _StrictStreamingEncoder(direct_encoder, verify_video_frames=True)
    preserve_dataset_info(dataset, {"handumi": meta})
    return dataset, direct_encoder


class _PreparedUmiVideo:
    """向 LeRobot 写入器交付已校验的片段视频及 RGB 统计。"""

    def __init__(self, path: Path, stats: dict) -> None:
        """暂存单次提交所需的视频路径和未归一化统计。"""
        self._result = {_VIDEO: (path, stats)}

    def finish_episode(self) -> dict:
        """将已完成的片段移交写入器，供其计算视频偏移及合并。"""
        if not self._result:
            raise RuntimeError("Jetson 片段视频已经提交")
        result, self._result = self._result, {}
        return result

    def close(self) -> None:
        """释放交付状态，文件由片段的临时目录管理。"""
        self._result.clear()


def _prepare_jetson_episode(
    root: Path, episode: dict, meta: dict, max_gap_ms: int,
    jetson: _JetsonUmiEncoder, output: Path,
) -> tuple:
    """单遍转码、检测和抽样，提交前验证视频与完整开度序列。"""
    from lerobot.datasets.compute_stats import (
        auto_downsample_height_width,
        get_feature_stats,
        sample_indices,
    )

    video, camera, tracking = _align_episode(root, episode, meta)
    with av.open(str(video)) as container:
        if not container.streams.video:
            raise ValueError("原始 AVI 缺少视频流")
        stream = container.streams.video[0]
        if container.format.name != "avi" or stream.codec_context.name != "mjpeg" or stream.average_rate != FPS:
            raise ValueError("原始视频要求 30 FPS MJPEG AVI")
        if (stream.width, stream.height) != (jetson.width, jetson.height):
            raise ValueError("原始视频与标定图像尺寸不符")

    detector = estimator(meta["umi_calibration"])
    indices = set(sample_indices(len(camera)))
    samples, measured = [], []
    try:
        with closing(jetson.frames(video, output)) as frames:
            for index, bgr in enumerate(frames):
                if index >= len(camera):
                    raise RuntimeError("Jetson BGR 帧数超过相机表")
                estimate = detector.estimate(bgr)
                measured.append(estimate.openness if estimate is not None else None)
                if index in indices:
                    # 转为 RGB 通道顺序后只复制抽样缩略图，沿用原统计口径。
                    samples.append(auto_downsample_height_width(bgr[..., ::-1].transpose(2, 0, 1)).copy())
    except OSError as error:
        raise RuntimeError(f"Jetson 转码读写失败：{error}") from error
    if len(measured) != len(camera):
        raise RuntimeError(f"Jetson BGR 帧数 {len(measured)} 与相机表 {len(camera)} 不符")
    openings, filled = interpolate_openings([row["capture_time_ns"] for row in camera], measured, max_gap_ms)
    _validate_jetson_video(output, jetson.width, jetson.height, len(camera))
    stats = get_feature_stats(np.stack(samples), axis=(0, 2, 3), keepdims=True)
    return camera, tracking, openings, filled, _PreparedUmiVideo(output, stats)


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


def _save_jetson_episode(dataset: LeRobotDataset, camera: list, tracking: list,
                         openings: list, filled: list, task: str, prepared: _PreparedUmiVideo) -> None:
    """提交已通过媒体校验的观测列与外部 MP4，不再上传像素。"""
    writer = dataset.writer
    buffer = writer._create_episode_buffer()
    sequence_start = camera[0]["driver_sequence"] + 1
    for i, row in enumerate(camera):
        frame = _conversion_frame(row, tracking[i], openings[i], sequence_start + i, filled[i], task)
        buffer["task"].append(frame.pop("task"))
        buffer["timestamp"].append(i / FPS)
        buffer["frame_index"].append(i)
        buffer[_VIDEO].append(None)
        for key, value in frame.items():
            buffer[key].append(value)
    buffer["size"] = len(camera)
    writer._streaming_encoder = prepared
    dataset.save_episode(episode_data=buffer)


def _save_pyav_episode(dataset: LeRobotDataset, direct_encoder: _UmiOfflineEncoder | None, video: Path,
                       camera: list, tracking: list, openings: list, filled: list, task: str) -> None:
    """沿用 PyAV 路径逐帧写入，CPU 直编码先验证再提交。"""
    frame_count = len(camera)
    if direct_encoder is not None:
        direct_encoder.set_episode_length(frame_count)
    written = 0
    sequence_start = camera[0]["driver_sequence"] + 1
    for i, image in enumerate(_bgr_frames(video)):
        if i >= frame_count:
            raise ValueError("写出时原始视频帧数超过相机表")
        frame = _conversion_frame(camera[i], tracking[i], openings[i], sequence_start + i, filled[i], task)
        frame[_VIDEO] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        dataset.add_frame(frame)
        written += 1
    if written != frame_count:
        raise ValueError("写出时原始视频帧数与相机表不符")
    if direct_encoder is not None:
        _prepare_streaming_episode(dataset, frame_count)
    dataset.save_episode()


def convert(source: Path, output: Path, *, max_gap_ms: int = 500, encoder: str = "auto") -> dict:
    """转换已结束的原始录制，跳过异常段并原子发布兼容的数据集。"""
    from handumi.dataset.curation import validate_dataset_integrity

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
        dataset = None
        direct_encoder = None
        episodes = load_episodes(source)
        meta = info["conversion_metadata"]
        width, height = meta["umi_calibration"]["resolution"]
        jetson = _select_jetson(encoder, width, height, Path(temp)) if any(
            ep["status"] == "complete" for ep in episodes
        ) else None
        try:
            for episode in episodes:
                result = {"source_episode_index": episode["episode_index"]}
                report["episodes"].append(result)
                if episode["status"] != "complete":
                    result.update(status="skipped", reason=episode["reason"])
                    continue
                with TemporaryDirectory(dir=temp, prefix="episode-") as staging:
                    try:
                        if jetson is None:
                            video, camera, tracking, openings, filled = _prepare_episode(
                                source, episode, meta, max_gap_ms,
                            )
                        else:
                            camera, tracking, openings, filled, prepared = _prepare_jetson_episode(
                                source, episode, meta, max_gap_ms, jetson, Path(staging) / "episode.mp4",
                            )
                    except (ValueError, OSError, KeyError, av.error.FFmpegError) as error:
                        result.update(status="skipped", reason=str(error))
                        continue
                    if dataset is None:
                        dataset, direct_encoder = _create_dataset(build, info, encoder, jetson)
                    task = episode["task"]
                    if jetson is None:
                        _save_pyav_episode(dataset, direct_encoder, video, camera, tracking, openings, filled, task)
                    else:
                        _save_jetson_episode(dataset, camera, tracking, openings, filled, task, prepared)
                result.update(status="converted", episode_index=report["converted"],
                              frames=len(camera), interpolated_frames=sum(filled))
                report["converted"] += 1
        finally:
            if dataset is not None:
                dataset.finalize()
        if dataset is not None:
            validate_dataset_integrity(build, repo_id=info["repo_id"])
            write_json(build / "meta/handumi_umi_conversion.json", report)
            build.rename(output)
        write_json(report_path, report)
    return report


def main(argv: list[str] | None = None) -> None:
    """运行离线转换，全部片段拒收时保留报告并返回非零。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gripper-max-gap-ms", type=int, default=500)
    parser.add_argument(
        "--encoder", choices=("auto", "cpu", "gpu"), default="auto",
        help="auto 在 Jetson Orin 上优先使用硬解和硬编；cpu 使用纯软件；gpu 要求硬件编码",
    )
    args = parser.parse_args(argv)
    try:
        report = convert(args.source, args.output, max_gap_ms=args.gripper_max_gap_ms,
                         encoder=args.encoder)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, av.error.FFmpegError) as error:
        parser.exit(1, f"{error}\n")
    print(f"转换 {report['converted']} 段，跳过 {len(report['episodes']) - report['converted']} 段。"
          f" 报告 {args.output}.report.json")
    if not report["converted"]:
        parser.exit(1)
