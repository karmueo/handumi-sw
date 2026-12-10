"""将 Vive 原始示教导出为回合起点坐标系下的 LeRobot TCP 数据集。"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import queue
import shutil
import tempfile
import time
import traceback
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from handumi.calibration.umi import transform
from handumi.dataset.jpeg import RIGHT_WRIST, decode_jpeg_bgr, read_episode_jpegs
from handumi.dataset.reader import load_raw_episode
from handumi.dataset.selection import resolve_dataset_selection
from handumi.dataset.writer import load_info
from handumi.scripts._export_tcp_runtime import (
    EpisodeReader,
    OfflineStreamingEncoder,
    encoder_config,
    select_encoder,
    split_episodes,
    worker_threads,
)

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

# 输出元数据使用的缩放方式描述。
IMAGE_PREPROCESSING = {
    "letterbox": "letterbox_inter_area_black_border",
    "center-crop": "center_crop_inter_area",
    "stretch": "stretch_inter_area",
}


def _configure_ffmpeg_logging() -> None:
    """限制 FFmpeg 原生日志，保留编码警告和错误。"""
    import av

    # LeRobot 结束编码后会恢复原生回调，因此需要设置 FFmpeg 自身的级别。
    av.logging.set_libav_level(av.logging.WARNING)


def export_metadata(
    info: dict,
    *,
    robot: str | None = None,
    robot_tcp_calibration: Path | None = None,
) -> dict:
    """生成采集与部署契约；可选机器人仅补充元数据，不改变示教轨迹。

    两个外参均为米制 4×4 矩阵，分别将 TCP 坐标转换到采集相机和
    部署末端链接坐标。未提供相应标定或机器人时返回 null；显式配置
    缺失或无效时抛出异常，避免写入猜测的单位变换。
    """
    if robot_tcp_calibration is not None and robot is None:
        raise ValueError("--robot-tcp-calibration 需要同时指定 --robot")
    # 采集契约不依赖部署机器人；空值明确表示尚未绑定部署配置。
    metadata = {
        "fps": int(info["fps"]),
        "gripper_mode": "normalized",
        "umi_camera_from_tcp": None,
        "umi_camera_from_tcp_convention": "p_camera = umi_camera_from_tcp @ p_tcp",
        "deployment_robot": robot,
        "deployment_ee_link": None,
        "deployment_tool_offset": None,
        "deployment_tool_offset_convention": "p_ee = deployment_tool_offset @ p_tcp",
        "urdf_sha256": None,
        "robot_tcp_calibration": None,
    }
    # 采集快照中的两个矩阵均以 Tracker 为父坐标系。
    snapshot = info.get("handumi", {}).get("umi_calibration")
    if snapshot is not None:
        try:
            tracker_camera = transform(snapshot["tracker_camera"])
            tracker_tcp = transform(snapshot["tracker_tcp"])
            metadata["umi_camera_from_tcp"] = transform(
                np.linalg.inv(tracker_camera) @ tracker_tcp
            ).tolist()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("UMI 标定快照中的相机或 TCP 外参无效") from exc
    if robot is not None:
        from handumi.calibration.robot_tcp import load_robot_tcp_calibration
        from handumi.robots.registry import load_robot_config

        config = load_robot_config(robot)
        if "right" not in config.arms:
            raise ValueError("TCP 导出要求部署机器人包含 right 机械臂")
        # 仅绑定当前单右侧示教所需的末端标定，不运行 IK 或改变动作值。
        tool = load_robot_tcp_calibration(
            robot, {"right": config.arms["right"]}, explicit_path=robot_tcp_calibration
        )
        metadata.update(
            deployment_ee_link=tool.ee_links["right"],
            deployment_tool_offset=tool.matrices["right"].tolist(),
            urdf_sha256=hashlib.sha256(config.urdf.read_bytes()).hexdigest(),
            robot_tcp_calibration=tool.metadata(),
        )
    return metadata


def relative_tcp(poses: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """将桌面系 TCP 及夹爪开度转换为回合首帧坐标系中的七维数组。"""
    poses = np.asarray(poses, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1)
    if poses.ndim != 2 or poses.shape[1] != 7 or len(poses) != len(gripper):
        raise ValueError("TCP 或夹爪数据形状错误")
    if not len(poses) or not np.isfinite(poses).all() or not np.isfinite(gripper).all():
        raise ValueError("TCP 或夹爪数据为空或包含非有限值")
    norms = np.linalg.norm(poses[:, 3:], axis=1)
    if np.any(np.abs(norms - 1) > 1e-3) or np.any((gripper < 0) | (gripper > 1)):
        raise ValueError("TCP 四元数或归一化夹爪数值无效")
    rotations = Rotation.from_quat(poses[:, 3:])
    initial = rotations[0].inv()
    positions = initial.apply(poses[:, :3] - poses[0, :3])
    angles = (initial * rotations).as_rotvec()
    return np.column_stack((positions, angles, gripper)).astype(np.float32)


def letterbox(
    image: np.ndarray, image_size: tuple[int, int] = (224, 224)
) -> np.ndarray:
    """将图像等比缩放并居中补黑；image_size 的顺序为宽、高。"""
    height, width = image.shape[:2]
    target_width, target_height = image_size
    scale = min(target_width / width, target_height / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    output = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    x, y = (target_width - size[0]) // 2, (target_height - size[1]) // 2
    output[y : y + size[1], x : x + size[0]] = resized
    return output


def resize_image(
    image: np.ndarray, image_size: tuple[int, int], resize_mode: str
) -> np.ndarray:
    """按指定方式缩放图像，目标尺寸依次为宽、高。"""
    if resize_mode == "letterbox":
        return letterbox(image, image_size)
    if resize_mode == "stretch":
        return cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    if resize_mode != "center-crop":
        raise ValueError(f"不支持的图像缩放方式: {resize_mode}")
    height, width = image.shape[:2]
    target_width, target_height = image_size
    scale = max(target_width / width, target_height / height)
    size = (
        max(target_width, round(width * scale)),
        max(target_height, round(height * scale)),
    )
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    x, y = (size[0] - target_width) // 2, (size[1] - target_height) // 2
    return resized[y : y + target_height, x : x + target_width]


def validate_image_options(image_size: tuple[int, int], resize_mode: str) -> None:
    """校验缩放方式以及 H.264 yuv420p 编码所需的正偶数宽高。"""
    if not isinstance(resize_mode, str) or resize_mode not in IMAGE_PREPROCESSING:
        raise ValueError(f"不支持的图像缩放方式: {resize_mode}")
    if (
        not isinstance(image_size, (tuple, list))
        or len(image_size) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            or value % 2
            for value in image_size
        )
    ):
        raise ValueError("图像宽度和高度必须为正偶数")


def quality_selection(
    root: Path, repo_id: str, episodes: list[dict]
) -> tuple[list[int], list[dict]]:
    """检查录制质量报告覆盖全部原始回合并返回保留和拒绝的编号。"""
    path = root / "meta" / "handumi_quality.json"
    if not path.is_file():
        raise ValueError("缺少录制质量报告，请先运行 handumi validate")
    try:
        report = json.loads(path.read_text())
        rows = report["episodes"]
        by_index = {int(row["episode_index"]): row for row in rows}
        for row in rows:
            int(row["frame_count"])
            if row["status"] not in ("accepted", "rejected"):
                raise ValueError("invalid status")
            if row["status"] == "rejected" and not isinstance(row["findings"], list):
                raise ValueError("invalid findings")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            "录制质量报告损坏或缺字段，请重新运行 handumi validate"
        ) from exc
    if report.get("dataset") != repo_id or len(rows) != len(episodes):
        raise ValueError(
            "质量报告的数据集或回合数量不匹配，请重新运行 handumi validate"
        )
    if set(by_index) != set(range(len(episodes))) or len(by_index) != len(rows):
        raise ValueError("质量报告回合编号不完整，请重新运行 handumi validate")
    kept, rejected = [], []
    for episode in episodes:
        index = int(episode["episode_index"])
        row = by_index[index]
        if int(row["frame_count"]) != int(episode["length"]):
            raise ValueError(
                f"回合 {index} 的质量报告帧数不匹配，请重新运行 handumi validate"
            )
        if row["status"] == "accepted":
            kept.append(index)
        elif row["status"] == "rejected":
            rejected.append(
                {"source_episode_index": index, "findings": row["findings"]}
            )
        else:
            raise ValueError(f"回合 {index} 的质量状态无效")
    if not kept:
        raise ValueError("所有回合均被质量检查拒绝，请处理报告中的问题并重新检查")
    return kept, rejected


def _episode_frames(
    source: Path,
    info: dict,
    row: dict,
    index: int,
    decoder_threads: int | None,
) -> Iterator[np.ndarray]:
    """按回合读取 BGR 图像，兼容原始 JPEG 图像列与旧视频分片。"""
    feature = info.get("features", {}).get(RIGHT_WRIST, {})
    length = int(row["length"])
    if feature.get("dtype") == "image":
        jpegs = read_episode_jpegs(source, index)
        if len(jpegs) != length:
            raise ValueError("JPEG 图像数与回合长度不符")
        for frame, jpeg in enumerate(jpegs):
            yield decode_jpeg_bgr(jpeg, feature["shape"], f"{source} 回合 {index} 第 {frame} 帧")
        return

    prefix = f"videos/{RIGHT_WRIST}/"
    video = source / info["video_path"].format(
        video_key=RIGHT_WRIST,
        chunk_index=row[prefix + "chunk_index"],
        file_index=row[prefix + "file_index"],
    )
    start = round(float(row[prefix + "from_timestamp"]) * 30)
    end = round(float(row[prefix + "to_timestamp"]) * 30)
    if start < 0 or end - start != length:
        raise ValueError("视频时间区间与回合帧数不匹配")
    cap = None
    if decoder_threads is not None and hasattr(cv2, "CAP_PROP_N_THREADS"):
        try:
            cap = cv2.VideoCapture(
                str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, decoder_threads]
            )
        except (TypeError, cv2.error):
            cap = None
    if cap is not None and not cap.isOpened():
        cap.release()
        cap = None
    if cap is None:
        cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"无法打开视频 {video}")
        if end > int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError("视频帧数不足")
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError("无法定位视频回合起点")
        for _ in range(length):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError("视频帧数不足")
            yield bgr
    finally:
        cap.release()


def write_episode(
    dataset: LeRobotDataset,
    source: Path,
    info: dict,
    row: dict,
    repo_id: str,
    index: int,
    *,
    image_size: tuple[int, int] = (224, 224),
    resize_mode: str = "letterbox",
    reader: EpisodeReader | None = None,
    decoder_threads: int | None = None,
) -> dict[str, float]:
    """读取同步位姿和图像，写出同帧的训练样本及各阶段耗时（秒）。"""
    elapsed = {key: 0.0 for key in ("read", "decode", "resize", "feed", "save")}
    start_time = time.perf_counter()
    if reader is None:
        raw = load_raw_episode(root=source, repo_id=repo_id, episode=index)
        poses = raw.signals["observation.tracking.right_tcp_pose"]
        gripper = raw.signals["observation.gripper.right.normalized"]
    else:
        poses, gripper = reader.read(index, int(row["length"]))
    state = relative_tcp(poses, gripper)
    elapsed["read"] += time.perf_counter() - start_time
    if len(state) != int(row["length"]):
        raise ValueError("TCP 帧数与回合元数据不一致")
    with closing(_episode_frames(source, info, row, index, decoder_threads)) as frames:
        decode_started = time.perf_counter()
        for value, bgr in zip(state, frames, strict=True):
            elapsed["decode"] += time.perf_counter() - decode_started
            start_time = time.perf_counter()
            rgb = cv2.cvtColor(
                resize_image(bgr, image_size, resize_mode), cv2.COLOR_BGR2RGB
            )
            elapsed["resize"] += time.perf_counter() - start_time
            start_time = time.perf_counter()
            dataset.add_frame(
                {
                    "observation.images.front": rgb,
                    "observation.state": value,
                    "action": value.copy(),
                    "task": str(row["tasks"][0]),
                }
            )
            elapsed["feed"] += time.perf_counter() - start_time
            decode_started = time.perf_counter()
    start_time = time.perf_counter()
    from handumi.scripts._record_encoding import _prepare_streaming_episode

    encoding_times = _prepare_streaming_episode(dataset, len(state))
    elapsed.update(encoding_times)
    # 每段独立视频避免上游反复拼接的开销及极短片段 DTS 冲突。
    limit = dataset.meta.info.video_files_size_in_mb
    dataset.meta.info.video_files_size_in_mb = 1e-9
    try:
        dataset.save_episode()
    finally:
        dataset.meta.info.video_files_size_in_mb = limit
    elapsed["save"] += time.perf_counter() - start_time - sum(encoding_times.values())
    return elapsed


def _run_shard(args: dict, report) -> None:
    """在独立数据集中按顺序导出一组源回合。"""
    import pyarrow as pa
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from handumi.scripts._record_encoding import _StrictStreamingEncoder

    cv2.setNumThreads(1)
    pa.set_cpu_count(1)
    reader = EpisodeReader(args["source"], args["info"])
    config = encoder_config(args["codec"])
    dataset = None
    try:
        dataset = LeRobotDataset.create(
            args["repo_id"],
            fps=30,
            features=args["features"],
            root=args["root"],
            robot_type="umi",
            video_backend="pyav",
            streaming_encoding=True,
            rgb_encoder=config,
            encoder_queue_maxsize=30,
            encoder_threads=args["threads"],
        )
        dataset.writer._streaming_encoder = _StrictStreamingEncoder(
            OfflineStreamingEncoder(
                fps=30,
                rgb_encoder=config,
                queue_maxsize=30,
                encoder_threads=args["threads"],
            ),
            verify_video_frames=True,
            rgb_vcodec=args["codec"],
        )
        for index in args["indices"]:
            try:
                elapsed = write_episode(
                    dataset,
                    args["source"],
                    args["info"],
                    args["episodes"][index],
                    args["source_repo_id"],
                    index,
                    image_size=args["image_size"],
                    resize_mode=args["resize_mode"],
                    reader=reader,
                    decoder_threads=min(2, args["threads"]),
                )
            except Exception as exc:
                raise RuntimeError(f"导出源回合 {index} 失败: {exc}") from exc
            report(("episode", index, int(args["episodes"][index]["length"]), elapsed))
        dataset.finalize()
        # 首回合写视频元数据时临时阈值可能被持久化；恢复真实元数据。
        from lerobot.datasets.io_utils import write_info

        write_info(dataset.meta.info, dataset.root)
    finally:
        if dataset is not None and not dataset._is_finalized:
            dataset.finalize()


def _shard_process(args: dict, events) -> None:
    """向父进程转发分片进度与错误。"""
    try:
        _configure_ffmpeg_logging()
        _run_shard(args, events.put)
        events.put(("done",))
    except BaseException:
        events.put(("error", traceback.format_exc()))
        raise


def _repair_aggregated_stats(root: Path) -> None:
    """按聚合后回合统计重算全局编号统计，避免沿用分片本地编号。"""
    from lerobot.datasets.compute_stats import aggregate_feature_stats

    files = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    table = pq.read_table(files)
    stats_path = root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    for feature in ("episode_index", "index", "task_index"):
        prefix = f"stats/{feature}/"
        names = [name for name in table.column_names if name.startswith(prefix)]
        values = {name[len(prefix) :]: table[name].to_pylist() for name in names}
        per_episode = [
            {name: np.asarray(column[index]) for name, column in values.items()}
            for index in range(table.num_rows)
        ]
        stats[feature] = {
            name: value.tolist()
            for name, value in aggregate_feature_stats(per_episode).items()
        }
    stats_path.write_text(json.dumps(stats, indent=4) + "\n")


def _export_shards(
    shards: list[dict], output: Path, repo_id: str, total_frames: int
) -> dict[str, float]:
    """并行生成分片，输出进度并按源顺序聚合。"""
    timings: dict[str, float] = {}
    completed = frames = 0
    total = sum(len(shard["indices"]) for shard in shards)
    started = time.monotonic()

    def receive(event) -> None:
        """统计各工作进程的阶段耗时并输出整体进度。"""
        nonlocal completed, frames
        if event[0] != "episode":
            return
        _, index, count, elapsed = event
        completed += 1
        frames += count
        for key, value in elapsed.items():
            timings[key] = timings.get(key, 0.0) + value
        seconds = max(time.monotonic() - started, 1e-9)
        fps = frames / seconds
        eta = (total_frames - frames) / fps
        print(
            f"已导出 {completed}/{total}，源回合 {index}，"
            f"{fps:.1f} 帧/秒，预计剩余 {eta:.0f} 秒",
            flush=True,
        )

    if len(shards) == 1:
        old_cv_threads = cv2.getNumThreads()
        import pyarrow as pa

        old_arrow_threads = pa.cpu_count()
        try:
            _run_shard(shards[0], receive)
        finally:
            cv2.setNumThreads(old_cv_threads)
            pa.set_cpu_count(old_arrow_threads)
        return timings

    context = mp.get_context("spawn")
    events = context.Queue()
    processes = [
        context.Process(target=_shard_process, args=(shard, events)) for shard in shards
    ]
    done = 0
    try:
        for process in processes:
            process.start()
        while done < len(processes):
            try:
                event = events.get(timeout=0.5)
            except queue.Empty:
                failures = [
                    p.exitcode for p in processes if p.exitcode not in (None, 0)
                ]
                if failures:
                    raise RuntimeError(f"导出子进程异常退出: {failures}")
                if all(p.exitcode is not None for p in processes):
                    raise RuntimeError("导出子进程未返回完成状态")
                continue
            if event[0] == "error":
                raise RuntimeError(f"导出子进程失败:\n{event[1]}")
            if event[0] == "done":
                done += 1
            else:
                receive(event)
        for process in processes:
            process.join()
            if process.exitcode:
                raise RuntimeError(f"导出子进程异常退出: {process.exitcode}")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join()
        events.close()
        events.join_thread()
    from lerobot.datasets.aggregate import aggregate_datasets

    start_time = time.perf_counter()
    aggregate_datasets(
        repo_ids=[shard["repo_id"] for shard in shards],
        aggr_repo_id=repo_id,
        roots=[shard["root"] for shard in shards],
        aggr_root=output,
        concatenate_videos=False,
    )
    _repair_aggregated_stats(output)
    timings["aggregate"] = time.perf_counter() - start_time
    return timings


def export(
    source: Path,
    output: Path,
    repo_id: str,
    *,
    image_size: tuple[int, int] = (224, 224),
    resize_mode: str = "letterbox",
    robot: str | None = None,
    robot_tcp_calibration: Path | None = None,
    encoder: str = "cpu",
    workers: int | None = None,
) -> None:
    """并行导出到临时目录并校验；image_size 的顺序为宽、高。"""
    validate_image_options(image_size, resize_mode)
    if encoder not in ("auto", "cpu", "gpu"):
        raise ValueError("编码器策略必须为 auto、cpu 或 gpu")
    if workers is not None and (
        isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0
    ):
        raise ValueError("工作进程数必须为正整数")

    from handumi.dataset.curation import validate_dataset_integrity

    started = time.monotonic()
    selection = resolve_dataset_selection(source)
    info = load_info(source)
    meta = info.get("handumi", {})
    if (
        meta.get("recording_device") != "vive"
        or meta.get("active_sides") != ["right"]
        or meta.get("capture_schema") != "synchronized_sources_v2"
        or meta.get("tcp_pose", {}).get("frame") != "table"
        or meta.get("tcp_pose", {}).get("feature")
        != "observation.tracking.right_tcp_pose"
        or int(info.get("fps", 0)) != 30
    ):
        raise ValueError("需要 30 FPS、单右侧、桌面系 TCP 的 Vive 录制")
    metadata = export_metadata(
        info, robot=robot, robot_tcp_calibration=robot_tcp_calibration
    )
    episode_files = sorted((source / "meta" / "episodes").glob("chunk-*/*.parquet"))
    columns = ["episode_index", "length", "tasks"]
    if info.get("features", {}).get(RIGHT_WRIST, {}).get("dtype") != "image":
        columns.extend(
            f"videos/{RIGHT_WRIST}/{key}"
            for key in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
        )
    episodes = sorted(
        pq.read_table(episode_files, columns=columns).to_pylist(),
        key=lambda row: row["episode_index"],
    )
    if len(episodes) != int(info["total_episodes"]):
        raise ValueError("回合元数据数量不匹配")
    if [int(row["episode_index"]) for row in episodes] != list(range(len(episodes))):
        raise ValueError("原始回合编号不连续或重复")
    kept, rejected = quality_selection(source, selection.repo_id, episodes)
    if output.exists() or output.resolve().is_relative_to(source.resolve()):
        raise FileExistsError(f"输出路径已存在: {output}")
    worker_count = min(
        workers if workers is not None else min(os.cpu_count() or 1, 8), len(kept)
    )
    codec = select_encoder(encoder, image_size, worker_count)
    print(f"视频编码：{codec}；工作进程：{worker_count}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    build = temp / "dataset"
    features = {
        "observation.images.front": {
            "dtype": "video",
            "shape": (image_size[1], image_size[0], 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["x", "y", "z", "rx", "ry", "rz", "gripper"],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["x", "y", "z", "rx", "ry", "rz", "gripper"],
        },
    }
    try:
        groups = split_episodes(kept, episodes, worker_count)
        shards = [
            {
                "source": source,
                "source_repo_id": selection.repo_id,
                "root": build if worker_count == 1 else temp / f"shard-{number}",
                "repo_id": repo_id
                if worker_count == 1
                else f"local/tcp-shard-{number}",
                "info": info,
                "episodes": episodes,
                "indices": group,
                "features": features,
                "image_size": image_size,
                "resize_mode": resize_mode,
                "codec": codec,
                "threads": worker_threads(worker_count),
            }
            for number, group in enumerate(groups)
        ]
        total_frames = sum(int(episodes[index]["length"]) for index in kept)
        timings = _export_shards(shards, build, repo_id, total_frames)
        mapping = [
            {"episode_index": new_index, "source_episode_index": index}
            for new_index, index in enumerate(kept)
        ]
        contract = {
            **metadata,
            "pose_frame": "episode_start_tcp",
            "end_frame": "tcp",
            "tcp_definition": "gripper_grasp_center",
            "state_layout": "xyz_rotvec_gripper",
            "action_layout": "xyz_rotvec_gripper",
            "action_source": "demonstration_trajectory",
            "state_time_reference": "image_timestamp",
            "action_time_reference": "image_timestamp",
            "position_unit": "m",
            "rotation_unit": "rad",
            "gripper_representation": "normalized_0_1",
            "image_size": [image_size[1], image_size[0]],
            "image_preprocessing": IMAGE_PREPROCESSING[resize_mode],
            "source_dataset": source.name,
            "episodes": mapping,
            "rejected": rejected,
        }
        (build / "meta" / "handumi_tcp.json").write_text(
            json.dumps(contract, indent=2, ensure_ascii=False) + "\n"
        )
        validate_started = time.perf_counter()
        validate_dataset_integrity(build, repo_id=repo_id)
        timings["validate"] = time.perf_counter() - validate_started
        if output.exists():
            raise FileExistsError(f"输出路径已存在: {output}")
        os.rename(build, output)
        seconds = time.monotonic() - started
        print(
            f"导出完成：{total_frames} 帧，{seconds:.1f} 秒，"
            f"{total_frames / max(seconds, 1e-9):.1f} 帧/秒；"
            f"各进程阶段耗时之和（秒）：{json.dumps(timings, ensure_ascii=False)}",
            flush=True,
        )
    finally:
        shutil.rmtree(temp)


def main() -> None:
    """解析命令行参数并导出数据集。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument(
        "--robot", help="绑定部署机器人的 URDF 与工具 TCP 标定，仅补充元数据"
    )
    parser.add_argument(
        "--robot-tcp-calibration",
        type=Path,
        help="部署末端到 TCP 的标定文件（需指定 --robot，默认使用本地约定路径）",
    )
    parser.add_argument(
        "--resize-mode",
        choices=tuple(IMAGE_PREPROCESSING),
        default="letterbox",
        help="图像缩放方式（默认 letterbox：等比缩放并居中补黑）",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=(224, 224),
        help="输出图像的宽和高，均须为正偶数（默认 224 224）",
    )
    parser.add_argument(
        "--encoder",
        choices=("auto", "cpu", "gpu"),
        default="cpu",
        help="视频编码策略：自动、CPU 或强制 GPU（默认 cpu）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        metavar="N",
        help="工作进程数（正整数，默认最多 8 个）",
    )
    args = parser.parse_args()
    image_size = tuple(args.image_size)
    try:
        validate_image_options(image_size, args.resize_mode)
        if args.robot_tcp_calibration is not None and args.robot is None:
            raise ValueError("--robot-tcp-calibration 需要同时指定 --robot")
        if args.workers is not None and args.workers <= 0:
            raise ValueError("工作进程数必须为正整数")
    except ValueError as exc:
        parser.error(str(exc))
    _configure_ffmpeg_logging()
    export(
        args.dataset,
        args.output,
        args.repo_id,
        image_size=image_size,
        resize_mode=args.resize_mode,
        robot=args.robot,
        robot_tcp_calibration=args.robot_tcp_calibration,
        encoder=args.encoder,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
