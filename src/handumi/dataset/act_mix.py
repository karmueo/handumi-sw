"""从离线 IK 与 ROS2 遥操准备 RM75B 的 LeRobot ACT 训练集。"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import (
    auto_downsample_height_width,
    compute_episode_stats,
    get_feature_stats,
)
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.feature_utils import get_hf_features_from_features
from lerobot.utils.constants import ACTION, OBS_STATE
from numpy.typing import ArrayLike
from tqdm import tqdm

from handumi.dataset.curation import load_dataset_info
from handumi.dataset.jpeg import RIGHT_WRIST, jpeg_stats, read_episode_jpegs
from handumi.dataset.paths import portable_path
from handumi.dataset.reader import load_local_episode_table
from handumi.dataset.ros2_actions import (
    COMMAND_SEMANTICS,
    LEGACY_COMMAND_SEMANTICS,
    convert_action_metadata,
    training_sample_count,
)
from handumi.dataset.writer import chunk_and_file

_CAMERA = RIGHT_WRIST
_VIDEO = f"videos/{_CAMERA}"
_JOINT_NAMES = [f"joint{index}.pos" for index in range(1, 8)] + ["right_gripper.normalized"]
_VECTOR = {"dtype": "float32", "shape": [8], "names": _JOINT_NAMES}
_TCP_POSES = ("observation.actual_tcp", "observation.target_tcp")
_TCP_VALID = "observation.tcp_valid"
_TCP_FEATURES = {
    **{
        key: {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "qx", "qy", "qz", "qw"]}
        for key in _TCP_POSES
    },
    _TCP_VALID: {"dtype": "int64", "shape": [2], "names": ["actual_tcp", "target_tcp"]},
}
_VIDEO_INFO_KEYS = (
    "video.height", "video.width", "video.codec", "video.pix_fmt", "video.fps",
    "video.channels", "has_audio", "is_depth_map",
)
_RGB_SAMPLES = 8


@dataclass(frozen=True)
class _Source:
    """一种来源的 LeRobot 目录、所需字段和回合索引。"""

    root: Path
    info: dict[str, Any]
    features: dict[str, Any]
    episodes: list[dict[str, Any]]
    tasks: dict[int, str]


def _read_source(root: Path) -> _Source:
    """读取关节和腕相机元数据，检查可选的两路 TCP 位姿和有效标记。"""
    info = load_dataset_info(root)
    if info["codebase_version"] != "v3.0" or info["robot_type"] != "rm75b":
        raise ValueError(f"{root} 必须是 RM75B 的 LeRobot v3.0 数据集")
    features = info["features"]
    for key in (OBS_STATE, ACTION):
        if features.get(key) != _VECTOR:
            raise ValueError(f"{root} 的 {key} 须按 joint1 至 joint7 与右夹爪开度排列")
    if _TCP_FEATURES.keys() & features.keys():
        for key, expected in _TCP_FEATURES.items():
            if features.get(key) != expected:
                raise ValueError(f"{root} 的 {key} 缺失或与 TCP 字段定义不符")
    camera = features[_CAMERA]
    height, width, channels = camera["shape"]
    if camera["dtype"] not in {"image", "video"} or channels != 3 or min(height, width) <= 0 or info["fps"] <= 0:
        raise ValueError(f"{root} 缺少有效的三通道 RGB 腕相机数据")
    columns = ["episode_index", "length"]
    if camera["dtype"] == "video":
        video_info = {key: camera["info"][key] for key in _VIDEO_INFO_KEYS}
        video_shape = video_info["video.height"], video_info["video.width"], video_info["video.channels"]
        if (
            video_info["is_depth_map"] or video_info["has_audio"]
            or video_shape != (height, width, channels) or video_info["video.fps"] != info["fps"]
        ):
            raise ValueError(f"{root} 的腕相机尺寸、帧率或流类型不符")
        camera = {**camera, "info": video_info}
        columns.extend(f"{_VIDEO}/{field}" for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"))

    files = sorted(root.glob("meta/episodes/chunk-*/*.parquet"))
    if not files:
        raise ValueError(f"{root} 缺少回合元数据")
    episodes = sorted(pq.read_table(files, columns=columns).to_pylist(), key=lambda row: row["episode_index"])
    if (
        not episodes
        or [row["episode_index"] for row in episodes] != list(range(info["total_episodes"]))
        or any(row["length"] <= 0 for row in episodes)
        or sum(row["length"] for row in episodes) != info["total_frames"]
    ):
        raise ValueError(f"{root} 的回合索引或总帧数不符")
    task_table = pq.read_table(root / "meta/tasks.parquet").to_pylist()
    tasks = {row["task_index"]: row["task"] for row in task_table}
    if len(tasks) != len(task_table) or not all(tasks.values()):
        raise ValueError(f"{root} 的任务表无效")
    return _Source(root, info, {OBS_STATE: _VECTOR, ACTION: _VECTOR, _CAMERA: camera}, episodes, tasks)


def _inside(root: Path, relative: str | Path) -> Path:
    """解析媒体或原始样本路径，避免输入元数据引用目录外的文件。"""
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"{root} 中的文件无效或缺失：{relative}")
    return path


def _vector(values: ArrayLike, count: int, name: str) -> np.ndarray:
    """校验并返回七轴弧度和 0～1 夹爪开度组成的 float32 数组。"""
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (count, 8) or not np.isfinite(array).all() or np.any(
        (array[:, 7] < 0) | (array[:, 7] > 1)
    ):
        raise ValueError(f"{name} 须有 {count} 个有效的八维样本")
    return array


def _verify_raw_actions(
    raw: Path, episode: int, states: np.ndarray, actions: np.ndarray, action_source: str,
) -> np.ndarray:
    """核对 ROS2 原始时序与反馈，指令模式恢复完整指令，未来轨迹模式核对含末帧的全部标签。"""
    sample_path = _inside(raw, f"episodes/{episode:06d}/samples.parquet")
    table = pq.read_table(sample_path)
    # 与转换端共用同一条回位边界，禁止把回位反馈恢复为夹爪或关节指令。
    table = table.slice(0, training_sample_count(table, action_source))
    count = len(states) + 1
    stamps = table["stamp_ns"].to_numpy()
    images = table["image_stamp_ns"].to_numpy()
    if (
        table.num_rows != count
        or not np.array_equal(table["frame_index"].to_numpy(), np.arange(count))
        or stamps[0] <= 0 or not np.all(stamps[1:] > stamps[:-1]) or images[0] != stamps[0]
        or not np.all((images[1:] == stamps[1:]) | (images[1:] == stamps[:-1]))
    ):
        raise ValueError(f"{sample_path} 的原始帧数、帧序号或时间戳不符")
    feedback = _vector(table["state"].to_pylist(), count, f"{sample_path} state")
    if not np.array_equal(states, feedback[:-1]):
        raise ValueError(f"{sample_path} 的实测状态与 ROS2 转换产物不符")
    if action_source == "future_state":
        if not np.array_equal(actions, feedback[1:]):
            raise ValueError(f"{sample_path} 的下一拍实测反馈与 ROS2 转换产物不符")
        return actions
    commands = _vector(table["command"].to_pylist(), count, f"{sample_path} command")[1:]
    if not np.array_equal(actions[:, :7], commands[:, :7]):
        raise ValueError(f"{sample_path} 的七轴指令与 ROS2 转换产物不符")
    return commands


def _ros2_source_episode_indices(ros2: Path, episode_count: int, action_source: str) -> list[int]:
    """核对转换动作语义和原始回合映射，仅指令模式兼容无语义记录的旧数据。"""
    expected = convert_action_metadata(action_source)
    meta_path = ros2 / "meta/handumi_convert.json"
    if not meta_path.is_file():
        if action_source == "future_state":
            raise ValueError(f"缺少 {meta_path}，请用 convert --action-source future_state 重新转换")
        return list(range(episode_count))
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{meta_path} 无法读取或格式无效") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{meta_path} 的回合映射格式无效")
    version = payload.get("schema_version", 1)
    if version == 1:
        if action_source != "command" or any(key in payload for key in expected):
            raise ValueError(f"{meta_path} 为旧版，请用 convert --action-source {action_source} 重新转换")
    elif version != 2 or any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{meta_path} 的版本或动作语义与 --action-source {action_source} 不符")
    indices = payload.get("source_episode_indices")
    if (
        not isinstance(indices, list)
        or len(indices) != episode_count
        or any(type(index) is not int or index < 0 for index in indices)
        or any(curr <= prev for prev, curr in zip(indices, indices[1:]))
    ):
        raise ValueError(f"{meta_path} 的 source_episode_indices 与回合数不符")
    return indices


def _episode_values(
    source: _Source, row: dict[str, Any], action_source: str, raw: Path | None, raw_episode: int,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """核对轨迹并读取同帧 TCP，提供原始录制时核对反馈或恢复完整指令。"""
    episode, count = row["episode_index"], row["length"]
    name = f"{source.root} 回合 {episode}"
    tcp_keys = tuple(_TCP_FEATURES) if _TCP_VALID in source.info["features"] else ()
    loaded = load_local_episode_table(
        source.root, episode, columns=("frame_index", "timestamp", OBS_STATE, ACTION, "task_index", *tcp_keys),
    )
    if loaded is None:
        raise ValueError(f"{name} 缺少匹配的数据分片")
    _, fps, table = loaded
    frames = np.arange(count)
    if not np.array_equal(table["frame_index"], frames) or not np.allclose(
        table["timestamp"], np.asarray(frames / fps, dtype=np.float32), rtol=0, atol=1e-6
    ):
        raise ValueError(f"{name} 的帧序号或时间戳不符")
    states = _vector(table[OBS_STATE], count, f"{name} {OBS_STATE}")
    actions = _vector(table[ACTION], count, f"{name} {ACTION}")
    # 末帧只作为最后一个动作写入，回合内没有对应的观测行。
    if action_source == "future_state" and not np.array_equal(actions[:-1], states[1:]):
        raise ValueError(f"{name} 的动作与下一拍状态不符")
    if raw is not None:
        actions = _verify_raw_actions(raw, raw_episode, states, actions, action_source)
    tasks = [source.tasks[index] for index in table["task_index"]]
    columns = {OBS_STATE: states, ACTION: actions}
    for key in tcp_keys:
        values = table[key]
        width = _TCP_FEATURES[key]["shape"][0]
        if values.shape != (count, width) or not np.isfinite(values).all():
            raise ValueError(f"{name} 的 {key} 维度错误或存在非有限值")
        if key == _TCP_VALID and not np.isin(values, [0, 1]).all():
            raise ValueError(f"{name} 的 {key} 只能含 0 或 1")
        columns[key] = values.astype(_TCP_FEATURES[key]["dtype"], copy=False)
    return columns, tasks


def _video_stats(
    path: Path, start: float, count: int, feature: dict[str, Any], fps: int
) -> dict[str, np.ndarray]:
    """从实际写入训练集的视频分段抽取 RGB，统计量按通道归一化到 0～1。"""
    height, width, _ = feature["shape"]
    video_info = feature["info"]
    samples = []
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1 or container.streams.audio:
            raise ValueError(f"{path} 须为单路无音频的腕相机视频")
        stream = container.streams.video[0]
        if (stream.width, stream.height, stream.average_rate, stream.codec_context.name, stream.pix_fmt) != (
            width, height, fps, video_info["video.codec"], video_info["video.pix_fmt"]
        ) or not stream.time_base:
            raise ValueError(f"{path} 的视频规格与数据集元数据不一致")
        # 均匀抽取帧并覆盖首尾，按视频时间基精确查找。
        offsets = np.linspace(0, count - 1, min(count, _RGB_SAMPLES), dtype=int)
        for offset in offsets:
            pts = round((start + offset / fps) / stream.time_base)
            container.seek(pts, stream=stream, backward=True)
            frame = next(
                (frame for frame in container.decode(stream) if frame.pts is not None and frame.pts >= pts),
                None,
            )
            if frame is None or frame.pts != pts:
                raise ValueError(f"{path} 缺少 PTS={pts} 的视频帧")
            samples.append(auto_downsample_height_width(frame.to_ndarray(format="rgb24").transpose(2, 0, 1)))
    stats = get_feature_stats(np.stack(samples), axis=(0, 2, 3), keepdims=True)
    return {key: value if key == "count" else value[0] / 255 for key, value in stats.items()}


def _store_episode(
    source: _Source, row: dict[str, Any], meta: LeRobotDatasetMetadata,
    schema: pa.Schema, videos: dict[Path, tuple[int, int]], *,
    action_source: str, raw: Path | None, raw_episode: int,
) -> None:
    """写入回合及统计，缺少 TCP 的来源用全零位姿和无效标记补齐。"""
    count, fps = row["length"], meta.fps
    columns, tasks = _episode_values(source, row, action_source, raw, raw_episode)
    if _TCP_VALID in meta.features and _TCP_VALID not in columns:
        for key, feature in _TCP_FEATURES.items():
            columns[key] = np.zeros((count, *feature["shape"]), dtype=feature["dtype"])
    episode_tasks = list(dict.fromkeys(tasks))
    meta.save_episode_tasks(episode_tasks)
    task_ids = {task: meta.get_task_index(task) for task in episode_tasks}
    episode, first = meta.total_episodes, meta.total_frames
    frames = np.arange(count)
    columns.update({
        "timestamp": np.asarray(frames / fps, dtype=np.float32),
        "frame_index": frames, "episode_index": np.full(count, episode),
        "index": first + frames, "task_index": np.array([task_ids[task] for task in tasks]),
    })
    chunk, file = chunk_and_file(episode, meta.chunks_size)
    data_path = meta.root / meta.data_path.format(chunk_index=chunk, file_index=file)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_columns = {key: value.tolist() for key, value in columns.items()}
    stats = compute_episode_stats(columns, meta.features)
    camera_feature = meta.features[_CAMERA]
    episode_metadata = {"data/chunk_index": chunk, "data/file_index": file}
    if camera_feature["dtype"] == "image":
        jpegs = read_episode_jpegs(source.root, row["episode_index"])
        if len(jpegs) != count:
            raise ValueError(f"{source.root} 回合 {row['episode_index']} 的 JPEG 帧数与样本不符")
        parquet_columns[_CAMERA] = [{"bytes": jpeg, "path": None} for jpeg in jpegs]
        camera_stats = jpeg_stats(jpegs, camera_feature["shape"])
    else:
        video_refs, camera_stats = _store_video(source, row, meta, videos)
        episode_metadata.update(video_refs)
    stats[_CAMERA] = camera_stats
    pq.write_table(pa.Table.from_pydict(parquet_columns, schema=schema), data_path)
    meta.save_episode(episode, count, episode_tasks, stats, episode_metadata)


def _store_video(
    source: _Source, row: dict[str, Any], meta: LeRobotDatasetMetadata, videos: dict[Path, tuple[int, int]],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """为旧数据集复制视频分片并返回回合引用和 RGB 统计。"""
    count, fps = row["length"], meta.fps
    start, end = row[f"{_VIDEO}/from_timestamp"], row[f"{_VIDEO}/to_timestamp"]
    if not np.isfinite([start, end]).all() or start < 0 or abs((end - start) * fps - count) > 1e-4:
        raise ValueError(f"{source.root} 回合 {row['episode_index']} 的视频区间与帧数不符")
    video_path = _inside(source.root, source.info["video_path"].format(
        video_key=_CAMERA, chunk_index=row[f"{_VIDEO}/chunk_index"], file_index=row[f"{_VIDEO}/file_index"],
    ))
    new_video = video_path not in videos
    if new_video:
        videos[video_path] = chunk_and_file(len(videos), meta.chunks_size)
    video_chunk, video_file = videos[video_path]
    destination = meta.root / meta.video_path.format(video_key=_CAMERA, chunk_index=video_chunk, file_index=video_file)
    if new_video:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(video_path, destination)
    refs = {
        f"{_VIDEO}/chunk_index": video_chunk,
        f"{_VIDEO}/file_index": video_file, f"{_VIDEO}/from_timestamp": start, f"{_VIDEO}/to_timestamp": end,
    }
    return refs, _video_stats(destination, start, count, meta.features[_CAMERA], fps)


def prepare_act_mix(
    umi: Path, ros2: Path, ros2_raw: Path | None, output: Path, *, repo_id: str, action_source: str = "command",
) -> Path:
    """合并两个 v3 关节集并保留同帧 TCP，未来轨迹模式可省略原始反馈核对，结果原子发布。"""
    if not repo_id.strip():
        raise ValueError("数据集 repo-id 不能为空")
    if action_source == "command" and ros2_raw is None:
        raise ValueError("--action-source command 模式必须提供 --ros2-raw")
    umi, ros2 = umi.expanduser().resolve(), ros2.expanduser().resolve()
    if ros2_raw is not None:
        ros2_raw = ros2_raw.expanduser().resolve()
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出已存在：{output}")
    if umi == ros2 or any(output.resolve().is_relative_to(root) for root in (umi, ros2, ros2_raw) if root is not None):
        raise ValueError("请指定不同的输入数据集，输出目录须在输入目录之外")
    virtual, real = _read_source(umi), _read_source(ros2)
    camera_type = real.features[_CAMERA]["dtype"]
    if virtual.features[_CAMERA]["dtype"] != camera_type:
        raise ValueError("UMI 与 ROS2 腕相机格式不同，请用对应原始录制重新转换为 JPEG 图像数据集")
    if virtual.features != real.features or virtual.info["fps"] != real.info["fps"]:
        raise ValueError("UMI 与 ROS2 的关节字段、腕相机规格和帧率须一致")
    ros2_raw_indices = _ros2_source_episode_indices(ros2, len(real.episodes), action_source)
    if ros2_raw is not None:
        raw_info = load_dataset_info(ros2_raw)
        height, width, _ = real.features[_CAMERA]["shape"]
        if raw_info["command_semantics"] not in (COMMAND_SEMANTICS, LEGACY_COMMAND_SEMANTICS) or (
            raw_info["format"], raw_info["robot_type"], raw_info["fps"], raw_info["names"], raw_info["resolution"],
        ) != ("handumi_ros2_raw_v1", "rm75b", real.info["fps"], _JOINT_NAMES, [width, height]):
            raise ValueError(f"{ros2_raw} 的 ROS2 原始格式、指令语义或相机规格不符")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as workspace:
        build = Path(workspace) / "dataset"
        features = dict(real.features)
        if any(_TCP_VALID in source.info["features"] for source in (virtual, real)):
            features.update(_TCP_FEATURES)
        meta = LeRobotDatasetMetadata.create(
            repo_id, fps=real.info["fps"], features=features, robot_type="rm75b", root=build,
            use_videos=camera_type == "video",
        )
        schema = get_hf_features_from_features(meta.features).arrow_schema
        videos: dict[Path, tuple[int, int]] = {}
        try:
            for source, mode, raw, raw_indices in (
                (virtual, "future_state", None, None),
                (real, action_source, ros2_raw, ros2_raw_indices),
            ):
                for row_index, row in enumerate(tqdm(source.episodes, desc=source.root.name, unit="回合")):
                    _store_episode(
                        source, row, meta, schema, videos, action_source=mode, raw=raw,
                        raw_episode=row_index if raw_indices is None else raw_indices[row_index],
                    )
        finally:
            meta.finalize()
        report = {
            "schema_version": 2, "repo_id": repo_id, "action_source": action_source,
            "action": {
                "umi": "ik_target[t+1]",
                "ros2": "command[t+1]" if action_source == "command" else "feedback[t+1]",
            },
            "observation_state": {"umi": "ik_target[t]", "ros2": "feedback[t]"},
            "sources": {
                "umi": {"path": portable_path(umi), "episode_range": [0, len(virtual.episodes)],
                        "total_frames": virtual.info["total_frames"]},
                "ros2": {"path": portable_path(ros2),
                         "episode_range": [len(virtual.episodes), meta.total_episodes],
                         "total_frames": real.info["total_frames"]},
            },
        }
        if ros2_raw is not None:
            report["sources"]["ros2"]["raw_path"] = portable_path(ros2_raw)
        (build / "meta/handumi_act_mix.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"输出已存在：{output}")
        build.rename(output)
    return output
