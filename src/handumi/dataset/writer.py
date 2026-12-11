"""Write LeRobot v3.0 datasets from IK-solved joint trajectories.

The writer produces the on-disk layout expected by ``LeRobotDataset``::

    <root>/
    ├── data/
    │   └── chunk-{chunk_index:03d}/
    │       └── file-{file_index:03d}.parquet   (one per episode)
    ├── meta/
    │   ├── info.json
    │   ├── stats.json
    │   ├── tasks.parquet
    │   └── episodes/
    │       └── chunk-{chunk_index:03d}/
    │           └── file-{file_index:03d}.parquet
    └── videos/                                  (copied from source)
        └── {video_key}/
            └── chunk-{chunk_index:03d}/
                └── file-{file_index:03d}.mp4

Usage
-----
::

    from handumi.dataset import EpisodeResult, write_dataset

    episodes = [
        EpisodeResult(
            episode_index=0,
            states=np.zeros((100, 14), dtype=np.float32),
            actions=np.zeros((100, 14), dtype=np.float32),
            task="Pick and place cube",
        ),
    ]
    write_dataset(
        output_root=Path("outputs/my-dataset"),
        source_root=Path("outputs/source-dataset"),
        source_info=source_info_dict,
        episodes=episodes,
        robot_type="bi_piper_follower",
        joint_names=["left_shoulder_pan.pos", ...],
        fps=30,
    )
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from handumi.dataset.gripper import clip_retains_gripper_cycle, read_normalized
from handumi.dataset.jpeg import RIGHT_WRIST, jpeg_stats, read_episode_jpegs
from handumi.dataset.tabular import column_values, row_scalar

# ---------------------------------------------------------------------------
# Shared LeRobot v3.0 on-disk layout helpers
# ---------------------------------------------------------------------------

CHUNKS_SIZE = 1000


def chunk_and_file(index: int, chunks_size: int = CHUNKS_SIZE) -> tuple[int, int]:
    return index // chunks_size, index % chunks_size


def info_path(root: str | Path) -> Path:
    return Path(root) / "meta" / "info.json"


def load_info(root: str | Path) -> dict[str, Any]:
    path = info_path(root)
    with open(path) as fh:
        return json.load(fh)


def update_handumi_metadata(root: str | Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Merge HandUMI-specific metadata into ``meta/info.json``."""
    path = info_path(root)
    info = load_info(root)
    current = info.get("handumi", {})
    info["handumi"] = {
        **(current if isinstance(current, dict) else {}),
        **metadata,
    }
    with open(path, "w") as fh:
        json.dump(info, fh, indent=4)
        fh.write("\n")
    return info


def _derive_handumi_metadata(
    *,
    source_info: dict[str, Any],
    explicit: dict[str, Any] | None,
) -> dict[str, Any] | None:
    source_meta = source_info.get("handumi", {})
    if not isinstance(source_meta, dict):
        source_meta = {}
    merged = dict(source_meta)
    if explicit:
        merged.update(explicit)
    merged = _raw_only_metadata(merged)
    if not merged:
        return None
    source_semantics = source_meta.get("state_semantics")
    if source_semantics is not None and "tcp" not in str(source_semantics).lower():
        merged.setdefault("source_state_semantics", source_semantics)
    merged["derived_dataset"] = True
    return merged


def _raw_only_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Drop legacy state-schema labels while preserving calibration provenance."""
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        key_l = str(key).lower()
        value_l = str(value).lower()
        if key_l in {"tracking_schema", "state_semantics"} and "tcp" in value_l:
            continue
        clean[key] = value
    return clean


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


@dataclass
class EpisodeResult:
    """IK-solved data for one episode.

    Attributes
    ----------
    episode_index:
        Original episode index (used to locate the source video files).
    states:
        Joint angles at time *t*, shape ``(T, N_joints)`` float32.
        Already has the last frame removed (T = source_frames - 1).
    actions:
        Joint angles at time *t+1*, shape ``(T, N_joints)`` float32.
    task:
        Natural-language task description for this episode.
    source_episode_index:
        Episode index in the *source* dataset.  Defaults to ``episode_index``
        when the output dataset preserves the original numbering.
    """

    episode_index: int
    states: np.ndarray
    actions: np.ndarray
    task: str
    source_episode_index: int = -1
    calibration_id: int = -1
    source_kind: int = 0
    gripper_normalized: np.ndarray | None = None
    action_gripper_normalized: np.ndarray | None = None
    # 显式裁剪时记录源起始帧，源末帧对应最后一条动作标签。
    source_start_frame_index: int | None = None

    def __post_init__(self) -> None:
        if self.source_episode_index < 0:
            self.source_episode_index = self.episode_index


@dataclass(frozen=True)
class DatasetWriteResult:
    """以传入的输出回合号为键，记录实际写入的编号与 JPEG 读取错误。"""

    output_episode_indices: dict[int, int]
    image_errors: dict[int, str]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _compute_feature_stats(values: np.ndarray) -> dict[str, Any]:
    """Compute LeRobot-style statistics for a 2-D float array (frames × dim)."""
    flat = values.reshape(-1) if values.ndim == 1 else values.reshape(len(values), -1)
    if flat.ndim == 1:
        flat = flat[:, None]

    min_vals = flat.min(axis=0).tolist()
    max_vals = flat.max(axis=0).tolist()
    mean_vals = flat.mean(axis=0).tolist()
    std_vals = flat.std(axis=0).tolist()
    count = [int(len(flat))] * int(flat.shape[-1])
    q01 = np.percentile(flat, 1, axis=0).tolist()
    q10 = np.percentile(flat, 10, axis=0).tolist()
    q50 = np.percentile(flat, 50, axis=0).tolist()
    q90 = np.percentile(flat, 90, axis=0).tolist()
    q99 = np.percentile(flat, 99, axis=0).tolist()

    return {
        "min": min_vals,
        "max": max_vals,
        "mean": mean_vals,
        "std": std_vals,
        "count": count,
        "q01": q01,
        "q10": q10,
        "q50": q50,
        "q90": q90,
        "q99": q99,
    }


def _scalar_stats(values: np.ndarray) -> dict[str, Any]:
    """Stats for a 1-D scalar sequence (timestamp, frame_index, …)."""
    v = np.asarray(values, dtype=np.float64)
    return {
        "min": [float(v.min())],
        "max": [float(v.max())],
        "mean": [float(v.mean())],
        "std": [float(v.std())],
        "count": [int(len(v))],
        "q01": [float(np.percentile(v, 1))],
        "q10": [float(np.percentile(v, 10))],
        "q50": [float(np.percentile(v, 50))],
        "q90": [float(np.percentile(v, 90))],
        "q99": [float(np.percentile(v, 99))],
    }


def _video_default_stats(shape: list[int]) -> dict[str, Any]:
    """Default statistics for a video feature with pixel values in [0, 1]."""
    c = shape[2] if len(shape) == 3 else 1
    return {
        "min": [[[0.0]] * c],
        "max": [[[1.0]] * c],
        "mean": [[[0.5]] * c],
        "std": [[[0.0]] * c],
        "count": [1],
        "q01": [[[0.0]] * c],
        "q10": [[[0.1]] * c],
        "q50": [[[0.5]] * c],
        "q90": [[[0.9]] * c],
        "q99": [[[1.0]] * c],
    }


def _build_info_json(
    *,
    robot_type: str,
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    fps: int,
    joint_names: list[str],
    video_features: dict[str, Any],
    handumi_metadata: dict[str, Any] | None = None,
    chunks_size: int = CHUNKS_SIZE,
) -> dict[str, Any]:
    """Build the ``info.json`` dict for a new LeRobot dataset."""

    n = len(joint_names)
    state_action_feature = {
        "dtype": "float32",
        "shape": [n],
        "names": joint_names,
    }

    features: dict[str, Any] = {
        "action": state_action_feature,
        "observation.state": state_action_feature,
    }
    features.update(video_features)
    features["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    features["frame_index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["episode_index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["task_index"] = {"dtype": "int64", "shape": [1], "names": None}
    features["calibration_id"] = {"dtype": "int64", "shape": [1], "names": None}
    features["source_kind"] = {
        "dtype": "int64",
        "shape": [1],
        "names": ["converted=0, teleop=1, unknown=-1"],
    }

    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_type,
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "chunks_size": chunks_size,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "fps": fps,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    if handumi_metadata:
        info["handumi"] = handumi_metadata
    return info


def _build_stats_json(
    *,
    all_states: np.ndarray,
    all_actions: np.ndarray,
    all_timestamps: np.ndarray,
    all_frame_indices: np.ndarray,
    all_episode_indices: np.ndarray,
    all_global_indices: np.ndarray,
    all_task_indices: np.ndarray,
    all_calibration_ids: np.ndarray,
    all_source_kinds: np.ndarray,
    video_features: dict[str, Any],
) -> dict[str, Any]:
    """Compute global statistics across all episodes."""

    stats: dict[str, Any] = {}

    for key, vals in (
        ("observation.state", all_states),
        ("action", all_actions),
    ):
        stats[key] = _compute_feature_stats(vals)

    for key, vals in (
        ("timestamp", all_timestamps),
        ("frame_index", all_frame_indices),
        ("episode_index", all_episode_indices),
        ("index", all_global_indices),
        ("task_index", all_task_indices),
        ("calibration_id", all_calibration_ids),
        ("source_kind", all_source_kinds),
    ):
        stats[key] = _scalar_stats(vals)

    for video_key, feat in video_features.items():
        stats[video_key] = _video_default_stats(feat["shape"])

    return stats


# ---------------------------------------------------------------------------
# Episodes parquet helpers
# ---------------------------------------------------------------------------


def _episode_parquet_row(
    *,
    ep: EpisodeResult,
    episode_length: int,
    dataset_from_index: int,
    dataset_to_index: int,
    fps: int,
    video_keys: list[str],
    source_video_refs: dict[int, dict[str, dict[str, float | int]]],
    chunks_size: int = CHUNKS_SIZE,
) -> dict[str, Any]:
    """Build one row for the episodes meta parquet."""

    chunk_idx, file_idx = chunk_and_file(ep.episode_index, chunks_size)
    meta_chunk_idx, meta_file_idx = chunk_and_file(ep.episode_index, chunks_size)

    row: dict[str, Any] = {
        "episode_index": ep.episode_index,
        "source_episode_index": ep.source_episode_index,
        "tasks": [ep.task],
        "length": episode_length,
        "data/chunk_index": chunk_idx,
        "data/file_index": file_idx,
        "dataset_from_index": dataset_from_index,
        "dataset_to_index": dataset_to_index,
    }

    if ep.source_start_frame_index is not None:
        row["source_start_frame_index"] = ep.source_start_frame_index
        row["source_end_frame_index"] = ep.source_start_frame_index + episode_length

    for vk in video_keys:
        source_ref = source_video_refs.get(ep.source_episode_index, {}).get(vk)
        if source_ref is None:
            src_chunk, src_file = chunk_and_file(ep.source_episode_index, chunks_size)
            from_ts = 0.0
            to_ts = float(episode_length) / fps
        else:
            src_chunk = int(source_ref["chunk_index"])
            src_file = int(source_ref["file_index"])
            from_ts = float(source_ref["from_timestamp"])
            to_ts = min(
                float(source_ref["to_timestamp"]),
                from_ts + float(episode_length) / fps,
            )
        row[f"videos/{vk}/chunk_index"] = src_chunk
        row[f"videos/{vk}/file_index"] = src_file
        row[f"videos/{vk}/from_timestamp"] = from_ts
        row[f"videos/{vk}/to_timestamp"] = to_ts

    row["meta/episodes/chunk_index"] = meta_chunk_idx
    row["meta/episodes/file_index"] = meta_file_idx

    for col_prefix, data in (
        ("observation.state", ep.states),
        ("action", ep.actions),
    ):
        ep_stats = _compute_feature_stats(data)
        for stat_name, val in ep_stats.items():
            row[f"stats/{col_prefix}/{stat_name}"] = val

    ts_arr = np.arange(episode_length, dtype=np.float32) / fps
    fi_arr = np.arange(episode_length, dtype=np.int64)
    ei_arr = np.full(episode_length, ep.episode_index, dtype=np.int64)
    gi_arr = np.arange(dataset_from_index, dataset_to_index, dtype=np.int64)
    ti_arr = np.zeros(episode_length, dtype=np.int64)
    ci_arr = np.full(episode_length, ep.calibration_id, dtype=np.int64)
    sk_arr = np.full(episode_length, ep.source_kind, dtype=np.int64)

    for col_prefix, arr in (
        ("timestamp", ts_arr),
        ("frame_index", fi_arr),
        ("episode_index", ei_arr),
        ("index", gi_arr),
        ("task_index", ti_arr),
        ("calibration_id", ci_arr),
        ("source_kind", sk_arr),
    ):
        ep_stats = _scalar_stats(arr)
        for stat_name, val in ep_stats.items():
            row[f"stats/{col_prefix}/{stat_name}"] = val

    return row


# ---------------------------------------------------------------------------
# Video copy helpers
# ---------------------------------------------------------------------------


def _load_source_video_refs(
    source_root: Path,
    video_keys: list[str],
) -> dict[int, dict[str, dict[str, float | int]]]:
    """Load per-episode video file/range references from LeRobot metadata."""
    refs: dict[int, dict[str, dict[str, float | int]]] = {}
    episode_files = sorted((source_root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    for path in episode_files:
        frame = pd.read_parquet(path)
        for _, row in frame.iterrows():
            episode_index = int(row_scalar(row, "episode_index"))
            episode_refs = refs.setdefault(episode_index, {})
            for key in video_keys:
                prefix = f"videos/{key}"
                required = (
                    f"{prefix}/chunk_index",
                    f"{prefix}/file_index",
                    f"{prefix}/from_timestamp",
                    f"{prefix}/to_timestamp",
                )
                if not all(column in frame.columns for column in required):
                    continue
                episode_refs[key] = {
                    "chunk_index": int(row_scalar(row, required[0])),
                    "file_index": int(row_scalar(row, required[1])),
                    "from_timestamp": float(row_scalar(row, required[2])),
                    "to_timestamp": float(row_scalar(row, required[3])),
                }
    return refs


def _copy_video_files(
    *,
    source_root: Path,
    output_root: Path,
    video_keys: list[str],
    episodes: list[EpisodeResult],
    source_video_refs: dict[int, dict[str, dict[str, float | int]]],
    chunks_size: int = CHUNKS_SIZE,
) -> tuple[int, int]:
    """Copy video files from source to output root."""

    copied = 0
    missing = 0

    requested: set[tuple[str, int, int]] = set()
    for ep in episodes:
        for vk in video_keys:
            source_ref = source_video_refs.get(ep.source_episode_index, {}).get(vk)
            if source_ref is None:
                src_chunk, src_file = chunk_and_file(
                    ep.source_episode_index,
                    chunks_size,
                )
            else:
                src_chunk = int(source_ref["chunk_index"])
                src_file = int(source_ref["file_index"])
            requested.add((vk, src_chunk, src_file))

    for vk, src_chunk, src_file in sorted(requested):
        src_path = (
            source_root
            / "videos"
            / vk
            / f"chunk-{src_chunk:03d}"
            / f"file-{src_file:03d}.mp4"
        )
        dst_path = (
            output_root
            / "videos"
            / vk
            / f"chunk-{src_chunk:03d}"
            / f"file-{src_file:03d}.mp4"
        )
        if not src_path.exists():
            missing += 1
            print(
                f"  WARNING: missing source video {src_path.relative_to(source_root)}",
                flush=True,
            )
            continue
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if not dst_path.exists():
            shutil.copy2(src_path, dst_path)
            copied += 1

    return copied, missing


def _load_existing_episode_results(root: Path) -> list[EpisodeResult]:
    """Load already-written vector episodes for ``--resume`` workflows."""

    root = Path(root)
    episodes_dir = root / "meta" / "episodes"
    tasks_path = root / "meta" / "tasks.parquet"
    if not episodes_dir.exists() or not tasks_path.exists():
        return []

    tasks_df = pd.read_parquet(tasks_path)
    task_by_index = {
        int(row_scalar(row, "task_index")): str(task)
        for task, row in tasks_df.iterrows()
    }

    results: list[EpisodeResult] = []
    for meta_path in sorted(episodes_dir.glob("chunk-*/*.parquet")):
        meta_df = pd.read_parquet(meta_path)
        for _, row in meta_df.sort_values("episode_index").iterrows():
            episode_index = int(row_scalar(row, "episode_index"))
            data_path = (
                root
                / "data"
                / f"chunk-{int(row_scalar(row, 'data/chunk_index')):03d}"
                / f"file-{int(row_scalar(row, 'data/file_index')):03d}.parquet"
            )
            data = pd.read_parquet(data_path)
            task_index = int(data["task_index"].iloc[0]) if len(data) else 0
            calibration_id = (
                int(data["calibration_id"].iloc[0])
                if "calibration_id" in data and len(data)
                else -1
            )
            source_kind = (
                int(data["source_kind"].iloc[0])
                if "source_kind" in data and len(data)
                else -1
            )
            results.append(
                EpisodeResult(
                    episode_index=episode_index,
                    source_episode_index=int(
                        row_scalar(row, "source_episode_index", episode_index)
                    ),
                    states=np.stack(column_values(data, "observation.state")).astype(
                        np.float32
                    ),
                    actions=np.stack(column_values(data, "action")).astype(np.float32),
                    task=task_by_index.get(task_index, "task"),
                    calibration_id=calibration_id,
                    source_kind=source_kind,
                    source_start_frame_index=(
                        int(row["source_start_frame_index"])
                        if pd.notna(row.get("source_start_frame_index"))
                        else None
                    ),
                )
            )
    return sorted(results, key=lambda ep: ep.episode_index)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _write_jpeg_parquet(path: Path, data: pd.DataFrame, jpegs: list[bytes]) -> None:
    """追加 LeRobot 原生图像列，并将 JPEG 字节和 Hugging Face 类型一同写入。"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Features, Image

    image = Image()
    frames = pa.array([{"bytes": jpeg, "path": None} for jpeg in jpegs], type=image.pa_type)
    table = pa.Table.from_pandas(data, preserve_index=False).append_column(RIGHT_WRIST, frames)
    features = Features.from_arrow_schema(table.schema)
    features[RIGHT_WRIST] = image
    pq.write_table(table.replace_schema_metadata(features.arrow_schema.metadata), path)


def write_dataset(
    *,
    output_root: Path,
    source_root: Path,
    source_info: dict[str, Any],
    episodes: list[EpisodeResult],
    robot_type: str,
    joint_names: list[str],
    fps: int,
    handumi_metadata: dict[str, Any] | Callable[[DatasetWriteResult], dict[str, Any]] | None = None,
    chunks_size: int = CHUNKS_SIZE,
    resume: bool = False,
    skip_invalid_jpegs: bool = False,
    image_jobs: int = 1,
) -> DatasetWriteResult:
    """将 IK 回合及对应的源图像写入 LeRobot v3，覆盖输出目录中同名文件。

    已选帧的内嵌 JPEG 按源序复制。视频源沿用源文件，并把回合引用截到已选帧。
    启用 ``skip_invalid_jpegs`` 时跳过 JPEG 读取或校验失败的回合，对成功回合连续编号。
    若 JPEG 回合全部失败，仅返回错误信息。输出写入异常由调用方处理。
    ``handumi_metadata`` 可通过回调按实际写入的回合生成附加元数据。
    ``fps`` 的单位为帧/秒，``chunks_size`` 为每个分片目录的最大文件数。
    ``image_jobs`` 为并行读取 JPEG 及计算图像统计的回合数，数据仍按回合顺序写入。
    """

    output_root = Path(output_root)
    source_root = Path(source_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if resume:
        existing = _load_existing_episode_results(output_root)
        if existing:
            offset = len(existing)
            episodes = [
                replace(ep, episode_index=offset + i)
                for i, ep in enumerate(episodes)
            ]
            episodes = [*existing, *episodes]

    # 媒体列沿用源规格，图像数据按保留帧写入，视频数据通过回合引用定位。
    source_features = source_info.get("features", {})
    camera = source_features.get(RIGHT_WRIST, {})
    jpeg_feature = camera if camera.get("dtype") == "image" else None
    skip_invalid_jpegs = skip_invalid_jpegs and jpeg_feature is not None
    if image_jobs < 1:
        raise ValueError("image_jobs 必须大于零")
    if jpeg_feature is None and any(ep.source_start_frame_index is not None for ep in episodes):
        raise ValueError("带源帧裁剪的回合需要内嵌 JPEG")
    video_features: dict[str, Any] = {
        k: v
        for k, v in source_features.items()
        if v.get("dtype") == "video"
    }
    video_keys = list(video_features.keys())
    source_video_refs = _load_source_video_refs(source_root, video_keys)

    # ------------------------------------------------------------------
    # 1. Write data parquet (one per episode)
    # ------------------------------------------------------------------
    all_states_list: list[np.ndarray] = []
    all_actions_list: list[np.ndarray] = []
    all_timestamps_list: list[np.ndarray] = []
    all_frame_indices_list: list[np.ndarray] = []
    all_episode_indices_list: list[np.ndarray] = []
    all_global_indices_list: list[np.ndarray] = []
    all_task_indices_list: list[np.ndarray] = []
    all_calibration_ids_list: list[np.ndarray] = []
    all_source_kinds_list: list[np.ndarray] = []

    # JPEG 回合可能被拒收，按实际写入顺序为其任务分配索引。
    task_to_idx: dict[str, int] = {}
    if not skip_invalid_jpegs:
        task_to_idx = {
            task: i for i, task in enumerate(dict.fromkeys(ep.task for ep in episodes))
        }

    global_frame_cursor = 0
    episode_rows: list[dict[str, Any]] = []
    image_episode_stats: list[dict[str, dict[str, np.ndarray]]] = []
    written_episodes: list[EpisodeResult] = []
    output_episode_indices: dict[int, int] = {}
    image_errors: dict[int, str] = {}

    def prepare_images(ep: EpisodeResult) -> tuple[list[bytes] | None, dict, Exception | None]:
        """验证裁剪开合和 JPEG 数据，返回帧、图像统计或错误。"""
        length = len(ep.states)
        if jpeg_feature is None or not length:
            return None, {}, None
        try:
            start = ep.source_start_frame_index
            if start is not None:
                from handumi.dataset.reader import load_local_episode_state_table

                loaded = load_local_episode_state_table(
                    source_root, ep.source_episode_index, source="observation.state",
                )
                if loaded is None:
                    raise ValueError("无法读取裁剪回合的源夹爪开度")
                metadata = loaded[0]["handumi"]
                openings = read_normalized(loaded[2], metadata)
                active_sides = metadata.get("active_sides", ["left", "right"])
                if openings is None or not active_sides or not all(
                    clip_retains_gripper_cycle(
                        openings[:, ("left", "right").index(side)], start=start, end=start + length,
                    )
                    for side in active_sides
                ):
                    raise ValueError("裁剪片段须保留有效的闭合和重新张开")
            offset = start or 0
            jpegs = read_episode_jpegs(source_root, ep.source_episode_index)[offset:offset + length]
            if len(jpegs) != length:
                raise ValueError(f"源回合 {ep.source_episode_index} 的 JPEG 帧少于 IK 样本")
            return jpegs, jpeg_stats(jpegs, jpeg_feature["shape"]), None
        except (OSError, ValueError, TypeError, KeyError) as error:
            return None, {}, error

    def prepared_episodes() -> Iterator[tuple[EpisodeResult, tuple[list[bytes] | None, dict, Exception | None]]]:
        """每批最多同时保留 image_jobs 个回合的 JPEG，按输入顺序交付。"""
        if image_jobs == 1 or jpeg_feature is None:
            for ep in episodes:
                yield ep, prepare_images(ep)
            return
        with ThreadPoolExecutor(max_workers=image_jobs) as pool:
            for start in range(0, len(episodes), image_jobs):
                batch = episodes[start:start + image_jobs]
                yield from zip(batch, pool.map(prepare_images, batch), strict=True)

    for ep, (jpegs, episode_image_stats, image_error) in prepared_episodes():
        T = len(ep.states)
        assert T == len(ep.actions), "states and actions must have the same length"
        if T == 0:
            continue

        requested_episode_index = ep.episode_index
        if image_error is not None:
            if not skip_invalid_jpegs:
                raise image_error
            image_errors[requested_episode_index] = str(image_error) or type(image_error).__name__
            continue
        if skip_invalid_jpegs:
            ep = replace(ep, episode_index=len(written_episodes))

        chunk_idx, file_idx = chunk_and_file(ep.episode_index, chunks_size)
        data_dir = output_root / "data" / f"chunk-{chunk_idx:03d}"
        data_dir.mkdir(parents=True, exist_ok=True)

        timestamps = np.arange(T, dtype=np.float32) / fps
        frame_indices = np.arange(T, dtype=np.int64)
        episode_indices = np.full(T, ep.episode_index, dtype=np.int64)
        global_indices = np.arange(
            global_frame_cursor, global_frame_cursor + T, dtype=np.int64
        )
        task_idx_val = task_to_idx.setdefault(ep.task, len(task_to_idx))
        task_indices = np.full(T, task_idx_val, dtype=np.int64)
        calibration_ids = np.full(T, ep.calibration_id, dtype=np.int64)
        source_kinds = np.full(T, ep.source_kind, dtype=np.int64)

        rows = {
            "observation.state": list(ep.states),
            "action": list(ep.actions),
            "timestamp": timestamps,
            "frame_index": frame_indices,
            "episode_index": episode_indices,
            "index": global_indices,
            "task_index": task_indices,
            "calibration_id": calibration_ids,
            "source_kind": source_kinds,
        }
        if ep.gripper_normalized is not None:
            openings = np.asarray(ep.gripper_normalized, dtype=np.float32)
            if openings.shape != (T, 2) or not np.isfinite(openings).all() or np.any((openings < 0) | (openings > 1)):
                raise ValueError("转换后开度必须为有限的 (T,2) 归一化数值")
            for index, side in enumerate(("left", "right")):
                prefix = f"observation.gripper.{side}"
                rows[f"{prefix}.normalized"] = openings[:, index]
                rows[f"{prefix}.valid"] = np.full(T, int(side in source_info.get("handumi", {}).get("active_sides", ["left", "right"])), dtype=np.int64)
        if ep.action_gripper_normalized is not None:
            action_openings = np.asarray(ep.action_gripper_normalized, dtype=np.float32)
            if action_openings.shape != (T, 2) or not np.isfinite(action_openings).all() or np.any((action_openings < 0) | (action_openings > 1)):
                raise ValueError("下一帧开度必须为有限的 (T,2) 归一化数值")
            for index, side in enumerate(("left", "right")):
                rows[f"action.gripper.{side}.normalized"] = action_openings[:, index]
        df = pd.DataFrame(rows)
        data_path = data_dir / f"file-{file_idx:03d}.parquet"
        if jpegs is None:
            df.to_parquet(data_path, index=False)
        else:
            _write_jpeg_parquet(data_path, df, jpegs)
            image_episode_stats.append({RIGHT_WRIST: episode_image_stats})

        # Accumulate for global stats
        all_states_list.append(ep.states)
        all_actions_list.append(ep.actions)
        all_timestamps_list.append(timestamps)
        all_frame_indices_list.append(frame_indices)
        all_episode_indices_list.append(episode_indices)
        all_global_indices_list.append(global_indices)
        all_task_indices_list.append(task_indices)
        all_calibration_ids_list.append(calibration_ids)
        all_source_kinds_list.append(source_kinds)

        episode_row = _episode_parquet_row(
            ep=ep,
            episode_length=T,
            dataset_from_index=global_frame_cursor,
            dataset_to_index=global_frame_cursor + T,
            fps=fps,
            video_keys=video_keys,
            source_video_refs=source_video_refs,
            chunks_size=chunks_size,
        )
        episode_row.update({
            f"stats/{RIGHT_WRIST}/{key}": value.tolist()
            for key, value in episode_image_stats.items()
        })
        episode_rows.append(episode_row)

        written_episodes.append(ep)
        output_episode_indices[requested_episode_index] = ep.episode_index
        global_frame_cursor += T

    result = DatasetWriteResult(output_episode_indices, image_errors)
    if skip_invalid_jpegs:
        if not written_episodes:
            return result
        episodes = written_episodes

    total_frames = global_frame_cursor
    total_episodes = len(episode_rows)
    total_tasks = len(task_to_idx)

    # ------------------------------------------------------------------
    # 2. Write meta/tasks.parquet
    # ------------------------------------------------------------------
    meta_dir = output_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    tasks_df = pd.DataFrame(
        {"task_index": list(task_to_idx.values())},
        index=pd.Index(list(task_to_idx.keys()), name="task"),
    )
    tasks_df.to_parquet(meta_dir / "tasks.parquet")

    # ------------------------------------------------------------------
    # 3. Write meta/episodes parquet (chunked)
    # ------------------------------------------------------------------
    episodes_meta_df = pd.DataFrame(episode_rows)
    # Group by meta chunk
    for meta_chunk_idx in range(
        math.ceil(total_episodes / chunks_size) if total_episodes > 0 else 1
    ):
        start = meta_chunk_idx * chunks_size
        end = min(start + chunks_size, total_episodes)
        chunk_df = episodes_meta_df.iloc[start:end]
        ep_dir = meta_dir / "episodes" / f"chunk-{meta_chunk_idx:03d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        chunk_df.to_parquet(ep_dir / "file-000.parquet", index=False)

    # ------------------------------------------------------------------
    # 4. Write meta/info.json
    # ------------------------------------------------------------------
    if callable(handumi_metadata):
        handumi_metadata = handumi_metadata(result)
    output_handumi_metadata = _derive_handumi_metadata(
        source_info=source_info,
        explicit=handumi_metadata,
    )
    info = _build_info_json(
        robot_type=robot_type,
        total_episodes=total_episodes,
        total_frames=total_frames,
        total_tasks=total_tasks,
        fps=fps,
        joint_names=joint_names,
        video_features=video_features,
        handumi_metadata=output_handumi_metadata,
        chunks_size=chunks_size,
    )
    if jpeg_feature is not None:
        info["features"][RIGHT_WRIST] = jpeg_feature
        if not video_keys:
            info["video_path"] = None
    if any(ep.gripper_normalized is not None for ep in episodes):
        if not all(ep.gripper_normalized is not None for ep in episodes):
            raise ValueError("同一输出数据集不能混合有开度与无开度片段")
        for side in ("left", "right"):
            for suffix, dtype in (("normalized", "float32"), ("valid", "int64")):
                info["features"][f"observation.gripper.{side}.{suffix}"] = {"dtype": dtype, "shape": [1], "names": None}
    if any(ep.action_gripper_normalized is not None for ep in episodes):
        if not all(ep.action_gripper_normalized is not None for ep in episodes):
            raise ValueError("转换结果缺少一致的下一帧开度")
        for side in ("left", "right"):
            info["features"][f"action.gripper.{side}.normalized"] = {"dtype": "float32", "shape": [1], "names": None}
    with open(meta_dir / "info.json", "w") as fh:
        json.dump(info, fh, indent=4)

    # ------------------------------------------------------------------
    # 5. Write meta/stats.json
    # ------------------------------------------------------------------
    if all_states_list:
        all_states = np.concatenate(all_states_list, axis=0)
        all_actions = np.concatenate(all_actions_list, axis=0)
        all_timestamps = np.concatenate(all_timestamps_list)
        all_frame_indices = np.concatenate(all_frame_indices_list)
        all_episode_indices = np.concatenate(all_episode_indices_list)
        all_global_indices = np.concatenate(all_global_indices_list)
        all_task_indices = np.concatenate(all_task_indices_list)
        all_calibration_ids = np.concatenate(all_calibration_ids_list)
        all_source_kinds = np.concatenate(all_source_kinds_list)

        stats = _build_stats_json(
            all_states=all_states,
            all_actions=all_actions,
            all_timestamps=all_timestamps,
            all_frame_indices=all_frame_indices,
            all_episode_indices=all_episode_indices,
            all_global_indices=all_global_indices,
            all_task_indices=all_task_indices,
            all_calibration_ids=all_calibration_ids,
            all_source_kinds=all_source_kinds,
            video_features=video_features,
        )
        if image_episode_stats:
            from lerobot.datasets.compute_stats import aggregate_stats

            global_image_stats = aggregate_stats(image_episode_stats)[RIGHT_WRIST]
            stats[RIGHT_WRIST] = {
                key: value.tolist() for key, value in global_image_stats.items()
            }
        if episodes and all(ep.gripper_normalized is not None for ep in episodes):
            openings = np.concatenate([ep.gripper_normalized for ep in episodes])
            for index, side in enumerate(("left", "right")):
                stats[f"observation.gripper.{side}.normalized"] = _compute_feature_stats(openings[:, index:index+1])
                valid = np.full((len(openings), 1), int(side in source_info.get("handumi", {}).get("active_sides", ["left", "right"])))
                stats[f"observation.gripper.{side}.valid"] = _compute_feature_stats(valid)
        if episodes and all(ep.action_gripper_normalized is not None for ep in episodes):
            action_openings = np.concatenate([ep.action_gripper_normalized for ep in episodes])
            for index, side in enumerate(("left", "right")):
                stats[f"action.gripper.{side}.normalized"] = _compute_feature_stats(action_openings[:, index:index+1])
        with open(meta_dir / "stats.json", "w") as fh:
            json.dump(stats, fh, indent=4)

    # ------------------------------------------------------------------
    # 6. Copy video files from source
    # ------------------------------------------------------------------
    copied_videos, missing_videos = _copy_video_files(
        source_root=source_root,
        output_root=output_root,
        video_keys=video_keys,
        episodes=episodes,
        source_video_refs=source_video_refs,
        chunks_size=chunks_size,
    )

    print(
        f"Dataset written to {output_root}\n"
        f"  Episodes: {total_episodes}  Frames: {total_frames}  "
        f"Tasks: {total_tasks}  Video keys: {len(video_keys)}  "
        f"Video files copied: {copied_videos}"
    )
    if missing_videos:
        print(
            f"  WARNING: {missing_videos} video file(s) missing in source. "
            "Reload the source dataset with handumi.dataset.open_dataset "
            "(videos are always downloaded).",
            flush=True,
        )
    return result
