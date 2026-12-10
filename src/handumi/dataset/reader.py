"""Read and cache LeRobot datasets via the upstream LeRobot reader."""

from __future__ import annotations

import stat
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from os import stat_result
from pathlib import Path
from typing import Any

import numpy as np

from handumi.dataset.raw import (
    HANDUMI_CAPTURE_SCHEMA,
    HANDUMI_STATE_SEMANTICS,
    HANDUMI_TRACKING_SCHEMA,
    TRACKING_VALIDITY_NAMES,
)
from handumi.dataset.writer import info_path, load_info


def _import_lerobot_dataset() -> Any:
    """Import LeRobotDataset, raising a diagnostic error on failure.

    ``lerobot`` itself may be installed while a *dependency* it pulls in
    transitively (e.g. torch, or one of torch's CUDA shared libraries) is
    missing or corrupted. Reporting that as "LeRobot is not installed" is
    misleading and sends users to re-run a command that won't fix anything,
    so we only use that message when lerobot truly can't be found.
    """
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name == "lerobot":
            raise RuntimeError(
                "LeRobot is not installed. Install project dependencies with: uv sync"
            ) from exc
        raise RuntimeError(
            "LeRobot is installed but failed to import, most likely because one "
            "of its dependencies (e.g. torch or a CUDA shared library) is "
            f"missing or corrupted: {exc!r}. Try: uv sync --reinstall"
        ) from exc
    return LeRobotDataset


def dataset_root_from_repo_id(repo_id: str) -> Path:
    """Default local cache directory for a Hugging Face dataset repo id."""
    repo_name = repo_id.rstrip("/").split("/")[-1]
    if not repo_name:
        raise ValueError(f"Cannot derive dataset root from repo id {repo_id!r}.")
    return Path("outputs/datasets") / repo_name


@dataclass(frozen=True)
class DatasetRef:
    """Pointer to a LeRobot dataset on disk and/or on the Hugging Face Hub."""

    repo_id: str
    root: Path
    revision: str = "main"

    @classmethod
    def from_repo_id(
        cls,
        repo_id: str,
        *,
        root: str | Path | None = None,
        revision: str = "main",
    ) -> DatasetRef:
        resolved_root = (
            Path(root) if root is not None else dataset_root_from_repo_id(repo_id)
        )
        return cls(repo_id=repo_id, root=resolved_root, revision=revision)


@dataclass(frozen=True)
class DatasetDownloadResult:
    """Summary of a downloaded or loaded LeRobot dataset."""

    repo_id: str
    root: Path
    num_episodes: int
    num_frames: int
    fps: int
    features: tuple[str, ...]


@dataclass(frozen=True)
class RawEpisode:
    """Raw state plus derived diagnostics for one compact HandUMI episode."""

    states: np.ndarray
    fps: float
    signals: dict[str, np.ndarray]


def handumi_metadata(info_or_root: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Return HandUMI-specific metadata from an ``info.json`` dict or dataset root."""
    info = (
        load_info(info_or_root) if not isinstance(info_or_root, dict) else info_or_root
    )
    meta = info.get("handumi", {})
    return dict(meta) if isinstance(meta, dict) else {}


def recording_device(info_or_root: dict[str, Any] | str | Path) -> str | None:
    """Return the tracking device recorded in ``meta/info.json``, if available."""
    value = handumi_metadata(info_or_root).get("recording_device")
    return str(value) if value is not None else None


def validate_raw_state_metadata(info_or_root: dict[str, Any] | str | Path) -> None:
    """Require the single current HandUMI layout stored in LeRobot v3."""
    meta = handumi_metadata(info_or_root)
    semantics = str(meta.get("state_semantics", ""))
    tracking_schema = str(meta.get("tracking_schema", ""))
    capture_schema = str(meta.get("capture_schema", ""))
    expected = {
        "tracking_schema": HANDUMI_TRACKING_SCHEMA,
        "capture_schema": HANDUMI_CAPTURE_SCHEMA,
        "state_semantics": HANDUMI_STATE_SEMANTICS,
    }
    actual = {
        "tracking_schema": tracking_schema,
        "capture_schema": capture_schema,
        "state_semantics": semantics,
    }
    if capture_schema == "synchronized_sources_v2":
        expected["capture_schema"] = capture_schema
        grippers = meta.get("sources", {}).get("gripper", {})
        for side in meta.get("active_sides", []):
            entry = grippers.get(side, {})
            if not entry.get("enabled") or not entry.get("normalized_available") or "width_available" not in entry:
                raise ValueError("新版数据缺少夹爪能力声明")
        if not meta.get("active_sides"):
            raise ValueError("新版数据必须声明活动侧")
    if actual != expected:
        raise ValueError(
            "Unsupported HandUMI raw layout. Re-record with the current "
            f"`handumi record`. Expected {expected}, got {actual}."
        )


def load_raw_episode_states(
    ref: DatasetRef | None = None,
    *,
    repo_id: str | None = None,
    root: str | Path | None = None,
    episode: int,
    source: str = "observation.state",
    revision: str | None = None,
) -> tuple[np.ndarray, float]:
    """Load one raw 16D HandUMI episode column as ``(states, fps)``."""
    loaded = load_raw_episode(
        ref,
        repo_id=repo_id,
        root=root,
        episode=episode,
        source=source,
        revision=revision,
    )
    return loaded.states, loaded.fps


_LOCAL_READ_LOCK = threading.Lock()
_INFO_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_EPISODE_INDEX_CACHE: OrderedDict[
    tuple[str, tuple[tuple[str, int, int], ...]],
    dict[int, tuple[int, int, int]],
] = OrderedDict()
_DATA_TABLE_CACHE: OrderedDict[
    tuple[str, int, int],
    tuple[Any, dict[int, tuple[int, int] | None]],
] = OrderedDict()
_MAX_INFO_CACHE = 16
_MAX_EPISODE_INDEX_CACHE = 16
_MAX_DATA_TABLE_CACHE = 8


class _ArrowEpisodeTable:
    """将切片后的 PyArrow 表适配为与 ``hf_dataset`` 兼容的列访问接口。"""

    def __init__(self, table: Any) -> None:
        self.data = table
        self.column_names: list[str] = list(table.column_names)

    def __getitem__(self, key: str) -> np.ndarray:
        import pyarrow as pa

        column = self.data.column(key)
        values = column.to_numpy(zero_copy_only=False)
        if (
            pa.types.is_list(column.type)
            or pa.types.is_large_list(column.type)
            or pa.types.is_fixed_size_list(column.type)
            or (len(values) > 0 and isinstance(values[0], np.ndarray))
        ):
            if len(values) == 0:
                return np.empty((0,), dtype=np.float32)
            return np.stack(values)
        return values


def _cache_put(cache: OrderedDict, key: Any, value: Any, limit: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def _cached_local_info(root: Path) -> dict[str, Any] | None:
    path = info_path(root)
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    with _LOCAL_READ_LOCK:
        cached = _INFO_CACHE.get(key)
        if cached is not None:
            _INFO_CACHE.move_to_end(key)
            return cached
    try:
        info = load_info(root)
    except (OSError, ValueError):
        return None
    with _LOCAL_READ_LOCK:
        _cache_put(_INFO_CACHE, key, info, _MAX_INFO_CACHE)
    return info


def _load_local_episode_index(root: Path) -> dict[int, tuple[int, int, int]] | None:
    """读取并缓存本地 ``meta/episodes`` 中的数据分片与长度索引。"""
    import pyarrow.parquet as pq

    episodes_dir = root / "meta" / "episodes"
    if not episodes_dir.is_dir():
        return None
    files = sorted(episodes_dir.glob("chunk-*/*.parquet"))
    if not files:
        return None
    try:
        signature = tuple(
            (str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size) for p in files
        )
    except OSError:
        return None
    cache_key = (str(root.resolve()), signature)
    with _LOCAL_READ_LOCK:
        cached = _EPISODE_INDEX_CACHE.get(cache_key)
        if cached is not None:
            _EPISODE_INDEX_CACHE.move_to_end(cache_key)
            return cached

    required = ("episode_index", "data/chunk_index", "data/file_index", "length")
    index_map: dict[int, tuple[int, int, int]] = {}
    for path in files:
        try:
            schema = pq.read_schema(path)
            if not all(col in schema.names for col in required):
                return None
            table = pq.read_table(path, columns=list(required))
        except Exception:
            return None
        ep_col = table.column("episode_index").to_pylist()
        chunk_col = table.column("data/chunk_index").to_pylist()
        file_col = table.column("data/file_index").to_pylist()
        len_col = table.column("length").to_pylist()
        for ep, chunk, file_idx, length in zip(ep_col, chunk_col, file_col, len_col, strict=True):
            index_map[int(ep)] = (int(chunk), int(file_idx), int(length))

    with _LOCAL_READ_LOCK:
        _cache_put(_EPISODE_INDEX_CACHE, cache_key, index_map, _MAX_EPISODE_INDEX_CACHE)
    return index_map


def _build_episode_spans(table: Any) -> dict[int, tuple[int, int] | None]:
    """为数据表内各回合计算连续行切片区间；不连续时标记为 None 以回退过滤。"""
    ep_ids = table.column("episode_index").to_numpy(zero_copy_only=False)
    spans: dict[int, tuple[int, int] | None] = {}
    if len(ep_ids) == 0:
        return spans
    # 利用相邻变化点一次提取所有连续片段，避免逐行 Python 遍历。
    changes = np.flatnonzero(ep_ids[1:] != ep_ids[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(ep_ids)]))
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        ep = int(ep_ids[start])
        if ep in spans:
            spans[ep] = None
        else:
            spans[ep] = (start, end - start)
    return spans


def _cached_data_table(
    data_path: Path, file_info: stat_result,
) -> tuple[Any, dict[int, tuple[int, int] | None]] | None:
    """按文件大小和修改时间缓存 Parquet 分片及其回合行区间索引。"""
    import pyarrow.parquet as pq

    key = (str(data_path), file_info.st_mtime_ns, file_info.st_size)
    with _LOCAL_READ_LOCK:
        cached = _DATA_TABLE_CACHE.get(key)
        if cached is not None:
            _DATA_TABLE_CACHE.move_to_end(key)
            return cached
    try:
        table = pq.read_table(data_path)
        if "episode_index" not in table.column_names:
            return None
        spans = _build_episode_spans(table)
    except Exception:
        return None
    entry = (table, spans)
    with _LOCAL_READ_LOCK:
        _cache_put(_DATA_TABLE_CACHE, key, entry, _MAX_DATA_TABLE_CACHE)
    return entry


def load_local_episode_table(
    root: str | Path,
    episode: int,
    *,
    columns: Sequence[str] | None = None,
    allow_missing_columns: bool = False,
) -> tuple[dict[str, Any], float, _ArrowEpisodeTable] | None:
    """投影读取本地单回合 Parquet，缺分片返回 None，可省略缺失的可选列。"""
    resolved_root = Path(root).resolve()
    info = _cached_local_info(resolved_root)
    if not isinstance(info, dict) or int(info.get("total_episodes", 0)) <= 0:
        return None
    index_map = _load_local_episode_index(resolved_root)
    if index_map is None or episode not in index_map:
        return None
    chunk_idx, file_idx, expected_length = index_map[episode]
    template = str(info.get("data_path") or "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    try:
        rel_path = template.format(chunk_index=chunk_idx, file_index=file_idx)
    except (KeyError, ValueError):
        rel_path = f"data/chunk-{chunk_idx:03d}/file-{file_idx:03d}.parquet"
    try:
        data_path = (resolved_root / rel_path).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("Could not resolve data_path inside the dataset root.") from exc
    # 用解析后的路径读取，确保元数据和分片符号链接均无法越出根目录。
    if data_path == resolved_root or not data_path.is_relative_to(resolved_root):
        raise ValueError("data_path must resolve inside the dataset root.")
    try:
        file_info = data_path.stat(follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(file_info.st_mode):
        raise ValueError("data_path must point to a regular Parquet file.")

    if columns is not None:
        import pyarrow.parquet as pq

        if allow_missing_columns:
            available = set(pq.read_schema(data_path).names)
            if "episode_index" not in available:
                return None
            columns = [column for column in columns if column in available]
        ep_table = pq.read_table(
            data_path, columns=list(columns), filters=[("episode_index", "=", episode)],
        )
    else:
        loaded = _cached_data_table(data_path, file_info)
        if loaded is None:
            return None
        table, spans = loaded
        if episode not in spans:
            return None
        span = spans[episode]
        if span is not None:
            ep_table = table.slice(*span)
        else:
            import pyarrow.compute as pc

            ep_table = table.filter(pc.equal(table.column("episode_index"), episode))
    if ep_table.num_rows == 0 or (expected_length > 0 and ep_table.num_rows != expected_length):
        return None
    fps = float(info.get("fps", 30) or 30)
    return info, fps, _ArrowEpisodeTable(ep_table)


def load_local_episode_state_table(
    root: Path, episode: int, *, source: str,
) -> tuple[dict[str, Any], float, _ArrowEpisodeTable] | None:
    """为回放和 IK 只读状态与夹爪对齐列，缺分片时让调用方回退到数据集读取器。"""
    from handumi.dataset.gripper import normalized_columns

    root = root.resolve()
    info = _cached_local_info(root)
    if not isinstance(info, dict):
        return None
    columns = list(dict.fromkeys((source, *normalized_columns(handumi_metadata(info)))))
    return load_local_episode_table(root, episode, columns=columns, allow_missing_columns=True)


def load_raw_episode(
    ref: DatasetRef | None = None,
    *,
    repo_id: str | None = None,
    root: str | Path | None = None,
    episode: int,
    source: str = "observation.state",
    revision: str | None = None,
    download_videos: bool = False,
) -> RawEpisode:
    """读取状态及非图像诊断列，避免在质检或 IK 时加载原始 JPEG。"""
    resolved = _resolve_ref(ref, repo_id=repo_id, root=root, revision=revision)
    local_loaded = None
    if not download_videos or _dataset_snapshot_ready(resolved.root):
        features = (_cached_local_info(resolved.root) or {}).get("features", {})
        if any(feature.get("dtype") == "image" for feature in features.values()):
            columns = [key for key, feature in features.items() if feature.get("dtype") not in {"image", "video"}]
            local_loaded = load_local_episode_table(resolved.root, episode, columns=columns)
        else:
            local_loaded = load_local_episode_table(resolved.root, episode)

    if local_loaded is not None:
        info, fps, table = local_loaded
    else:
        dataset = open_dataset(
            resolved,
            episode=episode,
            download_videos=download_videos,
        )
        info = getattr(getattr(dataset, "meta", None), "info", {})
        if not isinstance(info, dict):
            # LeRobot 0.6 解析为类型对象时会忽略扩展字段，应从原始文件读取。
            info = load_info(Path(dataset.root))
        fps = float(getattr(dataset, "fps", 30) or 30)
        table = dataset.hf_dataset
    validate_raw_state_metadata(info)
    metadata = handumi_metadata(info)
    if source not in table.column_names:
        raise ValueError(f"Dataset has no {source!r} feature.")
    states = np.asarray(table[source], dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != 16:
        width = states.shape[1] if states.ndim == 2 else states.shape
        raise ValueError(
            f"Expected raw HandUMI state width 16 in {source!r}, got {width}."
        )
    if len(states) == 0:
        raise ValueError(f"Episode {episode} is empty.")

    prefixes = (
        "observation.tracking.",
        "observation.feetech.",
        "observation.gripper.",
        "observation.camera.",
        "observation.sync.",
    )
    signals: dict[str, np.ndarray] = {}
    for key in table.column_names:
        if key != "observation.valid" and not key.startswith(prefixes):
            continue
        values = np.asarray(table[key])
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        signals[key] = values
    if metadata.get("capture_schema") == "synchronized_sources_v2":
        from handumi.dataset.gripper import read_normalized
        read_normalized(table, metadata)
    signals = normalize_raw_signals(states, signals, metadata=metadata)
    return RawEpisode(states=states, fps=fps, signals=signals)


def normalize_raw_signals(
    states: np.ndarray,
    signals: dict[str, np.ndarray],
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Derive diagnostics omitted from the single compact on-disk layout."""
    states = np.asarray(states, dtype=np.float32)
    frame_count = len(states)
    normalized = {key: np.asarray(value) for key, value in signals.items()}
    metadata = metadata or {}

    validity = normalized.get("observation.valid")
    expected_validity_shape = (frame_count, len(TRACKING_VALIDITY_NAMES))
    if validity is None or np.asarray(validity).shape != expected_validity_shape:
        shape = None if validity is None else np.asarray(validity).shape
        raise ValueError(
            "Current HandUMI layout requires observation.valid shape "
            f"{expected_validity_shape}, got {shape}."
        )

    workspace = normalized.get("observation.tracking.workspace_from_device_pose")
    device_hmd = normalized.get("observation.tracking.device_hmd_pose")
    if (
        "observation.tracking.hmd_pose" not in normalized
        and workspace is not None
        and device_hmd is not None
    ):
        workspace = np.asarray(workspace)
        device_hmd = np.asarray(device_hmd)
        if workspace.shape == device_hmd.shape == (frame_count, 7):
            normalized["observation.tracking.hmd_pose"] = np.stack(
                [
                    _compose_pose7(a, b)
                    for a, b in zip(workspace, device_hmd, strict=True)
                ]
            ).astype(np.float32)

    aligned = _frame_signal(
        normalized.get("observation.tracking.aligned_time_ns"), frame_count
    )
    device_time = _frame_signal(
        normalized.get("observation.tracking.device_time_ns"), frame_count
    )
    if (
        "observation.tracking.clock_offset_ns" not in normalized
        and aligned is not None
        and device_time is not None
    ):
        valid_clock = (aligned > 0) & (device_time > 0)
        normalized["observation.tracking.clock_offset_ns"] = np.where(
            valid_clock,
            aligned.astype(np.int64) - device_time.astype(np.int64),
            0,
        )

    _restore_enabled_signals(normalized, metadata, frame_count)
    _derive_source_timing(normalized, frame_count)
    return normalized


def _restore_enabled_signals(
    signals: dict[str, np.ndarray],
    metadata: dict[str, Any],
    frame_count: int,
) -> None:
    from handumi.config import dataset_active_sides

    active_sides = dataset_active_sides(metadata)
    for side in ("left", "right"):
        signals[f"observation.tracking.{side}_enabled"] = np.full(
            frame_count, int(side in active_sides), dtype=np.int64
        )
    sources = metadata.get("sources")
    if not isinstance(sources, dict):
        raise TypeError("Current HandUMI layout requires handumi.sources metadata.")

    for side, config in sources.get("gripper", {}).items():
        for flag in ("enabled", "width_available"):
            signals[f"observation.gripper.{side}.{flag}"] = np.full(frame_count, int(bool(config.get(flag))), dtype=np.int64)
    feetech = sources.get("feetech")
    if isinstance(feetech, dict) and "enabled" in feetech:
        signals.setdefault(
            "observation.feetech.enabled",
            np.full(frame_count, int(bool(feetech["enabled"])), dtype=np.int64),
        )

    cameras = sources.get("cameras")
    if not isinstance(cameras, dict):
        return
    for name, config in cameras.items():
        if not isinstance(config, dict) or "enabled" not in config:
            continue
        signals.setdefault(
            f"observation.camera.{name}.enabled",
            np.full(frame_count, int(bool(config["enabled"])), dtype=np.int64),
        )


def _derive_source_timing(
    signals: dict[str, np.ndarray], frame_count: int
) -> None:
    target = _frame_signal(
        signals.get("observation.sync.target_time_ns"), frame_count
    )
    record = _frame_signal(
        signals.get("observation.sync.record_time_ns"), frame_count
    )
    if target is None or record is None:
        return

    sources: dict[str, np.ndarray] = {}
    aligned = _frame_signal(
        signals.get("observation.tracking.aligned_time_ns"), frame_count
    )
    received = _frame_signal(
        signals.get("observation.tracking.pc_monotonic_ns"), frame_count
    )
    if aligned is not None:
        sources["observation.tracking"] = (
            aligned
            if received is None
            else np.where(aligned > 0, aligned, received)
        )

    for key, value in tuple(signals.items()):
        if not key.endswith(".sample_time_ns"):
            continue
        sample = _frame_signal(value, frame_count)
        if sample is not None:
            sources[key.removesuffix(".sample_time_ns")] = sample

    missing_value_ms = np.iinfo(np.int64).max / 1e6
    for prefix, sample in sources.items():
        missing = sample <= 0
        age_ms = np.where(missing, missing_value_ms, np.maximum(0, record - sample) / 1e6)
        sync_error_ms = np.where(
            missing,
            missing_value_ms,
            np.abs(sample - target) / 1e6,
        )
        signals.setdefault(f"{prefix}.age_ms", age_ms.astype(np.float32))
        signals.setdefault(
            f"{prefix}.sync_error_ms", sync_error_ms.astype(np.float32)
        )


def _frame_signal(value: Any, frame_count: int) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    return array.reshape(-1) if array.size == frame_count else None


def _compose_pose7(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(7)
    b = np.asarray(b, dtype=np.float64).reshape(7)
    qa = _normalize_quaternion(a[3:7])
    qb = _normalize_quaternion(b[3:7])
    vector = qa[:3]
    rotated = b[:3] + 2.0 * (
        qa[3] * np.cross(vector, b[:3])
        + np.cross(vector, np.cross(vector, b[:3]))
    )
    ax, ay, az, aw = qa
    bx, by, bz, bw = qb
    quaternion = _normalize_quaternion(
        np.array(
            [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ]
        )
    )
    return np.concatenate([a[:3] + rotated, quaternion])


def _normalize_quaternion(value: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return quaternion / norm


def _parse_episodes(value: str | None) -> list[int] | None:
    if value is None or value.strip() == "":
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _resolve_ref(
    ref: DatasetRef | None,
    *,
    repo_id: str | None,
    root: str | Path | None,
    revision: str | None,
) -> DatasetRef:
    if ref is not None:
        if repo_id is not None or root is not None or revision is not None:
            raise ValueError("Pass either ref or repo_id/root/revision, not both.")
        return ref
    if repo_id is None or root is None:
        raise ValueError("repo_id and root are required when ref is not provided.")
    return DatasetRef(
        repo_id=repo_id,
        root=Path(root),
        revision=revision or "main",
    )


def _features_include_video(info: dict[str, Any]) -> bool:
    features = info.get("features") or {}
    if not isinstance(features, dict):
        return False
    return any(
        isinstance(value, dict) and value.get("dtype") == "video"
        for value in features.values()
    )


def _dataset_snapshot_ready(root: Path) -> bool:
    """True when a Hub snapshot already has metadata, parquet, and videos."""
    if not info_path(root).is_file():
        return False
    info = load_info(root)
    if int(info.get("total_episodes", 0)) <= 0:
        return False
    data = Path(root) / "data"
    if not data.is_dir() or not any(data.rglob("*.parquet")):
        return False
    if _features_include_video(info):
        videos = Path(root) / "videos"
        if not videos.is_dir() or not any(path.is_file() for path in videos.rglob("*")):
            return False
    return True


def _download_hub_snapshot(
    resolved: DatasetRef,
    *,
    allow_patterns: list[str] | None = None,
) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download datasets. "
            "Install project dependencies with: uv sync"
        ) from exc

    resolved.root.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "repo_id": resolved.repo_id,
        "repo_type": "dataset",
        "revision": resolved.revision,
        "local_dir": resolved.root,
    }
    if allow_patterns is not None:
        kwargs["allow_patterns"] = allow_patterns
    snapshot_download(**kwargs)


def ensure_metadata(
    ref: DatasetRef | None = None,
    *,
    repo_id: str | None = None,
    root: str | Path | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    """Ensure ``meta/info.json`` exists locally, downloading ``meta/`` from Hub if needed."""
    resolved = _resolve_ref(ref, repo_id=repo_id, root=root, revision=revision)
    path = info_path(resolved.root)

    needs_download = not path.exists()
    if not needs_download:
        info = load_info(resolved.root)
        needs_download = int(info.get("total_episodes", 0)) <= 0
    else:
        info = {}

    if needs_download:
        print(f"Downloading dataset metadata for {resolved.repo_id} …")
        _download_hub_snapshot(resolved, allow_patterns=["meta/**"])
        info = load_info(resolved.root)

    return info


def ensure_dataset(
    ref: DatasetRef | None = None,
    *,
    repo_id: str | None = None,
    root: str | Path | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    """Ensure the full Hub dataset tree exists locally (``data/``, ``meta/``, ``videos/``)."""
    resolved = _resolve_ref(ref, repo_id=repo_id, root=root, revision=revision)
    if _dataset_snapshot_ready(resolved.root):
        return load_info(resolved.root)

    print(f"Downloading dataset {resolved.repo_id} …")
    _download_hub_snapshot(resolved)
    return load_info(resolved.root)


def open_dataset(
    ref: DatasetRef | None = None,
    *,
    repo_id: str | None = None,
    root: str | Path | None = None,
    episode: int | None = None,
    episodes: list[int] | None = None,
    revision: str | None = None,
    download_videos: bool = True,
) -> Any:
    """Open a local or remote LeRobot dataset, downloading missing files as needed."""
    if episode is not None and episodes is not None:
        raise ValueError("Use only one of episode or episodes.")

    resolved = _resolve_ref(ref, repo_id=repo_id, root=root, revision=revision)

    LeRobotDataset = _import_lerobot_dataset()

    if episodes is not None:
        resolved_episodes = episodes
    elif episode is not None:
        resolved_episodes = [episode]
    else:
        resolved_episodes = None

    return LeRobotDataset(
        repo_id=resolved.repo_id,
        root=resolved.root,
        revision=resolved.revision,
        episodes=resolved_episodes,
        download_videos=download_videos,
        video_backend="pyav",
    )


def download_dataset(
    ref: DatasetRef | None = None,
    *,
    repo_id: str | None = None,
    output_dir: str | Path | None = None,
    revision: str | None = None,
    episodes: str | None = None,
    force_cache_sync: bool = False,
) -> DatasetDownloadResult:
    """Download or load a LeRobot dataset and return a short summary."""
    resolved = _resolve_ref(
        ref,
        repo_id=repo_id,
        root=output_dir,
        revision=revision,
    )

    LeRobotDataset = _import_lerobot_dataset()

    dataset = LeRobotDataset(
        repo_id=resolved.repo_id,
        root=resolved.root,
        revision=resolved.revision,
        episodes=_parse_episodes(episodes),
        download_videos=True,
        force_cache_sync=force_cache_sync,
        video_backend="pyav",
    )

    return DatasetDownloadResult(
        repo_id=dataset.repo_id,
        root=Path(dataset.root),
        num_episodes=dataset.num_episodes,
        num_frames=dataset.num_frames,
        fps=dataset.fps,
        features=tuple(dataset.features.keys()),
    )
