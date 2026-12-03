"""保存并读取关节转换的逐帧 TCP 精度诊断。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np


METADATA_KEY = "conversion_debug"
INITIAL_FIDELITY_FAILURE = "Unable to prepare replay start pose:"

_ERROR_FIELDS = tuple(
    f"{side}_{metric}"
    for side in ("left", "right")
    for metric in ("pos_error_m", "rot_error_deg")
)
_TARGET_FIELDS = ("target_left_pose7_robot_world", "target_right_pose7_robot_world")
_FRAME_FIELDS = ("source_frame_indices", "ik_threshold_exceeded", *_ERROR_FIELDS, *_TARGET_FIELDS)
_INITIAL_FIELDS = (
    "initial_fidelity_exceeded", "initial_max_position_error_m", "initial_max_rotation_error_deg"
)


def fidelity_errors(rollout: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """校验关节和误差的帧数及有限性，返回帧号和左右侧最大误差（米、度）。"""
    qpos = np.asarray(rollout["qpos"])
    if qpos.ndim != 2 or not len(qpos):
        raise SystemExit("Invalid TCP rollout: expected a non-empty joint trajectory.")
    frames = np.asarray(rollout.get("frame_indices", np.arange(len(qpos))))
    if frames.shape != (len(qpos),) or any(np.shape(rollout[name]) != frames.shape for name in _ERROR_FIELDS):
        raise SystemExit("Invalid TCP rollout: frame, joint and error lengths differ.")
    errors = np.asarray([rollout[name] for name in _ERROR_FIELDS], dtype=np.float64)
    invalid = np.flatnonzero(~(np.isfinite(qpos).all(axis=1) & np.isfinite(errors).all(axis=0)))
    if len(invalid):
        raise SystemExit(f"Invalid non-finite joint or TCP error at frame {int(frames[invalid[0]])}.")
    left_position, left_rotation, right_position, right_rotation = errors
    return frames, np.maximum(left_position, right_position), np.maximum(left_rotation, right_rotation)


def diagnostics(
    rollout: dict[str, np.ndarray], *, max_position_m: float, max_rotation_deg: float,
) -> dict[str, np.ndarray]:
    """提取可随关节数据保存的目标位姿、原始帧号和精度检查结果。"""
    frames, position, rotation = fidelity_errors(rollout)
    data = {name: np.asarray(rollout[name]) for name in (*_ERROR_FIELDS, *_TARGET_FIELDS)}
    data.update(
        source_frame_indices=frames,
        ik_threshold_exceeded=(position > max_position_m) | (rotation > max_rotation_deg),
        initial_fidelity_exceeded=np.asarray(rollout.get("initial_fidelity_exceeded", [False])),
        initial_max_position_error_m=np.asarray(rollout["initial_max_position_error_m"]),
        initial_max_rotation_error_deg=np.asarray(rollout["initial_max_rotation_error_deg"]),
    )
    _validate_diagnostics(data, len(frames))
    return data


def _diagnostics_path(root: Path, episode: int) -> Path:
    """按输出回合编号定位诊断文件。"""
    return root / "meta" / "ik_debug" / f"episode_{episode:06d}.npz"


def _validate_diagnostics(data: dict[str, np.ndarray], frames: int) -> None:
    """验证全段的数组形状及对应的零起点连续源帧。"""
    for name in (*_FRAME_FIELDS, *_INITIAL_FIELDS):
        values = data[name]
        if name in _TARGET_FIELDS:
            shape = (frames, 7)
        else:
            shape = (1,) if name in _INITIAL_FIELDS else (frames,)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid IK debug array {name}: expected {shape} with finite values.")
    if not np.array_equal(data["source_frame_indices"], np.arange(frames)):
        raise ValueError("IK debug source frames do not match the converted episode.")
    if any(data[name].dtype != np.bool_ for name in ("ik_threshold_exceeded", "initial_fidelity_exceeded")):
        raise ValueError("IK debug threshold flags must be boolean.")


def write_diagnostics(root: Path, episode: int, data: dict[str, np.ndarray]) -> None:
    """在待发布的数据目录中写入一段完整的诊断数组。"""
    path = _diagnostics_path(root, episode)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def read_diagnostics(
    root: Path, episode: int, *, frames: int, selected_frames: np.ndarray,
) -> dict[str, np.ndarray]:
    """读取并验证诊断，再按回放选中的原始帧号同步采样。"""
    path = _diagnostics_path(root, episode)
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in (*_FRAME_FIELDS, *_INITIAL_FIELDS)}
        _validate_diagnostics(data, frames)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"Could not load IK debug diagnostics from {path}: {exc}") from exc
    return {
        **{name: data[name][selected_frames] for name in _FRAME_FIELDS},
        **{name: data[name] for name in _INITIAL_FIELDS},
    }


def failed_frames(data: dict[str, np.ndarray]) -> np.ndarray:
    """返回包含首帧准备失败的回放超差帧掩码。"""
    return data["ik_threshold_exceeded"] | (
        data["initial_fidelity_exceeded"].item() & (data["source_frame_indices"] == 0)
    )
