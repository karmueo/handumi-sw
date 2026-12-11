"""集中读取新版视觉开度与旧 Feetech 数据，避免把未知净宽视为闭合。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

V2_CAPTURE_SCHEMA = "synchronized_sources_v2"
GRIPPER_NORMALIZED_KEYS = (
    "observation.feetech.left_normalized",
    "observation.feetech.right_normalized",
)
_SIDES = ("left", "right")
_V2_NORMALIZED_KEYS = tuple(f"observation.gripper.{side}.normalized" for side in _SIDES)
_FRAME_FIELDS = ("sample_time_ns", "sequence")
MIN_CLIP_GRIPPER_EXCURSION = 0.10
MIN_CLIP_GRIPPER_CYCLE_FRACTION = 0.90


def gripper_cycle_amplitude(openings: np.ndarray) -> float:
    """返回先闭合再张开的最大双向幅度，开度采用 [0, 1] 归一化值。"""
    values = np.asarray(openings, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("需要一维有效归一化夹爪开度")
    if len(values) < 3:
        return 0.0
    before = np.maximum.accumulate(values)
    after = np.maximum.accumulate(values[::-1])[::-1]
    return float(np.max(np.minimum(before, after) - values))


def clip_retains_gripper_cycle(openings: np.ndarray, *, start: int, end: int) -> bool:
    """以包含两端的源帧区间判断是否保留了源数据的主要夹爪开合。"""
    if not 0 <= start <= end < len(openings):
        raise ValueError("夹爪裁剪区间超出源帧范围")
    original = gripper_cycle_amplitude(openings)
    retained = gripper_cycle_amplitude(openings[start:end + 1])
    return retained >= max(MIN_CLIP_GRIPPER_EXCURSION, original * MIN_CLIP_GRIPPER_CYCLE_FRACTION)


def normalized_columns(metadata: Mapping[str, Any]) -> list[str]:
    """列出读取左右开度及校验活动夹爪同帧测量所需的数据列。"""
    if metadata.get("capture_schema") != V2_CAPTURE_SCHEMA:
        return list(GRIPPER_NORMALIZED_KEYS)

    columns = [*_V2_NORMALIZED_KEYS]
    columns.extend(
        f"observation.gripper.{side}.{field}"
        for side in _SIDES
        for field in ("valid", *_FRAME_FIELDS)
    )
    sources = metadata.get("sources", {}).get("gripper", {})
    for side in metadata.get("active_sides", []):
        camera = sources.get(side, {}).get("camera")
        columns.extend(f"observation.camera.{camera}.{field}" for field in _FRAME_FIELDS)
    return columns


def read_normalized(table: Any, metadata: Mapping[str, Any]) -> np.ndarray | None:
    """返回左右归一化开度；新版缺字段或无效测量直接失败，不回退占位零。"""
    modern = metadata.get("capture_schema") == V2_CAPTURE_SCHEMA
    keys = _V2_NORMALIZED_KEYS if modern else GRIPPER_NORMALIZED_KEYS
    names = table.column_names if hasattr(table, "column_names") else table.keys()
    if not all(key in names for key in keys):
        if modern:
            raise ValueError("新版夹爪数据缺少开度列")
        return None
    values = np.column_stack(
        [np.asarray(table[key], dtype=np.float32).reshape(-1) for key in keys]
    )
    if modern:
        for side in _SIDES:
            for suffix in ("valid", *_FRAME_FIELDS):
                if f"observation.gripper.{side}.{suffix}" not in names:
                    raise ValueError(f"缺少 {side} 夹爪 {suffix}")
            if side in metadata.get("active_sides", []):
                valid = np.asarray(table[f"observation.gripper.{side}.valid"]).reshape(
                    -1
                )
                if not np.all(valid == 1):
                    raise ValueError("活动夹爪包含无效测量")
                camera = metadata["sources"]["gripper"][side].get("camera")
                for suffix in _FRAME_FIELDS:
                    measured = np.asarray(
                        table[f"observation.gripper.{side}.{suffix}"]
                    ).reshape(-1)
                    if (
                        not np.isfinite(measured).all()
                        or np.any(measured <= 0)
                        or np.any(np.diff(measured) <= 0)
                    ):
                        raise ValueError("视觉夹爪时间或序号重复/无效")
                    camera_key = f"observation.camera.{camera}.{suffix}"
                    if camera_key not in names or not np.array_equal(
                        measured, np.asarray(table[camera_key]).reshape(-1)
                    ):
                        raise ValueError("夹爪测量与来源相机不是同一帧")
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("归一化开度必须为 [0,1] 有限数值")
    return np.clip(values, 0, 1)


def require_physical_width(metadata):
    """需要真实米制净宽的流程必须明确拒绝仅有归一化开度的数据。"""
    if metadata.get("capture_schema") == V2_CAPTURE_SCHEMA:
        for side in metadata["active_sides"]:
            if not metadata["sources"]["gripper"][side]["width_available"]:
                raise ValueError("此数据未测量物理净宽；请选择 normalized 夹爪映射")
