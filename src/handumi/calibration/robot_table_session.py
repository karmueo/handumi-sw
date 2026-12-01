"""ROS 采集端与离线验收共用的桌面标定样本校验。"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation


def flat_limits_mm(value: object) -> dict[str, float]:
    """读取全桌水平和高度容差（毫米），两项均须为正有限数值。"""
    axes = ("horizontal", "height")
    if not isinstance(value, dict) or not all(
        type(value.get(axis)) in (int, float) and math.isfinite(value[axis]) and value[axis] > 0
        for axis in axes
    ):
        raise ValueError("全桌容差须包含正有限数值 horizontal 和 height（毫米）")
    return {axis: value[axis] for axis in axes}


def check_capture_limits(group: str, sample: dict, limits: dict | None) -> None:
    """核对 V 组采集时保存的全桌容差，缺失或变更时要求重新采集。"""
    try:
        recorded = flat_limits_mm(sample.get("capture_limits_mm"))
    except ValueError as exc:
        raise ValueError(f"{group} 缺少有效的采集容差，请用预先确定的容差重新采集") from exc
    if recorded != flat_limits_mm(limits):
        raise ValueError(f"{group} 的采集容差与当前配置不符，请用预先确定的容差重新采集")


def same_camera_pose(first: np.ndarray, second: np.ndarray) -> bool:
    """光心间距不超过 1 mm 且旋转差不超过 0.5° 时，视为同一实测机位。"""
    angle = Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()
    return bool(np.linalg.norm(first[:3, 3] - second[:3, 3]) <= 0.001 and angle <= np.deg2rad(0.5))
