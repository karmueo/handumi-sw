"""桌面标定的会话配置校验和独立验收检查。"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation


def tag_sizes(tags: object) -> dict[int, float]:
    """校验非空的标签配置并返回各 ID 的检测边长（米）。"""
    if not isinstance(tags, dict) or not tags:
        raise ValueError("tags 须为非负整数 ID 到标签配置的非空映射")
    sizes = {}
    for tag, spec in tags.items():
        if type(tag) is not int or tag < 0 or not isinstance(spec, dict):
            raise ValueError("tags 须为非负整数 ID 到标签配置的映射")
        if "role" in spec:
            raise ValueError(f"请移除标签 {tag} 的 role 字段，所有登记标签均可参与拟合")
        size = spec.get("size_m")
        if type(size) not in (int, float) or not math.isfinite(size) or size <= 0:
            raise ValueError(f"tags 中标签 {tag} 的 size_m 需要正有限值")
        sizes[tag] = float(size)
    return sizes


def session_anchor_tag_id(config: dict) -> int:
    """校验已登记标签并返回定义标签地图坐标系的 ID。"""
    tags = tag_sizes(config["tags"])
    anchor = config.get("anchor_tag_id", 0)
    if type(anchor) is not int or anchor not in tags:
        raise ValueError("anchor_tag_id 须为已登记的非负整数标签 ID")
    return anchor


def same_camera_pose(first: np.ndarray, second: np.ndarray) -> bool:
    """光心间距不超过 1 mm 且旋转差不超过 0.5° 时，视为同一实测机位。"""
    angle = Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude()
    return bool(np.linalg.norm(first[:3, 3] - second[:3, 3]) <= 0.001 and angle <= np.deg2rad(0.5))
