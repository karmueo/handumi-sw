"""提供基于 libsurvive 三点法的 Vive Tracker 桌面坐标系求解、校验与 desk.frame 读写。"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_SURVIVE_FRAME = Path("configs/calibration/umi/local/desk.frame")
_MIN_AXIS_SEPARATION_M = 0.001


@dataclass(frozen=True)
class DeskFrame:
    """已加载并完成校验的 libsurvive 桌面坐标系帧定义（对应 desk.frame）。"""

    path: Path
    frame_to_world_pos: tuple[float, float, float]
    frame_to_world_quat_wxyz: tuple[float, float, float, float]
    frame_to_world_mat: np.ndarray
    table_from_device_mat: np.ndarray
    world_to_frame_pose7: np.ndarray
    sha256: str


def _as_finite_point3(value: Any, name: str) -> np.ndarray:
    """将输入三维点转换为有限双精度向量。"""
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"{name} 必须是包含 3 个有限数值的三维坐标")
    return point


def _normalize_quat_wxyz(quat_wxyz: Any, name: str = "四元数") -> tuple[float, float, float, float]:
    """校验并归一化 (qw, qx, qy, qz) 四元数。"""
    raw = np.asarray(quat_wxyz, dtype=np.float64)
    if raw.shape != (4,) or not np.isfinite(raw).all():
        raise ValueError(f"{name}必须包含 4 个有限数值 (qw, qx, qy, qz)")
    norm = float(np.linalg.norm(raw))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"{name}模长必须大于零")
    normalized = raw / norm
    return (
        float(normalized[0]),
        float(normalized[1]),
        float(normalized[2]),
        float(normalized[3]),
    )


def frame_from_points(
    origin: Any,
    x_point: Any,
    y_point: Any,
    *,
    height_m: float = 0.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """由桌面 O、+X 和 +Y 侧三点以及原点离桌高度计算 frame_to_world 位姿。

    数学约定与 ``libsurvive/vive-tracker-demo.c`` 的 ``frame_from_points`` 完全一致：
    ``+X`` 沿 ``O -> X``，``+Z`` 沿 ``(X - O) × (Y - O)``（朝上），``+Y = Z × X``；
    桌面原点 ``O_desk = O - height_m * Z``。

    Args:
        origin: 原点标记 ``O`` 处采集到的 Tracker 世界系位置（米）。
        x_point: ``+X`` 方向标记 ``X`` 处采集到的 Tracker 世界系位置（米）。
        y_point: ``+Y`` 一侧标记 ``Y`` 处采集到的 Tracker 世界系位置（米）。
        height_m: 采样时 Tracker 位姿原点高出真实桌面的垂直距离（米，非负）。

    Returns:
        ``(pos_xyz, quat_wxyz)``，表示桌面坐标系到世界坐标系的刚体变换。
    """
    if isinstance(height_m, bool) or not isinstance(height_m, (int, float)):
        raise TypeError("--frame-height 必须为数值（单位：米）")
    height = float(height_m)
    if not math.isfinite(height) or height < 0.0:
        raise ValueError("--frame-height 必须为非负有限数值（单位：米）")

    p_o = _as_finite_point3(origin, "原点 O")
    p_x = _as_finite_point3(x_point, "+X 参考点")
    p_y = _as_finite_point3(y_point, "+Y 参考点")

    x_vec = p_x - p_o
    x_norm = float(np.linalg.norm(x_vec))
    if x_norm < _MIN_AXIS_SEPARATION_M:
        raise ValueError("O 与 X 两点距离过近（小于 1 mm），无法定义 +X 轴")
    x_axis = x_vec / x_norm

    z_vec = np.cross(x_axis, p_y - p_o)
    z_norm = float(np.linalg.norm(z_vec))
    if z_norm < _MIN_AXIS_SEPARATION_M:
        raise ValueError("O、X、Y 三点共线或间距过近，无法定义桌面平面")
    z_axis = z_vec / z_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / float(np.linalg.norm(y_axis))

    rotation_mat = np.column_stack([x_axis, y_axis, z_axis])
    xyzw = Rotation.from_matrix(rotation_mat).as_quat()
    quat_wxyz = _normalize_quat_wxyz([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])
    desk_origin = p_o - z_axis * height
    pos_xyz = (float(desk_origin[0]), float(desk_origin[1]), float(desk_origin[2]))
    return pos_xyz, quat_wxyz


def format_desk_frame(
    pos_xyz: tuple[float, float, float] | np.ndarray,
    quat_wxyz: tuple[float, float, float, float] | np.ndarray,
) -> str:
    """按 libsurvive ``desk.frame`` 约定格式化为一行 7 个数值（x y z qw qx qy qz）。"""
    pos = _as_finite_point3(pos_xyz, "位置")
    quat = _normalize_quat_wxyz(quat_wxyz)
    values = (*pos.tolist(), *quat)
    return " ".join(f"{value:.17g}" for value in values) + "\n"


def parse_desk_frame_text(
    text: str, *, source: str | Path = "<memory>"
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """解析并校验 ``desk.frame`` 文本内容。"""
    tokens = text.split()
    if len(tokens) != 7:
        raise ValueError(
            f"桌面帧文件 {source} 格式无效：期望 7 个空白分隔数值 (x y z qw qx qy qz)，实际为 {len(tokens)} 个"
        )
    try:
        values = [float(token) for token in tokens]
    except ValueError as exc:
        raise ValueError(f"桌面帧文件 {source} 包含非数字字段") from exc

    pos = _as_finite_point3(values[:3], f"桌面帧文件 {source} 中的位置")
    quat = _normalize_quat_wxyz(values[3:], name=f"桌面帧文件 {source} 中的四元数")
    return (float(pos[0]), float(pos[1]), float(pos[2])), quat


def _pose_to_mat(
    pos_xyz: tuple[float, float, float],
    quat_wxyz: tuple[float, float, float, float],
) -> np.ndarray:
    """将位置与 (qw, qx, qy, qz) 四元数转换为 4×4 米制齐次变换矩阵。"""
    matrix = np.eye(4, dtype=np.float64)
    xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat(xyzw).as_matrix()
    matrix[:3, 3] = np.asarray(pos_xyz, dtype=np.float64)
    return matrix


def load_desk_frame(path: str | Path) -> DeskFrame:
    """读取并校验 ``desk.frame`` 文件，返回含逆矩阵和内容摘要的 ``DeskFrame``。"""
    frame_path = Path(path)
    if not frame_path.is_file():
        raise FileNotFoundError(
            f"未找到桌面坐标系帧文件 {frame_path}；请运行 handumi calibrate umi vive-table 生成"
        )
    text = frame_path.read_text(encoding="utf-8")
    pos_xyz, quat_wxyz = parse_desk_frame_text(text, source=frame_path)
    frame_to_world_mat = _pose_to_mat(pos_xyz, quat_wxyz)
    table_from_device_mat = np.linalg.inv(frame_to_world_mat)
    if not np.isfinite(table_from_device_mat).all():
        raise ValueError(f"桌面帧文件 {frame_path} 求逆后包含非有限数值")
    inv_xyzw = Rotation.from_matrix(table_from_device_mat[:3, :3]).as_quat()
    world_to_frame_pose7 = np.r_[table_from_device_mat[:3, 3], inv_xyzw].astype(np.float32)

    canonical = format_desk_frame(pos_xyz, quat_wxyz)
    digest_hex = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return DeskFrame(
        path=frame_path,
        frame_to_world_pos=pos_xyz,
        frame_to_world_quat_wxyz=quat_wxyz,
        frame_to_world_mat=frame_to_world_mat,
        table_from_device_mat=table_from_device_mat,
        world_to_frame_pose7=world_to_frame_pose7,
        sha256=digest_hex,
    )


def save_desk_frame(
    path: str | Path,
    pos_xyz: tuple[float, float, float] | np.ndarray,
    quat_wxyz: tuple[float, float, float, float] | np.ndarray,
) -> Path:
    """将 ``frame_to_world`` 变换原子写入 ``desk.frame``，写入失败时保留旧文件。"""
    target = Path(path)
    content = format_desk_frame(pos_xyz, quat_wxyz)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def desk_frame_metadata(frame: DeskFrame) -> dict[str, Any]:
    """生成嵌入 LeRobot 数据集 ``meta/info.json`` 的 Vive 桌面帧元数据。"""
    return {
        "schema": "vive_desk_frame_v1",
        "format": "libsurvive_frame_v1",
        "tracking_device": "vive",
        "tracking_origin": "libsurvive_world",
        "frame_to_world": [*frame.frame_to_world_pos, *frame.frame_to_world_quat_wxyz],
        "table_from_device": frame.table_from_device_mat.tolist(),
        "sha256": frame.sha256,
    }


__all__ = [
    "DEFAULT_SURVIVE_FRAME",
    "DeskFrame",
    "desk_frame_metadata",
    "format_desk_frame",
    "frame_from_points",
    "load_desk_frame",
    "parse_desk_frame_text",
    "save_desk_frame",
]
