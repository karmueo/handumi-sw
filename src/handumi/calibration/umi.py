"""校验独立 UMI 几何与硬件配置，计算配置指纹并绑定原生采集链路。"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from handumi.grippers.aruco import GripperOpennessEstimator

V4L2_TIMESTAMP_SOURCES = ("eof", "soe")


def transform(value):
    """检查米制 SE(3) 齐次矩阵，拒绝非有限和非刚体变换。"""
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("外参必须为有限的 4×4 矩阵")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError("外参齐次行无效")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(rotation), 1, atol=1e-5
    ):
        raise ValueError("外参旋转必须属于 SO(3)")
    return matrix


def digest(value):
    """计算配置或会话内容的 SHA-256 摘要，用于下游元数据指纹与会话身份校验。"""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def pose7(matrix):
    """将刚体变换转换为米制位置及 xyzw 四元数。"""
    matrix = transform(matrix)
    return np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_quat()]


def _require_nonempty_str(value, field):
    """检查字段为非空字符串。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须为非空字符串")
    return value


def _require_finite_number(value, field, *, positive=False):
    """检查字段为有限数值，可选要求严格为正。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} 必须为数值")
    number = float(value)
    if not np.isfinite(number) or (positive and number <= 0):
        requirement = "正有限数值" if positive else "有限数值"
        raise ValueError(f"{field} 必须为{requirement}")
    return value


def _validate_camera_fields(snapshot):
    """校验设备标识、分辨率、帧率及相机内参畸变参数。"""
    if "serial" in snapshot:
        raise ValueError(
            "calibration.yaml 已移除 serial 配置项（单设备自动绑定唯一 Vive Tracker），请删除该字段"
        )
    removed_clock_fields = [
        key for key in ("tracker_clock", "camera_clock") if key in snapshot
    ]
    if removed_clock_fields:
        joined = "、".join(removed_clock_fields)
        raise ValueError(
            f"calibration.yaml 已移除 {joined} 配置项，请删除对应字段"
        )
    camera_device = snapshot.get("camera_device")
    if isinstance(camera_device, bool):
        raise ValueError(
            "camera_device 必须为非负整数相机 ID（如 0）或非空设备路径字符串（如 /dev/v4l/by-path/...）"
        )
    if isinstance(camera_device, int):
        if camera_device < 0:
            raise ValueError(
                "camera_device 必须为非负整数相机 ID（如 0）或非空设备路径字符串（如 /dev/v4l/by-path/...）"
            )
    elif isinstance(camera_device, str):
        normalized_device = camera_device.strip()
        if not normalized_device:
            raise ValueError(
                "camera_device 必须为非负整数相机 ID（如 0）或非空设备路径字符串（如 /dev/v4l/by-path/...）"
            )
        snapshot["camera_device"] = normalized_device
    else:
        raise ValueError(
            "camera_device 必须为非负整数相机 ID（如 0）或非空设备路径字符串（如 /dev/v4l/by-path/...）"
        )

    resolution = snapshot.get("resolution")
    if (
        not isinstance(resolution, (list, tuple))
        or len(resolution) != 2
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in resolution
        )
    ):
        raise ValueError("resolution 必须为两个正整数组成的列表 [width, height]")

    _require_finite_number(snapshot.get("fps"), "fps", positive=True)
    fourcc = _require_nonempty_str(snapshot.get("fourcc"), "fourcc")
    if len(fourcc) != 4:
        raise ValueError("fourcc 必须为 4 字符编码（如 MJPG）")

    intrinsics = snapshot.get("intrinsics")
    if not isinstance(intrinsics, (list, tuple)) or len(intrinsics) != 4:
        raise ValueError("intrinsics 必须为 4 个数值 [fx, fy, cx, cy]")
    fx, fy, cx, cy = [
        float(_require_finite_number(item, f"intrinsics[{idx}]"))
        for idx, item in enumerate(intrinsics)
    ]
    if fx <= 0 or fy <= 0:
        raise ValueError("intrinsics 中的焦距 fx 与 fy 必须大于 0")
    _ = cx, cy

    distortion = snapshot.get("distortion")
    if not isinstance(distortion, (list, tuple)) or len(distortion) != 4:
        raise ValueError("distortion 必须为 4 个鱼眼畸变系数 [k1, k2, k3, k4]")
    for idx, item in enumerate(distortion):
        _require_finite_number(item, f"distortion[{idx}]")


def _validate_gripper_fields(snapshot):
    """校验夹爪 ArUco 配置字段与可选 ROI 区域。"""
    gripper = snapshot.get("gripper")
    if not isinstance(gripper, dict):
        raise TypeError("gripper 必须为映射对象")
    required = (
        "min_marker_dist_mm",
        "max_marker_dist_mm",
        "marker_size_mm",
        "dictionary_name",
        "left_finger_tag_id",
        "right_finger_tag_id",
    )
    missing = [key for key in required if key not in gripper]
    if missing:
        raise ValueError(f"gripper 缺少必填字段：{', '.join(missing)}")
    crop = gripper.get("crop_reference")
    if crop is not None:
        if not isinstance(crop, dict):
            raise ValueError("gripper.crop_reference 必须为映射对象")
        for key in ("left_x", "top_y", "right_x", "bottom_y"):
            if key not in crop:
                raise ValueError(f"gripper.crop_reference 缺少字段：{key}")
            _require_finite_number(crop[key], f"gripper.crop_reference.{key}")
        if float(crop["left_x"]) >= float(crop["right_x"]) or float(crop["top_y"]) >= float(
            crop["bottom_y"]
        ):
            raise ValueError("gripper.crop_reference 坐标范围无效（需 left_x < right_x 且 top_y < bottom_y）")


def geometry_payload(snapshot):
    """补全默认运行时字段并返回参与摘要计算的几何与硬件配置字典。"""
    if not isinstance(snapshot, dict):
        raise TypeError("UMI 标定配置必须为 YAML 映射对象")
    if snapshot.get("schema") != "umi_calibration_v1":
        raise ValueError("不支持的 UMI 标定版本")
    normalized = deepcopy(snapshot)
    # 静默忽略历史配置中残留的 time_v4l2 字段，统一由 time 管理时间漂移标定。
    normalized.pop("time_v4l2", None)
    normalized.setdefault("fps", 30)
    normalized.setdefault("fourcc", "MJPG")
    normalized.setdefault("time", None)
    return {
        key: value
        for key, value in normalized.items()
        if key not in ("time", "geometry_digest")
    }, normalized


def geometry_digest(snapshot):
    """根据几何与硬件配置实时计算内容摘要。"""
    payload, _ = geometry_payload(snapshot)
    return digest(payload)


def estimator(snapshot):
    """由快照构造纯视觉估计器，ROI 按标定边界外扩 50 像素。"""
    fx, fy, cx, cy = snapshot["intrinsics"]
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    width, height = snapshot["resolution"]
    gripper = snapshot["gripper"]
    crop = gripper.get("crop_reference")
    roi = (
        (0, 0, 1, 1)
        if crop is None
        else (
            max(0, crop["left_x"] - 50) / width,
            max(0, crop["top_y"] - 50) / height,
            min(width, crop["right_x"] + 50) / width,
            min(height, crop["bottom_y"] + 50) / height,
        )
    )
    return GripperOpennessEstimator(
        matrix,
        snapshot["distortion"],
        gripper["min_marker_dist_mm"],
        gripper["max_marker_dist_mm"],
        marker_size_mm=gripper["marker_size_mm"],
        dictionary_name=gripper["dictionary_name"],
        left_marker_id=gripper["left_finger_tag_id"],
        right_marker_id=gripper["right_finger_tag_id"],
        roi_ratios=roi,
        image_resolution=(width, height),
    )


def _normalize_timing_source(timing: dict) -> None:
    """清理 time 中的空标记并校验 V4L2 取戳来源取值范围。"""
    if "capture_backend" in timing and timing["capture_backend"] is None:
        timing.pop("capture_backend", None)
    if "timestamp_source" in timing:
        if timing["timestamp_source"] is None:
            timing.pop("timestamp_source", None)
        elif timing["timestamp_source"] not in V4L2_TIMESTAMP_SOURCES:
            raise ValueError("time.timestamp_source 必须为 eof 或 soe")


def v4l2_timing(snapshot: dict) -> tuple[int, str]:
    """返回已校验来源的 V4L2 偏移（纳秒）及驱动取戳点，禁止 OpenCV 或来源不明的偏移。"""
    timing = snapshot.get("time")
    if not isinstance(timing, dict):
        raise ValueError("缺少时间标定")
    offset_s = _require_finite_number(timing.get("offset_s", float("nan")), "time.offset_s")

    backend = timing.get("capture_backend")
    if backend == "opencv":
        raise ValueError(
            "Vive UMI 时间标定已统一为 V4L2 驱动时间戳，不能使用 OpenCV 用户态偏移，"
            "请运行 handumi calibrate umi time 重新标定"
        )
    if backend is not None and backend != "v4l2":
        raise ValueError("time.capture_backend 必须为 v4l2")

    source = timing.get("timestamp_source")
    if source not in V4L2_TIMESTAMP_SOURCES:
        if timing.get("acceptance") == "external":
            raise ValueError(
                "外部导入的 time 必须声明 V4L2 取戳来源（eof 或 soe），"
                "请重新运行 handumi calibrate umi import-tracker-camera --timestamp-source <eof|soe> "
                "或运行 handumi calibrate umi time"
            )
        raise ValueError(
            "缺少带 V4L2 驱动取戳来源的时间标定，请运行 handumi calibrate umi time"
        )
    return round(float(offset_s) * 1e9), source


def verify(snapshot: dict, *, require_time: bool = True, check_estimator: bool = True) -> dict:
    """核对独立标定配置，require_time=True 时要求有效的 V4L2 时间偏移与取戳点。"""
    _, normalized = geometry_payload(snapshot)
    _validate_camera_fields(normalized)
    if "tracker_camera" not in normalized or "tracker_tcp" not in normalized:
        raise ValueError("缺少外参矩阵 tracker_camera 或 tracker_tcp")
    transform(normalized["tracker_camera"])
    transform(normalized["tracker_tcp"])
    _validate_gripper_fields(normalized)
    if check_estimator:
        estimator(normalized)

    # 静默剔除历史配置或 time 中残留的 geometry_digest 与 accepted，兼容旧文件且不再落盘。
    normalized.pop("geometry_digest", None)
    timing = normalized.get("time")
    if isinstance(timing, dict):
        timing.pop("geometry_digest", None)
        timing.pop("accepted", None)
        _normalize_timing_source(timing)

    if require_time:
        v4l2_timing(normalized)

    return normalized
