"""基于双 ArUco 夹爪标签观测标定 Vive Tracker 到 TCP 的刚体外参。"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import cv2
import numpy as np
import yaml
from mcap.reader import make_reader
from scipy.spatial.transform import Rotation

from handumi.calibration.spatial import mean_transform
from handumi.calibration.umi import transform, verify
from handumi.utils.ros2_mcap import decode_compressed_image

# 默认双 tag 到 TCP 外参路径、夹爪 ArUco 配置文件路径、输出路径及 ROS2 MCAP 图像 topic。
DEFAULT_U_TAG_TCP = Path("configs/calibration/T_u_tag_tcp.yaml")
DEFAULT_GRIPPER_ARUCO = Path("configs/calibration/gripper_aruco.yaml")
DEFAULT_TRACKER_TCP_OUTPUT = Path("configs/calibration/umi/local/tracker_tcp.yaml")
DEFAULT_IMAGE_TOPIC = "/camera/image_raw/compressed"

# 单帧与多帧质量门阈值。
DEFAULT_MIN_FRAMES = 10
MAX_NORMAL_ANGLE_DEG = 20.0
MAX_COPLANAR_ANGLE_DEG = 20.0
MAX_REPROJ_ERROR_PX = 5.0
OUTLIER_TRANSLATION_FLOOR_M = 0.005
OUTLIER_ROTATION_FLOOR_DEG = 2.0
OUTLIER_MAD_SCALE = 3.5


@dataclass(frozen=True)
class _TagCandidate:
    """保存单枚 ArUco 标签经 IPPE PnP 求解得到的单个候选位姿。"""

    # 旋转矩阵 R_cam_tag（3x3）。
    rotation: np.ndarray
    # 相机系下标签中心三维坐标（米，3,）。
    translation_m: np.ndarray
    # 标签正面法向（指向相机一侧的单位向量，3,）。
    normal: np.ndarray
    # 原始鱼眼图像上的四角点平均重投影误差（像素）。
    reproj_error_px: float


@dataclass(frozen=True)
class GripperArucoConfig:
    """保存夹爪双 ArUco 标签定义参数。

    Attributes:
        dictionary_name: OpenCV ArUco 预定义字典名称（如 ``DICT_4X4_50``）。
        marker_size_mm: ArUco 方形标签黑色外框边长（毫米）。
        left_finger_tag_id: 左指 ArUco 标签 ID。
        right_finger_tag_id: 右指 ArUco 标签 ID。
    """

    # OpenCV ArUco 预定义字典名称。
    dictionary_name: str
    # 标签黑色外框边长（毫米）。
    marker_size_mm: float
    # 左指目标标签 ID。
    left_finger_tag_id: int
    # 右指目标标签 ID。
    right_finger_tag_id: int


@dataclass(frozen=True)
class DualTagObservation:
    """保存单帧有效双 ArUco 标签观测及其构造的 ``u_tag`` 坐标系位姿。

    Attributes:
        camera_u_tag: 4x4 米制齐次变换矩阵 $T_{\\text{cam}}^{\\text{u\\_tag}}$。
        left_center_px: 左指标记在原图中的中心像素坐标。
        right_center_px: 右指标记在原图中的中心像素坐标。
        left_corners_px: 左指标记在原图中的四角点坐标，形状为 ``(4, 2)``。
        right_corners_px: 右指标记在原图中的四角点坐标，形状为 ``(4, 2)``。
        distance_mm: 两枚标记中心的三维距离（毫米）。
        normal_angle_deg: 两枚标记法向之间的夹角（度）。
        coplanar_angle_deg: 两标记连线相对标记法向偏离 90 度的最大偏差角（度）。
        reproj_error_px: 两枚标记共 8 个角点在原始鱼眼图上的平均重投影误差（像素）。
    """

    camera_u_tag: np.ndarray
    left_center_px: tuple[float, float]
    right_center_px: tuple[float, float]
    left_corners_px: np.ndarray
    right_corners_px: np.ndarray
    distance_mm: float
    normal_angle_deg: float
    coplanar_angle_deg: float
    reproj_error_px: float


@dataclass(frozen=True)
class ViveTcpSolution:
    """保存多帧标定求解得到的刚体变换链与质量诊断指标。

    Attributes:
        tracker_tcp: Vive Tracker 到 TCP 的 4x4 米制外参 $T_{\\text{tracker}}^{\\text{tcp}}$。
        camera_tcp: 相机到 TCP 的 4x4 米制外参 $T_{\\text{cam}}^{\\text{tcp}}$。
        camera_u_tag: 相机到双 tag 中心坐标系 ``u_tag`` 的 4x4 米制外参 $T_{\\text{cam}}^{\\text{u\\_tag}}$。
        u_tag_tcp: 输入的 ``u_tag`` 到 TCP 4x4 米制外参 $T_{\\text{u\\_tag}}^{\\text{tcp}}$。
        tracker_camera: 输入的 Tracker 到相机 4x4 米制外参 $T_{\\text{tracker}}^{\\text{cam}}$。
        metrics: 聚合帧数、内点一致性与重投影质量指标字典。
    """

    tracker_tcp: np.ndarray
    camera_tcp: np.ndarray
    camera_u_tag: np.ndarray
    u_tag_tcp: np.ndarray
    tracker_camera: np.ndarray
    metrics: dict[str, float | int]


def load_gripper_aruco_config(path: Path) -> GripperArucoConfig:
    """加载并校验夹爪双 ArUco 标签配置文件。

    Args:
        path: 夹爪 ArUco 配置 YAML 文件路径。

    Returns:
        经校验的 :class:`GripperArucoConfig` 实例。

    Raises:
        FileNotFoundError: 指定文件不存在时抛出。
        ValueError: YAML 结构、字典名称、标签尺寸或标签 ID 不合法时抛出。
    """
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(
            f"未找到夹爪 ArUco 配置文件 {source}；"
            "请确认文件存在或通过 --aruco-config 指定路径"
        )
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"夹爪 ArUco 配置文件 {source} 顶层必须为 YAML 映射对象")

    required = (
        "dictionary_name",
        "marker_size_mm",
        "left_finger_tag_id",
        "right_finger_tag_id",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"夹爪 ArUco 配置文件 {source} 缺少必填字段：{', '.join(missing)}")

    raw_dict_name = data["dictionary_name"]
    if not isinstance(raw_dict_name, str) or not raw_dict_name.strip():
        raise ValueError(f"夹爪 ArUco 配置文件 {source} 中的 dictionary_name 必须为非空字符串")
    dictionary_name = raw_dict_name.strip()
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"不支持的 ArUco 字典：{dictionary_name}")
    dictionary_id = getattr(cv2.aruco, dictionary_name)
    if isinstance(dictionary_id, bool) or not isinstance(dictionary_id, int):
        raise ValueError(f"不支持的 ArUco 字典：{dictionary_name}")
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    max_tag_count = int(len(dictionary.bytesList))

    raw_size = data["marker_size_mm"]
    if isinstance(raw_size, bool) or not isinstance(raw_size, (int, float)):
        raise ValueError(f"夹爪 ArUco 配置文件 {source} 中的 marker_size_mm 必须为正有限数值")
    marker_size_mm = float(raw_size)
    if not np.isfinite(marker_size_mm) or marker_size_mm <= 0.0:
        raise ValueError(f"夹爪 ArUco 配置文件 {source} 中的 marker_size_mm 必须大于 0")

    def _parse_tag_id(field_name: str) -> int:
        raw_id = data[field_name]
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0:
            raise ValueError(
                f"夹爪 ArUco 配置文件 {source} 中的 {field_name} 必须为非负整数"
            )
        if raw_id >= max_tag_count:
            raise ValueError(
                f"夹爪 ArUco 配置文件 {source} 中的 {field_name}={raw_id} "
                f"超出字典 {dictionary_name} 允许的 ID 范围 [0, {max_tag_count - 1}]"
            )
        return int(raw_id)

    left_id = _parse_tag_id("left_finger_tag_id")
    right_id = _parse_tag_id("right_finger_tag_id")
    if left_id == right_id:
        raise ValueError(
            f"夹爪 ArUco 配置文件 {source} 中的 left_finger_tag_id 与 right_finger_tag_id 不能相同（均为 {left_id}）"
        )

    return GripperArucoConfig(
        dictionary_name=dictionary_name,
        marker_size_mm=marker_size_mm,
        left_finger_tag_id=left_id,
        right_finger_tag_id=right_id,
    )


def load_u_tag_tcp(path: Path) -> np.ndarray:
    """加载并校验 ``T_u_tag_tcp.yaml`` 中的双 tag 到 TCP 刚体外参矩阵。

    Args:
        path: ``T_u_tag_tcp.yaml`` 文件路径。

    Returns:
        经校验的 4x4 米制 SE(3) 齐次变换矩阵 $T_{\\text{u\\_tag}}^{\\text{tcp}}$。

    Raises:
        FileNotFoundError: 指定文件不存在时抛出。
        ValueError: YAML 结构或矩阵不符合 SE(3) 要求时抛出。
    """
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(
            f"未找到双 tag 到 TCP 外参文件 {source}；"
            "请确认文件存在或通过 --u-tag-tcp 指定路径"
        )
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"外参文件 {source} 顶层必须为 YAML 映射对象")
    if "T_u_tag_tcp" not in data:
        raise ValueError(f"外参文件 {source} 缺少 T_u_tag_tcp 字段")
    return transform(data["T_u_tag_tcp"])


def load_tracker_camera_yaml(path: Path, *, invert: bool = True) -> np.ndarray:
    """从外部 ``tracker_camera.yaml`` 加载并校验相机-Tracker 外参。

    外部手眼标定文件默认保存 $T_{\\text{cam}}^{\\text{tracker}}$（Tracker 系到相机系，
    $p_{\\text{cam}} = T_{\\text{cam}}^{\\text{tracker}} p_{\\text{tracker}}$）；
    加载时默认求逆转换为项目内部约定的 $T_{\\text{tracker}}^{\\text{cam}}$。

    Args:
        path: 外部 ``tracker_camera.yaml`` 文件路径。
        invert: 是否对读取到的矩阵求逆。默认为 ``True``；若外部文件已保存
            $T_{\\text{tracker}}^{\\text{cam}}$，请传入 ``False``。

    Returns:
        经校验的 4x4 米制 SE(3) 齐次变换矩阵 $T_{\\text{tracker}}^{\\text{cam}}$
        （当 ``invert=False`` 时原样返回文件中的合法 SE(3) 矩阵）。

    Raises:
        FileNotFoundError: 指定文件不存在时抛出。
        ValueError: YAML 结构或矩阵不符合 SE(3) 要求时抛出。
    """
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(
            f"未找到外部 Tracker-相机外参文件 {source}；"
            "请确认文件存在或通过 --tracker-camera 指定路径"
        )
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"外部外参文件 {source} 顶层必须为 YAML 映射对象")
    if "tracker_camera" not in data:
        raise ValueError(f"外部外参文件 {source} 缺少 tracker_camera 字段")
    raw_matrix = transform(data["tracker_camera"])
    return transform(np.linalg.inv(raw_matrix)) if invert else raw_matrix


class DualTagPoseEstimator:
    """从原始鱼眼图像估计双 ArUco 标签中心坐标系 ``u_tag`` 相对相机的位姿。

    坐标系严格遵循 ``configs/calibration/T_u_tag_tcp.yaml`` 定义：
    原点为左右指两枚标记中心的中点；``+X`` 由左指指向右指；
    ``+Z`` 为标记正面法向（朝向相机一侧）；``+Y = Z × X`` 位于标记平面内并指向 TCP。
    """

    def __init__(
        self,
        snapshot: dict[str, Any],
        *,
        aruco_config: GripperArucoConfig | None = None,
        max_normal_angle_deg: float = MAX_NORMAL_ANGLE_DEG,
        max_coplanar_angle_deg: float = MAX_COPLANAR_ANGLE_DEG,
        max_reproj_error_px: float = MAX_REPROJ_ERROR_PX,
    ) -> None:
        """根据已校验的 UMI 标定快照初始化相机模型与 ArUco 检测器。

        Args:
            snapshot: UMI ``calibration.yaml`` 配置字典。
            aruco_config: 可选外部夹爪 ArUco 配置；传入时覆盖 ``snapshot["gripper"]`` 中的标签定义。
            max_normal_angle_deg: 单帧允许的两标记法向最大夹角（度）。
            max_coplanar_angle_deg: 单帧允许的连线与法向偏离正交的最大角度（度）。
            max_reproj_error_px: 单帧允许的最大平均鱼眼重投影误差（像素）。
        """
        checked = verify(snapshot, require_time=False)
        gripper = checked["gripper"]
        if aruco_config is None:
            aruco_config = GripperArucoConfig(
                gripper["dictionary_name"], gripper["marker_size_mm"],
                gripper["left_finger_tag_id"], gripper["right_finger_tag_id"],
            )
        self._configure(
            checked, aruco_config, crop=gripper.get("crop_reference"),
            max_normal_angle_deg=max_normal_angle_deg,
            max_coplanar_angle_deg=max_coplanar_angle_deg,
            max_reproj_error_px=max_reproj_error_px,
        )

    @classmethod
    def from_camera(
        cls, camera: dict[str, Any], aruco_config: GripperArucoConfig
    ) -> DualTagPoseEstimator:
        """用已校验的鱼眼内参和标签定义，在完整图像上估计双标签位姿。"""
        estimator = cls.__new__(cls)
        estimator._configure(camera, aruco_config)
        return estimator

    def _configure(
        self,
        camera: dict[str, Any],
        aruco_config: GripperArucoConfig,
        *,
        crop: dict[str, float] | None = None,
        max_normal_angle_deg: float = MAX_NORMAL_ANGLE_DEG,
        max_coplanar_angle_deg: float = MAX_COPLANAR_ANGLE_DEG,
        max_reproj_error_px: float = MAX_REPROJ_ERROR_PX,
    ) -> None:
        """配置光学模型、像素裁剪范围和单帧质量阈值。"""
        fx, fy, cx, cy = camera["intrinsics"]
        # 相机内参矩阵与 equidistant 四畸变系数。
        self.camera_matrix = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        self.distortion = np.asarray(camera["distortion"], dtype=np.float64).reshape(4, 1)
        self._zero_distortion = np.zeros((4, 1), dtype=np.float64)
        # 期望输入图像分辨率 (width, height)。
        width, height = camera["resolution"]
        self.resolution = (int(width), int(height))

        # 标签定义采用毫米，PnP 使用米。
        self.marker_size_m = float(aruco_config.marker_size_mm) / 1000.0
        self.left_marker_id = int(aruco_config.left_finger_tag_id)
        self.right_marker_id = int(aruco_config.right_finger_tag_id)
        self.dictionary_name = str(aruco_config.dictionary_name)

        # 与 umi.estimator 一致的 ROI 逻辑：存在 crop_reference 时四周外扩 50 px。
        width, height = self.resolution
        if crop is None:
            self.roi = (0, 0, width, height)
        else:
            self.roi = (
                max(0, int(round(float(crop["left_x"]) - 50))),
                max(0, int(round(float(crop["top_y"]) - 50))),
                min(width, int(round(float(crop["right_x"]) + 50))),
                min(height, int(round(float(crop["bottom_y"]) + 50))),
            )

        # 单帧质量门阈值。
        self.max_normal_angle_deg = float(max_normal_angle_deg)
        self.max_coplanar_angle_deg = float(max_coplanar_angle_deg)
        self.max_reproj_error_px = float(max_reproj_error_px)

        # IPPE_SQUARE 要求方形标记角点从左上角起顺时针排列（单位：米）。
        half = self.marker_size_m * 0.5
        self._object_points = np.asarray(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float64,
        )

        # 初始化带亚像素细化的 ArUco 检测器。
        dictionary_id = getattr(cv2.aruco, self.dictionary_name)
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        parameters = cv2.aruco.DetectorParameters()
        if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
            parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    @staticmethod
    def _to_grayscale(image: np.ndarray) -> np.ndarray:
        """将灰度、RGB/BGR 或四通道图像转换为单通道灰度图。"""
        if image is None or image.size == 0:
            raise ValueError("输入图像不能为空")
        if image.ndim == 2:
            return image
        if image.ndim != 3:
            raise ValueError("输入图像必须为二维灰度图或三维彩色图")
        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        raise ValueError("仅支持单通道、三通道或四通道图像")

    def _solve_marker_candidates(self, corners_px: np.ndarray) -> list[_TagCandidate]:
        """对单枚标签使用鱼眼去畸变 + IPPE Generic PnP 求解有效候选位姿。"""
        corners = np.asarray(corners_px, dtype=np.float64).reshape(4, 1, 2)
        undistorted = cv2.fisheye.undistortPoints(
            corners,
            self.camera_matrix,
            self.distortion,
            P=self.camera_matrix,
        ).reshape(4, 2)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            self._object_points,
            undistorted,
            self.camera_matrix,
            self._zero_distortion,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not ok or not rvecs:
            return []

        candidates: list[_TagCandidate] = []
        raw_corners = corners.reshape(4, 2)
        for rvec, tvec in zip(rvecs, tvecs, strict=True):
            rvec_arr = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
            tvec_arr = np.asarray(tvec, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(rvec_arr)) or not np.all(np.isfinite(tvec_arr)):
                continue
            # 标记必须位于相机前方。
            if tvec_arr[2] <= 0.0:
                continue
            rotation, _ = cv2.Rodrigues(rvec_arr)
            normal = rotation[:, 2]
            # 标记正面法向必须朝向相机原点一侧。
            if float(np.dot(normal, -tvec_arr)) <= 0.0:
                continue
            projected, _ = cv2.fisheye.projectPoints(
                np.ascontiguousarray(self._object_points, dtype=np.float64).reshape(-1, 1, 3),
                np.ascontiguousarray(rvec_arr, dtype=np.float64).reshape(3, 1),
                np.ascontiguousarray(tvec_arr, dtype=np.float64).reshape(3, 1),
                self.camera_matrix,
                self.distortion,
            )
            reproj_px = float(
                np.mean(np.linalg.norm(projected.reshape(4, 2) - raw_corners, axis=1))
            )
            if not np.isfinite(reproj_px):
                continue
            candidates.append(
                _TagCandidate(
                    rotation=rotation,
                    translation_m=tvec_arr,
                    normal=normal / np.linalg.norm(normal),
                    reproj_error_px=reproj_px,
                )
            )
        return candidates

    def estimate_frame(
        self, image: np.ndarray
    ) -> tuple[DualTagObservation | None, list[tuple[int, np.ndarray]], str | None]:
        """从单帧鱼眼图像检测双 ArUco 标签并估计 ``T_cam_u_tag``。

        Args:
            image: 原始鱼眼图像数组（灰度、RGB 或 RGBA）。

        Returns:
            三元组 ``(observation, markers, reject_reason)``：
            有效时 ``observation`` 为 :class:`DualTagObservation` 且 ``reject_reason`` 为 ``None``；
            无效时 ``observation`` 为 ``None`` 并附带英文拒绝原因代码。

        Raises:
            ValueError: 图像为空、通道不受支持或分辨率与标定快照不一致时抛出。
        """
        gray = self._to_grayscale(image)
        height, width = gray.shape
        if (width, height) != self.resolution:
            expected_w, expected_h = self.resolution
            raise ValueError(
                f"输入图像分辨率 {width}x{height} 与相机标定分辨率 "
                f"{expected_w}x{expected_h} 不一致"
            )

        x_min, y_min, x_max, y_max = self.roi
        roi_image = gray[y_min:y_max, x_min:x_max]
        corners_list, ids, _ = self._detector.detectMarkers(roi_image)
        if ids is None or len(ids) == 0:
            return None, [], "no_markers_detected"

        offset = np.asarray([x_min, y_min], dtype=np.float64)
        markers: list[tuple[int, np.ndarray]] = []
        target_hits: dict[int, list[np.ndarray]] = {
            self.left_marker_id: [],
            self.right_marker_id: [],
        }
        for raw_corners, raw_id in zip(corners_list, ids.flatten(), strict=True):
            tag_id = int(raw_id)
            full_corners = raw_corners.reshape(4, 2).astype(np.float64) + offset
            markers.append((tag_id, full_corners))
            if tag_id in target_hits:
                target_hits[tag_id].append(full_corners)

        left_list = target_hits[self.left_marker_id]
        right_list = target_hits[self.right_marker_id]
        if not left_list or not right_list:
            return None, markers, "missing_target_tag"
        if len(left_list) > 1 or len(right_list) > 1:
            return None, markers, "duplicate_target_tag"

        left_corners = left_list[0]
        right_corners = right_list[0]
        left_candidates = self._solve_marker_candidates(left_corners)
        right_candidates = self._solve_marker_candidates(right_corners)
        if not left_candidates or not right_candidates:
            return None, markers, "pnp_failed"

        # 联合消歧：从左右候选组合中选择重投影误差低且满足双 tag 共面平行约束的最优解。
        best_score = float("inf")
        best_pair: tuple[_TagCandidate, _TagCandidate, float, float, float, float] | None = None
        for c_left in left_candidates:
            for c_right in right_candidates:
                diff = c_right.translation_m - c_left.translation_m
                dist_m = float(np.linalg.norm(diff))
                if not np.isfinite(dist_m) or dist_m <= 1e-4:
                    continue
                x_axis = diff / dist_m
                normal_cos = float(np.clip(np.dot(c_left.normal, c_right.normal), -1.0, 1.0))
                normal_deg = float(np.rad2deg(np.arccos(normal_cos)))
                left_orth = abs(
                    90.0
                    - float(np.rad2deg(np.arccos(np.clip(np.dot(x_axis, c_left.normal), -1.0, 1.0))))
                )
                right_orth = abs(
                    90.0
                    - float(np.rad2deg(np.arccos(np.clip(np.dot(x_axis, c_right.normal), -1.0, 1.0))))
                )
                coplanar_deg = max(left_orth, right_orth)
                reproj_px = 0.5 * (c_left.reproj_error_px + c_right.reproj_error_px)
                score = reproj_px + 0.1 * normal_deg + 0.1 * coplanar_deg
                if score < best_score:
                    best_score = score
                    best_pair = (c_left, c_right, dist_m, normal_deg, coplanar_deg, reproj_px)

        if best_pair is None:
            return None, markers, "degenerate_tag_geometry"

        c_left, c_right, dist_m, normal_deg, coplanar_deg, reproj_px = best_pair
        if reproj_px > self.max_reproj_error_px:
            return None, markers, "reproj_error_too_large"
        if normal_deg > self.max_normal_angle_deg:
            return None, markers, "normal_mismatch"
        if coplanar_deg > self.max_coplanar_angle_deg:
            return None, markers, "non_coplanar_tags"

        # 按 u_tag 坐标系定义构建严格右手正交系。
        origin = 0.5 * (c_left.translation_m + c_right.translation_m)
        x_axis = (c_right.translation_m - c_left.translation_m) / dist_m
        z_sum = c_left.normal + c_right.normal
        z_sum_norm = float(np.linalg.norm(z_sum))
        if z_sum_norm <= 1e-6:
            return None, markers, "opposite_normals"
        z_avg = z_sum / z_sum_norm
        y_raw = np.cross(z_avg, x_axis)
        y_norm = float(np.linalg.norm(y_raw))
        if y_norm <= 1e-6:
            return None, markers, "collinear_normal_and_x"
        y_axis = y_raw / y_norm
        z_axis = np.cross(x_axis, y_axis)
        z_axis = z_axis / np.linalg.norm(z_axis)

        camera_u_tag = np.eye(4, dtype=np.float64)
        camera_u_tag[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
        camera_u_tag[:3, 3] = origin
        camera_u_tag = transform(camera_u_tag)

        left_center = tuple(float(v) for v in left_corners.mean(axis=0))
        right_center = tuple(float(v) for v in right_corners.mean(axis=0))
        return (
            DualTagObservation(
                camera_u_tag=camera_u_tag,
                left_center_px=left_center,
                right_center_px=right_center,
                left_corners_px=left_corners,
                right_corners_px=right_corners,
                distance_mm=dist_m * 1000.0,
                normal_angle_deg=normal_deg,
                coplanar_angle_deg=coplanar_deg,
                reproj_error_px=reproj_px,
            ),
            markers,
            None,
        )

    def _project_frame_axes(
        self,
        transform_cam_frame: np.ndarray,
        axis_len_m: float = 0.04,
    ) -> np.ndarray | None:
        """将相机系下的局部坐标系原点及三轴端点经鱼眼模型投影到像素平面。

        Args:
            transform_cam_frame: 4x4 米制齐次变换矩阵 $T_{\\text{cam}}^{\\text{frame}}$。
            axis_len_m: 坐标轴绘制长度（米）。

        Returns:
            形状为 ``(4, 2)`` 的整型像素坐标（依次为原点、+X、+Y、+Z）；
            若任一点位于相机后方或投影结果溢出则返回 ``None``。
        """
        frame_mat = transform(transform_cam_frame)
        axis_pts_local = np.array(
            [
                [0.0, 0.0, 0.0],
                [axis_len_m, 0.0, 0.0],
                [0.0, axis_len_m, 0.0],
                [0.0, 0.0, axis_len_m],
            ],
            dtype=np.float64,
        )
        # 投影前确认原点与三轴端点均严格位于相机前方。
        axis_pts_cam = axis_pts_local @ frame_mat[:3, :3].T + frame_mat[:3, 3]
        if not np.all(np.isfinite(axis_pts_cam)) or np.any(axis_pts_cam[:, 2] <= 1e-3):
            return None

        rvec, _ = cv2.Rodrigues(frame_mat[:3, :3])
        rvec_c = np.ascontiguousarray(rvec, dtype=np.float64).reshape(3, 1)
        tvec_c = np.ascontiguousarray(frame_mat[:3, 3], dtype=np.float64).reshape(3, 1)
        projected, _ = cv2.fisheye.projectPoints(
            np.ascontiguousarray(axis_pts_local, dtype=np.float64).reshape(-1, 1, 3),
            rvec_c,
            tvec_c,
            self.camera_matrix,
            self.distortion,
        )
        pts = projected.reshape(4, 2)
        if not np.all(np.isfinite(pts)) or np.any(np.abs(pts) > 1e5):
            return None
        return np.rint(pts).astype(np.int32)

    @staticmethod
    def _draw_projected_axes(
        canvas: np.ndarray,
        pts_2d: np.ndarray,
        *,
        frame_label: str,
        origin_color: tuple[int, int, int],
        thickness: int = 3,
    ) -> None:
        """在图像上绘制投影后的三轴箭头（红=X、绿=Y、蓝=Z）及坐标系原点标签。"""
        origin_px = tuple(int(v) for v in pts_2d[0])
        axis_colors = ((255, 60, 60), (60, 255, 60), (60, 140, 255))
        axis_labels = ("X", "Y", "Z")
        for idx, (axis_color, label) in enumerate(
            zip(axis_colors, axis_labels, strict=True), start=1
        ):
            tip_px = tuple(int(v) for v in pts_2d[idx])
            cv2.arrowedLine(
                canvas, origin_px, tip_px, axis_color, thickness, cv2.LINE_AA, tipLength=0.2
            )
            cv2.putText(
                canvas,
                label,
                tip_px,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                axis_color,
                2,
                cv2.LINE_AA,
            )
        cv2.circle(canvas, origin_px, 5, origin_color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            frame_label,
            (origin_px[0] + 8, origin_px[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            origin_color,
            2,
            cv2.LINE_AA,
        )

    def draw_preview(
        self,
        rgb: np.ndarray,
        observation: DualTagObservation | None,
        markers: Sequence[tuple[int, np.ndarray]],
        valid_count: int,
        remaining_s: float | None,
        *,
        reason: str | None = None,
        camera_tcp: np.ndarray | None = None,
        camera_u_tag_override: np.ndarray | None = None,
        final_result: bool = False,
        tag_frame_label: str = "u_tag",
    ) -> np.ndarray:
        """在 RGB 图像副本上绘制双 ArUco 框、``u_tag`` 与 ``TCP`` 坐标轴及采集状态。"""
        canvas = rgb.copy()
        color = (60, 255, 60) if (observation is not None or final_result) else (255, 210, 0)
        for tag_id, corners in markers:
            polygon = np.rint(corners).astype(np.int32)
            cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"ID {tag_id}",
                tuple(polygon[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        if observation is not None:
            p0 = tuple(int(round(v)) for v in observation.left_center_px)
            p1 = tuple(int(round(v)) for v in observation.right_center_px)
            cv2.line(canvas, p0, p1, (255, 255, 0), 2, cv2.LINE_AA)

        active_u_tag = (
            camera_u_tag_override
            if camera_u_tag_override is not None
            else (observation.camera_u_tag if observation is not None else None)
        )
        u_tag_pts = (
            self._project_frame_axes(active_u_tag, axis_len_m=0.04)
            if active_u_tag is not None
            else None
        )
        tcp_pts = (
            self._project_frame_axes(camera_tcp, axis_len_m=0.04)
            if camera_tcp is not None
            else None
        )

        # 先画 u_tag -> TCP 连线，再叠加双坐标系三轴确保箭头清晰可见。
        if u_tag_pts is not None and tcp_pts is not None:
            cv2.line(
                canvas,
                tuple(int(v) for v in u_tag_pts[0]),
                tuple(int(v) for v in tcp_pts[0]),
                (80, 220, 255),
                2,
                cv2.LINE_AA,
            )
        if u_tag_pts is not None:
            self._draw_projected_axes(
                canvas,
                u_tag_pts,
                frame_label=tag_frame_label,
                origin_color=(255, 220, 60),
                thickness=3,
            )
        if tcp_pts is not None:
            self._draw_projected_axes(
                canvas,
                tcp_pts,
                frame_label="TCP (Final)" if final_result else "TCP",
                origin_color=(80, 220, 255),
                thickness=3,
            )

        if final_result:
            status_line = f"FINAL CALIBRATED {tag_frame_label} & TCP"
        elif observation is not None:
            status_line = (
                f"{tag_frame_label} + TCP OK | Dist: {observation.distance_mm:.1f}mm  "
                f"NormalDiff: {observation.normal_angle_deg:.1f}deg  "
                f"Reproj: {observation.reproj_error_px:.2f}px"
            )
        else:
            status_line = f"{tag_frame_label} WAIT ({reason or 'no_observation'})"

        remaining_text = (
            "Calibrated"
            if final_result
            else (
                f"Remaining: {max(0.0, remaining_s):.1f}s"
                if remaining_s is not None
                else "Offline"
            )
        )
        progress_line = f"Valid frames: {valid_count}  {remaining_text}"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, 58), (0, 0, 0), -1)
        for idx, line in enumerate((status_line, progress_line)):
            cv2.putText(
                canvas,
                line,
                (8, 22 + idx * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA,
            )
        return canvas


def solve_vive_tcp(
    observations: Sequence[DualTagObservation],
    tracker_camera: np.ndarray,
    u_tag_tcp: np.ndarray,
    *,
    min_frames: int = DEFAULT_MIN_FRAMES,
    total_frames: int | None = None,
) -> ViveTcpSolution:
    """对多帧双 ArUco 观测做离群剔除与聚合，并计算 Vive Tracker 到 TCP 外参。

    Args:
        observations: 有效单帧双标签观测列表。
        tracker_camera: Vive Tracker 到相机的 4x4 米制外参 $T_{\\text{tracker}}^{\\text{cam}}$。
        u_tag_tcp: 双 tag 坐标系到 TCP 的 4x4 米制外参 $T_{\\text{u\\_tag}}^{\\text{tcp}}$。
        min_frames: 允许的最小有效内点帧数。
        total_frames: 可选的总处理帧数，仅用于写入质量统计。

    Returns:
        包含最终外参链与质量指标的 :class:`ViveTcpSolution`。

    Raises:
        ValueError: 有效帧或内点帧数不足、或输入矩阵非法时抛出。
    """
    t_tracker_cam = transform(tracker_camera)
    t_u_tag_tcp = transform(u_tag_tcp)
    camera_u_tag, metrics = aggregate_dual_tag_observations(
        observations, min_frames=min_frames, total_frames=total_frames
    )
    camera_tcp = transform(camera_u_tag @ t_u_tag_tcp)
    return ViveTcpSolution(
        tracker_tcp=transform(t_tracker_cam @ camera_tcp),
        camera_tcp=camera_tcp,
        camera_u_tag=camera_u_tag,
        u_tag_tcp=t_u_tag_tcp,
        tracker_camera=t_tracker_cam,
        metrics=metrics,
    )


def _pose_deviations(
    camera_from_tags: Sequence[np.ndarray], camera_from_reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """逐帧计算相对参考位姿的平移距离（米）和旋转角（度）。"""
    translation_m = np.empty(len(camera_from_tags), dtype=np.float64)
    rotation_deg = np.empty(len(camera_from_tags), dtype=np.float64)
    reference_from_camera = np.linalg.inv(camera_from_reference)
    for index, camera_from_tag in enumerate(camera_from_tags):
        delta = reference_from_camera @ camera_from_tag
        translation_m[index] = float(np.linalg.norm(delta[:3, 3]))
        rotation_deg[index] = float(
            np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())
        )
    return translation_m, rotation_deg


def aggregate_dual_tag_observations(
    observations: Sequence[DualTagObservation],
    *,
    min_frames: int = DEFAULT_MIN_FRAMES,
    total_frames: int | None = None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """剔除双标签离群帧，返回相机系下的米制双标签位姿和质量统计。"""
    if isinstance(min_frames, bool) or not isinstance(min_frames, int) or min_frames < 1:
        raise ValueError("min_frames 必须为正整数")
    if len(observations) < min_frames:
        raise ValueError(
            f"有效双 ArUco 观测帧不足：仅采集到 {len(observations)} 帧，至少需要 {min_frames} 帧；"
            "请确认左右指 ArUco 标签清晰完整且位于视野内"
        )

    matrices = [transform(obs.camera_u_tag) for obs in observations]
    initial_mean = mean_transform(matrices)

    # 用相对稳健初始位姿的偏差计算 MAD 离群阈值，阈值设有下限。
    t_errors_m, r_errors_deg = _pose_deviations(matrices, initial_mean)

    t_median = float(np.median(t_errors_m))
    r_median = float(np.median(r_errors_deg))
    t_mad = float(np.median(np.abs(t_errors_m - t_median))) * 1.4826
    r_mad = float(np.median(np.abs(r_errors_deg - r_median))) * 1.4826
    t_limit_m = max(t_median + OUTLIER_MAD_SCALE * t_mad, OUTLIER_TRANSLATION_FLOOR_M)
    r_limit_deg = max(r_median + OUTLIER_MAD_SCALE * r_mad, OUTLIER_ROTATION_FLOOR_DEG)

    inlier_indices = [
        idx
        for idx in range(len(matrices))
        if t_errors_m[idx] <= t_limit_m and r_errors_deg[idx] <= r_limit_deg
    ]
    if len(inlier_indices) < min_frames:
        raise ValueError(
            f"剔除离群帧后仅剩 {len(inlier_indices)} 帧（少于要求的 {min_frames} 帧），"
            "说明双标签位姿波动过大；请保持夹爪稳定并检查相机内参、畸变与标签尺寸设置"
        )

    inlier_obs = [observations[idx] for idx in inlier_indices]
    inlier_mats = [matrices[idx] for idx in inlier_indices]

    # 对内点计算无偏平移均值与 SO(3) 旋转均值。
    mean_translation = np.mean([mat[:3, 3] for mat in inlier_mats], axis=0)
    mean_rotation = Rotation.from_matrix(
        np.stack([mat[:3, :3] for mat in inlier_mats])
    ).mean().as_matrix()
    camera_u_tag = np.eye(4, dtype=np.float64)
    camera_u_tag[:3, :3] = mean_rotation
    camera_u_tag[:3, 3] = mean_translation
    camera_u_tag = transform(camera_u_tag)

    # 计算内点相对最终聚合结果的偏差，平移以毫米汇报。
    final_t_m, final_r_deg = _pose_deviations(inlier_mats, camera_u_tag)
    final_t_mm = [float(error_m) * 1000.0 for error_m in final_t_m]

    distances_mm = np.asarray([obs.distance_mm for obs in inlier_obs], dtype=np.float64)
    normal_angles = np.asarray([obs.normal_angle_deg for obs in inlier_obs], dtype=np.float64)
    coplanar_angles = np.asarray([obs.coplanar_angle_deg for obs in inlier_obs], dtype=np.float64)
    reproj_errors = np.asarray([obs.reproj_error_px for obs in inlier_obs], dtype=np.float64)

    metrics: dict[str, float | int] = {
        "total_frames": int(total_frames if total_frames is not None else len(observations)),
        "valid_frames": int(len(observations)),
        "inlier_frames": int(len(inlier_obs)),
        "rejected_outliers": int(len(observations) - len(inlier_obs)),
        "translation_rms_mm": float(np.sqrt(np.mean(np.square(final_t_mm)))),
        "translation_max_mm": float(np.max(final_t_mm)),
        "rotation_rms_deg": float(np.sqrt(np.mean(np.square(final_r_deg)))),
        "rotation_max_deg": float(np.max(final_r_deg)),
        "tag_distance_mean_mm": float(np.mean(distances_mm)),
        "tag_distance_std_mm": float(np.std(distances_mm)),
        "tag_distance_min_mm": float(np.min(distances_mm)),
        "tag_distance_max_mm": float(np.max(distances_mm)),
        "normal_angle_median_deg": float(np.median(normal_angles)),
        "normal_angle_max_deg": float(np.max(normal_angles)),
        "coplanar_angle_median_deg": float(np.median(coplanar_angles)),
        "reproj_error_median_px": float(np.median(reproj_errors)),
        "reproj_error_p95_px": float(np.percentile(reproj_errors, 95)),
    }
    return camera_u_tag, metrics


def decode_compressed_image_cdr(payload: bytes) -> np.ndarray:
    """解码 ROS2 XCDR1 小端 ``sensor_msgs/msg/CompressedImage`` 为 RGB 图像。

    Args:
        payload: 包含 4 字节 XCDR1 封装头的 CDR 消息字节串。

    Returns:
        解码后的三通道 RGB 图像数组（uint8）。

    Raises:
        ValueError: CDR 头部或图像负载格式无效时抛出。
    """
    _fmt, image_bytes = decode_compressed_image(payload)
    if not image_bytes:
        raise ValueError("CompressedImage 图像负载为空")
    bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("无法解码 CompressedImage 图像字节流")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _iter_mcap_frames(
    mcap_files: Sequence[Path],
    *,
    image_topic: str,
    frame_stride: int,
) -> Generator[np.ndarray, None, None]:
    """顺序遍历一个或多个 MCAP 文件中的压缩图像消息并解码为 RGB 帧。"""
    matched_messages = 0
    for mcap_file in mcap_files:
        with mcap_file.open("rb") as stream:
            reader = make_reader(stream)
            for _schema, _channel, message in reader.iter_messages(topics=[image_topic]):
                if matched_messages % frame_stride == 0:
                    yield decode_compressed_image_cdr(message.data)
                matched_messages += 1
    if matched_messages == 0:
        raise ValueError(
            f"在 MCAP 输入中未找到 topic 为 {image_topic!r} 的图像消息；"
            "请检查 --image-topic 设置是否正确"
        )


def _iter_video_frames(
    video_path: Path, *, frame_stride: int
) -> Generator[np.ndarray, None, None]:
    """通过 OpenCV 读取常规视频文件并按步长产出 RGB 图像帧。"""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"无法打开视频文件 {video_path}")
    frame_index = 0
    try:
        while True:
            ok, bgr = capture.read()
            if not ok or bgr is None:
                break
            if frame_index % frame_stride == 0:
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame_index += 1
    finally:
        capture.release()
    if frame_index == 0:
        raise ValueError(f"视频文件 {video_path} 不包含可读图像帧")


def iter_video_or_mcap_frames(
    input_path: Path,
    *,
    image_topic: str = DEFAULT_IMAGE_TOPIC,
    frame_stride: int = 1,
) -> tuple[str, Generator[np.ndarray, None, None]]:
    """自动识别视频文件、单个 ``.mcap`` 文件或 rosbag2 目录并返回帧迭代器。

    Args:
        input_path: 输入视频文件、``.mcap`` 文件或 rosbag2 目录路径。
        image_topic: 读取 MCAP 时使用的压缩图像 topic 名称。
        frame_stride: 抽帧步长（正整数，1 表示逐帧读取）。

    Returns:
        二元组 ``(mode, frame_iterator)``，其中 ``mode`` 为 ``"mcap"`` 或 ``"video"``。

    Raises:
        FileNotFoundError: 输入路径不存在时抛出。
        ValueError: 步长非法或目录内无 ``.mcap`` 文件时抛出。
    """
    if isinstance(frame_stride, bool) or not isinstance(frame_stride, int) or frame_stride < 1:
        raise ValueError("frame_stride 必须为正整数")
    source = Path(input_path).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"未找到离线标定输入路径 {source}")

    if source.is_dir():
        mcap_files = sorted(source.glob("*.mcap"))
        if not mcap_files:
            raise ValueError(f"目录 {source} 下未找到任何 .mcap 文件")
        return "mcap", _iter_mcap_frames(
            mcap_files, image_topic=image_topic, frame_stride=frame_stride
        )

    if source.suffix.lower() == ".mcap":
        return "mcap", _iter_mcap_frames(
            [source], image_topic=image_topic, frame_stride=frame_stride
        )

    return "video", _iter_video_frames(source, frame_stride=frame_stride)


def build_vive_tcp_payload(
    solution: ViveTcpSolution,
    *,
    source_info: dict[str, Any],
) -> dict[str, Any]:
    """构建标准 ``umi_vive_tcp_v1`` 输出 YAML 字典。"""
    source_block = dict(source_info)
    source_block.setdefault("created_at", datetime.now(UTC).isoformat())
    return {
        "schema": "umi_vive_tcp_v1",
        "tracker_tcp": solution.tracker_tcp.tolist(),
        "camera_tcp": solution.camera_tcp.tolist(),
        "camera_u_tag": solution.camera_u_tag.tolist(),
        "u_tag_tcp": solution.u_tag_tcp.tolist(),
        "tracker_camera": solution.tracker_camera.tolist(),
        "metrics": dict(solution.metrics),
        "source": source_block,
    }


def save_vive_tcp_yaml(path: Path, payload: dict[str, Any]) -> Path:
    """以同目录临时文件原子替换方式写出 Vive Tracker 到 TCP 外参 YAML。"""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(yaml.safe_dump(payload, sort_keys=False))
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
