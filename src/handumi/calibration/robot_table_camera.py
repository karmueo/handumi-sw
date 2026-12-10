"""离线桌面标定使用的相机模型、标签检测与外参读取。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from handumi.calibration.umi import transform

_TAG_FAMILIES = {
    "tag16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "tag25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "tag36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "tag36h11": cv2.aruco.DICT_APRILTAG_36h11,
}


def _yaml(path):
    """读取本机标定文件并检查顶层是否为映射。"""
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} 需要 YAML 映射")
    return value


def _camera(node, model):
    """校验光学模型、焦距、畸变维数和原始流分辨率。"""
    if model in ("equidistant", "fisheye"):
        model, sizes = "equidistant", (4,)
    elif model in ("pinhole", "radtan", "plumb_bob", "rational_polynomial"):
        model, sizes = "pinhole", (4, 5, 8, 12, 14)
    else:
        raise ValueError(f"不支持的相机畸变模型 {model!r}")
    resolution = node["resolution"]
    if not isinstance(resolution, list) or len(resolution) != 2 or any(
        type(x) is not int or x <= 0 for x in resolution
    ):
        raise ValueError("相机标定需要实际分辨率 [width, height]")
    intrinsics = np.asarray(node["intrinsics"], dtype=float)
    distortion = np.asarray(node.get("distortion_coeffs", node.get("distortion")), dtype=float)
    if (intrinsics.shape != (4,) or not np.all(np.isfinite(intrinsics))
            or np.any(intrinsics[:2] <= 0)):
        raise ValueError("相机内参需要 [fx, fy, cx, cy]，焦距为正")
    if distortion.ndim != 1 or len(distortion) not in sizes or not np.all(np.isfinite(distortion)):
        raise ValueError(f"{model} 畸变参数需要 {sizes} 个有限值")
    return dict(model=model, resolution=resolution, intrinsics=intrinsics.tolist(),
                distortion=distortion.tolist())


def load_wrist_intrinsics(
    path: str | Path, *, default_model: str | None = None
) -> dict[str, Any]:
    """读取顶层或 cam0 内参，校验图像分辨率、焦距和对应的畸变模型。"""
    source = _yaml(path)
    node = source.get("cam0", source)
    if not isinstance(node, dict):
        raise TypeError("腕相机内参须为 cam0 或顶层光学参数映射")
    return _camera(node, node.get("distortion_model", default_model))


def load_flange_from_camera(path: str | Path) -> np.ndarray:
    """读取第 2.6 节的手眼外参并返回相机光学系到 Link7 的米制变换。"""
    source = _yaml(path)
    forward = source.get("T_flange_cam")
    optical = source.get("cam0", {})
    if not isinstance(optical, dict):
        raise TypeError(f"{path} 的 cam0 需要手眼外参映射")
    reverse = optical.get("T_cam_hand")
    if forward is None and reverse is None:
        raise ValueError(f"{path} 缺少手眼外参 T_flange_cam 或 cam0.T_cam_hand")
    if reverse is None:
        return transform(forward)
    inverse = np.linalg.inv(transform(reverse))
    if forward is not None and not np.allclose(inverse, transform(forward), atol=1e-6):
        raise ValueError(f"{path} 的两种手眼外参方向不互逆")
    return inverse


class _Camera:
    """按对应图像流的内参，在原始像素与去畸变坐标之间转换。"""

    def __init__(self, config):
        """检查内参焦距、畸变模型及系数长度。"""
        fx, fy, cx, cy = config["intrinsics"]
        self.matrix = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        self.dist = np.asarray(config["distortion"], dtype=float).reshape(-1)
        self.fisheye = config["model"] == "equidistant"
        if (config["model"] not in {"equidistant", "pinhole"}
                or not np.isfinite(self.matrix).all() or min(fx, fy) <= 0
                or not np.isfinite(self.dist).all()
                or self.dist.size not in ((4,) if self.fisheye else (0, 4, 5, 8, 12, 14))):
            raise ValueError("相机内参或畸变模型无效")

    def project(self, points):
        """将已位于光学系的米制点投影回该图像流的原始像素。"""
        shape = points.shape[:-1] + (2,)
        points = np.ascontiguousarray(points.reshape(-1, 1, 3))
        projection = cv2.fisheye.projectPoints if self.fisheye else cv2.projectPoints
        pixels, _ = projection(points, np.zeros(3), np.zeros(3), self.matrix, self.dist)
        return pixels.reshape(shape)

    def square_candidates(self, points: np.ndarray, pixels: np.ndarray) -> list[np.ndarray]:
        """按编码四角的物理顺序解平面 PnP，保留正深度且可见正面的候选。"""
        undistort = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
        corrected = undistort(pixels.reshape(4, 1, 2), self.matrix, self.dist)
        # 在 +Y 朝图像下方的平面坐标中运行 IPPE，避免正俯视时其轴角恰在 π 处。
        flip = np.diag([1., -1., -1.])
        ok, rotations, translations, _ = cv2.solvePnPGeneric(
            points @ flip, corrected, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE
        )
        # 近乎正视且光心正对标签中心时，IPPE 的对称双解可能全是 NaN。
        if not ok or not any(np.isfinite(r).all() and np.isfinite(t).all()
                             for r, t in zip(rotations, translations, strict=True)):
            ok, rotations, translations, _ = cv2.solvePnPGeneric(
                points @ flip, corrected, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE
            )
        candidates = []
        if ok:
            for rvec, tvec in zip(rotations, translations, strict=True):
                if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
                    continue
                pose = _matrix(rvec.ravel(), tvec.ravel())
                pose[:3, :3] = pose[:3, :3] @ flip
                camera_points = points @ pose[:3, :3].T + pose[:3, 3]
                if (np.isfinite(camera_points).all() and np.min(camera_points[:, 2]) > 0
                        and np.dot(pose[:3, 2], pose[:3, 3]) < 0):
                    candidates.append(pose)
        return candidates


def _matrix(rotation_vector, translation):
    """将轴角（弧度）和平移（米）合成齐次变换。"""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(rotation_vector).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def _detect(jpeg, camera, detector, accepted):
    """按编码顺序读取登记标签的亚像素四角，按其内部纹理计算局部清晰度。"""
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE) if jpeg else None
    if gray is None:
        raise ValueError("无法解码标定图像")
    if list(gray.shape[::-1]) != camera["resolution"]:
        raise ValueError(f"图像分辨率 {gray.shape[::-1]} 与内参 {camera['resolution']} 不符")
    raw, ids, _ = detector.detectMarkers(gray)
    corners, sharpness = {}, []
    if ids is not None:
        ids = ids.ravel().tolist()
        counts = Counter(ids)
        for tag, polygon in zip(ids, raw, strict=True):
            if tag not in accepted or counts[tag] != 1:
                continue
            points = polygon.reshape(4, 2)
            corners[tag] = points.astype(float)
            x, y, w, h = cv2.boundingRect(points)
            patch = gray[y:y + h, x:x + w]
            mask = np.zeros_like(patch)
            cv2.fillConvexPoly(mask, np.rint(points - (x, y)).astype(np.int32), 1)
            edges = cv2.Laplacian(patch, cv2.CV_32F)
            sharpness.append(float(np.var(edges[mask > 0])))
    return corners, float(np.mean(sharpness)) if sharpness else 0.


def make_detector(family: str) -> cv2.aruco.ArucoDetector:
    """创建与当前会话的 AprilTag 标签族对应的亚像素检测器。"""
    if family not in _TAG_FAMILIES:
        raise ValueError(f"未知标签族 {family!r}，支持 {', '.join(_TAG_FAMILIES)}")
    dictionary = cv2.aruco.getPredefinedDictionary(_TAG_FAMILIES[family])
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, parameters)
