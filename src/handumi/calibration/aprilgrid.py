"""检测桌面标定使用的 AprilGrid 标签并估计板面位姿。"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

TAG_SIDE_M = 0.055
TAG_PITCH_M = TAG_SIDE_M * 1.3
MIN_TAGS = 6


def refine_tag_corners(gray: np.ndarray, corners: np.ndarray) -> np.ndarray | None:
    """定位标签黑色方块的外边界；边界不清晰或不完整时返回 None。

    参数为单通道图像和检测器返回的四角，返回同顺序的图像坐标。
    在归一化标签的四边中部寻找黑白交界，避开角部可能相接的黑色方块。
    """
    corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(corners).all() or abs(cv2.contourArea(corners)) < 16:
        return None
    target = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], np.float32)
    mapping = cv2.getPerspectiveTransform(corners, target)
    if abs(np.linalg.det(mapping)) < 1e-12:
        return None
    patch = cv2.warpPerspective(gray, mapping, (300, 300), borderValue=255)
    black, white = np.percentile(patch[80:220, 80:220], [15, 85])
    if white - black < 35:
        return None
    threshold = (black + white) / 2
    profiles = (
        np.median(patch[135:165, :], axis=0),
        np.median(patch[:, 135:165], axis=1),
    )
    edges = []
    for axis, start, stop, step in (
        (0, 105, 74, -1),
        (1, 105, 74, -1),
        (0, 195, 226, 1),
        (1, 195, 226, 1),
    ):
        profile = profiles[axis]
        if profile[start] >= threshold:
            return None
        for position in range(start + step, stop, step):
            if profile[position] >= threshold:
                previous = position - step
                dark, light = float(profile[previous]), float(profile[position])
                fraction = (threshold - dark) / max(light - dark, 1e-6)
                edges.append(previous + step * fraction)
                break
        else:
            return None
    left, top, right, bottom = edges
    box = np.array(
        [[[left, top], [right, top], [right, bottom], [left, bottom]]], np.float32
    )
    refined = cv2.perspectiveTransform(box, np.linalg.inv(mapping)).reshape(4, 2)
    height, width = gray.shape
    if (
        not np.isfinite(refined).all()
        or np.any(refined[:, 0] < 0)
        or np.any(refined[:, 0] >= width)
        or np.any(refined[:, 1] < 0)
        or np.any(refined[:, 1] >= height)
    ):
        return None
    return refined


def board_detector() -> cv2.aruco.ArucoDetector:
    """创建 AprilGrid 检测器；参数针对倾斜板面上被透视压缩的小标签。

    3–23 像素、步长 4 的自适应阈值窗口和更宽松的多边形近似，可避免标签黑边与
    AprilGrid 角块在窄间隙处连成一片而丢失候选框；更大的窗口不增加检出，
    只增加耗时。周长下限约为图像长边的 5%（1080p 下标签边长约 24 px），
    远小于实际最小标签，用于提前丢弃背景小轮廓。缩小比特采样边距以
    容忍透视压缩后的格子偏移。误检仍由 ID 范围、重复 ID、边界修正和 PnP 拒绝。
    """
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    dictionary.maxCorrectionBits = 3
    parameters = cv2.aruco.DetectorParameters()
    parameters.errorCorrectionRate = 1.0
    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = 23
    parameters.adaptiveThreshWinSizeStep = 4
    parameters.minMarkerPerimeterRate = 0.05
    parameters.polygonalApproxAccuracyRate = 0.05
    parameters.perspectiveRemovePixelPerCell = 16
    parameters.perspectiveRemoveIgnoredMarginPerCell = 0.13
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
    return cv2.aruco.ArucoDetector(dictionary, parameters)


def detect_board_details(
    rgb: np.ndarray, matrix: np.ndarray, distortion: np.ndarray, *,
    stats: dict | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, list[tuple[int, np.ndarray]]]:
    """返回标定观测和精修后的原图角点，观测不足时仍保留已检测标签。

    传入 ``stats`` 字典时写入检测器原始标签数和被拒候选数，便于区分
    候选框丢失与边界修正拒绝。
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, rejected = board_detector().detectMarkers(gray)
    if stats is not None:
        stats["aruco_tag_count"] = 0 if ids is None else int(
            np.count_nonzero((ids >= 0) & (ids < 36))
        )
        stats["rejected_candidate_count"] = len(rejected)
    if ids is None:
        return None, []
    points, pixels, markers = [], [], []
    for corner, tag_id in zip(corners, ids.reshape(-1)):
        if not 0 <= tag_id < 36:
            continue
        marker = refine_tag_corners(gray, corner)
        if marker is None:
            continue
        markers.append((int(tag_id), marker))
        # 沿用参考项目 Kalibr 板的角点映射 [1,0,3,2]。
        x, y = (tag_id % 6) * TAG_PITCH_M, (tag_id // 6) * TAG_PITCH_M
        points.extend(
            [[x, y, 0], [x + TAG_SIDE_M, y, 0], [x + TAG_SIDE_M, y + TAG_SIDE_M, 0], [x, y + TAG_SIDE_M, 0]]
        )
        pixels.extend(marker[[1, 0, 3, 2]])
    if len(markers) < MIN_TAGS:
        return None, markers
    points, pixels = np.asarray(points, float), np.asarray(pixels, float)
    undistorted = cv2.fisheye.undistortPoints(
        pixels.reshape(-1, 1, 2), matrix, distortion.reshape(4, 1), P=matrix
    )
    tag_ids = np.array([tag_id for tag_id, _ in markers])
    if len(np.unique(tag_ids)) != len(markers):
        return None, markers
    ok, rotation, translation = cv2.solvePnP(points, undistorted, matrix, np.zeros(4))
    if not ok or translation[2, 0] <= 0:
        return None, markers
    camera_board = np.eye(4)
    camera_board[:3, :3] = Rotation.from_rotvec(rotation.reshape(3)).as_matrix()
    camera_board[:3, 3] = translation.reshape(3)
    return (points, pixels, camera_board), markers
