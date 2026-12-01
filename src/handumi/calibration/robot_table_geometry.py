"""用散贴 AprilTag 的多视角原图角点标定 RM75B 基座，并独立评估留出标签。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from handumi.calibration.umi import transform


@dataclass
class _Observation:
    """一枚标签在一次曝光中的校正依据及正深度 PnP 初值。"""

    group: str
    frame: int
    tag: int
    parent_cam: np.ndarray
    pixels: np.ndarray
    local: np.ndarray
    candidates: list[np.ndarray]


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

    def square_candidates(self, points, pixels):
        """按编码四角的物理顺序解平面 PnP，保留正深度且可见正面的候选。"""
        undistort = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
        corrected = undistort(pixels.reshape(4, 1, 2), self.matrix, self.dist)
        # 在 +Y 朝图像下方的平面坐标中运行 IPPE，避免正俯视时其轴角恰在 π 处。
        flip = np.diag([1., -1., -1.])
        ok, rotations, translations, _ = cv2.solvePnPGeneric(
            points @ flip, corrected, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE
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


def _observations(views, tags, role, camera):
    """转换参与该阶段的观测，记录空视角和无效候选的组号及原因。"""
    observations, rejected = [], []
    for frame, view in enumerate(views):
        group = str(view["group"])
        parent_cam = transform(view["T_parent_cam"])
        count = 0
        for tag, raw in view["corners"].items():
            tag = int(tag)
            if tag not in tags or tags[tag]["role"] != role:
                continue
            size = tags[tag]["size_m"]
            if not np.isfinite(size) or size <= 0:
                raise ValueError(f"ID {tag} 检测边长必须为正，单位为米")
            points = (size / 2) * np.array([[-1, 1, 0.], [1, 1, 0.], [1, -1, 0.], [-1, -1, 0.]])
            pixels = np.asarray(raw, dtype=float)
            if (pixels.shape != (4, 2) or not np.isfinite(pixels).all()
                    or not cv2.isContourConvex(pixels.astype(np.float32))):
                rejected.append(dict(group=group, tag_id=tag, reason="编码四角退化或无效"))
                continue
            candidates = camera.square_candidates(points, pixels)
            if not candidates:
                rejected.append(dict(group=group, tag_id=tag, reason="无正深度的标签正面 PnP 解"))
                continue
            observations.append(_Observation(group, frame, tag, parent_cam, pixels, points, candidates))
            count += 1
        if not count:
            rejected.append(dict(group=group, reason=f"缺少可用的 {role} 标签观测"))
    return observations, rejected


def _fit(observations, object_from_tag, camera, *, multiview):
    """固定已知相机和几何，最小化全部原图角点的 Huber 残差，仅优化一个 SE(3)。"""
    if not observations:
        raise ValueError("缺少标签观测")
    parents = np.stack([obs.parent_cam for obs in observations])
    if multiview and (len({obs.group for obs in observations}) < 2
                      or np.linalg.norm(np.ptp(parents[:, :3, 3], axis=0)) < 0.001):
        raise ValueError("缺少独立视角：相机光心需要从不同停稳位置观察")
    camera_from_parent = np.linalg.inv(parents)[:, None, :3]
    known_poses = [object_from_tag[obs.tag] for obs in observations]
    points = np.array([obs.local @ known[:3, :3].T + known[:3, 3]
                       for obs, known in zip(observations, known_poses, strict=True)])
    pixels = np.stack([obs.pixels for obs in observations])

    def differences(pose):
        """返回 N×4×2 像素残差；负深度不能成为可用的拟合解。"""
        parent_points = points @ pose[:3, :3].T + pose[:3, 3]
        optical = (camera_from_parent[..., :3] @ parent_points[..., None])[..., 0]
        optical += camera_from_parent[..., 3]
        delta = camera.project(optical) - pixels
        delta[optical[..., 2] <= 0] = 1e6
        return delta

    def robust_score(delta):
        """计算与主求解中一像素 Huber 转折点一致的残差代价。"""
        absolute = np.abs(delta)
        return float(np.mean(np.where(absolute < 1., absolute**2, 2.*absolute - 1.)))

    # 从时间分布覆盖全批次的观测挑初值，两类平面候选均在全部原图上比较。
    candidates = []
    for index in np.linspace(0, len(observations) - 1, min(12, len(observations)), dtype=int):
        obs = observations[index]
        for camera_tag in obs.candidates:
            pose = obs.parent_cam @ camera_tag @ np.linalg.inv(known_poses[index])
            candidates.append((robust_score(differences(pose)), pose))
    candidates.sort(key=lambda entry: entry[0])
    preferred = candidates[0][1]

    def different(first, second):
        """仅将相差超过五度的旋转当作不同的平面支路。"""
        return Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude() > np.deg2rad(5)

    seeds = [preferred]
    for _, pose in candidates[1:]:
        if different(preferred, pose):
            seeds.append(pose)
            break
    fits = []
    for seed in seeds:
        def residual(step, initial=seed):
            """在初值局部参数化，避免接近 180° 时的轴角不连续。"""
            return differences(initial @ _matrix(step[:3], step[3:])).ravel()

        opt = least_squares(residual, np.zeros(6), loss="huber", f_scale=1., max_nfev=120)
        if not opt.success or np.linalg.matrix_rank(opt.jac) < 6:
            continue
        pose = seed @ _matrix(opt.x[:3], opt.x[3:])
        delta = differences(pose)
        if not np.isfinite(delta).all() or np.any(np.abs(delta) >= 1e6):
            continue
        fits.append((robust_score(delta), pose, delta))
    if not fits:
        raise ValueError("标签几何退化、负深度或优化未收敛")
    fits.sort(key=lambda fit: fit[0])
    score, pose, delta = fits[0]
    if len(fits) > 1 and different(pose, fits[1][1]) and fits[1][0] - score < 0.04:
        raise ValueError("平面位姿存在无法由观测区分的歧义，请增加斜视角")
    error_vectors = np.linalg.norm(delta, axis=-1)
    residuals = []
    for obs, known, errors in zip(observations, known_poses, error_vectors, strict=True):
        fitted_camera_tag = np.linalg.inv(obs.parent_cam) @ pose @ known
        residuals.append({
            "group": obs.group, "tag_id": obs.tag, "rms_px": float(np.sqrt(np.mean(errors**2))),
            "T_cam_tag_fit": fitted_camera_tag.tolist(),
            "T_cam_tag_pnp_candidates": [candidate.tolist() for candidate in obs.candidates],
        })
    return pose, residuals


def _check_map_connected(observations, requested):
    """验证求解标签能在单帧共视关系中连到 ID 0；重复的组号不能创造共视。"""
    observed = {obs.tag for obs in observations}
    if 0 not in observed:
        raise ValueError("手持 UMI 缺少定义地图的 ID 0")
    by_frame = defaultdict(set)
    for obs in observations:
        by_frame[obs.frame].add(obs.tag)
    connected = {0}
    while True:
        expanded = connected.union(*(ids for ids in by_frame.values() if ids & connected))
        if expanded == connected:
            break
        connected = expanded
    if requested - connected:
        raise ValueError(f"求解标签缺失或未与 ID 0 共视连通：{sorted(requested - connected)}")


def solve_geometry(umi_views: list[dict], wrist_views: list[dict], tags: dict[int, dict],
                   umi_camera: dict, wrist_camera: dict) -> dict:
    """仅用求解视角和标签估计基座到桌面的米制变换，附地图、基线及像素残差。"""
    fit_ids = {tag for tag, spec in tags.items() if spec["role"] == "fit"}
    if 0 not in fit_ids or 1 in fit_ids or len(fit_ids) < 2:
        raise ValueError("多标签拟合需登记 ID 0 和其他求解标签，ID 1 须留作验收")
    hand_camera, robot_camera = _Camera(umi_camera), _Camera(wrist_camera)
    hand, rejected_hand = _observations(umi_views, tags, "fit", hand_camera)
    robot, rejected_robot = _observations(wrist_views, tags, "fit", robot_camera)
    _check_map_connected(hand, fit_ids)
    if len({obs.tag for obs in robot}) < 2:
        raise ValueError("腕侧多标签定位需要观测至少两个已建图标签")
    # 相机位姿固定时，联合角点代价可按 T_table_tag 精确分离，再以 ID 0 固定地图规范。
    table_tags, hand_errors = {}, []
    for tag in sorted(fit_ids):
        observations = [obs for obs in hand if obs.tag == tag]
        table_tags[tag], errors = _fit(observations, {tag: np.eye(4)}, hand_camera, multiview=True)
        hand_errors.extend(errors)
    table_map = table_tags[0]
    tag_map = {tag: np.linalg.inv(table_map) @ pose for tag, pose in table_tags.items()}
    tag_map[0] = np.eye(4)
    base_map, wrist_errors = _fit(robot, tag_map, robot_camera, multiview=True)
    table_base = transform(table_map @ np.linalg.inv(base_map))
    anchor_obs = [obs for obs in robot if obs.tag == 0]
    baseline, baseline_reason = None, None
    try:
        base_anchor, _ = _fit(anchor_obs, {0: np.eye(4)}, robot_camera, multiview=True)
        baseline = (table_map @ np.linalg.inv(base_anchor)).tolist()
    except ValueError as exc:
        baseline_reason = str(exc)
    return {
        "T_table_base": table_base.tolist(), "T_base_table": np.linalg.inv(table_base).tolist(),
        "T_table_M": table_map.tolist(), "T_base_M": base_map.tolist(),
        "map": {str(tag): pose.tolist() for tag, pose in tag_map.items()}, "baseline": baseline,
        "diagnostics": {"umi": hand_errors, "wrist": wrist_errors,
                        "rejected_umi": rejected_hand, "rejected_wrist": rejected_robot,
                        "baseline_groups": sorted({obs.group for obs in anchor_obs}),
                        "baseline_reason": baseline_reason},
    }


def _error_row(table_base, base_tag, reference, group, region, tag):
    """在桌面系计算水平、带符号高度和三维误差（毫米），以及姿态角（度）。"""
    predicted = table_base @ base_tag
    delta = 1000. * (predicted[:3, 3] - reference[:3, 3])
    orientation = Rotation.from_matrix(reference[:3, :3].T @ predicted[:3, :3])
    return dict(group=group, region=region, tag_id=tag, horizontal_mm=float(np.linalg.norm(delta[:2])),
                dz_mm=float(delta[2]), distance_mm=float(np.linalg.norm(delta)),
                angle_deg=float(np.rad2deg(orientation.magnitude())))


def _region_maxima(rows, regions):
    """按操作区汇总同一解法的独立组数及四项最大偏差；缺测时留空。"""
    summaries = {}
    for region in dict.fromkeys(regions):
        samples = [row for row in rows if row["region"] == region]
        summaries[region] = {
            "groups": sorted({row["group"] for row in samples}),
            "max_horizontal_mm": max((row["horizontal_mm"] for row in samples), default=None),
            "max_abs_dz_mm": max((abs(row["dz_mm"]) for row in samples), default=None),
            "max_distance_mm": max((row["distance_mm"] for row in samples), default=None),
            "max_angle_deg": max((row["angle_deg"] for row in samples), default=None),
        }
    return summaries


def verify_geometry(result: dict, umi_views: list[dict], wrist_views: list[dict], tags: dict[int, dict],
                    umi_camera: dict, wrist_camera: dict) -> dict:
    """独立拟合手持留出参考并评估每个 V 组；返回逐组误差及 ID 0–1 三维中心距（米）。"""
    camera_hand, camera_robot = _Camera(umi_camera), _Camera(wrist_camera)
    hand, rejected_hand = _observations(umi_views, tags, "holdout", camera_hand)
    robot, rejected_robot = _observations(wrist_views, tags, "holdout", camera_robot)
    rejected = list(rejected_robot)
    references = {}
    for tag, spec in tags.items():
        if spec["role"] == "holdout":
            try:
                references[tag], _ = _fit([obs for obs in hand if obs.tag == tag], {tag: np.eye(4)},
                                          camera_hand, multiview=True)
            except ValueError as exc:
                rejected_hand.append(dict(tag_id=tag, reason=str(exc)))
    regions = {str(v["group"]): v["region"] for v in wrist_views}
    grouped = defaultdict(list)
    for obs in robot:
        grouped[(obs.group, obs.tag)].append(obs)
    rows, baseline_rows, wrist_fits = [], [], []
    table_base = transform(result["T_table_base"])
    for (group, tag), observations in grouped.items():
        if tag not in references:
            rejected.append(dict(group=group, tag_id=tag, reason="缺少独立手持留出参考"))
            continue
        try:
            base_tag, fit = _fit(observations, {tag: np.eye(4)}, camera_robot, multiview=False)
            wrist_fits.extend(fit)
        except ValueError as exc:
            rejected.append(dict(group=group, tag_id=tag, reason=str(exc)))
            continue
        args = (base_tag, references[tag], group, regions[group], tag)
        rows.append(_error_row(table_base, *args))
        if result["baseline"] is not None:
            baseline_rows.append(_error_row(transform(result["baseline"]), *args))
    center_distance = None
    if 1 in references:
        center_distance = float(np.linalg.norm(references[1][:3, 3] - transform(result["T_table_M"])[:3, 3]))
    return dict(rows=rows, baseline_rows=baseline_rows, regions=_region_maxima(rows, regions.values()),
                baseline_regions=_region_maxima(baseline_rows, regions.values()), rejected=rejected,
                rejected_umi=rejected_hand, wrist_fits=wrist_fits, center_distance_m=center_distance,
                references={str(tag): pose.tolist() for tag, pose in references.items()})
