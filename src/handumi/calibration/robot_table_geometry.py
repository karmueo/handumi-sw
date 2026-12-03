"""用散贴 AprilTag 的多视角原图角点标定 RM75B 基座，并以新腕部机位独立验收。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from handumi.calibration.robot_table_camera import _Camera, _matrix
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


def _observations(views, tags, camera):
    """转换已登记标签的观测，记录空视角和无效候选的组号及原因。"""
    observations, rejected = [], []
    for frame, view in enumerate(views):
        group = str(view["group"])
        parent_cam = transform(view["T_parent_cam"])
        count = 0
        for tag, raw in view["corners"].items():
            tag = int(tag)
            if tag not in tags:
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
            rejected.append(dict(group=group, reason="缺少可用的登记标签观测"))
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


def _connected_tags(observations, anchor_tag_id):
    """返回通过同一帧共视关系连到锚点的标签；重复的组号不能创造共视。"""
    observed = {obs.tag for obs in observations}
    if anchor_tag_id not in observed:
        raise ValueError(f"手持 UMI 缺少定义地图的 ID {anchor_tag_id}")
    by_frame = defaultdict(set)
    for obs in observations:
        by_frame[obs.frame].add(obs.tag)
    connected = {anchor_tag_id}
    while True:
        expanded = connected.union(*(ids for ids in by_frame.values() if ids & connected))
        if expanded == connected:
            break
        connected = expanded
    return connected


def solve_geometry(umi_views: list[dict], wrist_views: list[dict], tags: dict[int, dict],
                   umi_camera: dict, wrist_camera: dict, *, anchor_tag_id: int = 0) -> dict:
    """用锚点定义地图坐标系，对所有可用标签拟合基座到桌面的米制变换。"""
    if anchor_tag_id not in tags:
        raise ValueError(f"tags 须包含地图锚点 ID {anchor_tag_id}")
    hand_camera, robot_camera = _Camera(umi_camera), _Camera(wrist_camera)
    hand, rejected_hand = _observations(umi_views, tags, hand_camera)
    robot, rejected_robot = _observations(wrist_views, tags, robot_camera)
    # 相机位姿固定时，联合角点代价可按 T_table_tag 精确分离，再以锚点固定地图坐标系。
    table_tags, hand_errors = {}, []
    for tag in sorted(tags):
        observations = [obs for obs in hand if obs.tag == tag]
        try:
            table_tags[tag], errors = _fit(observations, {tag: np.eye(4)}, hand_camera, multiview=True)
        except ValueError as exc:
            if tag == anchor_tag_id:
                raise ValueError(f"地图锚点 ID {tag} 建图失败：{exc}") from exc
            rejected_hand.append(dict(tag_id=tag, reason=str(exc)))
            continue
        hand_errors.extend(errors)
    connected = _connected_tags([obs for obs in hand if obs.tag in table_tags], anchor_tag_id)
    for tag in sorted(table_tags.keys() - connected):
        del table_tags[tag]
        rejected_hand.append(dict(tag_id=tag, reason=f"未与 ID {anchor_tag_id} 共视连通"))
    hand_errors = [row for row in hand_errors if row["tag_id"] in table_tags]
    rejected_robot.extend(
        dict(group=obs.group, tag_id=obs.tag, reason="没有可用的手持标签地图位姿")
        for obs in robot if obs.tag not in table_tags
    )
    robot = [obs for obs in robot if obs.tag in table_tags]
    wrist_fit_tag_ids = sorted({obs.tag for obs in robot})
    table_map = table_tags[anchor_tag_id]
    tag_map = {tag: np.linalg.inv(table_map) @ pose for tag, pose in table_tags.items()}
    tag_map[anchor_tag_id] = np.eye(4)
    base_map, wrist_errors = _fit(robot, tag_map, robot_camera, multiview=True)
    table_base = transform(table_map @ np.linalg.inv(base_map))
    anchor_obs = [obs for obs in robot if obs.tag == anchor_tag_id]
    baseline, baseline_reason = None, None
    if len(anchor_obs) == len(robot):
        baseline = table_base.tolist()
    else:
        try:
            base_anchor, _ = _fit(anchor_obs, {anchor_tag_id: np.eye(4)}, robot_camera, multiview=True)
            baseline = (table_map @ np.linalg.inv(base_anchor)).tolist()
        except ValueError as exc:
            baseline_reason = str(exc)
    return {
        "anchor_tag_id": anchor_tag_id,
        "wrist_fit_tag_ids": wrist_fit_tag_ids,
        "T_table_base": table_base.tolist(), "T_base_table": np.linalg.inv(table_base).tolist(),
        "T_table_M": table_map.tolist(), "T_base_M": base_map.tolist(),
        "map": {str(tag): pose.tolist() for tag, pose in tag_map.items()}, "baseline": baseline,
        "diagnostics": {"umi": hand_errors, "wrist": wrist_errors,
                        "rejected_umi": rejected_hand, "rejected_wrist": rejected_robot,
                        "baseline_groups": sorted({obs.group for obs in anchor_obs}),
                        "baseline_reason": baseline_reason},
    }


def _error_row(table_base, base_tag, reference, group, tag):
    """计算相对地图的位置偏差（毫米）和姿态角，以及相对桌面的倾角（度）。"""
    predicted = table_base @ base_tag
    delta = 1000. * (predicted[:3, 3] - reference[:3, 3])
    orientation = Rotation.from_matrix(reference[:3, :3].T @ predicted[:3, :3])
    normal = predicted[:3, 2]
    tilt = np.arctan2(np.linalg.norm(normal[:2]), abs(normal[2]))
    return dict(group=group, tag_id=tag, horizontal_mm=float(np.linalg.norm(delta[:2])),
                dz_mm=float(delta[2]), distance_mm=float(np.linalg.norm(delta)),
                angle_deg=float(np.rad2deg(orientation.magnitude())), tilt_deg=float(np.rad2deg(tilt)))


def _maxima(rows):
    """汇总一批独立验收组的四项最大偏差；缺测时留空。"""
    return {
        "groups": sorted({row["group"] for row in rows}),
        "max_horizontal_mm": max((row["horizontal_mm"] for row in rows), default=None),
        "max_abs_dz_mm": max((abs(row["dz_mm"]) for row in rows), default=None),
        "max_distance_mm": max((row["distance_mm"] for row in rows), default=None),
        "max_angle_deg": max((row["angle_deg"] for row in rows), default=None),
    }


def verify_geometry(
    result: dict, wrist_views: list[dict], tags: dict[int, dict], wrist_camera: dict, *,
    center_distance_tag_ids: list[int] | None = None,
) -> dict:
    """比较固定地图和独立腕部观测，报告位置偏差（毫米）及可选的三维中心距（米）。"""
    table_map = transform(result["T_table_M"])
    references = {int(tag): table_map @ transform(pose) for tag, pose in result["map"].items()}
    center_distance = None
    if center_distance_tag_ids is not None:
        missing = sorted(set(center_distance_tag_ids) - references.keys())
        if missing:
            raise ValueError(f"中心距标签缺少地图位姿，ID {missing}")
        first, second = center_distance_tag_ids
        delta = references[first][:3, 3] - references[second][:3, 3]
        center_distance = float(np.linalg.norm(delta))

    camera_robot = _Camera(wrist_camera)
    robot, rejected = _observations(wrist_views, tags, camera_robot)
    grouped = defaultdict(list)
    for obs in robot:
        grouped[(obs.group, obs.tag)].append(obs)
    rows, baseline_rows, wrist_fits = [], [], []
    table_base = transform(result["T_table_base"])
    baseline = transform(result["baseline"]) if result["baseline"] is not None else None
    for (group, tag), observations in grouped.items():
        if tag not in references:
            rejected.append(dict(group=group, tag_id=tag, reason="标签缺少已求解的手持地图位姿"))
            continue
        try:
            base_tag, fit = _fit(observations, {tag: np.eye(4)}, camera_robot, multiview=False)
            wrist_fits.extend(fit)
        except ValueError as exc:
            rejected.append(dict(group=group, tag_id=tag, reason=str(exc)))
            continue
        args = (base_tag, references[tag], group, tag)
        rows.append(_error_row(table_base, *args))
        if baseline is not None:
            baseline_rows.append(_error_row(baseline, *args))
    return dict(rows=rows, baseline_rows=baseline_rows, rejected=rejected, wrist_fits=wrist_fits,
                center_distance_m=center_distance, references={str(tag): pose.tolist() for tag, pose in references.items()},
                summary=_maxima(rows), baseline_summary=_maxima(baseline_rows))
