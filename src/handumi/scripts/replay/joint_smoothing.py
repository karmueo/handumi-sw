"""为 RM75B 转换结果平滑关节速度突变，并复核 TCP 与连续碰撞。"""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np

from handumi.dataset.episode_solve_cache import array_digest
from handumi.robots.kinematics import optimization_score_from_errors, rotation_error_deg
from handumi.robots.utils import mat_to_pose7, pose_mul

JOINT_SMOOTHING_VERSION = "rm75b-local-acceleration-v1"


def _smoothed_arm(arm: np.ndarray, weight: float) -> np.ndarray:
    """最小化关节角偏差与二阶差分，固定首尾各两帧以衔接原轨迹。"""
    system = np.eye(len(arm))
    difference = np.diff(system, n=2, axis=0)
    penalty = weight * (difference.T @ difference)
    interior = slice(2, -2)
    delta = np.linalg.solve((system + penalty)[interior, interior], -(penalty @ arm)[interior])
    candidate = arm.copy()
    candidate[interior] += delta.astype(candidate.dtype)
    return candidate


def smooth_rm75b_rollout(
    rollout: dict[str, np.ndarray],
    *,
    max_position_m: float,
    max_rotation_deg: float,
    runtime=None,
    checker=None,
) -> dict[str, np.ndarray]:
    """平滑已验收的 RM75B 绝对 TCP 轨迹，返回更新后的 FK、误差和碰撞摘要。

    仅替换通过原 TCP 误差、关节和连续碰撞约束的窗口。未通过时记录
    原始突变帧号并保留指令。输入和原始 IK 缓存保持只读。
    """
    from handumi.robots.registry import load_embodiment
    from handumi.robots.self_collision import GripperBoxCollisionChecker, require_clear

    output = dict(
        rollout,
        joint_smoothing_accepted_frames=np.empty(0, dtype=np.int64),
        joint_smoothing_rejected_frames=np.empty(0, dtype=np.int64),
    )
    qpos = rollout["qpos"]
    if len(qpos) < 5:
        return output

    if runtime is None:
        runtime = load_embodiment("rm75b", collision_kind="gripper-box")
    cfg = runtime.config
    fps = float(rollout["fps"].item())
    arm_indices = runtime.arm_joint_indices("right")
    # 30 FPS 下，二阶差分 2° 对应 1800°/s²。窗口单侧约 1/3 s。
    threshold = np.deg2rad(1800.0) / fps**2
    halfwidth = max(3, round(fps / 3.0))
    acceleration = np.max(np.abs(np.diff(qpos[:, arm_indices], n=2, axis=0)), axis=1)
    peaks = np.flatnonzero(acceleration > threshold) + 1
    if not cfg.ik_weights.collision_enabled or not len(peaks):
        return output

    accepted: list[int] = []
    rejected: list[int] = []
    solver = runtime.solver_cls()
    if checker is None:
        checker = GripperBoxCollisionChecker(
            runtime.robot, solver.robot_collision, runtime.load_urdf(), cfg.ik_weights.self_collision_margin,
        )
    lower = np.asarray(runtime.robot.joints.lower_limits)
    upper = np.asarray(runtime.robot.joints.upper_limits)
    step_limit = cfg.replay_max_joint_delta
    if step_limit is None:
        step_limit = cfg.ik_weights.max_joint_delta
    calibration = json.loads(rollout["robot_tcp_calibration_json"].item())
    tool = mat_to_pose7(np.asarray(calibration["arms"]["right"]["ee_to_tcp"]))
    targets = rollout["target_right_pose7_robot_world"]
    achieved = rollout["achieved_right_pose7_robot_world"].copy()
    pos_error = rollout["right_pos_error_m"].copy()
    rot_error = rollout["right_rot_error_deg"].copy()
    qpos = qpos.copy()
    visited = np.zeros(len(qpos), dtype=bool)
    for center in peaks[np.argsort(-acceleration[peaks - 1], kind="stable")]:
        if visited[center]:
            continue
        start, stop = max(0, center - halfwidth), min(len(qpos), center + halfwidth + 1)
        visited[start + 1:stop - 1] = True
        frame = int(rollout["frame_indices"][center])
        window = qpos[start:stop]
        arm = window[:, arm_indices]
        peak_step = float(np.abs(np.diff(arm, axis=0)).max())
        peak_accel = float(np.abs(np.diff(arm, n=2, axis=0)).max())
        # 两端固定后，窗口内已包含所有受影响的关节步长和加速度。
        for weight in (3.0, 1.0, 0.3):
            candidate = window.copy()
            smoothed = _smoothed_arm(arm, weight)
            candidate[:, arm_indices] = smoothed
            if (
                np.abs(np.diff(smoothed, n=2, axis=0)).max() >= peak_accel - 1e-6
                or np.abs(np.diff(smoothed, axis=0)).max() > peak_step + 1e-6
                or np.any(candidate < lower - 1e-6)
                or np.any(candidate > upper + 1e-6)
                or (step_limit is not None and np.abs(np.diff(candidate, axis=0)).max() > step_limit + 1e-6)
            ):
                continue
            interior = slice(start + 2, stop - 2)
            poses = np.stack([pose_mul(solver.fk_pose7(q)[1], tool) for q in candidate[2:-2]])
            position = np.linalg.norm(targets[interior, :3] - poses[:, :3], axis=1)
            rotation = rotation_error_deg(targets[interior], poses)
            if (
                not np.isfinite(poses).all()
                or not np.all(position <= max_position_m)
                or not np.all(rotation <= max_rotation_deg)
                or not all(checker.check_segment(a, b).safe for a, b in pairwise(candidate[1:-1]))
            ):
                continue
            qpos[interior] = candidate[2:-2]
            achieved[interior] = poses
            pos_error[interior] = position
            rot_error[interior] = rotation
            accepted.append(frame)
            break
        else:
            rejected.append(frame)

    if accepted:
        minimum = checker.check_pose(qpos[0])
        require_clear(minimum, phase="smoothed output", frame=int(rollout["frame_indices"][0]))
        for i, (a, b) in enumerate(pairwise(qpos), start=1):
            check = checker.check_segment(a, b)
            require_clear(check, phase="smoothed output", frame=int(rollout["frame_indices"][i]))
            minimum = min(minimum, check, key=lambda result: result.distance)
        approach = rollout["approach_qpos"]
        if len(approach):
            for i, (a, b) in enumerate(pairwise([cfg.home_q, *approach, qpos[0]]), start=1):
                check = checker.check_segment(a, b)
                require_clear(check, phase="approach", frame=i)
                minimum = min(minimum, check, key=lambda result: result.distance)
        score = optimization_score_from_errors(
            float(pos_error.mean() * 100), float(pos_error.max() * 100),
            float(rot_error.mean()), float(rot_error.max()),
        )
        output.update(
            qpos=qpos,
            achieved_right_pose7_robot_world=achieved,
            right_pos_error_m=pos_error,
            right_rot_error_deg=rot_error,
            optimization_score=np.asarray([score], dtype=np.float32),
            self_collision_qpos_sha256=np.asarray([array_digest(qpos)["sha256"]]),
            self_collision_min_sampled_m=np.asarray([minimum.distance]),
            self_collision_min_links=np.asarray(minimum.links),
        )
    output["joint_smoothing_accepted_frames"] = np.asarray(sorted(accepted), dtype=np.int64)
    output["joint_smoothing_rejected_frames"] = np.asarray(sorted(rejected), dtype=np.int64)
    return output
