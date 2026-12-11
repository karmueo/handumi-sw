"""恢复固定基座 RM75B 的连续绝对 TCP 轨迹。"""

from __future__ import annotations

import argparse
import json
import re
from collections import OrderedDict
from collections.abc import Callable
from itertools import groupby
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from handumi.config import SIDES, dataset_active_sides
from handumi.dataset.gripper import clip_retains_gripper_cycle
from handumi.dataset.jpeg import RIGHT_WRIST
from handumi.dataset.raw import RIGHT_POSE_SLICE
from handumi.scripts.replay.ik_debug import INITIAL_FIDELITY_FAILURE
from handumi.scripts.replay.replay_progress import report

# 给标定变换和单精度 FK 留 10 微米的筛选余量。最终验收仍用原阈值。
GEOMETRY_SLACK_M = 0.00001
FRAME_FAILURE_PREFIXES = (
    "Self-collision validation failed:", "IK fidelity threshold exceeded:", "Joint constraint exceeded:",
)
RECOVERABLE_FAILURE_PREFIXES = (
    INITIAL_FIDELITY_FAILURE, *FRAME_FAILURE_PREFIXES, "首个保留帧的 TCP 超差",
    "IK endpoint crop rejected:", "IK fidelity threshold exceeded;",
)


def _position_lower_bounds(context: dict[str, Any], rotation_limit_deg: float) -> np.ndarray:
    """按臂长和腕部轴线计算源帧的保守位置误差下界，单位为米。"""
    targets = context["states_for_retarget"][:, RIGHT_POSE_SLICE]
    runtime = context["runtime"]
    tool = np.asarray(context["tool"].matrices["right"], dtype=float)
    urdf = runtime.load_urdf()
    joints = [urdf.joint_map.get(f"joint{i}") for i in range(1, 8)]
    if (any(joint is None or joint.origin is None for joint in joints)
            or runtime.arms["right"].ee_link != joints[-1].child):
        return np.zeros(len(targets))
    origins = np.stack([joint.origin[:3, 3] for joint in joints])
    # 肩部、肘部和腕部的相邻转轴必须相交，末端偏移沿关节 7 的轴线。
    if (not np.allclose(origins[[1, 3, 5]], 0.0)
            or not np.allclose(joints[-1].axis, [0, 0, 1])
            or not np.allclose(joints[-1].origin[:3, :3], np.eye(3))
            or not np.allclose(origins[-1, :2], 0.0)):
        return np.zeros(len(targets))
    shoulder = origins[0]
    arm_reach = np.linalg.norm(origins[2]) + np.linalg.norm(origins[4])
    wrist_to_tcp = origins[-1, 2] + tool[2, 3]
    if wrist_to_tcp < 0:
        return np.zeros(len(targets))

    base = context["deployment"].pose7
    base_rotation = Rotation.from_quat(base[3:])
    target_flange = base_rotation * Rotation.from_quat(targets[:, 3:]) * Rotation.from_matrix(tool[:3, :3]).inv()
    distance_vector = base[:3] + base_rotation.apply(targets[:, :3]) - shoulder
    radial = np.linalg.norm(distance_vector, axis=1)
    axis = target_flange.apply([0, 0, 1])
    cosine = np.divide(np.sum(distance_vector * axis, axis=1), radial, out=np.ones_like(radial), where=radial > 0)
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    turn = np.maximum(0, angle - np.deg2rad(rotation_limit_deg))
    wrist_distance = np.sqrt((radial - wrist_to_tcp)**2 + 2 * radial * wrist_to_tcp * (1 - np.cos(turn)))
    # TCP 若还有横向偏移，用三角不等式放宽下界。
    return wrist_distance - arm_reach - np.linalg.norm(tool[:2, 3])


def _candidate_bands(
    lower_bounds: np.ndarray,
    openings: np.ndarray,
    *,
    first_limit_m: float,
    position_limit_m: float,
) -> list[tuple[list[int], int]]:
    """生成可保留主要夹爪开合的候选起点和最晚终点，优先搜索较长区间。"""
    bands = []
    possible = lower_bounds <= position_limit_m + GEOMETRY_SLACK_M
    for reachable, frames in groupby(range(len(possible)), key=possible.__getitem__):
        if not reachable:
            continue
        band = list(frames)
        end = band[-1]
        starts = [
            start for start in band[:-1]
            if lower_bounds[start] <= first_limit_m + GEOMETRY_SLACK_M
            and clip_retains_gripper_cycle(openings, start=start, end=end)
        ]
        if starts:
            bands.append((starts, end))
    return sorted(bands, key=lambda band: (-(band[1] - band[0][0]), band[0][0]))


def solve_contiguous_trajectory(
    args: argparse.Namespace,
    loaded: tuple,
    solve: Callable[[argparse.Namespace, Callable], dict[str, np.ndarray]],
    solve_fixed: Callable[[argparse.Namespace], dict[str, np.ndarray]],
    *,
    recover_endpoints: Callable[[argparse.Namespace], dict[str, np.ndarray]] | None = None,
) -> dict[str, np.ndarray]:
    """优先严格求解整段，失败后尝试修复首尾，再搜索可保留的连续片段。"""
    states, _, source_info, openings = loaded
    context: dict[str, Any] = {}
    failed_frames: list[int] = []
    ik_result_memo = OrderedDict()
    start_pose_proposal_memo = {}

    def observe_fixed(trial: argparse.Namespace) -> dict[str, np.ndarray]:
        """记录各条关节分支首个失败的绝对源帧。"""
        try:
            return solve_fixed(trial)
        except SystemExit as error:
            message = str(error)
            if message.startswith(FRAME_FAILURE_PREFIXES):
                match = re.search(r"\bframe[= ](\d+)\b", message)
                if match:
                    failed_frames.append(int(match.group(1)))
            raise

    def run(first: int, last: int) -> dict[str, np.ndarray]:
        """求解指定闭区间，并用实际输出的起点复核首帧门槛。"""
        trial = argparse.Namespace(**vars(args))
        trial._episode_loaded = loaded
        trial._ik_result_memo = ik_result_memo
        trial._start_pose_proposal_memo = start_pose_proposal_memo
        if not context:
            trial._placement_context = context
        trial.start_frame = first
        trial.max_frames = last - first + 1
        trial.strict_ik = True
        trial._retry_tcp_substeps = True
        failed_frames.clear()
        rollout = solve(trial, observe_fixed)
        if not np.array_equal(rollout["frame_indices"], np.arange(first, last + 1)):
            raise RuntimeError("IK 求解结果和请求的源帧区间不一致。")
        if (rollout["right_pos_error_m"][0] > args.initial_position_tolerance_m
                or rollout["right_rot_error_deg"][0] > args.max_ik_rotation_error_deg):
            raise SystemExit("首个保留帧的 TCP 超差")
        return rollout

    try:
        return run(0, len(states) - 1)
    except SystemExit as error:
        feature = source_info.get("features", {}).get(RIGHT_WRIST, {})
        if (not str(error).startswith(RECOVERABLE_FAILURE_PREFIXES)
                or not context or feature.get("dtype") != "image"):
            raise
        full_failure = str(error)
    if openings is None:
        raise SystemExit(f"无法裁剪缺少录制夹爪开度的回合。整段失败原因：{full_failure}")

    if recover_endpoints is not None:
        trial = argparse.Namespace(**vars(args))
        trial._episode_loaded = loaded
        trial._ik_result_memo = ik_result_memo
        trial._recover_initial_pose = False  # 整段求解已试过常规首帧恢复。
        trial.start_frame = 0
        trial.max_frames = len(states)
        trial.strict_ik = True  # 缓存首次求解会关闭外层 strict 开关。
        try:
            rollout = recover_endpoints(trial)
        except SystemExit as error:
            if not str(error).startswith(RECOVERABLE_FAILURE_PREFIXES):
                raise
        else:
            frames = rollout["frame_indices"]
            if len(frames) == len(states) or all(
                clip_retains_gripper_cycle(openings[:, SIDES.index(side)], start=int(frames[0]), end=int(frames[-1]))
                for side in dataset_active_sides(source_info.get("handumi", {}))
            ):
                return rollout

    report(args, "搜索保留夹爪开合的连续片段")
    lower_bounds = _position_lower_bounds(context, args.max_ik_rotation_error_deg)
    opening = openings[:, 1]
    bands = _candidate_bands(
        lower_bounds, opening,
        first_limit_m=args.initial_position_tolerance_m, position_limit_m=args.max_ik_position_error_m,
    )
    best = None
    best_length = 0
    for starts, latest_end in bands:
        for start in starts:
            if latest_end - start + 1 <= best_length:
                break
            try:
                run(start, start)
            except SystemExit as error:
                if not str(error).startswith(RECOVERABLE_FAILURE_PREFIXES):
                    raise
                continue
            end = latest_end
            while end > start and clip_retains_gripper_cycle(opening, start=start, end=end):
                try:
                    rollout = run(start, end)
                except SystemExit as error:
                    if not str(error).startswith(RECOVERABLE_FAILURE_PREFIXES):
                        raise
                    if not failed_frames:
                        break
                    # 任何已试关节分支都无法跨过最远失败帧，终点退到该帧之前。
                    end = min(end - 1, max(failed_frames) - 1)
                else:
                    if end - start + 1 > best_length:
                        best = rollout
                        best_length = end - start + 1
                    break
            if end > start and best is not None:
                break
    if best is None:
        raise SystemExit(f"没有同时保留主要夹爪开合并通过 IK 的连续片段。整段失败原因：{full_failure}")
    first, last = best["frame_indices"][[0, -1]]
    best["endpoint_crop_json"] = np.asarray([json.dumps({
        "source_start_frame_index": int(first), "source_end_frame_index": int(last),
        "full_trajectory_failure": full_failure,
    }, ensure_ascii=False)])
    return best
