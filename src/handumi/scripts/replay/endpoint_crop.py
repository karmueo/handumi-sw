"""根据录制的夹爪动作保护区间，求解可保留的轨迹首尾帧。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import BoundedSemaphore
from typing import TYPE_CHECKING

import numpy as np

from handumi.robots.kinematics import limit_joint_delta, rotation_error_deg
from handumi.scripts.replay.ik_debug import INITIAL_FIDELITY_FAILURE

if TYPE_CHECKING:
    from handumi.calibration.robot_tcp import RobotTcpCalibration
    from handumi.robots.kinematics import BimanualKinematicsSolver
    from handumi.robots.registry import RobotRuntime
    from handumi.robots.self_collision import CollisionChecker

MAX_ENDPOINT_CANDIDATES = 4
ENDPOINT_IK_ROUNDS = 3
ENDPOINT_IK_MAX_ITERATIONS = 300
# 夹爪净宽变化的死区，单位为米。
GRIPPER_MOTION_EPSILON_M = 0.00005


@dataclass(frozen=True)
class EndpointPose:
    """已通过端点验收的关节配置及机器人基座坐标系下的右臂 TCP。"""

    qpos: np.ndarray
    tcp: np.ndarray


class EndpointWorkers:
    """用非阻塞配额让起点候选借用空闲回合线程的计算预算。"""

    def __init__(self, pool: ThreadPoolExecutor, budget: int) -> None:
        """记录批次共享的执行器和计算槽位。"""
        self.pool = pool
        self.slots = BoundedSemaphore(budget)

    def first_qualified(
        self, frames: Sequence[int],
        solve: Callable[[int], EndpointPose | None],
    ) -> tuple[int, EndpointPose] | None:
        """当前线程计算窗口首帧，同时尝试另外三个候选，按源帧顺序返回。"""
        index = 0
        while index < len(frames):
            pending = []
            try:
                for frame in frames[index + 1:index + MAX_ENDPOINT_CANDIDATES]:
                    if not self.slots.acquire(blocking=False):
                        break
                    try:
                        future = self.pool.submit(solve, frame)
                    except BaseException:
                        self.slots.release()
                        raise
                    future.add_done_callback(lambda _: self.slots.release())
                    pending.append(future)
                pose = solve(frames[index])
                if pose is not None:
                    return index, pose
                for offset, future in enumerate(pending, 1):
                    pose = future.result()
                    if pose is not None:
                        return index + offset, pose
            finally:
                for future in pending:
                    future.cancel()
                # 已启动的候选须在调用方移动首帧或结束回合前完成。
                for future in pending:
                    if not future.cancelled():
                        future.exception()
            index += 1 + len(pending)
        return None


def find_crop_start(
    frame_indices: Sequence[int],
    solve: Callable[[int], EndpointPose | None],
    *,
    latest_start_frame: int,
    workers: EndpointWorkers | None,
) -> tuple[int, EndpointPose]:
    """按源帧号寻找首个合格起点，返回其下标和通过首帧验收的解。

    ``solve`` 接收源帧号。起点须保留夹爪动作且至少留两帧，否则终止求解。
    """
    candidates = [frame for frame in frame_indices[:-1] if frame <= latest_start_frame]
    if workers is not None:
        match = workers.first_qualified(candidates, solve)
        if match is not None:
            return match
    else:
        for index, frame in enumerate(candidates):
            pose = solve(frame)
            if pose is not None:
                return index, pose

    if len(candidates) < len(frame_indices) - 1:
        raise SystemExit(
            f"{INITIAL_FIDELITY_FAILURE} Moving the start would discard recorded gripper motion, "
            "or the recording contains no gripper motion."
        )
    raise SystemExit(
        f"{INITIAL_FIDELITY_FAILURE} No qualified first frame with two samples remaining."
    )


def find_crop_end(
    frame_indices: Sequence[int],
    valid: np.ndarray,
    retry: Callable[[int], EndpointPose | None],
    *,
    earliest_end_frame: int,
) -> tuple[int, EndpointPose | None]:
    """返回保留末帧的下标及可用的替换解，至少保留两帧。

    ``valid`` 与 ``frame_indices`` 对齐，``retry`` 接收超差帧的下标。
    只在此前各帧均合格时尝试修复当前尾帧，保留段的最终验收由调用方负责。
    """
    end = len(frame_indices) - 1
    while end > 0 and frame_indices[end] >= earliest_end_frame:
        if valid[end]:
            return end, None
        if valid[:end].all():
            replacement = retry(end)
            if replacement is not None:
                return end, replacement
        end -= 1
    raise SystemExit(
        "IK endpoint crop rejected: no qualified last frame preserving recorded gripper motion."
    )


def gripper_motion_bounds(
    openings: np.ndarray | None, columns: tuple[int, ...], *, epsilon: float,
) -> tuple[int, int] | None:
    """返回须保留的闭区间及动作两端采样帧，忽略归一化开度死区内的变化。"""
    if openings is None or len(openings) < 2:
        return None
    first = len(openings)
    last = -1
    for column in columns:
        values = openings[:, column]
        if not np.isfinite(values).all() or np.ptp(values) <= epsilon:
            continue
        # 与两端开度比较能识别逐帧变化小于死区、但累计距离显著的缓慢开合。
        from_start = np.flatnonzero(np.abs(values - values[0]) > epsilon)
        from_end = np.flatnonzero(np.abs(values - values[-1]) > epsilon)
        if len(from_start) and len(from_end):
            start = int(from_start[0]) - 1
            stop = int(from_end[-1]) + 1
            first = min(first, start, stop - 1)
            last = max(last, stop, start + 1)
        else:
            # 首尾都可能处在开度中间值，此时保留包含全程极值的采样区间。
            low, high = int(values.argmin()), int(values.argmax())
            first = min(first, low, high)
            last = max(last, low, high)
    return (first, last) if last > first else None


def solve_endpoint(
    runtime: RobotRuntime,
    solver: BimanualKinematicsSolver,
    checker: CollisionChecker | None,
    tool: RobotTcpCalibration,
    target: np.ndarray,
    seed: np.ndarray,
    opening: np.ndarray | None,
    *,
    position_limit_m: float,
    rotation_limit_deg: float,
    previous: np.ndarray | None = None,
    max_joint_delta: float | None = None,
) -> EndpointPose | None:
    """热启动求解同一 TCP，返回第一个同时满足精度和安全约束的解。

    位置误差以米为单位，朝向误差以度为单位。提供前帧时也检查到该解的连续运动。
    """
    flange = tool.target_ee("right", target)
    qpos = seed.copy()
    output = None
    for _ in range(ENDPOINT_IK_ROUNDS):
        qpos = solver.ik(qpos, right_pose=(flange[:3], flange[3:7]))
        if not np.isfinite(qpos).all():
            break
        if previous is not None:
            # 三轮可以逐步优化，但最终关节仍须满足原采样帧之间的步长。
            qpos = limit_joint_delta(previous, qpos, max_joint_delta)
        if opening is not None:
            runtime.set_finger_positions(qpos, {"left": float(opening[0]), "right": float(opening[1])})
        if previous is not None and max_joint_delta is not None:
            if np.any(np.abs(qpos - previous) > max_joint_delta + 1e-6):
                continue
        if checker is not None:
            clearance = checker.check_pose(qpos) if previous is None else checker.check_segment(previous, qpos)
            if not clearance.safe:
                continue
        actual = tool.achieved_tcp("right", solver.fk_pose7(qpos)[1])
        if not np.isfinite(actual).all():
            continue
        position = float(np.linalg.norm(target[:3] - actual[:3]))
        rotation = float(rotation_error_deg(target, actual))
        if output is None and position <= position_limit_m and rotation <= rotation_limit_deg:
            output = EndpointPose(qpos.copy(), actual)
    return output
