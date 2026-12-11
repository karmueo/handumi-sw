"""为固定基座的 RM75B 首帧搜索不同关节分支。"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import jaxlie
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from handumi.retargeting.handumi_to_robot import pose7_to_wxyz
from handumi.robots.kinematics import _array_key, rotation_error_deg

if TYPE_CHECKING:
    from handumi.calibration.robot_tcp import RobotTcpCalibration
    from handumi.robots.kinematics import BimanualKinematicsSolver
    from handumi.robots.registry import RobotRuntime
    from handumi.robots.self_collision import CollisionChecker


MAX_SEEDS = 16
MAX_TRAJECTORIES = 6
MAX_FUNCTION_EVALUATIONS = 80
CONTINUATION_STEPS = 8
# 相差不足该角度的首帧解通常收敛到同一分支，优先把全段预算留给不同解。
MIN_BRANCH_DISTANCE_RAD = 0.20
_START_POSE_MEMO_SIZE = 64


@dataclass
class _StartPoseProposals:
    """保存首帧的数值候选，模型引用使键中的对象 id 保持有效。"""

    robot: object
    least_squares: list[np.ndarray]
    minimax: list[np.ndarray] | None = None


@jax.jit
def _residual_and_jacobian(robot, ee_index, reference, free, target, tool, scales, joints):
    """用回放的正运动学计算 TCP 归一化残差及其对自由关节的导数。"""
    def residual(values):
        """返回归一化的位置和旋转向量误差。"""
        flange = jaxlie.SE3(robot.forward_kinematics(reference.at[free].set(values))[ee_index])
        actual = flange @ tool
        position = (actual.translation() - target.translation()) / scales[0]
        rotation = (target.rotation().inverse() @ actual.rotation()).log() / scales[1]
        error = jnp.concatenate((position, rotation))
        return error, error

    jacobian, error = jax.jacfwd(residual, has_aux=True)(joints)
    return error, jacobian


def _minimize_worst_tcp_error(seed, lower, upper, evaluate) -> np.ndarray:
    """用两个误差平方的公共上界作目标，保留位置与朝向各自的余量。"""
    def errors(q):
        """得到位置和朝向分别归一化后的误差平方。"""
        residual = evaluate(q)[0].reshape(2, 3)
        return np.einsum("ij,ij->i", residual, residual)

    def constraints(value):
        """要求最后一维同时大于等于两项误差。"""
        return value[-1] - errors(value[:-1])

    def jacobian(value):
        """计算公共上界约束对自由关节和上界的导数。"""
        residual, derivative = evaluate(value[:-1])
        gradient = -2 * np.einsum("ij,ijk->ik", residual.reshape(2, 3), derivative.reshape(2, 3, len(seed)))
        return np.column_stack((gradient, np.ones(2)))

    seed = np.clip(seed, lower, upper)
    baseline = float(errors(seed).max())
    gradient = np.r_[np.zeros(len(seed)), 1.0]
    result = minimize(
        lambda value: value[-1], np.r_[seed, baseline + 1e-8], jac=lambda _: gradient,
        method="SLSQP", bounds=[*zip(lower, upper, strict=True), (0.0, None)],
        constraints=[{"type": "ineq", "fun": constraints, "jac": jacobian}],
        options={"ftol": 1e-7, "maxiter": MAX_FUNCTION_EVALUATIONS},
    )
    candidate = np.clip(result.x[:-1], lower, upper)
    if np.isfinite(candidate).all() and errors(candidate).max() <= baseline:
        return candidate
    return seed


def find_start_poses(
    runtime: RobotRuntime,
    solver: BimanualKinematicsSolver,
    checker: CollisionChecker | None,
    tool: RobotTcpCalibration,
    target_tcp: np.ndarray,
    failed_q: np.ndarray,
    *,
    position_limit_m: float,
    rotation_limit_deg: float,
    proposal_memo: dict[tuple, _StartPoseProposals] | None = None,
) -> tuple[int, list[np.ndarray], bool]:
    """返回初值数、按 TCP 误差排序的合格关节角，以及是否使用最大误差优化。

    同一回合可复用优化器产生的数值候选，每次仍用当次 FK 和碰撞检查器验收。
    """
    free = np.setdiff1d(runtime.arm_joint_indices("right"), solver.locked_joint_indices)
    if not len(free):
        return 0, [], False

    lower = np.asarray(runtime.robot.joints.lower_limits)[free]
    upper = np.asarray(runtime.robot.joints.upper_limits)[free]
    ee_index = runtime.arms["right"].ee_index
    tool_matrix = tool.matrices["right"]
    proposals = None
    if proposal_memo is not None:
        key = (
            id(runtime.robot), ee_index, tuple(free), position_limit_m, rotation_limit_deg,
            _array_key(lower), _array_key(upper), _array_key(tool_matrix),
            _array_key(target_tcp), _array_key(failed_q),
        )
        proposals = proposal_memo.get(key)
    if proposals is None:
        # 先从原解补偿残余误差，再在可动关节限位内均匀覆盖其他分支。
        samples = qmc.Halton(d=len(free), scramble=True, rng=2026).random(MAX_SEEDS - 1)
        seeds = np.vstack((np.clip(failed_q[free], lower, upper), qmc.scale(samples, lower, upper)))
    target = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(jnp.asarray(pose7_to_wxyz(target_tcp))), jnp.asarray(target_tcp[:3]),
    )
    flange_from_tcp = jaxlie.SE3.from_matrix(jnp.asarray(tool_matrix, dtype=jnp.float32))
    fk_args = (
        runtime.robot, ee_index, jnp.asarray(failed_q, dtype=jnp.float32),
        jnp.asarray(free), target, flange_from_tcp,
        jnp.asarray([position_limit_m, np.deg2rad(rotation_limit_deg)], dtype=jnp.float32),
    )
    eligible: list[tuple[float, np.ndarray]] = []
    last_joints: np.ndarray | None = None
    last_residual, last_jacobian = np.empty(0), np.empty(0)

    def evaluate(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """共享同一数值点的残差和导数，避免重复进入正运动学。"""
        nonlocal last_joints, last_residual, last_jacobian
        if last_joints is None or not np.array_equal(joints, last_joints):
            error, jacobian = _residual_and_jacobian(*fk_args, jnp.asarray(joints, dtype=jnp.float32))
            last_joints = joints.copy()
            last_residual = np.asarray(error, dtype=float)
            last_jacobian = np.asarray(jacobian, dtype=float)
        return last_residual, last_jacobian

    def assess(joints: np.ndarray) -> None:
        """按回放的 FK 和碰撞门槛筛选首帧，而后保存关节分支。"""
        candidate = failed_q.astype(np.float32)
        candidate[free] = joints
        actual_tcp = tool.achieved_tcp("right", solver.fk_pose7(candidate)[1])
        position = float(np.linalg.norm(actual_tcp[:3] - target_tcp[:3]))
        rotation = float(rotation_error_deg(target_tcp, actual_tcp))
        score = max(position / position_limit_m, rotation / rotation_limit_deg)
        if (np.isfinite([position, rotation]).all() and score <= 1.0
                and (checker is None or checker.check_pose(candidate).safe)):
            eligible.append((score, candidate))

    if proposals is None:
        proposals = _StartPoseProposals(runtime.robot, [])
        for seed in seeds:
            result = least_squares(
                lambda q: evaluate(q)[0], seed, jac=lambda q: evaluate(q)[1],
                bounds=(lower, upper), max_nfev=MAX_FUNCTION_EVALUATIONS,
            )
            proposals.least_squares.append(result.x)
            assess(result.x)
        if proposal_memo is not None:
            if len(proposal_memo) >= _START_POSE_MEMO_SIZE:
                del proposal_memo[next(iter(proposal_memo))]
            proposal_memo[key] = proposals
    else:
        for joints in proposals.least_squares:
            assess(joints)

    minimized_max_error = not eligible
    if minimized_max_error:
        if proposals.minimax is None:
            minimax = []
            for joints in proposals.least_squares:
                candidate = _minimize_worst_tcp_error(joints, lower, upper, evaluate)
                minimax.append(candidate)
                assess(candidate)
            proposals.minimax = minimax
        else:
            for joints in proposals.minimax:
                assess(joints)

    distinct: list[np.ndarray] = []
    for _, candidate in sorted(eligible, key=lambda item: item[0]):
        if all(np.max(np.abs(candidate[free] - q[free])) >= MIN_BRANCH_DISTANCE_RAD for q in distinct):
            distinct.append(candidate)
    return len(proposals.least_squares), distinct, minimized_max_error


def continue_tcp_step(
    solver: BimanualKinematicsSolver,
    tool: RobotTcpCalibration,
    previous: np.ndarray,
    target_flange: np.ndarray,
) -> np.ndarray:
    """用 TCP 子步寻找连续关节分支，返回须按原采样步长及碰撞门槛验收的终点。"""
    start = tool.achieved_tcp("right", solver.fk_pose7(previous)[1])
    target = tool.achieved_tcp("right", target_flange)
    orientation = Rotation.from_quat(start[3:])
    turn = (orientation.inv() * Rotation.from_quat(target[3:])).as_rotvec()
    q = previous.copy()
    config = solver.config
    # 子步只是求解初值，最终关节变化仍以原始相邻帧验收。
    solver.config = replace(config, max_joint_delta=None)
    try:
        for step in range(1, CONTINUATION_STEPS + 1):
            fraction = step / CONTINUATION_STEPS
            position = start[:3] + fraction * (target[:3] - start[:3])
            rotation = orientation * Rotation.from_rotvec(fraction * turn)
            flange = tool.target_ee("right", np.r_[position, rotation.as_quat()])
            q = solver.ik(q, right_pose=(flange[:3], flange[3:7]))
    finally:
        solver.config = config
    return q


def bounded_tcp_candidates(
    solver: BimanualKinematicsSolver,
    tool: RobotTcpCalibration,
    previous: np.ndarray,
    candidate: np.ndarray,
    target_flange: np.ndarray,
    *,
    position_limit_m: float,
    rotation_limit_deg: float,
) -> Iterator[np.ndarray]:
    """以当前候选和上一帧为初值，在原相邻帧步长内减小 TCP 最大归一化误差。"""
    free = np.setdiff1d(solver.right_indices, solver.locked_joint_indices)
    delta = solver.config.max_joint_delta
    if delta is None or not len(free):
        return
    lower = np.maximum(np.asarray(solver.robot.joints.lower_limits)[free], previous[free] - delta)
    upper = np.minimum(np.asarray(solver.robot.joints.upper_limits)[free], previous[free] + delta)
    target_tcp = tool.achieved_tcp("right", target_flange)
    target = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(jnp.asarray(pose7_to_wxyz(target_tcp))), jnp.asarray(target_tcp[:3]),
    )
    fk_args = (
        solver.robot, solver.r_ee_idx, jnp.asarray(previous), jnp.asarray(free), target,
        jaxlie.SE3.from_matrix(jnp.asarray(tool.matrices["right"], dtype=jnp.float32)),
        jnp.asarray([position_limit_m, np.deg2rad(rotation_limit_deg)], dtype=jnp.float32),
    )

    def evaluate(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 TCP 残差和自由关节雅可比。"""
        error, jacobian = _residual_and_jacobian(*fk_args, jnp.asarray(joints, dtype=jnp.float32))
        return np.asarray(error, dtype=float), np.asarray(jacobian, dtype=float)

    for seed in (candidate[free], previous[free]):
        q = previous.copy()
        q[free] = _minimize_worst_tcp_error(seed, lower, upper, evaluate)
        yield q
