"""验证 IK 在迭代约束未完全收敛时仍输出限位内的关节角。"""

from collections import OrderedDict
from dataclasses import replace

import numpy as np
import pytest

from handumi.robots import kinematics
from handumi.robots.registry import load_embodiment


@pytest.fixture(scope="module")
def rm75b():
    """加载单臂模型，复用其关节上下限与实际运动学接口。"""
    return load_embodiment("rm75b")


@pytest.mark.parametrize("bound", ["lower", "upper"])
@pytest.mark.parametrize("max_delta", [None, 0.02, 0.20])
def test_ik_enforces_limits_and_joint_step(rm75b, monkeypatch, bound, max_delta):
    """模拟求解结果越界，最终关节角应同时满足模型限位和每帧步长。"""
    solver = rm75b.solver_cls(
        config=replace(rm75b.config.ik_weights, max_joint_delta=max_delta)
    )
    lower = np.asarray(rm75b.robot.joints.lower_limits)
    upper = np.asarray(rm75b.robot.joints.upper_limits)
    # 从限位内出发，模拟迭代结束时残留 0.1 rad 的越界量；夹指行程较短，
    # 起始余量按各自行程缩小，避免测试输入本身越界。
    margin = np.minimum(0.05, (upper - lower) / 4.0)
    current = lower + margin if bound == "lower" else upper - margin
    unconverged = lower - 0.1 if bound == "lower" else upper + 0.1
    monkeypatch.setattr(
        kinematics, "solve_bimanual", lambda *args, **kwargs: unconverged.copy()
    )
    _, target = solver.fk_pose7(current)
    actual = solver.ik(current, right_pose=(target[:3], target[3:7]))
    assert np.all(actual >= lower)
    assert np.all(actual <= upper)
    if max_delta is not None:
        assert np.max(np.abs(actual - current)) <= max_delta + 1e-6


def test_single_arm_target_skips_unused_fk(rm75b, monkeypatch):
    """单臂目标完整时不计算回退 FK，输出仍由原有求解路径决定。"""
    solver = rm75b.solver_cls(config=rm75b.config.ik_weights)
    q = rm75b.config.home_q.copy()
    monkeypatch.setattr(solver, "fk", lambda q: pytest.fail("unexpected FK"))
    monkeypatch.setattr(kinematics, "solve_bimanual", lambda *a, **k: q.copy())
    actual = solver.ik(q, right_pose=(np.zeros(3), np.array([0, 0, 0, 1])))
    np.testing.assert_allclose(actual, q)


def test_two_active_arms_missing_target_keeps_fk_fallback(rm75b, monkeypatch):
    """双臂缺少一侧目标时继续读取该侧当前 FK。"""
    solver = rm75b.solver_cls(config=rm75b.config.ik_weights)
    solver.active_sides = ("left", "right")
    q = rm75b.config.home_q.copy()
    original = solver.fk
    calls = []
    def capture_fk(value):
        """记录 FK 后复用真实机器人计算。"""
        calls.append(1)
        return original(value)
    monkeypatch.setattr(solver, "fk", capture_fk)
    captured = []
    def solve(*args, **kwargs):
        """记录送入求解器的双侧目标并保持关节角。"""
        captured.append(args[2])
        return q.copy()
    monkeypatch.setattr(kinematics, "solve_bimanual", solve)
    actual = solver.ik(q, right_pose=(np.zeros(3), np.array([0, 0, 0, 1])))
    assert len(calls) == 1 and captured[0].shape == (2, 3)
    np.testing.assert_allclose(actual, q)


def test_jit_fk_pose7_matches_se3_reference(rm75b):
    """JIT 化后的末端 FK 与原 jaxlie SE3 转换严格数值一致。"""
    solver = rm75b.solver_cls(config=rm75b.config.ik_weights)
    lower = np.asarray(rm75b.robot.joints.lower_limits, dtype=np.float32)
    upper = np.asarray(rm75b.robot.joints.upper_limits, dtype=np.float32)
    rng = np.random.default_rng(42)
    for idx in range(5):
        q = rm75b.config.home_q.copy() if idx == 0 else rng.uniform(lower, upper).astype(np.float32)
        left_p7, right_p7 = solver.fk_pose7(q)
        left_se3, right_se3 = solver.fk(q)
        np.testing.assert_array_equal(left_p7, kinematics.se3_to_pose7(left_se3))
        np.testing.assert_array_equal(right_p7, kinematics.se3_to_pose7(right_se3))


def test_ik_host_and_device_inputs_match(rm75b):
    """同一目标的设备数组和主机数组经相同迭代得到逐位一致的关节角。"""
    import jax.numpy as jnp

    runtime = rm75b
    solver = runtime.solver_cls()
    q = runtime.config.home_q.copy()
    _, pose = solver.fk_pose7(q)
    pos = pose[None, :3].copy()
    pos[0, 2] += 0.002
    wxyz = pose[[6, 3, 4, 5]].reshape(1, 4)
    indices = (solver.r_ee_idx,)
    expected = kinematics.solve_bimanual(
        runtime.robot, jnp.asarray(indices), jnp.asarray(pos), jnp.asarray(wxyz), jnp.asarray(q),
    )
    actual = kinematics.solve_bimanual(runtime.robot, indices, pos, wxyz, q)
    np.testing.assert_array_equal(actual, expected)


def test_ik_memo_reuses_only_exact_inputs_and_keeps_output_independent(rm75b, monkeypatch):
    """相同数值请求跨实例仅求解一次，夹爪赋值和配置切换互不影响。"""
    memo = OrderedDict()
    first = rm75b.solver_cls()
    second = rm75b.solver_cls()
    first.ik_result_memo = second.ik_result_memo = memo
    q = rm75b.config.home_q.copy()
    target = (np.zeros(3, dtype=np.float32), np.array([0, 0, 0, 1], dtype=np.float32))
    calls = []

    def solve(*args, q_prev, config, **kwargs):
        """以初值作为可追踪的数值解，重复计算时记录当前预算。"""
        calls.append(config.max_iterations)
        return q_prev.copy()

    monkeypatch.setattr(kinematics, "solve_bimanual", solve)
    original = first.ik(q, right_pose=target)
    original[-1] = 0.01
    np.testing.assert_array_equal(second.ik(q.copy(), right_pose=target), q)
    assert len(calls) == 1

    changed = q.copy()
    changed[0] += 0.01
    second.ik(changed, right_pose=target)
    second.ik(q, right_pose=(target[0] + 0.01, target[1]))
    second.config = replace(second.config, max_iterations=300)
    second.ik(q, right_pose=target)
    assert calls == [100, 100, 100, 300]
