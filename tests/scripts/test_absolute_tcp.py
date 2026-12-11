"""验证绝对 TCP 映射、标定选择、严格误差与缓存闭合。"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from handumi.calibration.control_tcp import ControllerTcpCalibration
from handumi.calibration.deployment import (
    DeploymentCalibration,
    resolve_deployment_calibration,
)
from handumi.calibration.robot_tcp import load_robot_tcp_calibration
from handumi.retargeting.base_placement import (
    PlacementCandidate,
    first_frame_candidates,
    search_feasible_placement,
)
from handumi.robots.kinematics import KinematicsConfig
from handumi.robots.registry import load_embodiment
from handumi.robots.utils import IDENTITY_POSE7, mat_to_pose7, pose7_to_mat, pose_mul
from handumi.scripts import conversion
from handumi.scripts.replay import replay_in_sim as replay


def test_first_frame_optimizer_has_verifiable_minimum_and_respects_lock():
    """笛卡尔 FK 的最小位移可解析求出，同时验证锁关节和完整姿态。"""
    names = tuple(f"q{i}" for i in range(6))

    class CartesianModel:
        """用前三维平移、后三维旋转向量表示工具位姿。"""

        def update_cfg(self, values):
            """保存输入关节。"""
            self.q = np.array([values[name] for name in names])

        def get_transform(self, link):
            """计算精确的齐次 FK。"""
            matrix = np.eye(4)
            matrix[:3, 3] = self.q[:3]
            matrix[:3, :3] = Rotation.from_rotvec(self.q[3:]).as_matrix()
            return matrix

    arm = SimpleNamespace(ee_link="tool")
    lower = np.array([-0.1] * 3 + [-3.0] * 3)
    upper = -lower
    runtime = SimpleNamespace(
        load_urdf=lambda **kwargs: CartesianModel(),
        joint_names=names,
        config=SimpleNamespace(home_q=np.zeros(6), arms={"right": arm}),
        robot=SimpleNamespace(
            joints=SimpleNamespace(lower_limits=lower, upper_limits=upper)
        ),
        arms={"right": arm},
    )
    tool = SimpleNamespace(matrices={"right": np.eye(4)})
    target = np.array([0.3, 0.05, 0, 0, 0, 0, 1])
    candidates = first_frame_candidates(
        runtime, tool, {"right": target}, IDENTITY_POSE7
    )
    assert candidates
    best = candidates[0]
    np.testing.assert_allclose(best.xy, [0.2, 0], atol=1e-5)
    np.testing.assert_allclose(best.q0[:3] + [*best.xy, 0], target[:3], atol=1e-5)
    np.testing.assert_allclose(
        Rotation.from_rotvec(best.q0[3:]).as_matrix(), np.eye(3), atol=1e-5
    )
    locked = first_frame_candidates(
        runtime, tool, {"right": target}, IDENTITY_POSE7, locked=(1,)
    )
    assert locked
    np.testing.assert_allclose(locked[0].xy, [0.2, 0.05], atol=1e-5)
    assert locked[0].q0[1] == pytest.approx(0)
    fast = first_frame_candidates(
        runtime, tool, {"right": target}, IDENTITY_POSE7, max_seeds=1
    )
    assert fast
    np.testing.assert_allclose(fast[0].xy, [0.2, 0], atol=1e-5)


def test_search_keeps_distinct_joint_branches_at_same_xy():
    """同一位置的不同关节分支都需全段验证，不能只凭位置去重。"""
    candidates = [
        PlacementCandidate(np.array([0.1, 0.0]), np.array([value]))
        for value in (0.0, 1.0)
    ]
    checked = []

    def evaluate(candidate):
        """只允许第二个分支，且要求不少于 10 cm 水平移动。"""
        checked.append((candidate.xy.copy(), candidate.q0.copy()))
        return (
            "pass" if candidate.q0[0] == 1 and candidate.xy[0] >= 0.1 - 1e-8 else None
        )

    best, result, diagnostics = search_feasible_placement(candidates, evaluate)
    assert result == "pass" and best.q0[0] == 1
    assert np.linalg.norm(best.xy) == pytest.approx(0.1, abs=0.002)
    assert {q[0] for xy, q in checked if np.allclose(xy, [0.1, 0])} == {0, 1}
    assert diagnostics["oracle_calls"] == len(checked)


def test_search_first_feasible_stops_after_first_success():
    """快速策略仍需完整评估，并在首个成功候选处停止。"""
    candidates = [PlacementCandidate(np.array([x, 0.0]), np.array([0.0])) for x in (0.1, 0.2)]
    seen = []

    def evaluate(candidate):
        """记录完整候选评估。"""
        seen.append(candidate)
        return "pass"

    candidate, result, diagnostics = search_feasible_placement(
        candidates, evaluate, first_feasible=True
    )
    assert result == "pass" and candidate is candidates[0]
    assert len(seen) == diagnostics["oracle_calls"] == 1


def test_search_rejects_failed_full_trajectory_and_refines_nearest_pass():
    """首帧可行但整段失败的候选不得通过，向内细化最小可行半径。"""
    initial = PlacementCandidate(np.array([0.04, 0.0]), np.array([0.0]))
    best, result, diagnostics = search_feasible_placement(
        [initial], lambda candidate: "pass" if candidate.xy[0] >= 0.12 - 1e-8 else None
    )
    assert result == "pass" and 0.12 - 1e-8 <= best.xy[0] <= 0.122
    assert diagnostics["search_resolution_m"] >= 0.002


def test_search_expands_beyond_large_initial_radius():
    """桌面原点较远时，搜索仍从首帧半径向外扩展。"""
    initial = PlacementCandidate(np.array([0.5, 0.0]), np.array([0.0]))
    best, result, diagnostics = search_feasible_placement(
        [initial], lambda candidate: "pass" if candidate.xy[0] >= 0.56 - 1e-8 else None
    )
    assert result == "pass" and best.xy[0] >= 0.56 - 1e-8
    assert diagnostics["oracle_calls"] <= diagnostics["oracle_budget"]


def test_search_fallback_finds_distant_strict_candidate():
    """近端预算耗尽后，粗环仍可找到完整轨迹达标的远处摆放。"""
    initial = PlacementCandidate(np.array([0.04, 0.0]), np.array([0.0]))
    visited = []

    def evaluate(candidate):
        """仅远处负 Y 附近的整段轨迹通过。"""
        visited.append(candidate.xy.copy())
        return "pass" if abs(candidate.xy[0]) < .001 and candidate.xy[1] <= -.25 else None

    best, result, diagnostics = search_feasible_placement([initial], evaluate)
    assert result == "pass"
    assert best.xy[1] <= -.25
    assert diagnostics["oracle_calls"] > 68
    assert any(np.allclose(xy, [0, -.25]) for xy in visited)


def _tool_file(path, matrix):
    """写入只供测试使用的工具标定。"""
    data = {
        "schema_version": 1,
        "kind": "handumi_robot_tcp_calibration",
        "robot": "rm75b",
        "verified": False,
        "calibration": {
            "arms": {"right": {"ee_link": "Link7", "ee_to_tcp": matrix.tolist()}}
        },
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _fixture_replay(
    monkeypatch, tmp_path, *, tool_matrix=None, bad_rotation=False, later_miss=False, robot="rm75b"
):
    """构建以位姿为状态的测试机器人，便于独立检查目标变换。"""
    matrix = np.eye(4) if tool_matrix is None else tool_matrix
    tool_path = _tool_file(tmp_path / "tool.yaml", matrix)
    ee_link = "Link7" if robot == "rm75b" else "right_tcp"
    if robot != "rm75b":
        tool_path.write_text(tool_path.read_text().replace("rm75b", robot).replace("Link7", ee_link))
    home = IDENTITY_POSE7.copy()

    class Solver:
        """可直接命中链接位姿的虚拟求解器。"""

        def __init__(self, config=None, locked_joint_indices=()):
            """记录本次求解是否具有逐帧限速。"""
            self.config = config
            self.limited = config.max_joint_delta is not None

        def fk_pose7(self, q):
            """返回链接位姿。"""
            return home.copy(), np.asarray(q).copy()

        def ik(self, q, *, left_pose, right_pose):
            """根据测试设置命中或故意错过目标。"""
            if later_miss and self.limited:
                return q.copy()
            result = np.concatenate(right_pose).astype(np.float32)
            if bad_rotation:
                result[3:] = home[3:]
            return result

    arm = SimpleNamespace(ee_link=ee_link)
    cfg = SimpleNamespace(
        replay_gripper_mode="normalized",
        gripper_max_width_m=0.1,
        ik_weights=KinematicsConfig(max_joint_delta=0.2),
        replay_max_joint_delta=None,
        replay_ik_weights={},
        home_q=home,
        posture_q=home,
        arms={"right": arm},
    )
    runtime = SimpleNamespace(
        config=cfg,
        arms={"right": arm},
        active_sides=("right",),
        solver_cls=Solver,
        set_finger_positions=lambda *args: None,
    )
    monkeypatch.setattr(replay, "load_embodiment", lambda robot, **kwargs: runtime)
    source_cal = ControllerTcpCalibration(left=home, right=home)
    selection = replay.TcpCalibrationSelection(
        calibration=source_cal,
        source="explicit test",
        source_robot="rm75b",
        source_gripper="test",
        tracking_device="vive",
        controller_mount="test",
        trusted_dataset_snapshot=False,
    )
    monkeypatch.setattr(
        replay, "_resolved_tcp_calibration", lambda *args, **kwargs: selection
    )
    states = np.zeros((2, 16), dtype=np.float32)
    states[:, 6] = 1.0
    states[:, 7:10] = [[0.2, 0.1, 0.3], [0.22, 0.1, 0.3]]
    states[:, 10:14] = Rotation.from_euler("y", 90, degrees=True).as_quat()
    info = {
        "handumi": {
            "recording_device": "vive",
            "active_sides": ["right"],
            "tracking_workspace": "table",
        }
    }
    monkeypatch.setattr(
        replay, "load_episode_states", lambda args: (states, 30.0, info, None)
    )
    args = replay.build_parser().parse_args(
        [
            "unused",
            "--robot",
            robot,
            "--retarget-mode",
            "absolute-tcp",
            "--base-placement",
            "fixed",
            "--robot-tcp-calibration",
            str(tool_path),
            "--approach-seconds",
            "0",
        ]
    )
    table = np.r_[
        [0.4, -0.2, 0.1], Rotation.from_euler("z", 30, degrees=True).as_quat()
    ]
    args.deployment_selection = DeploymentCalibration(
        robot, table, None, "assumed", "test", False, "identity", None
    )
    return args, states, table, tool_path


def test_identity_auto_extracts_context_without_solving(monkeypatch, tmp_path):
    """未显式标定的身份摆放只提取上下文，不启动基线逐帧求解。"""
    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path)
    args.base_placement = "auto"
    args.deployment_selection = None
    args._placement_context = {}
    args._placement_context_only = True
    calibration = DeploymentCalibration(
        "rm75b", IDENTITY_POSE7.copy(), None, "assumed", "identity", False, "identity", None
    )
    monkeypatch.setattr(replay, "resolve_deployment_calibration", lambda *a, **k: calibration)
    with pytest.raises(replay._PlacementContextReady):
        replay._solve_episode_fixed(args)
    assert args._placement_context["deployment"] is calibration


def test_fast_placement_falls_back_after_full_search_failure(monkeypatch, tmp_path):
    """快速种子的完整搜索失败后，必须尝试完整种子集合。"""
    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path)
    args.base_placement = "auto"
    args.deployment_selection = None
    candidate = PlacementCandidate(np.array([0.1, 0.0]), np.zeros(7))
    calls = []
    calibration = DeploymentCalibration(
        "rm75b", IDENTITY_POSE7.copy(), None, "assumed", "identity", False, "identity", None
    )

    def fixed(attempt):
        """提供首帧上下文，不求解真实 episode。"""
        attempt._placement_context.update(runtime=None, tool=None, targets={},
                                          deployment=calibration, locked=())
        raise replay._PlacementContextReady

    def candidates(*unused, **kwargs):
        """记录首轮和回退的种子数量。"""
        calls.append(kwargs.get("max_seeds"))
        return [candidate]

    def search(items, evaluate, *, first_feasible):
        """模拟快速分支失败、完整分支成功。"""
        if len(calls) == 1:
            raise ValueError("无可行分支")
        return items[0], {}, {"oracle_calls": 1}

    monkeypatch.setattr(replay, "_solve_episode_fixed", fixed)
    monkeypatch.setattr(replay, "first_frame_candidates", candidates)
    monkeypatch.setattr(replay, "search_feasible_placement", search)
    replay.solve_episode(args)
    assert calls == [1, None]


def test_auto_keeps_zero_placement_and_rejects_physical_override(monkeypatch, tmp_path):
    """零位移整段达标不搜索，显式实测标定不可被虚拟摆放覆盖。"""
    args, states, _, _ = _fixture_replay(monkeypatch, tmp_path)
    args.base_placement = "auto"
    args.deployment_selection = DeploymentCalibration(
        "rm75b",
        IDENTITY_POSE7.copy(),
        None,
        "assumed",
        "identity",
        False,
        "identity",
        None,
    )
    monkeypatch.setattr(
        replay,
        "first_frame_candidates",
        lambda *args: pytest.fail("零位移达标不应启动搜索"),
    )
    rollout = replay.solve_episode(args)
    np.testing.assert_allclose(rollout["table_from_robot_pose7"][0], IDENTITY_POSE7)
    np.testing.assert_allclose(
        pose7_to_mat(rollout["target_right_pose7_robot_world"]),
        pose7_to_mat(states[:, 7:14]),
        atol=1e-6,
    )
    assert json.loads(rollout["base_placement_diagnostics_json"][0])["zero_preserved"]
    args.base_placement = "episode-xy"
    args.deployment_selection = DeploymentCalibration(
        "rm75b",
        IDENTITY_POSE7.copy(),
        None,
        "physical",
        "measured",
        True,
        "explicit",
        None,
    )
    with pytest.raises(SystemExit, match="cannot modify a physical"):
        replay.solve_episode(args)


def test_base_placement_policy_enters_cache_signature(tmp_path):
    """自动、固定与逐段摆放不能交叉复用同一求解缓存。"""
    path = _tool_file(tmp_path / "tool.yaml", np.eye(4))
    args = replay.build_parser().parse_args(
        [
            "unused",
            "--robot",
            "rm75b",
            "--retarget-mode",
            "absolute-tcp",
            "--robot-tcp-calibration",
            str(path),
        ]
    )
    replay.resolve_replay_options(args)
    from handumi.scripts.replay.replay_prepare import episode_identity

    args.raw_controller_debug = True
    loaded = (np.zeros((2, 16)), 30.0, {}, None)
    auto_key, _ = episode_identity(args, loaded)
    args.base_placement = "fixed"
    fixed_key, _ = episode_identity(args, loaded)
    assert fixed_key != auto_key


@pytest.mark.parametrize("tool_from_rig", [False, True])
def test_absolute_tcp_transform_and_start_orientation(monkeypatch, tmp_path, tool_from_rig):
    """桌面、工具均有旋转和平移，TCP 目标和 FK 必须完整一致。"""
    tool = np.eye(4)
    tool[:3, :3] = Rotation.from_euler("x", 35, degrees=True).as_matrix()
    tool[:3, 3] = [0.03, -0.04, 0.2]
    args, states, table, tool_path = _fixture_replay(monkeypatch, tmp_path, tool_matrix=tool)
    if tool_from_rig:
        args.rig_config = tmp_path / "rig.yaml"
        args.rig_config.write_text(
            yaml.safe_dump({"deployment": {"robot_tcp_calibrations": {"rm75b": tool_path.name}}}),
            encoding="utf-8",
        )
        args.robot_tcp_calibration = None
    result = replay.solve_episode(args)
    used_tool = json.loads(result["robot_tcp_calibration_json"][0])
    assert used_tool["path"] == tool_path.name
    np.testing.assert_allclose(used_tool["arms"]["right"]["ee_to_tcp"], tool)
    expected = np.array([pose_mul(table, row[7:14]) for row in states])
    np.testing.assert_allclose(
        result["target_right_pose7_robot_world"], expected, atol=1e-6
    )
    np.testing.assert_allclose(
        pose7_to_mat(result["achieved_right_pose7_robot_world"]),
        pose7_to_mat(expected),
        atol=1e-6,
    )
    # home 的单位姿态和目标首帧相差约 90°，不应被首帧对齐抹除。
    assert np.linalg.norm(expected[0, 3:6]) > 0.5
    np.testing.assert_allclose(result["right_pos_error_m"], 0, atol=1e-6)


@pytest.mark.parametrize("robot", ["rm75b", "franka_emika_panda"])
def test_episode_relative_starts_at_home_and_rebases_each_episode(monkeypatch, tmp_path, robot):
    """每段从同一组 HOME 关节起步，按各自首帧的法兰参考重对齐旋转和平移。"""
    tool = np.eye(4)
    tool[:3, :3] = Rotation.from_euler("x", 35, degrees=True).as_matrix()
    tool[:3, 3] = [0.03, -0.04, 0.2]
    args, states, table, _ = _fixture_replay(monkeypatch, tmp_path, tool_matrix=tool, robot=robot)
    args.start_reference = "episode-relative"
    runtime = replay.load_embodiment("rm75b")
    home = np.r_[[0.1, -0.2, 0.4], Rotation.from_euler("z", 25, degrees=True).as_quat()]
    runtime.config.home_q = home.astype(np.float32)
    runtime.robot = SimpleNamespace(
        joints=SimpleNamespace(lower_limits=np.full(7, -10.), upper_limits=np.full(7, 10.))
    )
    original_solver = runtime.solver_cls
    calls = []

    class CountingSolver(original_solver):
        """记录每次调用的首选种子和目标。"""

        def ik(self, q, *, left_pose, right_pose):
            """保存 IK 输入后命中法兰目标。"""
            calls.append((self.limited, q.copy(), np.concatenate(right_pose)))
            return super().ik(q, left_pose=left_pose, right_pose=right_pose)

    runtime.solver_cls = CountingSolver
    for episode, angle in enumerate((70, -50)):
        args.episode = episode
        states[0, 7:10] = [0.2, episode * 0.12, 0.3]
        states[1, 7:10] = states[0, 7:10] + [0.02, 0.01, 0.0]
        states[:, 10:14] = Rotation.from_euler("y", [[angle], [angle + 12]], degrees=True).as_quat()
        result = replay.solve_episode(args)

        original_tcp = pose7_to_mat(table) @ pose7_to_mat(states[:, 7:14])
        flange = original_tcp @ np.linalg.inv(tool)
        expected = pose7_to_mat(home) @ np.linalg.inv(flange[0]) @ flange
        assert len(calls) == episode + 1
        limited, seed, target = calls[-1]
        assert limited
        np.testing.assert_allclose(seed, home, atol=1e-6)
        np.testing.assert_allclose(pose7_to_mat(target), expected[1], atol=1e-6)
        np.testing.assert_allclose(result["qpos"][0], home, atol=1e-6)
        np.testing.assert_allclose(
            pose7_to_mat(result["target_right_pose7_robot_world"]), expected @ tool, atol=1e-6,
        )
        np.testing.assert_allclose(result["calibrated_right_tcp_pose7"], states[:, 7:14])
        np.testing.assert_allclose(result["robot_from_table_pose7"][0], table)
        assert result["initial_solve_iterations"].item() == 0
        assert result["start_reference"].item() == "episode-relative"

    args.start_frame = 1
    result = replay.solve_episode(args)
    assert len(calls) == 2
    np.testing.assert_array_equal(result["frame_indices"], [1])
    np.testing.assert_allclose(result["qpos"][0], home, atol=1e-6)
    np.testing.assert_allclose(
        pose7_to_mat(result["target_right_pose7_robot_world"][0]), pose7_to_mat(home) @ tool, atol=1e-6,
    )


@pytest.mark.parametrize("collision_free", [True, False])
def test_episode_relative_checks_home_without_ik(monkeypatch, tmp_path, collision_free):
    """首帧碰撞和超限都直接退出，不调用 IK 改写 HOME。"""
    from dataclasses import replace

    from handumi.robots.self_collision import CollisionResult

    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path)
    args.start_reference = "episode-relative"
    runtime = replay.load_embodiment("rm75b")
    runtime.config.ik_weights = replace(runtime.config.ik_weights, self_collision_weight=100)
    upper = np.full(7, 10.)
    if collision_free:
        upper[0] = -0.01
    runtime.robot = SimpleNamespace(joints=SimpleNamespace(lower_limits=np.full(7, -10.), upper_limits=upper))

    def reject_ik(*args, **kwargs):
        """检测首帧场景中的任何 IK 调用。"""
        pytest.fail("The episode HOME frame called IK")

    monkeypatch.setattr(runtime.solver_cls, "ik", reject_ik)
    args._episode_collision_checker = SimpleNamespace(
        model=object(),
        check_pose=lambda q: CollisionResult(collision_free, 0.0, ("arm", "gripper"), "test"),
    )
    message = r"Joint constraint exceeded: frame 0" if collision_free else r"Self-collision.*frame=0"
    with pytest.raises(SystemExit, match=message):
        replay.solve_episode(args)


def test_start_rotation_failure_and_strict_later_frame(monkeypatch, tmp_path):
    """首帧朝向错误必须失败，后续超差则遵循 strict 开关。"""
    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path, bad_rotation=True)
    with pytest.raises(SystemExit, match="rotation errors") as exc:
        replay.solve_episode(args)
    message = str(exc.value)
    assert "frame 0" in message
    assert "0.50 cm and 5.00 deg" in message
    assert "--robot-tcp-calibration" in message
    assert "--initial-position-tolerance-m" not in message
    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path, later_miss=True)
    args.max_ik_position_error_m = 0.005
    result = replay.solve_episode(args)
    assert result["right_pos_error_m"][1] > 0.005
    args.strict_ik = True
    with pytest.raises(SystemExit, match=r"1: .*mm/.*deg"):
        replay.solve_episode(args)


def _endpoint_replay_fixture(monkeypatch, tmp_path, right_openings):
    """提供固定基座的单臂录制和可按 X 坐标识别的源帧。"""
    from handumi.dataset.jpeg import RIGHT_WRIST

    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path)
    template, fps, info, _ = replay.load_episode_states(args)
    args.deployment_selection = DeploymentCalibration(
        "rm75b", IDENTITY_POSE7, None, "assumed", "test", False, "identity", None,
    )
    args.strict_ik = True
    args.max_ik_position_error_m = 0.020
    info.update(total_episodes=1, features={RIGHT_WRIST: {"dtype": "image"}})
    states = np.repeat(template[:1], len(right_openings), axis=0)
    states[:, 7] = 0.2 + np.arange(len(states)) * 0.01
    openings = np.column_stack((np.zeros(len(states)), right_openings)).astype(np.float32)
    monkeypatch.setattr(replay, "load_episode_states", lambda args: (states, fps, info, openings))
    return args, states, info, openings


@pytest.mark.parametrize(
    ("bad_frames", "gripper_moves", "failure"),
    [
        ((0, 1, 8, 9), True, None),
        ((8, 9), True, None),
        ((0, 1, 2, 3), True, "Moving the start would discard recorded gripper motion"),
        ((7, 8, 9), True, "no qualified last frame preserving recorded gripper motion"),
        ((0,), False, "recording contains no gripper motion"),
        ((5,), True, r"IK fidelity threshold exceeded.*5:"),
    ],
)
def test_conversion_endpoint_crop_preserves_gripper_and_interior(
    monkeypatch, tmp_path, bad_frames, gripper_moves, failure,
) -> None:
    """按三轮迭代筛选首尾并保留夹爪动作，保护区超差或中间帧超差时拒绝。"""
    right_openings = [1, 1, 1, 1, 0.45, 0.45, 0.75, 1, 1, 1] if gripper_moves else [1] * 10
    args, states, _, openings = _endpoint_replay_fixture(monkeypatch, tmp_path, right_openings)
    args._crop_failed_ik_endpoints = True
    args._gripper_motion_epsilon_m = 0.00005

    runtime = replay.load_embodiment("rm75b")
    original = runtime.solver_cls
    retries = []
    ordinary = []

    class FrameSolver(original):
        """使指定源帧持续偏离目标，记录端点求解的三次热启动。"""

        def ik(self, q, *, left_pose=None, right_pose=None):
            """用目标 X 坐标识别源帧并只对指定帧添加位置误差。"""
            result = np.concatenate(right_pose).astype(np.float32)
            frame = round((float(result[0]) - 0.2) / 0.01)
            if frame in bad_frames:
                result[2] += 0.06
            if self.config.max_iterations == 300:
                retries.append((frame, q.copy(), result.copy()))
            else:
                ordinary.append(frame)
            return result

    runtime.solver_cls = FrameSolver
    if failure is not None:
        with pytest.raises(SystemExit, match=failure):
            replay.solve_episode(args)
        return

    rollout = replay.solve_episode(args)
    start = 2 if 0 in bad_frames else 0
    if start == 0:
        assert ordinary.count(3) == 1
    np.testing.assert_array_equal(rollout["frame_indices"], np.arange(start, 8))
    np.testing.assert_array_equal(rollout["gripper_normalized"], openings[start:8])
    np.testing.assert_allclose(rollout["target_right_pose7_robot_world"][:, 0], states[start:8, 7])
    assert rollout["right_pos_error_m"].max() <= 0.020
    details = json.loads(rollout["endpoint_crop_json"].item())
    assert details == {
        "source_start_frame_index": start, "source_end_frame_index": 7,
        "gripper_motion_frames": [3, 7], "ik_rounds": 3, "max_solver_iterations": 300,
    }
    # 第 8 帧超差，单独修复第 9 帧无法让区间通过验收。
    assert [item[0] for item in retries] == np.repeat([0, 1, 2, 8] if start else [8], 3).tolist()
    for group in range(0, len(retries), 3):
        np.testing.assert_allclose(retries[group + 1][1], retries[group][2], atol=1e-6)
        np.testing.assert_allclose(retries[group + 2][1], retries[group + 1][2], atol=1e-6)


@pytest.mark.parametrize("jobs,use_cache", [(1, False), (2, False), (2, True)])
def test_conversion_cli_parallelizes_first_frame_candidates_for_one_episode(monkeypatch, tmp_path, jobs, use_cache):
    """从转换 CLI 求解单个未缓存回合，按并发配置找到最早合格帧。"""
    import handumi.cache
    import handumi.dataset
    from handumi.dataset import parallel, selection
    from handumi.dataset.writer import DatasetWriteResult
    from handumi.robots import registry
    from handumi.scripts.replay import (
        initial_pose_recovery,
        replay_prepare,
        rm75b_trajectory_recovery,
    )
    from handumi.scripts.replay.endpoint_crop import ENDPOINT_IK_MAX_ITERATIONS

    replay_args, states, info, _ = _endpoint_replay_fixture(monkeypatch, tmp_path, [1, 1, 1, 0.4, 0.8, 1])
    runtime = replay.load_embodiment("rm75b")
    candidate_threads = {}
    first_two_candidates = threading.Barrier(2, timeout=5)

    class FrameSolver(runtime.solver_cls):
        """前两帧持续超差，并要求两次端点求解同时开始。"""

        def ik(self, q, *, left_pose=None, right_pose=None):
            """使用位姿替代关节计算，记录有实际重叠的候选线程。"""
            pose = np.concatenate(right_pose).astype(np.float32)
            frame = round((float(pose[0]) - 0.2) / 0.01)
            if frame < 2:
                pose[2] += 0.06
                if self.config.max_iterations == ENDPOINT_IK_MAX_ITERATIONS and frame not in candidate_threads:
                    candidate_threads[frame] = threading.get_ident()
                    if jobs > 1:
                        first_two_candidates.wait()
            return pose

    def check_calibration(args, source_info):
        """提供测试录制对应的固定基座标定。"""
        args.deployment_selection = replay_args.deployment_selection
        return None, None

    def share_runtime(args):
        """让预求解和后续转换共用笛卡尔测试模型。"""
        args._runtime = runtime

    written = []

    def write(root, repo_id, *, results, **kwargs):
        """记录真实转换主循环送出的回合。"""
        written.extend(results)
        return DatasetWriteResult({0: 0}, {})

    monkeypatch.setattr(runtime, "solver_cls", FrameSolver)
    monkeypatch.setattr(initial_pose_recovery, "find_start_poses", lambda *_a, **_kw: (1, [], False))
    monkeypatch.setattr(rm75b_trajectory_recovery, "_position_lower_bounds", lambda *_: np.zeros(len(states)))
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 2)
    monkeypatch.setattr(
        selection, "resolve_dataset_selection",
        lambda *_a, **_kw: SimpleNamespace(root=tmp_path, repo_id="local/source"),
    )
    monkeypatch.setattr(handumi.dataset, "ensure_metadata", lambda **_kw: info)
    monkeypatch.setattr(handumi.dataset, "load_raw_episode", lambda **_kw: SimpleNamespace(states=states))
    monkeypatch.setattr(handumi.cache, "configure_jax_runtime", lambda **_kw: None)
    monkeypatch.setattr(conversion, "check_local_tcp_input", check_calibration)
    monkeypatch.setattr(conversion, "_resolve_conversion_tcp_calibration", lambda *_: SimpleNamespace(source="test"))
    monkeypatch.setattr(conversion, "_shared_conversion_runtime", share_runtime)
    monkeypatch.setattr(conversion, "_canonical_command_states_from_rollout", lambda rollout, **_kw: rollout["qpos"])
    monkeypatch.setattr(conversion, "_write_conversion", write)
    if use_cache:
        monkeypatch.setattr(replay_prepare, "episode_identity", lambda *_: ("a" * 64, {}))
        monkeypatch.setattr(registry, "load_robot_config", lambda *_: runtime.config)
    output = tmp_path / "converted"
    monkeypatch.setattr("sys.argv", [
        "convert", str(tmp_path), "--robot", "rm75b", "--output", str(output),
        "--robot-tcp-calibration", str(replay_args.robot_tcp_calibration),
        "--skip-quality-filter", "--jobs", str(jobs),
        *([] if use_cache else ["--no-solve-cache"]),
    ])

    conversion.main()

    assert set(candidate_threads) == {0, 1}
    assert len(set(candidate_threads.values())) == jobs
    assert len(written) == 1
    assert written[0].source_start_frame_index == 2
    np.testing.assert_allclose(written[0].states[:, 0], states[2:-1, 7])


def test_endpoint_crop_checks_actual_first_output_pose(monkeypatch, tmp_path):
    """逐帧门槛内的较早解不能代替满足首帧门槛的关节解。"""
    from handumi.scripts.replay.endpoint_crop import ENDPOINT_IK_MAX_ITERATIONS

    args, _, _, _ = _endpoint_replay_fixture(monkeypatch, tmp_path, [1, 1, 0.4, 0.4, 1, 1])
    args._crop_failed_ik_endpoints = True
    args._gripper_motion_epsilon_m = 0.00005
    args.initial_position_tolerance_m = 0.005
    runtime = replay.load_embodiment("rm75b")
    endpoint_errors = []

    class FrameSolver(runtime.solver_cls):
        """首轮仅满足逐帧门槛，后续迭代才满足首帧门槛。"""

        def ik(self, q, *, left_pose=None, right_pose=None):
            """对首个源帧依次生成 10 mm 和 4 mm 的位置误差。"""
            pose = np.concatenate(right_pose).astype(np.float32)
            if np.isclose(pose[0], 0.2):
                offset = 0.010
                if self.config.max_iterations == ENDPOINT_IK_MAX_ITERATIONS:
                    offset = 0.004 if endpoint_errors else offset
                    endpoint_errors.append(offset)
                pose[2] += offset
            return pose

    monkeypatch.setattr(runtime, "solver_cls", FrameSolver)
    rollout = replay.solve_episode(args)
    assert 0.0 < rollout["right_pos_error_m"][0] <= args.initial_position_tolerance_m
    assert rollout["initial_max_position_error_m"].item() == pytest.approx(rollout["right_pos_error_m"][0])
    assert rollout["frame_indices"][0] == 0


def test_protected_gripper_motion_includes_slow_actuation() -> None:
    """逐帧变化不足死区的慢速闭合和张开仍能形成受保护区间。"""
    from handumi.scripts.replay.endpoint_crop import gripper_motion_bounds

    closing = np.linspace(1.0, 0.6, 50)
    opening = closing[::-1]
    right = np.r_[np.ones(6), closing, opening, np.ones(6)]
    left = np.linspace(0, 1, len(right))  # 未激活侧的变化不影响裁剪范围。
    assert np.max(np.abs(np.diff(right))) < 0.02
    first, last = gripper_motion_bounds(np.column_stack((left, right)), (1,), epsilon=0.02)
    assert 6 < first < len(right) // 2 < last < len(right) - 6
    assert gripper_motion_bounds(np.ones((len(right), 2)), (1,), epsilon=0.02) is None


def test_debug_retains_finite_solution_after_first_pose_error(monkeypatch, tmp_path):
    """首帧超差时继续求完整轨迹，并保留首帧准备的误差。"""
    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path, bad_rotation=True)
    args.allow_initial_tcp_error = True
    result = replay.solve_episode(args)
    assert result["initial_fidelity_exceeded"].item()
    assert result["initial_max_rotation_error_deg"].item() > args.max_ik_rotation_error_deg
    assert len(result["qpos"]) == 2
    assert np.isfinite(result["qpos"]).all()


@pytest.mark.parametrize("allow_initial_tcp_error", [False, True])
def test_absolute_tcp_rejects_first_pose_collision(monkeypatch, tmp_path, allow_initial_tcp_error):
    """绝对首帧即使命中录制位姿，碰撞时也必须报出原始帧号。"""
    from dataclasses import replace

    from handumi.robots.self_collision import CollisionResult

    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path)
    args.allow_initial_tcp_error = allow_initial_tcp_error
    runtime = replay.load_embodiment("rm75b")
    runtime.config.ik_weights = replace(runtime.config.ik_weights, self_collision_weight=100)
    args._episode_collision_checker = SimpleNamespace(
        model=object(),
        check_pose=lambda q: CollisionResult(False, -0.01, ("arm", "gripper"), "test"),
    )
    with pytest.raises(SystemExit, match=r"Self-collision.*frame=0"):
        replay.solve_episode(args)


@pytest.mark.parametrize(
    ("mode", "start_reference"),
    [("local-relative", "absolute"), ("absolute-tcp", "absolute"), ("absolute-tcp", "episode-relative")],
)
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("motion_safe", [False, True])
def test_collision_checked_replay_respects_strict_ik(
    monkeypatch, tmp_path, capsys, mode, start_reference, strict, motion_safe
):
    """碰撞始终拒绝；安全但超差的轨迹按 strict 开关警告或失败。"""
    from dataclasses import replace

    import handumi.robots.self_collision as collision

    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path, later_miss=True)
    args.retarget_mode = mode
    args.start_reference = start_reference
    args.strict_ik = strict
    args.max_ik_position_error_m = 0.001
    runtime = replay.load_embodiment("rm75b")
    runtime.config.ik_weights = replace(
        runtime.config.ik_weights, self_collision_weight=100.0
    )
    runtime.robot = SimpleNamespace(joints=SimpleNamespace(
        lower_limits=np.full(7, -10.0), upper_limits=np.full(7, 10.0)
    ))
    runtime.load_urdf = lambda: None
    original_solver = runtime.solver_cls  # 复用既有可控精度的虚拟求解器。
    checked_segments = []  # 确认每种 strict 设置均执行运动碰撞检查。

    class Solver(original_solver):
        """补充碰撞重试需要的配置和模型接口。"""

        def __init__(self, config=None, locked_joint_indices=()):
            """保留虚拟运动学并暴露可替换的配置。"""
            super().__init__(config, locked_joint_indices)
            self.config = config
            self.robot_collision = None

    class Checker:
        """姿态安全，运动段可模拟安全或碰撞。"""

        def __init__(self, robot, model, urdf, margin):
            """接受与真实检查器一致的构造参数。"""
            self.model = model

        def check_pose(self, q):
            """允许 home 与首帧姿态。"""
            return collision.CollisionResult(True, 0.1, ("arm", "gripper"), "clear")

        def check_segment(self, start, end):
            """记录连续检测，并返回本例设定的碰撞结果。"""
            checked_segments.append(1)
            return collision.CollisionResult(
                motion_safe, 0.1 if motion_safe else -0.01,
                ("arm", "gripper"), "test motion",
            )

    runtime.solver_cls = Solver
    monkeypatch.setattr(collision, "CollisionChecker", Checker)
    monkeypatch.setattr(collision, "GripperBoxCollisionChecker", Checker)
    if not motion_safe:
        with pytest.raises(SystemExit, match="Self-collision validation failed"):
            replay.solve_episode(args)
    elif strict:
        with pytest.raises(SystemExit, match="IK fidelity threshold exceeded"):
            replay.solve_episode(args)
    else:
        result = replay.solve_episode(args)
        assert result["right_pos_error_m"][1] > args.max_ik_position_error_m
        assert "warning: IK fidelity threshold exceeded" in capsys.readouterr().out
    assert checked_segments


def test_perframe_ik_preserves_all_source_frames(monkeypatch, tmp_path):
    """逐帧求解 IK，确保每帧均调用限速求解器并保留全部原始帧。"""
    args, states, _, _ = _fixture_replay(monkeypatch, tmp_path)
    states = np.repeat(states[:1], 21, axis=0)
    states[:, 7] += np.linspace(0, 0.01, len(states))
    runtime = replay.load_embodiment("rm75b")
    original_solver = runtime.solver_cls
    calls = []

    class CountingSolver(original_solver):
        """统计逐帧限速求解器的 IK 调用。"""

        def ik(self, q, **kwargs):
            """记录求解并沿用原测试求解器。"""
            if self.limited:
                calls.append(1)
            return super().ik(q, **kwargs)

    runtime.solver_cls = CountingSolver
    info = {"handumi": {"recording_device": "vive", "active_sides": ["right"],
                         "tracking_workspace": "table"}}
    monkeypatch.setattr(replay, "load_episode_states", lambda args: (states, 30., info, None))
    args.strict_ik = True
    result = replay.solve_episode(args)
    assert len(result["qpos"]) == len(states)
    assert len(calls) == len(states) - 1
    assert max(result["right_pos_error_m"]) <= 0.02


def test_perframe_ik_rejects_missed_source_frame(monkeypatch, tmp_path):
    """逐帧求解中任意单帧未跟上目标超差时，必须在该帧报错拒绝。"""
    args, states, _, _ = _fixture_replay(monkeypatch, tmp_path, later_miss=True)
    states = np.repeat(states[:1], 11, axis=0)
    states[2, 7] += 0.10
    info = {"handumi": {"recording_device": "vive", "active_sides": ["right"],
                         "tracking_workspace": "table"}}
    monkeypatch.setattr(replay, "load_episode_states", lambda args: (states, 30., info, None))
    args.strict_ik = True
    with pytest.raises(SystemExit, match=r"2: .*mm/.*deg"):
        replay.solve_episode(args)


def test_perframe_collision_retries(monkeypatch, tmp_path):
    """逐帧运动发生碰撞时触发带碰撞权重的重试，并继续求解后续帧。"""
    from dataclasses import replace

    import handumi.robots.self_collision as collision

    args, states, _, _ = _fixture_replay(monkeypatch, tmp_path)
    states = np.repeat(states[:1], 11, axis=0)
    states[:, 7] += np.linspace(0, 0.01, len(states))
    info = {"handumi": {"recording_device": "vive", "active_sides": ["right"],
                         "tracking_workspace": "table"}}
    monkeypatch.setattr(replay, "load_episode_states", lambda args: (states, 30., info, None))
    runtime = replay.load_embodiment("rm75b")
    runtime.config.ik_weights = replace(runtime.config.ik_weights, self_collision_weight=100)
    runtime.robot = SimpleNamespace(joints=SimpleNamespace(
        lower_limits=np.full(7, -10.), upper_limits=np.full(7, 10.)))
    runtime.load_urdf = lambda: None
    old_solver = runtime.solver_cls
    calls = []
    attempts = []

    class Solver(old_solver):
        """统计关键帧与碰撞重试的目标。"""

        def __init__(self, config=None, locked_joint_indices=()):
            """保存碰撞重试所需配置。"""
            super().__init__(config, locked_joint_indices)
            self.config = config
            self.robot_collision = object()

        def ik(self, q, **kwargs):
            """重试时略微改变关节角，迫使关键帧重新生成。"""
            result = super().ik(q, **kwargs)
            if self.limited:
                calls.append((float(kwargs["right_pose"][0][0]), self.config.self_collision_weight))
                if self.config.self_collision_weight:
                    result[0] += 0.001
            return result

    class Checker:
        """只让第一个非关键帧的插值运动失败一次。"""

        def __init__(self, robot, model, urdf, margin):
            """保存传入的碰撞模型。"""
            self.model = model

        def check_pose(self, q):
            """允许首帧姿态。"""
            return collision.CollisionResult(True, 0.1, ("Link2", "gripper_link"), "clear")

        def check_segment(self, start, end):
            """第一次连续运动失败，其后通过。"""
            attempts.append(1)
            safe = len(attempts) != 1
            return collision.CollisionResult(safe, 0.1 if safe else 0.0,
                                             ("Link2", "gripper_link"), "test")

    runtime.solver_cls = Solver
    monkeypatch.setattr(collision, "GripperBoxCollisionChecker", Checker)
    args.strict_ik = True
    result = replay.solve_episode(args)
    assert len(result["qpos"]) == len(states)
    assert len(attempts) >= len(states)
    assert any(weight == 100 for _, weight in calls)
    # 碰撞重试后后续帧仍按无碰撞权重逐帧求解。
    assert len([target for target, weight in calls if weight == 0]) == len(states) - 1
    assert result["self_collision_validation"].item() == collision.GRIPPER_BOX_VALIDATION_VERSION


def test_initial_solve_uses_home_and_only_active_arm(monkeypatch, tmp_path):
    """单臂首帧从 HOME 求解，未启用侧的运动不参与误差判定。"""
    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path)
    runtime = replay.load_embodiment("rm75b")
    runtime.config.posture_q = np.array([0.9, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    original_solver = runtime.solver_cls
    seeds = []

    class WitnessSolver(original_solver):
        """记录种子并让未启用侧的 FK 随右臂发生偏移。"""

        def ik(self, q, *, left_pose, right_pose):
            """记录首帧输入，再委托基类命中右臂目标。"""
            seeds.append(q.copy())
            return super().ik(q, left_pose=left_pose, right_pose=right_pose)

        def fk_pose7(self, q):
            """为未启用侧生成不参与验收的虚拟位置。"""
            left, right = super().fk_pose7(q)
            left[0] += q[0]
            return left, right

    runtime.solver_cls = WitnessSolver
    result = replay.solve_episode(args)
    np.testing.assert_allclose(seeds[0], runtime.config.home_q)
    assert result["initial_max_position_error_m"][0] < 0.005


def test_initial_recovery_searches_fixed_tcp_and_rejects_unsafe_pose():
    """同一 TCP 的两组关节分支中，只保留满足限位、锁定和碰撞检查的一支。"""
    from typing import NamedTuple

    import jax.numpy as jnp

    from handumi.scripts.replay.initial_pose_recovery import find_start_poses

    def flange(x: float, y: float) -> np.ndarray:
        """生成具有解 ±x 的虚拟法兰平移，单位 m。"""
        transform = np.eye(4)
        transform[:3, 3] = [x**2, y, 0.0]
        return transform

    class JointLimits(NamedTuple):
        """虚拟关节的上下限。"""

        lower_limits: np.ndarray
        upper_limits: np.ndarray

    class Model(NamedTuple):
        """提供可微分的虚拟法兰模型。"""

        joints: JointLimits

        def forward_kinematics(self, q):
            """返回 wxyz 四元数和 xyz 平移，共一条连杆。"""
            return jnp.array([[1.0, 0.0, 0.0, 0.0, q[0] ** 2, q[1], 0.0]])

    mount = np.eye(4)
    mount[0, 3] = 0.10
    runtime = SimpleNamespace(
        arm_joint_indices=lambda _side: [0, 1],
        robot=Model(JointLimits(np.array([-1, -1]), np.array([1, 1]))),
        arms={"right": SimpleNamespace(ee_index=0)},
    )
    solver = SimpleNamespace(
        locked_joint_indices=(1,),
        fk_pose7=lambda q: (IDENTITY_POSE7, mat_to_pose7(flange(*q))),
    )
    tool = SimpleNamespace(
        matrices={"right": mount},
        achieved_tcp=lambda _side, pose: mat_to_pose7(pose7_to_mat(pose) @ mount),
    )
    checker = SimpleNamespace(check_pose=lambda q: SimpleNamespace(safe=q[0] > 0))
    target = mat_to_pose7(flange(0.5, 0.2) @ mount)
    tried, candidates, minimized_max_error = find_start_poses(
        runtime, solver, checker, tool, target, np.array([-0.2, 0.2], dtype=np.float32),
        position_limit_m=0.005, rotation_limit_deg=5.0,
    )

    assert tried == 16
    assert not minimized_max_error
    assert len(candidates) == 1
    np.testing.assert_allclose(candidates[0], [0.5, 0.2], atol=1e-5)


def test_initial_recovery_can_trade_position_margin_for_orientation():
    """平方和最优点超差时，最大误差优化可得到两项同时达标的候选。"""
    from handumi.scripts.replay.initial_pose_recovery import _minimize_worst_tcp_error

    def evaluate(q):
        """构造归一化的线性位置和朝向误差，对应解析的导数。"""
        x = q[0]
        return np.array([x, 0, 0, 1.1 - 0.25 * x, 0, 0]), np.array([[1], [0], [0], [-0.25], [0], [0]])

    seed = np.array([0.25 * 1.1 / (1 + 0.25**2)])
    assert evaluate(seed)[0][3] > 1
    candidate = _minimize_worst_tcp_error(seed, np.array([0.0]), np.array([2.0]), evaluate)
    np.testing.assert_allclose(candidate, [0.88], atol=1e-6)


def test_tcp_continuation_warm_starts_each_substep():
    """子步从上一可用关节角起算，结束后恢复常规关节步长限制。"""
    from handumi.scripts.replay.initial_pose_recovery import continue_tcp_step

    class Solver:
        """用一个关节模拟以米表示的末端 X 平移。"""

        config = KinematicsConfig(max_joint_delta=0.2)

        def fk_pose7(self, q):
            """返回模拟法兰位姿。"""
            return IDENTITY_POSE7, np.r_[q[0], IDENTITY_POSE7[1:]]

        def ik(self, q, *, right_pose):
            """记录上一步的初值和当前插值目标。"""
            assert self.config.max_joint_delta is None
            calls.append((q[0], right_pose[0][0]))
            return right_pose[0][:1]

    calls = []
    solver = Solver()
    config = solver.config
    tool = SimpleNamespace(achieved_tcp=lambda _side, pose: pose, target_ee=lambda _side, pose: pose)
    q = continue_tcp_step(solver, tool, np.array([0.0]), np.r_[0.4, IDENTITY_POSE7[1:]])
    np.testing.assert_allclose(calls, np.column_stack((np.arange(8), np.arange(1, 9))) * 0.05)
    np.testing.assert_allclose(q, [0.4])
    assert solver.config is config


@pytest.mark.parametrize("baseline_passes", [True, False])
def test_initial_recovery_leaves_other_outcomes_on_original_path(monkeypatch, baseline_passes):
    """原求解通过或后续帧失败时不尝试补救分支。"""
    args = replay.build_parser(public=True).parse_args(["unused"])
    args._recover_initial_pose = True
    original = {"qpos": np.zeros((2, 9))}
    tried = []

    def solve(attempt):
        """记录原流程调用，并模拟整段通过或后续失败。"""
        tried.append(getattr(attempt, "_initial_q_seed", None))
        if not baseline_passes:
            raise SystemExit("IK fidelity threshold exceeded: frame 1")
        return original

    monkeypatch.setattr(replay, "_solve_episode_fixed", solve)
    if baseline_passes:
        assert replay.solve_episode(args) is original
    else:
        with pytest.raises(SystemExit, match="frame 1"):
            replay.solve_episode(args)
    assert tried == [None]


@pytest.mark.parametrize("passing_candidate", [2, 7])
def test_initial_recovery_requires_a_strict_trajectory_within_budget(monkeypatch, passing_candidate):
    """只接收严格整段通过者，并在六次完整轨迹试跑后结束。"""
    args = replay.build_parser(public=True).parse_args(["unused"])
    args._recover_initial_pose = True
    args.strict_ik = False  # 完整轨迹缓存先关闭严格验收。
    candidates = [np.full(9, value) for value in range(1, 9)]
    tried = []

    def solve(attempt):
        """模拟原首帧超差、候选整段超差和候选整段通过。"""
        seed = getattr(attempt, "_initial_q_seed", None)
        if seed is None:
            assert not getattr(attempt, "_retry_tcp_substeps", False)
            raise replay._InitialPoseFidelityError("original first-frame error", 16, candidates)
        assert attempt.strict_ik and not attempt._recover_initial_pose and attempt._retry_tcp_substeps
        value = int(seed[0])
        tried.append(value)
        if value != passing_candidate:
            raise SystemExit("IK fidelity threshold exceeded: frame 1")
        return {
            "qpos": np.stack([seed, seed]), "right_pos_error_m": np.zeros(2),
            "right_rot_error_deg": np.zeros(2),
        }

    monkeypatch.setattr(replay, "_solve_episode_fixed", solve)
    if passing_candidate == 2:
        rollout = replay.solve_episode(args)
        assert rollout["qpos"][0, 0] == 2
        assert json.loads(rollout["initial_pose_recovery_json"].item()) == {
            "seeds_tried": 16, "feasible_start_poses": 8, "trajectory_attempts": 2,
        }
        assert tried == [1, 2]
    else:
        with pytest.raises(SystemExit, match="original first-frame error.*6 trajectory attempts"):
            replay.solve_episode(args)
        assert tried == list(range(1, 7))


def test_nonfinite_source_and_cached_values_rejected(monkeypatch, tmp_path):
    """源姿态和缓存只要包含 NaN 就不能通过 TCP 验收。"""
    args, states, _, _ = _fixture_replay(monkeypatch, tmp_path)
    states[1, 7] = np.nan
    with pytest.raises(SystemExit, match="non-finite.*frame 1"):
        replay.solve_episode(args)
    cache = {"qpos": np.zeros((2, 7)), "frame_indices": np.array([3, 4])}
    for side in ("left", "right"):
        cache[f"{side}_pos_error_m"] = np.zeros(2)
        cache[f"{side}_rot_error_deg"] = np.zeros(2)
    cache["right_rot_error_deg"][1] = np.nan
    resolve = SimpleNamespace(
        retarget_mode="absolute-tcp",
        max_ik_position_error_m=0.005,
        max_ik_rotation_error_deg=5.0,
    )
    with pytest.raises(SystemExit, match="non-finite.*frame 4"):
        conversion._require_absolute_tcp_fidelity(resolve, cache)


def test_nonfinite_ik_output_is_rejected_at_first_frame(monkeypatch, tmp_path):
    """首帧求解器返回非有限关节时不能绕过误差阈值。"""
    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path)
    runtime = replay.load_embodiment("rm75b")
    original_solver = runtime.solver_cls

    class NonFiniteSolver(original_solver):
        """模拟数值求解产生无效关节的故障。"""

        def ik(self, q, *, left_pose, right_pose):
            """返回无穷值供检查。"""
            return np.full_like(q, np.inf)

    runtime.solver_cls = NonFiniteSolver
    with pytest.raises(
        SystemExit, match="non-finite initial IK joint or FK at frame 0"
    ):
        replay.solve_episode(args)


def test_rejects_controller_layout_that_claims_tcp_already_applied(
    monkeypatch, tmp_path
):
    """controller raw 布局不能同时声称已将标定应用于 state。"""
    args, states, _, _ = _fixture_replay(monkeypatch, tmp_path)
    info = {
        "handumi": {
            "recording_device": "vive",
            "active_sides": ["right"],
            "tracking_workspace": "table",
            "controller_tcp_calibration": {"applied_to_state": True},
        }
    }
    monkeypatch.setattr(
        replay, "load_episode_states", lambda args: (states, 30.0, info, None)
    )
    with pytest.raises(SystemExit, match="already-applied"):
        replay.solve_episode(args)


@pytest.mark.parametrize("installed", [False, True])
def test_rm75b_default_tool_calibration(tmp_path, monkeypatch, installed):
    """RM75B 从本机 T_end_tcp 加载工具矩阵，并拒绝非法矩阵。"""
    from handumi.calibration import robot_tcp
    from handumi.robots.registry import PACKAGE_ROOT

    monkeypatch.setattr(robot_tcp, "RESOURCE_ROOT", PACKAGE_ROOT if installed else tmp_path)
    monkeypatch.chdir(tmp_path if installed else tmp_path.parent)
    path = tmp_path / "configs" / "calibration" / "T_end_tcp.yaml"
    path.parent.mkdir(parents=True)
    matrix = np.eye(4)
    matrix[2, 3] = 0.19
    path.write_text(yaml.safe_dump({"T_end_tcp": matrix.tolist()}), encoding="utf-8")
    arms = {"right": SimpleNamespace(ee_link="Link7")}

    calibration = load_robot_tcp_calibration("rm75b", arms)

    assert calibration.path == path
    assert calibration.ee_links == {"right": "Link7"}
    np.testing.assert_array_equal(calibration.matrices["right"], matrix)
    assert not calibration.verified
    matrix[0, 0] = 2.0
    path.write_text(yaml.safe_dump({"T_end_tcp": matrix.tolist()}), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"SE\(3\)"):
        load_robot_tcp_calibration("rm75b", arms)


def test_robot_tcp_calibration_override_and_missing_rig_path(tmp_path):
    """命令行路径优先，rig 中显式指定的标定缺失时报错。"""
    missing_path = tmp_path / "missing-tcp.yaml"
    rig_path = tmp_path / "rig.yaml"
    rig_path.write_text(
        yaml.safe_dump({"deployment": {"robot_tcp_calibrations": {"rm75b": str(missing_path)}}}),
        encoding="utf-8",
    )
    tool_path = _tool_file(tmp_path / "tool.yaml", np.eye(4))
    arms = {"right": SimpleNamespace(ee_link="Link7")}

    calibration = load_robot_tcp_calibration(
        "rm75b", arms, explicit_path=tool_path, rig_config=rig_path
    )

    assert calibration.path == tool_path
    with pytest.raises(SystemExit, match="Missing robot TCP calibration: .*missing-tcp.yaml"):
        load_robot_tcp_calibration("rm75b", arms, rig_config=rig_path)


def test_tool_matrix_validation_and_cache_digest(tmp_path):
    """工具位姿方向、非法矩阵、内容变更和缓存签名均受检测。"""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", [30, 40, 10], degrees=True).as_matrix()
    matrix[:3, 3] = [0.1, 0.2, 0.3]
    path = _tool_file(tmp_path / "tool.yaml", matrix)
    arms = {"right": SimpleNamespace(ee_link="Link7")}
    calibration = load_robot_tcp_calibration("rm75b", arms, explicit_path=path)
    target = np.r_[
        [0.4, -0.3, 0.5], Rotation.from_euler("z", 40, degrees=True).as_quat()
    ]
    ee = calibration.target_ee("right", target)
    np.testing.assert_allclose(
        pose7_to_mat(ee) @ matrix, pose7_to_mat(target), atol=1e-6
    )
    np.testing.assert_allclose(calibration.achieved_tcp("right", ee), target, atol=1e-6)
    original = load_robot_tcp_calibration("rm75b", arms, explicit_path=path)
    matrix[0, 3] += 0.01
    _tool_file(path, matrix)
    changed = load_robot_tcp_calibration("rm75b", arms, explicit_path=path)
    assert original.sha256 != changed.sha256
    matrix[0, 0] = 3.0
    _tool_file(path, matrix)
    with pytest.raises(SystemExit, match=r"SE\(3\)"):
        load_robot_tcp_calibration("rm75b", arms, explicit_path=path)


@pytest.mark.parametrize("placement", ["auto", "dataset-xy-yaw"])
def test_rm75b_absolute_tcp_restores_precise_defaults(placement):
    """逐段与共享底座使用相同的 5 mm/5° 默认值，显式参数始终优先。"""
    parser = replay.build_parser()
    options = ["unused", "--robot", "rm75b", "--retarget-mode", "absolute-tcp",
               "--base-placement", placement, "--strict-ik", "--headless", "--prepare-mode", "all"]
    args = parser.parse_args(options)
    replay.resolve_replay_options(args)
    assert (args.initial_position_tolerance_m, args.max_ik_position_error_m,
            args.max_ik_rotation_error_deg) == (0.005, 0.005, 5.0)
    explicit = parser.parse_args(options + ["--initial-position-tolerance-m", "0.012",
        "--max-ik-position-error-m", "0.015", "--max-ik-rotation-error-deg", "8"])
    replay.resolve_replay_options(explicit)
    assert (explicit.initial_position_tolerance_m, explicit.max_ik_position_error_m,
            explicit.max_ik_rotation_error_deg) == (0.012, 0.015, 8.0)


@pytest.mark.parametrize("mode", ["local-relative", "anchored", "absolute-table"])
def test_rm75b_other_retarget_defaults_are_unchanged(mode):
    """其他重定向模式保留原先的首帧、位置与姿态容差。"""
    args = replay.build_parser().parse_args(["unused", "--robot", "rm75b", "--retarget-mode", mode])
    replay.resolve_replay_options(args)
    assert (args.initial_position_tolerance_m, args.max_ik_position_error_m,
            args.max_ik_rotation_error_deg) == (0.01, 0.03, 45.0)


def test_identity_fallback_and_option_defaults(tmp_path):
    """仅新模式在缺失桌面标定时采用有来源标记的单位变换。"""
    placement = resolve_deployment_calibration(
        "rm75b", rig_config=tmp_path / "missing.yaml", identity_fallback=True
    )
    assert (
        placement.path is None
        and placement.source == "identity_assumed_table_equals_base"
    )
    np.testing.assert_allclose(placement.pose7, IDENTITY_POSE7)
    with pytest.raises(SystemExit, match="Missing deployment calibration"):
        resolve_deployment_calibration(
            "rm75b", explicit_path=tmp_path / "missing.yaml", identity_fallback=True
        )
    args = replay.build_parser().parse_args(
        ["unused", "--retarget-mode", "absolute-tcp"]
    )
    replay.resolve_replay_options(args)
    assert (
        args.absolute_orientation,
        args.max_ik_position_error_m,
        args.max_ik_rotation_error_deg,
    ) == ("table-absolute", 0.005, 5.0)
    conflicting = replay.build_parser().parse_args(
        [
            "unused",
            "--retarget-mode",
            "absolute-tcp",
            "--absolute-orientation",
            "relative-start",
        ]
    )
    with pytest.raises(SystemExit, match="relative-start conflicts"):
        replay.resolve_replay_options(conflicting)
    old = replay.build_parser().parse_args(
        ["unused", "--retarget-mode", "local-relative"]
    )
    replay.resolve_replay_options(old)
    assert (
        old.absolute_orientation,
        old.max_ik_position_error_m,
        old.max_ik_rotation_error_deg,
    ) == ("relative-start", 0.03, 45.0)

    # 即使机器人存在模拟摆放，auto 也必须按确认的规则采用单位变换。
    piper = resolve_deployment_calibration(
        "piper", rig_config=tmp_path / "missing.yaml", identity_fallback=True
    )
    assert piper.profile == "identity"
    simulation = resolve_deployment_calibration(
        "piper",
        profile="sim",
        rig_config=tmp_path / "missing.yaml",
        identity_fallback=True,
    )
    assert simulation.profile == "sim" and simulation.path.is_file()


@pytest.mark.parametrize("identity_fallback", [False, True])
def test_explicit_local_requires_measured_placement(tmp_path, identity_fallback):
    """显式 local 缺失时必须报错，不能被单位变换回退掩盖。"""
    with pytest.raises(SystemExit, match="No lab-local table calibration"):
        resolve_deployment_calibration(
            "rm75b",
            profile="local",
            rig_config=tmp_path / "missing.yaml",
            identity_fallback=identity_fallback,
        )


def test_default_controller_calibration_invalidates_replay_cache(tmp_path, monkeypatch):
    """默认控制器标定改变后，回放缓存键改变。"""
    from dataclasses import replace

    from handumi.robots import registry

    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    info = {"total_episodes": 1, "fps": 30, "handumi": {"recording_device": "vive"}}
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    source_path = tmp_path / "controller.yaml"
    tool_path = _tool_file(tmp_path / "robot_tool.yaml", np.eye(4))
    config = replace(
        registry.load_robot_config("rm75b"),
        controller_tcp_calibrations={"vive": source_path},
    )
    monkeypatch.setattr(registry, "load_robot_config", lambda robot: config)
    args = replay.build_parser().parse_args(
        [
            str(root), "--robot", "rm75b", "--retarget-mode", "absolute-tcp",
            "--robot-tcp-calibration", str(tool_path),
        ]
    )
    args.dataset_root = root
    replay.resolve_replay_options(args)

    def write_source(offset):
        """更新默认控制器到 TCP 的平移，保持配置路径不变。"""
        pose = {"position": [offset, 0, 0], "quaternion": [0, 0, 0, 1]}
        source_path.write_text(
            yaml.safe_dump({"calibration": {
                "controller_to_gripper_tcp": {"left": pose, "right": pose}
            }}),
            encoding="utf-8",
        )

    from handumi.scripts.replay.replay_prepare import episode_identity

    loaded = (np.zeros((2, 16)), 30.0, info, None)
    write_source(0.01)
    signature, _ = episode_identity(args, loaded)
    write_source(0.02)
    assert episode_identity(args, loaded)[0] != signature

    # 显式选择优先于默认文件；未生效的默认标定变化不应使签名失效。
    explicit_path = tmp_path / "explicit.yaml"
    explicit_path.write_bytes(source_path.read_bytes())
    args.controller_tcp_calibration = explicit_path
    explicit_signature, _ = episode_identity(args, loaded)
    write_source(0.03)
    assert episode_identity(args, loaded)[0] == explicit_signature
    explicit_path.write_bytes(source_path.read_bytes())
    assert episode_identity(args, loaded)[0] != explicit_signature


@pytest.mark.parametrize("collision", [False, True])
def test_real_rm75b_ik_on_reachable_tcp_trajectory(monkeypatch, tmp_path, collision):
    """用真实 RM75B FK 构造连续可达示教，要求 TCP 误差通过新门槛。"""
    runtime = load_embodiment("rm75b")
    solver = runtime.solver_cls()
    tool = np.eye(4)
    tool[:3, :3] = Rotation.from_euler("xyz", [25, -15, 60], degrees=True).as_matrix()
    tool[:3, 3] = [0.02, -0.03, 0.12]
    tool_path = _tool_file(tmp_path / "tool.yaml", tool)
    tool_pose = mat_to_pose7(tool)
    states = np.zeros((3, 16), dtype=np.float32)
    states[:, 6] = 1
    for i in range(3):
        q = runtime.config.home_q.copy()
        if not collision:
            q[0] += 0.01 * i
            q[3] -= 0.005 * i
        _, flange = solver.fk_pose7(q)
        states[i, 7:14] = pose_mul(flange, tool_pose)
    info = {
        "handumi": {
            "recording_device": "vive",
            "active_sides": ["right"],
            "tracking_workspace": "table",
        }
    }
    monkeypatch.setattr(
        replay, "load_episode_states", lambda args: (states, 30.0, info, None)
    )
    identity = ControllerTcpCalibration(left=IDENTITY_POSE7, right=IDENTITY_POSE7)
    selection = replay.TcpCalibrationSelection(
        calibration=identity,
        source="explicit test",
        source_robot="rm75b",
        source_gripper="test",
        tracking_device="vive",
        controller_mount="test",
        trusted_dataset_snapshot=False,
    )
    monkeypatch.setattr(
        replay, "_resolved_tcp_calibration", lambda *args, **kwargs: selection
    )
    args = replay.build_parser().parse_args(
        [
            "unused",
            "--robot",
            "rm75b",
            "--retarget-mode",
            "absolute-tcp",
            "--strict-ik",
            "--robot-tcp-calibration",
            str(tool_path),
            "--rig-config",
            str(tmp_path / "missing.yaml"),
            "--approach-seconds",
            "0",
        ]
    )
    from dataclasses import replace

    calls = []
    if collision:
        # 用合成安全距离验证整条回放分支，实际 RM75B home 不通过胶囊验收。
        import handumi.robots.self_collision as module

        class ClearChecker:
            """记录 home、逐帧和接近段的碰撞验证。"""
            def __init__(self, *args):
                """初始化合成安全模型。"""
                self.model = args[1]

            def check_pose(self, q):
                """返回安全姿态。"""
                calls.append("pose")
                return module.CollisionResult(True, 0.1, ("Link2", "gripper_link"), "clear")

            def check_segment(self, a, b):
                """返回安全运动段。"""
                calls.append("segment")
                return module.CollisionResult(True, 0.1, ("Link2", "gripper_link"), "clear")

        class StationarySolver(runtime.solver_cls):
            """固定 home 姿态以隔离真实碰撞模型的保守重叠。"""
            def ik(self, q_current, **kwargs):
                """保持当前可达姿态。"""
                return q_current.copy()

        monkeypatch.setattr(module, "GripperBoxCollisionChecker", ClearChecker)
        args._episode_runtime = replace(runtime, solver_cls=StationarySolver)
        args.approach_seconds = 0.1
    else:
        # 此分支验证运动学，关闭碰撞以隔离 home 保守包络。
        args._episode_runtime = replace(
            runtime,
            config=replace(runtime.config, ik_weights=replace(
                runtime.config.ik_weights, self_collision_weight=0.0
            )),
        )
    rollout = replay.solve_episode(args)
    if collision:
        assert len(calls) >= 5 and "pose" in calls and "segment" in calls
        assert rollout["self_collision_validation"].item() == module.GRIPPER_BOX_VALIDATION_VERSION
        assert rollout["self_collision_min_sampled_m"].item() == 0.1
    assert np.max(rollout["right_pos_error_m"]) < 0.005
    assert np.max(rollout["right_rot_error_deg"]) < 5
    np.testing.assert_allclose(
        pose7_to_mat(rollout["target_right_pose7_robot_world"]),
        pose7_to_mat(states[:, 7:14]),
        atol=1e-6,
    )


def test_conversion_rechecks_cached_and_presolved_and_forces_strict(
    monkeypatch, tmp_path
):
    """转换缓存和预解均不能绕过超差检查，新求解强制 strict。"""
    from handumi.scripts.replay import replay_prepare

    monkeypatch.setattr(replay_prepare, "load_prepared_episode", lambda args: None)
    parser = conversion.build_parser()
    args = parser.parse_args(
        ["unused", "--robot", "rm75b"]
    )
    conversion._resolve_cli_profile(parser, args)
    args.root, args.repo_id, args.revision = tmp_path, "local/test", "main"
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text("{}", encoding="utf-8")
    args.presolved = {}
    rollout = {"qpos": np.zeros((2, 7)), "frame_indices": np.array([8, 9])}
    for side in ("left", "right"):
        rollout[f"{side}_pos_error_m"] = np.zeros(2)
        rollout[f"{side}_rot_error_deg"] = np.zeros(2)
    rollout["right_pos_error_m"][1] = 0.021
    monkeypatch.setattr(
        replay_prepare, "load_prepared_episode", lambda args: rollout
    )
    with pytest.raises(SystemExit, match=r"9: .*mm/.*deg"):
        conversion._solve_with_replay_pipeline(args=args, source_episode_index=0)
    monkeypatch.setattr(replay_prepare, "load_prepared_episode", lambda args: None)
    args.presolved = {0: rollout}
    with pytest.raises(SystemExit, match=r"9: .*mm/.*deg"):
        conversion._solve_with_replay_pipeline(args=args, source_episode_index=0)
    args.presolved = {}
    observed = []
    args.no_solve_cache = True
    monkeypatch.setattr(
        replay,
        "solve_episode",
        lambda replay_args: observed.append(replay_args.strict_ik) or rollout,
    )
    conversion._solve_with_replay_pipeline(args=args, source_episode_index=0)
    assert observed == [True]


def test_episode_candidate_fidelity_failure_stops_after_retries(monkeypatch, tmp_path):
    """候选帧重试全部失败后停止，下一原始帧不进入求解。"""
    from dataclasses import replace

    from handumi.robots.self_collision import CollisionResult

    args, states, _, _ = _fixture_replay(monkeypatch, tmp_path, later_miss=True)
    runtime = replay.load_embodiment("rm75b")
    original_solver = runtime.solver_cls
    runtime.config.ik_weights = replace(runtime.config.ik_weights, self_collision_weight=1.0)
    runtime.robot = SimpleNamespace(joints=SimpleNamespace(
        lower_limits=np.full(7, -100.0), upper_limits=np.full(7, 100.0)))
    weights = []

    class Solver(original_solver):
        """记录逐帧求解器的全部碰撞代价重试。"""
        def __init__(self, config=None, locked_joint_indices=()):
            """保存测试配置以支持真实重试中的权重替换。"""
            super().__init__(config, locked_joint_indices)
            self.config = config
            self.robot_collision = object()

        def ik(self, q, *, left_pose, right_pose):
            """记录重试权重，沿用测试中不跟随目标的关节策略。"""
            if self.limited and self.config.self_collision_weight:
                weights.append(self.config.self_collision_weight)
            return super().ik(q, left_pose=left_pose, right_pose=right_pose)

    runtime.solver_cls = Solver
    class Checker:
        """所有姿态与运动均安全，迫使失败原因来自精度。"""
        model = object()
        def check_pose(self, q):
            """接受姿态。"""
            return CollisionResult(True, 1.0, ("a", "b"), "clear")
        def check_segment(self, a, b):
            """接受完整关节运动。"""
            return self.check_pose(a)

    extended = np.vstack([states, states[-1]])
    extended[2, 7] += 0.02
    info = {"handumi": {"recording_device": "vive", "active_sides": ["right"],
                        "tracking_workspace": "table"}}
    monkeypatch.setattr(replay, "load_episode_states", lambda args: (extended, 30.0, info, None))
    frames = []
    args._replay_progress = lambda stage, **details: frames.append(details["current"]) if stage == "逐帧求解" else None
    args._episode_runtime = runtime
    args._episode_collision_checker = Checker()
    args._placement_require_fidelity = True
    args.strict_ik = False
    with pytest.raises(SystemExit, match="IK fidelity threshold exceeded: frame 1"):
        replay._solve_episode_fixed(args)
    assert weights == [100.0, 300.0, 1000.0]
    assert frames == [0, 1]


def test_failed_candidate_still_tries_home_seed(monkeypatch, tmp_path):
    """候选关节分支失败后，搜索仍以 HOME 分支验证同一摆放。"""
    args, _, _, _ = _fixture_replay(monkeypatch, tmp_path)
    args.base_placement = "episode-xy"
    args.deployment_selection = None
    candidate = PlacementCandidate(np.array([0.1, 0.0]), np.zeros(7))
    calibration = DeploymentCalibration(
        "rm75b", IDENTITY_POSE7.copy(), None, "simulation", "test", False, "sim", None)
    seeds = []

    def fixed(attempt):
        """首调返回搜索上下文，候选分支失败后记录 HOME 回退。"""
        if getattr(attempt, "_placement_context_only", False):
            attempt._placement_context.update(runtime=None, tool=None, targets={},
                                              deployment=calibration, locked=())
            raise replay._PlacementContextReady
        assert attempt._placement_require_fidelity
        seed = attempt._initial_q_seed
        seeds.append(seed)
        raise SystemExit("IK fidelity threshold exceeded: frame 2")

    def search(items, evaluate, *, first_feasible):
        """每轮只尝试同一候选，模拟快速种子与完整种子两轮。"""
        assert evaluate(items[0]) is None
        raise ValueError("no candidate")

    monkeypatch.setattr(replay, "_solve_episode_fixed", fixed)
    monkeypatch.setattr(replay, "first_frame_candidates", lambda *a, **kw: [candidate])
    monkeypatch.setattr(replay, "search_feasible_placement", search)
    with pytest.raises(replay.PlacementSearchError, match="frame 2"):
        replay.solve_episode(args)
    assert len(seeds) == 4
    assert seeds[0] is not None and seeds[1] is None
    assert seeds[2] is not None and seeds[3] is None
