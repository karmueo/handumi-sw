"""验证超差关节转换、诊断帧对齐和真机入口保护。"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import pytest

from handumi.robots.registry import load_embodiment
from handumi.scripts import conversion
from handumi.scripts.replay import replay_in_real, replay_in_sim_joints, replay_prepare


@pytest.fixture
def trajectory() -> dict[str, np.ndarray]:
    """生成末帧位置和第二帧朝向超差的四帧轨迹。"""
    poses = np.tile(np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32), (4, 1))
    poses[:, 0] = np.arange(4) * 0.01
    return {
        "qpos": np.tile(load_embodiment("rm75b").home_q(), (4, 1)),
        "frame_indices": np.arange(4),
        "target_left_pose7_robot_world": poses.copy(),
        "target_right_pose7_robot_world": poses.copy(),
        "left_pos_error_m": np.zeros(4),
        "left_rot_error_deg": np.zeros(4),
        "right_pos_error_m": np.array([0, 0, 0, 0.02]),
        "right_rot_error_deg": np.array([0, 9, 0, 0]),
        "initial_max_position_error_m": np.zeros(1),
        "initial_max_rotation_error_deg": np.zeros(1),
    }


@pytest.mark.parametrize("origin", ["cache", "presolved", "serial"])
def test_debug_reuses_finite_over_threshold_solution(monkeypatch, tmp_path, trajectory, origin):
    """缓存、预求解、串行入口都保留同一份超差关节。"""
    args = conversion.build_parser().parse_args(["raw", "--debug"])
    conversion._resolve_cli_profile(conversion.build_parser(), args)
    args.root, args.repo_id = tmp_path, "local/raw"
    args.presolved = {0: trajectory} if origin == "presolved" else {}
    monkeypatch.setattr(replay_prepare, "load_prepared_episode", lambda _: trajectory if origin == "cache" else None)

    def solve(replay_args):
        """确认串行或预求解都接收调试精度策略。"""
        assert not replay_args.strict_ik
        return trajectory

    monkeypatch.setattr(replay_prepare, "prepare_episode", solve)
    rollout = conversion._solve_with_replay_pipeline(args=args, source_episode_index=0)
    np.testing.assert_array_equal(rollout["qpos"], trajectory["qpos"])
    if origin == "presolved":
        result = conversion._presolve_one(0, {"args": args})
        np.testing.assert_array_equal(result["rollout"]["qpos"], trajectory["qpos"])


@pytest.mark.parametrize("cached", [False, True])
def test_debug_retries_only_initial_fidelity_without_cache(monkeypatch, tmp_path, trajectory, cached):
    """首帧精度失败允许临时续算，碰撞失败直接返回。"""
    parser = conversion.build_parser()
    args = parser.parse_args(["raw", "--debug"])
    conversion._resolve_cli_profile(parser, args)
    args.root, args.repo_id = tmp_path, "local/raw"
    failure = "Unable to prepare replay start pose: frame 0 maximum TCP position error"
    attempts = []

    def load(_):
        """模拟先前记录的确定性首帧失败。"""
        if cached:
            raise SystemExit(failure)
        return None

    def solve(replay_args):
        """首帧精度回退仅在禁用缓存的调用中成功。"""
        attempts.append((replay_args.no_cache, getattr(replay_args, "allow_initial_tcp_error", False)))
        if attempts[-1] == (True, True):
            return trajectory
        raise SystemExit(failure)

    monkeypatch.setattr(replay_prepare, "load_prepared_episode", load)
    monkeypatch.setattr(replay_prepare, "prepare_episode", solve)
    assert conversion._solve_with_replay_pipeline(args=args, source_episode_index=0) is trajectory
    assert attempts == ([(True, True)] if cached else [(False, False), (True, True)])

    cached = False
    failure = "Self-collision validation failed: output frame=0"
    attempts.clear()
    with pytest.raises(SystemExit, match="Self-collision"):
        conversion._solve_with_replay_pipeline(args=args, source_episode_index=0)
    assert attempts == [(False, False)]


def test_debug_invalid_joint_data_still_fails(trajectory):
    """错误数值无法写成可回放关节，即使开启调试。"""
    trajectory["qpos"][2, 0] = np.nan
    with pytest.raises(SystemExit, match="non-finite.*frame 2"):
        conversion._require_absolute_tcp_fidelity(
            SimpleNamespace(debug=True, max_ik_position_error_m=0.005, max_ik_rotation_error_deg=5),
            trajectory,
        )


def test_debug_cli_uses_a_separate_local_output_and_rejects_upload(capsys):
    """默认以显式开关启用，区分普通输出，并拒绝发布调试数据。"""
    parser = conversion.build_parser()
    assert not parser.parse_args(["raw"]).debug
    args = parser.parse_args(["raw", "--debug", "--push-to-hub"])
    repo_id, root = conversion._resolve_conversion_output(
        None, source_repo_id="local/raw", embodiment="rm75b", debug=args.debug,
    )
    assert repo_id == "local/raw-rm75b-joints-debug"
    assert root.name == "raw-rm75b-joints-debug"
    with pytest.raises(SystemExit) as exc:
        conversion._resolve_cli_profile(parser, args)
    assert exc.value.code == 2
    assert "--push-to-hub" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("source", "stride", "expected"),
    [("observation.state", 1, [0, 1, 2, 3]), ("action", 2, [1, 3])],
)
def test_replay_debug_uses_original_frame_indices(monkeypatch, tmp_path, trajectory, source, stride, expected):
    """使用相同采样选择关节、目标和误差，默认回放包含末帧。"""
    from handumi.scripts.replay import ik_debug

    canonical = trajectory["qpos"][:, :7].copy()
    canonical[:, 0] = np.arange(4) * 0.1

    def load_episode(args):
        """返回相邻帧关节和独立夹爪开度。"""
        openings = np.tile(np.arange(4, dtype=np.float32)[:, None] / 4, (1, 2))
        args.observation_openings = openings[:-1]
        args.action_openings = openings[1:]
        args.recorded_openings = args.action_openings if args.source == "action" else args.observation_openings
        return canonical[:-1], canonical[1:], 30.0

    monkeypatch.setattr(replay_in_sim_joints, "load_joint_episode", load_episode)
    diagnostic = ik_debug.diagnostics(trajectory, max_position_m=0.005, max_rotation_deg=5)
    ik_debug.write_diagnostics(tmp_path, 0, diagnostic)
    args = argparse.Namespace(
        dataset_info={"handumi": {"conversion_debug": True}},
        external_layout=None, robot="rm75b", source=source, start_frame=0, stride=stride,
        max_frames=None, approach_seconds=0.0, dataset_root=tmp_path, episode=0,
    )
    rollout = replay_in_sim_joints.build_rollout(args)
    np.testing.assert_array_equal(rollout["source_frame_indices"], expected)
    np.testing.assert_array_equal(rollout["canonical_state"], canonical[expected])
    np.testing.assert_array_equal(rollout["gripper_normalized"][:, 1], np.array(expected) / 4)
    np.testing.assert_array_equal(rollout["right_rot_error_deg"], trajectory["right_rot_error_deg"][expected])
    np.testing.assert_array_equal(rollout["target_right_pose7_robot_world"], trajectory["target_right_pose7_robot_world"][expected])
    assert rollout["ik_threshold_exceeded"][-1]


def test_debug_output_cannot_drive_robot():
    """在加载硬件或轨迹之前拒绝调试产物。"""
    with pytest.raises(SystemExit, match="simulation.*debug|debug.*simulation"):
        replay_in_real.build_plan(SimpleNamespace(dataset_info={"handumi": {"conversion_debug": True}}))


def test_debug_destination_publishes_only_complete_dataset(tmp_path):
    """写入异常时目标路径留空，成功时一次发布全部内容。"""
    root = tmp_path / "debug"
    with pytest.raises(RuntimeError, match="write failed"):
        with conversion._conversion_destination(root, debug=True) as destination:
            destination.mkdir()
            (destination / "incomplete").touch()
            raise RuntimeError("write failed")
    assert list(tmp_path.iterdir()) == []

    with conversion._conversion_destination(root, debug=True) as destination:
        destination.mkdir()
        (destination / "complete").touch()
        assert not root.exists()
    assert (root / "complete").exists()


def test_debug_view_updates_target_and_failure_after_switch(trajectory):
    """目标与实际三轴使用桌面坐标，并随回合和帧一起更新。"""
    from handumi.scripts.replay import ik_debug

    status = SimpleNamespace(value="-")
    jump = SimpleNamespace(disabled=False)
    path = SimpleNamespace(points=None)
    marker = SimpleNamespace(position=None)
    axes = {}

    def add_frame(name, **kwargs):
        """记录调试视图绘制的有向坐标系。"""
        axes[name] = SimpleNamespace(**kwargs)
        return axes[name]

    server = SimpleNamespace(
        gui=SimpleNamespace(
            add_text=lambda *_, **__: status,
            add_button=lambda *_: jump,
            add_markdown=lambda *_: None,
        ),
        scene=SimpleNamespace(
            add_spline_catmull_rom=lambda *_, **__: path,
            add_icosphere=lambda *_, **__: marker,
            add_frame=add_frame,
        ),
    )
    view = replay_in_sim_joints._IkDebugView(server, ("right",), show_paths=True)
    trajectory["right_rot_error_deg"][3] = 90.0
    data = ik_debug.diagnostics(trajectory, max_position_m=0.005, max_rotation_deg=5)
    half_angle = np.sqrt(0.5)  # 90° 旋转的半角正弦和余弦。
    achieved = data["target_right_pose7_robot_world"].copy()
    achieved[3, 2] = 0.02
    achieved[3, 3:] = [half_angle, 0, 0, half_angle]
    data["fk_right_pose7_robot_world"] = achieved
    view.update_episode(data, np.array([0.25, 0, 0, 0, 0, half_angle, half_angle]))
    assert view.first_failure == 1 and not jump.disabled
    view.draw(3, approach=False)
    assert status.value == "源帧 3 · 超差 · 右 20.00 mm / 90.00°"
    np.testing.assert_allclose(marker.position, [0.25, 0.03, 0], atol=1e-7)
    assert len(path.points) == 4
    target_axes = axes["/tcp_axes/target/right"]
    actual_axes = axes["/tcp_axes/actual/right"]
    np.testing.assert_allclose(target_axes.wxyz, [half_angle, 0, 0, half_angle])
    np.testing.assert_allclose(actual_axes.wxyz, [0.5, 0.5, 0.5, 0.5], atol=1e-7)
    np.testing.assert_allclose(actual_axes.position, [0.25, 0.03, 0.02], atol=1e-7)
    view.draw(0, approach=True)
    assert not target_axes.visible and not actual_axes.visible

    # 下一个回合只选中一帧达标轨迹，回放不再显示旧回合的目标和超差信息。
    new_data = {key: value[2:3] if len(value) == 4 else value for key, value in data.items()}
    view.update_episode(new_data, None)
    view.draw(0, approach=False)
    assert view.first_failure is None and jump.disabled
    assert status.value == "源帧 2 · 达标 · 右 0.00 mm / 0.00°"
    np.testing.assert_allclose(path.points, [[0.02, 0, 0], [0.02, 0, 0]])
    np.testing.assert_allclose(marker.position, [0.02, 0, 0])
    np.testing.assert_allclose(actual_axes.position, [0.02, 0, 0])
    np.testing.assert_allclose(target_axes.wxyz, [1, 0, 0, 0])
    assert target_axes.visible and actual_axes.visible
