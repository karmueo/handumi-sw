"""验证关节级回放使用独立开度列恢复 RM75B 双指位置。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import trimesh

from handumi.dataset.canonical import expand_canonical_trajectory
from handumi.robots.registry import load_embodiment
from handumi.scripts.replay import replay_in_sim_joints as joints


def test_rm75b_display_gripper_width_at_fingertips():
    """以真实 STL 截面验证显示净宽、闭合姿态及输入关节值。"""
    runtime = load_embodiment("rm75b")
    urdf = runtime.load_urdf(load_meshes=True)
    finger_links = ("gripper_left_finger_link", "gripper_right_finger_link")
    inner_x = []
    for link, side, edge in zip(finger_links, ("left", "right"), (np.min, np.max), strict=True):
        mesh = trimesh.load_mesh(runtime.urdf_path.parent / "meshes" / f"rm75_gripper_{side}.stl")
        section = mesh.section(plane_origin=[0, 0, 210], plane_normal=[0, 0, 1])
        inner_x.append(edge(section.vertices[:, 0]) * 0.001)

    widths_m = []
    for opening, expected_width_m in (
        (0.0, 0.004828),
        (0.6496737599372864, 0.044),
        (0.7361994981765747, 0.0515),
        (0.822725236415863, 0.059),
        (0.9113626182079315, 0.0705),
        (1.0, 0.082),
    ):
        qpos = runtime.set_finger_positions(runtime.home_q(), {"right": opening})
        original = qpos.copy()
        display = joints._display_joint_positions(runtime, qpos)
        np.testing.assert_array_equal(qpos, original)
        np.testing.assert_array_equal(display[:7], original[:7])
        if opening == 0:
            np.testing.assert_array_equal(display, original)
        urdf.update_cfg(display)
        offsets = [urdf.get_transform(link, "gripper_link")[0, 3] for link in finger_links]
        gap = (inner_x[0] + offsets[0]) - (inner_x[1] + offsets[1])
        np.testing.assert_allclose(gap, expected_width_m, atol=1e-6)
        widths_m.append(gap)
    assert np.all(np.diff(widths_m) > 0)


def test_other_robots_use_original_display_joint_positions():
    """其他机器人继续向查看器传递原始关节值。"""
    runtime = SimpleNamespace(name="piper")
    qpos = np.asarray([0.1, 0.2])
    np.testing.assert_array_equal(joints._display_joint_positions(runtime, qpos), qpos)


def test_rm75b_conversion_output_includes_normalized_gripper_column():
    """转换输出为八维：七轴关节角加第八维右侧归一化夹爪开度。"""
    from handumi.scripts import conversion

    runtime = load_embodiment("rm75b")
    names = conversion._output_joint_names(SimpleNamespace(), runtime)
    assert names == [f"joint{index}.pos" for index in range(1, 8)] + [
        "right_gripper.normalized"
    ]
    qpos = np.tile(runtime.home_q(), (2, 1))
    qpos[:, 7:] = [[0.0, 0.0], [0.018134, 0.018134]]
    canonical = conversion._canonical_command_states_from_rollout(
        {
            "qpos": qpos,
            "gripper_normalized": np.asarray([[1.0, 0.8], [0.0, 0.25]]),
        },
        runtime=runtime,
    )
    assert canonical.shape == (2, 8)
    np.testing.assert_array_equal(canonical[:, :7], np.tile(runtime.home_q()[:7], (2, 1)))
    np.testing.assert_allclose(canonical[:, 7], [0.8, 0.25], atol=1e-7)


def test_verification_openings_use_last_action_and_drive_fingers():
    """验证重建用 state+最后 action，且首尾开度差异体现在显示姿态。"""
    runtime = load_embodiment("rm75b")
    observation = np.asarray(
        [[0.1, 0.2], [0.3, 0.4]], dtype=np.float32
    )
    action = np.asarray([[0.3, 0.4], [0.5, 0.6]], dtype=np.float32)
    expected = np.asarray(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32
    )
    canonical = np.column_stack(
        [np.tile(runtime.home_q()[:7], (3, 1)), expected[:, 1]]
    ).astype(np.float32)
    for source in ("observation.state", "action"):
        args = SimpleNamespace(
            source=source,
            observation_openings=observation,
            action_openings=action,
        )
        full = joints._full_episode_openings(args)
        np.testing.assert_allclose(full, expected, atol=1e-7)
        qpos, normalized = expand_canonical_trajectory(
            canonical, runtime=runtime, gripper_normalized=full
        )
        np.testing.assert_allclose(normalized, expected, atol=1e-7)
        expected_travel = 0.018134 * (1.0 - expected[:, 1])
        np.testing.assert_allclose(qpos[:, 7], expected_travel, atol=1e-7)
        np.testing.assert_allclose(qpos[:, 8], expected_travel, atol=1e-7)
        assert not np.allclose(qpos[0, 7], qpos[-1, 7])

    assert joints._full_episode_openings(
        SimpleNamespace(
            source="observation.state",
            observation_openings=observation,
            action_openings=None,
        )
    ) is None


def test_recorded_openings_drive_rm75b_fingers(monkeypatch, tmp_path):
    """旧七列规范数据与独立开度列并存时，以独立开度列为准。"""
    runtime = load_embodiment("rm75b")
    arm = runtime.home_q()[:7]
    states = np.tile(arm, (3, 1)).astype(np.float32)
    actions = states.copy()
    openings = np.asarray([[1.0, 1.0], [0.5, 0.5], [0.0, 0.0]], dtype=np.float32)
    monkeypatch.setattr(
        joints,
        "load_joint_episode",
        lambda args: (states, actions, 30.0),
    )
    args = SimpleNamespace(
        dataset_info={},
        external_layout=None,
        recorded_openings=openings,
        robot="rm75b",
        source="observation.state",
        start_frame=0,
        stride=1,
        max_frames=None,
        approach_seconds=0.0,
        dataset_root=tmp_path,
        episode=0,
        revision="main",
        repo_id="local/test",
    )
    rollout = joints.build_rollout(args)
    assert rollout["canonical_state"].shape == (3, 7)
    np.testing.assert_allclose(rollout["gripper_normalized"], openings)
    expected = np.asarray([0.0, 0.009067, 0.018134], dtype=np.float32)
    np.testing.assert_allclose(rollout["qpos"][:, 7], expected, atol=1e-7)
    np.testing.assert_allclose(rollout["qpos"][:, 8], expected, atol=1e-7)
    np.testing.assert_allclose(rollout["qpos"][:, :7], np.tile(arm, (3, 1)))

    # 旧七列数据没有独立开度列时仍可加载，夹指保持 home 的张开姿态。
    args.recorded_openings = None
    legacy = joints.build_rollout(args)
    assert legacy["canonical_state"].shape == (3, 7)
    np.testing.assert_allclose(legacy["qpos"][:, :7], np.tile(arm, (3, 1)))
    np.testing.assert_allclose(legacy["qpos"][:, 7:], 0.0)
    np.testing.assert_allclose(legacy["gripper_normalized"][:, 1], 1.0)


def test_eight_dim_rm75b_dataset_drives_fingers_without_independent_column(
    monkeypatch, tmp_path
):
    """新八维规范数据即使没有独立开度列，也能直接用第八维驱动 RM75B 双指。"""
    runtime = load_embodiment("rm75b")
    arm = runtime.home_q()[:7]
    openings = np.asarray([1.0, 0.5, 0.0], dtype=np.float32)
    states = np.column_stack([np.tile(arm, (3, 1)), openings]).astype(np.float32)
    actions = states.copy()
    monkeypatch.setattr(
        joints,
        "load_joint_episode",
        lambda args: (states, actions, 30.0),
    )
    args = SimpleNamespace(
        dataset_info={},
        external_layout=None,
        recorded_openings=None,
        robot="rm75b",
        source="observation.state",
        start_frame=0,
        stride=1,
        max_frames=None,
        approach_seconds=0.0,
        dataset_root=tmp_path,
        episode=0,
        revision="main",
        repo_id="local/test",
    )
    rollout = joints.build_rollout(args)
    assert rollout["canonical_state"].shape == (3, 8)
    np.testing.assert_allclose(rollout["gripper_normalized"][:, 1], openings, atol=1e-7)
    expected = np.asarray([0.0, 0.009067, 0.018134], dtype=np.float32)
    np.testing.assert_allclose(rollout["qpos"][:, 7], expected, atol=1e-7)
    np.testing.assert_allclose(rollout["qpos"][:, 8], expected, atol=1e-7)
    np.testing.assert_allclose(rollout["qpos"][:, :7], np.tile(arm, (3, 1)))


def test_legacy_seven_column_replay_rejects_mismatched_state_names(
    monkeypatch, tmp_path
):
    """七列数据的元数据列名与 RM75B 臂关节不一致时应拒绝回退并退出。"""
    import pytest

    runtime = load_embodiment("rm75b")
    states = np.tile(runtime.home_q()[:7], (2, 1)).astype(np.float32)
    monkeypatch.setattr(
        joints,
        "load_joint_episode",
        lambda args: (states, states.copy(), 30.0),
    )
    args = SimpleNamespace(
        dataset_info={
            "features": {
                "observation.state": {
                    "names": [f"other{i}.pos" for i in range(1, 8)],
                }
            }
        },
        external_layout=None,
        recorded_openings=None,
        robot="rm75b",
        source="observation.state",
        start_frame=0,
        stride=1,
        max_frames=None,
        approach_seconds=0.0,
        dataset_root=tmp_path,
        episode=0,
        revision="main",
        repo_id="local/test",
    )
    with pytest.raises(SystemExit, match="Expected 8 joint columns"):
        joints.build_rollout(args)
