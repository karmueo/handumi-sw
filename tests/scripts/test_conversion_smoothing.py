"""验证转换导出的局部平滑、验收与原轨迹回退。"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from handumi.robots import registry, self_collision
from handumi.scripts import conversion
from handumi.scripts.replay import replay_in_sim, replay_in_sim_joints
from handumi.scripts.replay.joint_smoothing import JOINT_SMOOTHING_VERSION


@pytest.mark.parametrize("reject", [None, "tcp", "collision", "limit"])
def test_convert_smooths_spike_only_when_candidate_passes(monkeypatch, tmp_path, reject):
    """转换减少相邻步长突变，超差、超限或碰撞候选保留原指令。"""
    count = 25
    qpos = np.zeros((count, 9), dtype=np.float32)
    qpos[:, 7:] = np.linspace(0, 0.018, count)[:, None]
    qpos[12, 3] = 0.08
    original = qpos.copy()
    pose = np.tile([0, 0, 0, 0, 0, 0, 1], (count, 1)).astype(np.float32)

    def fk(q):
        """在 TCP 回退用例中精确还原第 12 帧目标。"""
        actual = pose[0].copy()
        if reject == "tcp":
            actual[0] = q[3]
        return pose[0], actual

    targets = np.stack([fk(q)[1] for q in qpos])
    rollout = {
        "qpos": qpos, "fps": np.array([30.0]), "approach_qpos": qpos[:0],
        "retarget_mode": np.array(["absolute-tcp"]), "frame_indices": np.arange(count),
        "robot_tcp_calibration_json": np.array([json.dumps(
            {"arms": {"right": {"ee_to_tcp": np.eye(4).tolist()}}}
        )]),
        "target_right_pose7_robot_world": targets.copy(),
        "achieved_right_pose7_robot_world": targets.copy(),
        "base_placement_policy": np.array(["fixed"]),
        "base_placement_scope": np.array(["physical"]),
        "base_placement_verified": np.array([True]),
        "table_from_robot_pose7": pose[:1],
        "robot_from_table_pose7": pose[:1],
        "base_placement_diagnostics_json": np.array(["{}"]),
        "initial_solve_iterations": np.array([1]),
        "gripper_source": np.array(["test"]),
        "gripper_normalized": np.column_stack([np.zeros(count), np.linspace(0, 1, count)]).astype(np.float32),
        **{f"{side}_{key}": np.zeros(count) for side in ("left", "right")
           for key in ("pos_error_m", "rot_error_deg")},
    }

    def check_pose(q):
        """仅允许原轨迹使用的关节角，模拟新候选被碰撞检查拦截。"""
        safe = reject != "collision" or q[3] in (np.float32(0.08), 0.0)
        return SimpleNamespace(safe=safe, distance=0.002, links=("a", "b"))

    checker = SimpleNamespace(
        check_pose=check_pose, check_segment=lambda a, b: check_pose(b),
    )
    runtime = registry.load_embodiment("rm75b", collision_kind="gripper-box")
    upper = np.full(9, 1.0)
    lower = -upper
    if reject == "limit":
        # 原关节都合法，平滑在峰值两侧产生的负值会越界。
        lower[3] = 0.0
    fake_runtime = SimpleNamespace(
        config=SimpleNamespace(
            home_q=qpos[0],
            ik_weights=SimpleNamespace(collision_enabled=True, self_collision_margin=0.001, max_joint_delta=0.12),
            replay_max_joint_delta=0.2,
        ),
        robot=SimpleNamespace(joints=SimpleNamespace(lower_limits=lower, upper_limits=upper)),
        arm_joint_indices=lambda _: list(range(7)),
        solver_cls=lambda: SimpleNamespace(fk_pose7=fk, robot_collision=None),
        load_urdf=lambda: None,
    )
    monkeypatch.setattr(registry, "load_embodiment", lambda *_args, **_kwargs: fake_runtime)
    monkeypatch.setattr(self_collision, "GripperBoxCollisionChecker", lambda *_args: checker)
    monkeypatch.setattr(conversion, "load_embodiment", lambda *_args: runtime)
    monkeypatch.setattr(conversion, "_solve_with_replay_pipeline", lambda **_: rollout)
    args = SimpleNamespace(
        embodiment="rm75b", retarget_mode="absolute-tcp", debug=False, umi_v2=True,
        max_ik_position_error_m=0.005, max_ik_rotation_error_deg=5.0, ik_reports=[],
    )
    result = conversion.process_episode(
        args=args, states=original, episode_index=0, source_episode_index=2, task="test",
    )
    exported = np.concatenate([result.states, result.actions[-1:]])
    report = args.ik_reports[0]

    np.testing.assert_array_equal(qpos, original)
    np.testing.assert_array_equal(result.gripper_normalized, rollout["gripper_normalized"][:-1])
    np.testing.assert_array_equal(result.action_gripper_normalized, rollout["gripper_normalized"][1:])
    assert exported.shape == (count, 8)
    np.testing.assert_array_equal(exported[[0, -1], :7], original[[0, -1], :7])
    np.testing.assert_array_equal(exported[:, 7], rollout["gripper_normalized"][:, 1])
    assert report["output_state_sha256"] == hashlib.sha256(exported.tobytes()).hexdigest()
    if reject:
        np.testing.assert_array_equal(exported[:, :7], original[:, :7])
        assert report["joint_smoothing_rejected_frames"] == [12]
    else:
        assert np.max(abs(np.diff(exported[:, :7], n=2, axis=0))) < 0.08
        assert report["joint_smoothing_accepted_frames"] == [12]
        monkeypatch.setattr(
            replay_in_sim_joints, "resolve_dataset_selection",
            lambda *_args, **_kwargs: SimpleNamespace(repo_id="local/raw", root=tmp_path),
        )
        monkeypatch.setattr(replay_in_sim, "solve_episode", lambda _: rollout)
        replay_args = SimpleNamespace(robot="rm75b", revision="main", rig_config=None)
        meta = {"retarget_mode": "absolute-tcp"}
        assert replay_in_sim_joints._solve_source_episode(replay_args, meta, tmp_path, 2) is rollout
        meta["joint_smoothing"] = JOINT_SMOOTHING_VERSION
        verified = replay_in_sim_joints._solve_source_episode(replay_args, meta, tmp_path, 2)
        np.testing.assert_array_equal(verified["qpos"][:, :7], exported[:, :7])
        np.testing.assert_array_equal(verified["qpos"][:, 7:], original[:, 7:])
        assert report["qpos_sha256"] == hashlib.sha256(verified["qpos"].tobytes()).hexdigest()
