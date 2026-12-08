"""验证真实 LeRobot 写入读取与 RM75B 七轴回放的完整数据边界。"""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handumi.calibration.control_tcp import ControllerTcpCalibration
from handumi.calibration.umi import pose7
from handumi.cameras.base import CameraSample
from handumi.dataset.reader import load_raw_episode
from handumi.grippers.base import GripperObservation
from handumi.scripts.umi_capture import assemble_frame, features, metadata
from handumi.tracking.base import ControllerPairSample
from handumi.tracking.vive import ViveTrackingProvider


def snapshot():
    """生成完全合成的标定快照，测试不使用私人安装参数。"""
    value = {
        "schema": "umi_calibration_v1",
        "camera_device": 0,
        "resolution": [64, 48],
        "fps": 30,
        "fourcc": "MJPG",
        "intrinsics": [50, 50, 32, 24],
        "distortion": [0] * 4,
        "tracker_camera": np.eye(4).tolist(),
        "tracker_tcp": np.eye(4).tolist(),
        "gripper": {
            "min_marker_dist_mm": 40,
            "max_marker_dist_mm": 120,
            "marker_size_mm": 16,
            "dictionary_name": "DICT_4X4_50",
            "left_finger_tag_id": 0,
            "right_finger_tag_id": 1,
        },
        "time": {
            "offset_s": 0,
            "timestamp_source": "eof",
        },
    }
    return value


@pytest.fixture
def capture(tmp_path, table_setup, request):
    """写入可被项目真实 reader 打开的 32 帧原始数据集。"""
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    profile, _, session, _ = table_setup
    provider = ViveTrackingProvider("synthetic", ControllerTcpCalibration(
        np.array([0, 0, 0, 0, 0, 0, 1]), pose7(profile["tracker_tcp"]),
    ))
    provider.set_workspace_from_device_pose(pose7(session["table_from_device"]))
    root = tmp_path / "capture"
    dataset = LeRobotDataset.create(
        repo_id="local/umi-test",
        root=root,
        fps=30,
        robot_type="handumi_raw",
        features=features(profile),
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
        image_writer_threads=0,
        streaming_encoding=True,
        encoder_queue_maxsize=30,
    )
    from handumi.scripts._record_encoding import (
        _install_strict_streaming_encoder,
        _prepare_streaming_episode,
    )

    _install_strict_streaming_encoder(dataset, verify_video_frames=True)
    from handumi.dataset.lerobot_compat import preserve_dataset_info

    preserve_dataset_info(dataset, {"handumi": metadata(profile, session)})
    start_variant = getattr(request, "param", 0)
    for i in range(32):
        stamp = 1_000_000_000 + round(i * 1e9 / 30)
        anchor = np.r_[
            start_variant * 0.015 + i * 0.0001,
            0.0,
            0.0,
            Rotation.from_rotvec([0, 0, start_variant * 0.12 + i * 0.0002]).as_quat(),
        ]
        tracking = replace(
            ControllerPairSample.empty("vive"),
            right_tracked=True,
            right_device_tracked=True,
            right_pose_valid=True,
            connected=True,
            streaming=True,
            clock_synced=True,
            right_controller_pose=anchor.astype(np.float32),
            right_device_controller_pose=anchor.astype(np.float32),
            pc_monotonic_ns=stamp,
            aligned_time_ns=stamp,
            sequence=i + 1,
        )
        tracking = provider._in_workspace(tracking)
        image = CameraSample(np.full((48, 64, 3), i, dtype=np.uint8), stamp, i + 1)
        gripper = GripperObservation(i / 31, True, stamp, i + 1)
        dataset.add_frame(
            assemble_frame(image, tracking, gripper, stamp, stamp + 150_000_000, "test")
        )
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(_prepare_streaming_episode, dataset, 32).result(timeout=60)
        executor.submit(dataset.save_episode).result(timeout=60)
    dataset.finalize()
    return root


def test_record_reader_quality_roundtrip(capture, table_setup):
    """源时间、夹爪开度和未知净宽经实际存储后保持语义。"""
    from handumi.dataset.quality import validate_episode

    episode = load_raw_episode(repo_id="local/umi-test", root=capture, episode=0)
    assert episode.states.shape == (32, 16)
    assert np.all(episode.states[:, 14:] == 0)
    from handumi.robots.utils import pose7_to_mat

    profile, _, _, _ = table_setup
    tcp = episode.signals["observation.tracking.right_tcp_pose"]
    assert tcp.shape == (32, 7)
    for state, saved_tcp in zip(episode.states, tcp, strict=True):
        np.testing.assert_allclose(
            pose7_to_mat(saved_tcp),
            pose7_to_mat(state[7:14]) @ profile["tracker_tcp"],
            atol=1e-6,
        )
    np.testing.assert_allclose(
        episode.signals["observation.gripper.right.normalized"],
        np.linspace(0, 1, 32),
        atol=1e-6,
    )
    assert validate_episode(episode.states, fps=30, signals=episode.signals).accepted


@pytest.fixture
def no_collision_for_motion_tests(monkeypatch):
    """仅对既有运动学及转换测试隔离 home 的保守碰撞包络。"""
    from handumi.scripts.replay import replay_in_sim as replay

    original = replay.load_embodiment

    def load_for_test(name, **kwargs):
        """禁用该测试运行时的碰撞代价与验收。"""
        runtime = original(name, **kwargs)
        weights = replace(runtime.config.ik_weights, self_collision_weight=0.0)
        return replace(runtime, config=replace(runtime.config, ik_weights=weights))

    monkeypatch.setattr(replay, "load_embodiment", load_for_test)


def test_rm75_replay_and_conversion(capture, tmp_path, no_collision_for_motion_tests):
    """同一片段经 IK 转换后保持内部九维、规范八维（含归一化夹爪）并逐帧恢复双指。"""
    from handumi.dataset.canonical import (
        canonical_joint_layout,
        canonicalize_joint_trajectory,
    )
    from handumi.dataset.writer import EpisodeResult, write_dataset
    from handumi.robots.registry import load_embodiment
    from handumi.scripts.replay import replay_in_sim as replay
    from handumi.scripts.replay import replay_in_sim_joints as joints

    runtime = load_embodiment("rm75b")
    assert runtime.active_sides == ("right",)
    assert len(runtime.joint_names) == 9
    urdf = runtime.load_urdf(load_meshes=True)
    assert {"gripper_link", "gripper_left_finger_link", "gripper_right_finger_link"} <= set(urdf.link_map)
    args = replay.build_parser().parse_args(
        [str(capture), "--robot", "rm75b", "--retarget-mode", "local-relative"]
    )
    args.repo_id, args.dataset_root = "local/umi-test", capture
    rollout = replay.solve_episode(args)
    assert rollout["qpos"].shape == (32, 9)
    np.testing.assert_allclose(
        rollout["gripper_normalized"][:, 1], np.linspace(0, 1, 32), atol=1e-6
    )
    canonical = canonicalize_joint_trajectory(
        rollout["qpos"],
        runtime=runtime,
        gripper_normalized=rollout["gripper_normalized"],
    )
    assert canonical.shape == (32, 8)
    np.testing.assert_allclose(
        canonical[:, 7], rollout["gripper_normalized"][:, 1], atol=1e-6
    )
    output = tmp_path / "converted"
    info = json.loads((capture / "meta/info.json").read_text())
    write_dataset(
        output_root=output,
        source_root=capture,
        source_info=info,
        episodes=[
            EpisodeResult(
                0,
                canonical[:-1],
                canonical[1:],
                "test",
                gripper_normalized=rollout["gripper_normalized"][:-1],
                action_gripper_normalized=rollout["gripper_normalized"][1:],
            )
        ],
        robot_type="rm75b",
        joint_names=canonical_joint_layout(runtime).names,
        fps=30,
        handumi_metadata={
            "state_layout": "yaml_arm_joints_plus_logical_gripper_normalized",
            "target_robot": {"name": "rm75b"},
        },
    )
    joint_args = joints.build_parser().parse_args([str(output), "--robot", "rm75b"])
    joint_args.repo_id, joint_args.dataset_root = "local/converted", output
    joint_args.dataset_info = json.loads((output / "meta/info.json").read_text())
    joint_args.external_layout = None
    result = joints.build_rollout(joint_args)
    np.testing.assert_allclose(
        result["gripper_normalized"][:, 1], rollout["gripper_normalized"][:-1, 1],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        result["qpos"][:, 7:], rollout["qpos"][:-1, 7:], atol=1e-6
    )

    # action[t] 是 t+1 的命令，验证独立开度列不会串到前一帧。
    joint_args.source = "action"
    action_result = joints.build_rollout(joint_args)
    np.testing.assert_allclose(
        action_result["gripper_normalized"][:, 1],
        rollout["gripper_normalized"][1:, 1],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        action_result["qpos"][:, 7:], rollout["qpos"][1:, 7:], atol=1e-6
    )


@pytest.fixture
def conversion_calibrations(tmp_path, table_setup):
    """用已知可达的非 HOME 姿态构造固定桌面和机器人 TCP 标定。"""
    from handumi.robots.registry import load_embodiment
    from handumi.robots.utils import pose7_to_mat

    runtime = load_embodiment("rm75b")
    joints = runtime.config.home_q.copy()
    joints[0] += 0.22
    joints[3] -= 0.20
    _, flange = runtime.solver_cls().fk_pose7(joints)
    flange_from_tcp = np.eye(4)
    flange_from_tcp[:3, :3] = Rotation.from_euler("x", 15, degrees=True).as_matrix()
    flange_from_tcp[:3, 3] = [0.01, 0.02, 0.12]
    profile, _, session, _ = table_setup
    first_table_tcp = np.asarray(session["table_from_device"]) @ np.asarray(profile["tracker_tcp"])
    robot_from_table = pose7(pose7_to_mat(flange) @ flange_from_tcp @ np.linalg.inv(first_table_tcp))
    rig = tmp_path / "rig.yaml"
    rig.write_text("deployment: {lab: fixture, table_calibrations: {rm75b: table.yaml}}\n")
    (tmp_path / "table.yaml").write_text(
        "kind: handumi_robot_table_calibration\nrobot: rm75b\nscope: physical\n"
        f"calibration: {{robot_from_table: {{position: {robot_from_table[:3].tolist()}, "
        f"quaternion: {robot_from_table[3:].tolist()}}}}}\n"
    )
    tool = tmp_path / "tool.yaml"
    tool.write_text("T_end_tcp: " + json.dumps(flange_from_tcp.tolist()))
    return rig, tool


@pytest.mark.parametrize("capture", [0, 1], indirect=True)
def test_convert_command_uses_source_tool_calibration(
    capture, tmp_path, monkeypatch, no_collision_for_motion_tests, conversion_calibrations,
):
    """两种录制起点经转换及预览后均保持桌面 TCP，并保留逐帧夹爪开度。"""
    import pandas as pd

    from handumi.robots.registry import load_embodiment
    from handumi.robots.utils import pose7_to_mat
    from handumi.scripts import cli
    from handumi.scripts.replay import replay_in_sim as replay

    observed = []
    apply_tcp = replay.apply_tcp_calibration_to_states

    def track_tcp_application(states, calibration, source):
        """捕获转换进入机器人求解前应用的 TCP 位姿。"""
        result = apply_tcp(states, calibration, source)
        observed.append(result[0].copy())
        return result

    monkeypatch.setattr(replay, "apply_tcp_calibration_to_states", track_tcp_application)
    rig, tool = conversion_calibrations
    output = tmp_path / "converted-command"
    assert not (capture / "meta/handumi_screening_rm75b.json").exists()
    cli.main(
        [
            "convert", str(capture), "--robot", "rm75b", "--output", str(output),
            "--no-solve-cache", "--jobs", "1",
            "--rig-config", str(rig), "--robot-tcp-calibration", str(tool),
        ]
    )

    recorded = load_raw_episode(repo_id="local/umi-test", root=capture, episode=0)
    assert len(observed) == 1
    np.testing.assert_allclose(
        observed[0][:, 7:14], recorded.signals["observation.tracking.right_tcp_pose"],
        atol=1e-6,
    )

    converted_info = json.loads((output / "meta/info.json").read_text())
    calibration = converted_info["handumi"]["controller_tcp_calibration"]
    assert converted_info["handumi"]["start_reference"] == "absolute"
    assert calibration["source_tool"] == "handumi"
    assert calibration["tracking_device"] == "vive"
    assert calibration["applied_to_state"] is True
    rows = pd.read_parquet(output / "data/chunk-000/file-000.parquet")
    runtime = load_embodiment("rm75b")
    obs_states = np.stack(rows["observation.state"].to_numpy())
    act_states = np.stack(rows["action"].to_numpy())
    assert obs_states.shape[1] == 8
    assert act_states.shape[1] == 8
    joints = runtime.config.home_q.copy()
    joints[:7] = obs_states[0, :7]
    _, flange = runtime.solver_cls().fk_pose7(joints)
    metadata = converted_info["handumi"]
    assert metadata["state_layout"] == "yaml_arm_joints_plus_logical_gripper_normalized"
    assert metadata["gripper_representation"]["type"] == "normalized_opening"
    table_from_robot = np.linalg.inv(
        pose7_to_mat(metadata["deployment_calibration"]["robot_from_table_pose7"])
    )
    flange_from_tcp = np.asarray(metadata["robot_tcp_calibration"]["arms"]["right"]["ee_to_tcp"])
    first_tcp = table_from_robot @ pose7_to_mat(flange) @ flange_from_tcp
    recorded_tcp = pose7_to_mat(recorded.signals["observation.tracking.right_tcp_pose"])
    assert np.linalg.norm(first_tcp[:3, 3] - recorded_tcp[0, :3, 3]) <= 0.005
    assert Rotation.from_matrix(first_tcp[:3, :3].T @ recorded_tcp[0, :3, :3]).magnitude() <= np.deg2rad(5)
    np.testing.assert_allclose(obs_states[:, 7], np.linspace(0, 1, 32)[:-1], atol=1e-6)
    np.testing.assert_allclose(act_states[:, 7], np.linspace(0, 1, 32)[1:], atol=1e-6)
    np.testing.assert_allclose(
        rows["observation.gripper.right.normalized"],
        np.linspace(0, 1, 32)[:-1],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        rows["action.gripper.right.normalized"],
        np.linspace(0, 1, 32)[1:],
        atol=1e-6,
    )

    preview = tmp_path / "preview.npz"
    cli.main([
        "replay", str(capture), "--robot", "rm75b", "--headless", "--no-cache",
        "--start-frame", "1", "--max-frames", "1", "--output", str(preview),
        "--rig-config", str(rig), "--robot-tcp-calibration", str(tool),
    ])
    with np.load(preview) as rollout:
        assert rollout["start_reference"].item() == "absolute"
        assert rollout["frame_indices"].tolist() == [1]
        np.testing.assert_allclose(
            table_from_robot @ pose7_to_mat(rollout["target_right_pose7_robot_world"][0]),
            recorded_tcp[1],
            atol=1e-6,
        )
        assert rollout["right_pos_error_m"].item() <= 0.005
        assert rollout["right_rot_error_deg"].item() <= 5.0


@pytest.mark.parametrize(
    ("identity_key", "identity"),
    [("source_tool", "handumi"), ("source_robot", "piper")],
)
def test_convert_resolves_bound_tool_and_robot_calibrations(identity_key, identity):
    """工具或机器人身份均能保留记录的 TCP 外参及追踪设备。"""
    from handumi.scripts import conversion

    profile = snapshot()
    profile["tracker_tcp"][0][3] = 0.125
    source_info = {"handumi": metadata(profile)}
    source_calibration = source_info["handumi"]["controller_tcp_calibration"]
    source_calibration.pop("source_tool")
    source_calibration[identity_key] = identity
    args = conversion.build_parser().parse_args(["input", "--robot", "rm75b"])

    selection = conversion._resolve_conversion_tcp_calibration(args, source_info)

    assert f"{identity}/vive" in selection.source
    assert selection.metadata[identity_key] == identity
    assert selection.metadata["applied_to_state"] is True
    assert source_calibration["applied_to_state"] is False
    assert args.controller_device == "vive"
    np.testing.assert_allclose(selection.calibration.right[:3], [0.125, 0, 0])


def test_table_record_preserves_raw_transform_and_auto_mode(capture):
    """真实存储保留设备原始位姿及桌面变换，自动回放识别桌面语义。"""
    import pandas as pd

    from handumi.robots.utils import pose7_to_mat
    from handumi.scripts.replay import replay_in_sim as replay

    info = json.loads((capture / "meta/info.json").read_text())
    assert info["handumi"]["tracking_workspace"] == "table"
    assert info["handumi"]["controller_tcp_calibration"]["applied_to_state"] is False
    rows = pd.read_parquet(capture / "data/chunk-000/file-000.parquet")
    first = rows.iloc[0]
    raw = first["observation.tracking.right_device_controller_pose"]
    workspace = first["observation.tracking.workspace_from_device_pose"]
    state = first["observation.state"]
    np.testing.assert_allclose(raw, [0, 0, 0, 0, 0, 0, 1])
    np.testing.assert_allclose(pose7_to_mat(state[7:14]), pose7_to_mat(workspace) @ pose7_to_mat(raw), atol=1e-6)
    args = replay.build_parser().parse_args([str(capture), "--robot", "rm75b"])
    assert replay._resolved_retarget_mode(args, info) == "absolute-table"
    args.retarget_mode = "local-relative"
    assert replay._resolved_retarget_mode(args, info) == "local-relative"


def test_legacy_vive_dataset_without_tcp_column_reads_and_converts(
    capture, tmp_path, no_collision_for_motion_tests, conversion_calibrations,
):
    """旧 Vive 格式缺少 TCP 列及声明时仍可读取并经真实转换入口处理。"""
    import shutil

    import pandas as pd

    from handumi.scripts import cli

    legacy = tmp_path / "legacy"
    shutil.copytree(capture, legacy)
    feature = "observation.tracking.right_tcp_pose"
    info_path = legacy / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"].pop(feature)
    info["handumi"].pop("tcp_pose")
    info_path.write_text(json.dumps(info))
    parquet = legacy / "data/chunk-000/file-000.parquet"
    rows = pd.read_parquet(parquet).drop(columns=[feature])
    rows.to_parquet(parquet, index=False)
    episode = load_raw_episode(repo_id="local/legacy", root=legacy, episode=0)
    assert episode.states.shape == (32, 16)
    assert feature not in episode.signals
    output = tmp_path / "legacy-converted"
    rig, tool = conversion_calibrations
    obsolete = legacy / "meta/handumi_screening_rm75b.json"
    obsolete.write_text("invalid historical report", encoding="utf-8")
    cli.main([
        "convert", str(legacy), "--robot", "rm75b", "--output", str(output),
        "--no-solve-cache", "--jobs", "1",
        "--rig-config", str(rig), "--robot-tcp-calibration", str(tool),
    ])
    assert (output / "data/chunk-000/file-000.parquet").is_file()
    assert obsolete.read_text(encoding="utf-8") == "invalid historical report"


def test_convert_reports_recording_quality_failure(capture, tmp_path, conversion_calibrations):
    """录制质量不合格时保存失败报告，且不写入关节数据。"""
    from handumi.scripts import cli

    rig, tool = conversion_calibrations
    output = tmp_path / "rejected-conversion"
    quality = tmp_path / "quality.yaml"
    quality.write_text("min_duration_s: 10\n", encoding="utf-8")
    with pytest.raises(SystemExit) as failure:
        cli.main([
            "convert", str(capture), "--output", str(output),
            "--rig-config", str(rig), "--robot-tcp-calibration", str(tool),
            "--quality-config", str(quality), "--no-solve-cache", "--jobs", "1",
        ])
    assert failure.value.code == 1
    report = json.loads((output / "meta/conversion_report.json").read_text())
    assert report["summary"] == {"total": 1, "succeeded": 0, "failed": 1}
    assert report["episodes"][0]["stage"] == "quality"
    assert "episode_too_short" in report["episodes"][0]["reason"]
    assert not (output / "meta/info.json").exists()


def test_real_new_dataset_passes_resume_contract(capture, table_setup):
    """真实写入的数据集特征和元数据可通过新版续录预检。"""
    from handumi.scripts.umi_capture import validate_resume_target

    profile, _, session, _ = table_setup
    saved = validate_resume_target(capture, metadata(profile, session))
    assert saved["tcp_pose"]["frame"] == "table"


def test_real_resume_appends_tcp_episode(capture, table_setup):
    """实际续录新数据集并读取新增片段，验证 TCP 字段和 LeRobot 兼容。"""
    from types import SimpleNamespace

    from handumi.robots.utils import pose7_to_mat
    from handumi.scripts.umi_capture import (
        _open_recording_dataset,
        validate_resume_target,
    )

    profile, _, session, _ = table_setup
    validate_resume_target(capture, metadata(profile, session))
    provider = ViveTrackingProvider("synthetic", ControllerTcpCalibration(
        np.array([0, 0, 0, 0, 0, 0, 1]), pose7(profile["tracker_tcp"]),
    ))
    provider.set_workspace_from_device_pose(pose7(session["table_from_device"]))
    info_path = capture / "meta" / "info.json"
    original_info = json.loads(info_path.read_text())
    original_info["vendor_extra"] = {"retain": ["自定义", 42]}
    info_path.write_text(json.dumps(original_info))
    args = SimpleNamespace(resume=True, repo_id="local/umi-test", output_dir=capture, encoder="cpu", fps=30)
    dataset = _open_recording_dataset(args, profile, original_info["handumi"])
    for i in range(2):
        stamp = 2_000_000_000 + i * 33_333_333
        raw_pose = np.array([0.2 + i * 0.01, 0, 0, 0, 0, 0, 1], np.float32)
        tracking = replace(
            ControllerPairSample.empty("vive"), right_tracked=True,
            right_device_tracked=True, right_pose_valid=True, connected=True,
            streaming=True, clock_synced=True, right_controller_pose=raw_pose,
            right_device_controller_pose=raw_pose, pc_monotonic_ns=stamp,
            aligned_time_ns=stamp, sequence=i + 1,
        )
        tracking = provider._in_workspace(tracking)
        image = CameraSample(np.full((48, 64, 3), i, np.uint8), stamp, i + 1)
        gripper = GripperObservation(0.5, True, stamp, i + 1)
        dataset.add_frame(assemble_frame(image, tracking, gripper, stamp, stamp, "resume"))
    from handumi.scripts._record_encoding import _prepare_streaming_episode

    _prepare_streaming_episode(dataset, 2)
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(dataset.save_episode).result(timeout=60)
    intermediate = json.loads(info_path.read_text())
    assert intermediate["handumi"] == original_info["handumi"]
    assert intermediate["vendor_extra"] == original_info["vendor_extra"]
    assert intermediate["total_episodes"] == 2
    assert intermediate["total_frames"] == 34
    dataset.finalize()
    final = json.loads(info_path.read_text())
    assert final["handumi"] == original_info["handumi"]
    assert final["vendor_extra"] == original_info["vendor_extra"]
    assert (final["total_episodes"], final["total_frames"]) == (2, 34)
    episode = load_raw_episode(repo_id="local/umi-test", root=capture, episode=1)
    assert episode.states.shape == (2, 16)
    for state, tcp in zip(
        episode.states, episode.signals["observation.tracking.right_tcp_pose"], strict=True,
    ):
        np.testing.assert_allclose(
            pose7_to_mat(tcp), pose7_to_mat(state[7:14]) @ profile["tracker_tcp"],
            atol=1e-6,
        )


def test_real_streaming_new_cancel_and_rerecord(tmp_path, table_setup):
    """生产入口新建后取消片段，再后台保存并核对视频和行数。"""
    from types import SimpleNamespace

    import av

    from handumi.scripts.umi_capture import (
        _open_recording_dataset,
        _save_streaming_episode,
    )

    profile, _, session, _ = table_setup
    root = tmp_path / "new-stream"
    args = SimpleNamespace(resume=False, repo_id="local/umi-test", output_dir=root, encoder="cpu", fps=30)
    dataset = _open_recording_dataset(args, profile, metadata(profile, session))
    provider = ViveTrackingProvider("synthetic", ControllerTcpCalibration(
        np.array([0, 0, 0, 0, 0, 0, 1]), pose7(profile["tracker_tcp"]),
    ))
    provider.set_workspace_from_device_pose(pose7(session["table_from_device"]))

    def add(index):
        """添加一组可解码的 64×48 同步观测。"""
        stamp = 1_000_000_000 + index * 33_333_333
        raw_pose = np.array([index * 0.001, 0, 0, 0, 0, 0, 1], np.float32)
        tracking = replace(
            ControllerPairSample.empty("vive"), right_tracked=True,
            right_device_tracked=True, right_pose_valid=True, connected=True,
            streaming=True, clock_synced=True, right_controller_pose=raw_pose,
            right_device_controller_pose=raw_pose, pc_monotonic_ns=stamp,
            aligned_time_ns=stamp, sequence=index + 1,
        )
        tracking = provider._in_workspace(tracking)
        image = CameraSample(np.full((48, 64, 3), index, np.uint8), stamp, index + 1)
        gripper = GripperObservation(0.5, True, stamp, index + 1)
        dataset.add_frame(assemble_frame(image, tracking, gripper, stamp, stamp, "test"))

    for index in range(3):
        add(index)
    encoder = dataset.writer._streaming_encoder._encoder
    temporary_dirs = [encoder._episode_dir]
    assert temporary_dirs and all(path.is_dir() for path in temporary_dirs)
    dataset.clear_episode_buffer()
    assert all(not path.exists() for path in temporary_dirs)
    assert dataset.meta.total_episodes == 0 and dataset.meta.total_frames == 0

    for index in range(12):
        add(index)
    with ThreadPoolExecutor(max_workers=1) as executor:
        durations = executor.submit(_save_streaming_episode, dataset, 12).result(timeout=60)
    assert durations["encode_finish_s"] >= 0 and durations["commit_s"] >= 0
    dataset.finalize()
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_episodes"] == 1 and info["total_frames"] == 12
    episode = load_raw_episode(repo_id="local/umi-test", root=root, episode=0)
    assert episode.states.shape == (12, 16)
    videos = list((root / "videos").rglob("*.mp4"))
    assert len(videos) == 1
    with av.open(str(videos[0])) as container:
        assert sum(1 for _ in container.decode(video=0)) == 12
    assert not list(root.glob("tmp*/*_streaming.mp4"))


def test_rm75_default_replay_certifies_home_and_checks_motion(capture, monkeypatch):
    """真实 home 精细复核通过，后续不安全运动仍必须拒绝。"""
    from handumi.robots.self_collision import CollisionChecker, CollisionResult
    from handumi.scripts.replay import replay_in_sim as replay

    checked_home = []
    original = CollisionChecker.check_pose

    def observe_pose(self, q):
        """保留真实 home 检查并记录通过结果。"""
        result = original(self, q)
        if not checked_home:
            checked_home.append(result.safe)
        return result

    monkeypatch.setattr(CollisionChecker, "check_pose", observe_pose)
    monkeypatch.setattr(CollisionChecker, "check_segment", lambda self, a, b:
                        CollisionResult(False, .009, ("Link2", "gripper_link"), "test motion"))
    args = replay.build_parser().parse_args(
        [str(capture), "--robot", "rm75b", "--retarget-mode", "local-relative",
         "--max-frames", "2", "--approach-seconds", "0"]
    )
    args.repo_id, args.dataset_root = "local/umi-test", capture
    with pytest.raises(SystemExit, match="interpolated motion.*Link2/gripper_link"):
        replay.solve_episode(args)
    assert checked_home == [True]
