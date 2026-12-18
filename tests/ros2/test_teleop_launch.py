"""验证独立遥操与联合录制的参数边界和相机启动行为。"""

import runpy
from pathlib import Path

import pytest
import yaml

SRC = Path(__file__).resolve().parents[2] / "ros2/src"
RECORD = SRC / "umi_record/launch/rm75b.launch.py"
WRIST = "/dev/v4l/by-path/wrist-video-index0"
WORKSPACE = "/dev/v4l/by-path/workspace-video-index0"


@pytest.mark.parametrize("mode", ["default", "local", "explicit"])
def test_teleop_launch_forwards_installed_device_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """验证夹爪参数路径按显式指定、本机配置、随附默认配置的顺序传给驱动。"""
    packages = pytest.importorskip("ament_index_python.packages")
    pytest.importorskip("launch_ros.actions", reason="需要 ROS 2 Humble 的系统 Python 环境")
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription

    shares = {
        name: tmp_path / name
        for name in ("umi_teleop", "rm_driver", "unitree_gripper", "robot_control_bringup")
    }
    teleop_config = shares["umi_teleop"] / "config/teleop.yaml"
    arm_config = shares["rm_driver"] / "config/rm_75_config.yaml"
    gripper_config = shares["unitree_gripper"] / "config/gripper.yaml"
    for path in (teleop_config, arm_config, gripper_config):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(packages, "get_package_share_path", shares.__getitem__)

    launch_file = SRC / "umi_teleop/launch/rm75b.launch.py"
    launch_module = runpy.run_path(str(launch_file))
    context = LaunchContext()
    if mode != "default":
        gripper_config = gripper_config.with_name("gripper.local.yaml")
        gripper_config.touch()
    if mode == "explicit":
        gripper_config = tmp_path / "custom.yaml"
        gripper_config.touch()
        context.launch_configurations["gripper_config_file"] = str(gripper_config)
    description = launch_module["generate_launch_description"]()
    for entity in description.entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.visit(context)

    actions = launch_module["_launch_nodes"](context)
    bringup = next(action for action in actions if isinstance(action, IncludeLaunchDescription))
    assert dict(bringup.launch_arguments) == {
        "arm_config": str(arm_config),
        "gripper_config_file": str(gripper_config),
        "enable_usb_camera": "false",
    }


def test_shipped_configs() -> None:
    """遥操保留平移倍率，录制模板包含同步默认值且无现场相机路径。"""
    control = yaml.safe_load((SRC / "umi_teleop/config/teleop.yaml").read_text())["umi_teleop"]["ros__parameters"]
    assert control["translation_scale"] == 1.5
    assert not any(key.startswith(("end_camera_", "workspace_camera_")) for key in control)
    params = yaml.safe_load((SRC / "umi_record/config/record.yaml").read_text())["umi_record"]["ros__parameters"]
    assert params["end_camera_device"] == params["workspace_camera_device"] == ""
    assert params["end_camera_intrinsics"] == params["end_camera_hand_eye"] == ""
    assert (params["sync_skew_ms"], params["camera_gap_ms"], params["source_timeout_ms"]) == (40, 50, 150)


def test_record_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """联合入口沿用遥操启动参数，腕相机退出关闭启动，固定视角可关闭或独立重启。"""
    actions = pytest.importorskip("launch_ros.actions")
    from launch import LaunchContext
    from launch.actions import Shutdown

    monkeypatch.setattr("ament_index_python.packages.get_package_share_path", lambda name: SRC / name)
    monkeypatch.setattr(actions, "Node", lambda **kwargs: kwargs)
    module = runpy.run_path(str(RECORD))
    description = module["generate_launch_description"]()
    assert {item.name for item in description.get_launch_arguments()} == {
        "teleop_config", "arm_config", "gripper_config_file", "record_config",
    }
    config = tmp_path / "record.yaml"
    context = LaunchContext()
    context.launch_configurations["record_config"] = str(config)
    params = {"end_camera_device": WRIST}
    for extra in ({}, {"workspace_camera_device": ""}, {"workspace_camera_device": "  "}):
        config.write_text(yaml.safe_dump({"umi_record": {"ros__parameters": {**params, **extra}}}))
        wrist, = module["_launch_cameras"](context)
        assert wrist["namespace"] == "/usb_camera" and isinstance(wrist["on_exit"], Shutdown)
        assert wrist["parameters"] == [{
            "video_device": WRIST, "width": 1920, "height": 1080, "fps": 30,
            "frame_id": "usb_camera_optical_frame", "publish_reliability": "reliable",
        }]
    params.update(workspace_camera_device=WORKSPACE, workspace_camera_width=1280, workspace_camera_height=720)
    config.write_text(yaml.safe_dump({"umi_record": {"ros__parameters": params}}))
    wrist, node = module["_launch_cameras"](context)
    assert node["namespace"] == "/workspace_camera"
    assert node["respawn"] and node["respawn_delay"] == 5.0 and "on_exit" not in node
    assert node["parameters"] == [{
        "video_device": WORKSPACE, "width": 1280, "height": 720, "fps": 30,
        "frame_id": "workspace_camera_optical_frame", "publish_reliability": "reliable",
    }]


@pytest.mark.parametrize(("key", "value", "error"), [
    ("workspace_camera_device", device, "workspace_camera_device.*by-path") for device in (
        "/dev/video0", "/dev/v4l/by-id/test-video-index0", "/dev/v4l/by-path/test-video-index1",
        "/dev/v4l/by-path/-video-index0", "/dev/v4l/by-path/sub/test-video-index0", 123,
    )
] + [
    ("workspace_camera_device", WRIST, "设备重复"),
    ("end_camera_device", "", "end_camera_device"),
    ("end_camera_width", True, "end_camera_width"),
    ("workspace_camera_height", 0, "workspace_camera_height"),
    ("workspace_camera_fps", 25, "workspace_camera_fps"),
    ("end_camera_fps", 30.0, "end_camera_fps"),
])
def test_record_rejects_invalid_camera(tmp_path: Path, key: str, value: object, error: str) -> None:
    """启动前拒绝无效设备、重复路径、不支持的帧率或分辨率。"""
    pytest.importorskip("launch_ros.actions")
    cameras = runpy.run_path(str(RECORD))["_camera_nodes"]
    config = tmp_path / "record.yaml"
    params = {"end_camera_device": WRIST, "workspace_camera_device": WORKSPACE, key: value}
    config.write_text(yaml.safe_dump({"umi_record": {"ros__parameters": params}}))
    with pytest.raises(ValueError, match=error):
        cameras(config)
