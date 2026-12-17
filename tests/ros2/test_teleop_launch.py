"""验证遥操启动将当前 ROS 安装环境中的默认配置交给设备驱动。"""

import runpy
from pathlib import Path

import pytest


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
    camera_config = tmp_path / "camera.yaml"
    for path in (teleop_config, arm_config, gripper_config, camera_config):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(packages, "get_package_share_path", shares.__getitem__)

    launch_file = Path(__file__).resolve().parents[2] / "ros2/src/umi_teleop/launch/rm75b.launch.py"
    launch_module = runpy.run_path(str(launch_file))
    context = LaunchContext()
    context.launch_configurations["camera_config"] = str(camera_config)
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
        "camera_config": str(camera_config),
        "enable_usb_camera": "true",
    }


def test_shipped_translation_scale() -> None:
    """随附启动配置将三轴相对位移放大到 1.5 倍。"""
    import yaml

    config = Path(__file__).resolve().parents[2] / "ros2/src/umi_teleop/config/teleop.yaml"
    assert yaml.safe_load(config.read_text())["umi_teleop"]["ros__parameters"]["translation_scale"] == 1.5


def test_workspace_camera_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """固定视角可关闭，默认设备和自定义宽高传给独立且可自动重启的节点。"""
    import yaml

    actions = pytest.importorskip("launch_ros.actions")
    root = Path(__file__).resolve().parents[2] / "ros2/src/umi_teleop"
    monkeypatch.setattr(actions, "Node", lambda **kwargs: kwargs)
    camera = runpy.run_path(str(root / "launch/rm75b.launch.py"))["_workspace_camera"]
    node = camera(root / "config/teleop.yaml")
    assert node["namespace"] == "/workspace_camera"
    assert node["respawn"] and node["respawn_delay"] == 5.0 and "on_exit" not in node
    assert node["parameters"] == [{
        "video_device": "/dev/v4l/by-path/platform-3610000.usb-usb-0:1.4.4:1.0-video-index0",
        "width": 1920, "height": 1080, "fps": 30,
        "frame_id": "workspace_camera_optical_frame", "publish_reliability": "reliable",
    }]
    config = tmp_path / "teleop.yaml"
    for params in ({}, {"workspace_camera_device": ""}, {"workspace_camera_device": "  "}):
        config.write_text(yaml.safe_dump({"umi_teleop": {"ros__parameters": params}}))
        assert camera(config) is None
    device = "/dev/v4l/by-path/platform-test:1.0-video-index0"
    params = {"workspace_camera_device": device, "workspace_camera_width": 1280,
              "workspace_camera_height": 720}
    config.write_text(yaml.safe_dump({"umi_teleop": {"ros__parameters": params}}))
    options = camera(config)["parameters"][0]
    assert (options["video_device"], options["width"], options["height"]) == (device, 1280, 720)


@pytest.mark.parametrize("device", [
    "/dev/video0", "/dev/v4l/by-id/test-video-index0", "/dev/v4l/by-path/test-video-index1",
    "/dev/v4l/by-path/-video-index0", "/dev/v4l/by-path/sub/test-video-index0", 123,
])
def test_workspace_camera_rejects_invalid_device(tmp_path: Path, device: str | int) -> None:
    """启动前拒绝驱动无法接受的路径，避免无效配置导致反复重启。"""
    import yaml

    pytest.importorskip("launch_ros.actions")
    root = Path(__file__).resolve().parents[2] / "ros2/src/umi_teleop"
    camera = runpy.run_path(str(root / "launch/rm75b.launch.py"))["_workspace_camera"]
    config = tmp_path / "teleop.yaml"
    params = {"workspace_camera_device": device}
    config.write_text(yaml.safe_dump({"umi_teleop": {"ros__parameters": params}}))
    with pytest.raises(ValueError, match="workspace_camera_device.*by-path"):
        camera(config)
