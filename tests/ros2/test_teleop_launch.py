"""验证遥操启动将当前 ROS 安装环境中的默认配置交给设备驱动。"""

import runpy
from pathlib import Path

import pytest


def test_teleop_launch_forwards_installed_device_configs(tmp_path, monkeypatch):
    """省略机械臂与夹爪配置时，组合启动收到两份已安装配置的绝对路径。"""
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
