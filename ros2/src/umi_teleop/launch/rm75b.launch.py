"""启动现有 RM75B、Dex1-1、腕部相机组合及 UMI 遥操控制节点。"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _workspace_camera(config: Path) -> Node | None:
    """按遥操配置启动独立的固定相机，退出后仅重启本节点，不触发全局关闭。"""
    document = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    params = document.get("umi_teleop", {}).get("ros__parameters") or {}
    device = params.get("workspace_camera_device", "")
    if isinstance(device, str):
        device = device.strip()
        if not device:
            return None
    # 只校验驱动接受的路径格式，允许开机时设备尚未接入。
    if not isinstance(device, str) or not re.fullmatch(r"/dev/v4l/by-path/[^/]+-video-index0", device):
        raise ValueError(f"{config} 中 workspace_camera_device 须为 /dev/v4l/by-path/*-video-index0 或空字符串")
    return Node(
        package="usb_camera",
        executable="usb_camera_node",
        namespace="/workspace_camera",
        output="screen",
        respawn=True,
        respawn_delay=5.0,
        parameters=[{
            "video_device": device,
            "width": params.get("workspace_camera_width", 1920),
            "height": params.get("workspace_camera_height", 1080),
            "fps": 30,
            "frame_id": "workspace_camera_optical_frame",
            "publish_reliability": "reliable",
        }],
    )


def _launch_nodes(context):
    """校验配置路径并生成硬件节点，将设备配置转发给底层启动文件。"""
    config = {}
    for name in ("teleop_config", "camera_config", "arm_config", "gripper_config_file"):
        value = LaunchConfiguration(name).perform(context)
        path = Path(value)
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f"{name} 需要现有文件的绝对路径")
        config[name] = value

    bringup_config = {name: value for name, value in config.items() if name != "teleop_config"}
    bringup_config["enable_usb_camera"] = "true"
    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(get_package_share_path("robot_control_bringup") / "launch" / "rm75_dex1.launch.py")
        ),
        launch_arguments=bringup_config.items(),
    )
    teleop = Node(
        package="umi_teleop",
        executable="teleop",
        name="umi_teleop",
        output="screen",
        parameters=[config["teleop_config"]],
    )
    shutdown = RegisterEventHandler(
        OnProcessExit(
            target_action=teleop,
            on_exit=[EmitEvent(event=Shutdown(reason="UMI 遥操节点退出"))],
        )
    )
    actions = [shutdown, bringup, teleop]
    camera = _workspace_camera(Path(config["teleop_config"]))
    if camera is not None:
        actions.append(camera)
    return actions


def generate_launch_description() -> LaunchDescription:
    """声明设备参数路径，优先选用本机夹爪配置，显式启动参数可覆盖默认值。"""
    teleop_config = get_package_share_path("umi_teleop") / "config" / "teleop.yaml"
    arm_config = get_package_share_path("rm_driver") / "config" / "rm_75_config.yaml"
    gripper_dir = get_package_share_path("unitree_gripper") / "config"
    gripper_config = gripper_dir / "gripper.local.yaml"
    if not gripper_config.is_file():
        gripper_config = gripper_dir / "gripper.yaml"
    return LaunchDescription([
        DeclareLaunchArgument(
            "teleop_config", default_value=str(teleop_config),
            description="UMI 遥操 ROS 参数 YAML 的绝对路径",
        ),
        DeclareLaunchArgument("camera_config", description="腕部相机参数 YAML 的绝对路径"),
        DeclareLaunchArgument(
            "arm_config", default_value=str(arm_config), description="RM75 驱动 YAML 的绝对路径"
        ),
        DeclareLaunchArgument(
            "gripper_config_file", default_value=str(gripper_config),
            description="Dex1-1 串口参数 YAML 的绝对路径",
        ),
        OpaqueFunction(function=_launch_nodes),
    ])
