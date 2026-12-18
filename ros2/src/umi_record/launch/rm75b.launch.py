"""联合启动 RM75B 遥操和两路录制相机，交互式录制终端另行启动。"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_path
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _camera_nodes(config: Path) -> list[Node]:
    """检查录制相机参数并生成驱动节点，固定相机允许暂未接入或禁用。"""
    if not config.is_absolute() or not config.is_file():
        raise ValueError("record_config 需要现有文件的绝对路径")
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    try:
        params = document["umi_record"]["ros__parameters"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{config} 缺少 umi_record.ros__parameters") from exc
    if not isinstance(params, dict):
        raise ValueError(f"{config} 中 umi_record.ros__parameters 须为映射")

    nodes = []
    devices = set()
    for prefix, namespace in (("end_camera", "usb_camera"), ("workspace_camera", "workspace_camera")):
        optional = prefix == "workspace_camera"
        device = params.get(f"{prefix}_device", "")
        if isinstance(device, str):
            device = device.strip()
            if optional and not device:
                continue
        if not isinstance(device, str) or not re.fullmatch(r"/dev/v4l/by-path/[^/]+-video-index0", device):
            raise ValueError(f"{config} 中 {prefix}_device 须为 /dev/v4l/by-path/*-video-index0")
        if device in devices:
            raise ValueError(f"{config} 中两路相机设备重复：{device}")
        devices.add(device)

        width = params.get(f"{prefix}_width", 1920)
        height = params.get(f"{prefix}_height", 1080)
        fps = params.get(f"{prefix}_fps", 30)
        for key, value in (("width", width), ("height", height)):
            if type(value) is not int or not 0 < value <= 0xFFFFFFFF:
                raise ValueError(f"{config} 中 {prefix}_{key} 须为正的 32 位无符号整数")
        if type(fps) is not int or fps != 30:
            raise ValueError(f"{config} 中 {prefix}_fps 须为整数 30，录制时间轴固定为 30 FPS")

        # 腕相机退出时关闭联合启动，固定视角独立重试，不打断控制。
        lifecycle = ({"respawn": True, "respawn_delay": 5.0} if optional
                     else {"on_exit": Shutdown(reason="腕相机节点退出")})
        nodes.append(Node(
            package="usb_camera",
            executable="usb_camera_node",
            namespace=f"/{namespace}",
            output="screen",
            parameters=[{
                "video_device": device, "width": width, "height": height, "fps": fps,
                "frame_id": f"{namespace}_optical_frame", "publish_reliability": "reliable",
            }],
            **lifecycle,
        ))
    return nodes


def _launch_cameras(context: LaunchContext) -> list[Node]:
    """在启动机械臂之前校验录制配置并创建相机节点。"""
    return _camera_nodes(Path(LaunchConfiguration("record_config").perform(context)))


def generate_launch_description() -> LaunchDescription:
    """声明录制参数路径，控制参数及其默认值由包含的遥操启动文件声明。"""
    config = get_package_share_path("umi_record") / "config" / "record.yaml"
    teleop = get_package_share_path("umi_teleop") / "launch" / "rm75b.launch.py"
    return LaunchDescription([
        DeclareLaunchArgument("record_config", default_value=str(config), description="录制参数 YAML 的绝对路径"),
        OpaqueFunction(function=_launch_cameras),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(teleop))),
    ])
