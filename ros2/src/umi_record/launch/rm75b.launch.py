"""按 robot_control_bringup 的相机清单启动遥操，固定视角故障时单独重启。"""

from __future__ import annotations

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from ament_index_python.packages import get_package_share_path
from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetLaunchConfiguration,
)
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


class _ManifestLoader(yaml.SafeLoader):
    """与组合驱动一样拒绝重名的相机或重复参数，防止拆分时覆盖条目。"""

    def construct_mapping(self, node, deep=False):
        """构造参数映射，保留重复键所在的行号。"""
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"相机清单存在重复配置项（第 {node.start_mark.line + 1} 行起）")
        return mapping


def _load_cameras(path: Path, base: Path) -> dict:
    """拆分清单前检查设备和坐标系唯一性，两路录制相机须匹配 30 FPS 时间轴。"""
    manifest = yaml.load(path.read_text(encoding="utf-8"), Loader=_ManifestLoader)
    cameras = manifest.get("cameras") if isinstance(manifest, dict) else None
    if not isinstance(cameras, dict):
        raise ValueError(f"{path} 需要 cameras 映射")
    defaults = yaml.safe_load(base.read_text(encoding="utf-8"))["/**"]["ros__parameters"]
    allowed = {"enabled", "video_device", "frame_id", "width", "height", "fps", "publish_reliability"}
    devices = set()
    frames = set()
    for name, settings in cameras.items():
        if not isinstance(settings, dict) or type(settings.get("enabled", True)) is not bool:
            raise ValueError(f"cameras.{name} 需要参数映射，enabled 须为布尔值")
        unknown = settings.keys() - allowed
        if unknown:
            raise ValueError(f"cameras.{name} 含未知参数 {unknown}")
        if not settings.get("enabled", True):
            continue
        device = settings.get("video_device")
        if not isinstance(device, str) or not re.fullmatch(r"/dev/v4l/by-path/[^/]+-video-index0", device):
            raise ValueError(f"cameras.{name}.video_device 须为 /dev/v4l/by-path/*-video-index0")
        frame = settings.get("frame_id", f"{name}_camera_optical_frame")
        if device in devices or not isinstance(frame, str) or not frame.strip() or frame in frames:
            raise ValueError(f"cameras.{name} 设备重复或 frame_id 无效、重复")
        devices.add(device)
        frames.add(frame)
        params = {**defaults, **settings}
        for key in ("width", "height", "fps"):
            value = params[key]
            if type(value) is not int or not 0 < value <= 0xFFFFFFFF:
                raise ValueError(f"cameras.{name}.{key} 须为正的 32 位无符号整数")
        if name in ("wrist", "fixed") and params["fps"] != 30:
            raise ValueError(f"cameras.{name}.fps 须为 30，录制时间轴固定为 30 FPS")
        if params["publish_reliability"] not in ("reliable", "best_effort"):
            raise ValueError(f"cameras.{name}.publish_reliability 须为 reliable 或 best_effort")
    if "wrist" not in cameras or not cameras["wrist"].get("enabled", True):
        raise ValueError(f"{path} 需要启用 cameras.wrist")
    return cameras


def _launch_cameras(context: LaunchContext) -> list:
    """将主相机交给组合驱动，固定视角退出时仅重启自身。"""
    path = Path(LaunchConfiguration("cameras_config").perform(context)).expanduser().resolve()
    base = get_package_share_path("usb_camera") / "config/usb_camera.yaml"
    cameras = _load_cameras(path, base)
    fixed = cameras.pop("fixed", None)
    if fixed is None or not fixed.get("enabled", True):
        return [SetLaunchConfiguration("umi_record_driver_cameras", str(path))]

    params = {key: value for key, value in fixed.items() if key != "enabled"}
    params.setdefault("frame_id", "fixed_camera_optical_frame")

    # 组合启动只接受文件路径。生成不含 fixed 的临时清单，避免同一设备被打开两次。
    temporary = TemporaryDirectory(prefix="umi_record_")
    required = Path(temporary.name) / "usb_cameras.yaml"
    required.write_text(yaml.safe_dump({"cameras": cameras}, sort_keys=False), encoding="utf-8")
    return [
        RegisterEventHandler(OnShutdown(on_shutdown=lambda event, context: temporary.cleanup())),
        SetLaunchConfiguration("umi_record_driver_cameras", str(required)),
        Node(
            package="usb_camera", executable="usb_camera_node", namespace="/usb_camera/fixed",
            output="screen", respawn=True, respawn_delay=5.0, parameters=[str(base), params],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    """复用遥操启动参数，默认加载已安装的组合驱动清单。"""
    config = get_package_share_path("robot_control_bringup") / "config/usb_cameras.yaml"
    teleop = get_package_share_path("umi_teleop") / "launch" / "rm75b.launch.py"
    return LaunchDescription([
        DeclareLaunchArgument("cameras_config", default_value=str(config), description="组合驱动 USB 相机清单"),
        OpaqueFunction(function=_launch_cameras),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(teleop))),
    ])
