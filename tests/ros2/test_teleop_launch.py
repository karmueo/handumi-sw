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

    # 上层通用清单不能让独立遥操意外启动相机。
    context.launch_configurations["cameras_config"] = str(tmp_path / "outer.yaml")
    actions = launch_module["_launch_nodes"](context)
    bringup = next(action for action in actions if isinstance(action, IncludeLaunchDescription))
    assert dict(bringup.launch_arguments) == {
        "arm_config": str(arm_config),
        "gripper_config_file": str(gripper_config),
        "enable_usb_camera": "false",
    }
    context.launch_configurations["umi_record_driver_cameras"] = str(tmp_path / "usb_cameras.yaml")
    combined = launch_module["_launch_nodes"](context)
    driver = next(action for action in combined if isinstance(action, IncludeLaunchDescription))
    assert dict(driver.launch_arguments)["enable_usb_camera"] == "true"
    assert dict(driver.launch_arguments)["cameras_config"] == str(tmp_path / "usb_cameras.yaml")


def test_shipped_configs() -> None:
    """遥操默认低跟随并由驱动管理轨迹参数，录制模板包含同步默认值且无现场相机路径。"""
    control = yaml.safe_load((SRC / "umi_teleop/config/teleop.yaml").read_text())["umi_teleop"]["ros__parameters"]
    assert control["control_mode"] == "low_50hz"
    assert {"trajectory_mode", "radio"}.isdisjoint(control)
    assert control["translation_scale"] == 1.5
    assert not any(key.startswith(("end_camera_", "workspace_camera_")) for key in control)
    params = yaml.safe_load((SRC / "umi_record/config/record.yaml").read_text())["umi_record"]["ros__parameters"]
    assert params == {"sync_skew_ms": 40, "camera_gap_ms": 50, "source_timeout_ms": 150}


@pytest.fixture
def record_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """模拟安装的驱动配置并捕获固定相机节点，避免启动真机。"""
    actions = pytest.importorskip("launch_ros.actions")
    from launch import LaunchContext

    base = tmp_path / "usb_camera/config/usb_camera.yaml"
    base.parent.mkdir(parents=True)
    base.write_text(yaml.safe_dump({"/**": {"ros__parameters": {
        "width": 1920, "height": 1080, "fps": 30, "publish_reliability": "reliable",
    }}}))
    monkeypatch.setattr("ament_index_python.packages.get_package_share_path",
                        lambda name: (SRC if name == "umi_teleop" else tmp_path) / name)
    monkeypatch.setattr(actions, "Node", lambda **kwargs: kwargs)
    module = runpy.run_path(str(RECORD))
    config = tmp_path / "robot_control_bringup/config/usb_cameras.yaml"
    config.parent.mkdir(parents=True)
    context = LaunchContext()
    description = module["generate_launch_description"]()
    assert {item.name for item in description.get_launch_arguments()} == {
        "teleop_config", "arm_config", "gripper_config_file", "cameras_config",
    }
    description.entities[0].visit(context)
    assert context.launch_configurations["cameras_config"] == str(config)
    return module["_launch_cameras"], config, context, base


def test_record_launch(record_launch) -> None:
    """固定相机独立重启，组合驱动只收到其余相机，退出时清除临时清单。"""
    from launch.events import Shutdown

    prepare, config, context, base = record_launch
    cameras = {
        "wrist": {"video_device": WRIST},
        "fixed": {"video_device": WORKSPACE, "width": 1280, "height": 720, "publish_reliability": "best_effort"},
        "extra": {"enabled": False},
    }
    original = yaml.safe_dump({"cameras": cameras})
    config.write_text(original)
    cleanup, forward, node = prepare(context)
    forward.visit(context)
    filtered = Path(context.launch_configurations["umi_record_driver_cameras"])
    assert context.launch_configurations["cameras_config"] == str(config)
    assert yaml.safe_load(filtered.read_text()) == {"cameras": {
        "wrist": cameras["wrist"], "extra": cameras["extra"],
    }}
    assert node["namespace"] == "/usb_camera/fixed"
    assert node["respawn"] and node["respawn_delay"] == 5.0 and "on_exit" not in node
    assert node["parameters"] == [str(base), {**cameras["fixed"], "frame_id": "fixed_camera_optical_frame"}]
    cleanup.event_handler.handle(Shutdown(reason="test"), context)
    assert not filtered.exists()
    assert config.read_text() == original


@pytest.mark.parametrize("fixed", [{}, {"fixed": {"enabled": False}}])
def test_wrist_only_launch(record_launch, tmp_path: Path, fixed: dict) -> None:
    """未配置或关闭固定视角时直接透传显式指定的单路清单。"""
    prepare, _, context, _ = record_launch
    custom = tmp_path / "custom.yaml"
    custom.write_text(yaml.safe_dump({"cameras": {"wrist": {"video_device": WRIST}, **fixed}}))
    context.launch_configurations["cameras_config"] = str(custom)
    forward, = prepare(context)
    forward.visit(context)
    assert context.launch_configurations["umi_record_driver_cameras"] == str(custom)


@pytest.mark.parametrize(("name", "key", "value", "error"), [
    ("fixed", "video_device", device, "video_device.*by-path") for device in (
        "/dev/video0", "/dev/v4l/by-id/test-video-index0", "/dev/v4l/by-path/test-video-index1",
        "/dev/v4l/by-path/-video-index0", "/dev/v4l/by-path/sub/test-video-index0", 123,
    )
] + [
    ("fixed", "video_device", WRIST, "设备重复"),
    ("wrist", "video_device", "", "wrist.video_device"),
    ("wrist", "enabled", False, "启用 cameras.wrist"),
    ("fixed", "enabled", "false", "布尔值"),
    ("fixed", "height", 0, "fixed.height"),
    ("wrist", "width", True, "wrist.width"),
    ("fixed", "frame_id", "wrist_camera_optical_frame", "frame_id"),
    ("fixed", "device", WORKSPACE, "未知参数"),
    ("fixed", "fps", 25, "fixed.fps"),
    ("wrist", "fps", 30.0, "wrist.fps"),
    ("fixed", "publish_reliability", "invalid", "publish_reliability"),
])
def test_record_rejects_invalid_camera(record_launch, name: str, key: str, value: object, error: str) -> None:
    """启动前拒绝无效设备、重复路径和不支持的采集参数。"""
    prepare, config, context, _ = record_launch
    cameras = {"wrist": {"video_device": WRIST}, "fixed": {"video_device": WORKSPACE}}
    cameras[name][key] = value
    config.write_text(yaml.safe_dump({"cameras": cameras}))
    with pytest.raises(ValueError, match=error):
        prepare(context)


def test_duplicate_camera_keys(record_launch) -> None:
    """保留上游组合驱动对重名相机和重复参数的检查。"""
    prepare, config, context, _ = record_launch
    config.write_text("cameras:\n  wrist: {}\n  wrist: {}\n")
    with pytest.raises(ValueError, match="重复配置项"):
        prepare(context)
