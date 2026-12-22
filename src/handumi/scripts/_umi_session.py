"""解析 UMI 标定路径、Vive 三点法桌面帧与高度配置，供命令入口共用。"""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from handumi.calibration.umi_table import validate_session
from handumi.calibration.umi_vive_tcp import (
    DEFAULT_GRIPPER_ARUCO,
    DEFAULT_TRACKER_TCP_OUTPUT as DEFAULT_TRACKER_TCP,
    DEFAULT_U_TAG_TCP,
)
from handumi.calibration.vive_frame import (
    DEFAULT_SURVIVE_FRAME,
    DeskFrame,
    load_desk_frame,
)
from handumi.tracking.battery import (
    DEFAULT_LOW_BATTERY_PERCENT,
    parse_low_battery_percent,
)

DEFAULT_CALIBRATION = Path("configs/calibration/umi/local/calibration.yaml")
DEFAULT_CAMERA_CALIB = Path("configs/calibration/umi/local/calib.yaml")
DEFAULT_SESSION = Path("configs/calibration/umi/local/session.yaml")
DEFAULT_TRACKER_CAMERA = Path("configs/calibration/umi/local/tracker_camera.yaml")
DEFAULT_RIG_CONFIG = Path("configs/rig.yaml")


def _effective_rig_config(args) -> Path:
    """解析生效的 rig 配置文件路径，未显式传入时回退默认路径。"""
    configured = getattr(args, "rig_config", None)
    return DEFAULT_RIG_CONFIG if configured is None else Path(configured)


def _load_umi_rig_section(rig_config: Path | None) -> dict:
    """读取 rig.yaml 中的 umi 配置段；文件不存在时返回空字典。"""
    if rig_config is None:
        return {}
    rig_path = Path(rig_config)
    if not rig_path.exists():
        return {}
    rig = yaml.safe_load(rig_path.read_text(encoding="utf-8"))
    if rig is None:
        return {}
    if not isinstance(rig, dict):
        raise ValueError(f"无效的 rig 配置文件 {rig_path}：顶层必须为映射对象")
    config = rig.get("umi")
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"无效的 rig 配置文件 {rig_path}：umi 字段必须为映射对象")
    return config


def calibration_paths(args):
    """按命令行、rig、默认路径的优先级返回几何与桌面标定路径。"""
    config = _load_umi_rig_section(_effective_rig_config(args))
    explicit_calibration = getattr(args, "calibration", None)
    explicit_session = getattr(args, "session_calibration", None)
    return (
        explicit_calibration or Path(config.get("calibration", DEFAULT_CALIBRATION)),
        explicit_session or Path(config.get("session_calibration", DEFAULT_SESSION)),
    )


def load_raw_calibration(path: Path) -> dict:
    """读取 UMI 标定映射，保留原字段供各命令更新后再校验。"""
    if not path.exists():
        raise FileNotFoundError(
            f"未找到 UMI 标定配置文件 {path}；"
            "请参考 configs/calibration/umi/example.yaml 创建后再继续"
        )
    snapshot = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(snapshot, dict):
        raise TypeError("UMI 标定配置必须为 YAML 映射对象")
    return snapshot


def survive_frame_path(args) -> Path:
    """按命令行 --survive-frame、rig.umi.survive_frame、默认 desk.frame 的优先级解析路径。"""
    explicit = getattr(args, "survive_frame", None)
    if explicit is not None:
        return Path(explicit).expanduser()
    config = _load_umi_rig_section(_effective_rig_config(args))
    configured = config.get("survive_frame")
    if configured:
        return Path(str(configured)).expanduser()
    return DEFAULT_SURVIVE_FRAME


def vive_table_height_m(args) -> tuple[float, str]:
    """按命令行 --frame-height、rig.umi.vive_table_height_m、默认 0.0 解析标定高度（米）。"""
    rig_config = _effective_rig_config(args)
    cli_height = getattr(args, "frame_height", None)
    if cli_height is not None:
        raw_value = cli_height
        source = "命令行 --frame-height"
    else:
        config = _load_umi_rig_section(rig_config)
        raw_value = config.get("vive_table_height_m")
        if raw_value is not None:
            source = f"{rig_config} 中的 umi.vive_table_height_m"
        else:
            return 0.0, "默认值（未配置）"

    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ValueError(f"{source} 必须为非负有限数值（单位：米），当前为 {raw_value!r}")
    height = float(raw_value)
    if not math.isfinite(height) or height < 0.0:
        raise ValueError(f"{source} 必须为非负有限数值（单位：米），当前为 {raw_value!r}")
    return height, source


def umi_runtime_options(args):
    """按命令行、rig、默认值的优先级解析 libsurvive 配置路径与低电量阈值。"""
    config = _load_umi_rig_section(_effective_rig_config(args))

    raw_configfile = getattr(args, "survive_configfile", None)
    if raw_configfile is None:
        raw_configfile = config.get("survive_configfile")
    survive_configfile = Path(raw_configfile).expanduser() if raw_configfile else None

    raw_threshold = getattr(args, "low_battery_percent", None)
    if raw_threshold is None:
        raw_threshold = config.get("low_battery_percent", DEFAULT_LOW_BATTERY_PERCENT)
    low_battery_percent = parse_low_battery_percent(raw_threshold)
    return survive_configfile, low_battery_percent


def load_session(path, snapshot, *, required=True, explicit=False, require_verified=True):
    """加载并校验会话；仅诊断/预览的隐式缺失文件可返回 None。"""
    if not path.exists() and not required and not explicit:
        return None
    try:
        session = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"无法读取桌面标定 {path}；请运行 calibrate umi table 和 verify-table") from exc
    return validate_session(session, snapshot, require_verified=require_verified)


def resolve_umi_table_source(
    args,
    snapshot,
    *,
    required: bool,
    explicit_session: bool = False,
    explicit_frame: bool = False,
    session_loader=load_session,
) -> tuple[dict | None, DeskFrame | None]:
    """统一解析 AprilGrid 会话与 Vive 三点法 desk.frame，两者严格互斥且杜绝双重变换。"""
    if explicit_frame and explicit_session:
        raise ValueError(
            "不能同时显式指定 --survive-frame 和 --session-calibration，桌面坐标系标定请二选一"
        )

    frame_path = survive_frame_path(args)
    session_path = Path(args.session_calibration)

    if explicit_frame:
        return None, load_desk_frame(frame_path)
    if explicit_session:
        return session_loader(session_path, snapshot, required=required, explicit=True), None

    frame_exists = frame_path.exists()
    session_exists = session_path.exists()
    if frame_exists and session_exists:
        raise ValueError(
            f"检测到两种桌面坐标系标定同时存在：{frame_path}（Vive 三点法）与 {session_path}（AprilGrid 会话）。"
            "为防止混用或双重变换，请删除其中之一，或显式传入 --survive-frame / --session-calibration 指定其一。"
        )
    if frame_exists:
        return None, load_desk_frame(frame_path)
    return session_loader(session_path, snapshot, required=required, explicit=False), None


def atomic_write_yaml(path: Path, payload: dict) -> Path:
    """使用同目录临时文件原子写入 YAML，失败时自动清理临时文件并保留原文件。"""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(yaml.safe_dump(payload, sort_keys=False))
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def save_session(path, session):
    """同目录写入临时文件并替换会话，写入失败时保留原文件。"""
    atomic_write_yaml(Path(path), session)
