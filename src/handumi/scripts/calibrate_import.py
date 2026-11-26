"""导入外部相机标定文件（calib.yaml）中的鱼眼内参至 UMI calibration.yaml。"""

from __future__ import annotations

import argparse
import math
from copy import deepcopy
from pathlib import Path

import yaml

from handumi.calibration.umi import verify
from handumi.scripts._umi_session import (
    DEFAULT_CAMERA_CALIB,
    atomic_write_yaml,
    calibration_paths,
)

SUPPORTED_DISTORTION_MODELS = frozenset({"fisheye", "equidistant"})


def _parse_finite_float(value: object, field: str, *, positive: bool = False) -> float:
    """校验并返回有限浮点数，可选要求严格大于 0。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} 必须为数值，当前为 {value!r}")
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0.0):
        requirement = "正有限数值" if positive else "有限数值"
        raise ValueError(f"{field} 必须为{requirement}，当前为 {value!r}")
    return number


def _select_camera_node(
    raw: dict,
    source_path: Path,
    camera_key: str | None,
) -> tuple[dict, str]:
    """从标定 YAML 顶层定位相机参数节点，并返回节点字典与键名说明。"""
    if camera_key is not None:
        node = raw.get(camera_key)
        if not isinstance(node, dict):
            available = ", ".join(str(key) for key in raw.keys()) or "<空>"
            raise ValueError(
                f"相机标定文件 {source_path} 中未找到映射节点 {camera_key!r}（可用顶层键：{available}）"
            )
        return node, camera_key

    default_node = raw.get("cam0")
    if isinstance(default_node, dict):
        return default_node, "cam0"
    if "intrinsics" in raw:
        return raw, "<root>"

    available = ", ".join(str(key) for key in raw.keys()) or "<空>"
    raise ValueError(
        f"相机标定文件 {source_path} 缺少默认的 'cam0' 节点且顶层不含 intrinsics"
        f"（可用顶层键：{available}）；请通过 --camera-key 指定相机键名"
    )


def load_camera_calibration(
    source_path: Path,
    *,
    camera_key: str | None = None,
) -> dict:
    """读取并校验外部鱼眼相机标定文件，返回规范化后的内参字典。

    Args:
        source_path: 外部相机标定文件（YAML 或 JSON）路径。
        camera_key: 可选相机节点名；省略时优先读取 ``cam0``，否则兼容顶层扁平格式。

    Returns:
        包含 ``camera_key``、``intrinsics``（4 元 float）、``distortion``（4 元 float）
        以及可选 ``resolution``（2 元正整数或 ``None``）和 ``distortion_model`` 的字典。
    """
    if not source_path.exists():
        raise FileNotFoundError(
            f"未找到相机标定文件 {source_path}；请确认文件已放置到位或通过 --input 指定路径"
        )
    raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"相机标定文件 {source_path} 顶层必须为 YAML 映射对象")

    node, resolved_key = _select_camera_node(raw, source_path, camera_key)
    prefix = f"{resolved_key}." if resolved_key != "<root>" else ""

    raw_model = node.get("distortion_model")
    normalized_model: str | None = None
    if raw_model is not None:
        if not isinstance(raw_model, str) or not raw_model.strip():
            raise ValueError(f"{source_path} 中的 {prefix}distortion_model 必须为非空字符串")
        normalized_model = raw_model.strip().lower()
        if normalized_model not in SUPPORTED_DISTORTION_MODELS:
            raise ValueError(
                f"{source_path} 中的 {prefix}distortion_model={raw_model!r} 不受支持；"
                "HandUMI 仅支持 4 系数鱼眼模型（fisheye / equidistant）"
            )

    raw_intrinsics = node.get("intrinsics")
    if not isinstance(raw_intrinsics, (list, tuple)) or len(raw_intrinsics) != 4:
        raise ValueError(
            f"{source_path} 中的 {prefix}intrinsics 必须为 4 个数值 [fx, fy, cx, cy]"
        )
    intrinsics = [
        _parse_finite_float(raw_intrinsics[0], f"{prefix}intrinsics[0] (fx)", positive=True),
        _parse_finite_float(raw_intrinsics[1], f"{prefix}intrinsics[1] (fy)", positive=True),
        _parse_finite_float(raw_intrinsics[2], f"{prefix}intrinsics[2] (cx)"),
        _parse_finite_float(raw_intrinsics[3], f"{prefix}intrinsics[3] (cy)"),
    ]

    if "distortion_coeffs" in node:
        raw_distortion = node["distortion_coeffs"]
        distortion_field = f"{prefix}distortion_coeffs"
    elif "distortion" in node:
        raw_distortion = node["distortion"]
        distortion_field = f"{prefix}distortion"
    else:
        raise ValueError(
            f"{source_path} 中的节点 {resolved_key!r} 缺少 distortion_coeffs（或 distortion）字段"
        )
    if not isinstance(raw_distortion, (list, tuple)) or len(raw_distortion) != 4:
        raise ValueError(
            f"{source_path} 中的 {distortion_field} 必须为 4 个鱼眼畸变系数 [k1, k2, k3, k4]"
        )
    distortion = [
        _parse_finite_float(item, f"{distortion_field}[{idx}]")
        for idx, item in enumerate(raw_distortion)
    ]

    resolution: list[int] | None = None
    if "resolution" in node and node["resolution"] is not None:
        raw_resolution = node["resolution"]
        if (
            not isinstance(raw_resolution, (list, tuple))
            or len(raw_resolution) != 2
            or any(
                isinstance(item, bool) or not isinstance(item, int) or item <= 0
                for item in raw_resolution
            )
        ):
            raise ValueError(
                f"{source_path} 中的 {prefix}resolution 必须为两个正整数组成的列表 [width, height]"
            )
        resolution = [int(raw_resolution[0]), int(raw_resolution[1])]

    return {
        "camera_key": resolved_key,
        "distortion_model": normalized_model,
        "intrinsics": intrinsics,
        "distortion": distortion,
        "resolution": resolution,
    }


def import_camera_calibration(args) -> Path:
    """将外部相机内参标定导入目标 calibration.yaml 并刷新几何摘要。

    Args:
        args: 命令行参数对象，包含 ``source`` / ``input``、``camera_key``、
            ``calibration`` 与 ``rig_config``。

    Returns:
        已更新并通过几何校验的 ``calibration.yaml`` 路径。
    """
    source_arg = args.input if args.input is not None else args.source
    source_path = (
        Path(source_arg).expanduser()
        if source_arg is not None
        else DEFAULT_CAMERA_CALIB
    )
    imported = load_camera_calibration(source_path, camera_key=args.camera_key)

    calibration_path, _ = calibration_paths(args)
    calibration_path = Path(calibration_path).expanduser()
    if not calibration_path.exists():
        raise FileNotFoundError(
            f"未找到 UMI 标定配置文件 {calibration_path}；"
            "请参考 configs/calibration/umi/example.yaml 创建后再继续"
        )
    raw_snapshot = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
    if not isinstance(raw_snapshot, dict):
        raise TypeError("UMI 标定配置必须为 YAML 映射对象")

    had_valid_time = (
        isinstance(raw_snapshot.get("time"), dict)
        and raw_snapshot["time"].get("accepted") is True
    )
    updated = deepcopy(raw_snapshot)
    updated["intrinsics"] = imported["intrinsics"]
    updated["distortion"] = imported["distortion"]
    if imported["resolution"] is not None:
        updated["resolution"] = imported["resolution"]

    checked = verify(updated, require_time=False)
    atomic_write_yaml(calibration_path, checked)

    print(
        f"已从 {source_path}（节点：{imported['camera_key']}）导入相机标定内参至 {calibration_path}"
    )
    if imported["resolution"] is not None:
        print(f"分辨率：{checked['resolution']}")
    else:
        print(
            f"分辨率：{checked['resolution']}（输入文件未包含 resolution，保留原配置，请确认与标定分辨率一致）"
        )
    print(f"内参 [fx, fy, cx, cy]：{checked['intrinsics']}")
    print(f"鱼眼畸变 [k1, k2, k3, k4]：{checked['distortion']}")
    print(f"几何摘要：{checked['geometry_digest']}")
    if had_valid_time and checked.get("time") is None:
        print(
            "注意：内参或分辨率变更导致原时间偏移绑定已失效，请重新执行 "
            "handumi calibrate umi import-tracker-camera（或 handumi calibrate umi time）。"
        )
    else:
        print("几何与硬件配置校验通过；可运行 handumi calibrate umi verify --geometry-only 复核。")
    return calibration_path


def build_parser() -> argparse.ArgumentParser:
    """构建 handumi calibrate import 命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description=(
            "将外部鱼眼相机标定文件（如 calib.yaml）中的 intrinsics、distortion_coeffs "
            "与 resolution 导入 UMI calibration.yaml。"
        ),
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=None,
        help=f"可选相机标定文件路径（与 --input 二选一，省略时默认 {DEFAULT_CAMERA_CALIB}）",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=f"外部相机标定 YAML/JSON 路径（默认 {DEFAULT_CAMERA_CALIB}）",
    )
    parser.add_argument(
        "--camera-key",
        type=str,
        default=None,
        help="相机标定文件中的相机节点键名（省略时优先读取 cam0，否则兼容顶层扁平结构）",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="待写入的 UMI calibration.yaml 路径（默认读取 rig.yaml 或 configs/calibration/umi/local/calibration.yaml）",
    )
    parser.add_argument(
        "--rig-config",
        type=Path,
        default=None,
        help="rig 配置文件路径（默认 configs/rig.yaml）",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """解析参数并执行相机内参标定导入。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.source is not None and args.input is not None:
        parser.error("位置参数 source 与 --input 不能同时指定，请二选一")
    import_camera_calibration(args)


if __name__ == "__main__":
    main()
