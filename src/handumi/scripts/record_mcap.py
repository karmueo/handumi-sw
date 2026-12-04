"""采集相机压缩图像与原生 Vive Tracker 位姿，写入标准 ROS2 MCAP rosbag2 目录。"""

from __future__ import annotations

import argparse
import select
import signal
import sys
import termios
import threading
import time
import tty
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from handumi.calibration.control_tcp import ControllerTcpCalibration
from handumi.calibration.vive_frame import load_desk_frame
from handumi.cameras.v4l2 import V4L2MjpegCameraDevice
from handumi.scripts._mcap_preview import (
    RerunMcapViewer,
    encode_jpeg,
    start_mcap_viewer,
)
from handumi.scripts._umi_session import (
    _effective_rig_config,
    _load_umi_rig_section,
    survive_frame_path,
    umi_runtime_options,
)
from handumi.tracking.base import ControllerPairSample
from handumi.tracking.vive import ViveTrackingProvider
from handumi.utils.ros2_mcap import (
    BagSummary,
    Ros2McapBagWriter,
    validate_bag_directory,
)

DEFAULT_IMAGE_TOPIC = "/camera/image_raw/compressed"
DEFAULT_IMAGE_FRAME_ID = "camera"
DEFAULT_POSE_TOPIC = "/tracker/pose"
DEFAULT_POSE_FRAME_ID = "vive_world"
DEFAULT_TABLE_POSE_FRAME_ID = "table"
_PLACEHOLDER_CAMERA_MARKER = "REPLACE_WITH_CAMERA"
_PREVIEW_INTERVAL_S = 1.0 / 15.0  # 限制 Rerun 与终端状态刷新频率，避免拖慢采集循环。
_LOOP_SLEEP_S = 0.002

# 兼容测试直接导入或替换的内部符号。
_RerunMcapViewer = RerunMcapViewer


def _start_mcap_viewer(no_preview: bool) -> RerunMcapViewer | None:
    """启动 Rerun 预览窗口；失败时降级为无预览采集。"""
    return start_mcap_viewer(no_preview)


@dataclass(frozen=True)
class CaptureSettings:
    """``handumi mcap`` 的已解析采集配置。"""

    output_dir: Path
    overwrite: bool
    camera_device: int | str
    width: int
    height: int
    fps: int
    fourcc: str
    jpeg_quality: int
    tracker_serial: str | None
    survive_configfile: Path | None
    image_topic: str
    image_frame_id: str
    pose_topic: str
    pose_frame_id: str
    duration_s: float | None
    no_preview: bool
    auto_start: bool
    survive_frame: Path | None = None


def _parse_camera_device(raw_value: Any) -> int | str:
    """将命令行或 rig 中的相机标识规范化为非负整数索引或设备路径字符串。"""
    if isinstance(raw_value, bool):
        raise ValueError("相机设备标识不能为布尔值")
    if isinstance(raw_value, int):
        if raw_value < 0:
            raise ValueError(f"相机整数编号必须非负：{raw_value}")
        return raw_value
    text = str(raw_value).strip()
    if not text:
        raise ValueError("相机设备标识不能为空")
    if _PLACEHOLDER_CAMERA_MARKER in text:
        raise ValueError(
            f"检测到占位相机路径 {text!r}，请先运行 `handumi setup ports` 更新 rig.yaml "
            "或通过 `--camera-device` 指定设备路径/编号"
        )
    if text.isdigit():
        return int(text)
    return text


def _select_camera_entry(rig: dict[str, Any], camera_name: str | None) -> tuple[str | None, dict[str, Any]]:
    """从 rig 配置中挑选目标相机条目；无可用配置时返回空字典。"""
    cameras = rig.get("cameras")
    if not isinstance(cameras, dict) or not cameras:
        if camera_name is not None:
            raise ValueError(f"rig 配置中不存在 cameras 段落，无法选择相机 {camera_name!r}")
        return None, {}

    selected_name = camera_name
    if selected_name is None:
        recording_cfg = rig.get("recording")
        if isinstance(recording_cfg, dict):
            cam_list = recording_cfg.get("cameras")
            if isinstance(cam_list, (list, tuple)) and cam_list:
                selected_name = str(cam_list[0])
        if selected_name is None:
            selected_name = next(iter(cameras))

    entry = cameras.get(selected_name)
    if not isinstance(entry, dict):
        available = ", ".join(str(k) for k in cameras) or "(无)"
        raise ValueError(
            f"rig 中未找到相机 {selected_name!r}，可选相机：{available}"
        )
    return selected_name, entry


def _default_output_dir() -> Path:
    """生成启动目录下 outputs/camera_vivetracker_<年月日_时分秒> 默认输出目录。"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("outputs") / f"camera_vivetracker_{stamp}"


def resolve_capture_settings(
    args: argparse.Namespace, *, rig_explicit: bool = False
) -> CaptureSettings:
    """按 CLI 参数 > ``rig.yaml`` > 默认值的优先级解析并校验采集参数。"""
    rig: dict[str, Any] = {}
    rig_path = _effective_rig_config(args)
    if rig_path.exists():
        loaded = yaml.safe_load(rig_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"无效的 rig 配置文件：{rig_path}")
        rig = loaded
    elif rig_explicit:
        raise FileNotFoundError(f"未找到指定的 rig 配置文件：{rig_path}")

    _, camera_entry = _select_camera_entry(rig, args.camera)
    recording_cfg = rig.get("recording") if isinstance(rig.get("recording"), dict) else {}
    umi_cfg = _load_umi_rig_section(rig_path if rig_path.exists() else None)

    raw_device = (
        args.camera_device
        if args.camera_device is not None
        else camera_entry.get("index_or_path")
    )
    if raw_device is None:
        raise ValueError(
            "未指定相机设备：请在 configs/rig.yaml 中配置 cameras.*.index_or_path，"
            "或传入 --camera-device"
        )
    camera_device = _parse_camera_device(raw_device)

    width = int(args.width if args.width is not None else camera_entry.get("width", 1920))
    height = int(args.height if args.height is not None else camera_entry.get("height", 1080))
    fps = int(
        args.fps
        if args.fps is not None
        else camera_entry.get("fps", recording_cfg.get("fps", 30))
    )
    fourcc = str(
        args.fourcc if args.fourcc is not None else camera_entry.get("fourcc", "MJPG")
    ).strip()

    if width <= 0 or height <= 0:
        raise ValueError(f"分辨率必须为正整数：{width}x{height}")
    if fps <= 0:
        raise ValueError(f"帧率必须为正整数：{fps}")
    if len(fourcc) != 4:
        raise ValueError(f"fourcc 必须为 4 个字符：{fourcc!r}")

    jpeg_quality = int(args.jpeg_quality)
    if not 1 <= jpeg_quality <= 100:
        raise ValueError(f"--jpeg-quality 必须在 1..100 之间：{jpeg_quality}")

    duration_s = float(args.duration) if args.duration is not None else None
    if duration_s is not None and (not np.isfinite(duration_s) or duration_s <= 0):
        raise ValueError(f"--duration 必须为正数秒：{args.duration}")

    survive_configfile, _ = umi_runtime_options(
        argparse.Namespace(
            rig_config=rig_path,
            survive_configfile=args.survive_configfile,
            low_battery_percent=None,
        )
    )

    survive_frame: Path | None = None
    if not getattr(args, "no_survive_frame", False):
        explicit_frame = getattr(args, "survive_frame", None)
        frame_args = argparse.Namespace(rig_config=rig_path, survive_frame=explicit_frame)
        candidate_frame = survive_frame_path(frame_args)
        if explicit_frame is not None or umi_cfg.get("survive_frame") or candidate_frame.exists():
            load_desk_frame(candidate_frame)
            survive_frame = candidate_frame

    image_topic = args.image_topic.strip()
    pose_topic = args.pose_topic.strip()
    image_frame_id = args.image_frame_id.strip()
    if not image_topic or not pose_topic:
        raise ValueError("topic 名称不能为空")
    if image_topic == pose_topic:
        raise ValueError("图像 topic 与位姿 topic 不能相同")
    if not image_frame_id:
        raise ValueError("--image-frame-id 不能为空")

    raw_pose_frame_id = getattr(args, "pose_frame_id", None)
    if raw_pose_frame_id is not None:
        pose_frame_id = str(raw_pose_frame_id).strip()
        if not pose_frame_id:
            raise ValueError("--pose-frame-id 不能为空")
    elif survive_frame is not None:
        pose_frame_id = DEFAULT_TABLE_POSE_FRAME_ID
    else:
        pose_frame_id = DEFAULT_POSE_FRAME_ID

    output_dir = Path(args.output) if args.output is not None else _default_output_dir()
    tracker_serial = (
        args.tracker_serial.strip()
        if isinstance(args.tracker_serial, str) and args.tracker_serial.strip()
        else None
    )

    if fourcc.upper() != "MJPG":
        raise ValueError(f"handumi mcap 仅支持 V4L2 MJPG 格式以统一驱动时间戳，当前为 {fourcc!r}")

    return CaptureSettings(
        output_dir=output_dir,
        overwrite=bool(args.overwrite),
        camera_device=camera_device,
        width=width,
        height=height,
        fps=fps,
        fourcc=fourcc,
        jpeg_quality=jpeg_quality,
        tracker_serial=tracker_serial,
        survive_configfile=survive_configfile,
        survive_frame=survive_frame,
        image_topic=image_topic,
        image_frame_id=image_frame_id,
        pose_topic=pose_topic,
        pose_frame_id=pose_frame_id,
        duration_s=duration_s,
        no_preview=bool(args.no_preview),
        auto_start=bool(args.auto_start),
    )


@contextmanager
def _optional_keyboard():
    """交互终端下启用非阻塞单键读取；非 TTY 环境退化为空读取并直接开始录制。"""
    if not sys.stdin.isatty():
        yield None
        return

    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)

        def read_key() -> str:
            if not select.select([sys.stdin], [], [], 0)[0]:
                return ""
            ch = sys.stdin.read(1)
            # 消费方向键等功能键残留的 ESC 转义序列，避免误触发退出。
            if ch == "\x1b" and select.select([sys.stdin], [], [], 0.005)[0]:
                while select.select([sys.stdin], [], [], 0)[0]:
                    sys.stdin.read(1)
                return ""
            return ch

        yield read_key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def _format_status_markdown(
    *,
    stage: str,
    settings: CaptureSettings,
    camera_ok: bool,
    tracker_ok: bool,
    image_count: int,
    pose_count: int,
    elapsed_s: float,
    camera_timestamp_source: str | None = None,
) -> str:
    """生成 Rerun 状态面板展示的 Markdown 文本。"""
    stage_label = "正在录制 MCAP" if stage == "recording" else "待机预览（尚未写入）"
    hint = (
        "按 `Space` / `Enter` / `q` 或 `Ctrl+C` 停止并保存"
        if stage == "recording"
        else "按 `Space` / `Enter` 开始录制；按 `q` / `Ctrl+C` 退出"
    )
    stamp_label = f"v4l2 ({camera_timestamp_source or '等待首帧'})"
    return "\n".join(
        [
            f"### {stage_label}",
            "",
            f"- **相机状态**: {'正常' if camera_ok else '等待首帧'} (`{settings.image_topic}`)",
            f"- **时间来源**: {stamp_label}",
            f"- **Tracker 状态**: {'追踪中' if tracker_ok else '未追踪/等待'} (`{settings.pose_topic}`, frame=`{settings.pose_frame_id}`)",
            f"- **参考坐标系**: {f'桌面 ({settings.survive_frame})' if settings.survive_frame else 'libsurvive 世界坐标系'}",
            f"- **已录时长**: {elapsed_s:.1f} s",
            f"- **已写入图像**: {image_count} 帧",
            f"- **已写入位姿**: {pose_count} 条",
            f"- **输出目录**: `{settings.output_dir}`",
            "",
            f"> {hint}",
        ]
    )


def _create_default_tracker(settings: CaptureSettings) -> ViveTrackingProvider:
    """创建与硬件配置匹配的原生 Vive Tracker 采集器；配置桌面帧文件时直接输出桌面坐标系。"""
    identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    calibration = ControllerTcpCalibration(identity, identity)
    return ViveTrackingProvider(
        settings.tracker_serial,
        calibration,
        configfile=settings.survive_configfile,
        frame_file=settings.survive_frame,
    )


def _create_default_camera(settings: CaptureSettings) -> V4L2MjpegCameraDevice:
    """创建 V4L2 原生 MJPEG 驱动取戳相机采集器。"""
    return V4L2MjpegCameraDevice(
        device=settings.camera_device,
        width=settings.width,
        height=settings.height,
        fps=settings.fps,
    )


def run_mcap_capture(
    settings: CaptureSettings,
    *,
    tracker: Any | None = None,
    camera: Any | None = None,
    viewer: Any | None = None,
    read_key_override: Callable[[], str] | None = None,
    writer_factory: Callable[..., Ros2McapBagWriter] = Ros2McapBagWriter,
) -> BagSummary | None:
    """执行预览、键盘起止控制、异步采样与 ROS2 MCAP 落盘流程。

    Args:
        settings: 已解析的采集配置。
        tracker: 可选外部注入的 Tracker 实例（便于测试）。
        camera: 可选外部注入的相机实例（便于测试）。
        viewer: 可选外部注入的 Rerun 预览器。
        read_key_override: 可选外部注入的非阻塞读键函数。
        writer_factory: 可选 MCAP bag 写入器工厂。

    Returns:
        完成录制时返回 ``BagSummary``；若在待机阶段取消退出则返回 ``None``。
    """
    validate_bag_directory(settings.output_dir, overwrite=settings.overwrite)

    own_viewer = viewer is None
    active_tracker = tracker if tracker is not None else _create_default_tracker(settings)
    active_camera = camera if camera is not None else _create_default_camera(settings)
    active_viewer = viewer

    interrupted = False
    previous_sigint = None
    if threading.current_thread() is threading.main_thread():
        previous_sigint = signal.getsignal(signal.SIGINT)

        def _handle_sigint(signum, frame) -> None:
            nonlocal interrupted
            interrupted = True

        signal.signal(signal.SIGINT, _handle_sigint)

    writer: Ros2McapBagWriter | None = None
    summary: BagSummary | None = None
    started_tracker = False
    connected_camera = False

    try:
        active_tracker.start()
        started_tracker = True
        active_camera.connect()
        connected_camera = True
        if active_viewer is None:
            active_viewer = _start_mcap_viewer(settings.no_preview)

        key_ctx = (
            nullcontext(read_key_override)
            if read_key_override is not None
            else _optional_keyboard()
        )
        with key_ctx as read_key:
            # 无交互键盘时（如非 TTY 环境）或指定 --auto-start 时直接进入录制。
            recording = read_key is None or settings.auto_start
            effective_read_key = read_key if read_key is not None else (lambda: "")

            last_image_seq = 0
            last_pose_seq = 0
            last_preview_image_seq = 0
            latest_image_sample = None
            latest_jpeg_bytes: bytes | None = None
            latest_pose_sample: ControllerPairSample | None = None
            epoch_offset_ns = 0
            recording_started_at = 0.0
            next_status_at = 0.0

            def _begin_recording() -> None:
                nonlocal writer, epoch_offset_ns, recording_started_at
                nonlocal last_image_seq, last_pose_seq, recording
                # 丢弃进入录制前积压在缓冲区内的历史样本，仅写入后续新数据。
                pre_images = active_camera.samples_since(last_image_seq)
                if pre_images:
                    last_image_seq = pre_images[-1].sequence
                pre_poses = active_tracker.samples_since(last_pose_seq)
                if pre_poses:
                    last_pose_seq = pre_poses[-1].sequence

                epoch_offset_ns = time.time_ns() - time.monotonic_ns()
                writer = writer_factory(
                    settings.output_dir,
                    image_topic=settings.image_topic,
                    pose_topic=settings.pose_topic,
                    overwrite=settings.overwrite,
                )
                recording_started_at = time.monotonic()
                recording = True
                print(
                    f"\n开始录制 MCAP -> {settings.output_dir}"
                    "（按 Space/Enter/q 或 Ctrl+C 停止）",
                    flush=True,
                )

            if recording:
                _begin_recording()
            else:
                print(
                    f"预览已就绪（相机: {settings.camera_device}, "
                    f"{settings.width}x{settings.height}@{settings.fps}）。"
                    "按 Space / Enter 开始录制，按 q / Ctrl+C 退出。",
                    flush=True,
                )

            image_count = 0
            pose_count = 0

            while True:
                if interrupted:
                    break

                key = effective_read_key()
                if key:
                    if key in {"q", "Q", "\x1b", "\x03"}:
                        break
                    if key in {" ", "\n", "\r"}:
                        if not recording:
                            _begin_recording()
                        else:
                            break

                new_images = active_camera.samples_since(last_image_seq)
                new_poses = active_tracker.samples_since(last_pose_seq)

                if new_images:
                    last_image_seq = new_images[-1].sequence
                    latest_image_sample = new_images[-1]
                    latest_jpeg_bytes = None
                if new_poses:
                    last_pose_seq = new_poses[-1].sequence
                    latest_pose_sample = new_poses[-1]

                if recording and writer is not None:
                    if new_images and image_count == 0:
                        writer.write_timestamp_source(active_camera.timestamp_source)
                    events: list[tuple[int, int, Any]] = []
                    for sample in new_images:
                        events.append((sample.capture_time_ns + epoch_offset_ns, 0, sample))
                    for pose_sample in new_poses:
                        events.append((pose_sample.pc_monotonic_ns + epoch_offset_ns, 1, pose_sample))
                    events.sort(key=lambda item: (item[0], item[1]))

                    for stamp_ns, kind, payload in events:
                        if kind == 0:
                            raw_jpeg = getattr(payload, "jpeg", None)
                            jpeg_bytes = (
                                raw_jpeg
                                if raw_jpeg is not None
                                else encode_jpeg(payload.image, settings.jpeg_quality)
                            )
                            writer.write_compressed_image(
                                stamp_ns,
                                settings.image_frame_id,
                                jpeg_bytes,
                                fmt="jpeg",
                            )
                            image_count += 1
                            if (
                                latest_image_sample is not None
                                and payload.sequence == latest_image_sample.sequence
                            ):
                                latest_jpeg_bytes = jpeg_bytes
                        else:
                            writer.write_pose_stamped(
                                stamp_ns,
                                settings.pose_frame_id,
                                payload.right_device_controller_pose.tolist(),
                            )
                            pose_count += 1

                    elapsed_s = time.monotonic() - recording_started_at
                    if settings.duration_s is not None and elapsed_s >= settings.duration_s:
                        break
                else:
                    elapsed_s = 0.0

                now_mono = time.monotonic()
                if now_mono >= next_status_at:
                    next_status_at = now_mono + _PREVIEW_INTERVAL_S
                    tracker_snapshot = (
                        latest_pose_sample
                        if latest_pose_sample is not None
                        else active_tracker.latest()
                    )
                    tracker_ok = bool(tracker_snapshot.right_tracked)
                    camera_ok = latest_image_sample is not None
                    camera_timestamp_source = getattr(active_camera, "timestamp_source", None)

                    if active_viewer is not None:
                        preview_stamp_ns = (
                            latest_image_sample.capture_time_ns
                            if latest_image_sample is not None
                            else time.monotonic_ns()
                        )
                        preview_image = None
                        preview_jpeg = None
                        if (
                            latest_image_sample is not None
                            and latest_image_sample.sequence != last_preview_image_seq
                        ):
                            last_preview_image_seq = latest_image_sample.sequence
                            preview_image = getattr(latest_image_sample, "image", None)
                            preview_jpeg = (
                                latest_jpeg_bytes
                                if latest_jpeg_bytes is not None
                                else getattr(latest_image_sample, "jpeg", None)
                            )
                        active_viewer.log_frame(
                            stamp_ns=preview_stamp_ns,
                            image=preview_image,
                            jpeg_bytes=preview_jpeg,
                            pose_sample=tracker_snapshot,
                            status_markdown=_format_status_markdown(
                                stage="recording" if recording else "standby",
                                settings=settings,
                                camera_ok=camera_ok,
                                tracker_ok=tracker_ok,
                                image_count=image_count,
                                pose_count=pose_count,
                                elapsed_s=elapsed_s,
                                camera_timestamp_source=camera_timestamp_source,
                            ),
                        )

                    if recording:
                        img_hz = image_count / elapsed_s if elapsed_s > 0.2 else 0.0
                        pose_hz = pose_count / elapsed_s if elapsed_s > 0.2 else 0.0
                        print(
                            f"\r[REC {elapsed_s:5.1f}s] "
                            f"图像: {image_count} ({img_hz:4.1f} Hz) | "
                            f"Tracker: {pose_count} ({pose_hz:5.1f} Hz) "
                            f"[{'OK' if tracker_ok else 'LOST'}]   ",
                            end="",
                            flush=True,
                        )
                    else:
                        print(
                            f"\r[STANDBY] 相机: {'就绪' if camera_ok else '等待'} | "
                            f"Tracker: {'追踪中' if tracker_ok else '等待中'} | "
                            "按 Space/Enter 开始录制   ",
                            end="",
                            flush=True,
                        )

                time.sleep(_LOOP_SLEEP_S)

            print("", flush=True)
            if writer is not None:
                closing = writer
                writer = None
                summary = closing.close()
                camera_timestamp_source = getattr(active_camera, "timestamp_source", None)
                if camera_timestamp_source is not None:
                    print(
                        f"相机驱动取戳来源：v4l2 ({camera_timestamp_source})。"
                        f"外部标定导入时请附加 `--timestamp-source {camera_timestamp_source}`。",
                        flush=True,
                    )
    finally:
        if previous_sigint is not None:
            signal.signal(signal.SIGINT, previous_sigint)
        try:
            if writer is not None:
                closing = writer
                writer = None
                summary = closing.close()
        finally:
            try:
                if active_viewer is not None and own_viewer:
                    try:
                        active_viewer.disconnect()
                    except Exception:
                        pass
            finally:
                try:
                    if connected_camera:
                        active_camera.disconnect()
                finally:
                    if started_tracker:
                        active_tracker.stop()

    return summary


def build_parser() -> argparse.ArgumentParser:
    """构建 ``handumi mcap`` 命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="handumi mcap",
        description="采集单台相机压缩图像与 Vive Tracker 位姿，生成标准 ROS2 MCAP rosbag2 目录。",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="输出 rosbag2 目录路径（默认 ./outputs/camera_vivetracker_<年月日_时分秒>）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="输出目录已存在且非空时覆盖重建",
    )
    parser.add_argument(
        "--rig-config",
        type=Path,
        default=None,
        help="rig 配置文件路径（默认 configs/rig.yaml）",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        help="选择 rig.yaml 中的相机名称（默认取 recording.cameras[0]）",
    )
    parser.add_argument(
        "--camera-device",
        type=str,
        default=None,
        help="覆盖相机设备编号或路径（如 0 或 /dev/video0）",
    )
    parser.add_argument("--width", type=int, default=None, help="覆盖相机宽度（像素）")
    parser.add_argument("--height", type=int, default=None, help="覆盖相机高度（像素）")
    parser.add_argument("--fps", type=int, default=None, help="覆盖相机帧率（Hz）")
    parser.add_argument("--fourcc", type=str, default=None, help="覆盖像素格式（仅支持 MJPG）")
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="CompressedImage JPEG 压缩质量（1-100，默认 95）",
    )
    parser.add_argument(
        "--tracker-serial",
        type=str,
        default=None,
        help="指定 Vive Tracker 序列号（默认自动绑定唯一接入设备）",
    )
    parser.add_argument(
        "--survive-configfile",
        type=Path,
        default=None,
        help="可选 libsurvive 基站配置文件路径（默认 configs/calibration/lighthouse_config.json）",
    )
    frame_group = parser.add_mutually_exclusive_group()
    frame_group.add_argument(
        "--survive-frame",
        type=Path,
        default=None,
        help="可选 libsurvive 桌面帧文件路径（存在默认 desk.frame 时自动加载）",
    )
    frame_group.add_argument(
        "--no-survive-frame",
        action="store_true",
        help="忽略自动探测的 desk.frame，保持输出原始 libsurvive 世界坐标",
    )
    parser.add_argument(
        "--image-topic",
        type=str,
        default=DEFAULT_IMAGE_TOPIC,
        help=f"压缩图像 topic 名称（默认 {DEFAULT_IMAGE_TOPIC}）",
    )
    parser.add_argument(
        "--image-frame-id",
        type=str,
        default=DEFAULT_IMAGE_FRAME_ID,
        help=f"图像消息 header.frame_id（默认 {DEFAULT_IMAGE_FRAME_ID}）",
    )
    parser.add_argument(
        "--pose-topic",
        type=str,
        default=DEFAULT_POSE_TOPIC,
        help=f"Tracker 位姿 topic 名称（默认 {DEFAULT_POSE_TOPIC}）",
    )
    parser.add_argument(
        "--pose-frame-id",
        type=str,
        default=None,
        help=(
            f"位姿消息 header.frame_id（未加载桌面帧默认 {DEFAULT_POSE_FRAME_ID}，"
            f"加载后默认 {DEFAULT_TABLE_POSE_FRAME_ID}）"
        ),
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="可选录制时长（秒），开始录制后到达指定时长自动停止",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="关闭 Rerun 实时预览窗口",
    )
    parser.add_argument(
        "--auto-start",
        action="store_true",
        help="跳过待机等待，启动后立即开始录制 MCAP",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """``handumi mcap`` 命令入口。"""
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    rig_explicit = any(
        item == "--rig-config" or item.startswith("--rig-config=") for item in raw_argv
    )
    try:
        settings = resolve_capture_settings(args, rig_explicit=rig_explicit)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    try:
        summary = run_mcap_capture(settings)
    except (FileExistsError, OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc

    if summary is None:
        print("已取消录制，未写入任何 MCAP 文件。")
        return

    duration_s = summary.duration_ns / 1e9
    img_rate = summary.image_count / duration_s if duration_s > 0 else 0.0
    pose_rate = summary.pose_count / duration_s if duration_s > 0 else 0.0
    print(f"MCAP 录制完成：{summary.output_dir}")
    print(f"  MCAP 文件: {summary.mcap_path}")
    print(f"  元数据文件: {summary.metadata_path}")
    print(f"  有效时长: {duration_s:.3f} s")
    print(f"  图像消息 ({settings.image_topic}): {summary.image_count} 条 ({img_rate:.2f} Hz)")
    print(f"  位姿消息 ({settings.pose_topic}): {summary.pose_count} 条 ({pose_rate:.2f} Hz)")


if __name__ == "__main__":
    main()
