"""Vive UMI 原始录制命令，在线只保存相机与 Tracker 的采样。"""

from __future__ import annotations

import argparse
import signal
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from handumi.calibration.umi import v4l2_timing, verify
from handumi.cameras.v4l2 import V4L2MjpegCamera
from handumi.config import DEFAULT_RIG_CONFIG
from handumi.dataset.umi_raw import (
    FPS,
    RAW_SCHEMA,
    RawEpisode,
    frame_discontinuity,
    load_episodes,
    load_info,
    recording_lock,
    write_json,
)
from handumi.scripts._umi_session import calibration_paths, resolve_umi_table_source, umi_runtime_options
from handumi.scripts.umi_capture import (
    _default_record_output_dir,
    _load_table_from_robot_base,
    keyboard,
    load_session,
    make_umi_tracker,
    metadata,
)
from handumi.tracking.battery import TrackerBatteryMonitor, format_terminal_alert
from handumi.tracking.vive import ViveTrackingProvider

if TYPE_CHECKING:
    from handumi.scripts._umi_raw_preview import RawPreview


def _record_loop(
    root: Path, args: argparse.Namespace, camera: V4L2MjpegCamera,
    tracker: ViveTrackingProvider, offset_ns: int, read_key: Callable[[], str],
    preview: RawPreview | None, low_battery: int,
) -> None:
    """以空格或回车开始、保存，后台封口期间持续消费相机及尾部追踪样本。"""
    episodes = load_episodes(root)
    ids = [row["episode_index"] for row in episodes]
    existing_saved = sum(row["status"] == "complete" for row in episodes)
    index = max(ids, default=-1) + 1
    pad_ns = abs(offset_ns) + 50_000_000
    saved = 0
    last_camera = time.monotonic_ns()
    previous = None
    episode = None
    finish_at = None
    track_cursor = 0
    exit_requested = False
    interrupted = False
    battery = TrackerBatteryMonitor(low_threshold_percent=low_battery)
    battery_check_at = 0

    def interrupt(signum, stack_frame) -> None:
        """让主循环处理 Ctrl+C，避免打断写盘收尾。"""
        nonlocal interrupted
        interrupted = True

    old_handler = signal.signal(signal.SIGINT, interrupt)
    print("空格或回车开始或保存，Esc 取消或退出。夹爪在离线转换时计算。", flush=True)
    try:
        while True:
            frame = camera.read()
            now = time.monotonic_ns()
            if frame is not None:
                last_camera = now
            if tracker.error is not None:
                raise RuntimeError("Vive 追踪线程失败") from tracker.error
            if now >= battery_check_at:
                alert = battery.evaluate(tracker.battery(), now_s=now / 1e9)
                if alert is not None:
                    print(format_terminal_alert(alert), flush=True)
                battery_check_at = now + 1_000_000_000
            key = read_key()
            if key in ("\r", "\n"):
                key = " "
            if interrupted:
                key, interrupted = "\x03", False
            if episode is not None and episode.done.is_set():
                episode.wait()
                result = episode.result or {}
                if episode.error is not None:
                    print(f"写入失败，保留已写数据：{episode.error}", flush=True)
                    if not result:
                        raise episode.error
                if result:
                    print(f"Episode {index} | {result['status']} | {result['length']} 帧 | "
                          f"{result['capture_fps']:.2f} FPS | {result['reason']}", flush=True)
                if result.get("status") == "complete":
                    saved += 1
                index += 1
                episode, previous, finish_at = None, None, None
                if exit_requested or (args.num_episodes and saved >= args.num_episodes):
                    return
                if key == " ":
                    key = ""
            if key in ("\x03", "\x1b"):
                if episode is None:
                    return
                if finish_at is not None or episode.done.is_set():
                    exit_requested = True
                else:
                    episode.seal(discard=True)
                    finish_at = now
                    exit_requested = key == "\x03"
            elif key == " " and finish_at is None:
                if episode is None:
                    if frame is None or not tracker.latest().right_tracked:
                        print("待录制：需要相机画面和有效的 Vive 追踪。", flush=True)
                    else:
                        episode = RawEpisode(root, index, size=(camera.width, camera.height), task=args.task)
                        previous = None
                        track_cursor = frame.capture_time_ns - pad_ns
                        print(f"开始录制 episode {index}", flush=True)
                else:
                    finish_at = now + pad_ns
                    print(f"保存 episode {index}，等待 Tracker 尾部样本和原始写盘完成。", flush=True)
            if episode is not None and episode.accepting:
                recording = finish_at is None
                reason = ""
                if recording and frame is not None and previous is not None:
                    reason = frame_discontinuity(previous, frame)
                if recording and now - last_camera > 1_000_000_000:
                    reason = "相机停帧超过一秒"
                if reason:
                    episode.seal(reason)
                    finish_at = now
                else:
                    events = tracker.events_since(track_cursor)
                    if events or (recording and frame is not None):
                        if episode.put(frame if recording else None, events):
                            if events:
                                track_cursor = events[-1].pc_monotonic_ns
                            if recording and frame is not None:
                                previous = frame
                        elif not episode.done.is_set():
                            episode.seal("原始写盘队列已满")
                            finish_at = now
                    if finish_at is not None and now >= finish_at:
                        episode.seal()
            if preview is not None and frame is not None:
                preview.put(
                    frame, tracker, episode is not None and finish_at is None,
                    saved_episodes=existing_saved + saved,
                    saving=episode is not None and finish_at is not None,
                )
    except BaseException as error:
        if episode is not None:
            episode.seal(str(error) or type(error).__name__)
        raise
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if episode is not None:
            episode.seal()
            episode.wait()


def _check_destination(root: Path, resume: bool, info: dict) -> None:
    """预演和实录使用同一检查，保护任何已有的非录制数据。"""
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError(f"录制目标需要是普通目录：{root}")
    if resume:
        if load_info(root) != info:
            raise ValueError("续录要求任务、仓库标识和标定快照一致")
    elif root.exists() and any(path.name != ".record.lock" for path in root.iterdir()):
        raise ValueError(f"输出目录已有数据：{root}。请选择新目录，或对原始录制使用 --resume")


def main(argv: list[str] | None = None) -> None:
    """校验录制配置并进入原始采集会话，预演阶段只读取配置。"""
    parser = argparse.ArgumentParser(prog="handumi record --device vive", description=__doc__)
    parser.add_argument("--device", choices=["vive"], default="vive")
    parser.add_argument("--side", choices=["right"], default="right")
    parser.add_argument("--fps", type=int, choices=[FPS], default=FPS)
    for flag in ("calibration", "session-calibration", "survive-frame", "survive-configfile",
                 "rig-config", "output-dir"):
        parser.add_argument(f"--{flag}", type=Path)
    parser.add_argument("--repo-id", default="crystal/umi")
    parser.add_argument("--task", default="pick and place")
    parser.add_argument("--num-episodes", type=int, default=0)
    parser.add_argument("--low-battery-percent", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args(argv)
    if args.resume and args.output_dir is None:
        parser.error("--resume 需要指定 --output-dir")
    if args.num_episodes < 0:
        parser.error("--num-episodes 必须为非负整数")
    explicit_session = args.session_calibration is not None
    explicit_frame = args.survive_frame is not None
    try:
        args.calibration, args.session_calibration = calibration_paths(args)
        configfile, low_battery = umi_runtime_options(args)
        snapshot = verify(yaml.safe_load(args.calibration.read_text()), require_time=True)
        offset_ns, timestamp_source = v4l2_timing(snapshot)
        if snapshot["fps"] != FPS or snapshot["fourcc"] != "MJPG":
            raise ValueError("Vive 原始录制要求标定配置为 30 FPS MJPG")
        session, desk_frame = resolve_umi_table_source(
            args, snapshot, required=True, explicit_session=explicit_session,
            explicit_frame=explicit_frame, session_loader=load_session,
        )
        root = args.output_dir or _default_record_output_dir()
        info = {
            "format": RAW_SCHEMA, "fps": FPS, "repo_id": args.repo_id, "task": args.task,
            "handumi": {"recording_device": "vive", "capture_schema": RAW_SCHEMA},
            "conversion_metadata": metadata(snapshot, session, desk_frame),
        }
        _check_destination(root, args.resume, info)
    except (OSError, TypeError, ValueError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Vive 原始录制目录 {root}", flush=True)
    if args.dry_run:
        return

    try:
        root.mkdir(parents=True, exist_ok=True)
        with recording_lock(root, recording=True), ExitStack() as stack:
            _check_destination(root, args.resume, info)
            read_key = stack.enter_context(keyboard())
            camera = stack.enter_context(V4L2MjpegCamera(snapshot["camera_device"],
                                                         *snapshot["resolution"], FPS))
            if camera.read(timeout_s=2) is None:
                raise ValueError("相机未提供带单调时间戳的原始画面")
            if camera.timestamp_source != timestamp_source:
                raise ValueError(
                    f"V4L2 时间戳来源 {camera.timestamp_source} 与标定 {timestamp_source} 不符，"
                    "请重新运行 handumi calibrate umi time"
                )
            tracker = make_umi_tracker(
                snapshot, session=session, survive_frame=desk_frame.path if desk_frame else None,
                survive_configfile=configfile,
            )
            tracker.start()
            stack.callback(tracker.stop)
            if not args.resume:
                write_json(root / "meta/info.json", info)
            preview = None
            if not args.no_preview:
                from handumi.scripts._umi_raw_preview import RawPreview

                try:
                    base = _load_table_from_robot_base(args.rig_config or DEFAULT_RIG_CONFIG) if desk_frame else None
                    preview = stack.enter_context(RawPreview(
                        camera.buffer_capacity, output_dir=root, repo_id=args.repo_id, task=args.task,
                        low_battery_percent=low_battery, table_from_robot_base=base,
                    ))
                except OSError as error:
                    print(f"Rerun 预览未能启动：{error}", flush=True)
            _record_loop(root, args, camera, tracker, offset_ns, read_key, preview, low_battery)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
