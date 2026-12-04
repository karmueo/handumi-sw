"""提供 UMI 时间、外参与桌面标定，并保存桌面采集诊断。"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import yaml

from handumi.calibration.control_tcp import ControllerTcpCalibration
from handumi.calibration.umi import V4L2_TIMESTAMP_SOURCES, transform, verify
from handumi.calibration.umi_table import board_from_table, solve_table, verify_table
from handumi.calibration.umi_time import detect_board_details, solve_time
from handumi.calibration.umi_vive_tcp import DEFAULT_IMAGE_TOPIC, DEFAULT_MIN_FRAMES
from handumi.calibration.vive_frame import frame_from_points, load_desk_frame, save_desk_frame
from handumi.cameras.base import CameraFrameUnavailable
from handumi.cameras.v4l2 import V4L2MjpegCamera
from handumi.scripts._umi_session import (
    DEFAULT_TRACKER_CAMERA,
    atomic_write_yaml,
    calibration_paths,
    load_session,
    save_session,
    survive_frame_path,
    umi_runtime_options,
    vive_table_height_m,
)
from handumi.scripts._umi_table_diagnostics import TableDiagnostics
from handumi.scripts._umi_table_sampling import (
    CURRENT_VIEW_COMPLETE,
    STATIONARY_POSITION_M,
    STATIONARY_ROTATION_DEG,
    STATIONARY_WINDOW_S,
    TABLE_TARGET_VIEWS,
    StationaryViewCapture,
    TrackerJournal,
    image_quality,
    stationary,
)
from handumi.scripts._umi_vive_tcp_cmd import (
    _log_vive_tcp_frames_3d,
    collect_vive_tcp_camera,
    vive_tcp_command,
)
from handumi.scripts.umi_capture import NativeUmi, make_umi_tracker
from handumi.tracking.battery import format_battery_short
from handumi.tracking.vive import ViveTrackingProvider
from handumi.visualize.rerun_viewer import open_managed_rerun


def board_preview(rgb, markers, accepted, frame_count, remaining, *, reasons=None):
    """在图像副本上绘制本帧标签、观测状态和剩余时间，不修改原始采集图像。"""
    canvas = rgb.copy()
    color = (60, 255, 60) if accepted else (255, 210, 0)
    for tag_id, corners in markers:
        polygon = np.rint(corners).astype(np.int32)
        cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
        for point in polygon:
            cv2.circle(canvas, tuple(point), 3, color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(tag_id),
            tuple(polygon[0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    status = "OBSERVATION ACCEPTED" if accepted else "NO OBSERVATION"
    if reasons:
        status = ", ".join(reasons)
    lines = (
        f"AprilGrid: {status}",
        f"Tags: {len(markers)} (need >=6)  Frames: {frame_count}  "
        f"Remaining: {max(0, remaining):.1f}s",
    )
    # OpenCV 使用英文文本，避免依赖系统中文字库。
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, 58), (0, 0, 0), -1)
    for index, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (8, 21 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def table_preview(rgb, markers, view_capture):
    """在图像副本上绘制标定板轮廓、标签及简化英文状态，不写入原始图像。

    Args:
        rgb: 相机采集的 RGB 原图。
        markers: 当前帧检测到的标签 ID 与角点。
        view_capture: 维护当前视角和完成进度的停稳采集状态。

    Returns:
        带标注的新图像；原图保持不变。
    """
    canvas = rgb.copy()
    complete = view_capture.status == CURRENT_VIEW_COMPLETE
    color = (60, 255, 60) if complete else (255, 210, 0)
    for tag_id, corners in markers:
        polygon = np.rint(corners).astype(np.int32)
        cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
        for point in polygon:
            cv2.circle(canvas, tuple(point), 3, color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(tag_id),
            tuple(polygon[0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    lines = (view_capture.status, view_capture.progress_text)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, 58), (0, 0, 0), -1)
    for index, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (8, 21 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def collect(
    snapshot: dict,
    duration: float,
    *,
    preview: bool = True,
    survive_configfile: Path | None = None,
) -> dict:
    """采集指定秒数的 V4L2 标定观测和 Tracker 时间线，并记录驱动取戳点。"""
    fps = int(snapshot["fps"])
    if fps != snapshot["fps"] or snapshot["fourcc"] != "MJPG":
        raise ValueError("V4L2 时间标定要求 MJPG 和整数帧率")
    fx, fy, cx, cy = snapshot["intrinsics"]
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    distortion = np.array(snapshot["distortion"], float)
    times, observations, tracks = [], [], {}
    previous = None
    viewer = None
    timestamp_source = None
    try:
        if preview:
            viewer = open_managed_rerun("handumi_umi_time_calibration")
        native_kwargs = (
            {"survive_configfile": survive_configfile}
            if survive_configfile is not None
            else {}
        )
        with ExitStack() as stack:
            camera = stack.enter_context(
                V4L2MjpegCamera(snapshot["camera_device"], *snapshot["resolution"], fps)
            )
            tracker = make_umi_tracker(snapshot, **native_kwargs)
            tracker.start()
            stack.callback(tracker.stop)
            end = time.monotonic() + duration
            print("固定 AprilGrid，保持可见并进行变速、多轴平移和旋转。")
            while time.monotonic() < end:
                frame = camera.read()
                if frame is not None and frame.sequence != previous:
                    previous = frame.sequence
                    if frame.sequence % 2 == 0:
                        bgr = cv2.imdecode(np.frombuffer(frame.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if bgr is None:
                            raise ValueError(f"无法解码 V4L2 相机帧 {frame.sequence}")
                        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        found, markers = detect_board_details(
                            image, matrix, distortion
                        )
                        stamp_s = frame.capture_time_ns / 1e9
                        if found is not None:
                            times.append(stamp_s)
                            observations.append([part.tolist() for part in found])
                        if viewer is not None:
                            annotated = board_preview(
                                image,
                                markers,
                                found is not None,
                                len(observations),
                                end - time.monotonic(),
                            )
                            viewer.set_time("capture", duration=stamp_s)
                            viewer.log(
                                "calibration/camera",
                                viewer.Image(annotated).compress(jpeg_quality=75),
                            )
                with tracker._lock:
                    for sample in tracker._history:
                        tracks[sample.pc_monotonic_ns] = (
                            sample.right_controller_pose.tolist(),
                            sample.right_tracked,
                        )
            timestamp_source = camera.timestamp_source
            if timestamp_source is None:
                raise ValueError("V4L2 相机未返回带采集时间戳的帧")
    finally:
        if viewer is not None:
            viewer.disconnect()
    stamps = sorted(tracks)
    return {
        "capture_backend": "v4l2",
        "timestamp_source": timestamp_source,
        "camera_times": times,
        "observations": observations,
        "tracker_times": [stamp / 1e9 for stamp in stamps],
        "tracker_poses": [tracks[stamp][0] for stamp in stamps],
        "tracker_valid": [tracks[stamp][1] for stamp in stamps],
    }


def collect_table(
    snapshot,
    duration=None,
    *,
    preview=True,
    diagnostics=None,
    warmup_s=5.0,
    require_stationary=False,
    target_views=None,
    survive_configfile=None,
):
    """采集同步 Tracker/AprilGrid 对；目标视角收满后自动结束。

    Args:
        snapshot: 已验证的 UMI 标定快照。
        duration: 计时采集时长；target_views 非空时忽略，可为 None。
        preview: 是否启动 Rerun 实时预览。
        diagnostics: 可选的逐帧诊断记录器。
        warmup_s: 开始计数前的预热秒数。
        require_stationary: 是否按停稳视角收帧。
        target_views: 可选的目标独立视角数；仅 table 传入 15。

    Returns:
        包含观测、Tracker 原始时间线和采样策略的采集数据。
    """
    if target_views is not None and (
        not isinstance(target_views, int) or target_views < 1
    ):
        raise ValueError("目标视角数必须为正整数")
    if target_views is not None and not require_stationary:
        raise ValueError("目标视角数需要启用停稳采集")
    if target_views is None and (
        duration is None or not np.isfinite(duration) or duration < 0
    ):
        raise ValueError("计时采集需要非负有限时长")
    fx, fy, cx, cy = snapshot["intrinsics"]
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    distortion = np.array(snapshot["distortion"], float)
    data = {
        "camera_times": [], "observations": [], "tracker_poses": [],
    }
    if diagnostics is not None:
        diagnostics.data = data
    data["sampling_policy"] = {
        "warmup_s": warmup_s, "require_stationary": require_stationary,
        "target_views": target_views, "end_reason": None,
        "stationary_window_s": STATIONARY_WINDOW_S,
        "position_span_m": STATIONARY_POSITION_M,
        "rotation_span_deg": STATIONARY_ROTATION_DEG, "single_frame_median_px": 1.0,
        "single_frame_p95_px": 2.0,
    }
    view_capture = (
        (
            StationaryViewCapture(target_views=target_views)
            if target_views is not None
            else StationaryViewCapture()
        )
        if require_stationary else None
    )
    if view_capture is not None:
        data["sampling_policy"]["frames_per_view"] = view_capture.frames_per_view
    journal = TrackerJournal(data, diagnostics)
    viewer = None
    previous = None
    try:
        if preview:
            viewer = open_managed_rerun("handumi_umi_table_calibration")
            if require_stationary:
                import rerun.blueprint as rrb

                viewer.send_blueprint(rrb.Blueprint(rrb.Vertical(
                    rrb.TextDocumentView(origin="/calibration/status", name="Table calibration status"),
                    rrb.Spatial2DView(origin="/calibration/camera", name="Calibration camera"),
                    row_shares=[1, 3],
                )), make_active=True, make_default=True)
                initial_status = (
                    f"# CAPTURING\n\n{view_capture.progress_text}"
                    if target_views is not None
                    else "# PREPARING STATIONARY CAPTURE\n\n"
                    "After warmup, hold roughly steady until VIEW COMPLETE appears."
                )
                viewer.log("calibration/status", viewer.TextDocument(
                    initial_status,
                    media_type="text/markdown",
                ))
        native_kwargs = (
            {"survive_configfile": survive_configfile}
            if survive_configfile is not None
            else {}
        )
        with NativeUmi(snapshot, **native_kwargs) as devices:
            ready = time.monotonic() + warmup_s
            end = None if target_views is not None else ready + duration
            if target_views is not None:
                print(
                    f"预热 {warmup_s:g} 秒；随后换视角并保持大致稳定，"
                    f"每个视角收满 {view_capture.frames_per_view} 帧合格观测；"
                    f"完成 {target_views} 个独立视角后自动结束，不使用 --duration。"
                )
            elif require_stationary:
                print(f"预热 {warmup_s:g} 秒；随后换视角并保持大致稳定，轻微手抖允许；每个视角收满 15 帧后提示完成。")
            else:
                print(f"预热 {warmup_s:g} 秒；随后手持缓慢移动相机，连续采样，无需停稳。")
            print("将 AprilGrid 平放并固定：IDs 0–5 靠近自己且从左到右递增。")
            if target_views is not None:
                print(
                    f"依次覆盖 {target_views} 个不同视角；相对所有已完成视角"
                    "至少移动 5 cm 或旋转 10°。"
                )
            else:
                print("缓慢移动相机覆盖至少四个视角，间距至少 5 cm 或角度至少 10°。")
            wait_deadline: float | None = None
            while end is None or time.monotonic() < end:
                history = journal.drain(devices.tracker)
                if devices.tracker.error is not None:
                    raise RuntimeError("Vive 采集失败") from devices.tracker.error
                target = time.monotonic_ns() - 150_000_000
                try:
                    frame, corrected = devices.sample_camera_at(target)
                except CameraFrameUnavailable as exc:
                    now_s = time.monotonic()
                    if wait_deadline is None:
                        wait_deadline = now_s + 5.0
                    if now_s > wait_deadline:
                        raise RuntimeError("5 秒内相机未提供画面，请检查 USB 连接") from exc
                    time.sleep(0.01)
                    continue
                if frame.sequence == previous:
                    time.sleep(0.005)
                    continue
                previous = frame.sequence
                tracking = devices.tracker.sample_at(corrected)
                detection_started = time.monotonic_ns()  # 检测前帧龄不含角点计算耗时。
                detection = {}  # 检测器原始标签数和被拒候选数，仅写入诊断。
                found, markers = detect_board_details(
                    frame.image, matrix, distortion, stats=detection
                )
                checked_at = time.monotonic_ns()
                frame_age = checked_at - frame.capture_time_ns
                pairing_error = corrected - target
                rejected_reasons = []  # 保留所有拒绝原因，不改变原有验收条件。
                if found is None:
                    rejected_reasons.append("board_not_found_or_pnp_failed")
                if not tracking.right_tracked:
                    rejected_reasons.append("tracker_unavailable")
                if not 0 <= frame_age <= 350_000_000:
                    rejected_reasons.append("frame_age_out_of_range")
                if abs(pairing_error) > 60_000_000:
                    rejected_reasons.append("pairing_error_too_large")
                quality = image_quality(found, matrix, distortion)
                if quality is not None and (not np.isfinite(quality).all() or quality[0] > 1 or quality[1] > 2):
                    rejected_reasons.append("single_frame_quality_failed")
                if warmup_s and time.monotonic() < ready:
                    rejected_reasons.append("warming_up")
                accepted = not rejected_reasons
                if view_capture is not None:
                    stable = stationary(history, corrected)
                    accepted = view_capture.update(
                        tracking.right_device_controller_pose, stable, rejected_reasons
                    )
                    if not accepted and not rejected_reasons:
                        rejected_reasons.append("view_complete" if stable else "not_stationary")
                if accepted:
                    data["camera_times"].append(frame.capture_time_ns / 1e9)
                    data["observations"].append([part.tolist() for part in found])
                    data["tracker_poses"].append(tracking.right_device_controller_pose.tolist())
                if diagnostics is not None:
                    image_path = diagnostics.save_frame_image(frame, len(markers))
                    diagnostics.record_frame({
                        "sequence": int(frame.sequence),
                        "capture_time_ns": int(frame.capture_time_ns),
                        "corrected_time_ns": int(corrected),
                        "target_time_ns": int(target),
                        "tag_ids": [int(tag_id) for tag_id, _ in markers],
                        "tag_count": len(markers),
                        "aruco_tag_count": detection.get("aruco_tag_count"),
                        "rejected_candidate_count": detection.get("rejected_candidate_count"),
                        "image": image_path,
                        "single_frame_error_px": quality,
                        "tracker_valid": bool(tracking.right_tracked),
                        "accepted": accepted,
                        "rejected_reasons": rejected_reasons,
                        "detection_ms": (checked_at - detection_started) / 1e6,
                        "frame_age_before_ms": (detection_started - frame.capture_time_ns) / 1e6,
                        "frame_age_after_ms": frame_age / 1e6,
                        "pairing_error_ms": pairing_error / 1e6,
                    }, found, tracking)
                if viewer is not None:
                    if target_views is not None:
                        viewer.log("calibration/status", viewer.TextDocument(
                            view_capture.markdown(),
                            media_type="text/markdown",
                        ))
                        viewer.log("calibration/camera", viewer.Image(table_preview(
                            frame.image, markers, view_capture,
                        )).compress(jpeg_quality=75))
                    else:
                        if view_capture is not None:
                            viewer.log("calibration/status", viewer.TextDocument(
                                view_capture.markdown(end - time.monotonic()),
                                media_type="text/markdown",
                            ))
                        viewer.log("calibration/camera", viewer.Image(board_preview(
                            frame.image, markers, accepted, len(data["observations"]),
                            end - time.monotonic(),
                            reasons=rejected_reasons,
                        )).compress(jpeg_quality=75))
                # 最后一帧已写入观测、诊断和 15/15 预览后再退出采集。
                if view_capture is not None and view_capture.target_reached:
                    data["sampling_policy"]["end_reason"] = "target_views_reached"
                    break
            else:
                data["sampling_policy"]["end_reason"] = "duration_elapsed"
            journal.drain(devices.tracker)
    finally:
        if view_capture is not None:
            data["sampling_policy"]["completed_views"] = len(view_capture.completed)
        if "devices" in locals():
            journal.drain(devices.tracker)
        if viewer is not None:
            viewer.disconnect()
    return data


def _format_camera_device(device: int | str) -> str:
    """将整数索引或设备路径格式化为便于阅读的相机描述。"""
    if isinstance(device, int):
        return f"ID={device}（/dev/video{device}）"
    return f"路径={device}"


def table_command(args, snapshot):
    """求解新会话或独立复验；验证中断/失败立即使已有会话不可用于录制。"""
    if args.command == "table":
        if args.board_height_m is None:
            raise ValueError("table 必须显式指定 --board-height-m（板面距真实桌面的米制高度）")
        board_from_table(args.board_height_m)
        session = None
    else:
        session = load_session(args.session_calibration, snapshot, require_verified=False)
        session["verification"] = {"accepted": False, "reason": "独立验证尚未完成"}
        save_session(args.session_calibration, session)
    print(f"实际标定文件：{getattr(args, 'calibration', None)}；桌面文件：{args.session_calibration.resolve()}")
    print(
        f"相机：{_format_camera_device(snapshot['camera_device'])}；"
        f"Tracker：自动绑定单台 Vive Tracker；分辨率：{snapshot['resolution']}；帧率：{snapshot['fps']}"
    )
    print(f"实际时间偏移：{snapshot['time']['offset_s'] * 1000:.6f} ms；采用方式：{snapshot['time'].get('acceptance', 'automatic')}")
    diagnostics = TableDiagnostics(args, snapshot, session)
    error = None  # 保留原始异常，避免诊断写入失败覆盖真正的标定错误。
    try:
        collect_kwargs = dict(
            preview=not args.no_preview,
            diagnostics=diagnostics,
            require_stationary=(
                True if args.command == "table"
                else bool(getattr(args, "stationary", False))
            ),
            target_views=(
                TABLE_TARGET_VIEWS if args.command == "table" else None
            ),
        )
        if getattr(args, "survive_configfile", None) is not None:
            collect_kwargs["survive_configfile"] = args.survive_configfile
        data = collect_table(
            snapshot,
            None if args.command == "table" else getattr(args, "duration", None),
            **collect_kwargs,
        )
        diagnostics.data = data
        if args.command == "table":
            session = solve_table(data, snapshot, args.board_height_m)
        else:
            session["verification"] = verify_table(data, snapshot, session)
        save_session(args.session_calibration, session)
    except BaseException as exc:
        error = exc
        if args.command == "verify-table":
            session["verification"] = {"accepted": False, "reason": str(exc) or type(exc).__name__}
            save_session(args.session_calibration, session)
        raise
    finally:
        try:
            diagnostics.finish(session=session, error=error)
            capture_output = getattr(args, "capture_output", None)
            if capture_output is not None and diagnostics.data is not None:
                capture_output.parent.mkdir(parents=True, exist_ok=True)
                capture_output.write_text(json.dumps(diagnostics.data), encoding="utf-8")
        except OSError as diagnostic_error:
            message = f"桌面诊断保存不完整：{diagnostic_error}"
            if error is not None:
                error.add_note(message)
            print(message, flush=True)
    print(f"桌面会话已保存：{args.session_calibration}")
    if args.command == "table":
        print("请保持标定板固定，再运行 handumi calibrate umi verify-table 独立验证。")
    else:
        print("桌面独立验证通过；移走板后可录制。Lighthouse 基站标定变化时需重新放板复验。")


def _create_vive_frame_tracker(
    *,
    survive_configfile: Path | None = None,
    frame_file: Path | None = None,
) -> ViveTrackingProvider:
    """创建仅用于桌面三点标定或坐标核对的原生 Vive Tracker 实例。"""
    identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    calibration = ControllerTcpCalibration(identity, identity)
    return ViveTrackingProvider(
        None,
        calibration,
        configfile=survive_configfile,
        frame_file=frame_file,
        lock_scene=True,
    )


def _sample_stable_tracker_point(
    tracker,
    *,
    duration_s: float = 1.0,
    min_samples: int = 10,
    timeout_s: float = 15.0,
) -> tuple[np.ndarray, int]:
    """在按下回车后采集约 1 秒的新增有效 Tracker 位姿并返回三维位置均值与帧数。"""
    existing = tracker.samples_since(0)
    last_sequence = existing[-1].sequence if existing else 0
    deadline = time.monotonic() + timeout_s
    sample_until: float | None = None
    positions: list[np.ndarray] = []

    while time.monotonic() < deadline:
        if getattr(tracker, "error", None) is not None:
            raise RuntimeError("Vive Tracker 采集失败") from tracker.error
        fresh = tracker.samples_since(last_sequence)
        if fresh:
            for item in fresh:
                last_sequence = max(last_sequence, int(item.sequence))
                pos = np.asarray(item.right_device_controller_pose[:3], dtype=np.float64)
                if pos.shape == (3,) and np.isfinite(pos).all():
                    positions.append(pos)
            now = time.monotonic()
            if positions and sample_until is None:
                sample_until = now + duration_s
            if sample_until is not None and len(positions) >= min_samples and now >= sample_until:
                return np.mean(positions, axis=0), len(positions)
        time.sleep(0.005)

    raise RuntimeError("未采集到稳定的 Vive Tracker 位姿流，请检查 Lighthouse 基站供电与视野遮挡")


def vive_table_command(args, *, input_fn=None) -> Path:
    """交互式采集 O / +X / +Y 三点并保存与 libsurvive 兼容的 desk.frame 文件。"""
    read_input = input if input_fn is None else input_fn
    height_m, height_source = vive_table_height_m(args)
    target_path = Path(args.output).expanduser() if args.output is not None else survive_frame_path(args)
    print(f"Vive 三点法桌面标定输出路径：{target_path}")
    print(f"采样离桌高度 h = {height_m:.4f} m（{height_m * 1000:.1f} mm，来源：{height_source}）")
    print("标定期间将锁定 libsurvive 场景，无需相机或 AprilGrid 标定板。")

    marks = (
        ("原点标记 (O)", "O"),
        ("+X 方向标记 (X，从 O 平行桌前边向右)", "X"),
        ("+Y 一侧标记 (Y，从 O 朝桌内侧)", "Y"),
    )
    tracker = _create_vive_frame_tracker(
        survive_configfile=getattr(args, "survive_configfile", None),
        frame_file=None,
    )
    points: list[np.ndarray] = []
    tracker.start()
    try:
        for prompt_label, short_label in marks:
            try:
                read_input(f"请将 UMI 放平到桌面，使 Vive Tracker 对准{prompt_label}，稳住后按回车采集...")
            except EOFError as exc:
                raise RuntimeError("标准输入已结束，未能完成全部三个参考点采集") from exc
            point, count = _sample_stable_tracker_point(tracker)
            points.append(point)
            print(
                f"已采集 {short_label}：({point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f}) m（{count} 帧均值）",
                flush=True,
            )
    finally:
        tracker.stop()

    pos_xyz, quat_wxyz = frame_from_points(points[0], points[1], points[2], height_m=height_m)
    saved_path = save_desk_frame(target_path, pos_xyz, quat_wxyz)
    print(f"Vive 桌面坐标系已保存：{saved_path}")
    print(
        f"下一步请运行 handumi calibrate umi verify-vive-table 核对三点坐标"
        f"（放平放回 O/X/Y 时 z_m 应接近 {height_m:.4f} m）。"
    )
    session_path = getattr(args, "session_calibration", None)
    if session_path is not None and Path(session_path).exists():
        print(
            f"注意：检测到已有 AprilGrid 桌面会话 {session_path}。"
            f"为避免冲突，请删除该旧会话文件，或在运行时显式传入 --survive-frame {saved_path}。"
        )
    return saved_path


def verify_vive_table_command(args, *, max_iterations: int | None = None) -> None:
    """加载 desk.frame 并实时打印桌面坐标系下的 Tracker 位姿，便于放回三点人工核对。"""
    frame_path = survive_frame_path(args)
    desk = load_desk_frame(frame_path)
    height_m, height_source = vive_table_height_m(args)
    print(f"已加载桌面坐标系：{desk.path}")
    print(f"参考放平高度 h = {height_m:.4f} m（{height_m * 1000:.1f} mm，来源：{height_source}）")
    print(
        f"请将 UMI 放平并依次放回 O / X / Y 核对坐标（例如 40 cm 正交标记应接近 "
        f"(0, 0, {height_m:.3f})、(0.40, 0, {height_m:.3f})、(0, 0.40, {height_m:.3f})）；"
        "垂直抬起时 z_m 应增大。按 Ctrl+C 退出。"
    )
    print("time_s,serial,x_m,y_m,z_m,qw,qx,qy,qz,battery", flush=True)

    tracker = _create_vive_frame_tracker(
        survive_configfile=getattr(args, "survive_configfile", None),
        frame_file=desk.path,
    )
    tracker.start()
    iterations = 0
    try:
        while max_iterations is None or iterations < max_iterations:
            if getattr(tracker, "error", None) is not None:
                raise RuntimeError("Vive Tracker 采集失败") from tracker.error
            sample = tracker.latest()
            battery = tracker.battery()
            if sample.right_tracked and sample.right_pose_valid:
                pose = sample.right_device_controller_pose
                qx, qy, qz, qw = (float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6]))
                serial = battery.serial or "-"
                print(
                    f"{sample.device_time_ns / 1e9:.3f},{serial},"
                    f"{pose[0]:.4f},{pose[1]:.4f},{pose[2]:.4f},"
                    f"{qw:.5f},{qx:.5f},{qy:.5f},{qz:.5f},"
                    f"{format_battery_short(battery)}",
                    flush=True,
                )
            else:
                print("等待有效 Vive Tracker 位姿（请确认基站视野）...", flush=True)
            iterations += 1
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n已停止核对。", flush=True)
    finally:
        tracker.stop()


def import_tracker_camera_command(args) -> Path:
    """导入外部 Vive Tracker 与相机外参及时间偏移，并绑定写入 calibration.yaml。

    Args:
        args: 命令行参数对象，包含 ``input``（可选，默认 ``DEFAULT_TRACKER_CAMERA``）
            与解析后的 ``calibration`` 目标路径。

    Returns:
        已更新并完成完整校验的 ``calibration.yaml`` 路径。
    """
    source_path = (
        Path(args.input).expanduser()
        if args.input is not None
        else DEFAULT_TRACKER_CAMERA
    )
    if not source_path.exists():
        raise FileNotFoundError(
            f"未找到外部外参与时间标定文件 {source_path}；"
            "请确认文件已放置到位或通过 --input 指定路径"
        )
    external = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    if not isinstance(external, dict):
        raise ValueError(f"外部标定文件 {source_path} 顶层必须为 YAML 映射对象")
    if "tracker_camera" not in external:
        raise ValueError(f"外部标定文件 {source_path} 缺少 tracker_camera 字段")
    if "time" not in external:
        raise ValueError(f"外部标定文件 {source_path} 缺少 time 字段")

    raw_tracker_camera = transform(external["tracker_camera"])
    no_invert = bool(getattr(args, "no_invert", False))
    tracker_camera = (
        raw_tracker_camera if no_invert else transform(np.linalg.inv(raw_tracker_camera))
    )
    raw_time = external["time"]
    if (
        isinstance(raw_time, bool)
        or not isinstance(raw_time, (int, float))
        or not np.isfinite(float(raw_time))
    ):
        raise ValueError(f"外部标定文件 {source_path} 中的 time 必须为有限数值（单位：秒）")
    offset_s = float(raw_time)

    cli_source = getattr(args, "timestamp_source", None)
    yaml_source = external.get("timestamp_source")
    yaml_backend = external.get("capture_backend")
    if yaml_backend is not None and yaml_backend != "v4l2":
        raise ValueError("外部导入仅支持 V4L2 驱动时间戳（capture_backend 只能为 v4l2）")
    timestamp_source = cli_source if cli_source is not None else yaml_source
    if timestamp_source is None:
        raise ValueError(
            "外部导入必须声明 V4L2 驱动取戳来源（eof 或 soe）："
            "请在命令中附加 --timestamp-source <eof|soe>，或在外部 YAML 中提供 timestamp_source 字段"
        )
    if timestamp_source not in V4L2_TIMESTAMP_SOURCES:
        raise ValueError("timestamp_source 必须为 eof 或 soe")

    if not args.calibration.exists():
        raise FileNotFoundError(
            f"未找到 UMI 标定配置文件 {args.calibration}；"
            "请参考 configs/calibration/umi/example.yaml 创建后再继续"
        )
    raw_snapshot = yaml.safe_load(args.calibration.read_text(encoding="utf-8"))
    if not isinstance(raw_snapshot, dict):
        raise TypeError("UMI 标定配置必须为 YAML 映射对象")

    raw_snapshot["tracker_camera"] = tracker_camera.tolist()
    snapshot = verify(raw_snapshot, require_time=False)
    snapshot["time"] = {
        "acceptance": "external",
        "capture_backend": "v4l2",
        "timestamp_source": timestamp_source,
        "offset_s": offset_s,
    }
    snapshot = verify(snapshot, require_time=True)

    atomic_write_yaml(args.calibration, snapshot)

    print(f"已从 {source_path} 导入 tracker_camera 与时间偏移至 {args.calibration}")
    if no_invert:
        print("外参方向：已按 --no-invert 保留原始 T_tracker_cam（未求逆）。")
    else:
        print("外参方向：已将外部 T_cam_tracker 自动求逆转换为项目约定的 T_tracker_cam。")
    print(
        f"时间偏移：{offset_s:.9f} s（{offset_s * 1000:.3f} ms）；"
        f"采用方式：external；采集后端：v4l2 ({timestamp_source})"
    )
    print("完整 UMI 标定配置校验通过。若 tracker_tcp 由 tracker_camera 推算，请确认其已同步更新。")
    return args.calibration


def main(argv=None):
    """命令失败不覆盖原标定；仅通过质量门后保存新时间结果。"""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "import-tracker-camera：导入外部 tracker_camera.yaml 中的外参与时间偏移；"
            "vive-tcp：基于双 ArUco 标签观测与 T_u_tag_tcp.yaml 计算 Vive Tracker 到 TCP 外参；"
            "table：预热 5 秒后按停稳视角采集，每个视角 15 帧，"
            "完成 15 个独立视角后自动结束并忽略 --duration；"
            "verify-table 默认仍按 --duration 连续采集，可加 --stationary 启用停稳收帧。"
            "vive-table / verify-vive-table：纯 Vive Tracker 三点法标定与核对 desk.frame，无需相机。"
        ),
    )
    parser.add_argument(
        "command",
        choices=[
            "time",
            "import-tracker-camera",
            "vive-tcp",
            "table",
            "verify-table",
            "vive-table",
            "verify-vive-table",
        ],
    )
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--session-calibration", type=Path)
    parser.add_argument(
        "--survive-frame", type=Path,
        help="用于 verify-vive-table 的桌面帧文件路径（默认读取 rig.yaml 或 configs/calibration/umi/local/desk.frame）",
    )
    parser.add_argument(
        "--output", type=Path,
        help=(
            "用于 vive-table（输出 desk.frame，默认 configs/calibration/umi/local/desk.frame）"
            "或 vive-tcp（输出 tracker_tcp YAML，默认 configs/calibration/umi/local/tracker_tcp.yaml）"
        ),
    )
    parser.add_argument(
        "--u-tag-tcp",
        type=Path,
        default=None,
        help="仅用于 vive-tcp：双 tag 坐标系到 TCP 的外参 YAML 路径（默认 configs/calibration/T_u_tag_tcp.yaml）",
    )
    parser.add_argument(
        "--aruco-config",
        type=Path,
        default=None,
        help="仅用于 vive-tcp：夹爪双 ArUco 标签定义 YAML 路径（默认 configs/calibration/gripper_aruco.yaml）",
    )
    parser.add_argument(
        "--tracker-camera",
        type=Path,
        default=None,
        help=(
            "仅用于 vive-tcp：可选外部 tracker_camera.yaml 路径"
            "（默认按 T_cam_tracker 自动求逆为 T_tracker_cam；省略时使用 calibration.yaml 中的 tracker_camera）"
        ),
    )
    parser.add_argument(
        "--no-invert",
        action="store_true",
        help=(
            "仅用于 import-tracker-camera，或 vive-tcp 配合 --tracker-camera："
            "若外部 tracker_camera.yaml 已是 T_tracker_cam 则跳过默认求逆"
        ),
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=None,
        help=f"仅用于 vive-tcp：所需最少有效内点帧数（默认 {DEFAULT_MIN_FRAMES}）",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="仅用于 vive-tcp：有效观测帧数上限（收满后提前结束）",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=None,
        help="仅用于 vive-tcp 离线输入：视频或 MCAP 抽帧步长（默认 1，逐帧处理）",
    )
    parser.add_argument(
        "--image-topic",
        type=str,
        default=None,
        help=f"仅用于 vive-tcp 的 MCAP 输入：压缩图像 topic 名称（默认 {DEFAULT_IMAGE_TOPIC}）",
    )
    parser.add_argument(
        "--apply-calibration",
        action="store_true",
        help="仅用于 vive-tcp：同步将标定得到的 tracker_tcp 写入 calibration.yaml 并刷新摘要绑定",
    )
    parser.add_argument(
        "--frame-height", type=float, default=None,
        help="采样时 Tracker 底部/位姿原点高出桌面的垂直距离（米）；省略时读取 rig.yaml 的 umi.vive_table_height_m",
    )
    parser.add_argument(
        "--survive-configfile", type=Path,
        help="可选 libsurvive 基站配置文件路径（默认 configs/calibration/lighthouse_config.json）",
    )
    parser.add_argument(
        "--rig-config", type=Path, default=None,
        help="rig 配置文件路径（默认 configs/rig.yaml）",
    )
    parser.add_argument(
        "--board-height-m", type=float,
        help="table 必填：标签印刷平面距真实桌面的高度（米，非负有限值）",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help=(
            "import-tracker-camera 外部标定 YAML 路径（默认 configs/calibration/umi/local/tracker_camera.yaml）；"
            "vive-tcp 离线视频或 ROS2 MCAP 目录/文件路径（省略时实时打开相机采集）；"
            "或 time 离线观测 JSON 路径"
        ),
    )
    parser.add_argument("--capture-output", type=Path)
    parser.add_argument(
        "--duration", type=float, default=None,
        help="采集时长（秒）：vive-tcp 实时模式默认 5 秒；time/verify-table 默认 30 秒；table 忽略此参数",
    )
    parser.add_argument("--no-preview", action="store_true", help="采集时关闭实时预览")
    parser.add_argument(
        "--stationary", action="store_true",
        help="兼容参数：table 默认启用停稳采集；verify-table 可显式启用",
    )
    parser.add_argument(
        "--timestamp-source",
        choices=V4L2_TIMESTAMP_SOURCES,
        default=None,
        help="仅用于 import-tracker-camera：声明外部时间偏移对应的 V4L2 驱动取戳点（eof 或 soe）",
    )
    parser.add_argument(
        "--v4l2", action="store_true",
        help="兼容参数：time 始终使用 V4L2 驱动时间戳采集并更新 time",
    )
    args = parser.parse_args(argv)
    if args.stationary and args.command not in {"table", "verify-table"}:
        parser.error("--stationary 仅用于 table 和 verify-table")
    if args.v4l2 and args.command != "time":
        parser.error("--v4l2 仅用于 time")
    if args.timestamp_source is not None and args.command != "import-tracker-camera":
        parser.error("--timestamp-source 仅用于 import-tracker-camera")
    if args.output is not None and args.command not in {"vive-table", "vive-tcp"}:
        parser.error("--output 仅用于 vive-table 和 vive-tcp")
    if args.survive_frame is not None and args.command != "verify-vive-table":
        parser.error("--survive-frame 仅用于 verify-vive-table")
    if args.frame_height is not None and args.command not in {"vive-table", "verify-vive-table"}:
        parser.error("--frame-height 仅用于 vive-table 和 verify-vive-table")
    if args.board_height_m is not None and args.command != "table":
        parser.error("--board-height-m 仅用于 AprilGrid table；vive-table 请使用 --frame-height")
    if args.command != "vive-tcp" and any(
        value is not None
        for value in (
            args.u_tag_tcp,
            args.aruco_config,
            args.tracker_camera,
            args.min_frames,
            args.max_frames,
            args.frame_stride,
            args.image_topic,
        )
    ):
        parser.error(
            "--u-tag-tcp、--aruco-config、--tracker-camera、--min-frames、--max-frames、"
            "--frame-stride 和 --image-topic 仅用于 vive-tcp"
        )
    if args.apply_calibration and args.command != "vive-tcp":
        parser.error("--apply-calibration 仅用于 vive-tcp")
    if args.no_invert and args.command not in {"import-tracker-camera", "vive-tcp"}:
        parser.error("--no-invert 仅用于 import-tracker-camera 或 vive-tcp（配合 --tracker-camera）")
    if args.no_invert and args.command == "vive-tcp" and args.tracker_camera is None:
        parser.error("vive-tcp 使用 --no-invert 时必须同时指定 --tracker-camera")
    args.calibration, args.session_calibration = calibration_paths(args)
    try:
        args.survive_configfile, _ = umi_runtime_options(args)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.command == "vive-table":
        try:
            vive_table_command(args)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
        return
    if args.command == "verify-vive-table":
        try:
            verify_vive_table_command(args)
        except (FileNotFoundError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        return
    if args.command == "import-tracker-camera":
        import_tracker_camera_command(args)
        return
    if args.command == "vive-tcp":
        if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
            parser.error("vive-tcp 实时采集时长必须为正有限数值")
        vive_tcp_command(args)
        return
    if args.duration is None:
        args.duration = 30.0
    if args.command != "table" and (
        not np.isfinite(args.duration) or args.duration < 4
    ):
        parser.error("采集时长必须为至少 4 秒的有限数值")
    if not args.calibration.exists():
        raise FileNotFoundError(
            f"未找到 UMI 标定配置文件 {args.calibration}；"
            "请参考 configs/calibration/umi/example.yaml 创建后再继续"
        )
    raw_snapshot = yaml.safe_load(args.calibration.read_text())
    require_time = args.command in {"table", "verify-table"}
    snapshot = verify(raw_snapshot, require_time=require_time)
    if args.command in {"table", "verify-table"}:
        if args.input:
            parser.error("桌面求解和独立验证必须重新采集，不能使用 --input")
        table_command(args, snapshot)
        return
    if args.duration < 4:
        parser.error("采集至少需要 4 秒")
    collect_kwargs = {"preview": not args.no_preview}
    if args.survive_configfile is not None:
        collect_kwargs["survive_configfile"] = args.survive_configfile
    data = (
        json.loads(args.input.read_text())
        if args.input
        else collect(snapshot, args.duration, **collect_kwargs)
    )
    data_backend = data.get("capture_backend")
    timestamp_source = data.get("timestamp_source")
    if data_backend == "opencv":
        parser.error("时间标定已统一为 V4L2 驱动时间戳，不支持 OpenCV 观测文件")
    if data_backend is not None and data_backend != "v4l2":
        parser.error(f"未知的观测采集后端：{data_backend!r}")
    if timestamp_source not in V4L2_TIMESTAMP_SOURCES:
        parser.error("V4L2 时间标定观测须记录驱动时间戳来源 eof 或 soe")
    if args.capture_output:
        args.capture_output.parent.mkdir(parents=True, exist_ok=True)
        args.capture_output.write_text(json.dumps(data))
    observations = [
        tuple(np.asarray(part, float) for part in obs)
        for obs in data["observations"]
    ]
    timing = dict(
        solve_time(
            data["camera_times"],
            observations,
            data["tracker_times"],
            data["tracker_poses"],
            data["tracker_valid"],
            snapshot,
        )
    )
    timing["capture_backend"] = "v4l2"
    timing["timestamp_source"] = timestamp_source
    snapshot["time"] = timing
    snapshot = verify(snapshot, require_time=True)
    print(json.dumps(snapshot["time"], indent=2))
    atomic_write_yaml(args.calibration, snapshot)
