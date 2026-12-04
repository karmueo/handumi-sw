"""提供 ``handumi calibrate umi vive-tcp`` 实时采集、Rerun 2D/3D 预览与命令编排。"""

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from handumi.calibration.umi import transform, verify
from handumi.calibration.umi_vive_tcp import (
    DEFAULT_IMAGE_TOPIC,
    DEFAULT_MIN_FRAMES,
    DualTagPoseEstimator,
    build_vive_tcp_payload,
    iter_video_or_mcap_frames,
    load_gripper_aruco_config,
    load_tracker_camera_yaml,
    load_u_tag_tcp,
    save_vive_tcp_yaml,
    solve_vive_tcp,
)
from handumi.cameras.v4l2 import V4L2MjpegCameraDevice
from handumi.scripts._umi_session import (
    DEFAULT_GRIPPER_ARUCO,
    DEFAULT_TRACKER_TCP,
    DEFAULT_U_TAG_TCP,
    atomic_write_yaml,
)
from handumi.visualize.rerun_viewer import open_managed_rerun


def _vive_tcp_axes_3d(viewer, length_m: float):
    """生成 Rerun 局部 3D 三轴箭头（红=X、深绿=Y、深蓝=Z）。"""
    return viewer.Arrows3D(
        origins=np.zeros((3, 3)),
        vectors=np.eye(3) * float(length_m),
        radii=viewer.Radius.ui_points(1.5),
        colors=[[255, 0, 0], [0, 128, 0], [0, 0, 139]],
        show_labels=False,
    )


def _init_vive_tcp_preview(tracker_camera: np.ndarray):
    """启动 Rerun 左右双栏视图（2D 相机重投影 + 3D Tracker/Camera/u_tag/TCP 刚体链）。"""
    import rerun.blueprint as rrb

    rr = open_managed_rerun("handumi_umi_vive_tcp_calibration")
    try:
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Horizontal(
                    rrb.Spatial2DView(
                        origin="/calibration/vive_tcp_camera",
                        name="Camera (u_tag & TCP)",
                    ),
                    rrb.Spatial3DView(
                        origin="/calibration/frames",
                        name="3D Frames (Tracker, Camera, u_tag, TCP)",
                    ),
                    column_shares=[3, 2],
                )
            ),
            make_active=True,
            make_default=True,
        )
        rr.log("calibration/frames", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        # 静态记录参考系原点 Tracker 与固定外参 Camera。
        rr.log(
            "calibration/frames/tracker",
            rr.Transform3D(translation=[0.0, 0.0, 0.0], mat3x3=np.eye(3)),
            static=True,
        )
        rr.log("calibration/frames/tracker/axes", _vive_tcp_axes_3d(rr, 0.06), static=True)
        rr.log(
            "calibration/frames/tracker/origin",
            rr.Points3D(
                [[0.0, 0.0, 0.0]],
                radii=0.005,
                colors=[[255, 190, 50]],
                labels=["Tracker"],
                show_labels=True,
            ),
            static=True,
        )
        t_tc = transform(tracker_camera)
        rr.log(
            "calibration/frames/camera",
            rr.Transform3D(translation=t_tc[:3, 3], mat3x3=t_tc[:3, :3]),
            static=True,
        )
        rr.log("calibration/frames/camera/axes", _vive_tcp_axes_3d(rr, 0.06), static=True)
        rr.log(
            "calibration/frames/camera/origin",
            rr.Points3D(
                [[0.0, 0.0, 0.0]],
                radii=0.005,
                colors=[[110, 180, 255]],
                labels=["Camera"],
                show_labels=True,
            ),
            static=True,
        )
        return rr
    except BaseException:
        rr.close()
        raise


def _log_vive_tcp_frames_3d(
    viewer,
    *,
    tracker_camera: np.ndarray,
    camera_u_tag: np.ndarray | None = None,
    camera_tcp: np.ndarray | None = None,
    final: bool = False,
) -> None:
    """在 Rerun 3D 视图（Tracker 坐标系）中更新 ``u_tag`` 与标定 ``TCP`` 坐标系及刚体链连线。"""
    if camera_u_tag is None and camera_tcp is None:
        viewer.log("calibration/frames/u_tag", viewer.Clear(recursive=True))
        viewer.log("calibration/frames/tcp", viewer.Clear(recursive=True))
        viewer.log("calibration/frames/chain", viewer.Clear(recursive=True))
        return

    t_tc = transform(tracker_camera)
    chain_points = [np.zeros(3, dtype=np.float64), t_tc[:3, 3].copy()]

    if camera_u_tag is not None:
        t_tracker_u_tag = transform(t_tc @ transform(camera_u_tag))
        viewer.log(
            "calibration/frames/u_tag",
            viewer.Transform3D(
                translation=t_tracker_u_tag[:3, 3],
                mat3x3=t_tracker_u_tag[:3, :3],
            ),
        )
        viewer.log("calibration/frames/u_tag/axes", _vive_tcp_axes_3d(viewer, 0.04))
        viewer.log(
            "calibration/frames/u_tag/origin",
            viewer.Points3D(
                [[0.0, 0.0, 0.0]],
                radii=0.005,
                colors=[[255, 220, 60]],
                labels=["u_tag (Final)" if final else "u_tag"],
                show_labels=True,
            ),
        )
        chain_points.append(t_tracker_u_tag[:3, 3].copy())
    else:
        viewer.log("calibration/frames/u_tag", viewer.Clear(recursive=True))

    if camera_tcp is not None:
        t_tracker_tcp = transform(t_tc @ transform(camera_tcp))
        viewer.log(
            "calibration/frames/tcp",
            viewer.Transform3D(
                translation=t_tracker_tcp[:3, 3],
                mat3x3=t_tracker_tcp[:3, :3],
            ),
        )
        viewer.log("calibration/frames/tcp/axes", _vive_tcp_axes_3d(viewer, 0.08))
        viewer.log(
            "calibration/frames/tcp/origin",
            viewer.Points3D(
                [[0.0, 0.0, 0.0]],
                radii=0.006,
                colors=[[80, 220, 255]],
                labels=["TCP (Final)" if final else "TCP"],
                show_labels=True,
            ),
        )
        chain_points.append(t_tracker_tcp[:3, 3].copy())
    else:
        viewer.log("calibration/frames/tcp", viewer.Clear(recursive=True))

    viewer.log(
        "calibration/frames/chain",
        viewer.LineStrips3D(
            [chain_points],
            colors=[[180, 220, 255]],
            radii=0.0015,
            show_labels=False,
        ),
    )


def collect_vive_tcp_camera(
    snapshot: dict,
    estimator: DualTagPoseEstimator,
    *,
    duration_s: float = 5.0,
    max_frames: int | None = None,
    preview: bool = True,
    camera=None,
    u_tag_tcp: np.ndarray | None = None,
    tracker_camera: np.ndarray | None = None,
    viewer=None,
):
    """仅打开 USB 相机采集双 ArUco 夹爪视频帧并估计单帧 ``u_tag`` 位姿。

    Args:
        snapshot: 已通过几何校验的 UMI 标定快照。
        estimator: 双 ArUco 标签位姿估计器。
        duration_s: 实时采集持续时长（秒，必须为正数）。
        max_frames: 可选有效帧数上限，收满即提前结束。
        preview: 是否开启 Rerun 实时预览窗口（当未传入外部 ``viewer`` 时生效）。
        camera: 可选外部注入相机实例（用于测试）。
        u_tag_tcp: 可选 ``T_u_tag_tcp`` 矩阵，用于在实时预览中同步绘制 TCP 坐标系。
        tracker_camera: 可选 ``T_tracker_camera`` 矩阵，用于在 3D 预览中绘制刚体链。
        viewer: 可选外部管理的 Rerun 会话对象；传入时由调用方负责断开。

    Returns:
        四元组 ``(total_frames, observations, reject_counts, last_valid_snapshot)``，
        其中 ``last_valid_snapshot`` 为最后一帧有效样本 ``(rgb, obs, markers, timestamp_s)`` 或 ``None``。
    """
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("实时采集时长必须为正有限数值")
    if max_frames is not None and (
        isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1
    ):
        raise ValueError("max_frames 必须为正整数")

    width, height = snapshot["resolution"]
    if camera is not None:
        device = camera
    else:
        fps = int(snapshot["fps"])
        if fps != snapshot["fps"] or snapshot["fourcc"] != "MJPG":
            raise ValueError("vive-tcp 实时 V4L2 采集要求 MJPG 和整数帧率")
        device = V4L2MjpegCameraDevice(
            snapshot["camera_device"],
            width,
            height,
            fps,
        )
    active_tracker_camera = (
        transform(tracker_camera)
        if tracker_camera is not None
        else transform(snapshot["tracker_camera"])
    )
    owns_viewer = False
    if viewer is None and preview:
        viewer = _init_vive_tcp_preview(active_tracker_camera)
        owns_viewer = True

    total_frames = 0
    observations = []
    reject_counts: dict[str, int] = {}
    last_valid_snapshot = None
    previous_seq = None
    connected = False
    try:
        device.connect()
        connected = True
        end = time.monotonic() + float(duration_s)
        print(
            f"开始实时采集双 ArUco 夹爪画面（最长 {duration_s:g} 秒），"
            f"请保持左右指标签（左 ID {estimator.left_marker_id} / 右 ID {estimator.right_marker_id}）清晰无遮挡..."
        )
        while time.monotonic() < end:
            sample = device.sample_at()
            if sample.sequence == previous_seq:
                time.sleep(0.005)
                continue
            previous_seq = sample.sequence
            total_frames += 1
            obs, markers, reason = estimator.estimate_frame(sample.image)
            frame_camera_tcp = None
            if obs is not None:
                observations.append(obs)
                if u_tag_tcp is not None:
                    frame_camera_tcp = obs.camera_u_tag @ u_tag_tcp
                last_valid_snapshot = (
                    sample.image.copy(),
                    obs,
                    markers,
                    sample.capture_time_ns / 1e9,
                )
            elif reason is not None:
                reject_counts[reason] = reject_counts.get(reason, 0) + 1
            if viewer is not None:
                annotated = estimator.draw_preview(
                    sample.image,
                    obs,
                    markers,
                    len(observations),
                    end - time.monotonic(),
                    reason=reason,
                    camera_tcp=frame_camera_tcp,
                )
                viewer.set_time("capture", duration=sample.capture_time_ns / 1e9)
                viewer.log(
                    "calibration/vive_tcp_camera",
                    viewer.Image(annotated).compress(jpeg_quality=75),
                )
                _log_vive_tcp_frames_3d(
                    viewer,
                    tracker_camera=active_tracker_camera,
                    camera_u_tag=obs.camera_u_tag if obs is not None else None,
                    camera_tcp=frame_camera_tcp,
                )
            if max_frames is not None and len(observations) >= max_frames:
                break
    finally:
        try:
            if connected:
                device.disconnect()
        finally:
            if owns_viewer and viewer is not None:
                viewer.disconnect()
    return total_frames, observations, reject_counts, last_valid_snapshot


def _validate_positive_int(value: object, flag_name: str) -> int:
    """校验正整数参数，避免在打开相机或遍历媒体后才延迟失败。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{flag_name} 必须为正整数")
    return value


def vive_tcp_command(args, *, camera=None) -> Path:
    """标定 Vive Tracker 到 UMI 夹爪 TCP 外参并写出 YAML，可选同步更新 calibration.yaml。

    Args:
        args: 命令行参数对象。
        camera: 可选外部注入相机对象（用于单元测试）。

    Returns:
        已写出的 Vive Tracker 到 TCP 外参 YAML 文件路径。
    """
    if not args.calibration.exists():
        raise FileNotFoundError(
            f"未找到 UMI 标定配置文件 {args.calibration}；"
            "请参考 configs/calibration/umi/example.yaml 创建后再继续"
        )
    raw_snapshot = yaml.safe_load(args.calibration.read_text(encoding="utf-8"))
    if not isinstance(raw_snapshot, dict):
        raise TypeError("UMI 标定配置必须为 YAML 映射对象")
    snapshot = verify(raw_snapshot, require_time=False)

    u_tag_tcp_path = (
        Path(args.u_tag_tcp).expanduser()
        if getattr(args, "u_tag_tcp", None) is not None
        else DEFAULT_U_TAG_TCP
    )
    u_tag_tcp = load_u_tag_tcp(u_tag_tcp_path)

    aruco_config_path = (
        Path(args.aruco_config).expanduser()
        if getattr(args, "aruco_config", None) is not None
        else DEFAULT_GRIPPER_ARUCO
    )
    aruco_config = load_gripper_aruco_config(aruco_config_path)

    tracker_camera_arg = getattr(args, "tracker_camera", None)
    if tracker_camera_arg is not None:
        tracker_camera_path = Path(tracker_camera_arg).expanduser()
        tracker_camera = load_tracker_camera_yaml(
            tracker_camera_path,
            invert=not bool(getattr(args, "no_invert", False)),
        )
        tracker_camera_source = str(tracker_camera_path)
    else:
        tracker_camera = transform(snapshot["tracker_camera"])
        tracker_camera_source = str(args.calibration)

    raw_min_frames = getattr(args, "min_frames", None)
    min_frames = (
        DEFAULT_MIN_FRAMES
        if raw_min_frames is None
        else _validate_positive_int(raw_min_frames, "--min-frames")
    )
    raw_max_frames = getattr(args, "max_frames", None)
    max_frames = (
        None
        if raw_max_frames is None
        else _validate_positive_int(raw_max_frames, "--max-frames")
    )
    raw_frame_stride = getattr(args, "frame_stride", None)
    frame_stride = (
        1
        if raw_frame_stride is None
        else _validate_positive_int(raw_frame_stride, "--frame-stride")
    )
    image_topic = (
        DEFAULT_IMAGE_TOPIC
        if getattr(args, "image_topic", None) is None
        else str(args.image_topic)
    )
    if max_frames is not None and max_frames < min_frames:
        raise ValueError(f"--max-frames ({max_frames}) 不能小于 --min-frames ({min_frames})")

    estimator = DualTagPoseEstimator(snapshot, aruco_config=aruco_config)
    input_arg = getattr(args, "input", None)
    reject_counts: dict[str, int] = {}
    last_valid_snapshot = None
    preview_viewer = None
    try:
        if input_arg is not None:
            input_path = Path(input_arg).expanduser()
            mode, frames = iter_video_or_mcap_frames(
                input_path, image_topic=image_topic, frame_stride=frame_stride
            )
            total_frames = 0
            observations = []
            for frame in frames:
                total_frames += 1
                obs, _markers, reason = estimator.estimate_frame(frame)
                if obs is not None:
                    observations.append(obs)
                    if max_frames is not None and len(observations) >= max_frames:
                        break
                elif reason is not None:
                    reject_counts[reason] = reject_counts.get(reason, 0) + 1
            source_info = {
                "mode": mode,
                "input": str(input_path),
                "frame_stride": frame_stride,
                "calibration": str(args.calibration),
                "u_tag_tcp": str(u_tag_tcp_path),
                "aruco_config": str(aruco_config_path),
                "tracker_camera_source": tracker_camera_source,
            }
            if mode == "mcap":
                source_info["image_topic"] = image_topic
        else:
            duration_s = 5.0 if args.duration is None else float(args.duration)
            if not bool(getattr(args, "no_preview", False)):
                preview_viewer = _init_vive_tcp_preview(tracker_camera)
            total_frames, observations, reject_counts, last_valid_snapshot = (
                collect_vive_tcp_camera(
                    snapshot,
                    estimator,
                    duration_s=duration_s,
                    max_frames=max_frames,
                    preview=False,
                    camera=camera,
                    u_tag_tcp=u_tag_tcp,
                    tracker_camera=tracker_camera,
                    viewer=preview_viewer,
                )
            )
            source_info = {
                "mode": "camera",
                "camera_device": snapshot["camera_device"],
                "duration_s": duration_s,
                "calibration": str(args.calibration),
                "u_tag_tcp": str(u_tag_tcp_path),
                "aruco_config": str(aruco_config_path),
                "tracker_camera_source": tracker_camera_source,
            }

        try:
            solution = solve_vive_tcp(
                observations,
                tracker_camera,
                u_tag_tcp,
                min_frames=min_frames,
                total_frames=total_frames,
            )
        except ValueError as exc:
            if reject_counts:
                summary = ", ".join(
                    f"{key}={count}"
                    for key, count in sorted(reject_counts.items(), key=lambda item: -item[1])
                )
                hint = ""
                if any(
                    key in reject_counts
                    for key in (
                        "pnp_failed",
                        "reproj_error_too_large",
                        "normal_mismatch",
                        "non_coplanar_tags",
                    )
                ):
                    hint = (
                        "；检测到标签但 PnP/几何校验未通过，请确认 calibration.yaml 中的 "
                        "intrinsics、distortion 与 resolution 已替换为当前相机的真实鱼眼标定内参"
                    )
                raise ValueError(
                    f"{exc}（总帧数={total_frames}，拒绝原因分布：{summary}{hint}）"
                ) from exc
            raise

        # 求解完成后在 Rerun 中追加最终聚合标定得到的 u_tag 与 TCP 坐标系（2D + 3D）。
        if preview_viewer is not None:
            final_stamp_s = (
                last_valid_snapshot[3] + 0.05 if last_valid_snapshot is not None else 0.0
            )
            preview_viewer.set_time("capture", duration=final_stamp_s)
            if last_valid_snapshot is not None:
                last_rgb, last_obs, last_markers, _ = last_valid_snapshot
                final_image = estimator.draw_preview(
                    last_rgb,
                    last_obs,
                    last_markers,
                    int(solution.metrics["inlier_frames"]),
                    0.0,
                    camera_tcp=solution.camera_tcp,
                    camera_u_tag_override=solution.camera_u_tag,
                    final_result=True,
                )
                preview_viewer.log(
                    "calibration/vive_tcp_camera",
                    preview_viewer.Image(final_image).compress(jpeg_quality=80),
                )
            _log_vive_tcp_frames_3d(
                preview_viewer,
                tracker_camera=solution.tracker_camera,
                camera_u_tag=solution.camera_u_tag,
                camera_tcp=solution.camera_tcp,
                final=True,
            )
    finally:
        if preview_viewer is not None:
            preview_viewer.disconnect()

    output_path = (
        Path(args.output).expanduser()
        if getattr(args, "output", None) is not None
        else DEFAULT_TRACKER_TCP
    )
    payload = build_vive_tcp_payload(solution, source_info=source_info)
    saved_path = save_vive_tcp_yaml(output_path, payload)

    metrics = solution.metrics
    print(f"Vive Tracker 到 TCP 外参已保存：{saved_path}")
    print(
        f"观测统计：总帧数={metrics['total_frames']}，有效帧={metrics['valid_frames']}，"
        f"内点帧={metrics['inlier_frames']}（剔除离群={metrics['rejected_outliers']}）"
    )
    print(
        f"一致性：平移 RMS={metrics['translation_rms_mm']:.3f} mm（最大 {metrics['translation_max_mm']:.3f} mm），"
        f"旋转 RMS={metrics['rotation_rms_deg']:.3f}°（最大 {metrics['rotation_max_deg']:.3f}°）"
    )
    print(
        f"双标签质量：间距={metrics['tag_distance_mean_mm']:.2f} ± {metrics['tag_distance_std_mm']:.2f} mm，"
        f"法向夹角中位数={metrics['normal_angle_median_deg']:.2f}°，"
        f"重投影中位数={metrics['reproj_error_median_px']:.2f} px（P95={metrics['reproj_error_p95_px']:.2f} px）"
    )

    if getattr(args, "apply_calibration", False):
        old_time = raw_snapshot.get("time")
        updated = deepcopy(raw_snapshot)
        updated["tracker_tcp"] = solution.tracker_tcp.tolist()
        tracker_camera_changed = tracker_camera_arg is not None and not np.allclose(
            tracker_camera, snapshot["tracker_camera"], atol=1e-9
        )
        if tracker_camera_arg is not None:
            updated["tracker_camera"] = tracker_camera.tolist()

        time_preserved = False
        old_offset = old_time.get("offset_s") if isinstance(old_time, dict) else None
        if (
            not tracker_camera_changed
            and isinstance(old_offset, (int, float))
            and not isinstance(old_offset, bool)
            and np.isfinite(old_offset)
        ):
            updated["time"] = deepcopy(old_time)
            checked = verify(updated, require_time=True)
            time_preserved = True
        else:
            if tracker_camera_changed:
                updated["time"] = None
            checked = verify(updated, require_time=False)

        atomic_write_yaml(args.calibration, checked)
        print(f"已同步更新 {args.calibration} 中的 tracker_tcp")
        if time_preserved:
            print("已保留原有时间标定，完整 UMI 标定配置校验通过。")
        else:
            print(
                "注意：当前 calibration.yaml 尚未包含有效时间偏移（或 tracker_camera 已变更），"
                "请执行 handumi calibrate umi import-tracker-camera 完成时间标定或导入。"
            )
    else:
        print(
            "未修改 calibration.yaml；如需同步写入，请附加 --apply-calibration。"
        )
    return saved_path
