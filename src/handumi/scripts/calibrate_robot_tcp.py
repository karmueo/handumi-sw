"""用腕相机观察夹爪双 ArUco 标签，标定 RM75B 法兰到抓取中心的外参。"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from collections.abc import Generator
from contextlib import ExitStack, closing
from pathlib import Path

import cv2
import numpy as np
import yaml
from mcap.exceptions import McapError

from handumi.calibration.robot_table_camera import (
    load_flange_from_camera,
    load_wrist_intrinsics,
)
from handumi.calibration.spatial import load_yaml
from handumi.calibration.umi import transform
from handumi.calibration.umi_vive_tcp import (
    DEFAULT_MIN_FRAMES,
    DualTagPoseEstimator,
    aggregate_dual_tag_observations,
    iter_video_or_mcap_frames,
    load_gripper_aruco_config,
)
from handumi.cameras.v4l2 import V4L2MjpegCamera
from handumi.scripts._umi_session import atomic_write_yaml
from handumi.visualize.tcp_calibration import log_tcp_frames, open_tcp_preview

DEFAULT_TELEOP_CONFIG = Path("ros2/src/umi_teleop/config/teleop.yaml")
DEFAULT_WRIST_CALIBRATION = Path("configs/calibration/robot_tcp/local/wrist.yaml")
DRIVER_ROOT = Path("ros2/3rd_ros2/robot_control/src")
DEFAULT_IMAGE_TOPIC = "/usb_camera/wrist/image_raw/compressed"
WRIST_IMAGE_PATH = "calibration/wrist"


def _driver_config(package: str, filename: str) -> Path:
    """优先使用工作区已安装的驱动参数，尚未构建时允许直接从源码标定。"""
    installed = Path("ros2/install") / package / "share" / package / "config" / filename
    if installed.is_file():
        return installed
    return DRIVER_ROOT / package / "config" / filename


def _live_wrist(config: Path, resolution: tuple[int, int]) -> tuple[Path, int]:
    """按组合驱动的腕相机清单和默认采集模式校验内参分辨率，返回设备和帧率。"""
    cameras = load_yaml(config).get("cameras")
    wrist = cameras.get("wrist") if isinstance(cameras, dict) else None
    if not isinstance(wrist, dict) or wrist.get("enabled", True) is not True:
        raise ValueError(f"{config} 需要启用 cameras.wrist")
    device = _config_path(config, wrist.get("video_device"), "cameras.wrist.video_device")
    if not all(key in wrist for key in ("width", "height", "fps")):
        defaults = load_yaml(_driver_config("usb_camera", "usb_camera.yaml"))["/**"]["ros__parameters"]
        wrist = {**defaults, **wrist}
    fps = wrist["fps"]
    if type(fps) is not int or fps < 1:
        raise ValueError("cameras.wrist.fps 须为正整数")
    size = (wrist["width"], wrist["height"])
    if any(type(value) is not int for value in size) or size != tuple(resolution):
        raise ValueError(f"相机清单中的腕相机分辨率 {size} 与内参 {resolution} 不一致")
    return device, fps


def _config_path(config: Path, value: object, name: str) -> Path:
    """展开配置文件中的路径，相对路径以该配置所在目录为基准。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{config} 中的 {name} 须为非空路径")
    return config.parent / Path(value).expanduser()


def _camera_frames(
    device: Path, width: int, height: int, fps: int, duration_s: float
) -> Generator[np.ndarray, None, None]:
    """在指定秒数内逐帧读取腕相机 RGB 图像，结束后释放 V4L2 设备。"""
    with V4L2MjpegCamera(str(device), width, height, fps) as camera:
        deadline = time.monotonic() + duration_s
        while (remaining := deadline - time.monotonic()) > 0:
            frame = camera.read(timeout_s=min(remaining, 0.05))
            if frame is None:
                continue
            image = cv2.imdecode(np.frombuffer(frame.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法解码腕相机的 MJPEG 帧 {frame.sequence}")
            yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _calibrate(args: argparse.Namespace) -> Path:
    """校验输入、聚合双标签位姿并原子写出遥操节点读取的米制外参。"""
    teleop = args.teleop_config.expanduser().resolve()
    config = args.wrist_calibration.expanduser().resolve()
    cameras = args.cameras_config.expanduser().resolve()
    control = load_yaml(teleop)["umi_teleop"]["ros__parameters"]
    params = load_yaml(config)
    if not isinstance(control, dict):
        raise ValueError("遥操配置的 ros__parameters 须为映射")
    intrinsics = _config_path(config, params.get("end_camera_intrinsics"), "end_camera_intrinsics")
    hand_eye = _config_path(config, params.get("end_camera_hand_eye"), "end_camera_hand_eye")
    aruco = (args.aruco_config or teleop.with_name("end_gripper_aruco.yaml")).expanduser()
    tag_tcp = (args.d_tag_tcp or teleop.with_name("T_d_tag_tcp.yaml")).expanduser()
    output = args.output or _config_path(
        teleop, control.get("robot_tcp_calibration"), "robot_tcp_calibration"
    )
    output = output.expanduser()
    input_paths = [teleop, config, cameras, _driver_config("usb_camera", "usb_camera.yaml"),
                   intrinsics, hand_eye, aruco, tag_tcp]
    if args.input is not None:
        input_paths.append(args.input.expanduser())
    if any(output.resolve() == source.resolve() for source in input_paths):
        raise ValueError("输出路径与标定输入相同，请另选 --output")

    camera = load_wrist_intrinsics(intrinsics)
    if camera["model"] != "equidistant":
        raise ValueError("腕相机须使用第 2.6 节匹配的鱼眼内参")
    flange_from_camera = load_flange_from_camera(hand_eye)
    tag_from_tcp = transform(load_yaml(tag_tcp)["T_d_tag_tcp"])
    estimator = DualTagPoseEstimator.from_camera(camera, load_gripper_aruco_config(aruco))

    with ExitStack() as stack:
        viewer = None
        if args.input is None:
            width, height = estimator.resolution
            device, fps = _live_wrist(cameras, (width, height))
            if not args.no_preview:
                viewer = stack.enter_context(
                    open_tcp_preview(
                        "handumi_robot_tcp_calibration",
                        image_path=WRIST_IMAGE_PATH,
                        reference_name="Flange",
                        reference_from_camera=flange_from_camera,
                        tag_name="d_tag",
                    )
                )
            frames = _camera_frames(device, width, height, fps, args.duration)
            print(f"采集腕相机 {device}，请保持标签 {estimator.left_marker_id}、"
                  f"{estimator.right_marker_id} 同时可见且夹爪开度固定。", flush=True)
        else:
            _, frames = iter_video_or_mcap_frames(args.input, image_topic=args.image_topic)

        observations = []
        rejected: Counter[str] = Counter()
        total_frames = 0
        last_valid = None
        for total_frames, image in enumerate(stack.enter_context(closing(frames)), start=1):
            obs, markers, reason = estimator.estimate_frame(image)
            if obs is not None:
                observations.append(obs)
                if viewer is not None:
                    last_valid = (image, obs, markers)
            elif reason is not None:
                rejected[reason] += 1
            if viewer is not None:
                camera_from_tag = obs.camera_u_tag if obs is not None else None
                camera_from_tcp = (
                    camera_from_tag @ tag_from_tcp if camera_from_tag is not None else None
                )
                drawn = estimator.draw_preview(
                    image, obs, markers, len(observations), None, reason=reason,
                    camera_tcp=camera_from_tcp, tag_frame_label="d_tag",
                )
                viewer.set_time("frame", sequence=total_frames)
                viewer.log(WRIST_IMAGE_PATH, viewer.Image(drawn).compress(jpeg_quality=75))
                log_tcp_frames(
                    viewer, reference_from_camera=flange_from_camera, tag_name="d_tag",
                    camera_from_tag=camera_from_tag, camera_from_tcp=camera_from_tcp,
                )
        try:
            camera_from_tag, metrics = aggregate_dual_tag_observations(
                observations, min_frames=args.min_frames, total_frames=total_frames
            )
        except ValueError as exc:
            diagnostics = ", ".join(f"{reason}={count}" for reason, count in rejected.most_common())
            raise ValueError(
                f"{exc}（总帧数 {total_frames}{'，' + diagnostics if diagnostics else ''}）"
            ) from exc
        camera_from_tcp = transform(camera_from_tag @ tag_from_tcp)
        flange_from_tcp = transform(flange_from_camera @ camera_from_tcp)
        if viewer is not None and last_valid is not None:
            image, obs, markers = last_valid
            drawn = estimator.draw_preview(
                image, obs, markers, int(metrics["inlier_frames"]), None,
                camera_tcp=camera_from_tcp, camera_u_tag_override=camera_from_tag,
                final_result=True, tag_frame_label="d_tag",
            )
            viewer.set_time("frame", sequence=total_frames + 1)
            viewer.log(WRIST_IMAGE_PATH, viewer.Image(drawn).compress(jpeg_quality=80))
            log_tcp_frames(
                viewer, reference_from_camera=flange_from_camera, tag_name="d_tag",
                camera_from_tag=camera_from_tag, camera_from_tcp=camera_from_tcp, final=True,
            )

        result = atomic_write_yaml(output, {"T_end_tcp": flange_from_tcp.tolist()})
        print(
            f"已写入 {result}。帧数 {metrics['total_frames']}，有效 {metrics['valid_frames']}，"
            f"内点 {metrics['inlier_frames']}。鱼眼重投影误差 P95 "
            f"{metrics['reproj_error_p95_px']:.2f} px，位姿 RMS "
            f"{metrics['translation_rms_mm']:.2f} mm / {metrics['rotation_rms_deg']:.2f}°。"
        )
        if viewer is not None:
            viewer.wait_for_close()
        return result


def main(argv: list[str] | None = None) -> None:
    """运行腕相机标定命令，失败时对终端报告原因并返回非零状态。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teleop-config", type=Path, default=DEFAULT_TELEOP_CONFIG, help="遥操参数 YAML")
    parser.add_argument("--wrist-calibration", type=Path, default=DEFAULT_WRIST_CALIBRATION,
                        help="腕相机内参和手眼外参路径配置")
    parser.add_argument("--cameras-config", type=Path,
                        default=_driver_config("robot_control_bringup", "usb_cameras.yaml"),
                        help="实时采集使用的组合驱动相机清单")
    parser.add_argument("--input", type=Path, help="腕相机原始视频、MCAP 文件或 rosbag2 目录")
    parser.add_argument("--image-topic", default=DEFAULT_IMAGE_TOPIC, help="MCAP 中的压缩图像话题")
    parser.add_argument("--aruco-config", type=Path, help="覆盖双 ArUco 标签定义 YAML")
    parser.add_argument("--d-tag-tcp", type=Path, help="覆盖 T_d_tag_tcp.yaml")
    parser.add_argument("--output", type=Path, help="覆盖 robot_tcp_calibration 指定的输出文件")
    parser.add_argument("--duration", type=float, default=5.0, help="实时采集时长（秒，默认 5）")
    parser.add_argument("--min-frames", type=int, default=DEFAULT_MIN_FRAMES, help="最少有效内点数")
    parser.add_argument("--no-preview", action="store_true", help="关闭实时采集的 Rerun 预览")
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration <= 0 or args.min_frames < 1:
        parser.error("--duration 须为正有限秒数，--min-frames 须为正整数")
    try:
        _calibrate(args)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, cv2.error,
            yaml.YAMLError, McapError) as exc:
        parser.exit(1, f"RM75B TCP 标定失败：{exc}\n")


if __name__ == "__main__":
    main()
