"""验证基于双 ArUco 标签观测的 Vive Tracker 到 TCP 外参标定全链路。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from handumi.calibration.robot_tcp import load_robot_tcp_calibration
from handumi.calibration.umi import verify
from handumi.calibration.umi_vive_tcp import (
    DEFAULT_GRIPPER_ARUCO,
    DualTagObservation,
    DualTagPoseEstimator,
    GripperArucoConfig,
    decode_compressed_image_cdr,
    load_gripper_aruco_config,
    load_tracker_camera_yaml,
    load_u_tag_tcp,
    solve_vive_tcp,
)
from handumi.cameras.base import CameraSample
from handumi.scripts import _umi_vive_tcp_cmd, calibrate_robot_tcp, calibrate_umi, cli
from handumi.utils.ros2_mcap import Ros2McapBagWriter, encode_compressed_image
from handumi.visualize import tcp_calibration
from handumi.visualize.rerun_viewer import ManagedRerunViewer


def _make_snapshot(
    *,
    width: int = 1280,
    height: int = 720,
    distortion: list[float] | None = None,
    tracker_camera: np.ndarray | None = None,
) -> dict:
    """构造用于双 ArUco TCP 标定测试的 UMI 标定快照。"""
    if tracker_camera is None:
        tracker_camera = np.array(
            [
                [1.0, 0.0, 0.0, -0.002],
                [0.0, 0.0, 1.0, 0.017],
                [0.0, -1.0, 0.0, -0.080],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    return {
        "schema": "umi_calibration_v1",
        "camera_device": 0,
        "resolution": [width, height],
        "fps": 30,
        "fourcc": "MJPG",
        "intrinsics": [620.0, 620.0, width * 0.5, height * 0.5],
        "distortion": distortion if distortion is not None else [-0.08, 0.02, -0.005, 0.001],
        "tracker_camera": tracker_camera.tolist(),
        "tracker_tcp": np.eye(4, dtype=np.float64).tolist(),
        "gripper": {
            "min_marker_dist_mm": 40.0,
            "max_marker_dist_mm": 120.0,
            "marker_size_mm": 24.0,
            "dictionary_name": "DICT_4X4_50",
            "left_finger_tag_id": 0,
            "right_finger_tag_id": 1,
        },
    }


def _build_fisheye_remap(
    width: int, height: int, camera_matrix: np.ndarray, distortion: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """预计算从针孔图像到 equidistant 鱼眼图像的反向重映射表。"""
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    distorted_pts = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 1, 2)
    undistorted = cv2.fisheye.undistortPoints(
        distorted_pts,
        camera_matrix,
        distortion.reshape(4, 1),
        P=camera_matrix,
    ).reshape(height, width, 2)
    return undistorted[:, :, 0].astype(np.float32), undistorted[:, :, 1].astype(np.float32)


def _render_dual_aruco_fisheye(
    snapshot: dict,
    camera_u_tag: np.ndarray,
    *,
    tag_distance_m: float = 0.08,
    left_yaw_deg: float = 0.0,
    right_yaw_deg: float = 0.0,
    remap_xy: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """按精确针孔投影 + equidistant 鱼眼畸变渲染双 ArUco RGB 合成图像。"""
    width, height = snapshot["resolution"]
    fx, fy, cx, cy = snapshot["intrinsics"]
    camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    distortion = np.asarray(snapshot["distortion"], dtype=np.float64).reshape(4, 1)

    gripper = snapshot["gripper"]
    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, gripper["dictionary_name"])
    )
    marker_size_m = float(gripper["marker_size_mm"]) / 1000.0
    half = marker_size_m * 0.5
    # 带白色边距的标签贴图，便于 ArUco 检测器清晰提取外框。
    marker_px = 200
    pad_px = 40
    total_px = marker_px + 2 * pad_px
    pad_m = marker_size_m * (pad_px / marker_px)

    pinhole_canvas = np.full((height, width, 3), 215, dtype=np.uint8)
    src_quad = np.array(
        [[0, 0], [total_px - 1, 0], [total_px - 1, total_px - 1], [0, total_px - 1]],
        dtype=np.float32,
    )
    padded_half = half + pad_m
    local_corners = np.array(
        [
            [-padded_half, padded_half, 0.0],
            [padded_half, padded_half, 0.0],
            [padded_half, -padded_half, 0.0],
            [-padded_half, -padded_half, 0.0],
        ],
        dtype=np.float64,
    )

    tag_specs = (
        (int(gripper["left_finger_tag_id"]), -0.5 * tag_distance_m, left_yaw_deg),
        (int(gripper["right_finger_tag_id"]), 0.5 * tag_distance_m, right_yaw_deg),
    )
    for tag_id, offset_x, yaw_deg in tag_specs:
        marker_gray = cv2.aruco.generateImageMarker(dictionary, tag_id, marker_px, borderBits=1)
        patch = np.full((total_px, total_px, 3), 255, dtype=np.uint8)
        patch[pad_px : pad_px + marker_px, pad_px : pad_px + marker_px] = cv2.cvtColor(
            marker_gray, cv2.COLOR_GRAY2RGB
        )
        t_u_tag_marker = np.eye(4, dtype=np.float64)
        t_u_tag_marker[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        t_u_tag_marker[:3, 3] = [offset_x, 0.0, 0.0]

        t_cam_marker = camera_u_tag @ t_u_tag_marker
        corners_cam = local_corners @ t_cam_marker[:3, :3].T + t_cam_marker[:3, 3]
        assert np.all(corners_cam[:, 2] > 0.0)
        projected = (corners_cam @ camera_matrix.T)
        dst_quad = (projected[:, :2] / projected[:, 2:3]).astype(np.float32)

        homography = cv2.getPerspectiveTransform(src_quad, dst_quad)
        warped = cv2.warpPerspective(
            patch, homography, (width, height), flags=cv2.INTER_LINEAR, borderValue=(215, 215, 215)
        )
        mask = cv2.warpPerspective(
            np.full((total_px, total_px), 255, dtype=np.uint8),
            homography,
            (width, height),
            flags=cv2.INTER_NEAREST,
        )
        pinhole_canvas[mask > 0] = warped[mask > 0]

    if np.allclose(distortion, 0.0):
        return pinhole_canvas
    map_x, map_y = remap_xy or _build_fisheye_remap(width, height, camera_matrix, distortion)
    return cv2.remap(
        pinhole_canvas,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(215, 215, 215),
    )


def _sample_camera_u_tag() -> np.ndarray:
    """构造典型倾斜 UMI 夹爪双 tag 在相机系下的真实位姿 T_cam_u_tag。"""
    # u_tag: +X 近似向右，+Z 朝向相机（含 -Z_cam 和 -Y_cam 分量），+Y 指向前方/上方 TCP。
    x_axis = np.array([0.996, 0.06, -0.066], dtype=np.float64)
    x_axis /= np.linalg.norm(x_axis)
    z_hint = np.array([0.04, -0.32, -0.946], dtype=np.float64)
    z_hint /= np.linalg.norm(z_hint)
    y_axis = np.cross(z_hint, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    mat[:3, 3] = [0.005, 0.032, 0.24]
    return mat


@pytest.fixture
def wrist_tcp_inputs(tmp_path):
    """生成带左右指 43、44 标签的鱼眼图像和非平凡手眼外参。"""
    snapshot = _make_snapshot(width=640, height=480)
    gripper = snapshot["gripper"]
    gripper.update(marker_size_mm=16.0, left_finger_tag_id=43, right_finger_tag_id=44)
    camera_from_tag = _sample_camera_u_tag()
    flange_from_camera = np.asarray(snapshot["tracker_camera"])
    tag_from_tcp = np.eye(4)
    tag_from_tcp[:3, 3] = [0.0, 0.12, -0.018]
    config = tmp_path / "ros2/src/umi_teleop/config/teleop.yaml"
    config.parent.mkdir(parents=True)
    calibration = tmp_path / "configs/calibration/robot_tcp/local/wrist.yaml"
    calibration.parent.mkdir(parents=True)
    output = config.with_name("T_end_tcp.local.yaml")
    files = {
        config: {"umi_teleop": {"ros__parameters": {"robot_tcp_calibration": output.name}}},
        calibration: {
            "end_camera_intrinsics": "intrinsics.yaml",
            "end_camera_hand_eye": "hand_eye.yaml",
        },
        calibration.with_name("intrinsics.yaml"): {"cam0": {
            "distortion_model": "fisheye",
            "distortion_coeffs": snapshot["distortion"],
            "intrinsics": snapshot["intrinsics"],
            "resolution": snapshot["resolution"],
        }},
        calibration.with_name("hand_eye.yaml"): {"cam0": {"T_cam_hand": np.linalg.inv(flange_from_camera).tolist()}},
        config.with_name("end_gripper_aruco.yaml"): gripper,
        config.with_name("T_d_tag_tcp.yaml"): {"T_d_tag_tcp": tag_from_tcp.tolist()},
    }
    for path, data in files.items():
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
    image = _render_dual_aruco_fisheye(snapshot, camera_from_tag)
    expected = flange_from_camera @ camera_from_tag @ tag_from_tcp
    return config, calibration, output, image, expected, flange_from_camera


@pytest.mark.parametrize("mode", ["mcap", "video"])
def test_robot_tcp_cli_writes_link7_transform(mode, wrist_tcp_inputs, tmp_path, capsys, monkeypatch):
    """覆盖默认与显式配置路径，并用部署加载器读取离线求解结果。"""
    config, calibration, output, image, expected, flange_from_camera = wrist_tcp_inputs
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    args = ["calibrate", "robot-tcp"]
    if mode == "mcap":
        monkeypatch.chdir(tmp_path)
        source = tmp_path / "wrist_bag"
        ok, jpeg = cv2.imencode(".jpg", bgr)
        assert ok
        with Ros2McapBagWriter(source) as bag:
            for index in range(12):
                bag.write_compressed_image(1_000_000_000 + index * 33_333_333, "wrist", jpeg.tobytes())
        args.extend(["--image-topic", "/camera/image_raw/compressed"])
    else:
        source = tmp_path / "wrist.avi"
        args.extend(["--teleop-config", str(config), "--wrist-calibration", str(calibration)])
        calibration.with_name("hand_eye.yaml").write_text(
            yaml.safe_dump({"T_flange_cam": flange_from_camera.tolist()}), encoding="utf-8"
        )
        video = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
        assert video.isOpened()
        try:
            for _ in range(12):
                video.write(bgr)
        finally:
            video.release()

    cli.main([*args, "--input", str(source)])
    assert "内点 12" in capsys.readouterr().out
    assert list(yaml.safe_load(output.read_text(encoding="utf-8"))) == ["T_end_tcp"]
    calibration = load_robot_tcp_calibration(
        "rm75b", {"right": SimpleNamespace(ee_link="Link7")}, explicit_path=output
    )
    actual = calibration.matrices["right"]
    assert np.linalg.norm(actual[:3, 3] - expected[:3, 3]) < 0.008
    assert Rotation.from_matrix(actual[:3, :3].T @ expected[:3, :3]).magnitude() < np.deg2rad(4)


@pytest.fixture
def tcp_preview_recording(tmp_path, monkeypatch):
    """将两种标定命令的预览写入临时 RRD，保留调用记录以核对帧、布局和坐标。"""
    import rerun as rr

    streams = {}

    def open_file(application_id):
        """将真实 SDK 的蓝图和数据记录到文件，供无窗口测试使用。"""
        recording = rr.RecordingStream(application_id)
        recording.save(tmp_path / f"{application_id}.rrd")
        streams[application_id] = Mock(wraps=recording)
        return ManagedRerunViewer(rr, stream=streams[application_id])

    monkeypatch.setattr(tcp_calibration, "open_managed_rerun", open_file)
    return streams


@pytest.mark.parametrize("preview", [True, False])
def test_robot_tcp_live_preview(wrist_tcp_inputs, monkeypatch, tcp_preview_recording, preview):
    """实时双栏同步显示法兰系位姿，漏检时清除动态项，最终帧与输出标定一致。"""
    import rerun as rr
    import rerun.blueprint as rrb

    config, calibration, output, image, _, flange_from_camera = wrist_tcp_inputs
    cameras = calibration.with_name("usb_cameras.yaml")
    cameras.write_text(yaml.safe_dump({"cameras": {"wrist": {
        "video_device": "/dev/v4l/by-path/wrist-video-index0", "fps": 30, "width": 640, "height": 480,
    }}}))
    frames = Mock(side_effect=lambda *args: (frame for frame in (image, np.zeros_like(image))))
    monkeypatch.setattr(calibrate_robot_tcp, "_camera_frames", frames)

    def check_saved():
        """等待关窗时应能读取最终外参并继续查看记录流。"""
        assert "T_end_tcp" in yaml.safe_load(output.read_text(encoding="utf-8"))
        tcp_preview_recording["handumi_robot_tcp_calibration"].disconnect.assert_not_called()

    wait = Mock(side_effect=check_saved)
    monkeypatch.setattr(ManagedRerunViewer, "wait_for_close", wait)
    args = ["calibrate", "robot-tcp", "--teleop-config", str(config), "--wrist-calibration", str(calibration),
            "--cameras-config", str(cameras), "--min-frames", "1"]
    if not preview:
        args.append("--no-preview")
    cli.main(args)
    frames.assert_called_once_with(Path("/dev/v4l/by-path/wrist-video-index0"), 640, 480, 30, 5.0)
    saved_tcp = np.asarray(yaml.safe_load(output.read_text(encoding="utf-8"))["T_end_tcp"])
    if not preview:
        wait.assert_not_called()
        assert not tcp_preview_recording
        return

    wait.assert_called_once_with()
    stream = tcp_preview_recording["handumi_robot_tcp_calibration"]
    blueprint = stream.send_blueprint.call_args.args[0]
    image_view, frames_view = blueprint.root_container.contents
    assert isinstance(image_view, rrb.Spatial2DView) and image_view.origin == "/calibration/wrist"
    assert isinstance(frames_view, rrb.Spatial3DView) and frames_view.origin == "/calibration/frames"
    assert stream.set_time.call_args_list == [call("frame", sequence=n) for n in (1, 2, 3)]

    def entries(path):
        """按记录顺序读取同一实体的 Rerun 数据。"""
        return [c.args[1] for c in stream.log.call_args_list if c.args[0] == path]

    def assert_pose(entity, pose):
        """按 Rerun 的列优先存储约定核对记录的米制平移和旋转。"""
        np.testing.assert_allclose(entity.translation.as_arrow_array()[0].as_py(), pose[:3, 3])
        np.testing.assert_allclose(entity.mat3x3.as_arrow_array()[0].as_py(), pose[:3, :3].ravel("F"))

    root = "calibration/frames"
    assert_pose(entries(f"{root}/flange")[0], np.eye(4))
    assert_pose(entries(f"{root}/camera")[0], flange_from_camera)
    tcp, missing_tcp, final_tcp = entries(f"{root}/tcp")
    assert_pose(tcp, saved_tcp)
    assert_pose(final_tcp, saved_tcp)
    assert isinstance(missing_tcp, rr.Clear)
    assert isinstance(entries(f"{root}/d_tag")[1], rr.Clear)
    assert isinstance(entries(f"{root}/chain")[1], rr.Clear)
    assert entries(f"{root}/tcp/origin")[-1].labels.as_arrow_array().to_pylist() == ["TCP (Final)"]
    assert len(entries("calibration/wrist")) == 3
    stream.disconnect.assert_called_once()


@pytest.mark.parametrize("failure", ["分辨率", "输出路径", "wrist.fps", "启用 cameras.wrist"])
def test_robot_tcp_rejects_conflicting_config(wrist_tcp_inputs, failure, capsys):
    """实时采集前拒绝无效的腕相机参数及与输入冲突的输出路径。"""
    config, calibration, *_ = wrist_tcp_inputs
    cameras = calibration.with_name("usb_cameras.yaml")
    original = yaml.safe_dump({"cameras": {"wrist": {
        "video_device": "/dev/v4l/by-path/wrist-video-index0", "enabled": failure != "启用 cameras.wrist",
        "fps": 0 if failure == "wrist.fps" else 30, "width": 1920, "height": 1080,
    }}})
    cameras.write_text(original)
    args = ["--teleop-config", str(config), "--wrist-calibration", str(calibration),
            "--cameras-config", str(cameras), "--no-preview"]
    if failure == "输出路径":
        args.extend(["--output", str(cameras)])
    with pytest.raises(SystemExit) as error:
        calibrate_robot_tcp.main(args)
    assert error.value.code == 1 and failure in capsys.readouterr().err
    assert cameras.read_text() == original


def test_robot_tcp_inherits_driver_defaults(tmp_path, monkeypatch):
    """实时标定从驱动默认配置继承采集模式，清单的显式项优先。"""
    monkeypatch.chdir(tmp_path)
    base = tmp_path / "ros2/3rd_ros2/robot_control/src/usb_camera/config/usb_camera.yaml"
    base.parent.mkdir(parents=True)
    base.write_text(yaml.safe_dump({"/**": {"ros__parameters": {"width": 640, "height": 480, "fps": 15}}}))
    manifest = tmp_path / "usb_cameras.yaml"
    device = "/dev/v4l/by-path/wrist-video-index0"
    manifest.write_text(yaml.safe_dump({"cameras": {"wrist": {"video_device": device, "fps": 30}}}))
    assert calibrate_robot_tcp._live_wrist(manifest, (640, 480)) == (Path(device), 30)


@pytest.mark.parametrize("failure", ["missing_target_tag", "分辨率"])
def test_robot_tcp_preserves_previous_output(failure, wrist_tcp_inputs, tmp_path, capsys):
    """有效观测不足或分辨率不符时，命令保留上一份结果。"""
    config, calibration, output, image, _, _ = wrist_tcp_inputs
    output.write_text("existing TCP", encoding="utf-8")
    if failure == "missing_target_tag":
        tag_path = config.with_name("end_gripper_aruco.yaml")
        tags = yaml.safe_load(tag_path.read_text(encoding="utf-8"))
        tags["right_finger_tag_id"] = 45
        tag_path.write_text(yaml.safe_dump(tags), encoding="utf-8")
    else:
        image = image[::2, ::2]
    source = tmp_path / "wrist_bag"
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert ok
    with Ros2McapBagWriter(source) as bag:
        bag.write_compressed_image(1_000_000_000, "wrist", jpeg.tobytes())

    with pytest.raises(SystemExit) as error:
        calibrate_robot_tcp.main([
            "--teleop-config", str(config), "--wrist-calibration", str(calibration), "--input", str(source),
            "--image-topic", "/camera/image_raw/compressed",
        ])
    assert error.value.code == 1
    assert failure in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "existing TCP"


def test_dual_tag_estimator_and_solver_accuracy_with_fisheye_and_inplane_rotations():
    """带鱼眼畸变、不同开合宽度与单 tag 面内旋转时，恢复的 T_cam_u_tag 与 tracker_tcp 应达到毫米/亚度精度。"""
    snapshot = _make_snapshot()
    gt_camera_u_tag = _sample_camera_u_tag()
    gt_u_tag_tcp = load_u_tag_tcp(Path("configs/calibration/T_u_tag_tcp.yaml"))
    gt_tracker_camera = np.asarray(snapshot["tracker_camera"], dtype=np.float64)
    gt_camera_tcp = gt_camera_u_tag @ gt_u_tag_tcp
    gt_tracker_tcp = gt_tracker_camera @ gt_camera_tcp

    fx, fy, cx, cy = snapshot["intrinsics"]
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    remap = _build_fisheye_remap(
        snapshot["resolution"][0],
        snapshot["resolution"][1],
        k_mat,
        np.asarray(snapshot["distortion"], dtype=np.float64),
    )

    estimator = DualTagPoseEstimator(snapshot)
    observations: list[DualTagObservation] = []
    # 变换不同开合间距与单 tag 绕法向面内旋转（0/90/180/270 度），验证 u_tag 估计不依赖贴法与开合度。
    configs = [
        (0.06, 0.0, 0.0),
        (0.075, 90.0, 0.0),
        (0.09, 180.0, 90.0),
        (0.10, 270.0, 180.0),
        (0.08, 15.0, -20.0),
        (0.07, 45.0, 135.0),
        (0.085, 0.0, 180.0),
        (0.095, 90.0, 270.0),
        (0.065, 180.0, 0.0),
        (0.08, 0.0, 0.0),
    ]
    for dist_m, yaw0, yaw1 in configs:
        frame = _render_dual_aruco_fisheye(
            snapshot,
            gt_camera_u_tag,
            tag_distance_m=dist_m,
            left_yaw_deg=yaw0,
            right_yaw_deg=yaw1,
            remap_xy=remap,
        )
        obs, markers, reason = estimator.estimate_frame(frame)
        assert reason is None
        assert obs is not None
        assert len(markers) == 2
        observations.append(obs)
    preview = estimator.draw_preview(
        frame,
        observations[-1],
        markers,
        len(observations),
        2.5,
        camera_tcp=observations[-1].camera_u_tag @ gt_u_tag_tcp,
    )
    assert preview.shape == frame.shape
    # TCP 位于相机背面时预览安全跳过投影而不报错。
    behind_tcp = np.eye(4, dtype=np.float64)
    behind_tcp[:3, 3] = [0.0, 0.0, -0.2]
    preview_behind = estimator.draw_preview(
        frame,
        observations[-1],
        markers,
        len(observations),
        0.0,
        camera_tcp=behind_tcp,
        final_result=True,
    )
    assert preview_behind.shape == frame.shape

    solution = solve_vive_tcp(observations, gt_tracker_camera, gt_u_tag_tcp, min_frames=10)
    t_err_mm = float(np.linalg.norm(solution.tracker_tcp[:3, 3] - gt_tracker_tcp[:3, 3]) * 1000.0)
    r_err_deg = float(
        np.rad2deg(
            Rotation.from_matrix(
                solution.tracker_tcp[:3, :3].T @ gt_tracker_tcp[:3, :3]
            ).magnitude()
        )
    )
    assert t_err_mm < 2.0
    assert r_err_deg < 1.5
    assert solution.metrics["inlier_frames"] == 10
    assert solution.metrics["rejected_outliers"] == 0


def test_solve_vive_tcp_rejects_outliers_and_enforces_min_frames():
    """存在离群观测帧时自动剔除并保持高精度；有效帧不足时报错。"""
    gt_camera_u_tag = _sample_camera_u_tag()
    gt_u_tag_tcp = load_u_tag_tcp(Path("configs/calibration/T_u_tag_tcp.yaml"))
    gt_tracker_camera = np.eye(4, dtype=np.float64)

    dummy_corners = np.zeros((4, 2), dtype=np.float64)
    observations = []
    for _ in range(12):
        observations.append(
            DualTagObservation(
                camera_u_tag=gt_camera_u_tag.copy(),
                left_center_px=(100.0, 100.0),
                right_center_px=(200.0, 100.0),
                left_corners_px=dummy_corners,
                right_corners_px=dummy_corners,
                distance_mm=80.0,
                normal_angle_deg=0.5,
                coplanar_angle_deg=0.5,
                reproj_error_px=0.3,
            )
        )
    # 注入 2 帧严重离群观测（平移偏移 15 cm、旋转偏移 35°）。
    bad = gt_camera_u_tag.copy()
    bad[:3, 3] += [0.15, -0.08, 0.05]
    bad[:3, :3] = bad[:3, :3] @ Rotation.from_euler("x", 35.0, degrees=True).as_matrix()
    for _ in range(2):
        observations.append(
            DualTagObservation(
                camera_u_tag=bad,
                left_center_px=(100.0, 100.0),
                right_center_px=(200.0, 100.0),
                left_corners_px=dummy_corners,
                right_corners_px=dummy_corners,
                distance_mm=80.0,
                normal_angle_deg=1.0,
                coplanar_angle_deg=1.0,
                reproj_error_px=0.5,
            )
        )

    solution = solve_vive_tcp(observations, gt_tracker_camera, gt_u_tag_tcp, min_frames=10)
    assert solution.metrics["inlier_frames"] == 12
    assert solution.metrics["rejected_outliers"] == 2
    assert np.allclose(solution.camera_u_tag, gt_camera_u_tag, atol=1e-6)

    with pytest.raises(ValueError, match="有效双 ArUco 观测帧不足"):
        solve_vive_tcp(observations[:5], gt_tracker_camera, gt_u_tag_tcp, min_frames=10)


def test_cli_vive_tcp_from_offline_mcap_and_video(tmp_path, capsys):
    """CLI 支持离线 ROS2 MCAP 目录与常规视频文件输入，默认不修改 calibration.yaml。"""
    snapshot = _make_snapshot(width=640, height=480, distortion=[0.0, 0.0, 0.0, 0.0])
    gt_camera_u_tag = _sample_camera_u_tag()
    gt_u_tag_tcp = load_u_tag_tcp(Path("configs/calibration/T_u_tag_tcp.yaml"))
    gt_tracker_tcp = np.asarray(snapshot["tracker_camera"], dtype=np.float64) @ (
        gt_camera_u_tag @ gt_u_tag_tcp
    )

    calibration_path = tmp_path / "calibration.yaml"
    original_cal_text = yaml.safe_dump(snapshot, sort_keys=False)
    calibration_path.write_text(original_cal_text, encoding="utf-8")

    aruco_config_path = tmp_path / "aruco.yaml"
    aruco_config_path.write_text(
        yaml.safe_dump(
            {
                "dictionary_name": snapshot["gripper"]["dictionary_name"],
                "marker_size_mm": snapshot["gripper"]["marker_size_mm"],
                "left_finger_tag_id": snapshot["gripper"]["left_finger_tag_id"],
                "right_finger_tag_id": snapshot["gripper"]["right_finger_tag_id"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    frame_rgb = _render_dual_aruco_fisheye(snapshot, gt_camera_u_tag, tag_distance_m=0.08)
    ok, jpeg_buf = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    assert ok
    jpeg_bytes = jpeg_buf.tobytes()

    # 1. 测试 ROS2 MCAP 目录输入（验证 CDR 解码与端到端 CLI）。
    bag_dir = tmp_path / "calib_bag"
    with Ros2McapBagWriter(bag_dir) as writer:
        for i in range(12):
            stamp = 1_700_000_000_000_000_000 + i * 33_333_333
            writer.write_compressed_image(stamp, "camera", jpeg_bytes)

    decoded = decode_compressed_image_cdr(
        encode_compressed_image(1_700_000_000_000_000_000, "camera", "jpeg", jpeg_bytes)
    )
    assert decoded.shape == (480, 640, 3)

    mcap_out = tmp_path / "out_mcap.yaml"
    calibrate_umi.main(
        [
            "vive-tcp",
            "--calibration",
            str(calibration_path),
            "--aruco-config",
            str(aruco_config_path),
            "--input",
            str(bag_dir),
            "--output",
            str(mcap_out),
            "--min-frames",
            "8",
        ]
    )
    assert "Vive Tracker 到 TCP 外参已保存" in capsys.readouterr().out
    assert calibration_path.read_text(encoding="utf-8") == original_cal_text

    saved_mcap = yaml.safe_load(mcap_out.read_text(encoding="utf-8"))
    assert saved_mcap["schema"] == "umi_vive_tcp_v1"
    assert saved_mcap["source"]["mode"] == "mcap"
    assert saved_mcap["source"]["aruco_config"] == str(aruco_config_path)
    mcap_mat = np.asarray(saved_mcap["tracker_tcp"], dtype=np.float64)
    assert float(np.linalg.norm(mcap_mat[:3, 3] - gt_tracker_tcp[:3, 3]) * 1000.0) < 6.0
    assert (
        float(
            np.rad2deg(
                Rotation.from_matrix(mcap_mat[:3, :3].T @ gt_tracker_tcp[:3, :3]).magnitude()
            )
        )
        < 5.0
    )

    # 2. 测试常规离线视频文件输入（.avi / MJPG）。
    video_path = tmp_path / "dual_aruco.avi"
    video_writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        30.0,
        (640, 480),
    )
    assert video_writer.isOpened()
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    for _ in range(12):
        video_writer.write(frame_bgr)
    video_writer.release()

    video_out = tmp_path / "out_video.yaml"
    calibrate_umi.main(
        [
            "vive-tcp",
            "--calibration",
            str(calibration_path),
            "--aruco-config",
            str(aruco_config_path),
            "--input",
            str(video_path),
            "--output",
            str(video_out),
            "--min-frames",
            "6",
            "--frame-stride",
            "2",
        ]
    )
    saved_video = yaml.safe_load(video_out.read_text(encoding="utf-8"))
    assert saved_video["source"]["mode"] == "video"
    assert saved_video["source"]["aruco_config"] == str(aruco_config_path)
    assert saved_video["metrics"]["total_frames"] == 6
    video_mat = np.asarray(saved_video["tracker_tcp"], dtype=np.float64)
    assert float(np.linalg.norm(video_mat[:3, 3] - gt_tracker_tcp[:3, 3]) * 1000.0) < 6.0
    assert (
        float(
            np.rad2deg(
                Rotation.from_matrix(video_mat[:3, :3].T @ gt_tracker_tcp[:3, :3]).magnitude()
            )
        )
        < 5.0
    )


def test_vive_tcp_live_camera_and_apply_calibration_rebinds_time(
    tmp_path, capsys, monkeypatch, tcp_preview_recording,
):
    """实时标定应用外参并更新绑定，Rerun 的最终位姿排在末尾漏检帧之后。"""
    import rerun as rr

    snapshot = _make_snapshot(width=640, height=480, distortion=[0.0, 0.0, 0.0, 0.0])
    snapshot["time"] = {
        "acceptance": "external",
        "capture_backend": "v4l2",
        "timestamp_source": "eof",
        "offset_s": -0.0398,
    }
    calibration_path = tmp_path / "calibration.yaml"
    calibration_path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")

    gt_camera_u_tag = _sample_camera_u_tag()
    gt_u_tag_tcp = load_u_tag_tcp(Path("configs/calibration/T_u_tag_tcp.yaml"))
    gt_tracker_tcp = np.asarray(snapshot["tracker_camera"], dtype=np.float64) @ (
        gt_camera_u_tag @ gt_u_tag_tcp
    )
    frame_rgb = _render_dual_aruco_fisheye(snapshot, gt_camera_u_tag, tag_distance_m=0.08)

    class FakeCamera:
        """用于测试实时采集路径的最小内存相机。"""

        def __init__(self, image: np.ndarray) -> None:
            self._image = image
            self._seq = 0
            self.connected = False
            self.disconnected = False

        def connect(self) -> None:
            self.connected = True

        def disconnect(self) -> None:
            self.disconnected = True

        def sample_at(self) -> CameraSample:
            self._seq += 1
            return CameraSample(
                image=self._image if self._seq <= 6 else np.zeros_like(self._image),
                capture_time_ns=self._seq * 33_000_000,
                sequence=self._seq,
            )

    aruco_config_path = tmp_path / "aruco.yaml"
    aruco_config_path.write_text(
        yaml.safe_dump(
            {
                "dictionary_name": snapshot["gripper"]["dictionary_name"],
                "marker_size_mm": snapshot["gripper"]["marker_size_mm"],
                "left_finger_tag_id": snapshot["gripper"]["left_finger_tag_id"],
                "right_finger_tag_id": snapshot["gripper"]["right_finger_tag_id"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    fake_camera = FakeCamera(frame_rgb)
    output_path = tmp_path / "tracker_tcp.yaml"
    args = SimpleNamespace(
        calibration=calibration_path,
        output=output_path,
        input=None,
        u_tag_tcp=None,
        aruco_config=aruco_config_path,
        tracker_camera=None,
        min_frames=5,
        max_frames=6,
        frame_stride=None,
        image_topic=None,
        duration=2.0,
        no_preview=True,
        apply_calibration=True,
    )
    saved = calibrate_umi.vive_tcp_command(args, camera=fake_camera)
    assert saved == output_path
    assert fake_camera.connected and fake_camera.disconnected
    assert not tcp_preview_recording

    out_text = capsys.readouterr().out
    assert "已保留原有时间标定" in out_text

    updated_cal = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
    verified = verify(updated_cal, require_time=True)
    assert "geometry_digest" not in updated_cal
    assert "geometry_digest" not in updated_cal["time"]
    assert verified["time"]["offset_s"] == pytest.approx(-0.0398)
    applied_mat = np.asarray(verified["tracker_tcp"], dtype=np.float64)
    assert float(np.linalg.norm(applied_mat[:3, 3] - gt_tracker_tcp[:3, 3]) * 1000.0) < 6.0
    assert (
        float(
            np.rad2deg(
                Rotation.from_matrix(applied_mat[:3, :3].T @ gt_tracker_tcp[:3, :3]).magnitude()
            )
        )
        < 5.0
    )

    # 通过 --tracker-camera 替换外部 tracker_camera（默认按 T_cam_tracker 求逆）并 --apply-calibration 时，不自动沿用旧 time 绑定。
    alt_tracker_camera = np.array(
        [
            [1.0, 0.0, 0.0, 0.01],
            [0.0, 0.0, 1.0, -0.02],
            [0.0, -1.0, 0.0, -0.09],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    alt_tc_path = tmp_path / "alt_tracker_camera.yaml"
    alt_tc_path.write_text(
        yaml.safe_dump({"tracker_camera": alt_tracker_camera.tolist()}, sort_keys=False),
        encoding="utf-8",
    )
    fake_camera_2 = FakeCamera(frame_rgb)
    monkeypatch.setattr(
        _umi_vive_tcp_cmd, "time",
        SimpleNamespace(monotonic=lambda: fake_camera_2._seq * 0.033 + 0.001),
    )
    args_alt = SimpleNamespace(
        calibration=calibration_path,
        output=tmp_path / "tracker_tcp_alt.yaml",
        input=None,
        u_tag_tcp=None,
        aruco_config=aruco_config_path,
        tracker_camera=alt_tc_path,
        min_frames=5,
        max_frames=None,
        frame_stride=None,
        image_topic=None,
        duration=0.3,
        no_preview=False,
        apply_calibration=True,
    )
    def check_applied():
        """等待开始前，相机应已释放，外参和标定配置应已写盘。"""
        assert fake_camera_2.disconnected
        saved = yaml.safe_load(args_alt.output.read_text(encoding="utf-8"))
        applied = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
        assert applied["tracker_tcp"] == saved["tracker_tcp"]
        assert applied["time"] is None
        tcp_preview_recording["handumi_umi_vive_tcp_calibration"].disconnect.assert_not_called()

    wait = Mock(side_effect=check_applied)
    monkeypatch.setattr(ManagedRerunViewer, "wait_for_close", wait)
    calibrate_umi.vive_tcp_command(args_alt, camera=fake_camera_2)
    wait.assert_called_once_with()
    stream = tcp_preview_recording["handumi_umi_vive_tcp_calibration"]
    image_view, frames_view = stream.send_blueprint.call_args.args[0].root_container.contents
    assert image_view.origin == "/calibration/vive_tcp_camera"
    assert frames_view.origin == "/calibration/frames"
    stamps = [c.kwargs["duration"] for c in stream.set_time.call_args_list]
    assert stamps[-1] > max(stamps[:-1])
    tcp_logs = [c.args[1] for c in stream.log.call_args_list if c.args[0] == "calibration/frames/tcp"]
    assert isinstance(tcp_logs[-2], rr.Clear)
    saved_tcp = np.asarray(yaml.safe_load(args_alt.output.read_text(encoding="utf-8"))["tracker_tcp"])
    np.testing.assert_allclose(tcp_logs[-1].translation.as_arrow_array()[0].as_py(), saved_tcp[:3, 3])
    reloaded = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
    assert reloaded["time"] is None
    assert np.allclose(reloaded["tracker_camera"], np.linalg.inv(alt_tracker_camera))


def test_vive_tcp_rejects_resolution_mismatch_and_invalid_cli_flags(tmp_path):
    """分辨率不匹配及非法参数组合均被清晰拒绝。"""
    snapshot = _make_snapshot(width=640, height=480, distortion=[0.0, 0.0, 0.0, 0.0])
    estimator = DualTagPoseEstimator(snapshot)
    wrong_image = np.zeros((720, 1280, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="分辨率"):
        estimator.estimate_frame(wrong_image)

    with pytest.raises(SystemExit):
        calibrate_umi.main(["verify-table", "--apply-calibration"])
    with pytest.raises(SystemExit):
        calibrate_umi.main(["verify-table", "--aruco-config", "configs/calibration/gripper_aruco.yaml"])
    with pytest.raises(SystemExit):
        calibrate_umi.main(["verify-table", "--board-height-m", "0.01"])
    with pytest.raises(SystemExit):
        calibrate_umi.main(["vive-tcp", "--frame-height", "0.1"])
    with pytest.raises(SystemExit):
        calibrate_umi.main(["vive-tcp", "--duration", "0"])


def test_decode_compressed_image_cdr_rejects_empty_and_malformed_payloads():
    """空图像负载、非法封装头与截断消息均抛出 ValueError 而非底层 cv2.error。"""
    empty_data_cdr = encode_compressed_image(1_700_000_000_000_000_000, "camera", "jpeg", b"")
    with pytest.raises(ValueError, match="图像负载为空"):
        decode_compressed_image_cdr(empty_data_cdr)

    corrupt_jpeg_cdr = encode_compressed_image(
        1_700_000_000_000_000_000, "camera", "jpeg", b"not-a-jpeg"
    )
    with pytest.raises(ValueError, match="无法解码"):
        decode_compressed_image_cdr(corrupt_jpeg_cdr)

    with pytest.raises(ValueError, match="长度不足"):
        decode_compressed_image_cdr(b"\x00\x01\x00\x00")

    with pytest.raises(ValueError, match="小端 XCDR1"):
        decode_compressed_image_cdr(b"\x00\x00\x00\x00" + b"\x00" * 20)

    with pytest.raises(ValueError, match="超出消息边界|截断"):
        decode_compressed_image_cdr(empty_data_cdr[:-2])


def test_dual_tag_estimator_single_frame_rejection_gates(monkeypatch):
    """覆盖单帧检测缺失、重复标签与几何质量门（重投影、法向夹角、共面偏差）拒绝路径。"""
    snapshot = _make_snapshot(width=640, height=480, distortion=[0.0, 0.0, 0.0, 0.0])
    gt_camera_u_tag = _sample_camera_u_tag()
    estimator = DualTagPoseEstimator(snapshot)

    # 1. 无任何 ArUco 标签。
    blank = np.full((480, 640, 3), 215, dtype=np.uint8)
    obs, markers, reason = estimator.estimate_frame(blank)
    assert obs is None and markers == [] and reason == "no_markers_detected"

    # 2. 缺失目标标签（左指改为非目标 ID）。
    frame = _render_dual_aruco_fisheye(snapshot, gt_camera_u_tag, tag_distance_m=0.08)
    missing_snap = _make_snapshot(width=640, height=480, distortion=[0.0, 0.0, 0.0, 0.0])
    missing_snap["gripper"]["right_finger_tag_id"] = 9
    missing_estimator = DualTagPoseEstimator(missing_snap)
    obs, markers, reason = missing_estimator.estimate_frame(frame)
    assert obs is None and len(markers) == 2 and reason == "missing_target_tag"

    # 3. 重复目标标签（同时存在 ID 0 重复与合法 ID 1）。
    orig_detect = estimator._detector.detectMarkers
    orig_corners, _orig_ids, orig_rejected = orig_detect(estimator._to_grayscale(frame))
    dup_corners = (orig_corners[0], orig_corners[0], orig_corners[1])
    dup_ids = np.array([[0], [0], [1]], dtype=np.int32)
    monkeypatch.setattr(
        estimator,
        "_detector",
        SimpleNamespace(detectMarkers=lambda _img: (dup_corners, dup_ids, orig_rejected)),
    )
    obs, _markers, reason = estimator.estimate_frame(frame)
    assert obs is None and reason == "duplicate_target_tag"

    # 4. 重投影误差超限。
    tight_reproj = DualTagPoseEstimator(snapshot, max_reproj_error_px=0.0)
    obs, _markers, reason = tight_reproj.estimate_frame(frame)
    assert obs is None and reason == "reproj_error_too_large"

    # 5. 两标签法向夹角超限（直接验证 normal_mismatch 质量门）。
    from handumi.calibration.umi_vive_tcp import _TagCandidate

    tilted_rot = gt_camera_u_tag[:3, :3] @ Rotation.from_euler("y", 35.0, degrees=True).as_matrix()
    left_cand = _TagCandidate(
        rotation=gt_camera_u_tag[:3, :3],
        translation_m=gt_camera_u_tag[:3, 3] - 0.04 * gt_camera_u_tag[:3, 0],
        normal=gt_camera_u_tag[:3, 2],
        reproj_error_px=0.2,
    )
    right_tilted = _TagCandidate(
        rotation=tilted_rot,
        translation_m=gt_camera_u_tag[:3, 3] + 0.04 * gt_camera_u_tag[:3, 0],
        normal=tilted_rot[:, 2],
        reproj_error_px=0.2,
    )
    normal_est = DualTagPoseEstimator(snapshot)
    call_idx = {"n": 0}

    def _fake_solve_normal(_corners):
        call_idx["n"] += 1
        return [left_cand] if call_idx["n"] == 1 else [right_tilted]

    monkeypatch.setattr(normal_est, "_solve_marker_candidates", _fake_solve_normal)
    obs, _markers, reason = normal_est.estimate_frame(frame)
    assert obs is None and reason == "normal_mismatch"

    # 6. 两标签共面偏差超限（法向一致但沿法向错位 6 cm）。
    right_offset = _TagCandidate(
        rotation=gt_camera_u_tag[:3, :3],
        translation_m=(
            gt_camera_u_tag[:3, 3]
            + 0.04 * gt_camera_u_tag[:3, 0]
            + 0.06 * gt_camera_u_tag[:3, 2]
        ),
        normal=gt_camera_u_tag[:3, 2],
        reproj_error_px=0.2,
    )
    coplanar_est = DualTagPoseEstimator(snapshot)
    call_idx_2 = {"n": 0}

    def _fake_solve_coplanar(_corners):
        call_idx_2["n"] += 1
        return [left_cand] if call_idx_2["n"] == 1 else [right_offset]

    monkeypatch.setattr(coplanar_est, "_solve_marker_candidates", _fake_solve_coplanar)
    obs, _markers, reason = coplanar_est.estimate_frame(frame)
    assert obs is None and reason == "non_coplanar_tags"


def test_vive_tcp_early_validation_and_viewer_cleanup_on_connect_error(tmp_path, monkeypatch):
    """非法 --min-frames/--frame-stride 在打开相机前即拒绝；相机连接失败时仍断开自建 Rerun viewer。"""
    snapshot = _make_snapshot(width=640, height=480, distortion=[0.0, 0.0, 0.0, 0.0])
    calibration_path = tmp_path / "calibration.yaml"
    calibration_path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")

    class _MustNotOpenCamera:
        def connect(self) -> None:
            raise AssertionError("参数非法时不应打开相机")

    base_args = {
        "calibration": calibration_path,
        "output": tmp_path / "out.yaml",
        "input": None,
        "u_tag_tcp": None,
        "aruco_config": None,
        "tracker_camera": None,
        "min_frames": 0,
        "max_frames": None,
        "frame_stride": None,
        "image_topic": None,
        "duration": 2.0,
        "no_preview": True,
        "apply_calibration": False,
    }
    with pytest.raises(ValueError, match="--min-frames"):
        calibrate_umi.vive_tcp_command(SimpleNamespace(**base_args), camera=_MustNotOpenCamera())

    stride_args = dict(base_args, min_frames=5, frame_stride=0)
    with pytest.raises(ValueError, match="--frame-stride"):
        calibrate_umi.vive_tcp_command(SimpleNamespace(**stride_args), camera=_MustNotOpenCamera())

    # 相机 connect() 抛出异常时，由 collect_vive_tcp_camera 内部创建的 viewer 必须被 disconnect()。
    disconnected = {"viewer": False, "camera": False}

    class _FakeViewer:
        def disconnect(self) -> None:
            disconnected["viewer"] = True

    class _FailingCamera:
        def connect(self) -> None:
            raise RuntimeError("camera open failed")

        def disconnect(self) -> None:
            disconnected["camera"] = True

    monkeypatch.setattr(_umi_vive_tcp_cmd, "_init_vive_tcp_preview", lambda _tc: _FakeViewer())
    with pytest.raises(RuntimeError, match="camera open failed"):
        calibrate_umi.collect_vive_tcp_camera(
            snapshot,
            DualTagPoseEstimator(snapshot),
            duration_s=1.0,
            preview=True,
            camera=_FailingCamera(),
        )
    assert disconnected["viewer"] is True
    assert disconnected["camera"] is False


def test_vive_tcp_rerun_3d_frames_logging_includes_calibrated_tcp():
    """验证 Rerun 3D 日志正确记录 u_tag、TCP 坐标系变换（含最终聚合标签）及清除逻辑。"""
    logged: list[tuple[str, object]] = []

    class FakeRadius:
        @staticmethod
        def ui_points(value: float):
            return ("ui_points", value)

    class FakeViewer:
        Radius = FakeRadius

        @staticmethod
        def Transform3D(**kwargs):
            return ("Transform3D", kwargs)

        @staticmethod
        def Arrows3D(**kwargs):
            return ("Arrows3D", kwargs)

        @staticmethod
        def Points3D(*args, **kwargs):
            return ("Points3D", args, kwargs)

        @staticmethod
        def LineStrips3D(*args, **kwargs):
            return ("LineStrips3D", args, kwargs)

        @staticmethod
        def Clear(**kwargs):
            return ("Clear", kwargs)

        @staticmethod
        def log(path: str, entity: object, *, static: bool = False) -> None:
            logged.append((path, entity))

    tracker_camera = np.asarray(_make_snapshot()["tracker_camera"], dtype=np.float64)
    camera_u_tag = _sample_camera_u_tag()
    u_tag_tcp = load_u_tag_tcp(Path("configs/calibration/T_u_tag_tcp.yaml"))
    camera_tcp = camera_u_tag @ u_tag_tcp
    expected_tracker_tcp = tracker_camera @ camera_tcp

    calibrate_umi._log_vive_tcp_frames_3d(
        FakeViewer,
        tracker_camera=tracker_camera,
        camera_u_tag=camera_u_tag,
        camera_tcp=camera_tcp,
        final=True,
    )
    entries = dict(logged)
    assert "calibration/frames/u_tag" in entries
    assert "calibration/frames/tcp" in entries
    assert "calibration/frames/chain" in entries
    tcp_kind, tcp_kwargs = entries["calibration/frames/tcp"]
    assert tcp_kind == "Transform3D"
    assert np.allclose(tcp_kwargs["translation"], expected_tracker_tcp[:3, 3])
    assert np.allclose(tcp_kwargs["mat3x3"], expected_tracker_tcp[:3, :3])
    assert entries["calibration/frames/tcp/origin"][2]["labels"] == ["TCP (Final)"]

    logged.clear()
    calibrate_umi._log_vive_tcp_frames_3d(
        FakeViewer,
        tracker_camera=tracker_camera,
        camera_u_tag=None,
        camera_tcp=None,
    )
    cleared = dict(logged)
    assert cleared["calibration/frames/u_tag"][0] == "Clear"
    assert cleared["calibration/frames/tcp"][0] == "Clear"
    assert cleared["calibration/frames/chain"][0] == "Clear"


def test_load_gripper_aruco_config_valid_and_invalid(tmp_path):
    """验证默认夹爪 ArUco 配置加载与各类非法参数校验。"""
    default_cfg = load_gripper_aruco_config(DEFAULT_GRIPPER_ARUCO)
    assert default_cfg == GripperArucoConfig(
        dictionary_name="DICT_4X4_50",
        marker_size_mm=16.0,
        left_finger_tag_id=48,
        right_finger_tag_id=47,
    )

    with pytest.raises(FileNotFoundError, match="--aruco-config"):
        load_gripper_aruco_config(tmp_path / "missing_aruco.yaml")

    invalid_cases = [
        ([], "YAML 映射对象"),
        ({"dictionary_name": "DICT_4X4_50"}, "缺少必填字段"),
        (
            {
                "dictionary_name": "",
                "marker_size_mm": 16.0,
                "left_finger_tag_id": 48,
                "right_finger_tag_id": 47,
            },
            "dictionary_name",
        ),
        (
            {
                "dictionary_name": "DICT_UNKNOWN",
                "marker_size_mm": 16.0,
                "left_finger_tag_id": 48,
                "right_finger_tag_id": 47,
            },
            "不支持的 ArUco 字典",
        ),
        (
            {
                "dictionary_name": "ArucoDetector",
                "marker_size_mm": 16.0,
                "left_finger_tag_id": 48,
                "right_finger_tag_id": 47,
            },
            "不支持的 ArUco 字典",
        ),
        (
            {
                "dictionary_name": "DICT_4X4_50",
                "marker_size_mm": 0.0,
                "left_finger_tag_id": 48,
                "right_finger_tag_id": 47,
            },
            "marker_size_mm",
        ),
        (
            {
                "dictionary_name": "DICT_4X4_50",
                "marker_size_mm": True,
                "left_finger_tag_id": 48,
                "right_finger_tag_id": 47,
            },
            "marker_size_mm",
        ),
        (
            {
                "dictionary_name": "DICT_4X4_50",
                "marker_size_mm": float("nan"),
                "left_finger_tag_id": 48,
                "right_finger_tag_id": 47,
            },
            "marker_size_mm",
        ),
        (
            {
                "dictionary_name": "DICT_4X4_50",
                "marker_size_mm": 16.0,
                "left_finger_tag_id": -1,
                "right_finger_tag_id": 47,
            },
            "left_finger_tag_id",
        ),
        (
            {
                "dictionary_name": "DICT_4X4_50",
                "marker_size_mm": 16.0,
                "left_finger_tag_id": 48,
                "right_finger_tag_id": True,
            },
            "right_finger_tag_id",
        ),
        (
            {
                "dictionary_name": "DICT_4X4_50",
                "marker_size_mm": 16.0,
                "left_finger_tag_id": 50,
                "right_finger_tag_id": 47,
            },
            "超出字典",
        ),
        (
            {
                "dictionary_name": "DICT_4X4_50",
                "marker_size_mm": 16.0,
                "left_finger_tag_id": 48,
                "right_finger_tag_id": 48,
            },
            "不能相同",
        ),
    ]
    for idx, (payload, pattern) in enumerate(invalid_cases):
        bad_file = tmp_path / f"bad_{idx}.yaml"
        bad_file.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_gripper_aruco_config(bad_file)


def test_vive_tcp_defaults_to_repo_gripper_aruco_config(tmp_path):
    """未传入 --aruco-config 时默认加载 configs/calibration/gripper_aruco.yaml（左 48 / 右 47 / 16mm）。"""
    # calibration.yaml 仍保留旧的 ID 0 / ID 1 / 24mm，验证 vive-tcp 优先使用默认 aruco_config。
    snapshot = _make_snapshot(width=1280, height=720, distortion=[0.0, 0.0, 0.0, 0.0])
    snapshot["intrinsics"] = [1200.0, 1200.0, 640.0, 360.0]
    calibration_path = tmp_path / "calibration.yaml"
    calibration_path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")

    render_snap = _make_snapshot(width=1280, height=720, distortion=[0.0, 0.0, 0.0, 0.0])
    render_snap["intrinsics"] = [1200.0, 1200.0, 640.0, 360.0]
    render_snap["gripper"].update(
        {
            "dictionary_name": "DICT_4X4_50",
            "marker_size_mm": 16.0,
            "left_finger_tag_id": 48,
            "right_finger_tag_id": 47,
        }
    )
    gt_camera_u_tag = _sample_camera_u_tag()
    gt_u_tag_tcp = load_u_tag_tcp(Path("configs/calibration/T_u_tag_tcp.yaml"))
    gt_tracker_tcp = np.asarray(snapshot["tracker_camera"], dtype=np.float64) @ (
        gt_camera_u_tag @ gt_u_tag_tcp
    )
    frame_rgb = _render_dual_aruco_fisheye(render_snap, gt_camera_u_tag, tag_distance_m=0.08)
    ok, png_buf = cv2.imencode(".png", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    assert ok
    png_bytes = png_buf.tobytes()

    bag_dir = tmp_path / "bag_default_aruco"
    with Ros2McapBagWriter(bag_dir) as writer:
        for i in range(8):
            writer.write_compressed_image(
                1_700_000_000_000_000_000 + i * 33_333_333, "camera", png_bytes
            )

    out_path = tmp_path / "tracker_tcp_default_aruco.yaml"
    calibrate_umi.main(
        [
            "vive-tcp",
            "--calibration",
            str(calibration_path),
            "--input",
            str(bag_dir),
            "--output",
            str(out_path),
            "--min-frames",
            "8",
        ]
    )
    saved = yaml.safe_load(out_path.read_text(encoding="utf-8"))
    assert saved["source"]["aruco_config"] == str(DEFAULT_GRIPPER_ARUCO)
    mat = np.asarray(saved["tracker_tcp"], dtype=np.float64)
    # 16 mm 小标签经合成透视栅格化后存在轻微角点离散误差，允许 8 mm / 7° 容差。
    assert float(np.linalg.norm(mat[:3, 3] - gt_tracker_tcp[:3, 3]) * 1000.0) < 8.0
    assert (
        float(np.rad2deg(Rotation.from_matrix(mat[:3, :3].T @ gt_tracker_tcp[:3, :3]).magnitude()))
        < 7.0
    )


def test_load_tracker_camera_yaml_inverts_by_default_and_supports_no_invert(tmp_path):
    """load_tracker_camera_yaml 默认将 T_cam_tracker 求逆为 T_tracker_cam，invert=False 时保留原值。"""
    raw_mat = np.array(
        [
            [1.0, 0.0, 0.0, -0.002],
            [0.0, 0.0, 1.0, 0.017],
            [0.0, -1.0, 0.0, -0.080],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    tc_path = tmp_path / "tracker_camera.yaml"
    tc_path.write_text(
        yaml.safe_dump({"tracker_camera": raw_mat.tolist()}, sort_keys=False),
        encoding="utf-8",
    )

    assert np.allclose(load_tracker_camera_yaml(tc_path), np.linalg.inv(raw_mat))
    assert np.allclose(load_tracker_camera_yaml(tc_path, invert=False), raw_mat)


def test_vive_tcp_cli_tracker_camera_no_invert_and_validation(tmp_path):
    """vive-tcp 传入 --tracker-camera --no-invert 时保留原矩阵，未传 --tracker-camera 时拒绝 --no-invert。"""
    snapshot = _make_snapshot(width=1280, height=720, distortion=[0.0, 0.0, 0.0, 0.0])
    snapshot["intrinsics"] = [1200.0, 1200.0, 640.0, 360.0]
    calibration_path = tmp_path / "calibration.yaml"
    calibration_path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")

    with pytest.raises(SystemExit):
        calibrate_umi.main(["vive-tcp", "--calibration", str(calibration_path), "--no-invert"])

    render_snap = _make_snapshot(width=1280, height=720, distortion=[0.0, 0.0, 0.0, 0.0])
    render_snap["intrinsics"] = [1200.0, 1200.0, 640.0, 360.0]
    render_snap["gripper"].update(
        {
            "dictionary_name": "DICT_4X4_50",
            "marker_size_mm": 16.0,
            "left_finger_tag_id": 48,
            "right_finger_tag_id": 47,
        }
    )
    gt_camera_u_tag = _sample_camera_u_tag()
    frame_rgb = _render_dual_aruco_fisheye(render_snap, gt_camera_u_tag, tag_distance_m=0.08)
    ok, png_buf = cv2.imencode(".png", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    assert ok
    png_bytes = png_buf.tobytes()

    bag_dir = tmp_path / "bag_no_invert"
    with Ros2McapBagWriter(bag_dir) as writer:
        for i in range(8):
            writer.write_compressed_image(
                1_700_000_000_000_000_000 + i * 33_333_333, "camera", png_bytes
            )

    ext_tc = np.array(
        [
            [1.0, 0.0, 0.0, 0.003],
            [0.0, 0.0, -1.0, -0.075],
            [0.0, 1.0, 0.0, -0.014],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ext_tc_path = tmp_path / "ext_tracker_camera.yaml"
    ext_tc_path.write_text(
        yaml.safe_dump({"tracker_camera": ext_tc.tolist()}, sort_keys=False),
        encoding="utf-8",
    )

    out_path = tmp_path / "tracker_tcp_no_invert.yaml"
    calibrate_umi.main(
        [
            "vive-tcp",
            "--calibration",
            str(calibration_path),
            "--input",
            str(bag_dir),
            "--tracker-camera",
            str(ext_tc_path),
            "--no-invert",
            "--output",
            str(out_path),
            "--min-frames",
            "8",
        ]
    )
    saved = yaml.safe_load(out_path.read_text(encoding="utf-8"))
    assert np.allclose(saved["tracker_camera"], ext_tc)
