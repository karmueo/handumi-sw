"""ROS2 MCAP 写入器、增量设备采样与 handumi mcap 命令测试。"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from mcap.reader import make_reader

from handumi.calibration.control_tcp import ControllerTcpCalibration
from handumi.cameras.base import CameraSample
from handumi.cameras.opencv import OpenCVCameraDevice
from handumi.scripts import cli
from handumi.scripts.record_mcap import (
    _format_status_markdown,
    _RerunMcapViewer,
    build_parser,
    resolve_capture_settings,
    run_mcap_capture,
)
from handumi.tracking.base import ControllerPairSample
from handumi.tracking.vive import ViveTrackingProvider
from handumi.utils.ros2_mcap import (
    COMPRESSED_IMAGE_SCHEMA_NAME,
    POSE_STAMPED_SCHEMA_NAME,
    Ros2McapBagWriter,
    encode_compressed_image,
    encode_pose_stamped,
)


def _decode_pose_stamped_cdr(payload: bytes) -> tuple[int, int, str, tuple[float, ...]]:
    """按 XCDR1 小端规则解析 PoseStamped 字节流，用于独立验证对齐与数值。"""
    assert payload[:4] == b"\x00\x01\x00\x00"
    offset = 4
    sec, nanosec = struct.unpack_from("<iI", payload, offset)
    offset += 8
    (frame_len,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    frame_id = payload[offset : offset + frame_len - 1].decode("utf-8")
    offset += frame_len
    rel = offset - 4
    if rel % 8:
        offset += 8 - (rel % 8)
    pose = struct.unpack_from("<7d", payload, offset)
    assert offset + 56 == len(payload)
    return sec, nanosec, frame_id, pose


def _decode_compressed_image_cdr(payload: bytes) -> tuple[int, int, str, str, bytes]:
    """按 XCDR1 小端规则解析 CompressedImage 字节流，用于独立验证对齐与内容。"""
    assert payload[:4] == b"\x00\x01\x00\x00"
    offset = 4
    sec, nanosec = struct.unpack_from("<iI", payload, offset)
    offset += 8

    (frame_len,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    frame_id = payload[offset : offset + frame_len - 1].decode("utf-8")
    offset += frame_len

    rel = offset - 4
    if rel % 4:
        offset += 4 - (rel % 4)
    (fmt_len,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    fmt = payload[offset : offset + fmt_len - 1].decode("utf-8")
    offset += fmt_len

    rel = offset - 4
    if rel % 4:
        offset += 4 - (rel % 4)
    (data_len,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    data = payload[offset : offset + data_len]
    assert offset + data_len == len(payload)
    return sec, nanosec, frame_id, fmt, data


@pytest.mark.parametrize("frame_id", ["", "a", "ab", "abc", "abcd", "vive_world", "cam_0123456"])
def test_cdr_pose_alignment_all_remainders(frame_id: str) -> None:
    """覆盖不同 frame_id 长度以验证 PoseStamped 的 8 字节 CDR 对齐。"""
    stamp_ns = 1_700_000_123_456_789_012
    pose = [0.1, -0.2, 0.3, 0.0, 0.70710678, 0.0, 0.70710678]
    raw = encode_pose_stamped(stamp_ns, frame_id, pose)
    sec, nanosec, decoded_frame, decoded_pose = _decode_pose_stamped_cdr(raw)
    assert sec == 1_700_000_123
    assert nanosec == 456_789_012
    assert decoded_frame == frame_id
    assert decoded_pose == pytest.approx(tuple(pose))


@pytest.mark.parametrize("frame_id", ["", "cam", "camera", "right_wrist_cam"])
def test_cdr_compressed_image_roundtrip(frame_id: str) -> None:
    """验证 CompressedImage CDR 序列化与字节对齐。"""
    stamp_ns = 1_700_000_000_987_654_321
    jpeg_stub = b"\xff\xd8\xff\xe0hello_jpeg\xff\xd9"
    raw = encode_compressed_image(stamp_ns, frame_id, "jpeg", jpeg_stub)
    sec, nanosec, decoded_frame, fmt, data = _decode_compressed_image_cdr(raw)
    assert sec == 1_700_000_000
    assert nanosec == 987_654_321
    assert decoded_frame == frame_id
    assert fmt == "jpeg"
    assert data == jpeg_stub


def test_ros2_mcap_bag_writer_and_metadata(tmp_path: Path) -> None:
    """验证生成的 .mcap 与 metadata.yaml 符合 rosbag2 规范，并检查目录覆盖保护。"""
    bag_dir = tmp_path / "calib_bag"
    with Ros2McapBagWriter(bag_dir) as writer:
        writer.write_pose_stamped(1_700_000_000_100_000_000, "vive_world", [1, 2, 3, 0, 0, 0, 1])
        writer.write_compressed_image(1_700_000_000_200_000_000, "camera", b"\xff\xd8\xff\xd9")
        writer.write_pose_stamped(1_700_000_000_350_000_000, "vive_world", [1.1, 2, 3, 0, 0, 0, 1])

    summary = writer.close()  # 幂等关闭应返回同一汇总。
    assert summary.image_count == 1
    assert summary.pose_count == 2
    assert summary.total_count == 3
    assert summary.duration_ns == 250_000_000
    assert summary.mcap_path == bag_dir / "calib_bag_0.mcap"
    assert summary.metadata_path == bag_dir / "metadata.yaml"

    with summary.mcap_path.open("rb") as stream:
        reader = make_reader(stream)
        header = reader.get_header()
        assert header.profile == "ros2"
        mcap_summary = reader.get_summary()
        assert mcap_summary is not None
        schema_names = {schema.name for schema in mcap_summary.schemas.values()}
        assert schema_names == {COMPRESSED_IMAGE_SCHEMA_NAME, POSE_STAMPED_SCHEMA_NAME}
        topics = {channel.topic for channel in mcap_summary.channels.values()}
        assert topics == {"/camera/image_raw/compressed", "/tracker/pose"}
        messages = list(reader.iter_messages())
        assert len(messages) == 3

    meta = yaml.safe_load(summary.metadata_path.read_text(encoding="utf-8"))
    info = meta["rosbag2_bagfile_information"]
    assert info["storage_identifier"] == "mcap"
    assert info["message_count"] == 3
    assert info["duration"]["nanoseconds"] == 250_000_000
    assert info["starting_time"]["nanoseconds_since_epoch"] == 1_700_000_000_100_000_000
    assert info["relative_file_paths"] == ["calib_bag_0.mcap"]

    # 默认禁止覆盖非空目录。
    with pytest.raises(FileExistsError):
        Ros2McapBagWriter(bag_dir, overwrite=False)

    # overwrite=True 应允许清空重建。
    with Ros2McapBagWriter(bag_dir, overwrite=True) as overwritten:
        overwritten.write_pose_stamped(1_700_000_001_000_000_000, "vive_world", [0, 0, 0, 0, 0, 0, 1])
    assert yaml.safe_load((bag_dir / "metadata.yaml").read_text(encoding="utf-8"))[
        "rosbag2_bagfile_information"
    ]["message_count"] == 1


@pytest.mark.skipif(
    not Path("/opt/ros/humble/setup.bash").exists()
    or not Path("/opt/ros/humble/bin/ros2").exists()
    or shutil.which("python3", path="/usr/bin") is None,
    reason="本机未安装 ROS2 Humble，跳过交叉工具校验",
)
def test_ros2_humble_cross_validation(tmp_path: Path) -> None:
    """使用系统 ROS2 Humble 工具链反序列化并检验 ros2 bag info 兼容性。"""
    bag_dir = tmp_path / "humble_check"
    with Ros2McapBagWriter(bag_dir) as writer:
        writer.write_pose_stamped(
            1_700_000_000_111_000_000,
            "custom_world",
            [0.25, -0.5, 1.5, 0.0, 0.0, 0.0, 1.0],
        )
        writer.write_compressed_image(
            1_700_000_000_222_000_000,
            "custom_cam",
            b"\xff\xd8\xff\xe0test\xff\xd9",
        )

    # 在子进程显式加载 ROS2 Humble 环境，使测试不依赖调用方 shell 是否已 source 或清空 PYTHONPATH。
    info_out = subprocess.check_output(
        [
            "bash",
            "-c",
            'set -e; source /opt/ros/humble/setup.bash >/dev/null 2>&1; exec "$@"',
            "_",
            "/opt/ros/humble/bin/ros2",
            "bag",
            "info",
            str(bag_dir),
        ],
        text=True,
        stderr=subprocess.STDOUT,
    )
    assert "Storage id:        mcap" in info_out
    assert "Messages:          2" in info_out
    assert "/camera/image_raw/compressed" in info_out
    assert "/tracker/pose" in info_out

    probe = subprocess.check_output(
        [
            "bash",
            "-c",
            'set -e; source /opt/ros/humble/setup.bash >/dev/null 2>&1; exec "$@"',
            "_",
            "/usr/bin/python3",
            "-c",
            (
                "import sys, rosbag2_py\n"
                "from rclpy.serialization import deserialize_message\n"
                "from geometry_msgs.msg import PoseStamped\n"
                "from sensor_msgs.msg import CompressedImage\n"
                "reader = rosbag2_py.SequentialReader()\n"
                "reader.open(rosbag2_py.StorageOptions(uri=sys.argv[1], storage_id='mcap'), "
                "rosbag2_py.ConverterOptions('cdr', 'cdr'))\n"
                "seen = []\n"
                "while reader.has_next():\n"
                "    topic, data, _ = reader.read_next()\n"
                "    if topic == '/tracker/pose':\n"
                "        msg = deserialize_message(data, PoseStamped)\n"
                "        seen.append((topic, msg.header.frame_id, msg.pose.position.x, msg.pose.position.z))\n"
                "    else:\n"
                "        msg = deserialize_message(data, CompressedImage)\n"
                "        seen.append((topic, msg.header.frame_id, msg.format, bytes(msg.data)))\n"
                "print(seen)\n"
            ),
            str(bag_dir),
        ],
        text=True,
    )
    assert "('/tracker/pose', 'custom_world', 0.25, 1.5)" in probe
    assert "('/camera/image_raw/compressed', 'custom_cam', 'jpeg', b'\\xff\\xd8\\xff\\xe0test\\xff\\xd9')" in probe


def test_vive_and_camera_samples_since() -> None:
    """验证 ViveTrackingProvider 与 OpenCVCameraDevice 的增量读取方法。"""
    identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    provider = ViveTrackingProvider(None, ControllerTcpCalibration(identity, identity))
    invalid = ControllerPairSample.empty("vive")
    invalid = ControllerPairSample(
        **{
            **invalid.__dict__,
            "right_tracked": False,
            "pc_monotonic_ns": 100,
            "sequence": 999_999_999,
        }
    )
    valid_1 = ControllerPairSample(
        **{
            **ControllerPairSample.empty("vive").__dict__,
            "right_tracked": True,
            "right_pose_valid": True,
            "right_device_controller_pose": np.array([1, 0, 0, 0, 0, 0, 1], dtype=np.float32),
            "pc_monotonic_ns": 200,
            "sequence": 1,
        }
    )
    valid_2 = ControllerPairSample(
        **{
            **valid_1.__dict__,
            "right_device_controller_pose": np.array([2, 0, 0, 0, 0, 0, 1], dtype=np.float32),
            "pc_monotonic_ns": 300,
            "sequence": 2,
        }
    )
    provider._history.extend([valid_1, invalid, valid_2])
    assert [s.sequence for s in provider.samples_since(0)] == [1, 2]
    assert [s.sequence for s in provider.samples_since(1)] == [2]

    cam = OpenCVCameraDevice(index_or_path=0, fps=30, width=64, height=48)
    cam._state = "streaming"
    frame_1 = CameraSample(image=np.zeros((48, 64, 3), dtype=np.uint8), capture_time_ns=10, sequence=1)
    frame_2 = CameraSample(image=np.ones((48, 64, 3), dtype=np.uint8), capture_time_ns=20, sequence=2)
    cam._samples.extend([frame_1, frame_2])
    assert [s.sequence for s in cam.samples_since(0)] == [1, 2]
    assert [s.sequence for s in cam.samples_since(1)] == [2]


def test_resolve_capture_settings_from_rig_and_cli_overrides(tmp_path: Path) -> None:
    """验证 rig.yaml 默认读取、CLI 覆盖以及占位路径校验。"""
    rig_path = tmp_path / "rig.yaml"
    rig_path.write_text(
        yaml.safe_dump(
            {
                "recording": {"cameras": ["wrist"], "fps": 30},
                "cameras": {
                    "wrist": {
                        "index_or_path": "/dev/video2",
                        "width": 1280,
                        "height": 720,
                        "fps": 60,
                        "fourcc": "MJPG",
                    }
                },
                "umi": {"survive_configfile": str(tmp_path / "survive.json")},
            }
        ),
        encoding="utf-8",
    )

    parser = build_parser()
    args = parser.parse_args(["--rig-config", str(rig_path), "--width", "640", "--camera-device", "0"])
    settings = resolve_capture_settings(args, rig_explicit=True)
    assert settings.output_dir.parent == Path("outputs")
    assert re.fullmatch(r"mcap_handumi_\d{4}(-\d{2}){4}_\d{2}", settings.output_dir.name)
    assert settings.camera_device == 0
    assert settings.width == 640
    assert settings.height == 720
    assert settings.fps == 60
    assert settings.survive_configfile == tmp_path / "survive.json"

    # rig 中为占位符且未传 --camera-device 时应报错。
    rig_path.write_text(
        yaml.safe_dump(
            {"cameras": {"wrist": {"index_or_path": "/dev/v4l/by-path/REPLACE_WITH_CAMERA-video-index0"}}}
        ),
        encoding="utf-8",
    )
    args_placeholder = parser.parse_args(["--rig-config", str(rig_path)])
    with pytest.raises(ValueError, match="REPLACE_WITH_CAMERA"):
        resolve_capture_settings(args_placeholder, rig_explicit=True)


@pytest.mark.parametrize("option", ["-name", "-n", "--name"])
def test_mcap_output_name(tmp_path: Path, option: str) -> None:
    """验证各名称选项均在指定根目录下创建录包路径。"""
    args = build_parser().parse_args(["-o", str(tmp_path), option, "trial", "--camera-device", "0"])
    assert resolve_capture_settings(args).output_dir == tmp_path / "trial"


@pytest.mark.parametrize("name", ["", " ", ".", "..", "../bag", "/bag", "a/b"])
def test_mcap_invalid_name(name: str) -> None:
    """拒绝空名称和可能改变输出层级的路径。"""
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["-n", name])
    assert error.value.code == 2


class _FakeTracker:
    """提供可控序列的模拟 Vive Tracker。"""

    def __init__(self, pre_samples: list[ControllerPairSample], rec_samples: list[ControllerPairSample]):
        self._samples = list(pre_samples)
        self._rec_samples = list(rec_samples)
        self.started = False
        self.stopped = False
        self.switched = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def switch_to_recording(self) -> None:
        if not self.switched:
            self._samples.extend(self._rec_samples)
            self.switched = True

    def latest(self) -> ControllerPairSample:
        return self._samples[-1] if self._samples else ControllerPairSample.empty("vive")

    def samples_since(self, after_sequence: int = 0) -> list[ControllerPairSample]:
        return [s for s in self._samples if s.right_tracked and s.sequence > after_sequence]


class _FakeCamera:
    """提供可控序列的模拟相机。"""

    timestamp_source = "eof"

    def __init__(self, pre_frames: list[CameraSample], rec_frames: list[CameraSample]):
        self._frames = list(pre_frames)
        self._rec_frames = list(rec_frames)
        self.connected = False
        self.disconnected = False
        self.switched = False

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.disconnected = True

    def switch_to_recording(self) -> None:
        if not self.switched:
            self._frames.extend(self._rec_frames)
            self.switched = True

    def samples_since(self, after_sequence: int = 0) -> list[CameraSample]:
        return [f for f in self._frames if f.sequence > after_sequence]


def _make_pose_sample(seq: int, stamp_ns: int, x: float) -> ControllerPairSample:
    """构造测试用有效位姿样本。"""
    return ControllerPairSample(
        **{
            **ControllerPairSample.empty("vive").__dict__,
            "right_tracked": True,
            "right_pose_valid": True,
            "right_device_controller_pose": np.array([x, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "pc_monotonic_ns": stamp_ns,
            "sequence": seq,
        }
    )


@pytest.mark.parametrize("stage", ["standby", "recording"])
def test_mcap_status_uses_large_text_for_every_line(tmp_path: Path, stage: str) -> None:
    """待机和录制时，含路径、话题和快捷键的所有行均使用一级标题。"""
    args = build_parser().parse_args(["-o", str(tmp_path / "bag_test"), "--camera-device", "0"])
    markdown = _format_status_markdown(
        stage=stage, settings=resolve_capture_settings(args, rig_explicit=False),
        camera_ok=True, tracker_ok=True, image_count=12, pose_count=34, elapsed_s=1.5,
    )
    lines = markdown.split("\n\n")
    assert len(lines) == 10
    assert all(line.startswith("# ") and "`" not in line for line in lines)
    assert r"bag\_test" in lines[-2]
    assert "Space / Enter" in lines[-1]


@pytest.mark.parametrize("interactive", [True, False])
def test_run_mcap_capture_standby_cancel_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    interactive: bool,
) -> None:
    """待机时终端在日志后重绘，重定向时去重，按 q 退出不生成输出目录。"""
    monkeypatch.setattr(sys.stdout, "isatty", lambda: interactive)
    monkeypatch.setattr("handumi.scripts.record_mcap._PREVIEW_INTERVAL_S", 0.0)
    out_dir = tmp_path / "cancelled_bag"
    parser = build_parser()
    args = parser.parse_args(
        ["-o", str(out_dir.parent), "-n", out_dir.name, "--camera-device", "0", "--no-preview"]
    )
    settings = resolve_capture_settings(args, rig_explicit=False)

    tracker = _FakeTracker([_make_pose_sample(1, time.monotonic_ns(), 0.1)], [])
    camera = _FakeCamera(
        [CameraSample(image=np.zeros((16, 16, 3), dtype=np.uint8), capture_time_ns=time.monotonic_ns(), sequence=1)],
        [],
    )

    def keys():
        """在两次状态刷新之间插入一条设备日志。"""
        yield ""
        print("Tracker log")
        yield ""
        yield "q"

    key_stream = keys()
    summary = run_mcap_capture(
        settings,
        tracker=tracker,
        camera=camera,
        read_key_override=lambda: next(key_stream, "q"),
    )
    assert summary is None
    output = capsys.readouterr().out
    prompt = "[STANDBY] 相机: 就绪 | Tracker: 追踪中 | 按 Space/Enter 开始录制"
    if interactive:
        assert output.count(prompt) == 2
        assert output.rstrip().endswith("Tracker log\n\r\033[2K" + prompt)
    else:
        assert output.count(prompt) == 1
        assert "\033" not in output
    assert not out_dir.exists()
    assert tracker.started and tracker.stopped
    assert camera.connected and camera.disconnected


def test_run_mcap_capture_keyboard_record_and_flush(tmp_path: Path) -> None:
    """验证待机丢弃历史缓存 -> 按空格开始 -> 异步全量写入 -> 按空格停止完整落盘。"""
    out_dir = tmp_path / "recorded_bag"
    parser = build_parser()
    args = parser.parse_args(
        [
            "-o",
            str(out_dir.parent),
            "-n",
            out_dir.name,
            "--camera-device",
            "0",
            "--no-preview",
            "--image-topic",
            "/cam/compressed",
            "--pose-topic",
            "/vive/pose",
        ]
    )
    settings = resolve_capture_settings(args, rig_explicit=False)

    now_ns = time.monotonic_ns()
    # 待机阶段缓冲样本应被丢弃，仅写入开始录制之后产生的新样本。
    pre_pose = [_make_pose_sample(1, now_ns - 50_000_000, -1.0)]
    rec_pose = [
        _make_pose_sample(2, now_ns + 10_000_000, 0.2),
        _make_pose_sample(3, now_ns + 20_000_000, 0.3),
        _make_pose_sample(4, now_ns + 30_000_000, 0.4),
    ]
    pre_cam = [CameraSample(image=np.zeros((16, 16, 3), dtype=np.uint8), capture_time_ns=now_ns - 50_000_000, sequence=1)]
    rec_cam = [
        CameraSample(image=np.full((16, 16, 3), 255, dtype=np.uint8), capture_time_ns=now_ns + 15_000_000, sequence=2),
        CameraSample(image=np.full((16, 16, 3), 128, dtype=np.uint8), capture_time_ns=now_ns + 35_000_000, sequence=3),
    ]

    tracker = _FakeTracker(pre_pose, rec_pose)
    camera = _FakeCamera(pre_cam, rec_cam)

    step = 0

    def next_key() -> str:
        nonlocal step
        step += 1
        if step == 2:
            return " "  # 开始录制（此时 pre_pose/pre_cam 被丢弃）。
        if step == 3:
            tracker.switch_to_recording()
            camera.switch_to_recording()
            return ""
        if step >= 5:
            return " "  # 停止并保存。
        return ""

    summary = run_mcap_capture(
        settings,
        tracker=tracker,
        camera=camera,
        read_key_override=next_key,
    )
    assert summary is not None
    assert summary.image_count == 2
    assert summary.pose_count == 3
    assert summary.total_count == 5

    with summary.mcap_path.open("rb") as stream:
        reader = make_reader(stream)
        msgs = list(reader.iter_messages())
        assert len(msgs) == 5
        topics = [channel.topic for _, channel, _ in msgs]
        assert topics.count("/cam/compressed") == 2
        assert topics.count("/vive/pose") == 3
        # 确保是按真实时间顺序交错写入。
        log_times = [msg.log_time for _, _, msg in msgs]
        assert log_times == sorted(log_times)


def test_cli_routes_mcap_help(capsys: pytest.CaptureFixture[str]) -> None:
    """验证 `handumi mcap --help` 正确路由到 record_mcap。"""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["mcap", "--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "handumi mcap" in captured.out
    assert "--image-topic" in captured.out
    assert "--pose-topic" in captured.out


def test_run_mcap_capture_duration_auto_stop(tmp_path: Path) -> None:
    """验证 --duration 与 --auto-start 能在达到时长后自动结束并落盘。"""
    out_dir = tmp_path / "timed_bag"
    parser = build_parser()
    args = parser.parse_args(
        [
            "-o",
            str(out_dir.parent),
            "-n",
            out_dir.name,
            "--rig-config",
            str(tmp_path / "nonexistent_rig.yaml"),
            "--camera-device",
            "0",
            "--no-preview",
            "--auto-start",
            "--duration",
            "0.05",
        ]
    )
    settings = resolve_capture_settings(args, rig_explicit=False)
    now_ns = time.monotonic_ns()
    tracker = _FakeTracker([], [_make_pose_sample(1, now_ns + 1_000_000, 0.5)])
    camera = _FakeCamera(
        [],
        [CameraSample(image=np.zeros((8, 8, 3), dtype=np.uint8), capture_time_ns=now_ns + 2_000_000, sequence=1)],
    )
    # _begin_recording 之后向假设备注入新样本。
    orig_writer = Ros2McapBagWriter

    def factory_with_inject(*f_args, **f_kwargs):
        tracker.switch_to_recording()
        camera.switch_to_recording()
        return orig_writer(*f_args, **f_kwargs)

    summary = run_mcap_capture(
        settings,
        tracker=tracker,
        camera=camera,
        read_key_override=lambda: "",
        writer_factory=factory_with_inject,
    )
    assert summary is not None
    assert summary.image_count == 1
    assert summary.pose_count == 1
    assert summary.mcap_path.exists()
    assert summary.metadata_path.exists()


def test_rerun_viewer_disconnect_terminates_process() -> None:
    """验证关闭 Rerun Viewer 时即使流刷新异常也会同步终止子进程。"""
    import sys
    from unittest.mock import MagicMock

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    stream = MagicMock()
    stream.flush.side_effect = RuntimeError("flush failed")

    viewer = _RerunMcapViewer(stream, rr=MagicMock(), process=proc)
    with pytest.raises(RuntimeError, match="flush failed"):
        viewer.disconnect()

    stream.disconnect.assert_called_once()
    assert proc.poll() is not None


def test_run_mcap_capture_closes_spawned_viewer_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证录制保存退出后同步关闭由本次会话启动的 Rerun 预览器。"""
    out_dir = tmp_path / "preview_exit_bag"
    parser = build_parser()
    args = parser.parse_args(
        [
            "-o",
            str(out_dir.parent),
            "-n",
            out_dir.name,
            "--rig-config",
            str(tmp_path / "missing_rig.yaml"),
            "--camera-device",
            "0",
            "--auto-start",
            "--duration",
            "0.02",
        ]
    )
    settings = resolve_capture_settings(args, rig_explicit=False)

    class _DummyViewer:
        def __init__(self) -> None:
            self.logged = False
            self.disconnected = False

        def log_frame(self, **kwargs) -> None:
            self.logged = True

        def disconnect(self) -> None:
            self.disconnected = True

    dummy_viewer = _DummyViewer()
    monkeypatch.setattr("handumi.scripts.record_mcap._start_mcap_viewer", lambda no_preview: dummy_viewer)

    now_ns = time.monotonic_ns()
    tracker = _FakeTracker([], [_make_pose_sample(1, now_ns + 1_000_000, 0.2)])
    camera = _FakeCamera(
        [],
        [CameraSample(image=np.zeros((8, 8, 3), dtype=np.uint8), capture_time_ns=now_ns + 2_000_000, sequence=1)],
    )
    summary = run_mcap_capture(
        settings,
        tracker=tracker,
        camera=camera,
        read_key_override=lambda: "",
    )
    assert summary is not None
    assert dummy_viewer.disconnected is True


def test_rerun_viewer_logs_rgb_and_caches_static_tracker_children() -> None:
    """验证预览直接发送 RGB 图像，且静态坐标轴只记录一次。"""
    from unittest.mock import MagicMock

    import rerun as rr

    stream = MagicMock()
    viewer = _RerunMcapViewer(stream, rr=rr)
    viewer.init_scene()
    stream.reset_mock()

    pose = _make_pose_sample(1, 1_000_000_000, 0.1)
    viewer.log_frame(
        stamp_ns=1_000_000_000,
        image=np.zeros((1080, 1920, 3), dtype=np.uint8),
        pose_sample=pose,
        status_markdown="ok",
    )
    logged_paths = [call.args[0] for call in stream.log.call_args_list]
    assert "camera" in logged_paths
    camera_calls = [call for call in stream.log.call_args_list if call.args[0] == "camera"]
    assert len(camera_calls) == 1
    assert isinstance(camera_calls[0].args[1], rr.Image)
    assert not camera_calls[0].kwargs.get("static", False)
    assert "tracking/tracker" in logged_paths
    assert "tracking/tracker/axes" in logged_paths
    assert "tracking/tracker/origin" in logged_paths

    # 连续追踪且无新图像：只更新 Transform3D 和 status，不重复发送 axes/origin/camera。
    stream.reset_mock()
    viewer.log_frame(
        stamp_ns=1_100_000_000,
        image=None,
        jpeg_bytes=None,
        pose_sample=pose,
        status_markdown="ok2",
    )
    logged_paths = [call.args[0] for call in stream.log.call_args_list]
    assert logged_paths == ["tracking/tracker", "capture_status"]


def test_run_mcap_capture_previews_rgb_once(tmp_path: Path) -> None:
    """验证 RGB 样本只交给预览器缩放一次，避免预览复用全尺寸录制 JPEG。"""
    out_dir = tmp_path / "reuse_jpeg_bag"
    parser = build_parser()
    args = parser.parse_args(
        [
            "-o",
            str(out_dir.parent),
            "-n",
            out_dir.name,
            "--rig-config",
            str(tmp_path / "missing_rig.yaml"),
            "--camera-device",
            "0",
            "--auto-start",
            "--duration",
            "0.12",
        ]
    )
    settings = resolve_capture_settings(args, rig_explicit=False)

    now_ns = time.monotonic_ns()
    tracker = _FakeTracker([], [_make_pose_sample(1, now_ns + 1_000_000, 0.2)])
    camera = _FakeCamera(
        [],
        [CameraSample(image=np.full((64, 64, 3), 127, dtype=np.uint8), capture_time_ns=now_ns + 2_000_000, sequence=1)],
    )

    class _SpyViewer:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def log_frame(self, **kwargs) -> None:
            self.calls.append(kwargs)

        def disconnect(self) -> None:
            pass

    spy_viewer = _SpyViewer()
    orig_writer = Ros2McapBagWriter

    def factory_with_inject(*f_args, **f_kwargs):
        tracker.switch_to_recording()
        camera.switch_to_recording()
        return orig_writer(*f_args, **f_kwargs)

    summary = run_mcap_capture(
        settings,
        tracker=tracker,
        camera=camera,
        viewer=spy_viewer,
        read_key_override=lambda: "",
        writer_factory=factory_with_inject,
    )
    assert summary is not None
    images = [c["image"] for c in spy_viewer.calls if c["image"] is not None]
    assert len(images) == 1
    assert images[0].shape == (64, 64, 3)
    assert all(c.get("jpeg_bytes") is None for c in spy_viewer.calls)


def test_bag_writer_validation_and_close_failure_handling(tmp_path: Path) -> None:
    """验证 topic/路径安全校验，以及 close() 失败后再次关闭抛出 RuntimeError 而非 AssertionError。"""
    with pytest.raises(ValueError, match="不能为空"):
        Ros2McapBagWriter(tmp_path / "empty_topic", image_topic=" ", pose_topic="/pose")
    with pytest.raises(ValueError, match="不能相同"):
        Ros2McapBagWriter(tmp_path / "dup_topic", image_topic="/same", pose_topic="/same")

    real_target = tmp_path / "real_dir"
    real_target.mkdir()
    symlink_dir = tmp_path / "link_dir"
    symlink_dir.symlink_to(real_target)
    with pytest.raises(ValueError, match="符号链接"):
        Ros2McapBagWriter(symlink_dir)

    with pytest.raises(ValueError, match="受保护"):
        Ros2McapBagWriter(Path.cwd())

    bag_dir = tmp_path / "fail_close"
    writer = Ros2McapBagWriter(bag_dir)

    class _BrokenFinishWriter:
        def finish(self) -> None:
            raise OSError("disk full")

    writer._writer = _BrokenFinishWriter()  # type: ignore[assignment]
    with pytest.raises(OSError, match="disk full"):
        writer.close()
    with pytest.raises(RuntimeError, match="先前关闭失败") as exc_info:
        writer.close()
    assert isinstance(exc_info.value.__cause__, OSError)


def test_resolve_capture_settings_rejects_empty_frame_ids(tmp_path: Path) -> None:
    """空的 image_frame_id 或 pose_frame_id 必须在硬件初始化前被拒绝。"""
    parser = build_parser()
    missing_rig = tmp_path / "missing_rig.yaml"

    with pytest.raises(ValueError, match="image-frame-id"):
        resolve_capture_settings(
            parser.parse_args(
                ["--rig-config", str(missing_rig), "--camera-device", "0", "--image-frame-id", "  "]
            ),
            rig_explicit=False,
        )

    with pytest.raises(ValueError, match="pose-frame-id"):
        resolve_capture_settings(
            parser.parse_args(
                ["--rig-config", str(missing_rig), "--camera-device", "0", "--pose-frame-id", ""]
            ),
            rig_explicit=False,
        )


def test_mcap_viewer_collapses_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """使用真实 Rerun 蓝图检查预览启动时的 Selection 面板状态。"""
    from unittest.mock import Mock

    import rerun as rr

    from handumi.scripts import _mcap_preview

    stream = Mock()
    monkeypatch.setattr(_mcap_preview, "pick_free_port", lambda: 12345)
    monkeypatch.setattr(_mcap_preview.subprocess, "Popen", Mock())
    monkeypatch.setattr(_mcap_preview, "register_viewer_process", Mock())
    monkeypatch.setattr(_mcap_preview, "wait_viewer_ready", lambda *args: True)
    monkeypatch.setattr(rr, "RecordingStream", lambda name: stream)
    monkeypatch.setattr(rr, "connect_grpc", Mock())

    assert _mcap_preview.start_mcap_viewer(False) is not None
    blueprint = stream.send_blueprint.call_args.args[0]
    assert blueprint.selection_panel.state == "collapsed"


def test_start_mcap_viewer_degrades_gracefully_on_launch_or_connect_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rerun 二进制缺失或 gRPC 连接失败时，清理子进程并降级返回 None。"""
    import rerun as rr

    from handumi.scripts import _mcap_preview

    monkeypatch.setattr(_mcap_preview, "pick_free_port", lambda: 12345)
    monkeypatch.setattr(_mcap_preview.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no rerun")))
    assert _mcap_preview.start_mcap_viewer(False) is None
    assert "继续无预览采集" in capsys.readouterr().err

    class _FakeProc:
        def __init__(self) -> None:
            self.terminated = False

        def poll(self):
            return None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    fake_proc = _FakeProc()
    monkeypatch.setattr(_mcap_preview.subprocess, "Popen", lambda *a, **k: fake_proc)
    monkeypatch.setattr(_mcap_preview, "wait_viewer_ready", lambda *a, **k: True)
    monkeypatch.setattr(rr, "connect_grpc", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("grpc error")))

    assert _mcap_preview.start_mcap_viewer(False) is None
    assert fake_proc.terminated is True
    assert "继续无预览采集" in capsys.readouterr().err


def test_v4l2_camera_device_streams_1based_samples_and_propagates_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V4L2MjpegCameraDevice 映射 1-based 序号，支持按时间解码采样并在异常时抛错。"""
    import threading

    from handumi.cameras import v4l2
    from handumi.cameras.base import CameraFrameUnavailable
    from handumi.cameras.v4l2 import MjpegFrame, V4L2MjpegCameraDevice

    ok1, enc1 = cv2.imencode(".jpg", np.full((8, 8, 3), 60, dtype=np.uint8))
    ok2, enc2 = cv2.imencode(".jpg", np.full((8, 8, 3), 180, dtype=np.uint8))
    assert ok1 and ok2
    jpg1, jpg2 = enc1.tobytes(), enc2.tobytes()

    frames = [
        MjpegFrame(jpg1, 100_000_000, 0, 105_000_000),
        MjpegFrame(jpg2, 133_000_000, 1, 138_000_000),
    ]
    delivered = threading.Event()
    closed = []

    class _FakeLowLevelV4L2:
        def __init__(self, device, width, height, fps, *, controls) -> None:
            """模拟接收视频模式和手动控制参数的底层设备。"""
            self.timestamp_source = None
            self._idx = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> None:
            closed.append(True)

        def read(self, timeout_s: float = 0.05):
            if self._idx < len(frames):
                self.timestamp_source = "eof"
                frame = frames[self._idx]
                self._idx += 1
                if self._idx == len(frames):
                    delivered.set()
                return frame
            time.sleep(0.005)
            return None

    monkeypatch.setattr(v4l2, "V4L2MjpegCamera", _FakeLowLevelV4L2)
    device = V4L2MjpegCameraDevice("/dev/video0", 8, 8, 30)
    assert device.status == "closed"
    assert (device.output_width, device.output_height) == (8, 8)
    device.connect()
    try:
        assert delivered.wait(timeout=2.0)
        assert device.status == "streaming"
        samples = device.samples_since(0)
        assert [s.sequence for s in samples] == [1, 2]
        assert [s.driver_sequence for s in samples] == [0, 1]
        assert samples[0].jpeg == jpg1
        assert device.samples_since(1) == [samples[1]]
        assert device.timestamp_source == "eof"

        nearest = device.sample_at(102_000_000)
        assert nearest.sequence == 1
        assert nearest.capture_time_ns == 100_000_000
        assert round(float(nearest.image[0, 0, 0]) / 60.0) == 1
        assert device.sample_at(102_000_000) is nearest  # 命中同序号解码缓存。

        newer = device.sample_at(102_000_000, after_sequence=1)
        assert newer.sequence == 2
        assert device.async_read().shape == (8, 8, 3)
    finally:
        device.disconnect()
    assert device.status == "closed"
    assert closed == [True]

    # 首帧超时抛出 CameraFrameUnavailable。
    class _EmptyLowLevelV4L2(_FakeLowLevelV4L2):
        def read(self, timeout_s: float = 0.05):
            time.sleep(0.01)
            return None

    monkeypatch.setattr(v4l2, "V4L2MjpegCamera", _EmptyLowLevelV4L2)
    empty = V4L2MjpegCameraDevice("/dev/video0", 8, 8, 30)
    empty.connect()
    try:
        assert empty.status == "waiting"
        with pytest.raises(CameraFrameUnavailable):
            empty.sample_at(timeout_s=0.05)
    finally:
        empty.disconnect()

    class _BrokenLowLevelV4L2(_FakeLowLevelV4L2):
        def read(self, timeout_s: float = 0.05):
            raise OSError("usb unplugged")

    monkeypatch.setattr(v4l2, "V4L2MjpegCamera", _BrokenLowLevelV4L2)
    broken = V4L2MjpegCameraDevice("/dev/video0", 640, 480, 30)
    broken.connect()
    try:
        deadline = time.monotonic() + 2.0
        while broken.error is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert broken.status == "error"
        with pytest.raises(RuntimeError, match="usb unplugged"):
            broken.samples_since(0)
        with pytest.raises(RuntimeError, match="usb unplugged"):
            broken.sample_at()
    finally:
        broken.disconnect()


def test_mcap_uses_only_v4l2_mjpg_and_rejects_non_mjpg_or_camera_backend_flag(
    tmp_path: Path,
) -> None:
    """handumi mcap 唯一使用 V4L2MjpegCameraDevice，拒绝非 MJPG 且已移除 --camera-backend。"""
    from handumi.cameras.v4l2 import V4L2MjpegCameraDevice
    from handumi.scripts import record_mcap

    parser = build_parser()
    missing_rig = tmp_path / "missing_rig.yaml"

    settings = resolve_capture_settings(
        parser.parse_args(["--rig-config", str(missing_rig), "--camera-device", "0"]),
        rig_explicit=False,
    )
    assert isinstance(record_mcap._create_default_camera(settings), V4L2MjpegCameraDevice)

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(
            ["--rig-config", str(missing_rig), "--camera-device", "0", "--camera-backend", "opencv"]
        )
    assert exc_info.value.code == 2

    with pytest.raises(ValueError, match="MJPG"):
        resolve_capture_settings(
            parser.parse_args(
                ["--rig-config", str(missing_rig), "--camera-device", "0", "--fourcc", "YUYV"]
            ),
            rig_explicit=False,
        )


def test_run_mcap_capture_passes_through_v4l2_jpeg_and_reports_timestamp_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """验证预览降帧缩图时 MCAP 仍逐帧保留原始 JPEG、时间间隔和时间戳来源。"""
    from handumi.cameras.v4l2 import V4L2CameraSample
    from handumi.scripts import record_mcap

    out_dir = tmp_path / "v4l2_bag"
    parser = build_parser()
    args = parser.parse_args(
        [
            "-o", str(out_dir.parent), "-n", out_dir.name,
            "--rig-config", str(tmp_path / "missing_rig.yaml"),
            "--camera-device", "0",
            "--auto-start",
            "--duration", "0.31",
        ]
    )
    settings = resolve_capture_settings(args, rig_explicit=False)

    now_ns = time.monotonic_ns()
    ok, encoded = cv2.imencode(".jpg", np.full((1080, 1920, 3), 128, dtype=np.uint8))
    assert ok
    raw_jpeg = encoded.tobytes()
    clock = 0.0

    def advance_clock(_seconds: float) -> None:
        """每轮推进一帧，模拟约 30 FPS 的相机。"""
        nonlocal clock
        clock += 0.034

    monkeypatch.setattr(record_mcap, "time", SimpleNamespace(
        monotonic=lambda: clock, sleep=advance_clock,
        time_ns=time.time_ns, monotonic_ns=time.monotonic_ns,
    ))
    tracker = _FakeTracker([], [_make_pose_sample(1, now_ns + 1_000_000, 0.2)])

    class _FakeV4L2Camera:
        def __init__(self) -> None:
            self.timestamp_source = None

        def connect(self) -> None:
            pass

        def disconnect(self) -> None:
            pass

        def inject(self) -> None:
            self.timestamp_source = "soe"

        def samples_since(self, after_sequence: int = 0) -> list[V4L2CameraSample]:
            """录制期间每次轮询返回一帧，时间戳间隔为 1/30 秒。"""
            if not self.timestamp_source:
                return []
            stamp = now_ns + after_sequence * 33_333_333
            return [V4L2CameraSample(raw_jpeg, stamp, after_sequence + 1, stamp, after_sequence)]

    class _SpyViewer:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def log_frame(self, **kwargs) -> None:
            self.calls.append(kwargs)

        def disconnect(self) -> None:
            pass

    monkeypatch.setattr(
        record_mcap,
        "encode_jpeg",
        lambda *a, **k: pytest.fail("V4L2 原生 MJPEG 不应再次 JPEG 编码"),
    )
    fake_camera = _FakeV4L2Camera()
    spy_viewer = _SpyViewer()
    orig_writer = Ros2McapBagWriter

    def factory_with_inject(*f_args, **f_kwargs):
        tracker.switch_to_recording()
        fake_camera.inject()
        return orig_writer(*f_args, **f_kwargs)

    summary = run_mcap_capture(
        settings,
        tracker=tracker,
        camera=fake_camera,
        viewer=spy_viewer,
        read_key_override=lambda: "",
        writer_factory=factory_with_inject,
    )
    assert summary is not None
    assert summary.image_count == 11
    previews = [c["image"] for c in spy_viewer.calls if c["image"] is not None]
    assert len(spy_viewer.calls) == 5
    assert len(previews) == 5
    for image in previews:
        assert image.shape == (360, 640, 3)
    assert "--timestamp-source soe" in capsys.readouterr().out

    with summary.mcap_path.open("rb") as stream:
        reader = make_reader(stream)
        assert [record.metadata for record in reader.iter_metadata()
                if record.name == "handumi.v4l2"] == [
            {"image_topic": settings.image_topic, "timestamp_source": "soe"}
        ]
        image_msgs = [
            msg.data for _, channel, msg in reader.iter_messages() if channel.topic == "/camera/image_raw/compressed"
        ]
    assert len(image_msgs) == 11
    stamps = []
    for msg in image_msgs:
        sec, ns, _, fmt, data = _decode_compressed_image_cdr(msg)
        assert fmt == "jpeg"
        assert data == raw_jpeg
        stamps.append(sec * 1_000_000_000 + ns)
    assert np.all(np.diff(stamps) == 33_333_333)


def test_mjpeg_preview_skips_bad_frames() -> None:
    """跳过损坏帧，低分辨率图像保持尺寸并正确转换为 RGB。"""
    from handumi.scripts._mcap_preview import decode_mjpeg_preview

    assert decode_mjpeg_preview(b"invalid", 1920) is None
    assert decode_mjpeg_preview(b"", 1920) is None
    ok, jpeg = cv2.imencode(".jpg", np.full((48, 64, 3), (0, 0, 255), dtype=np.uint8))
    assert ok
    rgb = decode_mjpeg_preview(jpeg.tobytes(), 64)
    assert rgb.shape == (48, 64, 3)
    np.testing.assert_allclose(rgb[0, 0], [255, 0, 0], atol=2)
