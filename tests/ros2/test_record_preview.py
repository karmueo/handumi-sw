"""无窗口验证 ROS 录制预览使用的 Rerun 蓝图和数据类型。"""

import os
import runpy
import signal
import subprocess
import sys
import threading
from pathlib import Path
from queue import Queue
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from handumi.visualize import rerun_viewer


PREVIEW = Path(__file__).resolve().parents[2] / "ros2/src/umi_record/scripts/record_preview.py"


def test_status_shows_valid_battery_and_saved_episodes() -> None:
    """区分未知、低电和充电，显示已落盘计数与当前回合时长。"""
    status = runpy.run_path(str(PREVIEW))["_status_markdown"]
    header = {"status": "录制中 · 遥操已接合", "elapsed_s": 12.34}
    waiting = status(header, 7, False)
    assert "# 录制中" in waiting and "已保存 7 个 Episode" in waiting
    assert "12.3 s" in waiting and "遥操已接合" in waiting
    assert "等待上报" in waiting and "等待定位" in waiting and "等待画面" in waiting
    header.update(battery_percent=9, tracker=[0] * 7, charging=False)
    assert "低电量报警" in status(header, 7, True)
    header["charging"] = True
    charging = status(header, 7, True)
    assert "9%（充电中）" in charging and "低电量报警" not in charging
    assert "追踪正常" in charging


def test_umi_camera_status_is_independent_of_wrist_and_gripper() -> None:
    """手持相机等待首帧、出图、超时和恢复均独立于腕相机和夹爪反馈。"""
    status = runpy.run_path(str(PREVIEW))["_status_markdown"]
    assert "UMI 相机 等待画面" in status({}, 0, True)
    streaming = status({"umi_camera_ok": True}, 0, False)
    assert "UMI 相机 正常" in streaming and "末端相机 等待画面" in streaming
    assert "夹爪 等待反馈" in streaming
    timeout = status({"umi_camera_ok": False, "gripper_ok": True}, 0, True)
    assert "UMI 相机 画面超时" in timeout and "末端相机 正常" in timeout
    assert "夹爪 正常" in timeout
    assert "UMI 相机 正常" in status({"umi_camera_ok": True}, 0, True)


@pytest.mark.parametrize(
    ("root", "first", "second", "second_length"),
    [("umi", "umi_tcp", "tracker", 0.075), ("robot", "actual_tcp", "target_tcp", 0.055)],
)
def test_camera_centers_reference_and_fits_axes(
    root: str, first: str, second: str, second_length: float,
) -> None:
    """按固定视点检查两组旋转后的轴端、缺失反馈和独立平滑缩放。"""
    camera = runpy.run_path(str(PREVIEW))["_camera_pose"]
    # 绕 Z 旋转 90 度，局部 X 指向 Y，局部 Y 指向负 X。
    q = [0, 0, 2**-0.5, 2**-0.5]
    header = {first: [0.43, -0.16, 0.42, *q], second: [-0.62, -0.83, 0.53, *q]}
    eye, rotation, distance = camera(root, header, 0.0)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-10)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    np.testing.assert_allclose(eye / distance, np.array([1, -1, 1]) / np.sqrt(3))
    np.testing.assert_allclose(-eye @ rotation, [0, 0, distance], atol=1e-10)
    assert rotation[2, 1] < 0
    points = [np.zeros(3), *np.eye(3) * 0.12]
    for key, length in ((first, 0.075), (second, second_length)):
        origin = np.array(header[key][:3])
        points.append(origin)
        points.extend(origin + np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) * length)
    for point in points:
        x, y, z = (point - eye) @ rotation
        assert max(abs(x), abs(y)) < z * np.tan(np.pi / 6) * 0.85
    _, _, minimum = camera(root, {}, 0.0)
    _, _, closer = camera(root, {}, distance)
    assert 0 < minimum < closer < distance
    _, _, partial = camera(root, {second: header[second]}, minimum)
    assert partial == pytest.approx(distance)
    unrelated = "tracker" if root == "robot" else "actual_tcp"
    assert camera(root, {unrelated: [100, 100, 100, *q]}, 0.0)[2] == minimum


def test_preview_forwards_camera_frames_without_second_throttle() -> None:
    """预览端直接转发 ROS 已采样的消息，并在队列拥塞时丢弃新消息。"""
    cls = runpy.run_path(str(PREVIEW))["RecordPreview"]
    preview = cls.__new__(cls)
    preview._process = Mock()
    preview._updates = Queue(maxsize=1)
    for index in range(10):
        preview.update({"index": index}, b"jpeg", 0)
        preview.update({}, b"overflow", 0)
        assert preview._updates.get_nowait() == ({"index": index}, b"jpeg", 0)


def test_maximize_only_managed_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """只操作受管窗口，桌面工具超时不影响采集。"""
    maximize = runpy.run_path(str(PREVIEW))["_maximize_viewer"]
    run = Mock(side_effect=subprocess.TimeoutExpired("maximize", 11))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv("DISPLAY", ":10")
    maximize(None)
    run.assert_not_called()
    maximize(1234)
    assert run.call_args.args[0][-1] == "1234"
    monkeypatch.delenv("DISPLAY")
    maximize(1234)
    assert run.call_count == 1


def test_maximize_matches_exact_window_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    """同一桌面有其他窗口时，只向进程号完全匹配的窗口发送最大化请求。"""
    repository = Mock()
    monkeypatch.setitem(sys.modules, "gi", Mock())
    monkeypatch.setitem(sys.modules, "gi.repository", repository)
    monkeypatch.setattr(subprocess, "check_output", Mock(return_value=b"windows: 0x1, 0x2"))
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=[
        subprocess.CompletedProcess([], 0, stdout=b"_NET_WM_PID(CARDINAL) = 12345\n"),
        subprocess.CompletedProcess([], 0, stdout=b"_NET_WM_PID(CARDINAL) = 1234\n"),
    ]))
    maximize = runpy.run_path(str(PREVIEW.with_name("maximize_viewer.py")))["maximize"]
    assert maximize(1234)
    window = repository.GdkX11.X11Window.foreign_new_for_display
    window.assert_called_once_with(repository.Gdk.Display.get_default(), 1)
    window.return_value.maximize.assert_called_once_with()


def test_preview_writes_wrist_and_tcp_to_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """验证画面和状态独立于时间轴，并覆盖断流、坏帧和恢复。"""
    import rerun as rr

    preview = runpy.run_path(str(PREVIEW))
    logged = set()
    wrist_updates = []
    status_updates = []
    original_log = rerun_viewer.ManagedRerunViewer.log
    nice = Mock(side_effect=PermissionError("无法调整调度优先级"))
    monkeypatch.setattr(os, "nice", nice)

    def log(viewer, path, *args, **kwargs):
        """记录实体路径，同时使用真实 SDK 序列化全部数据。"""
        logged.add(path)
        if path == "wrist":
            wrist_updates.append((args[0], kwargs.get("static", False)))
        elif path == "status":
            status_updates.append((args[0].text.as_arrow_array()[0].as_py(), kwargs.get("static", False)))
        return original_log(viewer, path, *args, **kwargs)

    monkeypatch.setattr(rerun_viewer.ManagedRerunViewer, "log", log)
    recording = tmp_path / "preview.rrd"
    open_viewer = rerun_viewer.open_managed_rerun

    def open_file(application_id: str, **kwargs) -> rerun_viewer.ManagedRerunViewer:
        """用真实 SDK 记录到文件，省去窗口和 gRPC 连接。"""
        assert kwargs["server_memory_limit"] == "64MiB"
        viewer = open_viewer(application_id, spawn=False, **kwargs)
        viewer.stream.save(recording)
        return viewer

    monkeypatch.setattr(rerun_viewer, "open_managed_rerun", open_file)
    stop = threading.Event()

    class Updates(Queue):
        """在返回最后一条消息后结束预览循环。"""

        def get(self, block: bool = True, timeout: float | None = None) -> tuple:
            """保留队列接口，并在日志写入后停止下一轮。"""
            sample = super().get(block=block, timeout=timeout)
            if self.empty():
                stop.set()
            return sample

    samples = Updates()
    pose = [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]
    header = {
        "status": "录制中", "tracker": pose, "umi_tcp": pose, "target_tcp": pose, "actual_tcp": pose,
    }
    colors = [(10, 40, 200), (180, 50, 20)]
    frames = []
    for color in colors:
        ok, jpeg = cv2.imencode(".jpg", np.full((32, 64, 3), color, dtype=np.uint8))
        assert ok
        frames.append(jpeg.tobytes())
    for data in [*frames, b"", frames[0], b"\xff\xd8broken", frames[1]]:
        samples.put((header, data, 2))

    previous_sigint = signal.getsignal(signal.SIGINT)
    try:
        preview["_run_preview"](samples, stop, os.getppid())
    finally:
        signal.signal(signal.SIGINT, previous_sigint)

    nice.assert_called_once_with(10)
    assert "Rerun 预览不可用" not in capsys.readouterr().err
    assert recording.stat().st_size > 1024
    assert all(static for _, static in wrist_updates)
    assert all(static for _, static in status_updates)
    wrist = [item for item, _ in wrist_updates]
    statuses = [status for status, _ in status_updates]
    assert [type(item) for item in wrist] == [rr.Image, rr.Image, rr.Clear, rr.Image, rr.Clear, rr.Image]
    assert ["末端相机 正常" in status for status in statuses] == [True, True, False, True, False, True]
    for frame, color in zip(wrist[:2], colors, strict=True):
        pixels = np.array(frame.buffer.as_arrow_array()[0].as_py()).reshape(8, 16, 3)
        np.testing.assert_allclose(pixels[0, 0], color, atol=3)
    assert {
        "wrist", "status", "umi/reference/axes", "umi/tracker/axes", "umi/tcp/axes",
        "robot/reference/axes", "robot/actual/axes", "robot/target/axes", "umi/eye", "robot/eye",
    } <= logged
