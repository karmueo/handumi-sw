"""无窗口验证 ROS 录制预览使用的 Rerun 蓝图和数据类型。"""

import io
import json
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
        preview.update({"index": index}, b"jpeg", b"fixed")
        preview.update({}, b"overflow", b"")
        assert preview._updates.get_nowait() == ({"index": index}, b"jpeg", b"fixed")


@pytest.mark.parametrize(("size", "error"), [
    (-1, ValueError), (True, ValueError), (8 * 1024 * 1024 + 1, ValueError), (6, EOFError),
])
def test_invalid_fixed_preview_payload(
    monkeypatch: pytest.MonkeyPatch, size: int | bool, error: type[Exception],
) -> None:
    """固定视角的长度越界或数据截断时拒收整个预览包，避免后续写盘指令错位。"""
    monkeypatch.syspath_prepend(str(PREVIEW.parent))
    read = runpy.run_path(str(PREVIEW.with_name("record_worker.py")))["_read_message"]
    header = {"kind": "preview", "jpeg_size": 5, "workspace_jpeg_size": size}
    with pytest.raises(error):
        read(io.BytesIO(json.dumps(header).encode() + b"\nwristfixed"))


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


def test_preview_writes_both_cameras_and_tcp_to_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """验证两路图像与清屏事件随时间轴更新，只有固定场景元素使用静态缓存。"""
    import rerun as rr
    import rerun.blueprint as rrb

    preview = runpy.run_path(str(PREVIEW))
    logged = set()
    static_paths = []
    cameras = {"wrist": [], "fixed": []}
    original_log = rerun_viewer.ManagedRerunViewer.log
    blueprints = []
    original_send = rerun_viewer.ManagedRerunViewer.send_blueprint

    def send_blueprint(viewer, blueprint):
        """记录实际发送的视图布局，并继续通过 Rerun SDK 校验。"""
        blueprints.append(blueprint)
        return original_send(viewer, blueprint)

    monkeypatch.setattr(rerun_viewer.ManagedRerunViewer, "send_blueprint", send_blueprint)
    nice = Mock(side_effect=PermissionError("无法调整调度优先级"))
    monkeypatch.setattr(os, "nice", nice)

    def log(viewer, path, *args, **kwargs):
        """记录实体路径，同时使用真实 SDK 序列化全部数据。"""
        logged.add(path)
        if kwargs.get("static"):
            static_paths.append(path)
        if path in cameras:
            cameras[path].append(args[0])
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
        "tracker": pose, "umi_tcp": pose, "target_tcp": pose, "actual_tcp": pose,
    }
    colors = [(10, 40, 200), (180, 50, 20)]
    frames = []
    for color, size in zip(colors, [(32, 64, 3), (48, 80, 3)], strict=True):
        ok, jpeg = cv2.imencode(".jpg", np.full(size, color, dtype=np.uint8))
        assert ok
        frames.append(jpeg.tobytes())
    wrist, fixed = frames
    broken = b"invalid JPEG"
    for pair in [(wrist, fixed), (wrist, b""), (b"", fixed), (broken, fixed), (wrist, broken), (wrist, fixed)]:
        samples.put((header, *pair))

    previous_sigint = signal.getsignal(signal.SIGINT)
    try:
        preview["_run_preview"](samples, stop, os.getppid())
    finally:
        signal.signal(signal.SIGINT, previous_sigint)

    nice.assert_called_once_with(10)
    assert "Rerun 预览不可用" not in capsys.readouterr().err
    assert recording.stat().st_size > 1024
    left, right = blueprints[0].root_container.contents
    assert [(view.origin, view.name) for view in left.contents] == [
        ("/wrist", "机械臂末端相机"), ("/fixed", "固定相机"),
    ]
    assert all(isinstance(view, rrb.Spatial2DView) for view in left.contents)
    assert [view.origin for view in right.contents] == ["/umi", "/robot"]
    assert "status" not in logged
    assert sorted(static_paths) == sorted(
        root + suffix for root in ("umi", "robot") for suffix in ("", "/reference/axes", "/reference/origin", "/eye")
    )
    assert [type(item) for item in cameras["wrist"]] == [rr.Image, rr.Image, rr.Clear, rr.Image, rr.Image]
    assert [type(item) for item in cameras["fixed"]] == [rr.Image, rr.Clear, rr.Image, rr.Image, rr.Clear, rr.Image]
    for name, color, size in zip(cameras, colors, [(8, 16, 3), (12, 20, 3)], strict=True):
        for frame in cameras[name]:
            if isinstance(frame, rr.Image):
                pixels = np.array(frame.buffer.as_arrow_array()[0].as_py()).reshape(size)
                np.testing.assert_allclose(pixels[0, 0], color, atol=3)
    assert {
        "wrist", "fixed", "umi/reference/axes", "umi/tracker/axes", "umi/tcp/axes",
        "robot/reference/axes", "robot/actual/axes", "robot/target/axes", "umi/eye", "robot/eye",
    } <= logged
