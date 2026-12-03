"""验证 Vive 纯数据采集入口及共享 Rerun 布局。"""

import json
import re
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from handumi.calibration.vive_frame import save_desk_frame
from handumi.cameras.base import CameraSample
from handumi.grippers.base import GripperObservation
from handumi.robots.utils import pose7_to_mat
from handumi.scripts import cli, umi_capture
from handumi.tracking.base import ControllerPairSample


def test_capture_deadline_drops_backlog_after_slow_preview():
    """预览超期后丢弃积压，短工作循环不以短间隔连续补跑。"""
    period = 1 / 30
    deadline = 0.0
    # 首轮预览耗时 130 ms，下一轮从当前时刻开始，不追赶过去的采样点。
    deadline = umi_capture._next_capture_deadline(deadline, 0.130, 30)
    assert deadline == pytest.approx(0.130)
    first_start = deadline
    # 下一轮只耗时 9 ms，接下来的开始时刻应距上一轮 1/30 秒。
    deadline = umi_capture._next_capture_deadline(deadline, first_start + 0.009, 30)
    assert deadline - first_start == pytest.approx(period)
    second_start = deadline
    deadline = umi_capture._next_capture_deadline(deadline, second_start + 0.010, 30)
    assert deadline - second_start == pytest.approx(period)
    # 正常工作循环沿原定采样节拍前进。
    assert umi_capture._next_capture_deadline(1.0, 1.010, 30) == pytest.approx(1.0 + period)


@pytest.mark.parametrize("option", [
    ["--robot-preview"],
    ["--robot-tool-calibration", "tool.yaml"],
    ["--robot-position-tolerance-m", "0.01"],
    ["--robot-orientation-tolerance-deg", "5"],
    ["--robot", "rm75b"],
])
def test_removed_robot_options_fail_before_output_or_device(tmp_path, monkeypatch, option):
    """旧采集参数在读取标定及触及输出目录或硬件之前被拒绝。"""
    output = tmp_path / "dataset"
    output.mkdir()
    marker = output / "keep"
    marker.write_text("original")
    monkeypatch.setattr(umi_capture, "calibration_paths", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as error:
        umi_capture.main(["--output-dir", str(output), *option])
    assert error.value.code == 2
    assert marker.read_text() == "original"


def test_four_panel_blueprint_and_no_preview(monkeypatch):
    """显式布局包含四种视图；禁用预览时不创建记录流，断开时终止受管 Viewer。"""
    import rerun as rr

    real_recording_stream = rr.RecordingStream
    stream = Mock()
    make_stream = Mock(return_value=stream)
    proc = Mock()
    proc.poll.return_value = None
    spawn_managed = Mock(return_value=(proc, 9877))
    connect = Mock()
    monkeypatch.setattr(rr, "RecordingStream", make_stream)
    monkeypatch.setattr(umi_capture, "spawn_managed_viewer", spawn_managed)
    monkeypatch.setattr(rr, "connect_grpc", connect)
    assert umi_capture._start_camera_viewer(SimpleNamespace(no_preview=True), None) is None
    make_stream.assert_not_called()
    viewer = umi_capture._start_camera_viewer(SimpleNamespace(no_preview=False), {})
    assert viewer.stream is stream
    spawn_managed.assert_called_once_with()
    connect.assert_called_once_with("rerun+http://127.0.0.1:9877/proxy", recording=stream)
    blueprint = stream.send_blueprint.call_args.args[0]
    root = blueprint.root_container
    assert root.grid_columns == 2
    assert [view.origin for view in root.contents] == [
        "/camera/right_wrist", "/tracking", "/gripper", "/capture_status",
    ]
    assert [view.class_identifier for view in root.contents] == [
        "2D", "3D", "TimeSeries", "TextDocument",
    ]
    assert blueprint.blueprint_panel.state.name == "Expanded"
    assert getattr(blueprint, "selection_panel", None) is None
    assert getattr(blueprint, "time_panel", None) is None
    view = root.contents[1]
    background = view.properties["Background"]
    assert background.color.as_arrow_array().to_pylist() == [
        int.from_bytes(bytes([40, 8, 8, 255]), "big")
    ]
    assert view.properties["LineGrid3D"].visible.as_arrow_array().to_pylist() == [False]
    gripper_view = root.contents[2]
    assert gripper_view.properties["ScalarAxis"].range.as_arrow_array().to_pylist() == [
        [-0.1, 1.1]
    ]
    assert "VisibleTimeRanges" in gripper_view.properties
    gripper_style_calls = [
        call
        for call in stream.log.call_args_list
        if call.args and call.args[0] == "gripper/right"
    ]
    assert len(gripper_style_calls) == 1
    assert isinstance(gripper_style_calls[0].args[1], rr.SeriesLines)
    assert gripper_style_calls[0].kwargs == {"static": True}
    # 验证关闭 viewer 时同步刷新、断开流并终止受管进程。
    viewer.disconnect()
    stream.flush.assert_called_once()
    stream.disconnect.assert_called_once()
    proc.terminate.assert_called_once()
    # 实际编码蓝图，覆盖属性能否序列化到 Rerun 记录流。
    recording = real_recording_stream("capture_blueprint_test", make_default=False)
    memory = recording.memory_recording()
    try:
        recording.send_blueprint(blueprint)
        recording.flush()
        assert len(memory.drain_as_bytes()) > 0
    finally:
        recording.disconnect()


def test_unavailable_preview_does_not_connect_recording_stream(monkeypatch, capsys):
    """Viewer 启动超时或连接失败时清理进程并继续无预览采集。"""
    import rerun as rr

    stream = Mock()
    connect = Mock()
    monkeypatch.setattr(rr, "RecordingStream", Mock(return_value=stream))
    monkeypatch.setattr(rr, "connect_grpc", connect)
    monkeypatch.setattr(
        umi_capture,
        "spawn_managed_viewer",
        Mock(side_effect=TimeoutError("viewer timeout")),
    )

    assert umi_capture._start_camera_viewer(SimpleNamespace(no_preview=False), None) is None
    connect.assert_not_called()
    stream.send_blueprint.assert_not_called()
    assert "继续无预览采集" in capsys.readouterr().err

    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(umi_capture, "spawn_managed_viewer", Mock(return_value=(proc, 9877)))
    monkeypatch.setattr(rr, "connect_grpc", Mock(side_effect=RuntimeError("grpc error")))

    assert umi_capture._start_camera_viewer(SimpleNamespace(no_preview=False), None) is None
    proc.terminate.assert_called_once()
    assert "继续无预览采集" in capsys.readouterr().err


def test_dry_run_does_not_open_devices_or_modify_output(tmp_path, monkeypatch):
    """预演解析标定后退出，已有输出目录及其内容不变。"""
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("{}")
    output = tmp_path / "dataset"
    output.mkdir()
    marker = output / "keep"
    marker.write_text("original")
    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: {"tracker_camera": np.eye(4).tolist()})
    monkeypatch.setattr(umi_capture, "metadata", lambda *a: {})
    monkeypatch.setattr(umi_capture, "load_session", lambda *a, **k: {})
    monkeypatch.setattr(umi_capture, "_start_camera_viewer", Mock(side_effect=AssertionError))
    monkeypatch.setattr(umi_capture, "NativeUmi", Mock(side_effect=AssertionError))
    umi_capture.main(["--calibration", str(calibration), "--output-dir", str(output), "--dry-run"])
    assert marker.read_text() == "original"


@pytest.mark.parametrize("placement", [
    "default", "override", "missing", "unverified", "invalid", "wrong_lab", "simulation",
    "aprilgrid", "no_preview", "dry_run",
])
def test_rgb_preview_shows_only_verified_local_base(placement, tmp_path, monkeypatch, capsys):
    """录制入口把本机基座变换显示在桌面下，定位丢失与无可用标定时仍可采集。"""
    import rerun as rr

    monkeypatch.chdir(tmp_path)
    rig_path = Path("configs/rig.yaml")
    rig_path.parent.mkdir()
    calibration_path = Path("umi.yaml")
    calibration_path.write_text("{}")
    desk_path = save_desk_frame("desk.frame", (0.2, 0.1, 0.3), (1.0, 0.0, 0.0, 0.0))
    robot = "piper" if placement == "override" else "rm75b"
    local_path = rig_path.parent / "calibration/table/local" / f"{robot}.yaml"
    local_path.parent.mkdir(parents=True)
    rig = {"deployment": {"lab": "test-lab"}}
    calibration = {
        "kind": "handumi_robot_table_calibration",
        "robot": robot,
        "scope": "simulation" if placement == "simulation" else "physical",
        "lab": "other-lab" if placement == "wrong_lab" else "test-lab",
        "verified": placement not in {"unverified", "simulation"},
        "calibration": {
            "robot_from_table": {
                "position": [1.0, -2.0, 3.0],
                "quaternion": [2 ** -0.5, 0, 0, 2 ** -0.5],
            },
        },
    }
    if placement == "override":
        rig["recording"] = {"robot": robot}
        rig["deployment"]["table_calibrations"] = {robot: "published.yaml"}
        (rig_path.parent / "published.yaml").write_text(yaml.safe_dump(calibration))
        local_path.write_text("malformed: [")
        rig_path = rig_path.with_name("custom.yaml")
    elif placement in {"invalid", "aprilgrid", "no_preview", "dry_run"}:
        local_path.write_text("malformed: [")
    elif placement != "missing":
        local_path.write_text(yaml.safe_dump(calibration))
    rig_path.write_text(yaml.safe_dump(rig))

    stream = Mock()
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(rr, "RecordingStream", Mock(return_value=stream))
    monkeypatch.setattr(rr, "connect_grpc", Mock())
    monkeypatch.setattr(umi_capture, "spawn_managed_viewer", Mock(return_value=(proc, 9877)))
    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: {"tracker_camera": np.eye(4).tolist()})
    monkeypatch.setattr(umi_capture, "metadata", lambda *a: {"recording_device": "vive"})
    monkeypatch.setattr(umi_capture, "load_session", lambda *a, **k: {})
    sample = ControllerPairSample.empty("vive")
    health = umi_capture.CaptureHealth(False, False, 150_000_000, 0)

    def capture(now):
        """让第一帧触发动态 Tracker 实体清理。"""
        image = CameraSample(np.zeros((24, 32, 3), np.uint8), now - 150_000_000, 1)
        gripper = GripperObservation(0.5, False, image.capture_time_ns, image.sequence)
        return image, sample, gripper, now, False

    device = SimpleNamespace(sample=Mock(side_effect=capture), last_health=health)
    monkeypatch.setattr(umi_capture, "NativeUmi", Mock(return_value=nullcontext(device)))
    keys = iter(["", "\x1b"])
    monkeypatch.setattr(umi_capture, "keyboard", lambda: nullcontext(lambda: next(keys)))
    dataset = Mock()
    output = tmp_path / "dataset"

    def open_dataset(*_):
        """为无硬件录制准备收尾所需的元数据。"""
        (output / "meta").mkdir(parents=True)
        (output / "meta/info.json").write_text("{}")
        return dataset

    monkeypatch.setattr(umi_capture, "_open_recording_dataset", open_dataset)
    args = ["record", "--device", "vive", "--calibration", str(calibration_path), "--output-dir", str(output)]
    if placement == "override":
        args += ["--rig-config", str(rig_path)]
    if placement == "aprilgrid":
        args += ["--session-calibration", "session.yaml"]
    else:
        args += ["--survive-frame", str(desk_path)]
    if placement in {"no_preview", "dry_run"}:
        args.append("--" + placement.replace("_", "-"))
    umi_capture.main(args[1:], mode="record")

    messages = capsys.readouterr().err
    warning_count = int(placement in {"unverified", "invalid", "wrong_lab", "simulation"})
    assert messages.count("机械臂 base 标定") == warning_count
    if placement == "dry_run":
        assert not output.exists()
        device.sample.assert_not_called()
    else:
        assert device.sample.called
        dataset.finalize.assert_called_once()
    if placement in {"no_preview", "dry_run"}:
        rr.RecordingStream.assert_not_called()
        return

    calls = stream.log.call_args_list
    base = "tracking/robot_base"
    base_calls = {call.args[0]: call for call in calls if call.args[0].startswith(base)}
    assert any(call.args[0] == "tracking/tracker" and isinstance(call.args[1], rr.Clear) for call in calls)
    if placement not in {"default", "override"}:
        assert not base_calls
        return
    assert set(base_calls) == {base, f"{base}/axes", f"{base}/origin"}
    assert all(call.kwargs == {"static": True} for call in base_calls.values())
    transform = base_calls[base].args[1]
    translation = transform.translation.as_arrow_array().to_pylist()[0]
    quaternion = transform.quaternion.as_arrow_array().to_pylist()[0]
    np.testing.assert_allclose(translation, [-1.0, -3.0, -2.0], atol=1e-6)
    vectors = base_calls[f"{base}/axes"].args[1].vectors.as_arrow_array().to_pylist()
    rotation = pose7_to_mat(np.array([*translation, *quaternion]))[:3, :3]
    np.testing.assert_allclose(vectors @ rotation.T, [[0.12, 0, 0], [0, 0, -0.12], [0, 0.12, 0]], atol=1e-6)
    origin = base_calls[f"{base}/origin"].args[1]
    assert origin.positions.as_arrow_array().to_pylist() == [[0, 0, 0]]
    assert origin.labels.as_arrow_array().to_pylist() == ["Robot Base"]
    assert origin.show_labels.as_arrow_array().to_pylist() == [True]


class ImmediateExecutor:
    """让既有状态测试固定收取结果的时序，并由并发测试覆盖真实线程。"""

    def __init__(self, **kwargs):
        """匹配单线程执行器构造接口。"""

    def submit(self, fn, *args):
        """立即结束模拟任务，主循环仍在下一轮收取结果。"""
        future = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, wait=True):
        """模拟关闭无后台线程的执行器。"""



@pytest.mark.parametrize("early_exit", [False, True])
def test_record_save_discard_and_exit_without_ik(tmp_path, monkeypatch, early_exit, capsys):
    """采集状态机保存有效片段、丢弃失效片段，并正常释放数据集。"""
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("{}")
    output = tmp_path / "dataset"
    dataset = Mock()
    frames = []
    saved = []
    events = []
    viewer = Mock()
    viewer.flush.side_effect = lambda: events.append(("flush", None))
    dataset.add_frame.side_effect = frames.append

    def save_episode():
        """记录保存发生的时刻，验证保存前状态已刷新。"""
        events.append(("save", None))
        saved.append(frames.copy())
        frames.clear()

    dataset.save_episode.side_effect = save_episode
    dataset.clear_episode_buffer.side_effect = frames.clear

    def open_dataset(*args):
        """准备资源释放时读取的模拟元数据。"""
        (output / "meta").mkdir(parents=True)
        (output / "meta/info.json").write_text(json.dumps({}))
        return dataset

    base = umi_capture.time.monotonic_ns()
    samples = []
    for i, healthy in enumerate([True, True, True, True, True, False, True]):
        stamp = base + i * 1_000_000
        pose = np.array([i, 0, 0, 0, 0, 0, 1], dtype=np.float32)
        tracking = replace(
            ControllerPairSample.empty("vive"), right_tracked=healthy,
            right_pose_valid=healthy, right_controller_pose=pose, right_tcp_pose=pose.copy(),
        )
        image = CameraSample(np.zeros((4, 4, 3), dtype=np.uint8), stamp, i + 1)
        samples.append((image, tracking, GripperObservation(0.5, healthy, stamp, i + 1), stamp, healthy))

    class FakeDevice:
        """逐次交付固定观测，不打开设备。"""

        def __init__(self, *args, **kwargs):
            """初始化固定样本迭代器。"""
            self.samples = iter(samples)

        def __enter__(self):
            """返回模拟设备。"""
            return self

        def __exit__(self, *args):
            """结束模拟设备会话。"""

        def sample(self, now, *, after_sequence=None):
            """返回下一组合成观测。"""
            return next(self.samples)

    @contextmanager
    def fake_keyboard():
        """模拟开始、保存、再次开始、失效丢弃及退出。"""
        keys = iter([" ", "", " ", " ", " ", "", "\x1b"])
        yield lambda: next(keys)

    monkeypatch.setattr(umi_capture, "ThreadPoolExecutor", ImmediateExecutor)
    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: {"tracker_camera": np.eye(4).tolist()})
    monkeypatch.setattr(umi_capture, "metadata", lambda *a: {"recording_device": "vive"})
    monkeypatch.setattr(umi_capture, "load_session", lambda *a, **k: {})
    monkeypatch.setattr(umi_capture, "NativeUmi", FakeDevice)
    monkeypatch.setattr(umi_capture, "keyboard", fake_keyboard)
    monkeypatch.setattr(
        umi_capture, "_prepare_streaming_episode",
        lambda *_: {"encoder_flush_s": 0.0, "video_verify_s": 0.0},
    )
    monkeypatch.setattr(umi_capture, "_open_recording_dataset", open_dataset)
    monkeypatch.setattr(umi_capture, "_start_camera_viewer", lambda *args: viewer)
    monkeypatch.setattr(umi_capture, "log_live_preview", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        umi_capture, "log_capture_status",
        lambda _viewer, **status: events.append(("status", status)),
    )
    monkeypatch.setattr(umi_capture.time, "sleep", lambda *_: None)
    args = ["--calibration", str(calibration), "--output-dir", str(output)]
    if early_exit:
        args += ["--num-episodes", "1"]
    umi_capture.main(args)
    assert len(saved) == 1
    assert len(saved[0]) == 2
    assert all("observation.tracking.right_tcp_pose" in frame for frame in saved[0])
    assert dataset.clear_episode_buffer.call_count == (0 if early_exit else 1)
    dataset.finalize.assert_called_once()
    assert not (output / "robot_ik").exists()
    save_index = next(i for i, event in enumerate(events) if event[0] == "save")
    assert events[save_index - 1] == ("flush", None)
    assert events[save_index - 2][1]["saving"] is True
    assert events[save_index - 2][1]["frame_count"] == 2
    statuses = [status for name, status in events if name == "status"]
    assert any(s["saved"] == 1 and s["last_result"] == "已保存 2 帧" for s in statuses)
    assert any(s["recording"] and s["frame_count"] == 1 and not s["last_result"] for s in statuses)
    if early_exit:
        assert events[-1] == ("flush", None)
        assert events[-2][1]["last_result"] == "已保存 2 帧"
    else:
        assert any("Tracker 未追踪" in s["last_result"] for s in statuses)
        output_text = capsys.readouterr().out
        assert "当前段已丢弃：Tracker 未追踪" in output_text
        assert "按空格重新开始" in output_text
    viewer.disconnect.assert_called_once()


@pytest.mark.parametrize("resume", [False, True])
def test_status_persists_results_and_resets_for_each_session(tmp_path, monkeypatch, resume, capsys):
    """普通刷新保留结果，新段清除结果，续录也只统计本次保存段数。"""
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("{}")
    output = tmp_path / "dataset"
    output.mkdir()
    dataset = Mock()
    viewer = Mock()
    statuses = []

    def open_dataset(*args):
        """构造已有数据集所需的模拟元数据文件。"""
        (output / "meta").mkdir(exist_ok=True)
        (output / "meta/info.json").write_text("{}")
        # 假设续录数据集已有多段；面板不应把它们计入本次保存数。
        dataset.meta.total_episodes = 8 if resume else 0
        return dataset

    class FakeDevice:
        """为每轮提供新的有效相机帧及对应的健康检查。"""

        def __init__(self, *args, **kwargs):
            """初始化帧序号。"""
            self.sequence = 0
            self.last_health = umi_capture.CaptureHealth(True, True, 150_000_000, 0)

        def __enter__(self):
            """返回模拟设备。"""
            return self

        def __exit__(self, *args):
            """结束模拟设备会话。"""

        def sample(self, now, *, after_sequence=None):
            """生成匹配目标时间的样本，避免重复帧触发自动丢弃。"""
            self.sequence += 1
            stamp = now - 150_000_000
            image = CameraSample(np.zeros((4, 4, 3), dtype=np.uint8), stamp, self.sequence)
            pose = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
            tracking = replace(
                ControllerPairSample.empty("vive"), right_tracked=True,
                right_pose_valid=True, right_controller_pose=pose, right_tcp_pose=pose.copy(),
            )
            gripper = GripperObservation(0.5, True, stamp, self.sequence)
            return image, tracking, gripper, stamp, True

    @contextmanager
    def fake_keyboard():
        """保存、等待、开始新段、手动取消、等待，再退出。"""
        keys = iter(["", " ", " ", "", "", " ", "\x1b", "", "\x1b"])
        yield lambda: next(keys)

    monotonic_values = count()
    monkeypatch.setattr(umi_capture.time, "monotonic", lambda: next(monotonic_values) / 10)
    monkeypatch.setattr(umi_capture.time, "sleep", lambda *_: None)
    monkeypatch.setattr(umi_capture, "ThreadPoolExecutor", ImmediateExecutor)
    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: {"tracker_camera": np.eye(4).tolist()})
    monkeypatch.setattr(umi_capture, "metadata", lambda *a: {"recording_device": "vive"})
    monkeypatch.setattr(umi_capture, "load_session", lambda *a, **k: {})
    validate = Mock(return_value={"recording_device": "vive"})
    monkeypatch.setattr(umi_capture, "validate_resume_target", validate)
    monkeypatch.setattr(umi_capture, "_check_output_directory", lambda *args: None)
    monkeypatch.setattr(umi_capture, "_prepare_output_directory", lambda *args: None)
    monkeypatch.setattr(umi_capture, "NativeUmi", FakeDevice)
    monkeypatch.setattr(umi_capture, "keyboard", fake_keyboard)
    monkeypatch.setattr(
        umi_capture, "_prepare_streaming_episode",
        lambda *_: {"encoder_flush_s": 0.0, "video_verify_s": 0.0},
    )
    monkeypatch.setattr(umi_capture, "_open_recording_dataset", open_dataset)
    monkeypatch.setattr(umi_capture, "_start_camera_viewer", lambda *args: viewer)
    monkeypatch.setattr(umi_capture, "log_live_preview", lambda *a, **k: None)
    monkeypatch.setattr(
        umi_capture, "log_capture_status",
        lambda _viewer, **status: statuses.append(status),
    )
    args = ["--calibration", str(calibration), "--output-dir", str(output)]
    if resume:
        args.append("--resume")
    umi_capture.main(args)

    assert validate.call_count == int(resume)
    normal = [status for status in statuses if not status.get("saving", False)]
    assert len(normal) == 7
    ready, first_start, saved, saved_wait, next_start, discarded, discarded_wait = normal
    initial_total = 8 if resume else 0  # 续录从已有段数继续编号。
    assert ready["total_episodes"] == initial_total
    assert first_start["total_episodes"] == initial_total
    assert all(s["total_episodes"] == initial_total for s in statuses if s.get("saving"))
    assert all(s["total_episodes"] == initial_total + 1 for s in normal[2:])
    terminal = capsys.readouterr().out
    assert f"当前 episode ID：{initial_total}；" in terminal
    assert f"已保存 episode ID：{initial_total}；" in terminal
    assert f"episode 总数（已保存）：{initial_total + 1}；" in terminal
    assert ready["saved"] == 0 and not ready["last_result"]
    assert first_start["recording"] and first_start["frame_count"] == 1
    assert saved["saved"] == 1 and saved["last_result"] == "已保存 1 帧"
    assert saved_wait["saved"] == 1 and saved_wait["last_result"] == saved["last_result"]
    assert next_start["recording"] and next_start["frame_count"] == 1
    assert not next_start["last_result"] and next_start["saved"] == 1
    assert discarded["last_result"] == "当前段已丢弃：用户取消"
    assert not discarded["recording"] and discarded["frame_count"] == 0
    assert discarded_wait["last_result"] == discarded["last_result"]
    assert discarded_wait["saved"] == 1
    dataset.save_episode.assert_called_once()
    dataset.clear_episode_buffer.assert_called_once()


@pytest.mark.parametrize("bad_value", ["-1", "101", "abc"])
def test_invalid_low_battery_percent_rejected(tmp_path, bad_value):
    """非法的 --low-battery-percent 在触及硬件之前被命令行解析拒绝。"""
    with pytest.raises(SystemExit) as error:
        umi_capture.main(["--output-dir", str(tmp_path / "ds"), "--low-battery-percent", bad_value])
    assert error.value.code == 2


def test_low_battery_alerts_without_discarding_and_forwards_survive_config(
    tmp_path, monkeypatch, capsys,
):
    """低电量在终端输出报警且不阻断录制，同时透传 --survive-configfile。"""
    from handumi.tracking.battery import TrackerBatteryStatus

    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("{}")
    survive_cfg = tmp_path / "survive.json"
    output = tmp_path / "dataset"
    output.mkdir()
    captured_kwargs = {}

    class ImmediateExecutor:
        def __init__(self, max_workers):
            assert max_workers == 1

        def submit(self, fn, *args, **kwargs):
            future = Future()
            future.set_result(fn(*args, **kwargs))
            return future

        def shutdown(self, wait=True):
            pass

    dataset = SimpleNamespace(
        meta=SimpleNamespace(total_episodes=0),
        add_frame=Mock(),
        save_episode=Mock(),
        clear_episode_buffer=Mock(),
        finalize=Mock(),
    )

    def open_dataset(*_args):
        (output / "meta").mkdir(exist_ok=True)
        (output / "meta/info.json").write_text("{}")
        return dataset

    class FakeLowBatteryDevice:
        def __init__(self, *args, **kwargs):
            captured_kwargs.update(kwargs)
            self.sequence = 0
            self.last_health = umi_capture.CaptureHealth(True, True, 150_000_000, 0)
            self.tracker = SimpleNamespace(
                battery=lambda: TrackerBatteryStatus(percent=12, charging=False, serial="LHR-LOW")
            )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def sample(self, now, *, after_sequence=None):
            self.sequence += 1
            stamp = now - 150_000_000
            image = CameraSample(np.zeros((4, 4, 3), dtype=np.uint8), stamp, self.sequence)
            pose = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
            tracking = replace(
                ControllerPairSample.empty("vive"), right_tracked=True,
                right_pose_valid=True, right_controller_pose=pose, right_tcp_pose=pose.copy(),
            )
            gripper = GripperObservation(0.5, True, stamp, self.sequence)
            return image, tracking, gripper, stamp, True

    @contextmanager
    def fake_keyboard():
        # 开始录制 -> 保存 -> 等待保存完成 -> 退出。
        keys = iter([" ", " ", "", "\x1b"])
        yield lambda: next(keys)

    monotonic_values = count()
    monkeypatch.setattr(umi_capture.time, "monotonic", lambda: next(monotonic_values) / 10)
    monkeypatch.setattr(umi_capture.time, "sleep", lambda *_: None)
    monkeypatch.setattr(umi_capture, "ThreadPoolExecutor", ImmediateExecutor)
    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: {"tracker_camera": np.eye(4).tolist()})
    monkeypatch.setattr(umi_capture, "metadata", lambda *a: {"recording_device": "vive"})
    monkeypatch.setattr(umi_capture, "load_session", lambda *a, **k: {})
    monkeypatch.setattr(umi_capture, "_check_output_directory", lambda *args: None)
    monkeypatch.setattr(umi_capture, "_prepare_output_directory", lambda *args: None)
    monkeypatch.setattr(umi_capture, "NativeUmi", FakeLowBatteryDevice)
    monkeypatch.setattr(umi_capture, "keyboard", fake_keyboard)
    monkeypatch.setattr(
        umi_capture, "_prepare_streaming_episode",
        lambda *_: {"encoder_flush_s": 0.0, "video_verify_s": 0.0},
    )
    monkeypatch.setattr(umi_capture, "_open_recording_dataset", open_dataset)
    monkeypatch.setattr(umi_capture, "_start_camera_viewer", lambda *args: None)

    umi_capture.main([
        "--calibration", str(calibration),
        "--output-dir", str(output),
        "--survive-configfile", str(survive_cfg),
        "--low-battery-percent", "15",
    ])

    assert captured_kwargs["survive_configfile"] == survive_cfg
    terminal = capsys.readouterr().out
    assert terminal.count("低电量报警") == 1
    assert "12%" in terminal and "LHR-LOW" in terminal
    dataset.save_episode.assert_called_once()
    dataset.clear_episode_buffer.assert_not_called()


def test_doctor_waits_for_known_battery_before_exiting(tmp_path, monkeypatch, capsys):
    """doctor 模式在同步就绪但电量仍为 unknown 时继续等待，直到收到有效电量才退出。"""
    from handumi.tracking.battery import TrackerBatteryStatus

    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("{}", encoding="utf-8")
    battery_sequence = iter([
        TrackerBatteryStatus(percent=None, charging=None, serial="LHR-DOC"),
        TrackerBatteryStatus(percent=None, charging=None, serial="LHR-DOC"),
        TrackerBatteryStatus(percent=82, charging=False, serial="LHR-DOC"),
    ])

    class FakeDoctorDevice:
        def __init__(self, *args, **kwargs):
            self.sequence = 0
            self.tracker = SimpleNamespace(battery=lambda: next(battery_sequence))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def sample(self, now, *, after_sequence=None):
            self.sequence += 1
            stamp = now - 150_000_000
            image = CameraSample(np.zeros((4, 4, 3), dtype=np.uint8), stamp, self.sequence)
            pose = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
            tracking = replace(
                ControllerPairSample.empty("vive"), right_tracked=True,
                right_pose_valid=True, right_controller_pose=pose, right_tcp_pose=pose.copy(),
            )
            gripper = GripperObservation(0.5, True, stamp, self.sequence)
            return image, tracking, gripper, stamp, True

    monotonic_values = count()
    monkeypatch.setattr(umi_capture.time, "monotonic", lambda: next(monotonic_values) * 0.5)
    monkeypatch.setattr(umi_capture.time, "sleep", lambda *_: None)
    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: {"tracker_camera": np.eye(4).tolist()})
    monkeypatch.setattr(umi_capture, "metadata", lambda *a, **k: {"recording_device": "vive"})
    monkeypatch.setattr(umi_capture, "load_session", lambda *a, **k: None)
    monkeypatch.setattr(umi_capture, "NativeUmi", FakeDoctorDevice)

    umi_capture.main(
        [
            "--calibration", str(calibration),
            "--rig-config", str(tmp_path / "missing-rig.yaml"),
            "--no-preview",
        ],
        mode="doctor",
    )

    lines = [
        line for line in capsys.readouterr().out.splitlines()
        if line.startswith("Tracker=")
    ]
    assert len(lines) == 3
    assert "Battery=unknown; ArUco=True; synchronized=True" in lines[0]
    assert "Battery=unknown; ArUco=True; synchronized=True" in lines[1]
    assert "Battery=82%; ArUco=True; synchronized=True" in lines[2]


def test_doctor_times_out_when_battery_stays_unknown(tmp_path, monkeypatch):
    """doctor 模式在同步正常但超过电量超时仍未收到有效电量时报错退出。"""
    from handumi.tracking.battery import TrackerBatteryStatus

    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("{}", encoding="utf-8")

    class FakeUnknownBatteryDevice:
        def __init__(self, *args, **kwargs):
            self.sequence = 0
            self.tracker = SimpleNamespace(
                battery=lambda: TrackerBatteryStatus(percent=None, charging=None, serial="LHR-DOC")
            )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def sample(self, now, *, after_sequence=None):
            self.sequence += 1
            stamp = now - 150_000_000
            image = CameraSample(np.zeros((4, 4, 3), dtype=np.uint8), stamp, self.sequence)
            pose = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
            tracking = replace(
                ControllerPairSample.empty("vive"), right_tracked=True,
                right_pose_valid=True, right_controller_pose=pose, right_tcp_pose=pose.copy(),
            )
            gripper = GripperObservation(0.5, True, stamp, self.sequence)
            return image, tracking, gripper, stamp, True

    # 模拟时间从 0 快速推进超过 DOCTOR_BATTERY_TIMEOUT_S。
    monotonic_values = iter([0.0, 1.0, 5.0, 11.0, 15.0, 21.0, 22.0])
    monkeypatch.setattr(umi_capture.time, "monotonic", lambda: next(monotonic_values, 25.0))
    monkeypatch.setattr(umi_capture.time, "sleep", lambda *_: None)
    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: {"tracker_camera": np.eye(4).tolist()})
    monkeypatch.setattr(umi_capture, "metadata", lambda *a, **k: {"recording_device": "vive"})
    monkeypatch.setattr(umi_capture, "load_session", lambda *a, **k: None)
    monkeypatch.setattr(umi_capture, "NativeUmi", FakeUnknownBatteryDevice)

    with pytest.raises(RuntimeError, match="未收到 Tracker 电量上报"):
        umi_capture.main(
            [
                "--calibration", str(calibration),
                "--rig-config", str(tmp_path / "missing-rig.yaml"),
                "--no-preview",
            ],
            mode="doctor",
        )


def test_record_default_output_dir_repo_id_and_task(tmp_path, monkeypatch, capsys):
    """未指定 --output-dir、--repo-id、--task 时使用默认输出目录、仓库标识与任务描述。"""
    default_dir = umi_capture._default_record_output_dir()
    assert not default_dir.is_absolute()
    assert re.fullmatch(r"outputs/umi_record_\d{14}", default_dir.as_posix())

    monkeypatch.chdir(tmp_path)
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("{}", encoding="utf-8")
    fixed_dir = Path("outputs/umi_record_20261126193000")
    monkeypatch.setattr(umi_capture, "_default_record_output_dir", lambda: fixed_dir)
    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: {"tracker_camera": np.eye(4).tolist()})
    monkeypatch.setattr(umi_capture, "metadata", lambda *a: {"recording_device": "vive"})
    monkeypatch.setattr(umi_capture, "load_session", lambda *a, **k: {})

    # 预演模式不创建目录也不打开硬件。
    monkeypatch.setattr(umi_capture, "NativeUmi", Mock(side_effect=AssertionError))
    umi_capture.main([
        "--calibration", str(calibration),
        "--rig-config", str(tmp_path / "missing-rig.yaml"),
        "--dry-run",
    ])
    assert f"Recording plan: {fixed_dir} (new dataset)" in capsys.readouterr().out
    assert not (tmp_path / "outputs").exists()

    # 模拟一次完整录制，验证传入数据集的 output_dir、repo_id 与写入帧的 task。
    opened = {}
    frames = []
    dataset = Mock()
    dataset.add_frame.side_effect = frames.append
    dataset.save_episode.side_effect = lambda: None
    dataset.clear_episode_buffer.side_effect = lambda: None

    def fake_open_dataset(args, snapshot, recording_metadata):
        """记录默认解析结果并准备清理阶段所需的 info.json。"""
        opened["output_dir"] = args.output_dir
        opened["repo_id"] = args.repo_id
        opened["task"] = args.task
        (args.output_dir / "meta").mkdir(parents=True)
        (args.output_dir / "meta/info.json").write_text(json.dumps({}), encoding="utf-8")
        return dataset

    base = umi_capture.time.monotonic_ns()
    pose = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    tracking = replace(
        ControllerPairSample.empty("vive"),
        right_tracked=True,
        right_pose_valid=True,
        right_controller_pose=pose,
        right_tcp_pose=pose.copy(),
    )
    samples = iter([
        (
            CameraSample(np.zeros((4, 4, 3), dtype=np.uint8), base + i * 1_000_000, i + 1),
            tracking,
            GripperObservation(0.5, True, base + i * 1_000_000, i + 1),
            base + i * 1_000_000,
            True,
        )
        for i in range(4)
    ])

    class FakeRecordDevice:
        """提供固定样本用于验证默认录制参数。"""

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def sample(self, now, *, after_sequence=None):
            return next(samples)

    @contextmanager
    def fake_keyboard():
        """模拟开始录制、录一帧、保存并退出。"""
        keys = iter([" ", "", " ", "\x1b"])
        yield lambda: next(keys)

    monkeypatch.setattr(umi_capture, "ThreadPoolExecutor", ImmediateExecutor)
    monkeypatch.setattr(umi_capture, "NativeUmi", FakeRecordDevice)
    monkeypatch.setattr(umi_capture, "keyboard", fake_keyboard)
    monkeypatch.setattr(
        umi_capture, "_prepare_streaming_episode",
        lambda *_: {"encoder_flush_s": 0.0, "video_verify_s": 0.0},
    )
    monkeypatch.setattr(umi_capture, "_open_recording_dataset", fake_open_dataset)

    umi_capture.main([
        "--calibration", str(calibration),
        "--rig-config", str(tmp_path / "missing-rig.yaml"),
        "--no-preview",
    ])

    assert opened == {
        "output_dir": fixed_dir,
        "repo_id": "crystal/umi",
        "task": "pick and place",
    }
    assert len(frames) == 2
    assert all(frame["task"] == "pick and place" for frame in frames)
    assert (tmp_path / fixed_dir / "meta/info.json").is_file()


def test_resume_without_output_dir_fails_before_device(tmp_path, monkeypatch):
    """续录未传 --output-dir 时在打开设备前参数报错退出。"""
    monkeypatch.chdir(tmp_path)
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: {"tracker_camera": np.eye(4).tolist()})
    monkeypatch.setattr(umi_capture, "NativeUmi", Mock(side_effect=AssertionError))

    with pytest.raises(SystemExit) as error:
        umi_capture.main([
            "--resume",
            "--calibration", str(calibration),
            "--rig-config", str(tmp_path / "missing-rig.yaml"),
            "--no-preview",
        ])

    assert error.value.code == 2
    assert not (tmp_path / "outputs").exists()
