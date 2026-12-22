"""验证 Lighthouse 原生光扫、录制生命周期、ROS2 CDR 和基站诊断语义。"""

import ctypes as ct
import json
import math
import shutil
import struct
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml
from mcap.reader import make_reader

from handumi.scripts import record_mcap
from handumi.tracking._libsurvive import LibsurviveBackend
from handumi.tracking.lighthouse import LightBatch, LightEvent
from handumi.tracking.vive import ViveTrackingProvider
from handumi.utils.ros2_mcap import LIGHTHOUSE_TOPIC, Ros2McapBagWriter


def test_native_light_window(tmp_path):
    """用本机 libsurvive 实际投影函数验证跨回绕计数、位姿新鲜度和通道映射。"""
    root = Path(__file__).resolve().parents[2]
    dep = root / "external_dependencies/libsurvive"
    build = dep / "build"
    if not (build / "libsurvive.so").exists() or not shutil.which("cc"):
        pytest.skip("需要已构建的 libsurvive 和 C 编译器")
    includes = [
        root / "native/handumi_survive",
        dep / "include/libsurvive",
        dep / "include",
        dep / "redist",
        dep / "libs/cnmatrix/include",
        dep / "libs/cnkalman/include",
    ]
    library = tmp_path / "fixture.so"
    subprocess.run(
        [
            "cc",
            "-std=gnu11",
            "-shared",
            "-fPIC",
            *(f"-I{x}" for x in includes),
            str(Path(__file__).with_name("lighthouse_fixture.c")),
            "-o",
            str(library),
            f"-L{build}",
            f"-Wl,-rpath,{build}",
            "-lsurvive",
            "-lm",
        ],
        check=True,
    )
    simulate = ct.CDLL(str(library)).simulate_light
    simulate.argtypes = [ct.POINTER(LightBatch), ct.c_size_t]
    batch = LightBatch()
    assert simulate(ct.byref(batch), ct.sizeof(batch)) == 0
    data = batch.diagnostics(batch.start_ns, batch.end_ns, 0, "table")
    (station,) = data["stations"]
    assert (station["channel"], station["index"], station["id"]) == (5, 0, 123)
    assert station["pose"] == pytest.approx([0.2, 0, 0.9, 0, 0, 0, 1])
    assert station["visible_sensors"] == [0, 1]
    assert station["residual_count"] == 1
    (sync,) = station["syncs"]
    assert sync["ootx"] and not sync["gen"] and sync["ticks"] == 8
    first, undecoded, stale = station["sweeps"]
    assert first["half_clock"] and first["pose_delta_ticks"] == 20
    assert first["predicted_rad"] == pytest.approx(0, abs=1e-6)
    assert first["residual_rad"] == pytest.approx(0.125, abs=1e-6)
    assert undecoded["angle_rad"] is None and undecoded["plane"] is None
    assert stale["angle_rad"] == 0.125 and stale["residual_rad"] is None


def light_window(start, end):
    """生成包含两站、一代同步、命中、重复命中和未解码光扫的测试窗口。"""
    batch = LightBatch(
        start_ns=start, end_ns=end, timebase_hz=48000000, sensor_count=20
    )
    for station in batch.stations:
        station.channel = -1
    batch.stations[0].channel = 3
    batch.stations[1].channel = 6
    batch.dropped = 2
    for i, sensor in enumerate([-1, 4, 4, 8]):
        batch.events[i] = LightEvent(
            monotonic_ns=start + 10 + i,
            ticks=100 + i,
            sensor=sensor,
            channel=3,
            generation=1,
            code=3,
            sweep_ticks=7,
            length=13,
            raw=1,
            plane=-1 if sensor == 8 else 1,
            angle=math.nan if sensor == 8 else 0.3,
            predicted=math.nan if sensor == 8 else 0.1,
        )
    batch.count = 4
    return batch


def test_window_visibility_and_clipping():
    """同步不计入可见性，重复命中去重，未解码保留，空站和残差缺失有明确语义。"""
    batch = light_window(0, 30)
    data = batch.diagnostics(0, 30, 100, "table")
    first, second = data["stations"]
    assert data["dropped_events"] == 2
    assert first["syncs"][0]["length_ticks"] == 13
    assert first["visible_sensors"] == [4, 8]
    assert first["visible_count"] == 2 and first["residual_count"] == 2
    assert first["residual_rms_rad"] == pytest.approx(0.2)
    assert first["sweeps"][0]["stamp_ns"] == 111
    assert first["sweeps"][0]["sweep_ticks"] == 7
    assert second["visible_sensors"] == [] and second["residual_rms_rad"] is None
    assert batch.diagnostics(30, 50, 0, "world") is None
    cropped = batch.diagnostics(12, 12 + 1, 100, "world")
    assert [e["ticks"] for e in cropped["stations"][0]["sweeps"]] == [102, 103]
    assert cropped["end_ns"] == 113 and cropped["snapshot_ns"] == 130


def test_unmapped_channel_keeps_raw_events() -> None:
    """首次同步前保留未知通道的光扫，不能把缺失的基站信息当成零值。"""
    batch = light_window(0, 30)
    batch.events[1].channel = 9
    batch.events[2].channel = 9
    first, second, unknown = batch.diagnostics(0, 30, 0, "world")["stations"]
    assert [first["channel"], second["channel"], unknown["channel"]] == [3, 6, 9]
    for field in ("index", "id", "pose", "ootx_set", "disabled"):
        assert unknown[field] is None
    assert unknown["syncs"] == []
    assert [row["ticks"] for row in unknown["sweeps"]] == [101, 102]
    assert unknown["visible_sensors"] == [4]
    assert first["visible_sensors"] == [8]


def test_mcap_record_stop_and_readback(tmp_path):
    """录制停止时取出最后一批，读回并核对 ROS2 诊断消息与时间戳。"""
    args = record_mcap.build_parser().parse_args(
        [
            "--no-preview",
            "--camera-device",
            "0",
            "-o",
            str(tmp_path / "bag"),
        ]
    )
    settings = record_mcap.resolve_capture_settings(args)
    assert record_mcap._create_default_tracker(settings).lighthouse_diagnostics
    tracker = Mock()
    camera = Mock(timestamp_source="soe")
    tracker.latest.return_value.right_tracked = False
    camera.samples_since.return_value = []
    tracker.samples_since.return_value = []
    tracker.drain_lighthouse.return_value = []
    jpeg = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()
    keys = iter([" ", "", "q"])

    def key():
        """模拟从待机切换到录制，产生一组图像与位姿。"""
        k = next(keys)
        if k == "":
            now = time.monotonic_ns()
            camera.samples_since.return_value = [
                SimpleNamespace(sequence=1, capture_time_ns=now, jpeg=jpeg)
            ]
            tracker.samples_since.return_value = [
                SimpleNamespace(
                    sequence=1,
                    pc_monotonic_ns=now,
                    right_device_controller_pose=np.array([0, 0, 0, 0, 0, 0, 1]),
                )
            ]
            tracker.stop.side_effect = lambda: setattr(
                tracker.drain_lighthouse,
                "return_value",
                [light_window(now, time.monotonic_ns())],
            )
        return k

    summary = record_mcap.run_mcap_capture(
        settings,
        tracker=tracker,
        camera=camera,
        read_key_override=key,
    )
    tracker.stop.assert_called_once()
    assert summary.total_count == 3 and summary.lighthouse_count == 1
    metadata = yaml.safe_load(summary.metadata_path.read_text())[
        "rosbag2_bagfile_information"
    ]
    assert metadata["message_count"] == metadata["files"][0]["message_count"] == 3
    assert metadata["topics_with_message_count"][-1]["message_count"] == 1
    with summary.mcap_path.open("rb") as stream:
        messages = list(make_reader(stream).iter_messages())
    schema, channel, msg = next(m for m in messages if m[1].topic == LIGHTHOUSE_TOPIC)
    assert channel.message_encoding == "cdr" and schema.name == "std_msgs/msg/String"
    assert msg.data[:4] == b"\0\1\0\0" and msg.data[-1] == 0
    assert struct.unpack_from("<I", msg.data, 4)[0] == len(msg.data) - 8
    doc = json.loads(msg.data[8:-1])
    assert doc["end_ns"] == msg.publish_time == msg.log_time
    assert (
        doc["stations"][0]["syncs"][0]["stamp_ns"] == messages[0][2].publish_time + 10
    )
    assert doc["stations"][0]["sweeps"][-1]["residual_rad"] is None


@pytest.mark.parametrize("failure_source", ["camera", "tracker", "stop"])
def test_capture_error_flushes_lighthouse_before_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_source: str,
) -> None:
    """相机或追踪线程出错时仍保存尾窗，排除停止 Tracker 期间才到达的事件。"""
    args = record_mcap.build_parser().parse_args(
        ["--auto-start", "--no-preview", "--camera-device", "0", "-o", str(tmp_path), "-n", "bag"]
    )
    settings = record_mcap.resolve_capture_settings(args)
    camera = Mock()
    tracker = record_mcap._create_default_tracker(settings)
    tracker.start = Mock()
    tracker.backend = Mock()
    failure = RuntimeError("设备断开")
    camera.samples_since.side_effect = [[], failure]
    clock = SimpleNamespace(
        monotonic=time.monotonic, monotonic_ns=lambda: 100, time_ns=lambda: 1100,
    )
    monkeypatch.setattr(record_mcap, "time", clock)
    cleanup_order = []

    def read_key() -> str:
        """模拟在单调时钟 112 纳秒时读取相机失败，或按键停止后发现追踪线程失败。"""
        clock.monotonic_ns = lambda: 112
        return "" if failure_source == "camera" else "q"

    @contextmanager
    def keyboard():
        """恢复终端可能等待输出完成，这段延迟不能计入录制。"""
        try:
            yield read_key
        finally:
            cleanup_order.append("keyboard")
            clock.monotonic_ns = lambda: 118

    monkeypatch.setattr(record_mcap, "_optional_keyboard", keyboard)

    def stop_tracker() -> None:
        """停止时才交出含 110 至 113 纳秒事件的尾窗。"""
        cleanup_order.append("tracker")
        clock.monotonic_ns = lambda: 120
        if failure_source == "tracker":
            tracker.error = failure
        tracker.backend.read_lighthouse.return_value = light_window(100, 120)
        tracker._collect_lighthouse()
        if failure_source == "stop":
            raise failure

    tracker.stop = Mock(side_effect=stop_tracker)
    with pytest.raises(RuntimeError) as caught:
        record_mcap.run_mcap_capture(settings, tracker=tracker, camera=camera)
    if failure_source == "tracker":
        assert caught.value.__cause__ is failure
    else:
        assert caught.value is failure
    assert cleanup_order == ["keyboard", "tracker"]
    tracker.stop.assert_called_once()
    camera.disconnect.assert_called_once()
    with (settings.output_dir / "bag_0.mcap").open("rb") as stream:
        messages = list(make_reader(stream).iter_messages(topics=[LIGHTHOUSE_TOPIC]))
    assert len(messages) == 1
    _, _, msg = messages[0]
    doc = json.loads(msg.data[8:-1])
    assert msg.log_time == doc["end_ns"] == 1112
    assert doc["snapshot_ns"] == 1120
    assert [row["stamp_ns"] for row in doc["stations"][0]["sweeps"]] == [1111, 1112]


def test_tail_write_and_close_errors_preserve_capture_error(tmp_path: Path) -> None:
    """尾窗写入和关包同时失败时，保留相机异常并继续释放设备，不重复关包。"""
    args = record_mcap.build_parser().parse_args(
        ["--auto-start", "--no-preview", "--camera-device", "0", "-o", str(tmp_path)]
    )
    settings = record_mcap.resolve_capture_settings(args)
    camera, tracker, writer = Mock(), Mock(), Mock()
    failure = RuntimeError("相机断开")
    camera.samples_since.side_effect = [[], failure]
    tracker.samples_since.return_value = []
    tracker.drain_lighthouse.return_value = []

    def stop_tracker() -> None:
        """模拟轮询结束时移交覆盖录制区间的窗口。"""
        tracker.drain_lighthouse.return_value = [light_window(0, time.monotonic_ns())]

    tracker.stop.side_effect = stop_tracker
    writer.write_lighthouse.side_effect = OSError("尾窗写入错误")
    writer.close.side_effect = OSError("索引写入错误")
    with pytest.raises(RuntimeError) as caught:
        record_mcap.run_mcap_capture(
            settings, tracker=tracker, camera=camera, read_key_override=lambda: "",
            writer_factory=Mock(return_value=writer),
        )
    assert caught.value is failure
    assert any("尾窗写入错误" in note for note in failure.__notes__)
    assert any("索引写入错误" in note for note in failure.__notes__)
    tracker.stop.assert_called_once()
    writer.write_lighthouse.assert_called_once()
    writer.close.assert_called_once()
    camera.disconnect.assert_called_once()


def test_diagnostics_opt_out_and_topic_conflict(tmp_path):
    """关闭诊断可继续使用旧库，话题冲突在创建输出目录前失败。"""
    parser = record_mcap.build_parser()
    argv = ["--camera-device", "0", "--pose-topic", LIGHTHOUSE_TOPIC]
    with pytest.raises(ValueError, match="冲突"):
        record_mcap.resolve_capture_settings(parser.parse_args(argv))
    settings = record_mcap.resolve_capture_settings(
        parser.parse_args([*argv, "--no-lighthouse-diagnostics"])
    )
    assert not record_mcap._create_default_tracker(settings).lighthouse_diagnostics
    with pytest.raises(ValueError, match="冲突"):
        Ros2McapBagWriter(
            tmp_path / "bag", image_topic=LIGHTHOUSE_TOPIC, lighthouse=True
        )
    assert not (tmp_path / "bag").exists()


def test_missing_native_diagnostics_and_overflow():
    """旧库启动失败时关闭会话，并显式报告消费端积压造成的窗口丢失。"""
    backend = LibsurviveBackend()
    backend._lib = SimpleNamespace(handumi_survive_close=Mock())
    backend.open = Mock(side_effect=lambda *a, **kw: setattr(backend, "_handle", 1))
    tracker = ViveTrackingProvider(
        "", None, backend=backend, lighthouse_diagnostics=True
    )
    with pytest.raises(RuntimeError, match="重新编译"):
        tracker.start()
    backend._lib.handumi_survive_close.assert_called_once_with(1)
    backend.read_lighthouse = Mock(return_value=LightBatch())
    for _ in range(tracker._light_batches.maxlen + 1):
        tracker._collect_lighthouse()
    with pytest.raises(RuntimeError, match="溢出"):
        tracker.drain_lighthouse()


def test_provider_collects_without_pose_and_flushes_on_stop():
    """即使没有位姿，也会独立采集诊断窗口，停止时在同一线程先取尾窗再关闭。"""
    polling = threading.Event()
    release = threading.Event()
    calls = []
    backend = Mock()

    def read():
        """返回一个原生窗口并检查执行线程。"""
        calls.append(("read", threading.get_ident()))
        return LightBatch(end_ns=time.monotonic_ns())

    def step():
        """暂停一次轮询，以便触发无有效位姿时的停止清理。"""
        polling.set()
        release.wait(2)
        return SimpleNamespace(battery_valid=False, pose_valid=False, connected=True)

    backend.read_lighthouse.side_effect = read
    backend.step.side_effect = step
    backend.close.side_effect = lambda: calls.append(("close", threading.get_ident()))
    tracker = ViveTrackingProvider(
        "", None, backend=backend, lighthouse_diagnostics=True
    )
    tracker.start()
    try:
        assert polling.wait(2)
    finally:
        tracker._stop.set()
        release.set()
        tracker.stop()
    windows = tracker.drain_lighthouse()
    assert len(windows) == len(calls) - 2 >= 1
    assert calls[-1][0] == "close"
    assert len({thread_id for _, thread_id in calls}) == 1
    assert not tracker.drain_lighthouse()
