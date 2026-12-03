"""验证 Vive 原始录制与离线转换使用同一 V4L2 时间戳来源。"""

import json
from contextlib import nullcontext
from dataclasses import replace
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import yaml

from handumi.cameras import v4l2
from handumi.cameras.v4l2 import MjpegFrame
from handumi.dataset.umi_raw import RAW_SCHEMA, recording_lock, write_json
from handumi.scripts import calibrate_umi, cli, convert_umi, record_umi_raw, umi_capture
from handumi.tracking.base import ControllerPairSample


def test_live_v4l2_time_calibration_uses_driver_capture_time(
    tmp_path, table_setup, monkeypatch,
):
    """标定留下驱动取戳点与采集时刻，并保留 OpenCV 的时间偏移。"""
    snapshot, *_ = table_setup
    calibration = tmp_path / "calibration.yaml"
    capture = tmp_path / "time-observations.json"
    calibration.write_text(yaml.safe_dump(snapshot))
    ok, jpeg = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))
    assert ok
    frame = MjpegFrame(jpeg.tobytes(), 1_000_000_000, 2, 1_020_000_000)
    read = Mock(side_effect=[frame])
    camera = SimpleNamespace(read=read, timestamp_source="soe")
    sample = replace(
        ControllerPairSample.empty("vive"), pc_monotonic_ns=995_000_000, right_tracked=True,
    )
    tracker = SimpleNamespace(
        start=Mock(), stop=Mock(), error=None, _history=[sample], _lock=Lock(),
        events_since=lambda stamp: [sample] if stamp < sample.pc_monotonic_ns else [],
    )
    for module in (v4l2, calibrate_umi):
        monkeypatch.setattr(
            module, "V4L2MjpegCamera", Mock(return_value=nullcontext(camera)), raising=False,
        )
    for module in (umi_capture, calibrate_umi):
        monkeypatch.setattr(
            module, "make_umi_tracker", Mock(return_value=tracker), raising=False,
        )
    monkeypatch.setattr(
        calibrate_umi, "NativeUmi", Mock(side_effect=AssertionError("打开了 OpenCV 相机")),
    )
    monkeypatch.setattr(calibrate_umi, "time", SimpleNamespace(
        monotonic=lambda: 5 if read.called else 0, sleep=lambda _: None,
    ))
    detection = (np.zeros((24, 3)), np.zeros((24, 2)), np.eye(4))
    monkeypatch.setattr(calibrate_umi, "detect_board_details", Mock(return_value=(detection, [])))
    solver = Mock(return_value={"accepted": True, "offset_s": -0.005})
    monkeypatch.setattr(calibrate_umi, "solve_time", solver)

    cli.main([
        "calibrate", "umi", "time", "--v4l2", "--calibration", str(calibration),
        "--duration", "4", "--no-preview", "--capture-output", str(capture),
    ])

    observations = json.loads(capture.read_text())
    assert observations["timestamp_source"] == "soe"
    assert observations["camera_times"] == [1.0]
    assert solver.call_args.args[0] == [1.0]
    saved = yaml.safe_load(calibration.read_text())
    assert saved["time"] == snapshot["time"]
    assert saved["time_v4l2"]["timestamp_source"] == "soe"
    assert saved["time_v4l2"]["offset_s"] == -0.005


def test_time_command_recomputes_tagged_v4l2_observations(
    tmp_path, table_setup, monkeypatch,
):
    """离线重算根据采集文件内记录的驱动取戳点选择标定字段。"""
    snapshot, *_ = table_setup
    calibration, capture = tmp_path / "calibration.yaml", tmp_path / "observations.json"
    calibration.write_text(yaml.safe_dump(snapshot))
    write_json(capture, {
        "timestamp_source": "eof", "camera_times": [1.0], "observations": [],
        "tracker_times": [], "tracker_poses": [], "tracker_valid": [],
    })
    monkeypatch.setattr(calibrate_umi, "solve_time", Mock(return_value={"accepted": True, "offset_s": -0.001}))

    cli.main(["calibrate", "umi", "time", "--calibration", str(calibration), "--input", str(capture)])

    saved = yaml.safe_load(calibration.read_text())
    assert saved["time"] == snapshot["time"]
    assert saved["time_v4l2"]["timestamp_source"] == "eof"
    assert saved["time_v4l2"]["offset_s"] == -0.001


def test_v4l2_time_rejects_untagged_observations(tmp_path, table_setup, monkeypatch, capsys):
    """明确请求 V4L2 标定时，旧观测文件须在解算前拒绝。"""
    snapshot, *_ = table_setup
    calibration, capture = tmp_path / "calibration.yaml", tmp_path / "observations.json"
    original = yaml.safe_dump(snapshot)
    calibration.write_text(original)
    write_json(capture, {
        "camera_times": [1.0], "observations": [], "tracker_times": [],
        "tracker_poses": [], "tracker_valid": [],
    })
    solver = Mock(side_effect=AssertionError("解算了来源未知的时间戳"))
    monkeypatch.setattr(calibrate_umi, "solve_time", solver)

    with pytest.raises(SystemExit) as error:
        cli.main([
            "calibrate", "umi", "time", "--v4l2", "--calibration", str(calibration),
            "--input", str(capture),
        ])

    assert error.value.code == 2
    assert "时间戳" in capsys.readouterr().err
    assert calibration.read_text() == original
    solver.assert_not_called()


def test_record_preflight_rejects_opencv_only_time_calibration(
    tmp_path, table_setup, monkeypatch, capsys,
):
    """原始录制预演要求有 V4L2 来源的时间偏移。"""
    snapshot, _, session, _ = table_setup
    calibration, table = tmp_path / "umi.yaml", tmp_path / "table.yaml"
    calibration.write_text(yaml.safe_dump(snapshot))
    table.write_text(yaml.safe_dump(session))
    opener = Mock(side_effect=AssertionError("录制预演打开了相机"))
    monkeypatch.setattr(record_umi_raw, "V4L2MjpegCamera", opener)
    output = tmp_path / "raw"

    with pytest.raises(SystemExit) as error:
        cli.main([
            "record", "--device", "vive", "--calibration", str(calibration),
            "--session-calibration", str(table), "--output-dir", str(output), "--dry-run",
        ])

    assert error.value.code == 2
    assert "V4L2" in capsys.readouterr().err
    assert not output.exists()
    opener.assert_not_called()


def test_record_checks_driver_timestamp_source_before_starting_tracker(
    tmp_path, table_setup, monkeypatch, capsys,
):
    """相机帧开始与帧结束取戳不一致时不开始录制。"""
    snapshot, _, session, _ = table_setup
    snapshot["time_v4l2"] = {"accepted": True, "offset_s": 0.0, "timestamp_source": "eof"}
    calibration, table = tmp_path / "umi.yaml", tmp_path / "table.yaml"
    calibration.write_text(yaml.safe_dump(snapshot))
    table.write_text(yaml.safe_dump(session))
    frame = MjpegFrame(b"jpeg", 1_000_000_000, 1, 1_020_000_000)
    camera = SimpleNamespace(read=Mock(return_value=frame), timestamp_source="soe")
    tracker = Mock(side_effect=AssertionError("时间戳来源不符时启动了 Tracker"))
    monkeypatch.setattr(record_umi_raw, "V4L2MjpegCamera", Mock(return_value=nullcontext(camera)))
    monkeypatch.setattr(record_umi_raw, "keyboard", lambda: nullcontext(lambda: ""))
    monkeypatch.setattr(record_umi_raw, "make_umi_tracker", tracker)
    output = tmp_path / "raw"

    with pytest.raises(SystemExit) as error:
        cli.main([
            "record", "--device", "vive", "--calibration", str(calibration),
            "--session-calibration", str(table), "--output-dir", str(output), "--no-preview",
        ])

    assert error.value.code == 1
    assert "时间戳" in capsys.readouterr().err
    assert not (output / "meta/info.json").exists()
    tracker.assert_not_called()


def test_conversion_rejects_opencv_only_snapshot(tmp_path, table_setup):
    """离线转换拒绝来源不匹配的旧快照，且不发布输出和报告。"""
    snapshot, _, session, _ = table_setup
    source, output = tmp_path / "raw", tmp_path / "derived"
    info = {
        "format": RAW_SCHEMA, "fps": 30, "repo_id": "local/test",
        "conversion_metadata": umi_capture.metadata(snapshot, session),
    }
    info_path = source / "meta/info.json"
    write_json(info_path, info)
    with recording_lock(source, recording=True):
        pass
    with pytest.raises(ValueError, match="V4L2"):
        convert_umi.convert(source, output, encoder="cpu")
    assert not output.exists()
    assert not output.with_suffix(".report.json").exists()
