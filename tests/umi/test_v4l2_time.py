"""验证 Vive 原始录制与离线转换使用同一 V4L2 时间戳来源。"""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from handumi.cameras.v4l2 import MjpegFrame
from handumi.dataset.umi_raw import RAW_SCHEMA, recording_lock, write_json
from handumi.scripts import cli, convert_umi, record_umi_raw, umi_capture


def test_native_umi_checks_format_and_source(table_setup, monkeypatch):
    """验证 NativeUmi 拒绝非 MJPG 格式和不匹配的 V4L2 取戳点。"""
    snapshot, _, session, _ = table_setup
    yuyv_snapshot = {**snapshot, "fourcc": "YUYV"}
    with pytest.raises(ValueError, match="MJPG"):
        umi_capture.NativeUmi(yuyv_snapshot, tracker=Mock(), session=session)

    # NativeUmi 默认实例化 V4L2MjpegCameraDevice，并在驱动取戳点不符时拒绝采样。
    fake_v4l2 = SimpleNamespace(
        connect=Mock(),
        disconnect=Mock(),
        timestamp_source="soe",
        sample_at=Mock(
            return_value=SimpleNamespace(
                image=np.zeros((48, 64, 3), dtype=np.uint8),
                capture_time_ns=1_000_000_000,
                sequence=1,
            )
        ),
    )
    factory = Mock(return_value=fake_v4l2)
    monkeypatch.setattr(umi_capture, "V4L2MjpegCameraDevice", factory)
    snapshot["time"] = {"offset_s": -0.01, "timestamp_source": "eof"}
    devices = umi_capture.NativeUmi(snapshot, tracker=Mock(error=None), session=session)
    factory.assert_called_once_with(0, 64, 48, 30)
    with pytest.raises(ValueError, match="soe.*eof"):
        devices.sample(now_ns=1_200_000_000)


def test_record_preflight_requires_v4l2_source_and_rejects_opencv_or_untagged_external(
    tmp_path, table_setup, monkeypatch, capsys,
):
    """原始录制预演要求 V4L2 取戳来源，拒绝 OpenCV 标定与未声明来源的外部导入。"""
    snapshot, _, session, _ = table_setup
    snapshot["time"] = {
        "acceptance": "external",
        "capture_backend": "v4l2",
        "timestamp_source": "soe",
        "offset_s": -0.0398,
    }
    calibration, table = tmp_path / "umi.yaml", tmp_path / "table.yaml"
    calibration.write_text(yaml.safe_dump(snapshot))
    table.write_text(yaml.safe_dump(session))
    opener = Mock(side_effect=AssertionError("录制预演打开了相机"))
    monkeypatch.setattr(record_umi_raw, "V4L2MjpegCamera", opener)
    output = tmp_path / "raw"

    cli.main([
        "record", "--device", "vive", "--calibration", str(calibration),
        "--session-calibration", str(table), "--output-dir", str(output), "--dry-run",
    ])
    assert not output.exists()
    opener.assert_not_called()

    for bad_time, match in [
        (None, "时间标定"),
        ({"capture_backend": "opencv", "offset_s": -0.025}, "OpenCV"),
        ({"acceptance": "external", "offset_s": -0.0398}, "--timestamp-source"),
    ]:
        snapshot["time"] = bad_time
        calibration.write_text(yaml.safe_dump(snapshot))
        with pytest.raises(SystemExit) as error:
            cli.main([
                "record", "--device", "vive", "--calibration", str(calibration),
                "--session-calibration", str(table), "--output-dir", str(output), "--dry-run",
            ])
        assert error.value.code == 2
        assert match in capsys.readouterr().err
        assert not output.exists()
        opener.assert_not_called()


def test_record_checks_driver_timestamp_source_before_starting_tracker(
    tmp_path, table_setup, monkeypatch, capsys,
):
    """time 记录了 timestamp_source 时，取戳来源与相机不一致不开始录制。"""
    snapshot, _, session, _ = table_setup
    snapshot["time"] = {"offset_s": 0.0, "timestamp_source": "eof"}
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


def test_record_with_declared_external_v4l2_time_checks_source_and_passes_offset(
    tmp_path, table_setup, monkeypatch,
):
    """外部标定声明了 V4L2 timestamp_source 且与驱动一致时正常开录并传递偏移。"""
    snapshot, _, session, _ = table_setup
    snapshot["time"] = {
        "acceptance": "external",
        "capture_backend": "v4l2",
        "timestamp_source": "soe",
        "offset_s": -0.025,
    }
    calibration, table = tmp_path / "umi.yaml", tmp_path / "table.yaml"
    calibration.write_text(yaml.safe_dump(snapshot))
    table.write_text(yaml.safe_dump(session))
    frame = MjpegFrame(b"jpeg", 1_000_000_000, 1, 1_020_000_000)
    camera = SimpleNamespace(read=Mock(return_value=frame), timestamp_source="soe", buffer_capacity=64)
    tracker = SimpleNamespace(start=Mock(), stop=Mock(), error=None)
    recorded = []
    monkeypatch.setattr(record_umi_raw, "V4L2MjpegCamera", Mock(return_value=nullcontext(camera)))
    monkeypatch.setattr(record_umi_raw, "keyboard", lambda: nullcontext(lambda: ""))
    monkeypatch.setattr(record_umi_raw, "make_umi_tracker", Mock(return_value=tracker))
    monkeypatch.setattr(
        record_umi_raw, "_record_loop",
        lambda root, args, cam, trk, offset_ns, *rest: recorded.append(offset_ns),
    )
    output = tmp_path / "raw"

    cli.main([
        "record", "--device", "vive", "--calibration", str(calibration),
        "--session-calibration", str(table), "--output-dir", str(output), "--no-preview",
    ])

    assert recorded == [-25_000_000]
    assert (output / "meta/info.json").exists()


def test_conversion_accepts_v4l2_external_time_and_rejects_untagged_or_opencv_time(tmp_path, table_setup):
    """离线转换支持声明 V4L2 来源的外部 time，并拒绝缺少或非 V4L2 来源的时间标定。"""
    snapshot, _, session, _ = table_setup
    snapshot["time"] = {
        "acceptance": "external",
        "capture_backend": "v4l2",
        "timestamp_source": "eof",
        "offset_s": -0.007,
    }
    source, output = tmp_path / "raw", tmp_path / "derived"
    info = {
        "format": RAW_SCHEMA, "fps": 30, "repo_id": "local/test",
        "conversion_metadata": umi_capture.metadata(snapshot, session),
    }
    write_json(source / "meta/info.json", info)
    with recording_lock(source, recording=True):
        pass
    report = convert_umi.convert(source, output)
    assert report["converted"] == 0
    assert (output.with_name(output.name + ".report.json")).exists()

    for idx, (bad_time, match) in enumerate([
        (None, "时间标定"),
        ({"capture_backend": "opencv", "offset_s": -0.02}, "OpenCV"),
        ({"acceptance": "external", "offset_s": -0.007}, "--timestamp-source"),
    ]):
        bad_source = tmp_path / f"raw_bad_{idx}"
        bad_output = tmp_path / f"derived_bad_{idx}"
        snapshot["time"] = bad_time
        bad_info = {
            "format": RAW_SCHEMA, "fps": 30, "repo_id": "local/test",
            "conversion_metadata": umi_capture.metadata(snapshot, session),
        }
        write_json(bad_source / "meta/info.json", bad_info)
        with recording_lock(bad_source, recording=True):
            pass
        with pytest.raises(ValueError, match=match):
            convert_umi.convert(bad_source, bad_output)
        assert not bad_output.exists()
        assert not bad_output.with_suffix(".report.json").exists()


@pytest.mark.parametrize("legacy", [
    {"timestamp_source": "eof", "offset_s": 0},
    {"accepted": False, "timestamp_source": "eof", "offset_s": 0},
    {"accepted": 1, "timestamp_source": "eof", "offset_s": 0},
    {"accepted": True, "offset_s": 0},
    {"accepted": True, "timestamp_source": "unknown", "offset_s": 0},
    {"accepted": True, "timestamp_source": "soe", "offset_s": False},
    {"accepted": True, "timestamp_source": "soe", "offset_s": float("inf")},
    {"accepted": True, "timestamp_source": "soe", "offset_s": 0, "capture_backend": "opencv"},
])
def test_conversion_rejects_invalid_legacy_v4l2(tmp_path, table_setup, legacy):
    """旧原始录制的驱动标定无效时，拒绝转换，不能拿另一套偏移代替。"""
    snapshot, _, session, _ = table_setup
    snapshot["time_v4l2"] = legacy
    info = {"format": RAW_SCHEMA, "fps": 30, "conversion_metadata": umi_capture.metadata(snapshot, session)}
    path = tmp_path / "raw/meta/info.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(info))
    with recording_lock(tmp_path / "raw", recording=True):
        pass
    output = tmp_path / "derived"
    with pytest.raises(ValueError, match="时间标定"):
        convert_umi.convert(tmp_path / "raw", output)
    assert not output.exists()
    assert not (tmp_path / "derived.report.json").exists()
