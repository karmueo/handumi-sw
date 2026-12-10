"""覆盖原始录制与离线插值的边界。"""

import io
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pytest


def test_mjpeg_mux_retains_native_bytes_and_nominal_cadence():
    from handumi.dataset.umi_raw import MjpegAvi

    packets = []
    for value in (65, 100, 185):
        ok, jpeg = cv2.imencode(".jpg", np.full((64, 96, 3), value, np.uint8))
        assert ok
        packets.append(jpeg.tobytes())

    output = io.BytesIO()
    with MjpegAvi(output, width=96, height=64) as video:
        for jpeg in packets:
            video.append(jpeg)

    output.seek(0)
    with av.open(output) as container:
        stream = container.streams.video[0]
        assert stream.average_rate == 30
        assert [bytes(packet) for packet in container.demux(stream) if packet.size] == packets


def test_interpolation_uses_capture_time_and_inclusive_gap_limit():
    from handumi.scripts.convert_umi import interpolate_openings

    times = [1_000_000_000, 1_100_000_000, 1_200_000_000, 1_500_000_000]
    openings, filled = interpolate_openings(times, [0.1, None, None, 0.9], 500)
    assert openings == pytest.approx([0.1, 0.26, 0.42, 0.9])
    assert filled == [False, True, True, False]

    with pytest.raises(ValueError, match="1.*2"):
        interpolate_openings(times, [0.1, None, None, 0.9], 499)
    with pytest.raises(ValueError, match="0"):
        interpolate_openings(times[:2], [None, 0.9], 500)
    with pytest.raises(ValueError, match="1"):
        interpolate_openings(times[:2], [0.1, None], 500)


@pytest.mark.parametrize(("failure", "legacy_source"), [
    (None, None), (None, "eof"), (None, "soe"),
    ("write", None), ("corrupt", None), ("short", None), ("rejected", None),
])
def test_disk_bundle_and_offline_conversion(tmp_path, table_setup, monkeypatch, failure, legacy_source):
    """核对原始帧字节、时间对齐、回合重编号以及读取和暂存错误。"""
    from dataclasses import replace
    from types import SimpleNamespace

    import pyarrow.parquet as pq

    from handumi.cameras.v4l2 import MjpegFrame
    from handumi.dataset.jpeg import RIGHT_WRIST, read_episode_jpegs
    from handumi.dataset.umi_raw import MjpegAvi, RAW_SCHEMA, RawEpisode, load_episodes, recording_lock, write_json
    from handumi.scripts import convert_umi
    from handumi.scripts.umi_capture import metadata
    from handumi.tracking.base import ControllerPairSample

    snapshot, _, session, _ = table_setup
    expected_time = {"offset_s": -0.007, "timestamp_source": legacy_source or "eof"}
    if legacy_source:
        # 旧录制可同时保存 OpenCV 偏移，但相机帧始终使用 time_v4l2。
        snapshot["time"] = None if legacy_source == "eof" else {"accepted": True, "offset_s": 0.25}
        snapshot["time_v4l2"] = {**expected_time, "accepted": True}
        expected_time["capture_backend"] = "v4l2"
    else:
        snapshot["time"] = expected_time
    raw = tmp_path / "raw"
    write_json(raw / "meta/info.json", {"format": RAW_SCHEMA, "fps": 30, "repo_id": "local/test",
                                       "conversion_metadata": metadata(snapshot, session)})
    original_info = (raw / "meta/info.json").read_bytes()
    base = replace(ControllerPairSample.empty("vive"), right_tracked=True, clock_synced=True,
                   connected=True, streaming=True, right_pose_valid=True, right_device_tracked=True)
    tracks = [replace(base, pc_monotonic_ns=stamp, sequence=i + 1)
              for i, stamp in enumerate(range(990_000_000, 1_101_000_000, 10_000_000))]
    jpegs = [cv2.imencode(".jpg", np.full((48, 64, 3), (value, 30, 100), np.uint8))[1].tobytes()
             for value in (16, 59, 128)]
    finished = RawEpisode(raw, 2, size=(64, 48), task="test")
    for i, jpeg in enumerate(jpegs):
        timestamp = 1_000_000_000 + 33_333_333 * i
        assert finished.put(MjpegFrame(jpeg, timestamp, 20 + i, timestamp),
                            tracks if i == 0 else [])
    finished.seal()
    finished.wait()
    assert finished.error is None
    raw_tracker = pq.read_table(raw / finished.result["files"]["tracker"])
    assert "right_device_controller_pose" in raw_tracker.column_names
    assert "right_tcp_pose" not in raw_tracker.column_names
    broken = RawEpisode(raw, 3, size=(64, 48), task="test")
    assert broken.put(MjpegFrame(jpegs[0], 2_000_000_000, 90, 2_000_000_000), tracks)
    broken.seal("相机停帧")
    broken.wait()
    assert [row["status"] for row in load_episodes(raw)] == ["complete", "abnormal"]

    def make_detector(snapshot):
        """为每个回合创建独立的开度观测序列。"""
        values = [None] * 3 if failure == "rejected" else [SimpleNamespace(openness=0.2), None, SimpleNamespace(openness=0.8)]
        readings = iter(values)
        return SimpleNamespace(estimate=lambda image: next(readings))

    monkeypatch.setattr(convert_umi, "estimator", make_detector)
    output = tmp_path / "derived"
    with recording_lock(raw, recording=True):
        with pytest.raises(ValueError, match="正在使用"):
            convert_umi.convert(raw, tmp_path / "busy")
    if failure in {"corrupt", "short"}:
        packets = jpegs[:2] if failure == "short" else [jpegs[0], jpegs[1][:-2], jpegs[2]]
        with MjpegAvi(raw / finished.result["files"]["video"], width=64, height=48) as avi:
            for packet in packets:
                avi.append(packet)
    if failure == "write":
        original_write = Path.write_bytes

        def write_bytes(path, data):
            """模拟 JPEG 暂存磁盘写入失败。"""
            if path.suffix == ".jpg":
                raise OSError("模拟磁盘写满")
            return original_write(path, data)

        monkeypatch.setattr(Path, "write_bytes", write_bytes)
        with pytest.raises(RuntimeError, match="暂存 JPEG 失败"):
            convert_umi.convert(raw, output)
        assert not output.exists()
        assert not output.with_suffix(".report.json").exists()
        assert not list(tmp_path.glob(".derived-*"))
        return

    if failure is None:
        # 前后两个有效回合图像顺序不同，验证跳过异常回合时各自的帧序。
        second = dict(finished.result, episode_index=4, files={**finished.result["files"], "video": "second.avi"})
        with MjpegAvi(raw / "second.avi", width=64, height=48) as avi:
            for jpeg in reversed(jpegs):
                avi.append(jpeg)
        write_json(raw / "meta/episodes/000004.json", second)

    report = convert_umi.convert(raw, output, workers=2)
    assert not list(tmp_path.glob(".derived-*"))
    assert (raw / "meta/info.json").read_bytes() == original_info
    if failure:
        assert report["converted"] == 0
        assert not output.exists()
        expected = {"corrupt": "JPEG 帧不完整", "short": "帧数与相机表不符", "rejected": "无有效开度"}
        assert expected[failure] in report["episodes"][0]["reason"]
        return

    assert report["converted"] == 2
    assert [item.get("episode_index") for item in report["episodes"]] == [0, None, 1]
    assert report["episodes"][1]["status"] == "skipped"
    table = pq.read_table(sorted((output / "data").rglob("*.parquet")))
    assert table["episode_index"].to_pylist() == [0] * 3 + [1] * 3
    assert table["observation.gripper.right.normalized"].to_pylist() == pytest.approx([0.2, 0.5, 0.8] * 2)
    assert table["observation.gripper.right.interpolated"].to_pylist() == [0, 1, 0] * 2
    assert table["observation.camera.right_wrist.sequence"].to_pylist() == [21, 22, 23] * 2
    offset_ns = round(expected_time["offset_s"] * 1e9)
    assert table["observation.tracking.aligned_time_ns"].to_pylist() == [
        1_000_000_000 + 33_333_333 * i + offset_ns for i in range(3)
    ] * 2
    assert read_episode_jpegs(output, 0) == jpegs
    assert read_episode_jpegs(output, 1) == list(reversed(jpegs))
    derived_info = json.loads((output / "meta/info.json").read_text())
    assert derived_info["features"][RIGHT_WRIST]["dtype"] == "image"
    assert not (output / "videos").exists()
    assert derived_info["handumi"]["umi_calibration"]["time"] == expected_time
    assert "time_v4l2" not in derived_info["handumi"]["umi_calibration"]


def test_preview_contention_cannot_wait_on_viewer(tmp_path):
    """预览占住邮箱锁时，采集端立即跳过预览帧。"""
    from unittest.mock import Mock

    from handumi.cameras.v4l2 import MjpegFrame
    from handumi.scripts._umi_raw_preview import RawPreview

    preview = RawPreview(64, output_dir=tmp_path, repo_id="local/test", task="test")
    preview._process = Mock()
    with preview._lock:
        assert not preview.put(MjpegFrame(b"jpeg", 100, 0, 100), Mock(), True, saved_episodes=0)
    assert preview.dropped == 1


def test_driver_frame_discontinuities():
    """正常回绕应接受，驱动缺帧和 USB 停顿均能识别。"""
    from handumi.cameras.v4l2 import MjpegFrame
    from handumi.dataset.umi_raw import frame_discontinuity

    before = MjpegFrame(b"x", 100_000_000, (1 << 32) - 1, 100_000_000)
    assert not frame_discontinuity(before, MjpegFrame(b"x", 133_333_333, 0, 0))
    assert "帧号" in frame_discontinuity(before, MjpegFrame(b"x", 133_333_333, 3, 0))
    assert "时间戳" in frame_discontinuity(before, MjpegFrame(b"x", 200_000_000, 0, 0))


def test_vive_record_cli_preflight_preserves_existing_lerobot(tmp_path, table_setup, monkeypatch):
    """有时间标定即可预演，并保护已有 LeRobot 目录。"""
    from unittest.mock import Mock

    import yaml

    from handumi.scripts import cli, record_umi_raw

    calibration = tmp_path / "umi.yaml"
    snapshot, _, session, _ = table_setup
    snapshot["time"] = {"offset_s": 0.02, "timestamp_source": "eof"}
    calibration.write_text(yaml.safe_dump(snapshot))
    monkeypatch.setattr(record_umi_raw, "resolve_umi_table_source", lambda *a, **k: (session, None))
    camera = Mock(side_effect=AssertionError("预演打开了相机"))
    monkeypatch.setattr(record_umi_raw, "V4L2MjpegCamera", camera)
    out = tmp_path / "out"
    command = ["record", "--device", "vive", "--calibration", str(calibration),
               "--output-dir", str(out), "--dry-run"]
    cli.main(command)
    assert not out.exists()
    old = out / "meta/info.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"codebase_version":"v3.0"}')
    with pytest.raises(SystemExit) as error:
        cli.main(command)
    assert error.value.code == 2
    assert old.read_text() == '{"codebase_version":"v3.0"}'
    snapshot["time"] = None
    calibration.write_text(yaml.safe_dump(snapshot))
    with pytest.raises(SystemExit) as error:
        cli.main([*command[:-2], str(tmp_path / "invalid"), "--dry-run"])
    assert error.value.code == 2
    camera.assert_not_called()


@pytest.mark.parametrize(("gripper_config", "message"), [
    ({"min_marker_dist_mm": 130}, "closed_distance_mm"),
    ({"dictionary_name": "UNKNOWN_DICTIONARY"}, "未知 ArUco 字典"),
])
def test_vive_record_rejects_invalid_gripper_before_opening_camera(
    tmp_path, table_setup, monkeypatch, capsys, gripper_config, message,
):
    """预演拒绝无法用于离线检测的夹爪参数，并在打开相机前退出。"""
    import yaml

    from handumi.calibration.vive_frame import save_desk_frame
    from handumi.scripts import cli, record_umi_raw

    snapshot, *_ = table_setup
    snapshot["time"] = {"offset_s": 0, "timestamp_source": "eof"}
    snapshot["gripper"].update(gripper_config)
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text(yaml.safe_dump(snapshot))
    desk_frame = tmp_path / "desk.frame"
    save_desk_frame(desk_frame, (0, 0, 0), (1, 0, 0, 0))
    output = tmp_path / "raw"
    monkeypatch.setattr(
        record_umi_raw, "V4L2MjpegCamera",
        lambda *args: pytest.fail("预演打开了相机"),
    )

    with pytest.raises(SystemExit) as error:
        cli.main([
            "record", "--device", "vive", "--calibration", str(calibration),
            "--survive-frame", str(desk_frame), "--output-dir", str(output), "--dry-run",
        ])

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("control_key", [" ", "\r", "\n"], ids=["space", "enter-cr", "enter-lf"])
def test_record_loop_saves_same_packets_when_preview_is_blocked(tmp_path, blocked, control_key):
    """空格或回车均可开始、保存，阻塞预览时录制片段仍完整。"""
    import time
    from contextlib import nullcontext
    from dataclasses import replace
    from types import SimpleNamespace
    from unittest.mock import Mock

    from handumi.cameras.v4l2 import MjpegFrame
    from handumi.dataset.umi_raw import load_episodes
    from handumi.scripts._umi_raw_preview import RawPreview
    from handumi.scripts.record_umi_raw import _record_loop
    from handumi.tracking.base import ControllerPairSample

    jpeg = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))[1].tobytes()
    start = time.monotonic_ns()
    sequence = 0

    def next_frame():
        """以连续驱动帧号模拟 30 FPS，给写盘线程运行时间。"""
        nonlocal sequence
        time.sleep(0.004)
        sequence += 1
        assert sequence <= 200, "录制循环未退出"
        stamp = start + sequence * 33_333_333
        return MjpegFrame(jpeg, stamp, sequence, time.monotonic_ns())

    sample = replace(ControllerPairSample.empty("vive"), right_tracked=True,
                     pc_monotonic_ns=start, sequence=1)
    tracker = SimpleNamespace(error=None, latest=lambda: sample, battery=lambda: None,
                              events_since=lambda after: [sample] if after < start else [])
    camera = SimpleNamespace(width=64, height=48, read=next_frame)
    keys = iter((control_key, "", "", "", "", control_key))
    preview = RawPreview(len(jpeg), output_dir=tmp_path, repo_id="local/test", task="test")
    preview._process = Mock()
    with preview._lock if blocked else nullcontext():
        _record_loop(tmp_path, SimpleNamespace(num_episodes=1, task="test"), camera,
                     tracker, 0, lambda: next(keys, ""),
                     preview, 0)
    episode, = load_episodes(tmp_path)
    assert episode["status"] == "complete"
    assert episode["length"] == 5
    with av.open(str(tmp_path / episode["files"]["video"])) as video:
        assert [bytes(packet) for packet in video.demux(video=0) if packet.size] == [jpeg] * 5


def test_full_record_queue_keeps_written_prefix(tmp_path, monkeypatch):
    """慢盘压满有界队列时，片段可提交为带异常原因的原始前缀。"""
    from threading import Event

    from handumi.cameras.v4l2 import MjpegFrame
    from handumi.dataset.umi_raw import MjpegAvi, RawEpisode, load_episodes

    jpeg = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))[1].tobytes()
    entered, unblock = Event(), Event()
    append = MjpegAvi.append

    def slow_append(video, packet):
        """暂停第一次写盘，让相机队列达到上限。"""
        if not entered.is_set():
            entered.set()
            assert unblock.wait(5)
        append(video, packet)

    monkeypatch.setattr(MjpegAvi, "append", slow_append)
    episode = RawEpisode(tmp_path, 0, size=(64, 48), task="test")
    frame = MjpegFrame(jpeg, 100_000_000, 1, 100_000_000)
    try:
        assert episode.put(frame, [])
        assert entered.wait(5)
        for _ in range(30):
            assert episode.put(frame, [])
        assert not episode.put(frame, [])
        episode.seal("原始写盘队列已满")
    finally:
        episode.seal("测试结束")
        unblock.set()
        episode.wait()
    row, = load_episodes(tmp_path)
    assert row["status"] == "abnormal"
    assert row["reason"] == "原始写盘队列已满"
    assert row["length"] == 31


def test_resume_rejects_missing_or_invalid_time_calibration(tmp_path, table_setup):
    """旧原始目录缺少有效时间标定时禁止续录，并保留清单。"""
    from copy import deepcopy

    from handumi.dataset.umi_raw import FPS, RAW_SCHEMA, write_json
    from handumi.scripts.record_umi_raw import _check_destination
    from handumi.scripts.umi_capture import metadata

    snapshot, _, session, _ = table_setup
    snapshot["time"] = {"offset_s": -0.123, "timestamp_source": "soe"}
    info = {"format": RAW_SCHEMA, "fps": FPS, "conversion_metadata": metadata(snapshot, session)}
    old_info = deepcopy(info)
    old_snapshot = old_info["conversion_metadata"]["umi_calibration"]
    old_snapshot["time"] = None
    path = tmp_path / "meta/info.json"
    write_json(path, old_info)

    with pytest.raises(ValueError, match="时间标定"):
        _check_destination(tmp_path, True, info)
    assert json.loads(path.read_text()) == old_info

    bad_source_info = deepcopy(info)
    bad_source_info["conversion_metadata"]["umi_calibration"]["time"]["timestamp_source"] = "invalid"
    write_json(path, bad_source_info)
    with pytest.raises(ValueError, match="timestamp_source"):
        _check_destination(tmp_path, True, info)
    assert json.loads(path.read_text()) == bad_source_info

    for bad_time, match in [
        ({"capture_backend": "opencv", "offset_s": -0.123}, "OpenCV"),
        ({"acceptance": "external", "offset_s": -0.123}, "--timestamp-source"),
    ]:
        non_v4l2_info = deepcopy(info)
        non_v4l2_info["conversion_metadata"]["umi_calibration"]["time"] = bad_time
        write_json(path, non_v4l2_info)
        with pytest.raises(ValueError, match=match):
            _check_destination(tmp_path, True, info)
        assert json.loads(path.read_text()) == non_v4l2_info


@pytest.mark.parametrize("workers", ["0", "-1"])
def test_convert_umi_invalid_worker_count(tmp_path, capsys, workers):
    """非正并行数在读取录制前报告参数错误。"""
    from handumi.scripts import convert_umi

    with pytest.raises(SystemExit) as error:
        convert_umi.main([str(tmp_path), "--output", str(tmp_path / "out"), "--workers", workers])
    assert error.value.code == 1
    assert "--workers 必须是正整数" in capsys.readouterr().err


def test_parallel_umi_order_progress_and_skips(tmp_path, monkeypatch, capsys):
    """模拟后段先完成、异常录制和中途拒收，检查顺序、总进度及暂存目录回收。"""
    from threading import Event

    from tqdm import tqdm

    from handumi.scripts import convert_umi

    ready = Event()
    episodes = [
        {"episode_index": 0, "status": "complete", "length": 3},
        {"episode_index": 1, "status": "abnormal", "reason": "未录完"},
        {"episode_index": 2, "status": "complete", "length": 4},
        {"episode_index": 3, "status": "complete", "length": 3},
    ]

    def prepare(source, episode, meta, max_gap_ms, staging, advance):
        """强制第二个任务先完成，最后一段仅处理一帧就拒收。"""
        index = episode["episode_index"]
        if index == 0:
            assert ready.wait(5)
        for _ in range(episode["length"]):
            advance()
            if index == 3:
                raise ValueError("开度无效")
        (staging / "frame.jpg").touch()
        if index == 2:
            ready.set()
        return index

    monkeypatch.setattr(convert_umi, "_prepare_episode", prepare)
    with tqdm(total=10, unit="帧") as progress:
        results = list(convert_umi._ordered_episodes(
            tmp_path, episodes, {}, 500, tmp_path, 2, progress,
        ))
        assert progress.n == 10
    assert [ep for ep, _, _ in results] == episodes
    assert [(data, reason) for _, data, reason in results] == [
        (0, ""), (None, "未录完"), (2, ""), (None, "开度无效"),
    ]
    assert not list(tmp_path.iterdir())
    assert "10/10" in capsys.readouterr().err


def test_parallel_umi_cancel_on_worker_error(tmp_path, monkeypatch):
    """一段暂存失败后，另一工作线程在下一帧停止，不能继续启动排队片段。"""
    from concurrent.futures import CancelledError
    from threading import Event
    from time import monotonic

    from tqdm import tqdm

    from handumi.scripts import convert_umi

    ready, cancelled = Event(), Event()
    episodes = [{"status": "complete", "episode_index": i, "length": 3} for i in range(3)]

    def prepare(source, episode, meta, max_gap_ms, staging, advance):
        """等待第二段开始后使首段失败，记录并发任务收到的取消信号。"""
        if episode["episode_index"] == 0:
            assert ready.wait(5)
            raise RuntimeError("模拟暂存失败")
        assert episode["episode_index"] == 1
        ready.set()
        deadline = monotonic() + 5
        try:
            while monotonic() < deadline:
                advance()
                cancelled.wait(0.01)
        except CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(convert_umi, "_prepare_episode", prepare)
    with tqdm(total=9, disable=True) as progress, pytest.raises(RuntimeError, match="模拟暂存失败"):
        list(convert_umi._ordered_episodes(tmp_path, episodes, {}, 500, tmp_path, 2, progress))
    assert cancelled.is_set()
    assert not (tmp_path / "episode-000002").exists()
