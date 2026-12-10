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


@pytest.mark.parametrize("encoder,failure,jetson,legacy_source", [
    ("cpu", None, True, None), ("auto", None, False, None), ("gpu", None, False, None),
    ("cpu", "parallel", False, None), ("auto", "parallel", True, None),
    ("cpu", "encode", False, None), ("cpu", "frame_count", False, None),
    ("auto", None, True, None), ("auto", "probe", True, None), ("gpu", "probe", True, None),
    ("auto", "jetson_process", True, None), ("auto", "jetson_short", True, None),
    ("auto", "rejected", True, None),
    ("cpu", None, False, "eof"), ("cpu", None, False, "soe"),
])
def test_disk_bundle_and_offline_conversion(
    tmp_path, table_setup, monkeypatch, capsys, encoder, failure, jetson, legacy_source,
):
    """原始包保留 AVI、源帧号和追踪，转换只纳入完整片段。"""
    from dataclasses import replace
    from types import SimpleNamespace

    import pyarrow.parquet as pq
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import dataset_writer

    from handumi.cameras.v4l2 import MjpegFrame
    from handumi.dataset.umi_raw import RAW_SCHEMA, RawEpisode, load_episodes, recording_lock, write_json
    from handumi.scripts import _record_encoding, _umi_jetson, convert_umi
    from handumi.scripts._umi_offline_encoding import _UmiOfflineEncoder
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
    jpg = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))[1].tobytes()
    finished = RawEpisode(raw, 2, size=(64, 48), task="test")
    for i in range(3):
        timestamp = 1_000_000_000 + 33_333_333 * i
        assert finished.put(MjpegFrame(jpg, timestamp, 20 + i, timestamp),
                            tracks if i == 0 else [])
    finished.seal()
    finished.wait()
    assert finished.error is None
    raw_tracker = pq.read_table(raw / finished.result["files"]["tracker"])
    assert "right_device_controller_pose" in raw_tracker.column_names
    assert "right_tcp_pose" not in raw_tracker.column_names
    broken = RawEpisode(raw, 3, size=(64, 48), task="test")
    assert broken.put(MjpegFrame(jpg, 2_000_000_000, 90, 2_000_000_000), tracks)
    broken.seal("相机停帧")
    broken.wait()
    assert [row["status"] for row in load_episodes(raw)] == ["complete", "abnormal"]

    values = iter([SimpleNamespace(openness=0.2), None, SimpleNamespace(openness=0.8)])
    if failure == "rejected":
        values = iter([None, None, None])
    monkeypatch.setattr(convert_umi, "estimator",
                        lambda snapshot: SimpleNamespace(estimate=lambda image: next(values)))
    monkeypatch.setattr(_record_encoding, "_available_hardware_vcodecs", lambda: [])
    monkeypatch.setattr(_umi_jetson, "_is_jetson_orin", lambda: jetson)
    probes = []
    streams = []

    def probe(self, root, *, transcode_only=False):
        """记录硬件探测并模拟设备不可用。"""
        assert not transcode_only
        probes.append(root)
        if failure == "probe":
            raise RuntimeError("模拟 Jetson 探测失败")

    def frames(self, video, output):
        """用普通软件编码产生单遍视频，模拟硬件输出与故障。"""
        streams.append(video)
        if failure == "jetson_process":
            raise RuntimeError("模拟 Jetson 子进程失败")
        config = RGBEncoderConfig(vcodec="h264", pix_fmt="yuvj420p")
        offline = _UmiOfflineEncoder(fps=30, config=config, threads=4, width=64, height=48)
        offline.set_episode_length(3)
        try:
            offline.start_episode(["wrist"], output.parent)
            for i, bgr in enumerate(convert_umi._bgr_frames(video)):
                offline.feed_frame("wrist", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if failure != "jetson_short" or i < 2:
                    yield bgr
            offline.finish_episode()["wrist"][0].replace(output)
        finally:
            offline.close()

    monkeypatch.setattr(_umi_jetson, "which", lambda name: name)
    monkeypatch.setattr(_umi_jetson._JetsonUmiEncoder, "probe", probe)
    monkeypatch.setattr(_umi_jetson._JetsonUmiEncoder, "frames", frames)
    if failure == "parallel":
        # 两个有效回合之间保留异常清单，复用只读输入验证独立编码及重新编号。
        with recording_lock(raw, recording=True):
            pass
        second = dict(finished.result, episode_index=4)
        write_json(raw / "meta/episodes/000004.json", second)

        def make_detector(snapshot):
            """每段独立维护检测器状态。"""
            readings = iter([SimpleNamespace(openness=0.2), None, SimpleNamespace(openness=0.8)])
            return SimpleNamespace(estimate=lambda image: next(readings))

        monkeypatch.setattr(convert_umi, "estimator", make_detector)
        report = convert_umi.convert(raw, tmp_path / "parallel", encoder=encoder, workers=2)
        assert report["converted"] == 2
        assert [item.get("episode_index") for item in report["episodes"]] == [0, None, 1]
        table = pq.read_table(tmp_path / "parallel/data")
        assert table["episode_index"].to_pylist() == [0, 0, 0, 1, 1, 1]
        assert table["observation.gripper.right.normalized"].to_pylist() == pytest.approx([0.2, 0.5, 0.8] * 2)
        messages = capsys.readouterr().err
        assert "转换完成" in messages and "6/6" in messages and "并行 2，已保存 2/3，跳过 1" in messages
        assert not list(tmp_path.glob(".parallel-*"))
        return

    png_paths = []
    original_write_image = dataset_writer.write_image

    def write_image(image, path, **kwargs):
        """记录同步写入的临时 PNG 路径。"""
        png_paths.append(path)
        original_write_image(image, path, **kwargs)

    monkeypatch.setattr(dataset_writer, "write_image", write_image)
    if encoder == "gpu" and not jetson:
        # 以软件编码模拟选中硬编，只验证数据集写入分支。
        monkeypatch.setattr(convert_umi, "_select_video_encoder",
                            lambda **kwargs: _record_encoding._VideoEncoderSelection("h264", True, 4))
    with recording_lock(raw, recording=True):
        with pytest.raises(ValueError, match="正在使用"):
            convert_umi.convert(raw, tmp_path / "busy", encoder="cpu")
    output = tmp_path / "derived"
    if failure == "probe" and encoder == "gpu":
        with pytest.raises(RuntimeError, match="模拟 Jetson 探测失败"):
            convert_umi.convert(raw, output, encoder=encoder)
        assert not output.exists()
        return
    if failure in {"encode", "frame_count", "jetson_process", "jetson_short"}:
        if failure == "encode":
            original_open = av.open

            def open_video(path, mode="r", *args, **kwargs):
                """模拟创建片段临时 MP4 后发生编码错误。"""
                if mode == "w" and ".derived-" in str(path):
                    Path(path).touch()
                    raise av.error.FFmpegError(5, "模拟 MP4 编码失败")
                return original_open(path, mode, *args, **kwargs)

            monkeypatch.setattr(av, "open", open_video)
            expected_error = "模拟 MP4 编码失败"
        elif failure == "frame_count":
            monkeypatch.setattr(_record_encoding, "_decoded_video_frame_count", lambda path, **kwargs: 2)
            expected_error = "decoded video frame count"
        elif failure == "jetson_process":
            expected_error = "模拟 Jetson 子进程失败"
        else:
            expected_error = "BGR 帧数"
        with pytest.raises((av.error.FFmpegError, RuntimeError), match=expected_error):
            convert_umi.convert(raw, output, encoder=encoder)
        assert not output.exists()
        assert not output.with_suffix(".report.json").exists()
        assert not list(tmp_path.glob(".derived-*"))
        return

    report = convert_umi.convert(raw, output, encoder=encoder)
    assert len(probes) == int(jetson and encoder != "cpu")
    assert len(streams) == int(jetson and encoder != "cpu" and failure != "probe")
    if failure == "rejected":
        assert report["converted"] == 0
        assert report["episodes"][0]["status"] == "skipped"
        assert not output.exists()
        assert not list(tmp_path.glob(".derived-*"))
        return
    assert not png_paths
    assert report["converted"] == 1
    assert report["episodes"][1]["status"] == "skipped"
    table = pq.read_table(next((output / "data").rglob("*.parquet")))
    assert table["observation.gripper.right.normalized"].to_pylist() == pytest.approx([0.2, 0.5, 0.8])
    assert table["observation.gripper.right.interpolated"].to_pylist() == [0, 1, 0]
    assert table["observation.camera.right_wrist.sequence"].to_pylist() == [21, 22, 23]
    offset_ns = round(expected_time["offset_s"] * 1e9)
    assert table["observation.tracking.aligned_time_ns"].to_pylist() == [
        1_000_000_000 + 33_333_333 * i + offset_ns for i in range(3)
    ]
    derived_info = json.loads((output / "meta/info.json").read_text())
    assert (raw / "meta/info.json").read_bytes() == original_info
    if streams:
        with av.open(str(next((output / "videos").rglob("*.mp4")))) as video:
            assert [(f.color_range, f.colorspace) for f in video.decode(video=0)] == [(2, 6)] * 3
    assert derived_info["handumi"]["umi_calibration"]["time"] == expected_time
    assert "time_v4l2" not in derived_info["handumi"]["umi_calibration"]


def test_offline_encoder_matches_png_sampled_stats_and_video(tmp_path):
    """帧数超过最小采样数时，直编码仍沿用离线抽帧统计和逐帧时间。"""
    from fractions import Fraction

    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.compute_stats import compute_episode_stats
    from lerobot.datasets.image_writer import write_image
    from lerobot.datasets.video_utils import encode_video_frames

    from handumi.scripts._umi_offline_encoding import _UmiOfflineEncoder

    config = RGBEncoderConfig(vcodec="h264")
    frame_count = 103
    video_key = "wrist"
    png_root = tmp_path / "png"
    png_root.mkdir()
    encoder = _UmiOfflineEncoder(fps=30, config=config, threads=4, width=64, height=48)
    try:
        encoder.set_episode_length(frame_count)
        encoder.start_episode([video_key], tmp_path)
        png_paths = []
        for index in range(frame_count):
            rgb = np.empty((48, 64, 3), dtype=np.uint8)
            rgb[:] = (index, 2 * index, 255 - index)
            path = png_root / f"frame-{index:06d}.png"
            write_image(rgb, path)
            png_paths.append(str(path))
            encoder.feed_frame(video_key, rgb)
        direct_path, raw_stats = encoder.finish_episode()[video_key]

        legacy_path = tmp_path / "legacy.mp4"
        encode_video_frames(png_root, legacy_path, 30, config, 4)
        legacy_stats = compute_episode_stats({video_key: png_paths}, {video_key: {"dtype": "video"}})
        assert raw_stats["count"].tolist() == [100]
        for name, reference in legacy_stats[video_key].items():
            actual = raw_stats[name]
            if name != "count":
                actual = actual.reshape(3, 1, 1) / 255.0
            np.testing.assert_array_equal(actual, reference)
        with av.open(direct_path) as direct, av.open(legacy_path) as legacy:
            direct_frames = list(direct.decode(video=0))
            legacy_frames = list(legacy.decode(video=0))
            assert len(direct_frames) == len(legacy_frames) == frame_count
            for index, (frame, reference) in enumerate(zip(direct_frames, legacy_frames, strict=True)):
                assert frame.pts * frame.time_base == Fraction(index, 30)
                np.testing.assert_array_equal(
                    frame.to_ndarray(format="yuv420p"), reference.to_ndarray(format="yuv420p"),
                )
    finally:
        encoder.close()


@pytest.mark.parametrize(
    ("failure", "frame_limit"), [(None, None), (None, 1), ("short", None), ("exit", None)],
)
def test_jetson_pipeline_checks_pipe_and_child_exit(tmp_path, monkeypatch, failure, frame_limit):
    """核对裁剪命令和读回像素，拒绝截断帧和非零退出并回收进程。"""
    import subprocess
    import sys

    from handumi.scripts import _umi_jetson

    source = tmp_path / "原视频 ! 名字.avi"
    sampling = cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422 if frame_limit else cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420
    ok, jpeg = cv2.imencode(".jpg", np.zeros((2, 2, 3), np.uint8), [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sampling])
    assert ok
    with _umi_jetson.MjpegAvi(source, width=2, height=2) as avi:
        avi.append(jpeg.tobytes())
    staging = tmp_path / "stage"
    staging.mkdir()
    encoder = _umi_jetson._JetsonUmiEncoder("gst-launch-1.0", 2, 2, tmp_path)
    processes = []
    raw = bytes(range(16))  # 每行 6 字节像素和 2 字节对齐。

    def popen(command, *, pass_fds, cwd, **kwargs):
        """用真实子进程模拟 GStreamer 的管道数据与退出状态。"""
        assert (cwd / "input.avi").resolve() == source
        assert f"fd={pass_fds[0]}" in command
        assert "trak-timescale=15360" in command
        colorimetry = "bt601" if frame_limit else "1:4:5:1"
        assert f"video/x-raw(memory:NVMM),format=NV12,colorimetry={colorimetry}" in command
        if frame_limit is None:
            assert "identity" not in command
        else:
            cut = command.index("identity")
            assert command[cut + 1] == "eos-after=2"
            assert cut < command.index("nvv4l2decoder")
        script = (
            f"import os, sys; os.write({pass_fds[0]}, {raw[:15] if failure == 'short' else raw!r}); "
            f"print('模拟 GStreamer 失败', file=sys.stderr); sys.exit({int(failure == 'exit')})"
        )
        process = subprocess.Popen([sys.executable, "-c", script], pass_fds=pass_fds, cwd=cwd, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(_umi_jetson, "Popen", popen)
    if failure is None:
        image, = encoder.frames(source, staging / "episode.mp4", frame_limit=frame_limit)
        np.testing.assert_array_equal(image, [[[0, 1, 2], [3, 4, 5]], [[8, 9, 10], [11, 12, 13]]])
    else:
        message = "不完整的 BGR 帧" if failure == "short" else "模拟 GStreamer 失败"
        with pytest.raises(RuntimeError, match=message):
            list(encoder.frames(source, staging / "episode.mp4"))
    assert processes[0].poll() is not None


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


@pytest.mark.parametrize("failure", [None, "range", "count"])
def test_jetson_full_range_and_sample_stats(tmp_path, monkeypatch, failure):
    """模拟全范围像素被标为有限范围，验证改标保留原码值和时间轴，拒绝标记或帧数错误。"""
    from fractions import Fraction

    from handumi.scripts import _umi_jetson

    path = tmp_path / "episode.mp4"
    # 直接填入 YUV 平面，模拟 Orin 输出的全范围灰阶和色块，避免 RGB 编码器自动缩放亮度。
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=30, options={"crf": "0", "bf": "0"})
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        stream.codec_context.color_range = 1
        for i, level in enumerate((32, 128, 224)):
            planes = np.full((96, 96), 128, dtype=np.uint8)
            planes[:64] = level
            if i == 1:
                planes[64:80], planes[80:] = 96, 176
            frame = av.VideoFrame.from_ndarray(planes, format="yuv420p")
            frame.pts, frame.time_base = i, Fraction(1, 30)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())

    if failure == "range":
        monkeypatch.setattr(_umi_jetson, "_mark_jpeg_range", lambda path: None)
        with pytest.raises(RuntimeError, match="全范围"):
            _umi_jetson._finalize_jetson_video(path, 96, 64, 3)
        return
    if failure == "count":
        with pytest.raises(RuntimeError, match="帧数"):
            _umi_jetson._finalize_jetson_video(path, 96, 64, 4)
        return

    with av.open(str(path)) as source:
        time_base = source.streams.video[0].time_base
        original = [frame.to_ndarray() for frame in source.decode(video=0)]
    stats = _umi_jetson._finalize_jetson_video(path, 96, 64, 3)
    with av.open(str(path)) as source:
        assert source.streams.video[0].time_base == time_base
        frames = list(source.decode(video=0))
        assert [frame.pts * frame.time_base for frame in frames] == [Fraction(i, 30) for i in range(3)]
        np.testing.assert_array_equal([frame.to_ndarray() for frame in frames], original)
        rgb = np.stack([frame.to_ndarray(format="rgb24") for frame in frames])
    np.testing.assert_allclose(rgb[0], 32, atol=1)
    np.testing.assert_allclose(rgb[2], 224, atol=1)
    assert rgb[1, 0, 0, 0] > rgb[1, 0, 0, 1] > rgb[1, 0, 0, 2]
    np.testing.assert_allclose(np.ravel(stats["mean"]), rgb.mean(axis=(0, 1, 2)), atol=1e-4)


def test_jetson_probe_rejects_rescaled_luma(tmp_path, monkeypatch):
    """模拟驱动先压缩灰阶再被标为全范围，探测应拒绝画面偏灰的硬件管线。"""
    from handumi.scripts import _umi_jetson

    encoder = _umi_jetson._JetsonUmiEncoder("gst-launch-1.0", 96, 64, tmp_path)

    def limited_range(video, output, *, frame_limit, advance):
        """用常规有限范围软件编码模拟驱动已缩放过亮度。"""
        with av.open(str(video)) as source, av.open(str(output), "w") as target:
            stream = target.add_stream("libx264", rate=30, options={"bf": "0"})
            stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
            for index, frame in enumerate(source.decode(video=0)):
                if index >= frame_limit:
                    break
                bgr = frame.to_ndarray(format="bgr24")
                target.mux(stream.encode(av.VideoFrame.from_ndarray(bgr, format="bgr24")))
                advance(1)
            target.mux(stream.encode())

    monkeypatch.setattr(encoder, "transcode", limited_range)
    with pytest.raises(RuntimeError, match="灰阶探测失败"):
        encoder.probe(tmp_path, transcode_only=True)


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

    def prepare(source, episode, meta, max_gap_ms, encoder, output, advance):
        """强制第二个任务先完成，最后一段仅处理一帧就拒收。"""
        index = episode["episode_index"]
        if index == 0:
            assert ready.wait(5)
        for _ in range(episode["length"]):
            advance()
            if index == 3:
                raise ValueError("开度无效")
        output.touch()
        if index == 2:
            ready.set()
        return index

    monkeypatch.setattr(convert_umi, "_prepare_pyav_episode", prepare)
    with tqdm(total=10, unit="帧") as progress:
        results = list(convert_umi._ordered_episodes(
            tmp_path, episodes, {}, 500, None, tmp_path, 2, progress,
        ))
        assert progress.n == 10
    assert [ep for ep, _, _ in results] == episodes
    assert [(data, reason) for _, data, reason in results] == [
        (0, ""), (None, "未录完"), (2, ""), (None, "开度无效"),
    ]
    assert not list(tmp_path.iterdir())
    assert "10/10" in capsys.readouterr().err


def test_parallel_umi_cancel_on_worker_error(tmp_path, monkeypatch):
    """一段编码失败后，另一工作线程在下一帧停止，不能继续启动排队片段。"""
    from concurrent.futures import CancelledError
    from threading import Event
    from time import monotonic

    from tqdm import tqdm

    from handumi.scripts import convert_umi

    ready, cancelled = Event(), Event()
    episodes = [{"status": "complete", "episode_index": i, "length": 3} for i in range(3)]

    def prepare(source, episode, meta, max_gap_ms, encoder, output, advance):
        """等待第二段开始后使首段失败，记录并发任务收到的取消信号。"""
        if episode["episode_index"] == 0:
            assert ready.wait(5)
            raise RuntimeError("模拟硬编失败")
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

    monkeypatch.setattr(convert_umi, "_prepare_pyav_episode", prepare)
    with tqdm(total=9, disable=True) as progress, pytest.raises(RuntimeError, match="模拟硬编失败"):
        list(convert_umi._ordered_episodes(tmp_path, episodes, {}, 500, None, tmp_path, 2, progress))
    assert cancelled.is_set()
    assert not (tmp_path / "episode-000002").exists()
