"""验证原始录制状态、电量、实收帧率和非阻塞预览传输。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from handumi.cameras.v4l2 import MjpegFrame
from handumi.scripts import _mcap_preview, _umi_raw_preview, record_umi_raw
from handumi.scripts._umi_raw_preview import RawPreview, capture_status_markdown
from handumi.tracking.base import ControllerPairSample
from handumi.tracking.battery import TrackerBatteryStatus


@pytest.mark.parametrize("connected,tracked,valid,expected", [
    (True, True, True, "正常（已连接、追踪正常、位姿有效）"),
    (False, False, False, "异常（未连接）"),
    (True, False, True, "异常（未追踪或数据过旧）"),
    (True, True, False, "异常（位姿无效）"),
])
def test_capture_status_reports_tracker_health(tmp_path, connected, tracked, valid, expected):
    """连接、追踪和位姿异常均不能被显示为正常。"""
    text = capture_status_markdown(
        phase=1, tracked=tracked, connected=connected, pose_valid=valid,
        battery=TrackerBatteryStatus(percent=80), saved_episodes=7, capture_fps=29.85,
        output_dir=tmp_path, repo_id="local/umi", task="pick and place", low_battery_percent=15,
    )
    assert f"Vive Tracker 状态：{expected}" in text
    assert "电量：80%" in text
    assert "已保存 episode：7 条" in text
    assert "相机采样帧率：29.85 FPS" in text
    assert "output-dir：" + str(tmp_path).replace("_", r"\_") in text
    assert "repo-id：local/umi" in text
    assert "task：pick and place" in text
    assert text.startswith("# 录制中")
    assert all(line.startswith("# ") for line in text.splitlines() if line)


@pytest.mark.parametrize("battery,expected", [
    (TrackerBatteryStatus(), "未知（等待上报）"),
    (TrackerBatteryStatus(percent=8), "低电量报警"),
    (TrackerBatteryStatus(percent=8, charging=True), "8%（充电中）"),
])
def test_capture_status_unknown_battery_and_saving(tmp_path, battery, expected):
    """未知和低电量复用统一提示，保存阶段不误报为待录制。"""
    text = capture_status_markdown(
        phase=2, tracked=False, connected=False, pose_valid=False,
        battery=battery, saved_episodes=0, capture_fps=None,
        output_dir=tmp_path / "[session]", repo_id="local/umi", task="# task\n*test*",
        low_battery_percent=15,
    )
    assert text.startswith("# 保存中")
    assert expected in text
    assert "相机采样帧率：等待采样" in text
    assert r"\[session\]" in text
    assert r"task：\# task \*test\*" in text


def test_preview_transfers_status_and_counts_all_camera_frames(tmp_path, monkeypatch):
    """子进程收到同槽状态；30 FPS 的实收统计不受 10 Hz 预览节流影响。"""
    preview = RawPreview(64, output_dir=tmp_path, repo_id="local/umi", task="test")
    preview._process = Mock()
    sample = replace(
        ControllerPairSample.empty("vive"), connected=True, right_tracked=True,
        right_pose_valid=True,
    )
    tracker = SimpleNamespace(
        latest=lambda: sample, battery=lambda: TrackerBatteryStatus(percent=65, charging=True),
    )
    for i in range(31):
        stamp = 1_000_000_000 + round(i * 1e9 / 30)
        preview.put(MjpegFrame(b"jpeg", stamp, i, stamp), tracker, True, saved_episodes=4)
    # 预览跳帧后仍应统计成相机的 30 FPS。
    assert preview._fields[-1] == 30_000
    viewer = Mock()
    monkeypatch.setattr(_mcap_preview, "start_mcap_viewer", lambda *a, **kw: viewer)
    monkeypatch.setattr(_umi_raw_preview.signal, "signal", lambda *a: None)
    stop = Mock()
    stop.wait.side_effect = [False, True]
    _umi_raw_preview._preview_worker(
        preview._jpeg, preview._fields, preview._pose, preview._lock, stop, None,
        tmp_path, "local/umi", "test", 15,
    )
    kwargs = viewer.log_frame.call_args.kwargs
    assert kwargs["jpeg_bytes"] == b"jpeg"
    assert "电量：65%（充电中）" in kwargs["status_markdown"]
    assert "Vive Tracker 状态：正常" in kwargs["status_markdown"]
    assert "已保存 episode：4 条" in kwargs["status_markdown"]
    assert "30.00 FPS" in kwargs["status_markdown"]
    viewer.disconnect.assert_called_once()
    # 间断超过一秒后，首帧恢复为等待采样，下一帧反映实际降至 15 FPS。
    for i in range(2):
        stamp = 3_100_000_000 + i * 66_666_667
        preview.put(MjpegFrame(b"jpeg", stamp, 40 + i, stamp), tracker, False, saved_episodes=4)
        if i == 0:
            assert preview._fields[-1] == -1
    stamp = 3_233_333_334
    preview.put(MjpegFrame(b"jpeg", stamp, 42, stamp), tracker, False, saved_episodes=4)
    assert preview._fields[-1] == 15_000


def test_preview_ignores_duplicate_and_regressing_timestamps(tmp_path):
    """重复或倒退时间戳应被直接跳过，不触发除零也不污染帧率窗口。"""
    preview = RawPreview(64, output_dir=tmp_path, repo_id="local/umi", task="test")
    preview._process = Mock()
    sample = replace(
        ControllerPairSample.empty("vive"), connected=True, right_tracked=True,
        right_pose_valid=True,
    )
    tracker = SimpleNamespace(latest=lambda: sample, battery=lambda: None)

    assert preview.put(MjpegFrame(b"jpeg", 1_000_000_000, 0, 1_000_000_000), tracker, False, saved_episodes=0)
    assert preview._fields[-1] == -1
    assert not preview.put(MjpegFrame(b"jpeg", 1_000_000_000, 1, 1_000_000_000), tracker, False, saved_episodes=0)
    assert not preview.put(MjpegFrame(b"jpeg", 900_000_000, 2, 900_000_000), tracker, False, saved_episodes=0)
    # 100 ms 后到达正常帧，若重复或倒退帧被误计入窗口则不会是 10.00 FPS。
    assert preview.put(MjpegFrame(b"jpeg", 1_100_000_000, 3, 1_100_000_000), tracker, False, saved_episodes=0)
    assert preview._fields[-1] == 10_000


@pytest.mark.parametrize("result_status,expected_count", [("complete", 3), ("abnormal", 2)])
@pytest.mark.parametrize("control_key", [" ", "\r", "\n"], ids=["space", "enter-cr", "enter-lf"])
def test_record_loop_counts_only_successfully_saved_episodes(
    tmp_path, monkeypatch, result_status, expected_count, control_key,
):
    """各录制按键均正确计数，保存期间和完成当轮的按键不会再次启动录制。"""
    from threading import Event

    monkeypatch.setattr(record_umi_raw, "load_episodes", lambda root: [
        {"episode_index": 0, "status": "complete"},
        {"episode_index": 1, "status": "abnormal"},
        {"episode_index": 2, "status": "complete"},
    ])
    times = iter(range(1_000_000_000, 3_000_000_000, 100_000_000))
    monkeypatch.setattr(record_umi_raw.time, "monotonic_ns", lambda: next(times))
    episode = SimpleNamespace(
        done=Event(), accepting=True, error=None, result=None, put=lambda *a: True, wait=lambda: None,
    )

    def seal(*args, **kwargs):
        """同步模拟原始写入收尾，让下一轮看到已完成结果。"""
        episode.accepting = False
        episode.result = {"status": result_status, "length": 1, "capture_fps": 30, "reason": ""}
        episode.done.set()

    episode.seal = seal
    create_episode = Mock(return_value=episode)
    monkeypatch.setattr(record_umi_raw, "RawEpisode", create_episode)
    sample = replace(ControllerPairSample.empty("vive"), right_tracked=True)
    tracker = SimpleNamespace(
        error=None, latest=lambda: sample, battery=lambda: None, events_since=lambda stamp: [],
    )
    frames = iter(MjpegFrame(b"jpeg", i * 33_333_333, i, i * 33_333_333) for i in range(10))
    camera = SimpleNamespace(width=64, height=48, read=lambda: next(frames))
    keys = iter([control_key, control_key, control_key, control_key, "", "\x1b"])
    preview = Mock()
    record_umi_raw._record_loop(
        tmp_path, SimpleNamespace(num_episodes=0, task="test"), camera, tracker, 0,
        lambda: next(keys), preview, 15,
    )
    calls = preview.put.call_args_list
    assert calls[0].args[2] is True
    assert calls[0].kwargs == {"saved_episodes": 2, "saving": False}
    assert calls[1].kwargs == {"saved_episodes": 2, "saving": True}
    assert calls[2].kwargs == {"saved_episodes": 2, "saving": True}
    assert calls[-1].args[2] is False
    assert calls[-1].kwargs == {"saved_episodes": expected_count, "saving": False}
    create_episode.assert_called_once()
