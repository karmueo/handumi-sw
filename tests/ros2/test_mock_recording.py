"""在隔离的 ROS 域内用模拟数据验证录制终端和 LeRobot 的完整链路。"""

import contextlib
import errno
import os
import pty
import re
import select
import signal
import subprocess
import sys
import termios
import time
from collections.abc import Iterator
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock, patch

import numpy as np
import pytest
import yaml


def _wait_for_text(fd: int, process: subprocess.Popen, expected: str, *, complete_panel: bool = False) -> bytes:
    """读取至指定文本，整屏断言还需等到该文本之后的面板末行，避免 PTY 分批返回。"""
    deadline = time.monotonic() + 45
    output = bytearray()
    marker = expected.encode()
    while time.monotonic() < deadline:
        if select.select([fd], [], [], 0.2)[0]:
            try:
                chunk = os.read(fd, 16384)
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
                break
            if not chunk:
                break
            output.extend(chunk)
            start = output.find(marker)
            if start < 0:
                continue
            if not complete_panel or output.find("[Ctrl+C] 脱开并退出".encode(), start + len(marker)) >= 0:
                return bytes(output)
        if process.poll() is not None:
            break
    pytest.fail(f"未收到 {expected!r}，进程输出：\n{output.decode(errors='replace')}")


def test_wait_for_split_panel() -> None:
    """上一帧的结束提示不能提前结束读取，当前帧的提示本身也可能跨两次读取。"""
    end = "[Ctrl+C] 脱开并退出".encode()
    marker = "UMI 相机 画面超时"
    chunks = [end + b"\x1b[J" + marker.encode(), "[H] 回位并张爪".encode() + end[:-1], end[-1:]]
    process = Mock(spec=subprocess.Popen)
    process.poll.return_value = None
    with patch.object(select, "select", return_value=([1], [], [])), patch.object(os, "read", side_effect=chunks):
        assert _wait_for_text(1, process, marker, complete_panel=True) == b"".join(chunks)


def _stop(process: subprocess.Popen) -> None:
    """优先正常终止本测试的子进程组，并处理启动失败。"""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


@pytest.mark.skipif(
    os.environ.get("HANDUMI_ROS_INTEGRATION") != "1",
    reason="需要已加载的 ROS 录制包",
)
def test_record_defaults(tmp_path: Path) -> None:
    """检查启动时的默认值、写入进程实际锁定的目录及续录缺少路径的错误。"""
    env = {
        **os.environ,
        "HANDUMI_PYTHON": sys.executable,
        "ROS_DOMAIN_ID": str(120 + os.getpid() % 80),
        "ROS_LOCALHOST_ONLY": "1",
        "ROS_LOG_DIR": str(tmp_path / "ros-log"),
        "HF_HUB_OFFLINE": "1",
    }
    env.pop("ROS_DISCOVERY_SERVER", None)
    command = ["ros2", "run", "umi_record", "record"]
    before = time.strftime("%Y%m%d%H%M%S")
    with subprocess.Popen(
        [*command, "--no-preview"], cwd=tmp_path, env=env, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    ) as record:
        try:
            assert record.stdout is not None and record.stdin is not None
            banner = _wait_for_text(record.stdout.fileno(), record, "【就绪】已保存 0 个回合")
            assert b"\x1b[" not in banner and banner.count("【按键】".encode()) == 1
            assert b"crystal/umi" in banner and b"pick and place" in banner
            match = re.search(rb"outputs/umi_teleop_record_(\d{14})\r?\n", banner)
            assert match and before <= match[1].decode() <= time.strftime("%Y%m%d%H%M%S")
            assert (tmp_path / "outputs" / f".umi_teleop_record_{match[1].decode()}.lock").exists()
            record.stdin.write(b"\x1b")
            record.stdin.flush()
            assert record.wait(timeout=15) == 0
        finally:
            _stop(record)
    result = subprocess.run(
        [*command, "--resume"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode != 0
    assert "续录时请用 --output-dir" in result.stderr


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要已加载的 ROS 录制包")
@pytest.mark.parametrize(("args", "matches"), [
    ([], True),
    (["--repo-id", "local/demo"], True),
    (["--task", "拿起 杯子"], True),
    (["--repo-id", "crystal/umi"], False),
    (["--task", "pick and place"], False),
])
def test_record_resume_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], matches: bool,
) -> None:
    """续录只继承省略的参数，即使显式填写新建默认值也必须校验。"""
    import cv2

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "ros2/src/umi_record/scripts"))
    from record_dataset import RecordDataset

    root = tmp_path / "raw"
    with RecordDataset(root, "local/demo", "拿起 杯子") as dataset:
        episode = dataset.episode()
        ok, jpeg = cv2.imencode(".jpg", np.zeros((64, 96, 3), dtype=np.uint8))
        assert ok
        for index in range(4):
            episode.add(1 + index * 33_333_333, [0.0] * 8, [0.0] * 8, jpeg.tobytes())
        episode.finish()

    env = {**os.environ, "HANDUMI_PYTHON": sys.executable, "ROS_LOG_DIR": str(tmp_path / "ros-log"),
           "ROS_LOCALHOST_ONLY": "1", "ROS_DOMAIN_ID": str(120 + os.getpid() % 80)}
    env.pop("ROS_DISCOVERY_SERVER", None)
    with subprocess.Popen(
        ["ros2", "run", "umi_record", "record", "--resume", "--output-dir", str(root), "--no-preview", *args],
        cwd=tmp_path, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as record:
        try:
            assert record.stdout is not None and record.stdin is not None
            if not matches:
                _wait_for_text(record.stdout.fileno(), record, "repo-id 或 task 不匹配")
                assert record.wait(timeout=15) != 0
                return
            banner = _wait_for_text(record.stdout.fileno(), record, "【就绪】已保存 1 个回合")
            assert "local/demo  ·  拿起 杯子".encode() in banner
            record.stdin.write(b"\x1b")
            record.stdin.flush()
            assert record.wait(timeout=15) == 0
        finally:
            _stop(record)


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要已加载的 ROS 录制包")
@pytest.mark.parametrize(("content", "reason"), [
    (None, "无法读取续录元数据"),
    ("{", "续录元数据格式错误"),
    ('{"task":"pick"}', "缺少有效的 repo_id"),
    ('{"repo_id":"local/demo","task":42}', "缺少有效的 task"),
])
def test_record_resume_invalid_metadata(tmp_path: Path, content: str | None, reason: str) -> None:
    """缺失或损坏的元数据应在启动写盘进程前报错并指出清单路径。"""
    info = tmp_path / "meta/info.json"
    if content is not None:
        info.parent.mkdir()
        info.write_text(content)
    result = subprocess.run(
        ["ros2", "run", "umi_record", "record", "--resume", "--output-dir", str(tmp_path)],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode != 0
    assert reason in result.stderr and str(info) in result.stderr


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要已加载的 ROS 录制包")
def test_record_rejects_teleop_config(tmp_path: Path) -> None:
    """误传遥操参数时直接报错，避免静默按单路相机录制。"""
    config = tmp_path / "teleop.yaml"
    config.write_text("umi_teleop:\n  ros__parameters:\n    translation_scale: 1.5\n")
    result = subprocess.run(
        ["ros2", "run", "umi_record", "record", "--record-config", str(config),
         "--no-preview", "--handumi-python", str(tmp_path / "missing-python")],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode != 0
    assert f"{config} 缺少 umi_record.ros__parameters" in result.stderr


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要已加载的 ROS 录制包")
@pytest.mark.parametrize(("cameras", "reason"), [
    ({"wrist": {"enabled": False}}, "启用 cameras.wrist"),
    ({"wrist": {}, "fixed": "wrong"}, "cameras.fixed 须为映射"),
    ({"wrist": {}, "fixed": {"publish_reliability": "wrong"}}, "cameras.fixed.publish_reliability"),
])
def test_record_rejects_invalid_manifest(tmp_path: Path, cameras: dict, reason: str) -> None:
    """录制端在启动写盘进程前拒绝关闭腕相机或固定相机配置错误的清单。"""
    manifest = tmp_path / "usb_cameras.yaml"
    manifest.write_text(yaml.safe_dump({"cameras": cameras}))
    result = subprocess.run(
        ["ros2", "run", "umi_record", "record", "--cameras-config", str(manifest),
         "--no-preview", "--handumi-python", str(tmp_path / "missing-python")],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode != 0 and reason in result.stderr


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要已加载的 ROS 录制包")
def test_record_config_precedence(tmp_path: Path) -> None:
    """文件中的非法阈值会阻止启动，显式 ROS 参数能依次覆盖它们。"""
    env = {**os.environ, "HANDUMI_PYTHON": sys.executable, "ROS_LOCALHOST_ONLY": "1",
           "ROS_LOG_DIR": str(tmp_path / "ros-log"), "ROS_DOMAIN_ID": str(120 + os.getpid() % 80)}
    config = tmp_path / "record.yaml"
    config.write_text(yaml.safe_dump({"umi_record": {"ros__parameters": {
        "sync_skew_ms": 0, "camera_gap_ms": 5, "source_timeout_ms": 10,
    }}}))
    command = ["ros2", "run", "umi_record", "record", "--record-config", str(config), "--no-preview",
               "--ros-args"]
    for name, value in (("sync_skew_ms", 40), ("camera_gap_ms", 50), ("source_timeout_ms", 150)):
        result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
        assert result.returncode != 0 and f"{name} 须在" in result.stderr
        command.extend(["-p", f"{name}:={value}"])


@pytest.mark.skipif(
    os.environ.get("HANDUMI_ROS_INTEGRATION") != "1",
    reason="需要已加载的 ROS 录制包和本机 DDS loopback",
)
def test_record_limits_camera_preview_before_renderer(tmp_path: Path) -> None:
    """验证两路预览限帧和独立恢复，同时检查双路原始视频的帧率、尺寸和 JPEG 字节。"""
    import av
    import cv2

    jpeg_path = tmp_path / "wrist.jpg"
    assert cv2.imwrite(str(jpeg_path), np.full((64, 64, 3), 80, np.uint8))
    fixed_path = tmp_path / "fixed.jpg"
    assert cv2.imwrite(str(fixed_path), np.full((96, 160, 3), 150, np.uint8))
    (tmp_path / "workspace").touch()
    manifest = tmp_path / "usb_cameras.yaml"
    manifest.write_text(yaml.safe_dump({"cameras": {
        name: {"video_device": f"/dev/v4l/by-path/{name}-video-index0"} for name in ("wrist", "fixed")
    }}))
    python = tmp_path / "probe-python"
    python.write_text(
        f"#!{sys.executable}\n" + dedent('''\
        import runpy
        import sys
        import time
        from pathlib import Path

        sys.argv.pop(0)
        sys.path.insert(0, str(Path(sys.argv[0]).parent))
        import record_preview

        class PreviewProbe:
            """在写入进程收到预览消息时记录单调时刻，不启动窗口。"""

            def __init__(self) -> None:
                """让相机在写入进程发出就绪消息前有时间开始发布。"""
                time.sleep(1)

            def update(self, header: dict, wrist: bytes, fixed: bytes) -> None:
                """记录两路图像到达时刻（ns），检查 IPC 分段并报告独立的相机状态。"""
                assert not wrist or wrist == Path("wrist.jpg").read_bytes()
                assert not fixed or fixed == Path("fixed.jpg").read_bytes()
                with Path("preview.log").open("a", encoding="ascii") as stream:
                    print(time.monotonic_ns(), int(bool(wrist)), int(bool(fixed)), file=stream)
                if wrist or fixed:
                    print("PREVIEW_IMAGE", header.get("umi_camera_ok"), bool(wrist), bool(fixed), flush=True)
                elif Path("camera_stopped").exists():
                    print("PREVIEW_CLEARED", flush=True)

            def close(self) -> None:
                """探针不持有外部资源。"""

        record_preview.RecordPreview = PreviewProbe
        runpy.run_path(sys.argv[0], run_name="__main__")
        '''),
        encoding="utf-8",
    )
    python.chmod(0o755)
    env = {
        **os.environ,
        "ROS_DOMAIN_ID": str(120 + os.getpid() % 80),
        "ROS_LOCALHOST_ONLY": "1",
        "ROS_LOG_DIR": str(tmp_path / "ros-log"),
        "HF_HUB_OFFLINE": "1",
    }
    env.pop("ROS_DISCOVERY_SERVER", None)
    mock_command = [
        "/usr/bin/python3", "-u", str(Path(__file__).with_name("mock_robot.py")),
        str(jpeg_path), "--reliable",
    ]
    record_command = ["ros2", "run", "umi_record", "record", "--handumi-python", str(python),
                      "--cameras-config", str(manifest), "--output-dir", str(tmp_path / "raw")]
    with contextlib.ExitStack() as processes:
        mock = processes.enter_context(subprocess.Popen(
            mock_command, cwd=tmp_path, env=env, stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT, start_new_session=True,
        ))
        processes.callback(_stop, mock)
        record = processes.enter_context(subprocess.Popen(
            record_command, cwd=tmp_path, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=True,
        ))
        processes.callback(_stop, record)
        assert record.stdout is not None and record.stdin is not None
        pause = tmp_path / "pause_umi_camera"
        stale = tmp_path / "stale_umi_camera"
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE True True True")
        pause.touch()
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE False")
        pause.unlink()
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE True")
        stale.touch()
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE False")
        stale.unlink()
        for marker, expected in (("pause_workspace", "True False"), ("pause_wrist", "False True")):
            missing = tmp_path / marker
            missing.touch()
            _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE True " + expected)
            missing.unlink()
            _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE True True True")
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(record.stdout.fileno(), record, "腕相机和固定相机双路录制")
        time.sleep(1)
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(record.stdout.fileno(), record, "已保存，累计 1 个回合")
        _stop(mock)
        (tmp_path / "camera_stopped").touch()
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_CLEARED")
        record.stdin.write(b"\x1b")
        record.stdin.flush()
        assert record.wait(timeout=15) == 0

    samples = [line.split() for line in (tmp_path / "preview.log").read_text().splitlines()]
    assert samples[-1][1:] == ["0", "0"]
    episode = tmp_path / "raw/episodes/000000"
    for column, filename, source, size in (
        (1, "right_wrist.avi", jpeg_path, (64, 64)), (2, "workspace.avi", fixed_path, (160, 96)),
    ):
        frames = [int(row[0]) for row in samples if row[column] == "1"]
        assert len(frames) >= 8
        # 按持续到达率区分 10 Hz 和 30 Hz，允许 DDS 和 IPC 唤醒抖动。
        assert (len(frames) - 1) * 1e9 / (frames[-1] - frames[0]) <= 12
        with av.open(str(episode / filename)) as video:
            stream = video.streams.video[0]
            assert (stream.width, stream.height) == size and stream.average_rate == 30
            packets = [bytes(packet) for packet in video.demux(stream) if packet.size]
            assert len(packets) >= 25 and set(packets) == {source.read_bytes()}


@pytest.mark.skipif(
    os.environ.get("HANDUMI_ROS_INTEGRATION") != "1",
    reason="需要已加载的两个 ROS 包和本机 DDS loopback",
)
def test_record_and_auto_home_with_mock_ros(tmp_path: Path) -> None:
    """验证无预览终端、录制、回位及异常中止，回读四个回合并核对关节指令和实测夹爪开度。"""
    import cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    jpeg_path = tmp_path / "wrist.jpg"
    assert cv2.imwrite(str(jpeg_path), np.full((64, 64, 3), (20, 60, 180), np.uint8))
    root = tmp_path / "dataset"
    env = {
        **os.environ,
        "ROS_DOMAIN_ID": str(120 + os.getpid() % 80),
        "ROS_LOCALHOST_ONLY": "1",
        "ROS_LOG_DIR": str(tmp_path / "ros-log"),
        "HF_HUB_OFFLINE": "1",
    }
    env.pop("ROS_DISCOVERY_SERVER", None)
    mock_script = Path(__file__).with_name("mock_robot.py")
    with subprocess.Popen(
        ["/usr/bin/python3", "-u", str(mock_script), str(jpeg_path), "--reliable"],
        env=env, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
    ) as mock:
        assert mock.stdout is not None
        master, slave = pty.openpty()
        termios.tcsetwinsize(slave, (24, 100))
        try:
            with subprocess.Popen(
                ["ros2", "run", "umi_record", "record", "--handumi-python", sys.executable,
                 "--output-dir", str(root), "--repo-id", "local/mock-ros", "--task", "Pick",
                 "--no-preview", "--ros-args", "-p", "sync_skew_ms:=100"],
                env=env, stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
            ) as record:
                try:
                    banner = _wait_for_text(master, record, "【就绪】已保存 0 个回合")
                    for text in ("HandUMI  数据采集", "新建 · Rerun OFF", str(root), "local/mock-ros",
                                 "Pick", "正在准备数据集"):
                        assert text.encode() in banner
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_STREAMS")
                    # 等待模拟设备首帧，避免把初始化时的等待提示当成异常。
                    if "UMI 相机 正常".encode() not in banner:
                        _wait_for_text(master, record, "UMI 相机 正常")
                    pause_camera = tmp_path / "pause_umi_camera"
                    pause_camera.touch()
                    panel = _wait_for_text(master, record, "UMI 相机 画面超时", complete_panel=True)
                    for text in ("● 待录制", "已保存 0 回合", "Tracker 追踪正常", "┌─ 下一步",
                                 "[空格] 接合并开始录制", "[E] 仅接合遥操", "[H] 回位并张爪",
                                 "[S] 设置初始位姿", "[D] 脱开", "[Esc] 退出", "请检查相机连接",
                                 "Tracker 低电量 9%", "末端相机 正常", "机械臂 正常", "夹爪 正常", "遥操      mock"):
                        assert text.encode() in panel
                    assert re.search(rb"\x1b\[\d+A\x1b\[J", panel)
                    pause_camera.unlink()
                    _wait_for_text(master, record, "UMI 相机 正常")
                    (tmp_path / "charging").touch()
                    panel = _wait_for_text(master, record, "9% 充电中", complete_panel=True)
                    assert "低电量".encode() not in panel.split(b"\x1b[J")[-1]
                    termios.tcsetwinsize(slave, (24, 40))
                    narrow = _wait_for_text(master, record, "[Ctrl+C] 脱开并退出").split(b"\x1b[J")[-1]
                    line_breaks = narrow.count(b"\n")
                    assert line_breaks > 8
                    assert "┌".encode() not in narrow
                    assert "已保存 0 回合".encode() in narrow
                    assert "[S] 设置初始位姿".encode() in narrow
                    assert "[D] 脱开    [Esc] 退出".encode() in narrow
                    termios.tcsetwinsize(slave, (24, 100))
                    restored = _wait_for_text(master, record, "[Ctrl+C] 脱开并退出")
                    assert f"\x1b[{line_breaks}A\x1b[J".encode() in restored
                    # 矮窗口优先保留阶段、主要操作和退出键，恢复尺寸后重新显示设备。
                    termios.tcsetwinsize(slave, (8, 40))
                    short = _wait_for_text(master, record, "[Ctrl+C] 脱开并退出").split(b"\x1b[J")[-1]
                    assert short.count(b"\n") < 8
                    assert "待录制".encode() in short and "[空格] 接合并开始录制".encode() in short
                    termios.tcsetwinsize(slave, (24, 100))
                    restored = _wait_for_text(master, record, "[Ctrl+C] 脱开并退出")
                    assert "Tracker 追踪正常".encode() in restored
                    os.write(master, b"s")
                    _wait_for_text(master, record, "[Enter] 确认覆盖")
                    _wait_for_text(master, record, "未发送请求。请重新按 S")
                    os.write(master, b"h\x1b")
                    _wait_for_text(master, record, "已取消，未发送请求")
                    os.write(master, b"S")
                    _wait_for_text(master, record, "[Enter] 确认覆盖")
                    os.write(master, b"h")
                    _wait_for_text(master, record, "【初始位姿】已取消")
                    os.write(master, b"s")
                    _wait_for_text(master, record, "待确认 9 秒")
                    os.write(master, b"\r")
                    _wait_for_text(master, record, "【设置】已保存初始位姿")
                    saved = _wait_for_text(mock.stdout.fileno(), mock, "MOCK_SAVE")
                    assert b"MOCK_HOME" not in saved
                    assert b"MOCK_HEARTBEAT" in saved
                    os.write(master, b"H")
                    returned = _wait_for_text(master, record, "【回位】已返回初始位姿")
                    assert "确认覆盖".encode() not in returned
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_HOME")
                    os.write(master, b"e")
                    engaged = _wait_for_text(master, record, "[空格] 开始录制")
                    assert "遥操已接合".encode() in engaged
                    os.write(master, b"h")
                    returned = _wait_for_text(master, record, "【回位】已返回初始位姿")
                    assert re.search(rb"\x1b\[\d+A\x1b\[J", returned)
                    calls = _wait_for_text(mock.stdout.fileno(), mock, "MOCK_HOME")
                    assert calls.index(b"MOCK_OFF") < calls.index(b"MOCK_HOME")

                    reject = tmp_path / "reject_enable"
                    reject.touch()
                    os.write(master, b" ")
                    failed = _wait_for_text(master, record, "未开始录制")
                    assert "接合失败：mock rejected".encode() in failed
                    reject.unlink()
                    os.write(master, b" \x1b")
                    _wait_for_text(master, record, "已确认脱开")
                    pause = tmp_path / "pause_commands"
                    pause.touch()
                    os.write(master, b"  ")
                    _wait_for_text(master, record, "【遥操】已接合")
                    time.sleep(0.25)
                    pause.unlink()
                    _wait_for_text(master, record, "【录制】回合 1 已开始")
                    time.sleep(0.25)
                    recording = _wait_for_text(master, record, "录制时长 ", complete_panel=True)
                    assert re.search(r"录制时长 00:00\.[1-9]", recording.decode())
                    for text in ("● 录制中", "当前回合 001", "立即保存，再回位", "录制回位及张爪过程"):
                        assert text.encode() in recording
                    assert "仅接合遥操".encode() not in recording
                    # 模拟采集线程晚醒一拍，下一帧按期到达，回合仍可正常保存。
                    delay = tmp_path / "delay_frame"
                    delay.touch()
                    time.sleep(0.25)
                    assert not delay.exists()
                    (tmp_path / "skip_frame").touch()
                    _wait_for_text(master, record, "已复用上一张图并重新对齐反馈")
                    time.sleep(1.1)
                    os.write(master, b" ")
                    saved = _wait_for_text(master, record, "已保存，累计 1 个回合", complete_panel=True)
                    assert "取消自动回位".encode() in saved
                    assert "正在返回初始位姿".encode() not in saved
                    assert "已保存 1 回合".encode() in saved
                    _wait_for_text(master, record, "【回位】已返回初始位姿")
                    calls = _wait_for_text(mock.stdout.fileno(), mock, "MOCK_HOME")
                    assert calls.index(b"MOCK_OFF") < calls.index(b"MOCK_HOME")
                    home_calls = tmp_path / "home_calls.log"
                    assert home_calls.read_text().splitlines() == ["0 True", "1 True", "2 True"]
                    os.write(master, b" ")
                    started = _wait_for_text(master, record, "【录制】回合 2 已开始")
                    assert "【遥操】已接合".encode() in started
                    time.sleep(0.20)
                    os.write(master, b"\x1b")
                    _wait_for_text(master, record, "【取消】回合 2 已取消")

                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合")
                    time.sleep(0.20)
                    os.write(master, b"d")
                    _wait_for_text(master, record, "【取消】回合 3 已取消")
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_OFF")

                    time.sleep(0.20)
                    os.write(master, b"e")
                    _wait_for_text(master, record, "【遥操】已接合")
                    time.sleep(0.20)
                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合")
                    time.sleep(0.25)
                    mock.send_signal(signal.SIGUSR1)
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_FAULT_PENDING")
                    os.write(master, b" ")
                    trace = _wait_for_text(master, record, "【取消】回合 4 已取消")
                    assert "【保存】正在保存回合 4".encode() in trace

                    os.write(master, b"e")
                    _wait_for_text(master, record, "【遥操】已接合")
                    time.sleep(0.20)
                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合")
                    time.sleep(0.55)
                    os.write(master, b" ")
                    _wait_for_text(master, record, "已保存，累计 2 个回合")
                    os.write(master, b"\x1b")
                    _wait_for_text(master, record, "已取消自动回位")
                    time.sleep(0.4)
                    assert home_calls.read_text().splitlines() == ["0 True", "1 True", "2 True"]

                    # 回合 6：录制中按 HH 仅触发一次回位并张爪，持续录下回位轨迹后再保存，不再二次回位。
                    (tmp_path / "slow_home").touch()
                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合 6 已开始")
                    time.sleep(0.25)
                    os.write(master, b"HH")
                    saved_after_home = _wait_for_text(master, record, "已保存，累计 3 个回合")
                    assert "● 回位录制中".encode() in saved_after_home
                    assert "【回位保存】正在返回初始位姿并张开夹爪至 1.0".encode() in saved_after_home
                    assert "【回位保存】已返回初始位姿，正在保存回合 6".encode() in saved_after_home
                    assert "【取消】回合 6".encode() not in saved_after_home
                    assert "【自动回位】正在脱开遥操".encode() not in saved_after_home.split(
                        "【回位保存】已返回初始位姿".encode()
                    )[-1]
                    expected = ["0 True", "1 True", "2 True", "6 True"]
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_HOME")
                    assert home_calls.read_text().splitlines() == expected

                    # 回合 7：回位保存过程中按 Esc 取消，不保存回合。
                    (tmp_path / "slow_home").touch()
                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合 7 已开始")
                    time.sleep(0.25)
                    os.write(master, b"h")
                    _wait_for_text(master, record, "【回位保存】正在返回初始位姿")
                    os.write(master, b"\x1b")
                    _wait_for_text(master, record, "【取消】回合 7 已取消")
                    _wait_for_text(master, record, "【遥操】已确认脱开")
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_HOME")
                    time.sleep(0.05)
                    expected.append("7 True")
                    assert home_calls.read_text().splitlines() == expected

                    # 回合 8：回位服务返回失败时取消回位保存，不保存回合。
                    (tmp_path / "fail_home").touch()
                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合 8 已开始")
                    time.sleep(0.25)
                    os.write(master, b"h")
                    failed_home = _wait_for_text(master, record, "【取消】回合 8 已取消")
                    assert "回位失败：mock home failed".encode() in failed_home
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_HOME_FAIL")
                    expected.append("8 False")
                    assert home_calls.read_text().splitlines() == expected

                    pause.touch()
                    os.write(master, b" ")
                    failed = _wait_for_text(master, record, "已确认脱开")
                    assert "等待采集反馈超时，未开始录制".encode() in failed
                    pause.unlink()
                    time.sleep(0.3)
                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合 9 已开始")
                    time.sleep(0.55)
                    mock.send_signal(signal.SIGUSR2)
                    os.write(master, b" ")
                    _wait_for_text(master, record, "已保存，累计 4 个回合")
                    _wait_for_text(master, record, "未确认本回合已安全停止")
                    assert home_calls.read_text().splitlines() == expected
                    # 已脱开、已接合、录制中按 H（含成功/取消/失败）均请求回位并张爪，空格保存后不张爪。
                    assert (tmp_path / "open_calls.log").read_text().splitlines() == ["0", "1", "6", "7", "8"]

                    # 回合 10：停止确认被抑制时按 H 取消回位保存且不发起回位。
                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合 10 已开始")
                    time.sleep(0.25)
                    os.write(master, b"h")
                    _wait_for_text(master, record, "【取消】回合 10 已取消")
                    assert home_calls.read_text().splitlines() == expected

                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合 11 已开始")
                    time.sleep(0.25)
                    (tmp_path / "skip_frame").touch()
                    _wait_for_text(master, record, "已复用上一张图并重新对齐反馈")
                    (tmp_path / "skip_frame").touch()
                    cancelled = _wait_for_text(master, record, "【取消】回合 11 已取消")
                    assert "腕部相机帧间隔".encode() in cancelled
                    assert "1 秒内再次缺帧".encode() in cancelled
                    assert home_calls.read_text().splitlines() == expected
                    os.write(master, b"\x1b")
                    ending = _wait_for_text(master, record, "【退出】录制会话结束，累计已保存 4 个回合")
                    assert "[Ctrl+C]".encode() not in ending.split("【退出】正在结束".encode())[-1]
                    assert record.wait(timeout=15) == 0
                finally:
                    _stop(record)
        finally:
            os.close(slave)
            os.close(master)
            _stop(mock)

    import pyarrow.parquet as pq

    converted = tmp_path / "converted"
    subprocess.run(
        ["ros2", "run", "umi_record", "convert", str(root), "--action-source", "command", "--output", str(converted)],
        env={**env, "HANDUMI_PYTHON": sys.executable}, cwd=tmp_path, check=True, timeout=90,
    )
    dataset = LeRobotDataset("local/mock-ros", root=converted, video_backend="pyav")
    assert dataset.num_episodes == 4
    assert dataset.fps == 30
    assert len(dataset) >= 30
    # 校验常规遥操回合（0, 1, 3）与按 H 回位保存回合（2）的动作语义。
    ep2_samples = pq.read_table(root / "episodes/000002/samples.parquet")
    sources = ep2_samples["command_source"].to_pylist()
    boundary = sources.index("return")
    assert sources == ["published"] * boundary + ["return"] * (len(sources) - boundary)
    commands = ep2_samples["command"].to_pylist()
    actual = ep2_samples["actual_tcp"].to_pylist()
    targets = ep2_samples["target_tcp"].to_pylist()
    assert all(row == [0, 0, 0.42, 0, 0, 0, 1] for row in actual)
    for target, command in zip(targets[:boundary], commands[:boundary], strict=True):
        assert target == pytest.approx([command[0], 0, 0, 0, 0, 0, 1])
    assert all(row is None for row in targets[boundary:])
    assert all(row[7] == pytest.approx(0.70) for row in commands[:boundary])
    assert all(row is None for row in commands[boundary:])
    ep2_indices = [
        index for index in range(len(dataset)) if int(dataset[index]["episode_index"]) == 2
    ]
    assert len(ep2_indices) == boundary - 1
    # 指令模式的末帧仍须使用真实的遥操目标。
    ep2_first = dataset[ep2_indices[0]]
    ep2_last = dataset[ep2_indices[-1]]
    assert float(ep2_first["action"][0] - ep2_first["observation.state"][0]) == pytest.approx(0.201, abs=0.002)
    assert float(ep2_last["action"][0] - ep2_last["observation.state"][0]) == pytest.approx(0.201, abs=0.002)
    for index in (0, len(dataset) - 1):
        frame = dataset[index]
        assert frame["observation.images.right_wrist"].shape == (3, 64, 64)
        state = frame["observation.state"].numpy()
        action = frame["action"].numpy()
        assert state.shape == action.shape == (8,)
        np.testing.assert_allclose(np.diff(state[:7]), 0.01, atol=1e-6)
        assert state[-1] == pytest.approx(0.35) or state[-1] == pytest.approx(0.95)
        assert action[-1] == pytest.approx(0.35) or action[-1] == pytest.approx(0.95)
        assert action[0] - state[0] == pytest.approx(0.201, abs=0.002)
    assert float(dataset[0]["action"][-1]) == pytest.approx(float(dataset[1]["observation.state"][-1]))
    assert [int(dataset[0]["episode_index"]), int(dataset[-1]["episode_index"])] == [0, 3]


@contextlib.contextmanager
def _mock_record_session(
    tmp_path: Path, *, sync_skew_ms: int = 40,
) -> Iterator[tuple[subprocess.Popen, subprocess.Popen]]:
    """启动无预览的录制进程及模拟设备，等待话题发现，并在退出时回收进程组。"""
    import cv2

    jpeg = tmp_path / "wrist.jpg"
    assert cv2.imwrite(str(jpeg), np.full((64, 64, 3), 80, np.uint8))
    env = {
        **os.environ, "ROS_DOMAIN_ID": str(120 + os.getpid() % 80), "ROS_LOCALHOST_ONLY": "1",
        "ROS_LOG_DIR": str(tmp_path / "ros-log"), "HANDUMI_PYTHON": sys.executable,
    }
    env.pop("ROS_DISCOVERY_SERVER", None)
    root = tmp_path / "raw"
    config = tmp_path / "record.yaml"
    config.write_text(yaml.safe_dump({"umi_record": {"ros__parameters": {"sync_skew_ms": sync_skew_ms}}}))
    cameras = tmp_path / "usb_cameras.yaml"
    fixed = {
        "enabled": (tmp_path / "workspace").exists() and not (tmp_path / "disable_fixed").exists(),
        "video_device": "/dev/v4l/by-path/fixed-video-index0",
    }
    if (tmp_path / "fixed_best_effort").exists():
        fixed["publish_reliability"] = "best_effort"
    cameras.write_text(yaml.safe_dump({"cameras": {
        "wrist": {"video_device": "/dev/v4l/by-path/wrist-video-index0"},
        "fixed": fixed,
    }}))
    with contextlib.ExitStack() as stack:
        mock = stack.enter_context(subprocess.Popen(
            ["/usr/bin/python3", "-u", str(Path(__file__).with_name("mock_robot.py")), str(jpeg), "--reliable"],
            cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
        ))
        stack.callback(_stop, mock)
        record = stack.enter_context(subprocess.Popen(
            ["ros2", "run", "umi_record", "record", "--no-preview", "--output-dir", str(root),
             "--record-config", str(config), "--cameras-config", str(cameras)],
            cwd=tmp_path, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True,
        ))
        stack.callback(_stop, record)
        assert record.stdin and record.stdout and mock.stdout
        _wait_for_text(record.stdout.fileno(), record, "【就绪】")
        _wait_for_text(mock.stdout.fileno(), mock, "MOCK_STREAMS")
        time.sleep(0.25)
        yield record, mock


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要本机 ROS 回环通信")
def test_disabled_fixed_camera_ignores_live_publisher(tmp_path: Path) -> None:
    """清单关闭固定视角时，即使同名话题在线也只录制腕相机。"""
    (tmp_path / "workspace").touch()
    (tmp_path / "disable_fixed").touch()
    with _mock_record_session(tmp_path) as (record, _):
        assert record.stdin and record.stdout
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(record.stdout.fileno(), record, "已开始，仅录腕相机")
        time.sleep(0.35)
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(record.stdout.fileno(), record, "已保存，累计 1 个回合")
    assert not list((tmp_path / "raw/episodes/000000").glob("workspace.*"))


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要本机 ROS 回环通信")
@pytest.mark.parametrize("reliability", ["default", "best_effort"])
def test_workspace_recovery_between_episodes(tmp_path: Path, reliability: str) -> None:
    """两种图像可靠性下，过期固定视角恢复后均从下一回合加入，按 H 时继续录制。"""
    import pyarrow.parquet as pq

    (tmp_path / "workspace").touch()
    if reliability == "best_effort":
        (tmp_path / "fixed_best_effort").touch()
    stale = tmp_path / "stale_workspace"
    stale.touch()
    with _mock_record_session(tmp_path) as (record, _):
        assert record.stdin and record.stdout
        fd = record.stdout.fileno()
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "固定相机不可用，仅录腕相机")
        stale.unlink()
        time.sleep(0.35)
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "【回位】已返回初始位姿")
        (tmp_path / "slow_home").touch()
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "腕相机和固定相机双路录制")
        time.sleep(0.3)
        record.stdin.write(b"h")
        record.stdin.flush()
        _wait_for_text(fd, record, "已保存，累计 2 个回合")
    episodes = tmp_path / "raw/episodes"
    assert not list((episodes / "000000").glob("workspace.*"))
    dual = episodes / "000001"
    stamps = pq.read_table(dual / "workspace.parquet")["stamp_ns"].to_numpy()
    assert (dual / "workspace.avi").is_file() and np.all(np.diff(stamps) > 0)
    returning = pq.read_table(dual / "samples.parquet", filters=[("command_source", "=", "return")])
    assert stamps[-1] > returning["stamp_ns"][0].as_py() + 300_000_000


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要本机 ROS 回环通信")
@pytest.mark.parametrize(("fault", "reason"), [
    ("pause_wrist", "数据超时"), ("bad_wrist", "写盘失败"),
    ("pause_workspace", "固定相机画面超时"), ("bad_workspace", "固定相机的 JPEG"),
    ("invalid_wrist", "腕部相机取戳无效"), ("invalid_workspace", "固定相机取戳无效"),
    ("unmatched_workspace", "固定相机图像缺少匹配的时间状态"),
    ("soe_workspace", "固定相机取戳来源发生变化"), ("new_epoch", "右夹爪反馈失效或代次改变"),
])
def test_return_fault_stops_motion(tmp_path: Path, fault: str, reason: str) -> None:
    """回位中采集故障时，须在服务返回前请求停止、停发心跳且不发布回合。"""
    (tmp_path / "hold_home").touch()
    if fault.endswith("workspace"):
        (tmp_path / "workspace").touch()
    root = tmp_path / "raw"
    with _mock_record_session(tmp_path) as (record, mock):
        assert record.stdin and record.stdout and mock.stdout
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(record.stdout.fileno(), record, "【录制】回合 1 已开始")
        time.sleep(0.25)
        record.stdin.write(b"h")
        record.stdin.flush()
        _wait_for_text(mock.stdout.fileno(), mock, "MOCK_MOVING")
        (tmp_path / fault).touch()
        cancelled = _wait_for_text(record.stdout.fileno(), record, "【取消】回合 1 已取消")
        assert reason.encode() in cancelled
        _wait_for_text(mock.stdout.fileno(), mock, "MOCK_STOP_DURING_HOME")
        time.sleep(0.35)
        assert not (tmp_path / "late_heartbeat").exists()
        assert not root.exists()


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要本机 ROS 回环通信")
@pytest.mark.parametrize(("fault", "reason"), [
    ("legacy_wrist", "请升级 usb_camera"), ("invalid_wrist", "V4L2 时间戳无效"),
])
def test_wrist_timing_required(tmp_path: Path, fault: str, reason: str) -> None:
    """没有可靠的腕相机时间状态时禁止开录，恢复后允许再次接合录制。"""
    marker = tmp_path / fault
    marker.touch()
    with _mock_record_session(tmp_path) as (record, mock):
        assert record.stdin and record.stdout and mock.stdout
        record.stdin.write(b" ")
        record.stdin.flush()
        output = _wait_for_text(record.stdout.fileno(), record, "未开始录制，正在脱开遥操")
        assert reason.encode() in output
        assert "已开始".encode() not in output
        _wait_for_text(mock.stdout.fileno(), mock, "MOCK_OFF")
        marker.unlink()
        time.sleep(0.4)
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(record.stdout.fileno(), record, "回合 1 已开始")


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要本机 ROS 回环通信")
@pytest.mark.parametrize(("fault", "reason"), [
    ("soe_workspace", "取戳时刻不一致"), ("invalid_workspace", "固定相机取戳无效"),
])
def test_workspace_timing_fallback(tmp_path: Path, fault: str, reason: str) -> None:
    """固定相机取戳不兼容时仅录腕图，回合中恢复不影响本回合，下一回合参与双录。"""
    (tmp_path / "workspace").touch()
    marker = tmp_path / fault
    marker.touch()
    with _mock_record_session(tmp_path) as (record, _):
        assert record.stdin and record.stdout
        fd = record.stdout.fileno()
        record.stdin.write(b" ")
        record.stdin.flush()
        output = _wait_for_text(fd, record, "回合 1 已开始")
        assert reason.encode() in output and "仅录腕相机".encode() in output
        marker.unlink()
        time.sleep(0.35)
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "【回位】已返回初始位姿")
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "腕相机和固定相机双路录制")
        (tmp_path / "invalid_workspace").touch()
        output = _wait_for_text(fd, record, "【取消】回合 2 已取消")
        assert "固定相机取戳无效".encode() in output
    assert not list((tmp_path / "raw/episodes/000000").glob("workspace.*"))
    assert not (tmp_path / "raw/episodes/000001").exists()


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要本机 ROS 回环通信")
def test_independent_capture_times(tmp_path: Path) -> None:
    """两路消息几乎同时送达，原始表仍保留采集时差和独立帧数，不在线补固定视角。"""
    import pyarrow.parquet as pq

    (tmp_path / "workspace").touch()
    (tmp_path / "sparse_workspace").touch()
    with _mock_record_session(tmp_path) as (record, _):
        assert record.stdin and record.stdout
        fd = record.stdout.fileno()
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "腕相机和固定相机双路录制")
        time.sleep(0.65)
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "【回位】已返回初始位姿")
    episode = tmp_path / "raw/episodes/000000"
    wrist = pq.read_table(episode / "samples.parquet")["image_stamp_ns"].to_pylist()
    workspace = pq.read_table(episode / "workspace.parquet")["stamp_ns"].to_pylist()
    assert 4 < len(workspace) < len(wrist)
    # 首尾帧可能跨过开录或封口边界。
    assert all(stamp + 11_000_000 in wrist for stamp in workspace[1:-1])


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要本机 ROS 回环通信")
def test_gripper_epoch_during_save(tmp_path: Path) -> None:
    """保存等待期间夹爪重连应取消回合，不能用新代次反馈对齐旧图像或触发回位。"""
    with _mock_record_session(tmp_path, sync_skew_ms=120) as (record, _):
        assert record.stdin and record.stdout
        fd = record.stdout.fileno()
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "回合 1 已开始")
        time.sleep(0.4)
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "正在保存回合")
        (tmp_path / "new_epoch").touch()
        output = _wait_for_text(fd, record, "【取消】回合 1 已取消")
        assert "右夹爪反馈失效或代次改变".encode() in output
    assert not (tmp_path / "raw/episodes/000000").exists()
    assert not (tmp_path / "home_calls.log").exists()


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要本机 ROS 回环通信")
@pytest.mark.parametrize("camera", ["wrist", "workspace"])
@pytest.mark.parametrize("release", [True, False], ids=["late", "missing"])
def test_pending_timestamp_during_save(tmp_path: Path, camera: str, release: bool) -> None:
    """保存前已收到的末帧须等待同戳状态，超时则取消，保存后新帧不能混入。"""
    import pyarrow.parquet as pq

    (tmp_path / "workspace").touch()
    hold = tmp_path / f"hold_{camera}_status"
    with _mock_record_session(tmp_path, sync_skew_ms=120) as (record, mock):
        assert record.stdin and record.stdout and mock.stdout
        fd = record.stdout.fileno()
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "双路录制")
        time.sleep(0.4)
        hold.touch()
        _wait_for_text(mock.stdout.fileno(), mock, "MOCK_PENDING_STATUS")
        stamp = int((tmp_path / "pending_stamp").read_text())
        time.sleep(0.01)  # 让先发的 JPEG 到达录制端。
        record.stdin.write(b" ")
        record.stdin.flush()
        _wait_for_text(fd, record, "正在保存回合")
        if release:
            hold.unlink()
            _wait_for_text(fd, record, "【回位】已返回初始位姿")
        else:
            output = _wait_for_text(fd, record, "【取消】回合 1 已取消")
            assert "缺少匹配的时间状态".encode() in output
    episode = tmp_path / "raw/episodes/000000"
    if not release:
        assert not episode.exists()
        return
    table, column = ("samples", "image_stamp_ns") if camera == "wrist" else ("workspace", "stamp_ns")
    stamps = pq.read_table(episode / f"{table}.parquet")[column].to_pylist()
    assert stamps[-1] == stamp
    assert stamps.count(stamp) == 1
