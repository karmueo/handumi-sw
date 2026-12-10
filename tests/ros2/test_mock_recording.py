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
import time
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest


def _wait_for_text(fd: int, process: subprocess.Popen, expected: str) -> bytes:
    """读取终端直到出现本步确认，失败时带上实际输出。"""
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
            if marker in output:
                return bytes(output)
        if process.poll() is not None:
            break
    pytest.fail(f"未收到 {expected!r}，进程输出：\n{output.decode(errors='replace')}")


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
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
    ) as record:
        try:
            assert record.stdout is not None and record.stdin is not None
            banner = _wait_for_text(record.stdout.fileno(), record, "【就绪】已保存 0 个回合")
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


@pytest.mark.skipif(
    os.environ.get("HANDUMI_ROS_INTEGRATION") != "1",
    reason="需要已加载的 ROS 录制包和本机 DDS loopback",
)
def test_record_limits_camera_preview_before_renderer(tmp_path: Path) -> None:
    """测量 30 Hz 模拟相机进入预览进程前的节拍，并验证断流后收到空画面。"""
    import cv2

    jpeg_path = tmp_path / "wrist.jpg"
    assert cv2.imwrite(str(jpeg_path), np.full((64, 64, 3), 80, np.uint8))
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

            def update(self, _header: dict, jpeg: bytes, _saved: int) -> None:
                """保存消息到达时刻（ns）及图像有无。"""
                with Path("preview.log").open("a", encoding="ascii") as stream:
                    print(time.monotonic_ns(), int(bool(jpeg)), file=stream)
                if jpeg:
                    print("PREVIEW_IMAGE", flush=True)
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
    record_command = ["ros2", "run", "umi_record", "record", "--handumi-python", str(python)]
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
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE")
        time.sleep(1.5)
        _stop(mock)
        (tmp_path / "camera_stopped").touch()
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_CLEARED")
        record.stdin.write(b"\x1b")
        record.stdin.flush()
        assert record.wait(timeout=15) == 0

    samples = [line.split() for line in (tmp_path / "preview.log").read_text().splitlines()]
    frames = [int(stamp) for stamp, has_jpeg in samples if has_jpeg == "1"]
    assert len(frames) >= 8
    # 按持续到达率区分 10 Hz 和旧的 30 Hz，允许 DDS 和 IPC 唤醒抖动。
    assert (len(frames) - 1) * 1e9 / (frames[-1] - frames[0]) <= 12
    assert samples[-1][1] == "0"


@pytest.mark.skipif(
    os.environ.get("HANDUMI_ROS_INTEGRATION") != "1",
    reason="需要已加载的两个 ROS 包和本机 DDS loopback",
)
def test_record_and_auto_home_with_mock_ros(tmp_path: Path) -> None:
    """验证录制、回位及异常中止，回读三个回合并核对关节指令和实测夹爪开度。"""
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
        try:
            with subprocess.Popen(
                ["ros2", "run", "umi_record", "record", "--handumi-python", sys.executable,
                 "--output-dir", str(root), "--repo-id", "local/mock-ros", "--task", "Pick",
                 "--no-preview", "--ros-args", "-p", "sync_skew_ms:=100"],
                env=env, stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
            ) as record:
                try:
                    banner = _wait_for_text(master, record, "【就绪】已保存 0 个回合")
                    for text in ("HandUMI 录制终端", "输出目录", str(root), "local/mock-ros",
                                 "任务", "Pick", "E 接合遥操", "空格 接合并录制 / 保存"):
                        assert text.encode() in banner
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_STREAMS")
                    assert "H 脱开并回位".encode() in banner and "S+回车 设初始位姿".encode() in banner
                    time.sleep(0.2)
                    os.write(master, b"s")
                    _wait_for_text(master, record, "Enter 回车确认")
                    _wait_for_text(master, record, "未发送请求。请重新按 S")
                    os.write(master, b"h\x1b")
                    _wait_for_text(master, record, "已取消，未发送请求")
                    os.write(master, b"S")
                    _wait_for_text(master, record, "Enter 回车确认")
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
                    assert "回车确认".encode() not in returned
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_HOME")
                    os.write(master, b"e")
                    _wait_for_text(master, record, "【遥操】已接合")
                    os.write(master, b"h")
                    returned = _wait_for_text(master, record, "【回位】已返回初始位姿")
                    assert b"\x1b[1A" in returned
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
                    # 模拟采集线程晚醒一拍，下一帧按期到达，回合仍可正常保存。
                    delay = tmp_path / "delay_frame"
                    delay.touch()
                    time.sleep(0.25)
                    assert not delay.exists()
                    (tmp_path / "skip_frame").touch()
                    _wait_for_text(master, record, "已复用上一张图并重新对齐反馈")
                    time.sleep(1.1)
                    os.write(master, b" ")
                    saved = _wait_for_text(master, record, "已保存，累计 1 个回合")
                    assert "正在返回初始位姿".encode() not in saved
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

                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合 6 已开始")
                    time.sleep(0.25)
                    os.write(master, b"HH")
                    returned = _wait_for_text(master, record, "【回位】已返回初始位姿")
                    assert "【取消】回合 6 已取消".encode() in returned
                    assert "正在保存回合 6".encode() not in returned
                    expected = ["0 True", "1 True", "2 True", "6 True"]
                    assert home_calls.read_text().splitlines() == expected

                    pause.touch()
                    os.write(master, b" ")
                    failed = _wait_for_text(master, record, "已确认脱开")
                    assert "等待采集反馈超时，未开始录制".encode() in failed
                    pause.unlink()
                    time.sleep(0.3)
                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合 7 已开始")
                    time.sleep(0.55)
                    mock.send_signal(signal.SIGUSR2)
                    os.write(master, b" ")
                    _wait_for_text(master, record, "已保存，累计 3 个回合")
                    _wait_for_text(master, record, "未确认本回合已安全停止")
                    assert home_calls.read_text().splitlines() == expected
                    # 已脱开、已接合、采集中按 H 都张爪，空格保存后不张爪。
                    assert (tmp_path / "open_calls.log").read_text().splitlines() == ["0", "1", "6"]
                    os.write(master, b" ")
                    _wait_for_text(master, record, "【录制】回合 8 已开始")
                    time.sleep(0.25)
                    (tmp_path / "skip_frame").touch()
                    _wait_for_text(master, record, "已复用上一张图并重新对齐反馈")
                    (tmp_path / "skip_frame").touch()
                    cancelled = _wait_for_text(master, record, "【取消】回合 8 已取消")
                    assert "腕部相机帧间隔".encode() in cancelled
                    assert "1 秒内再次缺帧".encode() in cancelled
                    assert home_calls.read_text().splitlines() == expected
                    os.write(master, b"\x1b")
                    _wait_for_text(master, record, "【退出】录制会话结束，累计已保存 3 个回合")
                    assert record.wait(timeout=15) == 0
                finally:
                    _stop(record)
        finally:
            os.close(slave)
            os.close(master)
            _stop(mock)

    converted = tmp_path / "converted"
    subprocess.run(
        ["ros2", "run", "umi_record", "convert", str(root), "--output", str(converted)],
        env={**env, "HANDUMI_PYTHON": sys.executable}, cwd=tmp_path, check=True, timeout=90,
    )
    dataset = LeRobotDataset("local/mock-ros", root=converted, video_backend="pyav")
    assert dataset.num_episodes == 3
    assert dataset.fps == 30
    assert len(dataset) >= 20
    for index in (0, len(dataset) - 1):
        frame = dataset[index]
        assert frame["observation.images.right_wrist"].shape == (3, 64, 64)
        state = frame["observation.state"].numpy()
        action = frame["action"].numpy()
        assert state.shape == action.shape == (8,)
        np.testing.assert_allclose(np.diff(state[:7]), 0.01, atol=1e-6)
        assert state[-1] == pytest.approx(0.35)
        assert action[-1] == pytest.approx(0.35)
        assert action[0] - state[0] == pytest.approx(0.201, abs=0.002)
    assert [int(dataset[0]["episode_index"]), int(dataset[-1]["episode_index"])] == [0, 2]
