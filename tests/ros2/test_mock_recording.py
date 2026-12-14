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


@pytest.mark.skipif(
    os.environ.get("HANDUMI_ROS_INTEGRATION") != "1",
    reason="需要已加载的 ROS 录制包和本机 DDS loopback",
)
def test_record_limits_camera_preview_before_renderer(tmp_path: Path) -> None:
    """测量腕部预览节拍，并验证手持相机断流、过期和恢复时的独立状态。"""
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

            def update(self, header: dict, jpeg: bytes, _saved: int) -> None:
                """保存消息到达时刻（ns）及图像有无，并报告手持相机状态。"""
                with Path("preview.log").open("a", encoding="ascii") as stream:
                    print(time.monotonic_ns(), int(bool(jpeg)), file=stream)
                if jpeg:
                    print("PREVIEW_IMAGE", header.get("umi_camera_ok"), flush=True)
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
        pause = tmp_path / "pause_umi_camera"
        stale = tmp_path / "stale_umi_camera"
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE True")
        pause.touch()
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE False")
        pause.unlink()
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE True")
        stale.touch()
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE False")
        stale.unlink()
        _wait_for_text(record.stdout.fileno(), record, "PREVIEW_IMAGE True")
        time.sleep(1)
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
                    for text in ("HandUMI 录制终端", "输出目录", str(root), "local/mock-ros",
                                 "任务", "Pick", "E 接合遥操", "空格 接合并录制 / 保存"):
                        assert text.encode() in banner
                    _wait_for_text(mock.stdout.fileno(), mock, "MOCK_STREAMS")
                    assert "H 录制中回位并保存 / 空闲回位+张爪".encode() in banner
                    assert "S+回车 设初始位姿".encode() in banner
                    for key in ("D 脱开/停止", "Esc 取消", "Ctrl+C 脱开并退出"):
                        assert key.encode() in banner
                    # 在无预览模式下触发状态变化，确认日志下方的整个面板被替换。
                    if "UMI 相机 正常".encode() not in banner:
                        _wait_for_text(master, record, "UMI 相机 正常")
                    pause_camera = tmp_path / "pause_umi_camera"
                    pause_camera.touch()
                    panel = _wait_for_text(master, record, "UMI 相机 画面超时")
                    for text in ("【数采状态】待录制", "已保存 0 个 Episode", "Vive Tracker 追踪正常",
                                 "电量 9%（低电量报警", "末端相机 正常", "机械臂 正常", "夹爪 正常", "遥操 mock"):
                        assert text.encode() in panel
                    assert b"\x1b[8A\x1b[J" in panel
                    pause_camera.unlink()
                    _wait_for_text(master, record, "UMI 相机 正常")
                    (tmp_path / "charging").touch()
                    panel = _wait_for_text(master, record, "9%（充电中）")
                    assert "低电量报警".encode() not in panel.split(b"\x1b[J")[-1]
                    termios.tcsetwinsize(slave, (24, 40))
                    narrow = _wait_for_text(master, record, "Ctrl+C 脱开并退出").split(b"\x1b[J")[-1]
                    line_breaks = narrow.count(b"\n")
                    assert line_breaks > 8
                    assert "已保存 0 个 Episode".encode() in narrow
                    assert "S+回车 设初始位姿".encode() in narrow
                    termios.tcsetwinsize(slave, (24, 100))
                    restored = _wait_for_text(master, record, "Ctrl+C 脱开并退出")
                    assert f"\x1b[{line_breaks}A\x1b[J".encode() in restored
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
                    assert b"\x1b[8A\x1b[J" in returned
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
                    recording = _wait_for_text(master, record, "时长 ")
                    assert re.search(r"时长 0\.[1-9] s", recording.decode())
                    assert "【数采状态】录制中".encode() in recording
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
                    assert "已保存 1 个 Episode".encode() in saved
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
                    assert "【数采状态】".encode() not in ending.split("【退出】正在结束".encode())[-1]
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
        ["ros2", "run", "umi_record", "convert", str(root), "--output", str(converted)],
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


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要本机 ROS 回环通信")
@pytest.mark.parametrize(("fault", "reason"), [("pause_wrist", "数据超时"), ("bad_wrist", "写盘失败")])
def test_return_fault_stops_motion(tmp_path: Path, fault: str, reason: str) -> None:
    """回位中断流或写盘拒收时，须在服务返回前请求停止、停发心跳且不发布回合。"""
    import cv2

    jpeg = tmp_path / "wrist.jpg"
    assert cv2.imwrite(str(jpeg), np.full((64, 64, 3), 80, np.uint8))
    (tmp_path / "hold_home").touch()
    env = {
        **os.environ, "ROS_DOMAIN_ID": str(120 + os.getpid() % 80), "ROS_LOCALHOST_ONLY": "1",
        "ROS_LOG_DIR": str(tmp_path / "ros-log"), "HANDUMI_PYTHON": sys.executable,
    }
    env.pop("ROS_DISCOVERY_SERVER", None)
    root = tmp_path / "raw"
    with contextlib.ExitStack() as stack:
        mock = stack.enter_context(subprocess.Popen(
            ["/usr/bin/python3", "-u", str(Path(__file__).with_name("mock_robot.py")), str(jpeg), "--reliable"],
            cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
        ))
        stack.callback(_stop, mock)
        record = stack.enter_context(subprocess.Popen(
            ["ros2", "run", "umi_record", "record", "--no-preview", "--output-dir", str(root)],
            cwd=tmp_path, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True,
        ))
        stack.callback(_stop, record)
        assert record.stdin and record.stdout and mock.stdout
        _wait_for_text(record.stdout.fileno(), record, "【就绪】")
        _wait_for_text(mock.stdout.fileno(), mock, "MOCK_STREAMS")
        time.sleep(0.25)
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
