"""验证受管 Rerun Viewer 进程在正常退出、异常与 Ctrl+C 中断时均会同步清理。"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from handumi.calibration.spatial import CharucoBoardSpec
from handumi.scripts import _umi_vive_tcp_cmd, record, teleop_sim
from handumi.scripts.setup import calibrate_spatial
from handumi.visualize import RerunCameraViewer, rerun_viewer


def test_terminate_viewer_process_handles_sigterm_and_sigkill_escalation() -> None:
    """普通子进程通过 SIGTERM 退出；忽略 SIGTERM 的子进程超时后升级 SIGKILL。"""
    gentle = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    rerun_viewer.register_viewer_process(gentle)
    rerun_viewer.terminate_viewer_process(gentle, terminate_timeout_s=2.0)
    assert gentle.poll() is not None
    assert id(gentle) not in rerun_viewer._ACTIVE_PROCESSES

    stubborn = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
        ]
    )
    # 稍等确保子进程已安装 SIG_IGN 处理器，再测试超时升级 SIGKILL。
    time.sleep(0.1)
    rerun_viewer.register_viewer_process(stubborn)
    rerun_viewer.terminate_viewer_process(
        stubborn, terminate_timeout_s=0.1, kill_timeout_s=1.0
    )
    assert stubborn.poll() is not None
    assert id(stubborn) not in rerun_viewer._ACTIVE_PROCESSES


def test_spawn_managed_viewer_passes_expected_flags_and_cleans_up_on_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """启动受管 Viewer 时传入独立端口和会话隔离，就绪超时则终止并抛错。"""
    fake_exe = tmp_path / "rerun"
    fake_exe.write_text("", encoding="utf-8")
    proc = Mock()
    proc.poll.return_value = None
    popen_calls: list[tuple[list[str], dict]] = []

    def fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return proc

    monkeypatch.setattr(rerun_viewer, "resolve_rerun_executable", lambda: fake_exe)
    monkeypatch.setattr(rerun_viewer, "pick_free_port", lambda: 19876)
    monkeypatch.setattr(rerun_viewer.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(rerun_viewer, "wait_viewer_ready", lambda p, port, timeout_s=5.0: True)

    try:
        spawned_proc, port = rerun_viewer.spawn_managed_viewer(hide_welcome_screen=True)
        assert spawned_proc is proc
        assert port == 19876
        cmd, kwargs = popen_calls[0]
        assert cmd[:4] == [str(fake_exe), "--port", "19876", "--memory-limit"]
        assert "--expect-data-soon" in cmd
        assert "--hide-welcome-screen" in cmd
        assert kwargs["start_new_session"] is True
        assert kwargs["env"]["RERUN_APP_ONLY"] == "true"
        assert id(proc) in rerun_viewer._ACTIVE_PROCESSES
    finally:
        rerun_viewer.unregister_viewer_process(proc)

    proc_timeout = Mock()
    proc_timeout.poll.return_value = None
    monkeypatch.setattr(rerun_viewer.subprocess, "Popen", lambda *a, **k: proc_timeout)
    monkeypatch.setattr(rerun_viewer, "wait_viewer_ready", lambda p, port, timeout_s=5.0: False)
    with pytest.raises(TimeoutError, match="19876"):
        rerun_viewer.spawn_managed_viewer(startup_timeout_s=0.1)
    proc_timeout.terminate.assert_called_once()
    assert id(proc_timeout) not in rerun_viewer._ACTIVE_PROCESSES


def test_open_managed_rerun_modes_idempotent_close_and_failure_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """覆盖全局/独立流、关闭幂等、提前关窗容错以及 gRPC 连接失败清理。"""
    import rerun as rr

    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(rerun_viewer, "spawn_managed_viewer", Mock(return_value=(proc, 19877)))
    monkeypatch.setattr(rr, "init", Mock())
    monkeypatch.setattr(rr, "connect_grpc", Mock())
    monkeypatch.setattr(rr, "disconnect", Mock())
    monkeypatch.setattr(rr, "rerun_shutdown", Mock())

    viewer = rerun_viewer.open_managed_rerun("test_global", shutdown_global=False)
    rr.init.assert_called_once_with("test_global", spawn=False)
    rr.connect_grpc.assert_called_once_with("rerun+http://127.0.0.1:19877/proxy")
    viewer.close()
    viewer.close()
    rr.disconnect.assert_called_once()
    proc.terminate.assert_called_once()

    proc_shutdown = Mock()
    proc_shutdown.poll.return_value = None
    monkeypatch.setattr(
        rerun_viewer, "spawn_managed_viewer", Mock(return_value=(proc_shutdown, 19878))
    )
    viewer_shutdown = rerun_viewer.open_managed_rerun("test_shutdown", shutdown_global=True)
    viewer_shutdown.disconnect()
    rr.rerun_shutdown.assert_called_once()
    proc_shutdown.terminate.assert_called_once()

    # 用户提前手动关闭 Viewer 窗口时，RecordingStream.close 不应再因 flush 报错。
    dead_proc = Mock()
    dead_proc.poll.return_value = 0
    stream = Mock()
    stream.flush.side_effect = RuntimeError("severed")
    monkeypatch.setattr(
        rerun_viewer, "spawn_managed_viewer", Mock(return_value=(dead_proc, 19879))
    )
    monkeypatch.setattr(rr, "RecordingStream", Mock(return_value=stream))
    stream_viewer = rerun_viewer.open_managed_rerun("test_stream", use_global=False)
    stream_viewer.close()
    stream.flush.assert_not_called()
    stream.disconnect.assert_called_once()

    # gRPC 连接失败时应立即终止刚启动的 Viewer 进程。
    fail_proc = Mock()
    fail_proc.poll.return_value = None
    monkeypatch.setattr(
        rerun_viewer, "spawn_managed_viewer", Mock(return_value=(fail_proc, 19880))
    )
    monkeypatch.setattr(rr, "connect_grpc", Mock(side_effect=RuntimeError("connect failed")))
    with pytest.raises(RuntimeError, match="connect failed"):
        rerun_viewer.open_managed_rerun("test_fail")
    fail_proc.terminate.assert_called_once()


@pytest.mark.parametrize("close_window", [True, False], ids=["window-close", "ctrl-c"])
def test_cleanup_registered_processes_and_wait_for_close(tmp_path: Path, close_window: bool) -> None:
    """验证窗口进程先结束或终端收到 SIGINT 时，等待结束且父子进程均退出。"""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    rerun_viewer.register_viewer_process(proc)
    rerun_viewer._cleanup_registered_processes()
    assert proc.poll() is not None

    pid_file = tmp_path / "viewer.pid"
    script = f"""
import signal, subprocess, sys, time
import rerun as rr
from handumi.visualize import rerun_viewer

rr.init = lambda *a, **k: None
rr.connect_grpc = lambda *a, **k: None
rr.disconnect = lambda *a, **k: None

def fake_spawn(**kwargs):
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    rerun_viewer.register_viewer_process(p)
    with open({str(pid_file)!r}, "w", encoding="utf-8") as fh:
        fh.write(str(p.pid))
    return p, 19999

rerun_viewer.spawn_managed_viewer = fake_spawn
with rerun_viewer.open_managed_rerun("wait_test") as viewer:
    viewer.wait_for_close()
"""
    parent = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready_line = parent.stdout.readline().strip() if parent.stdout else ""
        assert "Ctrl+C" in ready_line
        viewer_pid = int(pid_file.read_text(encoding="utf-8"))
        assert parent.poll() is None
        if close_window:
            os.kill(viewer_pid, signal.SIGTERM)
        else:
            parent.send_signal(signal.SIGINT)
        assert parent.wait(timeout=5.0) == 0
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            try:
                os.kill(viewer_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            os.kill(viewer_pid, signal.SIGKILL)
            pytest.fail(f"父进程退出后，Viewer 子进程 {viewer_pid} 仍未退出")
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=2.0)


def test_command_rerun_helpers_close_managed_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """各命令使用的 Rerun 封装在关闭或初始化失败时都会同步终止受管 Viewer。"""
    import rerun as rr

    # 1. RerunCameraViewer (handumi teleop-real)
    proc_cam = Mock()
    proc_cam.poll.return_value = None
    monkeypatch.setattr(rerun_viewer, "spawn_managed_viewer", Mock(return_value=(proc_cam, 19881)))
    monkeypatch.setattr(rr, "init", Mock())
    monkeypatch.setattr(rr, "connect_grpc", Mock())
    monkeypatch.setattr(rr, "send_blueprint", Mock())
    monkeypatch.setattr(rr, "rerun_shutdown", Mock())
    cam_viewer = RerunCameraViewer(["right_wrist"], application_id="test_cam")
    cam_viewer.start()
    deadline = time.monotonic() + 2.0
    while cam_viewer._viewer is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert cam_viewer._viewer is not None
    cam_viewer.close()
    rr.rerun_shutdown.assert_called_once()
    proc_cam.terminate.assert_called_once()

    # 2. _RecordingRerun (handumi record --device meta/pico)
    proc_rec = Mock()
    proc_rec.poll.return_value = None
    monkeypatch.setattr(rerun_viewer, "spawn_managed_viewer", Mock(return_value=(proc_rec, 19882)))
    monkeypatch.setattr(rr, "log", Mock())
    monkeypatch.setattr(rr, "disconnect", Mock())
    rec_viewer = record._RecordingRerun(["right_wrist"], fps=30)
    rec_viewer.close()
    rec_viewer.set_status("STOPPED", "ignored after close")
    proc_rec.terminate.assert_called_once()

    # 3. teleop_sim._init_rerun
    proc_sim = Mock()
    proc_sim.poll.return_value = None
    monkeypatch.setattr(rerun_viewer, "spawn_managed_viewer", Mock(return_value=(proc_sim, 19883)))
    sim_viewer = teleop_sim._init_rerun(True, ["right_wrist"])
    assert sim_viewer is not None
    sim_viewer.close()
    proc_sim.terminate.assert_called_once()

    # 4. calibrate_spatial._init_rerun_view
    proc_sp = Mock()
    proc_sp.poll.return_value = None
    monkeypatch.setattr(rerun_viewer, "spawn_managed_viewer", Mock(return_value=(proc_sp, 19884)))
    board = CharucoBoardSpec(squares_x=5, squares_y=7, square_length_m=0.04, marker_length_m=0.03)
    sp_viewer = calibrate_spatial._init_rerun_view(["right_wrist"], board)
    sp_viewer.close()
    proc_sp.terminate.assert_called_once()

    # 5. _umi_vive_tcp_cmd._init_vive_tcp_preview
    proc_tcp = Mock()
    proc_tcp.poll.return_value = None
    monkeypatch.setattr(rerun_viewer, "spawn_managed_viewer", Mock(return_value=(proc_tcp, 19885)))
    tcp_viewer = _umi_vive_tcp_cmd._init_vive_tcp_preview(np.eye(4))
    tcp_viewer.disconnect()
    proc_tcp.terminate.assert_called_once()
