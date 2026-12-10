"""受管 Rerun Viewer 进程生命周期管理与清理工具。"""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("handumi.visualize.rerun_viewer")

_REGISTRY_LOCK = threading.Lock()
# 使用对象 id 作为键，避免测试替身对象不可哈希时触发 TypeError。
_ACTIVE_PROCESSES: dict[int, subprocess.Popen[Any]] = {}
_ATEXIT_REGISTERED = False


def resolve_rerun_executable() -> Path:
    """解析当前 Python 环境对应的 Rerun Viewer 可执行文件路径。"""
    try:
        import rerun_cli
    except ImportError:
        rerun_cli = None

    if rerun_cli is not None:
        viewer_dir = Path(rerun_cli.__file__).parent
        if sys.platform == "darwin":
            mac_app = viewer_dir / "Rerun.app" / "Contents" / "MacOS" / "Rerun"
            if mac_app.is_file():
                return mac_app
        candidate = viewer_dir / ("rerun.exe" if sys.platform == "win32" else "rerun")
        if candidate.is_file():
            return candidate

    which_path = shutil.which("rerun")
    if which_path:
        return Path(which_path)

    raise FileNotFoundError("未找到可用的 rerun 可执行文件")


def pick_free_port() -> int:
    """分配一个本地空闲 TCP 端口供受管 Rerun Viewer 监听。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _cleanup_registered_processes() -> None:
    """进程退出时的兜底清理回调，终止所有仍在运行的受管 Viewer。"""
    with _REGISTRY_LOCK:
        processes = list(_ACTIVE_PROCESSES.values())
    for proc in processes:
        try:
            terminate_viewer_process(proc)
        except BaseException:  # noqa: BLE001 - 退出阶段必须尽量清理其余进程
            log.debug("atexit 清理 Rerun Viewer 进程失败。", exc_info=True)


def register_viewer_process(proc: subprocess.Popen[Any] | None) -> None:
    """登记受管 Viewer 子进程并在首次登记时注册 atexit 兜底清理。"""
    global _ATEXIT_REGISTERED
    if proc is None:
        return
    with _REGISTRY_LOCK:
        _ACTIVE_PROCESSES[id(proc)] = proc
        if not _ATEXIT_REGISTERED:
            atexit.register(_cleanup_registered_processes)
            _ATEXIT_REGISTERED = True


def unregister_viewer_process(proc: subprocess.Popen[Any] | None) -> None:
    """从全局活跃集合中移除已结束或已处理的 Viewer 子进程。"""
    if proc is None:
        return
    with _REGISTRY_LOCK:
        _ACTIVE_PROCESSES.pop(id(proc), None)


def terminate_viewer_process(
    proc: subprocess.Popen[Any] | None,
    *,
    terminate_timeout_s: float = 2.0,
    kill_timeout_s: float = 1.0,
) -> None:
    """幂等且 Ctrl+C 安全地终止并回收关联的 Rerun Viewer 子进程。"""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
        except (ProcessLookupError, OSError):
            return

        try:
            proc.wait(timeout=max(0.0, terminate_timeout_s))
            return
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass

        try:
            proc.kill()
        except (ProcessLookupError, OSError):
            return

        try:
            proc.wait(timeout=max(0.0, kill_timeout_s))
        except (subprocess.TimeoutExpired, KeyboardInterrupt, OSError):
            pass
    finally:
        unregister_viewer_process(proc)


def wait_viewer_ready(
    proc: subprocess.Popen[Any],
    port: int,
    *,
    timeout_s: float = 5.0,
) -> bool:
    """等待 Rerun Viewer gRPC 端口就绪；进程提前退出或超时返回 False。"""
    deadline = time.monotonic() + max(0.0, timeout_s)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def spawn_managed_viewer(
    *,
    port: int | None = None,
    memory_limit: str = "75%",
    server_memory_limit: str = "1GiB",
    hide_welcome_screen: bool = False,
    expect_data_soon: bool = True,
    startup_timeout_s: float = 5.0,
    executable_path: Path | str | None = None,
) -> tuple[subprocess.Popen[bytes], int]:
    """启动受管的独立 Rerun Viewer 子进程并等待其 gRPC 端口就绪。"""
    target_port = pick_free_port() if port is None else int(port)
    executable = (
        Path(executable_path)
        if executable_path is not None
        else resolve_rerun_executable()
    )
    command = [
        str(executable),
        "--port",
        str(target_port),
        "--memory-limit",
        memory_limit,
        "--server-memory-limit",
        server_memory_limit,
    ]
    if expect_data_soon:
        command.append("--expect-data-soon")
    if hide_welcome_screen:
        command.append("--hide-welcome-screen")

    env = {**os.environ, "RERUN_APP_ONLY": "true"}
    proc = subprocess.Popen(
        command,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    register_viewer_process(proc)
    try:
        if not wait_viewer_ready(proc, target_port, timeout_s=startup_timeout_s):
            raise TimeoutError(
                f"Rerun Viewer 在 {startup_timeout_s:.1f}s 内未在端口 {target_port} 就绪"
            )
    except BaseException:
        terminate_viewer_process(proc)
        raise
    return proc, target_port


class ManagedRerunViewer:
    """封装 Rerun 记录接口与受管 Viewer 子进程，确保关闭时同步退出窗口。"""

    def __init__(
        self,
        rr: Any,
        *,
        stream: Any = None,
        process: subprocess.Popen[Any] | None = None,
        shutdown_global: bool = False,
    ) -> None:
        self._rr = rr
        self._stream = stream
        self._process = process
        self._shutdown_global = shutdown_global
        self._close_lock = threading.Lock()
        self._closed = False

    @property
    def process_id(self) -> int | None:
        """返回当前受管窗口的进程号，未启动或已退出时返回 None。"""
        proc = self._process
        return proc.pid if proc is not None and proc.poll() is None else None

    @property
    def stream(self) -> Any:
        """返回底层显式 RecordingStream（全局模式时为 None）。"""
        return self._stream

    def __getattr__(self, name: str) -> Any:
        """将 Rerun archetype、常量及未覆盖方法委托给底层 rerun 模块。"""
        return getattr(self._rr, name)

    def _target(self) -> Any:
        return self._stream if self._stream is not None else self._rr

    def log(self, *args: Any, **kwargs: Any) -> Any:
        """向当前记录流或全局记录写入数据。"""
        return self._target().log(*args, **kwargs)

    def set_time(self, *args: Any, **kwargs: Any) -> Any:
        """设置当前记录流或全局记录的时间轴。"""
        return self._target().set_time(*args, **kwargs)

    def send_blueprint(self, *args: Any, **kwargs: Any) -> Any:
        """向 Viewer 发送蓝图配置。"""
        return self._target().send_blueprint(*args, **kwargs)

    def flush(self, *args: Any, **kwargs: Any) -> Any:
        """刷新待发送的 Rerun 消息。"""
        return self._target().flush(*args, **kwargs)

    def wait_for_close(self) -> None:
        """等待用户关窗或按 Ctrl+C，随后由调用方关闭会话。无活动窗口时立即返回。"""
        proc = self._process
        if proc is None or proc.poll() is not None:
            return
        try:
            print("关闭 Rerun 窗口或在终端按 Ctrl+C 退出。", flush=True)
            proc.wait()
        except KeyboardInterrupt:
            pass

    def close(self) -> None:
        """幂等地关闭 Rerun 连接并终止由本会话拉起的 Viewer 子进程。"""
        with self._close_lock:
            if self._closed and self._process is None:
                return
            self._closed = True
            proc = self._process
            self._process = None

        try:
            if self._stream is not None:
                try:
                    # 若用户已提前手关 Viewer 窗口，再 flush 会触发连接断开异常。
                    if proc is None or proc.poll() is None:
                        try:
                            self._stream.flush()
                        except RuntimeError:
                            log.debug("关闭前刷新 Rerun 流失败，继续断开连接。", exc_info=True)
                finally:
                    self._stream.disconnect()
            elif self._shutdown_global:
                self._rr.rerun_shutdown()
            else:
                self._rr.disconnect()
        finally:
            terminate_viewer_process(proc)

    def disconnect(self) -> None:
        """兼容 disconnect() 调用风格，等价于 close()。"""
        self.close()

    def __enter__(self) -> ManagedRerunViewer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def open_managed_rerun(
    application_id: str,
    *,
    spawn: bool = True,
    use_global: bool = True,
    shutdown_global: bool = False,
    memory_limit: str = "75%",
    server_memory_limit: str = "1GiB",
    hide_welcome_screen: bool = False,
    startup_timeout_s: float = 5.0,
) -> ManagedRerunViewer:
    """初始化 Rerun 会话并按需启动受管 Viewer 子进程。"""
    import rerun as rr

    proc: subprocess.Popen[bytes] | None = None
    should_spawn = spawn and os.environ.get("_RERUN_TEST_FORCE_SAVE") is None

    if use_global:
        rr.init(application_id, spawn=False)
        if should_spawn:
            proc, port = spawn_managed_viewer(
                memory_limit=memory_limit,
                server_memory_limit=server_memory_limit,
                hide_welcome_screen=hide_welcome_screen,
                startup_timeout_s=startup_timeout_s,
            )
            try:
                rr.connect_grpc(f"rerun+http://127.0.0.1:{port}/proxy")
            except BaseException:
                terminate_viewer_process(proc)
                raise
        return ManagedRerunViewer(rr, process=proc, shutdown_global=shutdown_global)

    stream = rr.RecordingStream(application_id)
    if should_spawn:
        proc, port = spawn_managed_viewer(
            memory_limit=memory_limit,
            server_memory_limit=server_memory_limit,
            hide_welcome_screen=hide_welcome_screen,
            startup_timeout_s=startup_timeout_s,
        )
        try:
            rr.connect_grpc(f"rerun+http://127.0.0.1:{port}/proxy", recording=stream)
        except BaseException:
            terminate_viewer_process(proc)
            raise
    return ManagedRerunViewer(rr, stream=stream, process=proc)


__all__ = [
    "ManagedRerunViewer",
    "open_managed_rerun",
    "pick_free_port",
    "register_viewer_process",
    "resolve_rerun_executable",
    "spawn_managed_viewer",
    "terminate_viewer_process",
    "unregister_viewer_process",
    "wait_viewer_ready",
]
