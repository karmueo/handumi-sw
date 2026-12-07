"""通过独立进程显示最新原生 JPEG 和 Vive 追踪。"""

from __future__ import annotations

import multiprocessing as mp
import signal
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Self

import numpy as np

from handumi.cameras.v4l2 import MjpegFrame
from handumi.tracking.base import ControllerPairSample
from handumi.tracking.battery import (
    DEFAULT_LOW_BATTERY_PERCENT,
    TrackerBatteryStatus,
    format_battery_status_markdown,
)
from handumi.tracking.vive import ViveTrackingProvider


class RawPreview:
    """一个可覆盖的共享内存槽，采集端从不等待预览。"""

    def __init__(
        self, capacity: int, *, output_dir: Path, repo_id: str, task: str,
        low_battery_percent: int = DEFAULT_LOW_BATTERY_PERCENT,
        table_from_robot_base: np.ndarray | None = None,
    ) -> None:
        """分配共享槽并传递本次录制配置；容量单位为 JPEG 字节数。"""
        context = mp.get_context("spawn")
        self._jpeg = context.RawArray("B", capacity)
        # 同槽保存画面、追踪、电量与计数；帧率以千分之一 FPS 存储，-1 表示未知。
        self._fields = context.RawArray("q", 10)
        self._pose = context.RawArray("d", 7)
        self._lock = context.Lock()
        self._stop = context.Event()
        self._next_time_ns = 0
        self._frame_times: deque[int] = deque(maxlen=120)
        self.dropped = 0
        self._process = context.Process(target=_preview_worker, args=(
            self._jpeg, self._fields, self._pose, self._lock, self._stop, table_from_robot_base,
            output_dir.resolve(), repo_id, task, low_battery_percent,
        ), daemon=True, name="umi-raw-preview")

    def __enter__(self) -> Self:
        """启动进程，窗口启动失败时保留采集能力。"""
        self._process.start()
        return self

    def __exit__(self, *exc: object) -> None:
        """结束预览，限制窗口或 SDK 阻塞时的等待时间。"""
        self._stop.set()
        self._process.join(timeout=2)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
        self._process.close()

    def put(
        self, frame: MjpegFrame, tracker: ViveTrackingProvider, recording: bool, *,
        saved_episodes: int, saving: bool = False,
    ) -> bool:
        """统计最近一秒相机实收帧率，以最多 10 Hz 非阻塞地发布画面与状态。"""
        stamp = frame.capture_time_ns
        if self._frame_times and stamp <= self._frame_times[-1]:
            return False
        self._frame_times.append(stamp)
        while self._frame_times and stamp - self._frame_times[0] > 1_000_000_000:
            self._frame_times.popleft()
        if frame.capture_time_ns < self._next_time_ns:
            return False
        self._next_time_ns = frame.capture_time_ns + 100_000_000
        if not self._process.is_alive() or not self._lock.acquire(False):
            self.dropped += 1
            return False
        try:
            sample = tracker.latest()
            battery = tracker.battery() or TrackerBatteryStatus()
            capture_millifps = -1
            if len(self._frame_times) > 1:
                capture_millifps = round(
                    (len(self._frame_times) - 1) * 1e12 / (stamp - self._frame_times[0])
                )
            self.dropped += bool(self._fields[0])
            memoryview(self._jpeg).cast("B")[:len(frame.jpeg)] = frame.jpeg
            self._pose[:] = sample.right_controller_pose
            self._fields[:] = (
                len(frame.jpeg), stamp, int(sample.right_tracked),
                2 if saving else int(recording), int(sample.connected), int(sample.right_pose_valid),
                battery.percent if battery.percent is not None else -1,
                -1 if battery.charging is None else int(battery.charging),
                saved_episodes, capture_millifps,
            )
        finally:
            self._lock.release()
        return True


def capture_status_markdown(
    *, phase: int, tracked: bool, connected: bool, pose_valid: bool,
    battery: TrackerBatteryStatus, saved_episodes: int, capture_fps: float | None,
    output_dir: Path, repo_id: str, task: str, low_battery_percent: int,
) -> str:
    """生成大字状态面板；帧率为相机实收 FPS，已保存数仅含成功片段。"""
    if not connected:
        tracker_status = "异常（未连接）"
    elif not tracked:
        tracker_status = "异常（未追踪或数据过旧）"
    elif not pose_valid:
        tracker_status = "异常（位姿无效）"
    else:
        tracker_status = "正常（已连接、追踪正常、位姿有效）"
    battery_text = format_battery_status_markdown(battery, low_threshold_percent=low_battery_percent)
    fps_text = "等待采样" if capture_fps is None else f"{capture_fps:.2f} FPS"
    lines = [
        ("待录制", "录制中", "保存中")[phase],
        f"Vive Tracker 电量：{battery_text}",
        f"Vive Tracker 状态：{tracker_status}",
        f"已保存 episode：{saved_episodes} 条",
        f"相机采样帧率：{fps_text}",
        f"output-dir：{output_dir}",
        f"repo-id：{repo_id}",
        f"task：{task}",
    ]
    # TextDocument 不提供字号参数，使用一级标题将每行放大到约两倍正文大小。
    # 转义配置内容，避免任务或目录中的 Markdown 字符改变面板格式。
    def escape(text: str) -> str:
        """把多行配置和 Markdown 控制字符转换成可直接显示的文字。"""
        text = " ".join(text.splitlines())
        for char in "\\`*_{}[]<>()#!|":
            text = text.replace(char, "\\" + char)
        return text

    return "\n\n".join(f"# {escape(line)}" for line in lines)


def _preview_worker(
    jpeg, fields, pose, lock, stop, table_from_robot_base,
    output_dir: Path, repo_id: str, task: str, low_battery_percent: int,
) -> None:
    """在子进程连接 Rerun，只在复制共享槽时持锁。"""
    from handumi.scripts._mcap_preview import start_mcap_viewer

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    viewer = start_mcap_viewer(False, table_frame=True, table_from_robot_base=table_from_robot_base)
    if viewer is None:
        return
    try:
        while not stop.wait(0.04):
            with lock:
                (length, stamp, tracked, phase, connected, pose_valid,
                 percent, charging, saved_episodes, capture_millifps) = fields[:]
                if not length:
                    continue
                frame = bytes(memoryview(jpeg).cast("B")[:length])
                transform = np.asarray(pose[:], dtype=np.float32)
                fields[0] = 0
            sample = replace(ControllerPairSample.empty("vive"), right_tracked=bool(tracked),
                             right_device_controller_pose=transform)
            viewer.log_frame(
                stamp_ns=stamp, image=None, pose_sample=sample, jpeg_bytes=frame,
                status_markdown=capture_status_markdown(
                    phase=phase, tracked=bool(tracked), connected=bool(connected),
                    pose_valid=bool(pose_valid),
                    battery=TrackerBatteryStatus(
                        percent=None if percent < 0 else percent,
                        charging=None if charging < 0 else bool(charging),
                    ),
                    saved_episodes=saved_episodes,
                    capture_fps=None if capture_millifps < 0 else capture_millifps / 1000,
                    output_dir=output_dir, repo_id=repo_id, task=task,
                    low_battery_percent=low_battery_percent,
                ),
            )
    finally:
        viewer.disconnect()
