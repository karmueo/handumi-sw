"""通过独立进程显示最新原生 JPEG 和 Vive 追踪。"""

from __future__ import annotations

import multiprocessing as mp
import signal
from dataclasses import replace
from typing import Self

import numpy as np

from handumi.cameras.v4l2 import MjpegFrame
from handumi.tracking.base import ControllerPairSample
from handumi.tracking.vive import ViveTrackingProvider


class RawPreview:
    """一个可覆盖的共享内存槽，采集端从不等待预览。"""

    def __init__(self, capacity: int, *, table_from_robot_base: np.ndarray | None = None) -> None:
        """按驱动最大缓冲长度分配内存，并启动 Rerun 发布进程。"""
        context = mp.get_context("spawn")
        self._jpeg = context.RawArray("B", capacity)
        self._fields = context.RawArray("q", 4)
        self._pose = context.RawArray("d", 7)
        self._lock = context.Lock()
        self._stop = context.Event()
        self._next_time_ns = 0
        self.dropped = 0
        self._process = context.Process(target=_preview_worker, args=(
            self._jpeg, self._fields, self._pose, self._lock, self._stop, table_from_robot_base,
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

    def put(self, frame: MjpegFrame, tracker: ViveTrackingProvider, recording: bool) -> bool:
        """以最多 10 Hz 尝试替换最新画面，锁忙时直接跳过。"""
        if frame.capture_time_ns < self._next_time_ns:
            return False
        self._next_time_ns = frame.capture_time_ns + 100_000_000
        if not self._process.is_alive() or not self._lock.acquire(False):
            self.dropped += 1
            return False
        try:
            sample = tracker.latest()
            self.dropped += bool(self._fields[0])
            memoryview(self._jpeg).cast("B")[:len(frame.jpeg)] = frame.jpeg
            self._pose[:] = sample.right_controller_pose
            self._fields[:] = (len(frame.jpeg), frame.capture_time_ns, int(sample.right_tracked),
                               int(recording))
        finally:
            self._lock.release()
        return True


def _preview_worker(jpeg, fields, pose, lock, stop, table_from_robot_base) -> None:
    """在子进程连接 Rerun，只在复制共享槽时持锁。"""
    from handumi.scripts._mcap_preview import start_mcap_viewer

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    viewer = start_mcap_viewer(False, table_frame=True, table_from_robot_base=table_from_robot_base)
    if viewer is None:
        return
    try:
        while not stop.wait(0.04):
            with lock:
                length, stamp, tracked, recording = fields[:]
                if not length:
                    continue
                frame = bytes(memoryview(jpeg).cast("B")[:length])
                transform = np.asarray(pose[:], dtype=np.float32)
                fields[0] = 0
            sample = replace(ControllerPairSample.empty("vive"), right_tracked=bool(tracked),
                             right_device_controller_pose=transform)
            viewer.log_frame(
                stamp_ns=stamp, image=None, pose_sample=sample, jpeg_bytes=frame,
                status_markdown="录制中" if recording else "待录制",
            )
    finally:
        viewer.disconnect()
