"""通过原生 libsurvive 采集单台 Vive Tracker 位姿与电量，提供严格时间插值。"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from handumi.robots.utils import pose_mul
from handumi.tracking._libsurvive import LibsurviveBackend, survive_pose_to_pose7
from handumi.tracking.base import ControllerPairSample, apply_tcp_calibration_pose7
from handumi.tracking.battery import TrackerBatteryStatus
from handumi.tracking.lighthouse import LightBatch

_POSE_STALE_NS = 50_000_000  # 超过 50 ms 无新有效位姿时写入无效样本阻断跨缺口插值。
_LATEST_MAX_AGE_NS = 100_000_000  # latest() 中超过 100 ms 的样本不再视为有效。
_INTERP_MAX_GAP_NS = 50_000_000  # sample_at() 仅在相邻有效样本间隔 <= 50 ms 时插值。


class LighthouseDrainError(RuntimeError):
    """报告光扫缓冲溢出或线程故障，同时移交仍可保存的诊断窗口。"""

    def __init__(self, message: str, batches: list[LightBatch]) -> None:
        """保存已从队列取出的窗口，调用方无需重试读取。"""
        super().__init__(message)
        self.batches = batches


class ViveTrackingProvider:
    """通过 libsurvive 绑定单台 Vive Tracker；serial 为空时自动绑定唯一接入设备。"""

    device = "vive"

    def __init__(
        self,
        serial: str | None,
        calibration,
        *,
        rate_hz: float = 100,
        backend=None,
        configfile: str | Path | None = None,
        frame_file: str | Path | None = None,
        lock_scene: bool = False,
        verbosity: int = 0,
        lighthouse_diagnostics: bool = False,
    ) -> None:
        """保存设备绑定、TCP 标定与 libsurvive 配置；构造时不会连接硬件。"""
        if rate_hz <= 0:
            raise ValueError("需要正采样率")
        self.serial = (serial or "").strip()
        self.calibration = calibration
        self.rate_hz = rate_hz
        self.backend = backend
        self.configfile = Path(configfile) if configfile is not None else None
        self.frame_file = Path(frame_file) if frame_file is not None else None
        # 加载原生桌面帧时必须锁定 globalscenesolver，防止世界系漂移破坏桌面原点。
        self.lock_scene = bool(lock_scene) or (self.frame_file is not None)
        self.verbosity = int(verbosity)
        self.lighthouse_diagnostics = lighthouse_diagnostics
        self._light_batches: deque[LightBatch] = deque(maxlen=80)
        self._light_overflow = False
        self._history: deque[ControllerPairSample] = deque(maxlen=2000)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self._workspace = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
        self._battery = TrackerBatteryStatus(serial=self.serial)

    def set_workspace_from_device_pose(self, pose) -> None:
        """启动前固定桌面变换；采集期间拒绝更换，防止同段坐标系变化。"""
        if self._thread is not None:
            raise RuntimeError("采集期间不能更换桌面标定")
        pose = np.asarray(pose, dtype=np.float32)
        if (
            pose.shape != (7,)
            or not np.isfinite(pose).all()
            or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-5)
        ):
            raise ValueError("桌面变换必须是有限且单位四元数的 pose7")
        identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
        if self.frame_file is not None and not np.allclose(pose, identity, atol=1e-6):
            raise ValueError("已加载原生桌面帧文件，禁止再叠加额外的桌面 workspace 变换")
        self._workspace = pose.copy()

    def _in_workspace(self, sample: ControllerPairSample) -> ControllerPairSample:
        """从原始设备样本派生桌面锚点和 TCP，无效样本也保留桌面变换。"""
        sample = replace(sample, workspace_from_device_pose=self._workspace.copy())
        if not sample.right_tracked:
            return sample
        anchor = pose_mul(self._workspace, sample.right_device_controller_pose).astype(
            np.float32
        )
        _, tcp = apply_tcp_calibration_pose7(
            sample.left_controller_pose, anchor, self.calibration
        )
        return replace(sample, right_controller_pose=anchor, right_tcp_pose=tcp)

    def battery(self) -> TrackerBatteryStatus:
        """返回最近一次收到的 Tracker 电池状态；尚未上报时 percent/charging 为 None。"""
        with self._lock:
            return self._battery

    def start(self) -> None:
        """在专用后台线程中打开并运行 libsurvive 会话；启动失败直接抛出异常。"""
        if self._thread is not None:
            raise RuntimeError("Tracker 已启动")
        if self.backend is None:
            self.backend = LibsurviveBackend()

        self._stop.clear()
        self.error = None
        with self._lock:
            self._history.clear()
            self._light_batches.clear()
            self._light_overflow = False
            self._battery = TrackerBatteryStatus(serial=self.serial)

        started = threading.Event()
        start_error: list[BaseException] = []
        thread = threading.Thread(
            target=self._run,
            args=(started, start_error),
            daemon=True,
            name="handumi-vive-libsurvive",
        )
        self._thread = thread
        thread.start()
        started.wait()
        if start_error:
            thread.join(timeout=2)
            self._thread = None
            raise start_error[0]

    def _run(
        self,
        started: threading.Event,
        start_error: list[BaseException],
    ) -> None:
        """在同一线程内执行 open/step/close，发布精确时间戳位姿与电量状态。"""
        opened = False
        try:
            assert self.backend is not None
            open_kwargs: dict[str, object] = {
                "configfile": self.configfile,
                "lock_scene": self.lock_scene,
                "verbosity": self.verbosity,
            }
            if self.frame_file is not None:
                open_kwargs["frame_file"] = self.frame_file
            self.backend.open(self.serial, **open_kwargs)
            opened = True
            if self.lighthouse_diagnostics:
                last_light_ns = self.backend.read_lighthouse().end_ns
        except BaseException as exc:
            start_error.append(exc)
            try:
                if opened:
                    self.backend.close()
            finally:
                started.set()
            return

        started.set()
        invalid_interval_ns = max(1, round(1e9 / self.rate_hz))
        last_pose_sequence = 0
        last_valid_ns = 0
        last_stamp_ns = 0
        last_invalid_emit_ns = 0

        try:
            while not self._stop.is_set():
                step = self.backend.step()
                now_ns = time.monotonic_ns()
                if self.lighthouse_diagnostics and now_ns - last_light_ns >= 50_000_000:
                    last_light_ns = self._collect_lighthouse()

                if step.battery_valid:
                    battery_status = TrackerBatteryStatus(
                        percent=step.battery_percent,
                        charging=step.battery_charging,
                        updated_at_ns=now_ns,
                        serial=step.serial or self.serial,
                    )
                    with self._lock:
                        self._battery = battery_status

                emitted = False
                if step.pose_valid and step.pose_sequence > last_pose_sequence:
                    anchor = survive_pose_to_pose7(step.pos, step.quat_wxyz)
                    stamp = step.pose_monotonic_ns if step.pose_monotonic_ns > 0 else now_ns
                    if stamp <= last_stamp_ns:
                        stamp = last_stamp_ns + 1
                    device_time_ns = (
                        round(step.device_time_s * 1e9)
                        if np.isfinite(step.device_time_s) and step.device_time_s >= 0
                        else 0
                    )
                    empty = ControllerPairSample.empty("vive")
                    left_tcp, right_tcp = apply_tcp_calibration_pose7(
                        empty.left_controller_pose, anchor, self.calibration
                    )
                    sample = replace(
                        empty,
                        right_controller_pose=anchor,
                        right_device_controller_pose=anchor.copy(),
                        left_tcp_pose=left_tcp,
                        right_tcp_pose=right_tcp,
                        right_tracked=True,
                        right_device_tracked=True,
                        right_pose_valid=True,
                        device_time_ns=device_time_ns,
                        pc_monotonic_ns=stamp,
                        aligned_time_ns=stamp,
                        clock_synced=True,
                        connected=True,
                        streaming=True,
                        sequence=step.pose_sequence,
                    )
                    with self._lock:
                        self._history.append(sample)
                    last_pose_sequence = step.pose_sequence
                    last_valid_ns = now_ns
                    last_stamp_ns = stamp
                    last_invalid_emit_ns = now_ns
                    emitted = True
                elif (
                    not step.pose_valid
                    or not step.connected
                    or (now_ns - last_valid_ns) > _POSE_STALE_NS
                ):
                    if (now_ns - last_invalid_emit_ns) >= invalid_interval_ns:
                        stamp = max(now_ns, last_stamp_ns + 1)
                        sample = replace(
                            ControllerPairSample.empty("vive"),
                            connected=step.connected,
                            right_device_tracked=step.connected,
                            right_pose_valid=False,
                            right_tracked=False,
                            streaming=step.connected,
                            clock_synced=True,
                            pc_monotonic_ns=stamp,
                            aligned_time_ns=stamp,
                            sequence=last_pose_sequence,
                        )
                        with self._lock:
                            self._history.append(sample)
                        last_stamp_ns = stamp
                        last_invalid_emit_ns = now_ns
                        emitted = True

                if not emitted:
                    self._stop.wait(0.001)
        except Exception as exc:
            self.error = exc
        finally:
            if opened and self.backend is not None:
                try:
                    try:
                        if self.lighthouse_diagnostics:
                            self._collect_lighthouse()
                    finally:
                        self.backend.close()
                except Exception as close_exc:
                    if self.error is None:
                        self.error = close_exc

    def _collect_lighthouse(self) -> int:
        """在轮询线程中移交光扫窗口，返回读取时的主机单调纳秒。"""
        batch = self.backend.read_lighthouse()
        with self._lock:
            if len(self._light_batches) == self._light_batches.maxlen:
                self._light_overflow = True
            self._light_batches.append(batch)
        return batch.end_ns

    def drain_lighthouse(self, *, discard: bool = False) -> list[LightBatch]:
        """取走光扫窗口，出错时由 LighthouseDrainError 携带现存窗口，待机可丢弃历史。"""
        with self._lock:
            batches = list(self._light_batches)
            self._light_batches.clear()
            overflow, self._light_overflow = self._light_overflow, False
        if discard:
            return []
        if overflow:
            raise LighthouseDrainError("Lighthouse 光扫写入过慢，诊断窗口缓冲区已溢出", batches)
        if self.error is not None:
            raise LighthouseDrainError("Vive 采集线程失败", batches) from self.error
        return batches

    def latest(self) -> ControllerPairSample:
        """返回最近观测；超过 100 ms 的观测不再视为有效。"""
        with self._lock:
            sample = (
                self._history[-1]
                if self._history
                else ControllerPairSample.empty("vive")
            )
        if self.error or time.monotonic_ns() - sample.pc_monotonic_ns > _LATEST_MAX_AGE_NS:
            sample = replace(sample, right_tracked=False, right_pose_valid=False)
        return self._in_workspace(sample)

    def samples_since(self, after_sequence: int = 0) -> list[ControllerPairSample]:
        """按顺序返回序号大于 ``after_sequence`` 的原始有效追踪样本。"""
        if self.error is not None:
            raise RuntimeError("Vive 采集线程失败") from self.error
        with self._lock:
            return [
                sample
                for sample in self._history
                if sample.right_tracked and sample.sequence > after_sequence
            ]

    def events_since(self, after_time_ns: int) -> list[ControllerPairSample]:
        """读取单调时间在游标之后的所有观测，包括失效事件。"""
        samples = []
        with self._lock:
            for sample in reversed(self._history):
                if sample.pc_monotonic_ns <= after_time_ns:
                    break
                samples.append(sample)
        samples.reverse()
        return samples

    def interpolate_between(
        self, a: ControllerPairSample, b: ControllerPairSample, target_time_ns: int,
    ) -> ControllerPairSample:
        """以有效括点插值，应用与在线采集相同的桌面及 TCP 变换。"""
        gap = b.pc_monotonic_ns - a.pc_monotonic_ns
        if (
            not a.right_tracked or not b.right_tracked or not 0 < gap <= _INTERP_MAX_GAP_NS
            or not a.pc_monotonic_ns <= target_time_ns <= b.pc_monotonic_ns
        ):
            return self._in_workspace(ControllerPairSample.empty("vive"))
        fraction = (target_time_ns - a.pc_monotonic_ns) / gap
        pa, pb = a.right_device_controller_pose, b.right_device_controller_pose
        rotation = Slerp([0, 1], Rotation.from_quat([pa[3:], pb[3:]]))(
            [fraction]
        ).as_quat()[0]
        anchor = np.r_[
            pa[:3] * (1 - fraction) + pb[:3] * fraction, rotation
        ].astype(np.float32)
        return self._in_workspace(replace(
            a, right_controller_pose=anchor, right_device_controller_pose=anchor.copy(),
            aligned_time_ns=target_time_ns, pc_monotonic_ns=target_time_ns,
        ))

    def sample_at(self, target_time_ns: int) -> ControllerPairSample:
        """仅在两端有效且间隔不超过 50 ms 时插值，禁止外推。"""
        with self._lock:
            history = list(self._history)
        for a, b in zip(history, history[1:]):
            if a.pc_monotonic_ns <= target_time_ns <= b.pc_monotonic_ns:
                return self.interpolate_between(a, b, target_time_ns)
        return self._in_workspace(ControllerPairSample.empty("vive"))

    def stop(self) -> None:
        """停止采集线程并等待其释放 libsurvive 会话。"""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
