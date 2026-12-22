"""通过 Linux V4L2 读取原生 MJPEG、驱动帧号和单调时间戳。"""

from __future__ import annotations

import ctypes as c
import errno
import fcntl
import mmap
import os
import select
import sys
import threading
import time
from collections import deque
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from typing import Self

import cv2
import numpy as np

from handumi.cameras.base import CameraDevice, CameraFrameUnavailable, CameraSample

# Linux 单平面 VIDEO_CAPTURE / MMAP 的 UAPI 常量。
_CAPTURE, _MMAP = 1, 1
_MJPG = int.from_bytes(b"MJPG", "little")
_U32 = c.c_uint32


class _FormatData(c.Union):
    """格式联合体与内核指针同对齐，首字段覆盖 pix 格式。"""

    _fields_ = [("words", _U32 * 50), ("alignment", c.c_void_p)]


class _Format(c.Structure):
    """VIDIOC_S_FMT 的单平面格式参数。"""

    _fields_ = [("type", _U32), ("data", _FormatData)]


class _StreamParameters(c.Structure):
    """VIDIOC_S_PARM 的采集帧周期参数。"""

    _fields_ = [("type", _U32), ("words", _U32 * 50)]


class _RequestBuffers(c.Structure):
    """VIDIOC_REQBUFS 的缓冲分配参数。"""

    _fields_ = [(name, _U32) for name in ("count", "type", "memory", "capabilities", "flags")]


class _BufferLocation(c.Union):
    """单平面 MMAP 偏移及内核 UAPI 对齐。"""

    _fields_ = [("offset", _U32), ("alignment", c.c_ulong)]


class _Buffer(c.Structure):
    """VIDIOC_QUERYBUF、QBUF、DQBUF 共用的内核结构。"""

    _fields_ = [
        *((name, _U32) for name in ("index", "type", "bytesused", "flags", "field")),
        ("seconds", c.c_long), ("microseconds", c.c_long), ("timecode", _U32 * 4),
        ("sequence", _U32), ("memory", _U32), ("location", _BufferLocation),
        ("length", _U32), ("reserved2", _U32), ("reserved", _U32),
    ]


def _ioctl(fd: int, number: int, data: c.Structure | c.Array | c.c_uint32, direction: int = 3) -> None:
    """调用 Linux x86_64/AArch64 通用编号规则的 V4L2 ioctl。"""
    request = (direction << 30) | (c.sizeof(data) << 16) | (ord("V") << 8) | number
    fcntl.ioctl(fd, request, data, True)


class _Control(c.Structure):
    """VIDIOC_G_CTRL 和 VIDIOC_S_CTRL 使用的控件编号与有符号整数值。"""

    _fields_ = [("id", _U32), ("value", c.c_int32)]


@dataclass(frozen=True, slots=True)
class V4L2Controls:
    """手动曝光时间（微秒）、驱动增益值和白平衡色温（K），未指定的参数保持原状。"""

    exposure_us: int | None = None
    gain: int | None = None
    white_balance_k: int | None = None

    def __post_init__(self) -> None:
        """检查整数范围及 V4L2 绝对曝光时间的 100 微秒步长。"""
        for name, value in (
            ("exposure_us", self.exposure_us),
            ("gain", self.gain),
            ("white_balance_k", self.white_balance_k),
        ):
            if value is not None and (type(value) is not int or not 0 <= value <= 0x7FFFFFFF):
                raise ValueError(f"{name} 必须为非负的 32 位有符号整数")
        if self.exposure_us is not None and (not self.exposure_us or self.exposure_us % 100):
            raise ValueError("exposure_us 必须是 100 的正整数倍（微秒）")
        if self.white_balance_k == 0:
            raise ValueError("white_balance_k 必须为正整数（K）")

    def apply(self, fd: int) -> None:
        """在采集设备上关闭相关自动控制，写入并回读全部指定值，不一致时终止采集。"""
        # linux/v4l2-controls.h 中用户类与相机类控件的起始编号。
        user, camera = 0x00980900, 0x009A0900
        modes: list[tuple[str, int, int]] = []
        values: list[tuple[str, int, int]] = []
        if self.exposure_us is not None:
            modes.append(("手动曝光", camera + 1, 1))
            values.append(("exposure_us（单位 100 微秒）", camera + 2, self.exposure_us // 100))
        if self.gain is not None:
            # 部分 UVC 相机由曝光模式控制增益，没有独立的自动增益开关。
            try:
                _ioctl(fd, 27, _Control(user + 18))
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    raise OSError(f"无法查询 V4L2 自动增益：{exc}") from exc
            else:
                modes.append(("自动增益", user + 18, 0))
            values.append(("gain", user + 19, self.gain))
        if self.white_balance_k is not None:
            modes.append(("自动白平衡", user + 12, 0))
            values.append(("white_balance_k", user + 26, self.white_balance_k))

        controls = modes + values
        for name, cid, target in controls:
            try:
                _ioctl(fd, 28, _Control(cid, target))
            except OSError as exc:
                raise OSError(f"无法设置 V4L2 {name}={target}：{exc}") from exc
        for name, cid, target in controls:
            actual = _Control(cid)
            try:
                _ioctl(fd, 27, actual)
            except OSError as exc:
                raise OSError(f"无法回读 V4L2 {name}：{exc}") from exc
            if actual.value != target:
                raise OSError(f"V4L2 {name} 设置失败，期望 {target}，回读 {actual.value}")


@dataclass(frozen=True, slots=True)
class MjpegFrame:
    """持有已归还内核缓冲的 JPEG 字节，时间单位为单调时钟纳秒。"""

    jpeg: bytes
    capture_time_ns: int
    sequence: int
    received_time_ns: int


@dataclass(frozen=True, slots=True)
class V4L2CameraSample:
    """供增量消费的 V4L2 原生 MJPEG 样本，使用 1-based 单调帧序号。"""

    jpeg: bytes
    capture_time_ns: int
    sequence: int
    received_time_ns: int
    driver_sequence: int


def is_v4l2_supported() -> bool:
    """返回当前运行时是否支持 64 位 Linux V4L2 UAPI 采集。"""
    return sys.platform == "linux" and c.sizeof(c.c_void_p) == 8


class V4L2MjpegCamera:
    """独占打开并管理一台单平面 Linux MJPEG 相机。"""

    def __init__(
        self, device: str | int, width: int, height: int, fps: int = 30,
        *, controls: V4L2Controls = V4L2Controls(),
    ) -> None:
        """保存设备、视频模式和手动参数，进入上下文时应用设置并开流。"""
        self.device = f"/dev/video{device}" if isinstance(device, int) else device
        self.width, self.height, self.fps = width, height, fps
        self.controls = controls
        self._resources = ExitStack()
        self._maps: list[mmap.mmap] = []
        self._timestamp_source: str | None = None
        self._fd = -1

    def __enter__(self) -> Self:
        """设置视频模式并核对手动参数，再映射缓冲并启动采集。"""
        if not is_v4l2_supported():
            raise OSError("V4L2 采集需要 64 位 Linux")
        with ExitStack() as resources:
            fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)
            resources.callback(os.close, fd)
            cap = (_U32 * 26)()
            _ioctl(fd, 0, cap, 2)
            capabilities = cap[22] if cap[21] & 0x80000000 else cap[21]
            if capabilities & 0x04000001 != 0x04000001:
                raise OSError("相机需要支持单平面 V4L2 VIDEO_CAPTURE 和 STREAMING")
            fmt = _Format(type=_CAPTURE)
            mode = (self.width, self.height, _MJPG)
            fmt.data.words[:3] = mode
            _ioctl(fd, 5, fmt)
            if tuple(fmt.data.words[:3]) != mode:
                raise OSError(f"相机未接受 {self.width}x{self.height} MJPG 模式")
            params = _StreamParameters(type=_CAPTURE)
            params.words[2:4] = (1, self.fps)
            _ioctl(fd, 22, params)
            numerator, denominator = params.words[2:4]
            if not numerator or abs(denominator / numerator - self.fps) > 0.5:
                raise OSError(f"相机未接受 {self.fps} FPS 模式")
            self.controls.apply(fd)
            req = _RequestBuffers(count=8, type=_CAPTURE, memory=_MMAP)
            _ioctl(fd, 8, req)
            if req.count < 2:
                raise OSError("相机提供的 MMAP 缓冲少于两帧")
            maps = []
            for index in range(req.count):
                buffer = _Buffer(index=index, type=_CAPTURE, memory=_MMAP)
                _ioctl(fd, 9, buffer)
                mapping = mmap.mmap(fd, buffer.length, offset=buffer.location.offset)
                resources.callback(mapping.close)
                maps.append(mapping)
                _ioctl(fd, 15, buffer)
            _ioctl(fd, 18, _U32(_CAPTURE), 1)
            resources.callback(self._stream_off, fd)
            self._resources = resources.pop_all()
            self._maps = maps
            self._fd = fd
            self._timestamp_source = None
        return self

    @property
    def buffer_capacity(self) -> int:
        """返回驱动缓冲的最大字节数，供预览预分配内存。"""
        return max(map(len, self._maps))

    @property
    def timestamp_source(self) -> str | None:
        """返回首帧确认的取戳点（帧结束 eof 或曝光开始 soe）。"""
        return self._timestamp_source

    @staticmethod
    def _stream_off(fd: int) -> None:
        """拔掉 USB 后仍继续释放所有用户态映射和文件描述符。"""
        with suppress(OSError):
            _ioctl(fd, 19, _U32(_CAPTURE), 1)

    def __exit__(self, *exc: object) -> None:
        """停止流并释放设备。"""
        self._resources.close()
        self._maps.clear()
        self._fd = -1

    def read(self, timeout_s: float = 0.05) -> MjpegFrame | None:
        """等待至多给定秒数，复制原始 JPEG 后立即归还驱动缓冲。"""
        if not select.select([self._fd], [], [], timeout_s)[0]:
            return None
        buffer = _Buffer(type=_CAPTURE, memory=_MMAP)
        try:
            _ioctl(self._fd, 17, buffer)
        except BlockingIOError:
            return None
        try:
            received = time.monotonic_ns()
            if buffer.flags & 0x40:
                raise OSError(f"V4L2 报告帧 {buffer.sequence} 损坏")
            if buffer.flags & 0xE000 != 0x2000:
                raise OSError("相机未提供 CLOCK_MONOTONIC 时间戳")
            source = {0: "eof", 0x10000: "soe"}.get(buffer.flags & 0x70000)
            if source is None or self._timestamp_source not in (None, source):
                raise OSError("相机时间戳来源无效或发生变化")
            self._timestamp_source = source
            stamp = buffer.seconds * 1_000_000_000 + buffer.microseconds * 1000
            if buffer.index >= len(self._maps) or stamp <= 0:
                raise OSError("驱动返回了无效的采集时间或缓冲下标")
            mapping = self._maps[buffer.index]
            if not 0 < buffer.bytesused <= len(mapping):
                raise OSError("驱动返回了无效的 MJPEG 长度")
            return MjpegFrame(mapping[:buffer.bytesused], stamp, buffer.sequence, received)
        finally:
            _ioctl(self._fd, 15, buffer)


class V4L2MjpegCameraDevice(CameraDevice):
    """在后台线程持续读取 V4L2 MJPEG 帧，并提供增量和按时间解码采样接口。"""

    def __init__(
        self,
        device: str | int,
        width: int,
        height: int,
        fps: int = 30,
        *,
        buffer_size: int = 64,
        controls: V4L2Controls = V4L2Controls(),
    ) -> None:
        """保存设备、手动参数和缓冲容量，连接后启动后台采集线程。"""
        self.device = device
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.controls = controls
        self._samples: deque[V4L2CameraSample] = deque(maxlen=max(8, int(buffer_size)))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera: V4L2MjpegCamera | None = None
        self._sequence = 0  # 1-based 单调递增序号，避开内核 sequence=0 与 32 位回绕问题。
        self._timestamp_source: str | None = None
        self._state = "closed"
        self._error: BaseException | None = None
        self._decoded_cache: CameraSample | None = None

    @property
    def output_width(self) -> int:
        """返回输出图像宽度（像素）。"""
        return self.width

    @property
    def output_height(self) -> int:
        """返回输出图像高度（像素）。"""
        return self.height

    @property
    def status(self) -> str:
        """返回 closed、waiting、streaming 或 error。"""
        with self._lock:
            return self._state

    @property
    def timestamp_source(self) -> str | None:
        """返回驱动确认的时间戳来源（eof 或 soe），未收到首帧前为 None。"""
        with self._lock:
            return self._timestamp_source

    @property
    def error(self) -> BaseException | None:
        """返回后台读取线程捕获到的异常（若有）。"""
        with self._lock:
            return self._error

    def connect(self) -> None:
        """打开 V4L2 设备并应用手动参数，成功后启动后台读帧线程。"""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("V4L2 相机后台读取线程仍在运行")
        if self._camera is not None:
            raise RuntimeError("V4L2 相机尚未断开连接")

        camera = V4L2MjpegCamera(
            self.device, self.width, self.height, self.fps, controls=self.controls
        )
        camera.__enter__()
        with self._lock:
            self._samples.clear()
            self._sequence = 0
            self._timestamp_source = None
            self._state = "waiting"
            self._error = None
            self._decoded_cache = None
            self._camera = camera
        self._stop.clear()
        thread = threading.Thread(
            target=self._read_loop,
            name=f"handumi_v4l2_{self.device}",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _read_loop(self) -> None:
        """持续从内核缓冲读取 MJPEG 帧，写入增量队列。"""
        camera = self._camera
        if camera is None:
            return
        try:
            while not self._stop.is_set():
                frame = camera.read(timeout_s=0.05)
                if frame is None:
                    continue
                with self._lock:
                    self._sequence += 1
                    self._timestamp_source = camera.timestamp_source
                    self._state = "streaming"
                    self._samples.append(
                        V4L2CameraSample(
                            jpeg=frame.jpeg,
                            capture_time_ns=frame.capture_time_ns,
                            sequence=self._sequence,
                            received_time_ns=frame.received_time_ns,
                            driver_sequence=frame.sequence,
                        )
                    )
        except BaseException as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._error = exc
                    self._state = "error"

    def _check_readable_locked(self) -> None:
        """在持锁时检查采集状态，优先报告后台线程错误。"""
        if self._error is not None:
            raise RuntimeError(f"V4L2 相机采集线程失败：{self._error}") from self._error
        if self._stop.is_set() or (self._state == "closed" and self._camera is None):
            raise RuntimeError("V4L2 camera is not connected.")

    def samples_since(self, after_sequence: int = 0) -> list[V4L2CameraSample]:
        """返回序号大于 ``after_sequence`` 的原始样本；若未连接或后台出错则抛异常。"""
        with self._lock:
            self._check_readable_locked()
            return [sample for sample in self._samples if sample.sequence > after_sequence]

    def sample_at(
        self,
        target_time_ns: int | None = None,
        *,
        after_sequence: int | None = None,
        timeout_s: float | None = None,
    ) -> CameraSample:
        """按单调驱动时间戳选取最近帧并按需解码为 RGB；超时无帧抛出 CameraFrameUnavailable。"""
        with self._lock:
            default_wait = 1.5 if self._sequence == 0 else 0.25
        deadline = time.monotonic() + (default_wait if timeout_s is None else float(timeout_s))
        while True:
            with self._lock:
                self._check_readable_locked()
                samples = tuple(self._samples)
            if samples:
                break
            if time.monotonic() >= deadline:
                raise CameraFrameUnavailable(
                    f"Camera {self.device!r} produced no timestamped frame."
                )
            time.sleep(0.005)

        if after_sequence is not None:
            newer = tuple(sample for sample in samples if sample.sequence > after_sequence)
            if newer:
                samples = newer
        chosen = (
            samples[-1]
            if target_time_ns is None
            else min(samples, key=lambda sample: abs(sample.capture_time_ns - target_time_ns))
        )
        with self._lock:
            cached = self._decoded_cache
            if cached is not None and cached.sequence == chosen.sequence:
                return cached
        bgr = cv2.imdecode(np.frombuffer(chosen.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"无法解码 V4L2 相机帧 {chosen.driver_sequence}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        decoded = CameraSample(
            image=rgb,
            capture_time_ns=chosen.capture_time_ns,
            sequence=chosen.sequence,
        )
        with self._lock:
            self._decoded_cache = decoded
        return decoded

    def async_read(self) -> np.ndarray:
        """返回最近一帧 RGB 图像。"""
        return self.sample_at().image

    def disconnect(self) -> None:
        """先等待读帧线程停止，再关闭 V4L2 设备并释放 mmap 缓冲。"""
        with self._lock:
            self._state = "closed"
            self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
            if thread.is_alive():
                raise TimeoutError("V4L2 相机后台读取线程尚未退出，无法安全释放设备")
            self._thread = None
        camera = self._camera
        if camera is not None:
            self._camera = None
            camera.__exit__(None, None, None)
        with self._lock:
            self._samples.clear()
            self._decoded_cache = None
