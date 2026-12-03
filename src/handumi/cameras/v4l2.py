"""通过 Linux V4L2 读取原生 MJPEG、驱动帧号和单调时间戳。"""

from __future__ import annotations

import ctypes as c
import fcntl
import mmap
import os
import select
import sys
import time
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from typing import Self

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


@dataclass(frozen=True, slots=True)
class MjpegFrame:
    """持有已归还内核缓冲的 JPEG 字节，时间单位为单调时钟纳秒。"""

    jpeg: bytes
    capture_time_ns: int
    sequence: int
    received_time_ns: int


class V4L2MjpegCamera:
    """独占打开并管理一台单平面 Linux MJPEG 相机。"""

    def __init__(self, device: str | int, width: int, height: int, fps: int = 30) -> None:
        """保存 V4L2 设备和请求模式，进入上下文时开始流式采集。"""
        self.device = f"/dev/video{device}" if isinstance(device, int) else device
        self.width, self.height, self.fps = width, height, fps
        self._resources = ExitStack()
        self._maps: list[mmap.mmap] = []
        self._timestamp_source: str | None = None
        self._fd = -1

    def __enter__(self) -> Self:
        """配置真实分辨率和帧率，再映射并启动驱动缓冲。"""
        if sys.platform != "linux" or c.sizeof(c.c_void_p) != 8:
            raise OSError("原始录制需要 64 位 Linux V4L2")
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
