"""通过 Jetson GStreamer 单遍解码 MJPEG，同时写出 H.264 并回读 BGR。"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from fractions import Fraction
from io import FileIO
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from shutil import which
from subprocess import STDOUT, Popen, TimeoutExpired
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from lerobot.configs.video import RGBEncoderConfig

from handumi.dataset.umi_raw import FPS, MjpegAvi

log = logging.getLogger(__name__)
_TIMEOUT_S = 30
_TRACK_TIMESCALE = 15_360


def _is_jetson_orin() -> bool:
    """用设备树识别 Tegra234，限制 NVIDIA 专用探测的运行范围。"""
    try:
        compatible = Path("/proc/device-tree/compatible").read_bytes()
    except OSError:
        return False
    return b"nvidia,tegra234" in compatible.split(b"\0")


def _validate_jetson_video(path: Path, width: int, height: int, expected_frames: int) -> None:
    """解码检查 H.264 成品的格式、实际帧数与 30 FPS 时间轴。"""
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise RuntimeError("Jetson 输出缺少视频流")
            stream = container.streams.video[0]
            if (
                stream.codec_context.name != "h264"
                or (stream.width, stream.height, stream.pix_fmt) != (width, height, "yuv420p")
                or stream.average_rate != FPS
            ):
                raise RuntimeError("Jetson 输出的视频编码、尺寸或帧率不符")
            count = 0
            for index, frame in enumerate(container.decode(stream)):
                if (
                    frame.pts is None or frame.time_base is None
                    or abs(frame.pts * frame.time_base - Fraction(index, FPS)) > frame.time_base / 2
                ):
                    raise RuntimeError(f"Jetson 输出帧时间戳不符，帧 {index}")
                count += 1
    except av.error.FFmpegError as error:
        raise RuntimeError(f"无法校验 Jetson 视频：{error}") from error
    if count != expected_frames:
        raise RuntimeError(f"Jetson MP4 帧数 {count} 与相机表 {expected_frames} 不符")


class _JetsonUmiEncoder:
    """按录制标定尺寸配置同一批片段使用的 Jetson 管线。"""

    def __init__(self, executable: str, width: int, height: int, root: Path) -> None:
        """保存 GStreamer 路径、像素尺寸和本次转换共用的注册表路径。"""
        self.executable = executable
        self.width = width
        self.height = height
        self._registry = root / "gstreamer-registry.bin"
        self._bitrate = round(6_000_000 * width * height / (1920 * 1080))
        self._peak = round(self._bitrate * 1.2)

    def config(self) -> RGBEncoderConfig:
        """生成写入 LeRobot 视频元数据的实际编码设置。"""
        return RGBEncoderConfig(
            vcodec="h264", g=2, crf=None,
            extra_options={
                "encoder": "nvv4l2h264enc", "rate_control": "vbr",
                "bitrate": self._bitrate, "peak_bitrate": self._peak,
            },
        )

    def probe(self, root: Path) -> None:
        """用与正式转换相同的管线验证真实编解码和 BGR 回读。"""
        with TemporaryDirectory(dir=root, prefix="jetson-probe-") as staging:
            source = Path(staging) / "probe.avi"
            output = Path(staging) / "episode.mp4"
            image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            ok, jpeg = cv2.imencode(".jpg", image)
            if not ok:
                raise RuntimeError("无法生成 Jetson 探测帧")
            with MjpegAvi(source, width=self.width, height=self.height) as avi:
                for _ in range(3):
                    avi.append(jpeg.tobytes())
            count = sum(1 for _ in self.frames(source, output))
            if count != 3:
                raise RuntimeError(f"Jetson 探测要求 3 帧 BGR，实际收到 {count} 帧")
            _validate_jetson_video(output, self.width, self.height, count)

    def frames(self, video: Path, output: Path) -> Iterator[np.ndarray]:
        """产出有序 BGR 帧，并在同一管线成功退出时封口临时 MP4。"""
        root = output.parent
        # 固定文件名使数据集路径不会参与 GStreamer 管线语法解析。
        (root / "input.avi").symlink_to(video.resolve())
        details = root / "gstreamer.log"
        queue = ["queue", "max-size-buffers=6", "max-size-bytes=0", "max-size-time=0"]
        command = [
            self.executable, "-q", "-e", "filesrc", "location=input.avi",
            "!", "avidemux", "!", "jpegparse", "!", "nvv4l2decoder", "mjpeg=true",
            "!", "tee", "name=split",
            "split.", "!", *queue, "!", "nvvidconv",
            "!", "video/x-raw(memory:NVMM),format=NV12,colorimetry=bt709",
            "!", "nvv4l2h264enc", "profile=4", "iframeinterval=2", "idrinterval=2",
            "num-B-Frames=0", "control-rate=0", f"bitrate={self._bitrate}", f"peak-bitrate={self._peak}",
            # 固定时间基以匹配 PyAV 的 MP4 重封装，避免第三段起按混合时间基拼接。
            "!", "h264parse", "!", "mp4mux", f"trak-timescale={_TRACK_TIMESCALE}", "movie-timescale=3000",
            "!", "filesink", "location=episode.mp4", "sync=false",
            "split.", "!", *queue, "!", "nvvidconv", "!", "video/x-raw,format=BGRx",
            "!", "videoconvert", "!", f"video/x-raw,format=BGR,width={self.width},height={self.height}",
            "!", "fdsink", "sync=false",
        ]
        with details.open("wb") as log_file:
            read_fd, write_fd = os.pipe()
            with FileIO(read_fd, "rb") as pipe:
                try:
                    process = Popen(
                        [*command, f"fd={write_fd}"], cwd=root, pass_fds=(write_fd,),
                        stdout=log_file, stderr=STDOUT,
                        env={**os.environ, "GST_REGISTRY": str(self._registry)},
                    )
                finally:
                    os.close(write_fd)
                try:
                    yield from self._read_bgr(pipe)
                    if process.wait(timeout=_TIMEOUT_S) != 0:
                        with details.open("rb") as trace:
                            trace.seek(max(0, details.stat().st_size - 4096))
                            message = trace.read().decode(errors="replace").strip()
                        raise RuntimeError(f"Jetson GStreamer 子进程失败：{message}")
                except TimeoutExpired as error:
                    raise RuntimeError("等待 Jetson GStreamer 封口或退出超时") from error
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=2)
                        except TimeoutExpired:
                            process.kill()
                            process.wait()

    def _read_bgr(self, pipe: FileIO) -> Iterator[np.ndarray]:
        """读取定长 BGR 帧，处理 GStreamer 的四字节行对齐。"""
        row_bytes = self.width * 3
        stride = (row_bytes + 3) & ~3
        with DefaultSelector() as selector:
            selector.register(pipe, EVENT_READ)
            while True:
                data = np.empty((self.height, stride), dtype=np.uint8)
                pending = memoryview(data).cast("B")
                while pending:
                    if not selector.select(timeout=_TIMEOUT_S):
                        raise RuntimeError("读取 Jetson BGR 视频帧超时")
                    size = pipe.readinto(pending)
                    if not size:
                        if len(pending) != data.nbytes:
                            raise RuntimeError("Jetson GStreamer 返回了不完整的 BGR 帧")
                        return
                    pending = pending[size:]
                yield data[:, :row_bytes].reshape(self.height, self.width, 3)


def _select_jetson(policy: str, width: int, height: int, root: Path) -> _JetsonUmiEncoder | None:
    """在 Orin 上实际探测组合后端，按编码策略回退或报错。"""
    if policy == "cpu" or not _is_jetson_orin():
        return None
    try:
        executable = which("gst-launch-1.0")
        if executable is None:
            raise RuntimeError("找不到 gst-launch-1.0")
        encoder = _JetsonUmiEncoder(executable, width, height, root)
        encoder.probe(root)
    except (RuntimeError, OSError, ValueError, av.error.FFmpegError) as error:
        if policy == "gpu":
            raise RuntimeError(f"Jetson 硬件编解码探测失败：{error}") from error
        log.warning("Jetson 硬件编解码探测失败，回退到 PyAV 选择流程：%s", error)
        return None
    print("视频后端：Jetson GStreamer 硬解 + NVENC 硬编。", flush=True)
    return encoder
