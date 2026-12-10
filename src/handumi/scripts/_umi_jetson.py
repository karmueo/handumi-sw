"""使用 Jetson GStreamer 转码 MJPEG、回读 BGR 并校验 H.264 视频。"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from fractions import Fraction
from io import FileIO
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from shutil import which
from subprocess import STDOUT, Popen, TimeoutExpired
from tempfile import TemporaryDirectory
from time import monotonic

import av
import cv2
import numpy as np
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.compute_stats import auto_downsample_height_width, get_feature_stats, sample_indices

from handumi.dataset.umi_raw import FPS, MjpegAvi

log = logging.getLogger(__name__)
_TIMEOUT_S = 30
_TRACK_TIMESCALE = 15_360
_ENCODE_PROGRESS = re.compile(r"^encoded \([^)]+\): (\d+) ")


def _is_jetson_orin() -> bool:
    """用设备树识别 Tegra234，限制 NVIDIA 专用探测的运行范围。"""
    try:
        compatible = Path("/proc/device-tree/compatible").read_bytes()
    except OSError:
        return False
    return b"nvidia,tegra234" in compatible.split(b"\0")


def _mark_jpeg_range(path: Path) -> None:
    """保留 Jetson 编码的像素和时间轴，将 JPEG 全范围、BT.601 矩阵同时写入 SPS 和 MP4。"""
    marked = path.with_suffix(".full.mp4")
    with av.open(str(path)) as source, av.open(str(marked), "w") as target:
        if not source.streams.video or source.streams.video[0].codec_context.name != "h264":
            raise RuntimeError("Jetson 输出缺少 H.264 视频流")
        stream = source.streams.video[0]
        output = target.add_stream_from_template(stream)
        # 只修改码流头，不重新编码。初始化过滤器后需恢复原时间基，避免合并片段时漂移。
        metadata = av.bitstream.BitStreamFilterContext(
            "h264_metadata=video_full_range_flag=1:matrix_coefficients=6:colour_primaries=1:transfer_characteristics=1",
            stream, output,
        )
        output.time_base = stream.time_base
        output.codec_context.color_range = 2  # AVCOL_RANGE_JPEG
        output.codec_context.colorspace = 6  # AVCOL_SPC_SMPTE170M，即 BT.601 矩阵
        output.codec_context.color_primaries = 1
        output.codec_context.color_trc = 1
        for packet in source.demux(stream):
            for filtered in metadata.filter(packet):
                filtered.stream = output
                target.mux(filtered)
    marked.replace(path)


def _finalize_jetson_video(
    path: Path, width: int, height: int, expected_frames: int, *, frame_threads: int = 1,
) -> dict[str, np.ndarray]:
    """统一修正色彩标记，校验 30 FPS 时间轴，并从训练时解码的 RGB 帧抽样统计。"""
    indices = set(sample_indices(expected_frames))
    samples = []
    try:
        _mark_jpeg_range(path)
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise RuntimeError("Jetson 输出缺少视频流")
            stream = container.streams.video[0]
            if (
                stream.codec_context.name != "h264"
                or (stream.width, stream.height) != (width, height)
                or stream.pix_fmt not in ("yuv420p", "yuvj420p")
                or stream.average_rate != FPS
            ):
                raise RuntimeError("Jetson 输出的视频编码、尺寸或帧率不符")
            if frame_threads > 1:
                stream.thread_type = "FRAME"
                stream.thread_count = frame_threads
            count = 0
            for index, frame in enumerate(container.decode(stream)):
                if (
                    frame.pts is None or frame.time_base is None
                    or abs(frame.pts * frame.time_base - Fraction(index, FPS)) > frame.time_base / 2
                ):
                    raise RuntimeError(f"Jetson 输出帧时间戳不符，帧 {index}")
                if frame.color_range != 2 or frame.colorspace != 6:
                    raise RuntimeError(f"Jetson 输出缺少 JPEG 全范围或 BT.601 矩阵，帧 {index}")
                if index in indices:
                    rgb = frame.to_ndarray(format="rgb24")
                    samples.append(auto_downsample_height_width(rgb.transpose(2, 0, 1)).copy())
                count += 1
    except av.error.FFmpegError as error:
        raise RuntimeError(f"无法校验 Jetson 视频：{error}") from error
    if count != expected_frames:
        raise RuntimeError(f"Jetson MP4 帧数 {count} 与相机表 {expected_frames} 不符")
    return get_feature_stats(np.stack(samples), axis=(0, 2, 3), keepdims=True)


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
            vcodec="h264", pix_fmt="yuvj420p", g=2, crf=None,
            extra_options={
                "encoder": "nvv4l2h264enc", "rate_control": "vbr",
                "bitrate": self._bitrate, "peak_bitrate": self._peak,
            },
        )

    def probe(self, root: Path, *, transcode_only: bool = False) -> None:
        """用明暗灰阶验证实际编解码，拒绝硬件重复扩展或压缩亮度的结果。"""
        for sampling in (cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420):
            self._probe_sampling(root, sampling, transcode_only)

    def _probe_sampling(self, root: Path, sampling: int, transcode_only: bool) -> None:
        """按 JPEG 采样格式验证 NV12 转换，两个分支的亮度处理取决于驱动。"""
        with TemporaryDirectory(dir=root, prefix="jetson-probe-") as staging:
            source = Path(staging) / "probe.avi"
            output = Path(staging) / "episode.mp4"
            image = np.full((self.height, self.width, 3), 32, dtype=np.uint8)
            image[:, self.width // 2:] = 224
            ok, jpeg = cv2.imencode(".jpg", image, [
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sampling,
            ])
            if not ok:
                raise RuntimeError("无法生成 Jetson 探测帧")
            with MjpegAvi(source, width=self.width, height=self.height) as avi:
                for _ in range(3):
                    avi.append(jpeg.tobytes())
            if transcode_only:
                self.transcode(source, output, frame_limit=2, advance=lambda _: None)
                count = 2
            else:
                count = sum(1 for _ in self.frames(source, output))
                if count != 3:
                    raise RuntimeError(f"Jetson 探测要求 3 帧 BGR，实际收到 {count} 帧")
            _finalize_jetson_video(output, self.width, self.height, count)
            with av.open(str(output)) as container:
                decoded = next(container.decode(video=0)).to_ndarray(format="bgr24")
            # 32 和 224 若被按有限范围展开，误差约为 11～13 级，远高于平坦色块的压缩误差。
            if cv2.absdiff(decoded, image).mean() > 6:
                raise RuntimeError("Jetson 灰阶探测失败，编码前后亮度范围不一致")

    def frames(
        self, video: Path, output: Path, *, frame_limit: int | None = None,
    ) -> Iterator[np.ndarray]:
        """产出有序 BGR 帧并写入 MP4，可限制两个输出共用的帧数。"""
        queue = ["queue", "max-size-buffers=6", "max-size-bytes=0", "max-size-time=0"]
        pipeline = [
            *self._mjpeg_input(frame_limit), "!", "tee", "name=split",
            "split.", "!", *queue, "!", *self._h264_output(video),
            "split.", "!", *queue, "!", *self._bgr_output(),
        ]
        yield from self._read_pipeline(video, output.parent, pipeline)

    def transcode(
        self, video: Path, output: Path, *, frame_limit: int, advance: Callable[[int], None],
    ) -> None:
        """硬解硬编前 frame_limit 帧，根据媒体时间报告已转码帧数。"""
        report = ["!", "progressreport", "name=encoded", "update-freq=1", "do-query=false"]
        pipeline = [*self._mjpeg_input(frame_limit), "!", *self._h264_output(video, report)]
        completed = 0
        with self._pipeline(video, output.parent, pipeline) as (process, details):
            last_activity = monotonic()
            with details.open(encoding="utf-8", errors="replace") as log_file:
                while process.poll() is None:
                    current = completed
                    for line in log_file:
                        last_activity = monotonic()
                        if match := _ENCODE_PROGRESS.match(line):
                            current = max(current, min(frame_limit, int(match[1]) * FPS))
                    advance(current - completed)
                    completed = current
                    try:
                        process.wait(timeout=0.2)
                    except TimeoutExpired:
                        if monotonic() - last_activity > _TIMEOUT_S:
                            raise RuntimeError("等待 Jetson 硬件转码进度超时")
        advance(frame_limit - completed)

    def _mjpeg_input(self, frame_limit: int | None) -> list[str]:
        """构建可在 JPEG 包边界结束的硬件解码管线。"""
        # identity 在收到指定的第几个缓冲区时发出 EOS，该缓冲区不会进入解码器。
        clip = ["!", "identity", f"eos-after={frame_limit + 1}"] if frame_limit is not None else []
        return [
            "filesrc", "location=input.avi",
            "!", "avidemux", "!", "jpegparse", *clip, "!", "nvv4l2decoder", "mjpeg=true",
        ]

    def _h264_output(self, video: Path, report: Sequence[str] = ()) -> list[str]:
        """根据原始 JPEG 采样格式保留全范围亮度，共用 H.264 编码和封装参数。"""
        with av.open(str(video)) as source:
            pixel_format = source.streams.video[0].pix_fmt
        # Orin 的 Y42B → NV12 使用 bt601 才保留原码值，显式全范围会重复拉伸。
        # I420 则必须指定全范围（范围、矩阵、传递函数、原色），否则会压缩到 16～235。
        colorimetry = "bt601" if pixel_format in ("yuvj422p", "yuv422p") else "1:4:5:1"
        return [
            "nvvidconv",
            "!", f"video/x-raw(memory:NVMM),format=NV12,colorimetry={colorimetry}",
            "!", "nvv4l2h264enc", "profile=4", "iframeinterval=2", "idrinterval=2",
            "num-B-Frames=0", "control-rate=0", f"bitrate={self._bitrate}", f"peak-bitrate={self._peak}",
            # 固定时间基以匹配 PyAV 的 MP4 重封装，避免第三段起按混合时间基拼接。
            "!", "h264parse", *report, "!", "mp4mux", f"trak-timescale={_TRACK_TIMESCALE}", "movie-timescale=3000",
            "!", "filesink", "location=episode.mp4", "sync=false",
        ]

    def _bgr_output(self) -> list[str]:
        """以与联合管线相同的色彩转换输出 BGR 像素。"""
        return [
            "nvvidconv", "!", "video/x-raw,format=BGRx",
            "!", "videoconvert", "!", f"video/x-raw,format=BGR,width={self.width},height={self.height}",
            "!", "fdsink", "sync=false",
        ]

    def _read_pipeline(self, video: Path, root: Path, pipeline: list[str]) -> Iterator[np.ndarray]:
        """按帧读取子进程的像素输出，迭代中止时回收子进程。"""
        read_fd, write_fd = os.pipe()
        with FileIO(read_fd, "rb") as pipe, self._pipeline(video, root, pipeline, write_fd=write_fd):
            yield from self._read_bgr(pipe)

    @contextmanager
    def _pipeline(
        self, video: Path, root: Path, pipeline: list[str], *, write_fd: int | None = None,
    ) -> Iterator[tuple[Popen, Path]]:
        """启动管线并检查退出状态，管理日志、管道和 GStreamer 子进程。"""
        details = root / "gstreamer.log"
        command = [self.executable, "-q", "-e", *pipeline]
        if write_fd is not None:
            command.append(f"fd={write_fd}")
        try:
            # 固定文件名使数据集路径不会参与 GStreamer 管线语法解析。
            (root / "input.avi").symlink_to(video.resolve())
            with details.open("wb") as log_file:
                process = Popen(
                    command, cwd=root, pass_fds=() if write_fd is None else (write_fd,),
                    stdout=log_file, stderr=STDOUT,
                    env={**os.environ, "LC_ALL": "C", "GST_REGISTRY": str(self._registry)},
                )
        finally:
            if write_fd is not None:
                os.close(write_fd)
        try:
            yield process, details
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


def _select_jetson(
    policy: str, width: int, height: int, root: Path, *, transcode_only: bool = False,
) -> _JetsonUmiEncoder | None:
    """在 Orin 上实际探测组合后端，按编码策略回退或报错。"""
    if policy == "cpu" or not _is_jetson_orin():
        return None
    try:
        executable = which("gst-launch-1.0")
        if executable is None:
            raise RuntimeError("找不到 gst-launch-1.0")
        encoder = _JetsonUmiEncoder(executable, width, height, root)
        encoder.probe(root, transcode_only=transcode_only)
    except (RuntimeError, OSError, ValueError, av.error.FFmpegError) as error:
        if policy == "gpu":
            raise RuntimeError(f"Jetson 硬件编解码探测失败：{error}") from error
        log.warning("Jetson 硬件编解码探测失败，回退到 PyAV 选择流程：%s", error)
        return None
    print("视频后端：Jetson GStreamer 硬解 + NVENC 硬编。", flush=True)
    return encoder
