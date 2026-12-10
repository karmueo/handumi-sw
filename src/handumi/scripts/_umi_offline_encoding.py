"""将离线 UMI 的 RGB 帧直接编码为 MP4，并复用 LeRobot 的抽帧统计。"""

from __future__ import annotations

from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from typing import cast

import av
import numpy as np
from av.video.stream import VideoStream
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.compute_stats import (
    auto_downsample_height_width,
    get_feature_stats,
    sample_indices,
)
from PIL import Image


class _PreparedUmiVideo:
    """向 LeRobot 写入器交付已校验的片段视频及 RGB 统计。"""

    def __init__(self, video_key: str, path: Path, stats: dict[str, np.ndarray]) -> None:
        """暂存单次提交所需的视频路径和未归一化统计。"""
        self._result = {video_key: (path, stats)}

    def finish_episode(self) -> dict[str, tuple[Path, dict[str, np.ndarray]]]:
        """将片段交给写入器计算视频偏移并合并。"""
        if not self._result:
            raise RuntimeError("片段视频已经提交")
        result, self._result = self._result, {}
        return result

    def close(self) -> None:
        """释放交付状态，文件由片段的临时目录管理。"""
        self._result.clear()


class _UmiOfflineEncoder:
    """同步编码单路 RGB 视频，将采样缩略图保留到片段统计完成。"""

    def __init__(
        self, *, fps: int, config: RGBEncoderConfig, threads: int | None, width: int, height: int,
    ) -> None:
        """保存编码设置和标定宽高（像素），片段开始时再打开临时文件。"""
        self._fps = fps
        self._frame_time_base = Fraction(1, fps)
        self._config = config
        self._threads = threads
        self._width = width
        self._height = height
        self._episode_dir: Path | None = None
        self._container: av.container.OutputContainer | None = None
        self._stream: VideoStream | None = None
        self._frame_index = 0
        self._sample_indices: set[int] = set()
        self._samples: list[np.ndarray] = []

    def set_episode_length(self, frame_count: int) -> None:
        """按已校验的片段帧数选取与离线 PNG 写入器相同的采样帧。"""
        self._sample_indices = set(sample_indices(frame_count))

    def start_episode(
        self, video_keys: list[str], temp_dir: Path, depth_video_keys: list[str] | None = None,
    ) -> None:
        """在数据集构建目录内创建临时 MP4，初始化单路 RGB 编码。"""
        if len(video_keys) != 1 or depth_video_keys:
            raise ValueError("UMI 离线编码要求单路 RGB 视频")
        self.cancel_episode()
        self._video_key = video_keys[0]
        self._frame_index = 0
        self._episode_dir = Path(mkdtemp(dir=temp_dir))
        self._container = av.open(str(self._episode_dir / "episode.mp4"), "w")
        self._stream = cast(VideoStream, self._container.add_stream(
            self._config.vcodec, self._fps,
            options=self._config.get_codec_options(self._threads, as_strings=True),
        ))
        self._stream.width = self._width
        self._stream.height = self._height
        self._stream.pix_fmt = self._config.pix_fmt
        self._stream.time_base = self._frame_time_base

    def feed_frame(self, video_key: str, image: np.ndarray) -> None:
        """编码一帧 HWC uint8 RGB，采样时仅复制降采样后的像素。"""
        assert self._container is not None and self._stream is not None
        if video_key != self._video_key:
            raise ValueError(f"未知的 UMI 视频特征：{video_key}")
        frame = av.VideoFrame.from_image(Image.fromarray(image))
        frame.pts = self._frame_index
        # MP4 在写包后可以调整流的时间基，送帧仍以帧周期为单位。
        frame.time_base = self._frame_time_base
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        if self._frame_index in self._sample_indices:
            self._samples.append(auto_downsample_height_width(image.transpose(2, 0, 1)).copy())
        self._frame_index += 1

    def finish_episode(self) -> dict[str, tuple[Path, dict[str, np.ndarray]]]:
        """写完延迟帧并返回临时视频和未归一化的 RGB 统计。"""
        assert self._container is not None and self._stream is not None and self._episode_dir is not None
        for packet in self._stream.encode():
            self._container.mux(packet)
        self._container.close()
        self._container = None
        self._stream = None
        stats = get_feature_stats(np.stack(self._samples), axis=(0, 2, 3), keepdims=True)
        self._samples.clear()
        return {self._video_key: (self._episode_dir / "episode.mp4", stats)}

    def cancel_episode(self) -> None:
        """关闭未提交的输出并回收片段临时文件，保留原转换错误。"""
        if self._container is not None:
            with suppress(av.error.FFmpegError, OSError):
                self._container.close()
            self._container = None
        self._stream = None
        self._samples.clear()
        if self._episode_dir is not None:
            rmtree(self._episode_dir, ignore_errors=True)
            self._episode_dir = None

    def close(self) -> None:
        """释放编码资源，兼容数据集写入器重复关闭。"""
        self.cancel_episode()
