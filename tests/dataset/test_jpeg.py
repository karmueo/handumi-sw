"""验证 JPEG 统计的像素结果及全尺寸图像缓冲区的生命周期。"""

from weakref import ref

import cv2
import numpy as np
from lerobot.datasets import compute_stats

from handumi.dataset.jpeg import jpeg_stats


def test_jpeg_stats_releases_decoded_frames(monkeypatch) -> None:
    """降采样后释放前一张解码图像，保留每帧参与统计的像素。"""
    shape = (480, 640, 3)
    ok, encoded = cv2.imencode(".jpg", np.full(shape, 128, dtype=np.uint8))
    assert ok
    downsample = compute_stats.auto_downsample_height_width
    decoded_buffers = []

    def track_buffer(frame: np.ndarray) -> np.ndarray:
        """记录降采样视图引用的全尺寸像素缓冲区。"""
        assert all(buffer() is None for buffer in decoded_buffers)
        decoded_buffers.append(ref(frame.base))
        return downsample(frame)

    monkeypatch.setattr(compute_stats, "auto_downsample_height_width", track_buffer)
    stats = jpeg_stats([encoded.tobytes()] * 3, shape)
    assert stats["count"].tolist() == [3]
    np.testing.assert_allclose(stats["mean"], np.full((3, 1, 1), 128 / 255))
