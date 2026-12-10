"""读取腕相机的原始 JPEG 及计算 LeRobot 图像统计。"""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import TypeGuard

import cv2
import numpy as np
from PIL import Image, ImageOps

RIGHT_WRIST = "observation.images.right_wrist"


def _is_jpeg(payload: object) -> TypeGuard[bytes]:
    """检查帧首和结束标记，允许相机在结束标记后填充字节。"""
    return isinstance(payload, bytes) and payload.startswith(b"\xff\xd8") and b"\xff\xd9" in payload


def decode_jpeg_bgr(jpeg: bytes, shape: Sequence[int], description: str) -> np.ndarray:
    """以实机使用的 OpenCV 模式解码，并检查像素尺寸与通道数。"""
    if not _is_jpeg(jpeg):
        raise ValueError(f"JPEG 帧不完整：{description}")
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != tuple(shape):
        raise ValueError(f"JPEG 解码失败或尺寸不符：{description}")
    return image


def read_episode_jpegs(root: Path, episode: int) -> list[bytes]:
    """只读指定回合内嵌的右腕 JPEG，按完整帧序交付原始字节。"""
    from handumi.dataset.reader import load_local_episode_table

    loaded = load_local_episode_table(root, episode, columns=("frame_index", RIGHT_WRIST))
    if loaded is None:
        raise ValueError(f"{root} 回合 {episode} 缺少右腕图像数据")
    _, _, table = loaded
    frames = table.data[RIGHT_WRIST]
    if not np.array_equal(table["frame_index"], np.arange(len(frames))):
        raise ValueError(f"{root} 回合 {episode} 图像帧序不连续")
    result = []
    for index, frame in enumerate(frames.to_pylist()):
        jpeg = frame.get("bytes") if isinstance(frame, dict) else None
        if not _is_jpeg(jpeg):
            raise ValueError(f"{root} 回合 {episode} 第 {index} 帧缺少完整的内嵌 JPEG")
        result.append(jpeg)
    return result


def jpeg_stats(jpegs: Sequence[bytes], shape: Sequence[int]) -> dict[str, np.ndarray]:
    """按 LeRobot 的采样规则计算训练 RGB 的逐通道 0～1 统计。"""
    from lerobot.datasets.compute_stats import (
        auto_downsample_height_width,
        get_feature_stats,
        sample_indices,
    )

    samples = []
    for index in sample_indices(len(jpegs)):
        try:
            with Image.open(BytesIO(jpegs[index]), formats=["JPEG"]) as image:
                rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError(f"JPEG 第 {index} 帧无法解码") from error
        if rgb.shape != tuple(shape):
            raise ValueError(f"JPEG 第 {index} 帧的像素尺寸与元数据不符")
        # 降采样返回视图，只保留缩小后的像素以释放整张解码图像。
        samples.append(auto_downsample_height_width(rgb.transpose(2, 0, 1)).copy())
    stats = get_feature_stats(np.stack(samples), axis=(0, 2, 3), keepdims=True)
    return {key: value if key == "count" else value[0] / 255 for key, value in stats.items()}
