"""读取腕相机的原始 JPEG 及计算 LeRobot 图像统计。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
import zlib
from collections.abc import Sequence
from functools import cache
from io import BytesIO
from operator import index as integer_index
from pathlib import Path
from typing import TypeGuard

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageOps, __version__ as pillow_version

from handumi.cache import cache_root

RIGHT_WRIST = "observation.images.right_wrist"
# 解码、降采样或归一化的规则变化时更新此版本。
_JPEG_STATS_VERSION = 1
_CACHE_KEY_FIELD = "__handumi_jpeg_stats_key__"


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
    from lerobot.datasets.compute_stats import sample_indices

    return _sampled_stats(jpegs, shape, sample_indices(len(jpegs)))


def _sampled_stats(
    jpegs: Sequence[bytes], shape: Sequence[int], indices: Sequence[int],
) -> dict[str, np.ndarray]:
    """按给定的帧下标解码 JPEG 并计算 RGB 统计。"""
    from lerobot.datasets.compute_stats import (
        auto_downsample_height_width,
        get_feature_stats,
    )

    samples = []
    for index in indices:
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


@cache
def _stats_dependency_key() -> tuple[str, ...]:
    """记录已导入的采样统计实现，以及数值库和 JPEG 解码器版本。"""
    from lerobot.datasets import compute_stats

    return (
        hashlib.sha256(Path(compute_stats.__file__).read_bytes()).hexdigest(),
        np.__version__,
        pillow_version,
        getattr(Image.core, "jpeglib_version", ""),
        getattr(Image.core, "libjpeg_turbo_version", ""),
    )


def _load_jpeg_stats(
    path: Path, key: str, fields: set[str], sample_count: int,
) -> dict[str, np.ndarray] | None:
    """读取经过 ZIP 校验的数组，拒绝键、字段或形状不匹配的缓存。"""
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != fields | {_CACHE_KEY_FIELD}:
                return None
            if archive[_CACHE_KEY_FIELD].item() != key:
                return None
            stats = {
                name: archive[name] for name in archive.files if name != _CACHE_KEY_FIELD
            }
    except (
        OSError, ValueError, KeyError, TypeError, EOFError,
        RuntimeError, zipfile.BadZipFile, zlib.error,
    ):
        return None

    count = stats["count"]
    if count.shape != (1,) or count.dtype.kind not in "iu" or count.item() != sample_count:
        return None
    if any(
        value.shape != (3, 1, 1) or value.dtype.kind != "f" or not np.isfinite(value).all()
        for name, value in stats.items()
        if name != "count"
    ):
        return None
    return stats


def _store_jpeg_stats(path: Path, key: str, stats: dict[str, np.ndarray]) -> None:
    """原子写入带原始 dtype 的统计数组，失败时清理临时文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".pending-", delete=False,
        ) as handle:
            pending = Path(handle.name)
            np.savez(handle, **stats, **{_CACHE_KEY_FIELD: np.asarray(key)})
        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def cached_jpeg_stats(jpegs: Sequence[bytes], shape: Sequence[int]) -> dict[str, np.ndarray]:
    """缓存实际参与统计的 JPEG 及其顺序，命中时直接返回原类型的统计数组。

    使用本机持久化缓存。禁用或无法读写时直接计算图像统计，解码错误由调用者处理。
    """
    root = cache_root()
    if root is None:
        return jpeg_stats(jpegs, shape)

    from lerobot.datasets.compute_stats import DEFAULT_QUANTILES, sample_indices

    indices = sample_indices(len(jpegs))
    try:
        header = (
            _JPEG_STATS_VERSION,
            _stats_dependency_key(),
            tuple(map(integer_index, shape)),
            len(jpegs),
            indices,
            DEFAULT_QUANTILES,
            Image.MAX_IMAGE_PIXELS,
            ImageFile.LOAD_TRUNCATED_IMAGES,
        )
        digest = hashlib.sha256(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        for index in indices:
            jpeg = jpegs[index]
            digest.update(len(jpeg).to_bytes(8, "big"))
            digest.update(jpeg)
        key = digest.hexdigest()
    except (OSError, TypeError):
        return _sampled_stats(jpegs, shape, indices)

    path = root / "jpeg_stats" / key[:2] / f"{key}.npz"
    fields = {"min", "max", "mean", "std", "count"}
    fields.update(f"q{int(q * 100):02d}" for q in DEFAULT_QUANTILES)
    cached = _load_jpeg_stats(path, key, fields, len(indices))
    if cached is not None:
        return cached

    stats = _sampled_stats(jpegs, shape, indices)
    try:
        _store_jpeg_stats(path, key, stats)
    except OSError:
        pass
    return stats
