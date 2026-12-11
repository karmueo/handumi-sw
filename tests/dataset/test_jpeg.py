"""验证 JPEG 统计的像素结果及全尺寸图像缓冲区的生命周期。"""

from weakref import ref

import cv2
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets import compute_stats

from handumi.dataset import reader, writer
from handumi.dataset.gripper import GRIPPER_NORMALIZED_KEYS, clip_retains_gripper_cycle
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


def test_clip_retains_the_main_close_and_reopen_cycle() -> None:
    """裁掉重新张开以及只保留小幅波动的片段都不得通过。"""
    values = np.array([1.0, 1.0, 0.6, 0.6, 0.67, 0.6, 1.0])

    assert not clip_retains_gripper_cycle(values, start=1, end=3)
    assert not clip_retains_gripper_cycle(values, start=2, end=5)
    assert clip_retains_gripper_cycle(values, start=1, end=6)


def test_parallel_jpeg_write_checks_gripper_and_preserves_clipped_frame_offsets(
    tmp_path, monkeypatch,
) -> None:
    """并行准备后按输入写入合格回合，保留正确 JPEG 和末帧动作来源。"""
    shape = (16, 16, 3)
    jpegs = [
        cv2.imencode(".jpg", np.full(shape, frame * 30, dtype=np.uint8))[1].tobytes()
        for frame in range(6)
    ]
    source_info = {
        "features": {"observation.images.right_wrist": {"dtype": "image", "shape": shape}},
        "handumi": {"active_sides": ["right"]},
    }
    table = dict(zip(GRIPPER_NORMALIZED_KEYS, (np.zeros(6), [1, 1, 0.6, 0.6, 1, 1]), strict=True))
    monkeypatch.setattr(reader, "load_local_episode_state_table", lambda *a, **kw: (source_info, 30, table))
    monkeypatch.setattr(writer, "read_episode_jpegs", lambda *a: jpegs)
    vectors = np.zeros((3, 1), dtype=np.float32)
    episodes = [
        writer.EpisodeResult(i, vectors, vectors, "task", source_start_frame_index=start)
        for i, start in ((0, 0), (1, 1), (2, 2), (3, 1))
    ]

    output = tmp_path / "output"
    result = writer.write_dataset(
        output_root=output, source_root=tmp_path, source_info=source_info,
        episodes=episodes, robot_type="rm75b", joint_names=["joint1.pos"], fps=30,
        skip_invalid_jpegs=True, image_jobs=3,
    )

    assert result.output_episode_indices == {1: 0, 3: 1}
    assert set(result.image_errors) == {0, 2}
    saved = pq.read_table(output / "data/chunk-000/file-000.parquet")
    assert saved["observation.images.right_wrist"].flatten()[0].to_pylist() == jpegs[1:4]
    episode = pq.read_table(next((output / "meta" / "episodes").rglob("*.parquet"))).to_pylist()[0]
    assert episode["source_start_frame_index"] == 1
    assert episode["source_end_frame_index"] == 4
