"""Hub snapshot helpers for LeRobot datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from handumi.dataset.reader import ensure_dataset, ensure_metadata


def _write_info(root: Path, *, videos: bool = True) -> None:
    features = {"observation.state": {"dtype": "float32"}}
    if videos:
        features["observation.images.cam"] = {"dtype": "video"}
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": 1, "features": features})
    )


def _write_parquet(root: Path) -> None:
    dest = root / "data" / "chunk-000"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "episode_000000.parquet").write_bytes(b"parquet")


def _write_video(root: Path) -> None:
    dest = root / "videos" / "observation.images.cam" / "chunk-000"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "episode_000000.mp4").write_bytes(b"video")


def test_ensure_dataset_downloads_the_full_hub_tree(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "tblock-all-piper-clean-bi_piper_follower"
    seen: list[dict[str, object]] = []

    def fake_download(resolved, *, allow_patterns=None):
        seen.append({"repo_id": resolved.repo_id, "allow_patterns": allow_patterns})
        _write_info(resolved.root)
        _write_parquet(resolved.root)
        _write_video(resolved.root)
        (resolved.root / "README.md").write_text("# dataset\n")

    monkeypatch.setattr("handumi.dataset.reader._download_hub_snapshot", fake_download)
    info = ensure_dataset(repo_id="murobotics/tblock-all-piper-clean-bi_piper_follower", root=dest)
    assert info["total_episodes"] == 1
    assert seen == [
        {"repo_id": "murobotics/tblock-all-piper-clean-bi_piper_follower", "allow_patterns": None}
    ]
    assert (dest / "data" / "chunk-000" / "episode_000000.parquet").is_file()
    assert (dest / "videos" / "observation.images.cam" / "chunk-000" / "episode_000000.mp4").is_file()
    assert (dest / "README.md").is_file()


def test_ensure_dataset_skips_a_complete_local_tree(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "already-local"
    _write_info(dest)
    _write_parquet(dest)
    _write_video(dest)
    monkeypatch.setattr(
        "handumi.dataset.reader._download_hub_snapshot",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("complete trees must not fetch")),
    )
    info = ensure_dataset(repo_id="murobotics/already-local", root=dest)
    assert info["total_episodes"] == 1


def test_ensure_dataset_refetches_when_only_metadata_is_present(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "meta-only"
    _write_info(dest)
    fetched = []

    def fake_download(resolved, *, allow_patterns=None):
        fetched.append(allow_patterns)
        _write_parquet(resolved.root)
        _write_video(resolved.root)

    monkeypatch.setattr("handumi.dataset.reader._download_hub_snapshot", fake_download)
    ensure_dataset(repo_id="murobotics/meta-only", root=dest)
    assert fetched == [None]


def test_ensure_metadata_still_limits_the_download_to_meta(tmp_path, monkeypatch) -> None:
    dest = tmp_path / "meta-fetch"
    seen: list[list[str] | None] = []

    def fake_download(resolved, *, allow_patterns=None):
        seen.append(allow_patterns)
        _write_info(resolved.root, videos=False)

    monkeypatch.setattr("handumi.dataset.reader._download_hub_snapshot", fake_download)
    ensure_metadata(repo_id="murobotics/meta-fetch", root=dest)
    assert seen == [["meta/**"]]


def test_local_parquet_reader_matches_schema_and_falls_back_when_missing(tmp_path, monkeypatch) -> None:
    """本地 Parquet 直读与标准 RawEpisode 结构一致，缺文件时自动回退 open_dataset。"""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from handumi.dataset.raw import (
        HANDUMI_CAPTURE_SCHEMA,
        HANDUMI_STATE_SEMANTICS,
        HANDUMI_TRACKING_SCHEMA,
        TRACKING_VALIDITY_NAMES,
    )
    from handumi.dataset.reader import load_local_episode_table, load_raw_episode

    root = tmp_path / "local-ds"
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "total_episodes": 2,
                "fps": 30,
                "features": {"observation.state": {"dtype": "float32", "shape": [16]}},
                "handumi": {
                    "recording_device": "vive",
                    "active_sides": ["right"],
                    "tracking_schema": HANDUMI_TRACKING_SCHEMA,
                    "capture_schema": HANDUMI_CAPTURE_SCHEMA,
                    "state_semantics": HANDUMI_STATE_SEMANTICS,
                    "sources": {
                        "gripper": {"right": {"enabled": True, "width_available": True}},
                        "cameras": {"right_wrist": {"enabled": True}},
                    },
                },
            }
        )
    )
    ep_meta = pa.table(
        {
            "episode_index": [0, 1],
            "data/chunk_index": [0, 0],
            "data/file_index": [0, 0],
            "length": [3, 2],
        }
    )
    pq.write_table(ep_meta, root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    states = np.arange(5 * 16, dtype=np.float32).reshape(5, 16)
    valid = np.ones((5, len(TRACKING_VALIDITY_NAMES)), dtype=np.int64)
    data_table = pa.table(
        {
            "episode_index": [0, 0, 0, 1, 1],
            "observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), 16)),
            "observation.valid": pa.array(valid.tolist(), type=pa.list_(pa.int64(), len(TRACKING_VALIDITY_NAMES))),
            "observation.sync.target_time_ns": np.arange(1, 6, dtype=np.int64) * 10_000_000,
            "observation.sync.record_time_ns": np.arange(1, 6, dtype=np.int64) * 10_000_000 + 500_000,
        }
    )
    pq.write_table(data_table, root / "data" / "chunk-000" / "file-000.parquet")

    loaded = load_local_episode_table(root, 1)
    assert loaded is not None
    info, fps, table = loaded
    assert fps == 30.0
    assert info["total_episodes"] == 2
    np.testing.assert_allclose(table["observation.state"], states[3:])

    monkeypatch.setattr(
        "handumi.dataset.reader.open_dataset",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("local parquet path should skip open_dataset")),
    )
    ep1 = load_raw_episode(repo_id="local/test", root=root, episode=1, download_videos=False)
    np.testing.assert_allclose(ep1.states, states[3:])
    assert ep1.fps == 30.0
    assert "observation.tracking.right_enabled" in ep1.signals

    # 缺失本地数据分片时返回 None，并回退 open_dataset。
    (root / "data" / "chunk-000" / "file-000.parquet").unlink()
    assert load_local_episode_table(root, 1) is None
    called = []
    monkeypatch.setattr(
        "handumi.dataset.reader.open_dataset",
        lambda *a, **k: (called.append(1) or (_ for _ in ()).throw(RuntimeError("fallback reached"))),
    )
    try:
        load_raw_episode(repo_id="local/test", root=root, episode=1, download_videos=False)
    except RuntimeError as exc:
        assert "fallback reached" in str(exc)
    assert called == [1]


@pytest.mark.parametrize("use_symlink", [False, True])
def test_local_parquet_rejects_path_outside_dataset(tmp_path, monkeypatch, use_symlink):
    """分片路径越界时，在读取数据或回退上游加载器前报告错误。"""
    from handumi.dataset import reader

    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    outside = tmp_path / "unused.parquet"
    data_path = outside
    if use_symlink:
        data_path = root / "data" / "file-000.parquet"
        data_path.parent.mkdir()
        data_path.symlink_to(outside)
        data_path = data_path.relative_to(root)
    (root / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": 1, "data_path": str(data_path)})
    )
    monkeypatch.setattr(reader, "_load_local_episode_index", lambda root: {0: (0, 0, 1)})

    def unexpected_read(*args, **kwargs):
        """避免读取任意分片，验证错误来自读盘前的路径检查。"""
        pytest.fail("invalid data_path reached the reader")

    monkeypatch.setattr(reader, "_cached_data_table", unexpected_read)
    monkeypatch.setattr(reader, "open_dataset", unexpected_read)
    with pytest.raises(ValueError, match="data_path.*inside the dataset root"):
        reader.load_raw_episode(root=root, repo_id="local/test", episode=0)


def test_local_parquet_requires_regular_shard(tmp_path, monkeypatch):
    """分片路径指向目录时，在 PyArrow 开始递归扫描前拒绝读取。"""
    import pyarrow.parquet as pq

    from handumi.dataset import reader

    (tmp_path / "data").mkdir()
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": 1, "data_path": "data"})
    )
    monkeypatch.setattr(reader, "_load_local_episode_index", lambda root: {0: (0, 0, 1)})

    def unexpected_read(*args, **kwargs):
        """验证读取器只允许打开普通分片文件。"""
        pytest.fail("a directory reached the Parquet reader")

    monkeypatch.setattr(pq, "read_table", unexpected_read)
    monkeypatch.setattr(reader, "open_dataset", unexpected_read)
    with pytest.raises(ValueError, match="data_path.*regular Parquet file"):
        reader.load_raw_episode(root=tmp_path, repo_id="local/test", episode=0)
