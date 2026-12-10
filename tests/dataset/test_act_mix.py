"""验证 ACT 混合训练集的动作标签、视频引用及失败路径。"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.act.configuration_act import ACTConfig

from handumi.dataset.act_mix import prepare_act_mix
from handumi.dataset.jpeg import read_episode_jpegs
from handumi.dataset.writer import EpisodeResult, load_info, write_dataset
from handumi.scripts.cli import main as handumi_main

_CAMERA = "observation.images.right_wrist"
_VIDEO = f"videos/{_CAMERA}"
_NAMES = [f"joint{index}.pos" for index in range(1, 8)] + ["right_gripper.normalized"]
_STATE = "observation.state"
_DATA = "data/chunk-000/file-000.parquet"
_EPISODES = "meta/episodes/chunk-000/file-000.parquet"
_VIDEO_FILE = f"{_VIDEO}/chunk-000/file-000.mp4"
_RAW = "episodes/000000/samples.parquet"


def _write_video(path: Path, levels: list[int]) -> None:
    """编码恒定灰度帧，可从颜色识别被引用的视频位置。"""
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30, options={"bf": "0", "g": "2"})
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index, level in enumerate(levels):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), level, dtype=np.uint8), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 30)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def _write_source(root: Path, *, umi: bool, states: np.ndarray, actions: np.ndarray) -> None:
    """构建含额外列和分段起点的 UMI 源，或普通的 ROS2 源。"""
    (root / _EPISODES).parent.mkdir(parents=True)
    (root / _DATA).parent.mkdir(parents=True)
    vector = {"dtype": "float32", "shape": [8], "names": _NAMES}
    camera = {
        "dtype": "video", "shape": [48, 64, 3], "names": ["height", "width", "channels"],
        "info": {"video.height": 48, "video.width": 64, "video.fps": 30, "video.codec": "h264",
                 "video.pix_fmt": "yuv420p", "video.channels": 3, "has_audio": False, "is_depth_map": False},
    }
    features = {_STATE: vector, "action": vector, _CAMERA: camera}
    episode_count = 2 if umi else 1
    total = episode_count * 3
    info = {
        "codebase_version": "v3.0", "robot_type": "rm75b", "fps": 30,
        "total_episodes": episode_count, "total_frames": total, "features": features,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    if umi:
        features["source_kind"] = {"dtype": "int64", "shape": [1], "names": None}
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(pa.table({"task_index": [0], "task": ["pick" if umi else "place"]}), root / "meta/tasks.parquet")
    vector_type = pa.list_(pa.float32(), -1 if umi else 8)
    frames = np.tile(np.arange(3), episode_count)
    table = pa.table({
        _STATE: pa.array(np.tile(states, (episode_count, 1)).tolist(), type=vector_type),
        "action": pa.array(np.tile(actions, (episode_count, 1)).tolist(), type=vector_type),
        "frame_index": frames, "timestamp": (frames / 30).astype(np.float32),
        "episode_index": np.repeat(np.arange(episode_count), 3), "task_index": np.zeros(total, dtype=np.int64),
        "index": np.arange(total),
    })
    if umi:
        table = table.append_column("source_kind", pa.array(np.zeros(total, dtype=np.int64)))
    pq.write_table(table, root / _DATA)
    rows = []
    for episode in range(episode_count):
        start = 1 + episode * 4 if umi else 0
        rows.append({
            "episode_index": episode, "length": 3, "data/chunk_index": 0, "data/file_index": 0,
            "dataset_from_index": episode * 3, "dataset_to_index": (episode + 1) * 3,
            "meta/episodes/chunk_index": 0, "meta/episodes/file_index": episode,
            f"{_VIDEO}/chunk_index": 0, f"{_VIDEO}/file_index": 0,
            f"{_VIDEO}/from_timestamp": start / 30, f"{_VIDEO}/to_timestamp": (start + 3) / 30,
        })
    pq.write_table(pa.Table.from_pylist(rows), root / _EPISODES)
    _write_video(root / _VIDEO_FILE, [1, 30, 40, 50, 2, 60, 70, 80] if umi else [110, 130, 150])


@pytest.fixture
def mix_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """构造两段虚拟轨迹及一段实测反馈与目标开度不同的 ROS2 录制。"""
    umi, ros, raw = (tmp_path / name for name in ("umi", "ros", "raw"))
    states = np.array([[i / 8] * 7 + [1 - i / 8] for i in range(4)], dtype=np.float32)
    commands = np.array([[i / 8 + 1] * 7 + [i / 8] for i in range(4)], dtype=np.float32)
    _write_source(umi, umi=True, states=states[:-1], actions=states[1:])
    old_ros_actions = commands[1:].copy()
    old_ros_actions[:, 7] = states[1:, 7]
    _write_source(ros, umi=False, states=states[:-1], actions=old_ros_actions)
    (raw / _RAW).parent.mkdir(parents=True)
    (raw / "meta").mkdir()
    (raw / "meta/info.json").write_text(json.dumps({
        "format": "handumi_ros2_raw_v1", "command_semantics": "same_sample_published_command",
        "robot_type": "rm75b", "fps": 30, "names": _NAMES, "resolution": [64, 48],
    }), encoding="utf-8")
    stamps = 1 + np.arange(4) * 33_333_333
    pq.write_table(pa.table({
        "frame_index": np.arange(4), "stamp_ns": stamps, "image_stamp_ns": stamps,
        "state": states.tolist(), "command": commands.tolist(),
    }), raw / _RAW)
    return umi, ros, raw


def test_act_mix_cli_keeps_feedback_and_writes_all_next_commands(
    mix_inputs: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    """通过 CLI 生成可读取的数据集并检查输入文件、任务、视频帧、索引和统计。"""
    umi, ros, raw = mix_inputs
    output = tmp_path / "mixed"
    input_paths = [umi / _DATA, umi / _EPISODES, ros / _DATA, raw / _RAW]
    before = [path.read_bytes() for path in input_paths]
    handumi_main(["dataset", "prepare-act-mix", "--umi", str(umi), "--ros2", str(ros),
                  "--ros2-raw", str(raw), "--output", str(output)])
    assert [path.read_bytes() for path in input_paths] == before
    table = pq.read_table(sorted(output.glob("data/*/*.parquet")))
    assert table["index"].to_pylist() == list(range(9))
    assert table["episode_index"].to_pylist() == [0] * 3 + [1] * 3 + [2] * 3
    assert table["task_index"].to_pylist() == [0] * 6 + [1] * 3
    assert "source_kind" not in table.column_names
    assert table["action"].type == pa.list_(pa.float32(), 8)
    raw_table = pq.read_table(raw / _RAW)
    assert table["action"].to_pylist()[6:] == raw_table["command"].to_pylist()[1:]
    assert table[_STATE].to_pylist()[6:] == raw_table["state"].to_pylist()[:-1]
    assert table["action"].to_pylist()[:3] == pq.read_table(umi / _DATA)["action"].to_pylist()[:3]
    episodes = pq.read_table(output / _EPISODES)
    assert episodes["meta/episodes/file_index"].to_pylist() == [0, 0, 0]
    assert episodes[f"{_VIDEO}/file_index"].to_pylist() == [0, 0, 1]
    assert episodes[f"{_VIDEO}/from_timestamp"].to_pylist() == [1 / 30, 5 / 30, 0.0]
    assert (output / _VIDEO_FILE).read_bytes() == (umi / _VIDEO_FILE).read_bytes()
    stats = json.loads((output / "meta/stats.json").read_text())
    assert stats["action"]["count"] == [9]
    np.testing.assert_allclose(stats["action"]["mean"], np.mean(table["action"].to_pylist(), axis=0))
    assert np.asarray(stats[_CAMERA]["std"]).shape == (3, 1, 1)
    assert stats[_CAMERA]["count"] == [9] and np.all(np.asarray(stats[_CAMERA]["std"]) > 0)
    report = json.loads((output / "meta/handumi_act_mix.json").read_text())
    assert report["sources"]["ros2"]["episode_range"] == [2, 3]

    dataset = make_dataset(TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/mixed", root=str(output), video_backend="pyav"),
        policy=ACTConfig(device="cpu", chunk_size=3, n_action_steps=3),
    ))
    assert len(dataset) == 9
    assert dataset[5]["action_is_pad"].tolist() == [False, True, True]
    assert dataset[6]["action"].tolist() == raw_table["command"].to_pylist()[1:]
    assert dataset[3][_CAMERA].float().mean().item() == pytest.approx(60, abs=3)
    assert dataset[6][_CAMERA].float().mean().item() == pytest.approx(110, abs=3)


def _attach_jpegs(root: Path, levels: list[int]) -> list[bytes]:
    """为测试源赋予可逐帧识别的三通道 JPEG 图像。"""
    frames = [
        cv2.imencode(".jpg", np.full((48, 64, 3), (level // 4, level // 2, level), np.uint8))[1].tobytes()
        for level in levels
    ]
    info = load_info(root)
    info["features"][_CAMERA].update(dtype="image")
    info["features"][_CAMERA].pop("info")
    info["video_path"] = None
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    data = pq.read_table(root / _DATA)
    column = pa.array([{"bytes": jpeg, "path": None} for jpeg in frames])
    pq.write_table(data.append_column(_CAMERA, column), root / _DATA)
    return frames


def test_act_mix_preserves_jpegs_through_ik_and_training(mix_inputs, tmp_path):
    """保留选定回合的前缀帧，并经 ACT 训练加载得到和 OpenCV 同样的 RGB。"""
    umi, ros, raw = mix_inputs
    umi_images = _attach_jpegs(umi, [12, 24, 36, 48, 64, 72])
    ros_images = _attach_jpegs(ros, [110, 130, 150])
    data = pq.read_table(umi / _DATA).slice(3, 2)
    joints = tmp_path / "joints"
    write_dataset(
        output_root=joints, source_root=umi, source_info=load_info(umi), robot_type="rm75b",
        joint_names=_NAMES, fps=30, episodes=[EpisodeResult(
            episode_index=0, source_episode_index=1, task="pick",
            states=np.asarray(data[_STATE].to_pylist(), np.float32),
            actions=np.asarray(data["action"].to_pylist(), np.float32),
        )],
    )
    assert read_episode_jpegs(joints, 0) == umi_images[3:5]
    assert not (joints / "videos").exists()
    assert load_info(joints)["features"][_CAMERA]["dtype"] == "image"

    output = tmp_path / "mixed"
    prepare_act_mix(joints, ros, raw, output, repo_id="local/mixed")
    assert read_episode_jpegs(output, 0) == umi_images[3:5]
    assert read_episode_jpegs(output, 1) == ros_images
    assert not (output / "videos").exists()
    stats = json.loads((output / "meta/stats.json").read_text())
    assert stats[_CAMERA]["count"] == [5]
    assert np.asarray(stats[_CAMERA]["mean"]).shape == (3, 1, 1)
    dataset = make_dataset(TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/mixed", root=str(output), video_backend="pyav"),
        policy=ACTConfig(device="cpu", chunk_size=3, n_action_steps=3),
    ))
    raw_actions = pq.read_table(raw / _RAW)["command"].to_pylist()[1:]
    assert dataset[2]["action"].tolist() == raw_actions
    for index, jpeg in enumerate(umi_images[3:5] + ros_images):
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        expected = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255
        np.testing.assert_array_equal(dataset[index][_CAMERA], expected)


def test_act_mix_rejects_image_and_legacy_video(mix_inputs, tmp_path):
    """图像源与旧视频源混用时，提示从原始录制重转。"""
    umi, ros, raw = mix_inputs
    _attach_jpegs(umi, [12, 24, 36, 48, 64, 72])
    output = tmp_path / "mixed"
    with pytest.raises(ValueError, match="重新转换为 JPEG"):
        prepare_act_mix(umi, ros, raw, output, repo_id="local/mixed")
    assert not output.exists()


@pytest.mark.parametrize("fault", ["frame_count", "state", "command"])
def test_act_mix_rejects_unpaired_ros2_input(
    mix_inputs: tuple[Path, Path, Path], tmp_path: Path, fault: str
) -> None:
    """拒绝缺失末帧和同长度但反馈或指令不同的原始录制，失败后不留下成品。"""
    umi, ros, raw = mix_inputs
    path = raw / _RAW
    table = pq.read_table(path)
    if fault == "frame_count":
        table = table.slice(0, 3)
        match = "帧数"
    else:
        values = table[fault].to_pylist()
        values[1][0] += 0.25
        index = table.schema.get_field_index(fault)
        table = table.set_column(index, fault, pa.array(values))
        match = "与 ROS2 转换产物不符"
    pq.write_table(table, path)
    output = tmp_path / "mixed"
    with pytest.raises(ValueError, match=match):
        prepare_act_mix(umi, ros, raw, output, repo_id="local/mixed")
    assert not output.exists()
    assert not list(tmp_path.glob(".mixed.*"))


def test_act_mix_rejects_existing_output(mix_inputs: tuple[Path, Path, Path], tmp_path: Path) -> None:
    """已有目录及其内容在重复执行时保留。"""
    output = tmp_path / "mixed"
    output.mkdir()
    marker = output / "keep"
    marker.touch()
    with pytest.raises(FileExistsError, match="输出已存在"):
        prepare_act_mix(*mix_inputs, output, repo_id="local/mixed")
    assert marker.is_file()
