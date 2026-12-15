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
    tcp = _attach_tcp(ros, 20)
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
    assert report["schema_version"] == 2
    assert report["action_source"] == "command"
    assert report["action"]["ros2"] == "command[t+1]"
    assert "raw_path" in report["sources"]["ros2"]
    assert report["sources"]["ros2"]["episode_range"] == [2, 3]

    dataset = make_dataset(TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/mixed", root=str(output), video_backend="pyav"),
        policy=ACTConfig(device="cpu", chunk_size=3, n_action_steps=3),
    ))
    assert len(dataset) == 9
    assert dataset[5]["action_is_pad"].tolist() == [False, True, True]
    for key, values in tcp.items():
        assert dataset[6][key].tolist() == values[0]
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


@pytest.fixture
def future_inputs(mix_inputs: tuple[Path, Path, Path]) -> tuple[Path, Path, Path]:
    """将 ROS2 样本设为下一拍实测反馈，末帧只出现在动作中。"""
    umi, ros, raw = mix_inputs
    table = pq.read_table(ros / _DATA)
    states = pq.read_table(raw / _RAW)["state"].to_pylist()
    actions = pa.array(states[1:], type=table.schema.field("action").type)
    pq.write_table(table.set_column(table.schema.get_field_index("action"), "action", actions), ros / _DATA)
    (ros / "meta/handumi_convert.json").write_text(json.dumps({
        "schema_version": 2, "source_episode_indices": [0], "action_source": "future_state",
        "arm_action": "feedback[t+1]", "gripper_action": "feedback[t+1]",
    }), encoding="utf-8")
    return umi, ros, raw


def test_act_mix_future_state_without_raw(
    future_inputs: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    """仅用两份 JPEG 数据集合并，核对原始动作、回合边界、ACT 窗口和统计。"""
    umi, ros, raw = future_inputs
    umi_images = _attach_jpegs(umi, [12, 24, 36, 48, 64, 72])
    ros_images = _attach_jpegs(ros, [110, 130, 150])
    raw.rename(tmp_path / "offline")
    output = tmp_path / "mixed"
    handumi_main(["dataset", "prepare-act-mix", "--umi", str(umi), "--ros2", str(ros),
                  "--action-source", "future_state", "--output", str(output)])

    table = pq.read_table(sorted(output.glob("data/*/*.parquet")))
    for key in (_STATE, "action"):
        expected = pq.read_table(umi / _DATA)[key].to_pylist() + pq.read_table(ros / _DATA)[key].to_pylist()
        assert table[key].to_pylist() == expected
    assert [read_episode_jpegs(output, i) for i in range(3)] == [umi_images[:3], umi_images[3:], ros_images]
    report = json.loads((output / "meta/handumi_act_mix.json").read_text())
    assert report["schema_version"] == 2 and report["action_source"] == "future_state"
    assert report["action"] == {"umi": "ik_target[t+1]", "ros2": "feedback[t+1]"}
    assert report["sources"]["umi"]["episode_range"] == [0, 2]
    assert report["sources"]["ros2"]["episode_range"] == [2, 3]
    assert "raw_path" not in report["sources"]["ros2"]
    stats = json.loads((output / "meta/stats.json").read_text())
    assert stats["action"]["count"] == [9]
    np.testing.assert_allclose(stats["action"]["mean"], np.mean(table["action"].to_pylist(), axis=0))
    dataset = make_dataset(TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/mixed", root=str(output), video_backend="pyav"),
        policy=ACTConfig(device="cpu", chunk_size=3, n_action_steps=3),
    ))
    assert dataset[5]["action_is_pad"].tolist() == [False, True, True]
    assert dataset[6]["action"].tolist() == pq.read_table(ros / _DATA)["action"].to_pylist()
    assert dataset[8]["action_is_pad"].tolist() == [False, True, True]


def test_act_mix_future_state_verifies_final_feedback(
    future_inputs: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    """提供原始录制时保留实测标签，并能发现只在末帧出现的开度偏差。"""
    umi, ros, raw = future_inputs
    output = tmp_path / "mixed"
    prepare_act_mix(umi, ros, raw, output, repo_id="local/mixed", action_source="future_state")
    actions = pq.read_table(sorted(output.glob("data/*/*.parquet")))["action"].to_pylist()
    assert actions[6:] == pq.read_table(ros / _DATA)["action"].to_pylist()
    table = pq.read_table(raw / _RAW)
    states = table["state"].to_pylist()
    states[-1][7] += 0.125
    pq.write_table(table.set_column(table.schema.get_field_index("state"), "state", pa.array(states)), raw / _RAW)
    with pytest.raises(ValueError, match="下一拍实测反馈"):
        prepare_act_mix(umi, ros, raw, tmp_path / "bad", repo_id="local/bad", action_source="future_state")
    assert not (tmp_path / "bad").exists()
    assert not list(tmp_path.glob(".bad.*"))


@pytest.mark.parametrize("source", ["umi", "ros2"])
def test_act_mix_rejects_misaligned_future_state(
    future_inputs: tuple[Path, Path, Path], tmp_path: Path, source: str,
) -> None:
    """无原始录制时逐回合验证两路动作与下一拍状态的八维对齐。"""
    umi, ros, _ = future_inputs
    path = (umi if source == "umi" else ros) / _DATA
    table = pq.read_table(path)
    values = table["action"].to_pylist()
    values[1][7] -= 0.125
    actions = pa.array(values, type=table.schema.field("action").type)
    pq.write_table(table.set_column(table.schema.get_field_index("action"), "action", actions), path)
    with pytest.raises(ValueError, match="下一拍状态不符"):
        prepare_act_mix(umi, ros, None, tmp_path / "bad", repo_id="local/bad", action_source="future_state")
    assert not (tmp_path / "bad").exists()
    assert not list(tmp_path.glob(".bad.*"))


@pytest.mark.parametrize("fault", ["missing", "legacy", "command", "wrong_gripper", "wrong_mode"])
def test_act_mix_rejects_incompatible_action_source(
    future_inputs: tuple[Path, Path, Path], tmp_path: Path, fault: str,
) -> None:
    """即使数值恰好匹配，也不能忽略转换记录缺失、标签语义冲突或模式错误。"""
    umi, ros, raw = future_inputs
    path = ros / "meta/handumi_convert.json"
    metadata = json.loads(path.read_text())
    if fault == "missing":
        path.unlink()
    else:
        if fault == "legacy":
            metadata = {"schema_version": 1, "source_episode_indices": [0]}
        elif fault == "command":
            metadata.update(action_source="command", arm_action="command[t+1]")
        elif fault == "wrong_gripper":
            metadata["gripper_action"] = "command[t+1]"
        path.write_text(json.dumps(metadata), encoding="utf-8")
    mode = "command" if fault == "wrong_mode" else "future_state"
    with pytest.raises(ValueError, match="--action-source"):
        prepare_act_mix(umi, ros, raw, tmp_path / "bad", repo_id="local/bad", action_source=mode)
    assert not (tmp_path / "bad").exists()


def test_act_mix_cli_requires_raw_for_commands(
    mix_inputs: tuple[Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """默认指令模式仍需原始录制来恢复下一拍夹爪指令。"""
    umi, ros, _ = mix_inputs
    with pytest.raises(SystemExit) as error:
        handumi_main(["dataset", "prepare-act-mix", "--umi", str(umi), "--ros2", str(ros),
                      "--output", str(tmp_path / "bad")])
    assert error.value.code == 2
    assert "--ros2-raw" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()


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


def test_act_mix_uses_convert_source_episode_mapping(
    mix_inputs: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    """ROS2 转换跳过早期回合后，混合流程按 meta/handumi_convert.json 匹配原始回合。"""
    umi, ros, raw = mix_inputs
    target_raw = raw / "episodes/000002/samples.parquet"
    target_raw.parent.mkdir(parents=True)
    (raw / _RAW).rename(target_raw)
    (raw / "episodes/000000").rmdir()
    (ros / "meta/handumi_convert.json").write_text(
        json.dumps({"schema_version": 1, "source_episode_indices": [2]}),
        encoding="utf-8",
    )

    output = tmp_path / "mixed"
    prepare_act_mix(umi, ros, raw, output, repo_id="local/mixed")
    table = pq.read_table(sorted(output.glob("data/*/*.parquet")))
    raw_table = pq.read_table(target_raw)
    assert table["action"].to_pylist()[6:] == raw_table["command"].to_pylist()[1:]

    (ros / "meta/handumi_convert.json").write_text(
        json.dumps({"schema_version": 1, "source_episode_indices": [0, 2]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source_episode_indices"):
        prepare_act_mix(umi, ros, raw, tmp_path / "bad_mixed", repo_id="local/mixed")


def test_mix_uses_only_published_prefix(mix_inputs: tuple[Path, Path, Path], tmp_path: Path) -> None:
    """混合时只恢复按 H 前的完整指令，拒绝回位段伪造的指令及中途恢复的遥操。"""
    umi, ros, raw = mix_inputs
    info = raw / "meta/info.json"
    meta = json.loads(info.read_text())
    meta["command_semantics"] = "published_or_null_during_return"
    info.write_text(json.dumps(meta))
    rows = pq.read_table(raw / _RAW).to_pylist()
    for row in rows:
        row["command_source"] = "published"
    last = rows[-1]
    stamp = last["stamp_ns"] + 33_333_333
    rows.append({**last, "frame_index": 4, "stamp_ns": stamp, "image_stamp_ns": stamp,
                 "command_source": "return", "command": None})
    pq.write_table(pa.Table.from_pylist(rows), raw / _RAW)
    output = tmp_path / "mixed"
    prepare_act_mix(umi, ros, raw, output, repo_id="local/mixed")
    actions = pq.read_table(sorted(output.glob("data/*/*.parquet")))["action"].to_pylist()
    assert actions[6:] == [row["command"] for row in rows[1:4]]
    rows[-1]["command"] = last["state"]
    pq.write_table(pa.Table.from_pylist(rows), raw / _RAW)
    with pytest.raises(ValueError, match="command_source"):
        prepare_act_mix(umi, ros, raw, tmp_path / "bad", repo_id="local/bad")
    rows[-1]["command"] = None
    rows.append(last)
    pq.write_table(pa.Table.from_pylist(rows), raw / _RAW)
    with pytest.raises(ValueError, match="command_source"):
        prepare_act_mix(umi, ros, raw, tmp_path / "bad", repo_id="local/bad")


def _attach_tcp(root: Path, offset: int) -> dict[str, list]:
    """生成按帧变化的基座系位姿，交替模拟实际或目标缺失。"""
    info = load_info(root)
    table = pq.read_table(root / _DATA)
    valid = [[1, 1], [0, 1], [1, 0]] * info["total_episodes"]
    keys = ["actual_tcp", "target_tcp"]
    columns = {"observation.tcp_valid": valid}
    for side, key in enumerate(keys):
        columns[f"observation.{key}"] = [
            [offset + index + side / 2, 0, 0, 0, 0, 0, 1] if mask[side] else [0] * 7
            for index, mask in enumerate(valid)
        ]
    for key, values in columns.items():
        names = keys if key == "observation.tcp_valid" else ["x", "y", "z", "qx", "qy", "qz", "qw"]
        dtype = "int64" if key == "observation.tcp_valid" else "float32"
        info["features"][key] = {"dtype": dtype, "shape": [len(names)], "names": names}
        table = table.append_column(key, pa.array(values, type=pa.list_(pa.from_numpy_dtype(dtype), len(names))))
    (root / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(table, root / _DATA)
    return columns


@pytest.mark.parametrize("sources", ["ros", "umi", "both"])
def test_mix_tcp_observations(
    future_inputs: tuple[Path, Path, Path], tmp_path: Path, sources: str,
) -> None:
    """验证 JPEG 混合保留同帧位姿、有效标记和统计，缺列的来源补零。"""
    umi, ros, _ = future_inputs
    _attach_jpegs(umi, [12, 24, 36, 48, 64, 72])
    _attach_jpegs(ros, [110, 130, 150])
    left = _attach_tcp(umi, 10) if sources != "ros" else {}
    right = _attach_tcp(ros, 20) if sources != "umi" else {}
    output = tmp_path / "mixed"
    prepare_act_mix(umi, ros, None, output, repo_id="local/mixed", action_source="future_state")
    table = pq.read_table(sorted(output.glob("data/*/*.parquet")))
    stats = json.loads((output / "meta/stats.json").read_text())
    features = load_info(output)["features"]
    for key, values in (left or right).items():
        zeros = [0] * len(values[0])
        expected = left.get(key, [zeros] * 6) + right.get(key, [zeros] * 3)
        assert table[key].to_pylist() == expected
        assert features[key] == load_info(umi if left else ros)["features"][key]
        np.testing.assert_allclose(stats[key]["mean"], np.mean(expected, axis=0))


def test_mix_invalid_tcp(mix_inputs: tuple[Path, Path, Path], tmp_path: Path) -> None:
    """拒绝无效的 TCP 标记，避免把损坏的数据发布为训练集。"""
    umi, ros, raw = mix_inputs
    _attach_tcp(ros, 20)
    table = pq.read_table(ros / _DATA)
    key = "observation.tcp_valid"
    pq.write_table(table.set_column(table.schema.get_field_index(key), key, pa.array([[1, 2]] * 3)), ros / _DATA)
    output = tmp_path / "mixed"
    with pytest.raises(ValueError, match="tcp_valid"):
        prepare_act_mix(umi, ros, raw, output, repo_id="local/mixed")
    assert not output.exists()
