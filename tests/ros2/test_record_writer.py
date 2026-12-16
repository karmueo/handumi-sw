"""验证 ROS 录制工作进程的数据对齐、续录和失败隔离。"""

from __future__ import annotations

import importlib
import json
import os
import select
import socket
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import ModuleType
from typing import BinaryIO

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from handumi.dataset.jpeg import RIGHT_WRIST, read_episode_jpegs


@pytest.fixture
def writer(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """按 ROS 安装后的脚本运行方式加载录制器的同目录模块。"""
    scripts = Path(__file__).resolve().parents[2] / "ros2/src/umi_record/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module("record_dataset")


def _sample(
    index: int, offset: float = 0.0, gripper: float | None = None,
) -> tuple[int, list[float], list[float], bytes]:
    """生成独立颜色的腕部图像和随帧变化的实测开度，使其与夹爪指令可区分。"""
    bgr = np.full((64, 96, 3), (45 + index * 35, 60, 200), dtype=np.uint8)
    ok, jpeg = cv2.imencode(".jpg", bgr)
    assert ok
    default_openings = (0.9, 0.5, 0.85, 0.95)
    opening = (
        default_openings[index]
        if gripper is None and index < len(default_openings)
        else (0.9 if gripper is None else gripper)
    )
    state = [offset + index / 10 + joint / 100 for joint in range(7)] + [opening]
    command = [offset + index / 10 + 0.5 + joint / 100 for joint in range(7)] + [0.2]
    return 1 + 33_333_333 * index, state, command, jpeg.tobytes()


def _write_episode(
    session: object, offset: float = 0.0, openings: list[float] | None = None,
) -> None:
    """送入采样点并保存具备下一拍动作的观测，默认写入 4 帧完整开合回合。"""
    episode = session.episode()
    values = [None] * 4 if openings is None else openings
    for index, gripper in enumerate(values):
        episode.add(*_sample(index, offset, gripper=gripper))
    episode.finish()


def _snapshot(path: Path) -> dict[str, str]:
    """记录已发布目录中的文件内容，用于比较失败前后。"""
    return {
        str(item.relative_to(path)): sha256(item.read_bytes()).hexdigest()
        for item in path.rglob("*")
        if item.is_file()
    }


@pytest.mark.parametrize("custom_output", [False, True])
@pytest.mark.parametrize("inference_session", [False, True])
def test_convert_cli_output(
    writer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], custom_output: bool, inference_session: bool,
) -> None:
    """验证原始目录和推理会话的默认路径、显式输出、进度及防覆盖检查。"""
    monkeypatch.chdir(tmp_path)
    name = "infer_record_20261210_160046" if inference_session else "umi_teleop_record_20261209162047"
    source = Path("outputs") / name
    raw_source = source / "raw" if inference_session else source
    with writer.RecordDataset(raw_source, "local/test", "pick") as session:
        _write_episode(session)
    output = Path("custom") if custom_output else Path("outputs") / f"lerobot_{name}"
    argv = ["convert", str(source)]
    if custom_output:
        argv.extend(["--output", str(output)])
    monkeypatch.setattr(sys, "argv", argv)
    converter = importlib.import_module("convert_record")
    converter.main()
    assert (output / "meta/info.json").is_file()
    messages = capsys.readouterr()
    assert f"LeRobot 数据集已保存到 {output}" in messages.out
    assert "转换完成" in messages.err and "3/3" in messages.err
    with pytest.raises(SystemExit) as error:
        converter.main()
    assert error.value.code == 2
    assert "尚不存在" in capsys.readouterr().err


def test_next_frame_labels_and_resume(
    writer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证回合顺序、原始 JPEG、默认的下一拍实测关节角和夹爪开度。"""
    converter = importlib.import_module("convert_record")
    second_ready = Event()
    prepare = converter._prepare_episode

    def prepare_out_of_order(path: Path, *args: object) -> object:
        """让第二个工作线程先交付已准备好的回合。"""
        if path.name == "000000":
            assert second_ready.wait(timeout=10)
        result = prepare(path, *args)
        if path.name == "000001":
            second_ready.set()
        return result

    monkeypatch.setattr(converter, "_prepare_episode", prepare_out_of_order)
    output = tmp_path / "recording"
    with writer.RecordDataset(output, "local/test", "pick") as session:
        _write_episode(session)

    old_video = output / "episodes/000000/right_wrist.avi"
    with av.open(str(old_video)) as video:
        assert [bytes(pkt) for pkt in video.demux(video=0) if pkt.size] == [
            _sample(i)[3] for i in range(4)
        ]
    old_video_inode = old_video.stat().st_ino
    with writer.RecordDataset(output, "local/test", "pick", resume=True) as session:
        assert session.saved_episodes == 1
        cancelled = session.episode()
        for index in range(3):
            cancelled.add(*_sample(index, 10.0))
        cancelled.close()
        _write_episode(session, 1.0)
        assert (session.saved_episodes, session.saved_frames) == (2, 8)
    assert old_video.stat().st_ino == old_video_inode

    converted = tmp_path / "converted"
    before = _snapshot(output)
    converter.convert(output, converted)
    assert _snapshot(output) == before
    with pytest.raises(ValueError, match="尚不存在"):
        converter.convert(output, converted)
    with pytest.raises(ValueError, match="旧 LeRobot"):
        writer.RecordDataset(converted, "local/test", "pick", resume=True)
    dataset = LeRobotDataset("local/test", root=converted, video_backend="pyav")
    assert (dataset.num_episodes, dataset.num_frames, dataset.fps) == (2, 6, 30)
    assert dataset.features["observation.state"]["names"] == writer.JOINT_NAMES
    assert dataset.features["action"]["names"] == writer.JOINT_NAMES
    assert dataset.features[RIGHT_WRIST]["dtype"] == "image"
    assert not (converted / "videos").exists()
    for episode in range(2):
        assert read_episode_jpegs(converted, episode) == [_sample(i)[3] for i in range(3)]
    for start, offset in ((0, 0.0), (3, 1.0)):
        for index in range(3):
            frame = dataset[start + index]
            assert int(frame["episode_index"]) == start // 3
            assert int(frame["frame_index"]) == index
            assert np.allclose(frame["observation.state"], _sample(index, offset)[1])
            np.testing.assert_allclose(frame["action"], _sample(index + 1, offset)[1])
            jpeg = _sample(index)[3]
            bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            expected = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255
            np.testing.assert_array_equal(frame[RIGHT_WRIST], expected)


def test_parallel_convert_failure_can_be_retried(
    writer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """第一回合已暂存时第二回合失败，最终目录保留给下一次转换。"""
    source, output = tmp_path / "raw", tmp_path / "derived"
    with writer.RecordDataset(source, "local/test", "pick") as session:
        _write_episode(session)
        _write_episode(session, 1.0)
    original = _snapshot(source)
    converter = importlib.import_module("convert_record")
    prepare, save = converter._prepare_episode, converter._save_episode
    first_saved = Event()

    def prepare_with_failure(path: Path, *args: object) -> object:
        """模拟另一工作线程在首回合暂存后报告写入故障。"""
        if path.name == "000001":
            assert first_saved.wait(timeout=10)
            raise RuntimeError("模拟并行暂存失败")
        return prepare(path, *args)

    def save_first(*args: object) -> None:
        """确认首回合已写入临时数据集。"""
        save(*args)
        first_saved.set()

    with pytest.raises(ValueError, match="正整数"):
        converter.convert(source, output, workers=0)
    with monkeypatch.context() as patch:
        patch.setattr(converter, "_prepare_episode", prepare_with_failure)
        patch.setattr(converter, "_save_episode", save_first)
        with pytest.raises(RuntimeError, match="模拟并行暂存失败"):
            converter.convert(source, output, workers=2)

    assert not output.exists()
    assert not list(tmp_path.glob(".derived.convert-*"))
    assert _snapshot(source) == original
    converter.convert(source, output, workers=1)
    assert (output / "meta/info.json").is_file()


def test_failed_save_preserves_existing_generation(
    writer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """录像封口之后的失败也不能修改已保存回合或占用下一个编号。"""
    output = tmp_path / "recording"
    with writer.RecordDataset(output, "local/test", "pick") as session:
        _write_episode(session)
        original = _snapshot(output)

        def fail_publish(*args: object, **kwargs: object) -> None:
            """模拟完整暂存目录发布失败。"""
            raise OSError("发布失败")

        with monkeypatch.context() as patch:
            patch.setattr(writer, "_atomic_publish", fail_publish)
            with pytest.raises(OSError, match="发布失败"):
                _write_episode(session, 1.0)
        assert _snapshot(output) == original
        assert (session.saved_episodes, session.saved_frames) == (1, 4)
        assert not list(tmp_path.glob(".recording.episode-*"))
        _write_episode(session, 2.0)

    rows = pq.read_table(output / "episodes/000001/samples.parquet").to_pylist()
    assert [row["frame_index"] for row in rows] == [0, 1, 2, 3]
    assert rows[-1]["state"][0] == pytest.approx(2.3)


@pytest.mark.parametrize("fault", ["rows", "jpeg"])
def test_fill_origin_and_corrupt_input(writer: ModuleType, tmp_path: Path, fault: str) -> None:
    """补图保留原字节和实际取戳，损坏的采样表或 JPEG 拒绝发布。"""
    root = tmp_path / "raw"
    with writer.RecordDataset(root, "local/test", "pick") as session:
        episode = session.episode()
        episode.add(*_sample(0))
        episode.add(*_sample(1)[:3], _sample(0)[3], image_stamp_ns=1)
        episode.add(*_sample(2))
        episode.finish()
    table = root / "episodes/000000/samples.parquet"
    rows = pq.read_table(table)
    assert rows["image_stamp_ns"].to_pylist() == [1, 1, _sample(2)[0]]
    assert rows["stamp_ns"].to_pylist() == [_sample(i)[0] for i in range(3)]
    converter = importlib.import_module("convert_record")
    converter.convert(root, tmp_path / "filled")
    assert read_episode_jpegs(tmp_path / "filled", 0) == [_sample(0)[3]] * 2
    if fault == "rows":
        pq.write_table(rows.slice(0, 2), table)
        expected = "不匹配"
    else:
        with writer.MjpegAvi(table.with_name("right_wrist.avi"), width=96, height=64) as avi:
            for jpeg in (_sample(0)[3], _sample(0)[3][:-2], _sample(2)[3]):
                avi.append(jpeg)
        expected = "JPEG 帧不完整"
    with pytest.raises(ValueError, match=expected):
        converter.convert(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_requires_next_sample_and_exclusive_lock(writer: ModuleType, tmp_path: Path) -> None:
    """单帧回合无下一拍标签，并行写入会被拒绝。"""
    output = tmp_path / "recording"
    with writer.RecordDataset(output, "local/test", "pick") as session:
        with pytest.raises(BlockingIOError):
            writer.RecordDataset(output, "local/test", "pick")
        episode = session.episode()
        episode.add(*_sample(0))
        with pytest.raises(ValueError, match="两个"):
            episode.finish()
        assert not output.exists()


def _receive(stream: BinaryIO) -> dict:
    """限制工作进程回复的等待时间，避免测试因断连而挂住。"""
    readable, _, _ = select.select([stream], [], [], 20)
    assert readable
    line = stream.readline()
    assert line
    return json.loads(line)


@pytest.mark.parametrize("kind", ["frame", "workspace_frame"])
def test_inherited_ipc_cancels_bad_frame_and_accepts_next_episode(tmp_path: Path, kind: str) -> None:
    """JPEG 格式错误只取消当前编号，晚到帧不会污染下一个回合。"""
    worker = Path(__file__).resolve().parents[2] / "ros2/src/umi_record/scripts/record_worker.py"
    output = tmp_path / "ipc-recording"
    parent, child = socket.socketpair()
    with parent, child:
        args = [
            sys.executable, str(worker), "--ipc-fd", str(child.fileno()), "--output-dir",
            str(output), "--repo-id", "local/ipc-test", "--task", "pick", "--no-preview",
        ]
        process = subprocess.Popen(args, pass_fds=(child.fileno(),))
        child.close()
        try:
            with (
                os.fdopen(os.dup(parent.fileno()), "wb") as send,
                os.fdopen(os.dup(parent.fileno()), "rb", buffering=0) as replies,
            ):
                def command(kind: str, *, jpeg: bytes = b"", **fields: object) -> None:
                    """按管道协议发送控制消息或带 JPEG 尾部的采样消息。"""
                    header = {"kind": kind, **fields}
                    if kind in {"frame", "workspace_frame"}:
                        header["jpeg_size"] = len(jpeg)
                    send.write(json.dumps(header).encode() + b"\n" + jpeg)
                    send.flush()

                assert _receive(replies) == {"kind": "ready", "saved_episodes": 0}
                command("start", episode=1, workspace=kind == "workspace_frame")
                assert _receive(replies) == {"kind": "started", "episode": 1}
                stamp, state, target, _ = _sample(0)
                command(kind, episode=1, stamp_ns=stamp, state=state, command=target, jpeg=b"bad")
                error = _receive(replies)
                assert (error["kind"], error["episode"]) == ("error", 1)
                command(kind, episode=1, stamp_ns=stamp, state=state, command=target, jpeg=b"bad")
                command("cancel", episode=1)
                assert _receive(replies) == {"kind": "cancelled", "episode": 1}
                command("start", episode=2)
                assert _receive(replies) == {"kind": "started", "episode": 2}
                for index in range(4):
                    stamp, state, target, jpeg = _sample(index)
                    command("frame", episode=2, stamp_ns=stamp, state=state, command=target, jpeg=jpeg)
                command("finish", episode=2)
                assert _receive(replies) == {"kind": "saved", "episode": 2, "saved_episodes": 1}
                command("quit")
                assert _receive(replies) == {"kind": "bye"}
            assert process.wait(timeout=5) == 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

    data = pq.read_table(output / "episodes/000000/samples.parquet")
    assert data["frame_index"].to_pylist() == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("openings", "expected"),
    [
        ([0.9, 0.5, 0.9], True),
        ([0.8, 0.79, 0.8], True),
        ([0.5, 0.9, 0.5, 0.9], True),
        ([0.9, 0.5, 0.9, 0.4, 0.85], True),
        ([0.9, 0.8, 0.9], False),
        ([0.95, 0.95, 0.95], False),
        ([0.4, 0.4, 0.4], False),
        ([0.9, 0.5, 0.5], False),
        ([0.5, 0.9, 0.9], False),
        ([0.75, 0.4, 0.95], False),
        ([0.5, 0.9, 0.5], False),
        ([], False),
        ([0.9], False),
        ([0.9, 0.5], False),
    ],
)
def test_has_complete_gripper_cycle(
    writer: ModuleType, openings: list[float], expected: bool,
) -> None:
    """检查完整夹爪开合判定及 0.8 阈值边界。"""
    converter = importlib.import_module("convert_record")
    assert converter._has_complete_gripper_cycle(openings) is expected


@pytest.mark.parametrize("action_source", [None, "command", "future_state"])
def test_convert_skips_incomplete_gripper_episodes(
    writer: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch, action_source: str | None,
) -> None:
    """三种调用方式保留相同的回合、观测与 JPEG，按动作来源核对全部标签及映射。"""
    source, output = tmp_path / "raw", tmp_path / "converted"
    with writer.RecordDataset(source, "local/test", "pick") as session:
        _write_episode(session, 0.0, [0.9, 0.5, 0.6, 0.85])
        _write_episode(session, 1.0, [0.95, 0.9, 0.88, 0.92])
        _write_episode(session, 2.0, [0.9, 0.4, 0.5, 0.7])
        _write_episode(session, 3.0, [0.85, 0.3, 0.9, 0.95])

    converter = importlib.import_module("convert_record")
    argv = ["convert", str(source), "--output", str(output), "--workers", "2"]
    if action_source is not None:
        argv.extend(["--action-source", action_source])
    monkeypatch.setattr(sys, "argv", argv)
    converter.main()

    stderr = capsys.readouterr().err
    assert "跳过夹爪开合不完整的回合（2/4）：000001, 000002" in stderr
    dataset = LeRobotDataset("local/test", root=output, video_backend="pyav")
    assert (dataset.num_episodes, dataset.num_frames) == (2, 6)
    for episode, raw_index in enumerate([0, 3]):
        table = pq.read_table(source / f"episodes/{raw_index:06d}/samples.parquet")
        states = np.asarray(table["state"].to_pylist(), dtype=np.float32)
        actions = states[1:]
        if action_source == "command":
            actions = np.asarray(table["command"].to_pylist(), dtype=np.float32)[1:]
            actions[:, 7] = states[1:, 7]
        assert read_episode_jpegs(output, episode) == [_sample(i)[3] for i in range(3)]
        for frame_index in range(3):
            frame = dataset[episode * 3 + frame_index]
            np.testing.assert_array_equal(frame["observation.state"], states[frame_index])
            np.testing.assert_array_equal(frame["action"], actions[frame_index])
    convert_meta = json.loads((output / "meta/handumi_convert.json").read_text(encoding="utf-8"))
    assert convert_meta == {
        "schema_version": 2,
        "action_source": action_source or "future_state",
        "arm_action": "command[t+1]" if action_source == "command" else "feedback[t+1]",
        "gripper_action": "feedback[t+1]",
        "gripper_cycle_threshold": 0.8,
        "total_raw_episodes": 4,
        "source_episode_indices": [0, 3],
        "skipped_episodes": [
            {"source_episode_index": 1, "reason": "incomplete_gripper_cycle"},
            {"source_episode_index": 2, "reason": "incomplete_gripper_cycle"},
        ],
    }


def test_convert_rejects_unknown_action_source(writer: ModuleType, tmp_path: Path) -> None:
    """直接调用转换接口时也拒绝未知标签，避免静默生成错误数据。"""
    converter = importlib.import_module("convert_record")
    with pytest.raises(ValueError, match="--action-source"):
        converter.convert(tmp_path / "raw", tmp_path / "converted", action_source="unknown")
    assert not (tmp_path / "converted").exists()


def test_convert_raises_when_all_episodes_incomplete(
    writer: ModuleType, tmp_path: Path,
) -> None:
    """全部回合都缺少完整夹爪开合时报错且不生成输出目录。"""
    source, output = tmp_path / "raw", tmp_path / "converted"
    with writer.RecordDataset(source, "local/test", "pick") as session:
        _write_episode(session, 0.0, [0.95, 0.9, 0.85, 0.92])
        _write_episode(session, 1.0, [0.9, 0.5, 0.4, 0.3])

    converter = importlib.import_module("convert_record")
    with pytest.raises(ValueError, match="没有包含完整夹爪开合的回合"):
        converter.convert(source, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".converted.convert-*"))


@pytest.mark.parametrize("mode", ["command", "future_state"])
def test_return_samples_preserve_feedback_without_fabricating_commands(
    writer: ModuleType, tmp_path: Path, mode: str,
) -> None:
    """回位段完成张爪，指令模式在边界截断，反馈模式保留回位和末拍。"""
    source, output = tmp_path / "raw", tmp_path / "converted"
    with writer.RecordDataset(source, "local/test", "pick") as session:
        episode = session.episode()
        for index in range(4):
            stamp, state, command, jpeg = _sample(index)
            episode.add(stamp, state, command if index < 2 else None, jpeg)
        episode.finish()
    raw = pq.read_table(source / "episodes/000000/samples.parquet")
    assert raw["command_source"].to_pylist() == ["published", "published", "return", "return"]
    assert raw["command"].to_pylist()[2:] == [None, None]
    info = json.loads((source / "meta/info.json").read_text())
    assert info["command_semantics"] == "published_or_null_during_return"
    converter = importlib.import_module("convert_record")
    converter.convert(source, output, action_source=mode)
    table = pq.read_table(sorted(output.glob("data/*/*.parquet")))
    expected = raw["state"].to_pylist()[1:]
    if mode == "command":
        expected = [raw["command"][1].as_py()[:7] + [expected[0][7]]]
    assert table["action"].to_pylist() == expected
    assert read_episode_jpegs(output, 0) == [_sample(i)[3] for i in range(len(expected))]


def test_return_requires_two_published_samples_for_command(writer: ModuleType, tmp_path: Path) -> None:
    """过早回位时没有下一拍指令，拒绝发布空回合，反馈模式仍可用。"""
    source = tmp_path / "raw"
    with writer.RecordDataset(source, "local/test", "pick") as session:
        episode = session.episode()
        for index in range(3):
            stamp, state, command, jpeg = _sample(index)
            episode.add(stamp, state, command if index == 0 else None, jpeg)
        episode.finish()
    converter = importlib.import_module("convert_record")
    with pytest.raises(ValueError, match="遥操指令不足两帧"):
        converter.convert(source, tmp_path / "bad", action_source="command")
    assert not (tmp_path / "bad").exists()
    converter.convert(source, tmp_path / "feedback")


def test_resume_legacy_commands(writer: ModuleType, tmp_path: Path) -> None:
    """旧数据只读转换不改清单，续录后旧回合和带来源的新回合均可转换。"""
    source = tmp_path / "raw"
    with writer.RecordDataset(source, "local/test", "pick") as session:
        _write_episode(session)
    samples = source / "episodes/000000/samples.parquet"
    pq.write_table(pq.read_table(samples).drop(["command_source", "actual_tcp", "target_tcp"]), samples)
    info = source / "meta/info.json"
    meta = json.loads(info.read_text())
    meta["command_semantics"] = "same_sample_published_command"
    info.write_text(json.dumps(meta))
    converter = importlib.import_module("convert_record")
    converter.convert(source, tmp_path / "old")
    assert json.loads(info.read_text()) == meta
    old = LeRobotDataset("local/test", root=tmp_path / "old", video_backend="pyav")
    np.testing.assert_array_equal(old[0]["observation.tcp_valid"], [0, 0])
    for key in ("actual_tcp", "target_tcp"):
        np.testing.assert_array_equal(old[0][f"observation.{key}"], np.zeros(7))
    with writer.RecordDataset(source, "local/test", "pick", resume=True) as session:
        _write_episode(session)
    assert json.loads(info.read_text())["command_semantics"] == "published_or_null_during_return"
    converter.convert(source, tmp_path / "both")


def test_tcp_after_missing_row_group(writer: ModuleType, tmp_path: Path) -> None:
    """首批位姿全空时仍可恢复写入，回位只保留实际位姿。"""
    output = tmp_path / "tcp"
    actual = [0.1, 0.2, 0.3, 0.0, 0.6, 0.0, 0.8]
    target = [0.4, 0.5, 0.6, 0.6, 0.0, 0.8, 0.0]
    _, state, command, jpeg = _sample(0)
    with writer.RecordDataset(output, "local/test", "pick") as session:
        episode = session.episode()
        for stamp in range(1, 129):
            episode.add(stamp, state, command, jpeg)
        episode.add(129, state, command, jpeg, actual_tcp=actual, target_tcp=target)
        episode.add(130, state, None, jpeg, actual_tcp=actual, target_tcp=target)
        episode.finish()
    table = pq.read_table(output / "episodes/000000/samples.parquet")
    assert table["actual_tcp"].to_pylist() == [None] * 128 + [actual, actual]
    assert table["target_tcp"].to_pylist() == [None] * 128 + [target, None]


def test_invalid_tcp(writer: ModuleType, tmp_path: Path) -> None:
    """拒绝维度错误或非有限的 TCP 样本。"""
    with writer.RecordDataset(tmp_path / "tcp", "local/test", "pick") as session:
        episode = session.episode()
        try:
            with pytest.raises(TypeError, match="TCP"):
                episode.add(*_sample(0), actual_tcp=[0.0] * 6)
            with pytest.raises(ValueError, match="TCP"):
                episode.add(*_sample(0), target_tcp=[float("nan")] * 7)
        finally:
            episode.close()


def test_invalid_tcp_quaternions_are_missing(writer: ModuleType, tmp_path: Path) -> None:
    """坏四元数只使本路位姿失效，旧表中的坏值也不能被转换为有效观测。"""
    source, output = tmp_path / "raw", tmp_path / "converted"
    valid = [1, 2, 3, 0, 0, 0, 1]
    zero = [0] * 7
    scaled = [1, 2, 3, 0, 0, 0, 2]
    with writer.RecordDataset(source, "local/test", "pick") as session:
        episode = session.episode()
        for index, (actual, target) in enumerate([(zero, valid), (valid, scaled), (valid, valid), (valid, valid)]):
            episode.add(*_sample(index), actual_tcp=actual, target_tcp=target)
        episode.finish()
    path = source / "episodes/000000/samples.parquet"
    table = pq.read_table(path)
    assert table["actual_tcp"].to_pylist() == [None, valid, valid, valid]
    assert table["target_tcp"].to_pylist() == [valid, None, valid, valid]
    # 模拟旧录制器已将非单位四元数写入原表。
    rows = table.to_pylist()
    rows[2].update(actual_tcp=scaled, target_tcp=zero)
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    importlib.import_module("convert_record").convert(source, output)
    converted = pq.read_table(next(output.glob("data/*/*.parquet")))
    assert converted["observation.tcp_valid"].to_pylist() == [[0, 1], [1, 0], [0, 0]]
    assert converted["observation.actual_tcp"].to_pylist() == [zero, valid, zero]
    assert converted["observation.target_tcp"].to_pylist() == [valid, zero, zero]


@pytest.mark.parametrize("mode", ["future_state", "command"])
def test_convert_tcp_observations(writer: ModuleType, tmp_path: Path, mode: str) -> None:
    """两路 TCP 跟随当前图像，缺失和回位分别标记，不随下一拍动作平移。"""
    source, output = tmp_path / "raw", tmp_path / "converted"
    actual = [[i + 0.1, 0.2, 0.3, 0.0, 0.6, 0.0, 0.8] for i in range(5)]
    target = [[i + 0.4, 0.5, 0.6, 0.6, 0.0, 0.8, 0.0] for i in range(5)]
    with writer.RecordDataset(source, "local/test", "pick") as session:
        episode = session.episode()
        for index in range(5):
            stamp, state, command, jpeg = _sample(index)
            episode.add(
                stamp, state, command if index < 3 else None, jpeg,
                actual_tcp=None if index == 1 else actual[index], target_tcp=target[index],
            )
        episode.finish()
    importlib.import_module("convert_record").convert(source, output, action_source=mode)
    dataset = LeRobotDataset("local/test", root=output, video_backend="pyav")
    assert len(dataset) == (4 if mode == "future_state" else 2)
    assert dataset.features["observation.tcp_valid"]["names"] == ["actual_tcp", "target_tcp"]
    for key in ("observation.actual_tcp", "observation.target_tcp"):
        assert dataset.features[key]["names"] == ["x", "y", "z", "qx", "qy", "qz", "qw"]
    for index in range(len(dataset)):
        frame = dataset[index]
        np.testing.assert_array_equal(frame["observation.tcp_valid"], [index != 1, index < 3])
        np.testing.assert_allclose(frame["observation.actual_tcp"], actual[index] if index != 1 else np.zeros(7))
        np.testing.assert_allclose(frame["observation.target_tcp"], target[index] if index < 3 else np.zeros(7))


@pytest.fixture
def legacy_tcp_input(
    writer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[ModuleType, Path, Path]:
    """构造旧版五列回合、带回位标记的回合以及已有在线 TCP 的回合。"""
    root = tmp_path / "raw"
    calibration = tmp_path / "tool.yaml"
    calibration.write_text("test calibration")
    with writer.RecordDataset(root, "local/test", "pick") as session:
        _write_episode(session)
        episode = session.episode()
        for index in range(4):
            stamp, state, command, jpeg = _sample(index)
            episode.add(stamp, state, command if index < 2 else None, jpeg)
        episode.finish()
        _write_episode(session)
    for index in range(2):
        path = root / f"episodes/{index:06d}/samples.parquet"
        drop = ["actual_tcp", "target_tcp"]
        if index == 0:
            drop.append("command_source")
        pq.write_table(pq.read_table(path).drop(drop), path)
    info = root / "meta/info.json"
    meta = json.loads(info.read_text())
    meta["command_semantics"] = "same_sample_published_command"
    info.write_text(json.dumps(meta))
    migration = importlib.import_module("migrate_tcp")

    def fake_fk(executable: Path, tool: Path, joints: np.ndarray) -> np.ndarray:
        """用前三轴弧度代替平移，使错帧、混用反馈与指令可直接检测。"""
        assert tool.read_bytes() == calibration.read_bytes()
        return np.column_stack((joints[:, :3], np.tile([0, 0, 0, 1], (len(joints), 1))))

    monkeypatch.setattr(migration, "_fk", fake_fk)
    return migration, root, calibration


@pytest.mark.parametrize("dry_run", [True, False])
def test_migrate_rejects_unmarked_null_commands(
    legacy_tcp_input: tuple[ModuleType, Path, Path], dry_run: bool,
) -> None:
    """缺少来源列时不能把尾部空指令推断成回位，预检与正式迁移均不得发布文件。"""
    migration, root, tool = legacy_tcp_input
    path = root / "episodes/000001/samples.parquet"
    pq.write_table(pq.read_table(path).drop(["command_source"]), path)
    before = _snapshot(root)
    with pytest.raises(ValueError, match="回合 000001.*未标记来源的原始指令不能为空"):
        migration.migrate(root, Path("fk"), tool, dry_run=dry_run)
    assert _snapshot(root) == before
    assert not (root.parent / "raw_backup_before_tcp").exists()


def test_migrate_tcp_and_resume(
    legacy_tcp_input: tuple[ModuleType, Path, Path], writer: ModuleType, tmp_path: Path,
) -> None:
    """预检不落盘，迁移保留旧列和视频，模拟续录后转换及混合保留同帧 TCP。"""
    from handumi.dataset.act_mix import prepare_act_mix

    migration, root, tool = legacy_tcp_input
    before = _snapshot(root)
    backup = tmp_path / "raw_backup_before_tcp"
    migration.migrate(root, Path("fk"), tool, dry_run=True)
    assert not backup.exists() and _snapshot(root) == before
    migration.migrate(root, Path("fk"), tool)
    report = json.loads((root / "meta/tcp_migration.json").read_text())
    assert report["episodes"] == [0, 1] and report["frames"] == 8
    assert report["calibration_sha256"] == sha256(tool.read_bytes()).hexdigest()
    for name, digest in before.items():
        if name.endswith("samples.parquet") and "000002" not in name:
            assert sha256((backup / name).read_bytes()).hexdigest() == digest
            old, new = (pq.read_table(base / name) for base in (backup, root))
            assert new.select(old.column_names).equals(old)
            assert new.schema.equals(writer.SAMPLE_SCHEMA)
            for row in new.to_pylist():
                np.testing.assert_array_equal(row["actual_tcp"][:3], row["state"][:3])
                if row["command"] is None:
                    assert row["target_tcp"] is None
                else:
                    np.testing.assert_array_equal(row["target_tcp"][:3], row["command"][:3])
        else:
            assert sha256((root / name).read_bytes()).hexdigest() == digest
    assert not list(backup.rglob("*.avi"))
    with writer.RecordDataset(root, "local/test", "pick", resume=True) as session:
        assert session.saved_episodes == 3
        episode = session.episode()
        for index in range(4):
            episode.add(*_sample(index), actual_tcp=[1, 2, 3, 0, 0, 0, 1], target_tcp=[4, 5, 6, 0, 0, 0, 1])
        episode.finish()
    after = _snapshot(root)
    migration.migrate(root, Path("fk"), tool)
    assert _snapshot(root) == after
    converter = importlib.import_module("convert_record")
    virtual, real, mixed = (tmp_path / name for name in ("virtual", "real", "mixed"))
    converter.convert(root, virtual)
    converter.convert(root, real)
    prepare_act_mix(virtual, real, root, mixed, repo_id="local/mixed", action_source="future_state")
    table = pq.read_table(sorted(mixed.glob("data/*/*.parquet")))
    assert table["observation.tcp_valid"].to_pylist()[12:] == (
        [[1, 1]] * 5 + [[1, 0]] + [[0, 0]] * 3 + [[1, 1]] * 3
    )
    assert table["observation.actual_tcp"][-1].as_py() == [1, 2, 3, 0, 0, 0, 1]


def test_migrate_tcp_rollback_and_retry(
    legacy_tcp_input: tuple[ModuleType, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """第二次替换失败时恢复旧表，模拟强制中断后重跑只补齐未完成的表。"""
    migration, root, tool = legacy_tcp_input
    before = _snapshot(root)
    replace = os.replace
    second = root / "episodes/000001/samples.parquet"

    def fail_second(src: Path, dest: Path) -> None:
        """模拟单次写入错误。"""
        if dest == second:
            monkeypatch.setattr(os, "replace", replace)
            raise OSError("写入中断")
        replace(src, dest)

    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(OSError, match="写入中断"):
        migration.migrate(root, Path("fk"), tool)
    assert _snapshot(root) == before
    migration.migrate(root, Path("fk"), tool)
    first = root / "episodes/000000/samples.parquet"
    inode = first.stat().st_ino
    second.write_bytes((root.parent / "raw_backup_before_tcp/episodes/000001/samples.parquet").read_bytes())
    (root / "meta/tcp_migration.json").unlink()
    migration.migrate(root, Path("fk"), tool)
    assert first.stat().st_ino == inode
    assert "actual_tcp" in pq.read_schema(second).names


def test_migrate_tcp_lock_and_invalid_input(
    legacy_tcp_input: tuple[ModuleType, Path, Path], writer: ModuleType,
) -> None:
    """拒绝并发录制、缺失标定和仅有部分位姿列的回合。"""
    migration, root, tool = legacy_tcp_input
    with writer.RecordDataset(root, "local/test", "pick", resume=True):
        with pytest.raises(BlockingIOError):
            migration.migrate(root, Path("fk"), tool)
    with pytest.raises(FileNotFoundError):
        migration.migrate(root, Path("fk"), root / "missing.yaml")
    path = root / "episodes/000002/samples.parquet"
    pq.write_table(pq.read_table(path).drop(["actual_tcp"]), path)
    before = _snapshot(root)
    with pytest.raises(ValueError, match="部分 TCP"):
        migration.migrate(root, Path("fk"), tool)
    assert _snapshot(root) == before


@pytest.mark.skipif(os.environ.get("HANDUMI_ROS_INTEGRATION") != "1", reason="需要已构建的离线 RM75B SDK")
def test_tcp_fk_sdk(writer: ModuleType, tmp_path: Path) -> None:
    """使用独立 URDF 参考姿态检查 SDK 法兰、米制工具偏移、四元数顺序和无效标定。"""
    from scipy.spatial.transform import Rotation

    migration = importlib.import_module("migrate_tcp")
    prefix = subprocess.check_output(["ros2", "pkg", "prefix", "umi_teleop"], text=True).strip()
    executable = Path(prefix) / "lib/umi_teleop/tcp_fk"
    tool = tmp_path / "tool.yaml"
    tool.write_text("T_end_tcp: [[1,0,0,0],[0,1,0,0],[0,0,1,0.1],[0,0,0,1]]")
    q = np.array([[0.21, -0.4, -0.31, 1.25, 0.2, 0.79, 0.53]])
    pose = migration._fk(executable, tool, q)[0]
    reference = Rotation.from_quat([0.258822136, 0.679794549, 0.290297775, 0.621785875])
    flange = np.array([0.204290714, -0.038689225, 0.602805468])
    np.testing.assert_allclose(pose[:3], flange + reference.apply([0, 0, 0.1]), atol=1e-4)
    assert (reference.inv() * Rotation.from_quat(pose[3:])).magnitude() < 1e-4
    tool.write_text("T_end_tcp: []")
    with pytest.raises(ValueError, match="正解失败"):
        migration._fk(executable, tool, q)


def _write_workspace_episode(session: object, stamps: list[int], published: int = 4) -> list[bytes]:
    """固定相机采用独立分辨率和指定的纳秒时间轴，返回原始 JPEG 供逐字节核对。"""
    episode = session.episode(workspace=True)
    for index in range(4):
        stamp, state, command, jpeg = _sample(index)
        episode.add(stamp, state, command if index < published else None, jpeg)
    frames = []
    for index, stamp in enumerate(stamps):
        ok, data = cv2.imencode(".jpg", np.full((48, 80, 3), 40 + index * 50, np.uint8))
        assert ok
        frames.append(data.tobytes())
        episode.add_workspace(stamp, frames[-1])
    episode.finish()
    return frames


@pytest.mark.parametrize("source", ["future_state", "command"])
def test_workspace_dual_conversion(writer: ModuleType, tmp_path: Path, source: str) -> None:
    """固定视角帧数独立，等距取早帧，导出两路原始 JPEG 并由 LeRobot 读回。"""
    converter = importlib.import_module("convert_record")
    raw, output = tmp_path / "raw", tmp_path / "converted"
    stamps = [1, 66_666_667]
    with writer.RecordDataset(raw, "local/test", "pick") as session:
        frames = _write_workspace_episode(session, stamps)
    path = raw / "episodes/000000"
    assert pq.read_table(path / "workspace.parquet").to_pydict() == {"frame_index": [0, 1], "stamp_ns": stamps}
    with av.open(str(path / "workspace.avi")) as video:
        assert [bytes(pkt) for pkt in video.demux(video=0) if pkt.size] == frames
    converter.convert(raw, output, action_source=source)
    dataset = LeRobotDataset("local/test", root=output, video_backend="pyav")
    key = "observation.images.workspace"
    assert dataset.num_frames == 3
    assert dataset[0][key].shape == (3, 48, 80)
    assert dataset[0][RIGHT_WRIST].shape == (3, 64, 96)
    table = pq.read_table(output / "data", columns=[key])
    assert [row["bytes"] for row in table[key].to_pylist()] == [frames[0], frames[0], frames[1]]


def test_workspace_mixed_resume_and_filter(writer: ModuleType, tmp_path: Path) -> None:
    """单路续录双路后明确选择视角，核对回合映射、超限跳过和仅腕图恢复路径。"""
    converter = importlib.import_module("convert_record")
    raw, both, wrist = tmp_path / "raw", tmp_path / "both", tmp_path / "wrist"
    with writer.RecordDataset(raw, "local/test", "pick") as session:
        _write_episode(session)
    with pytest.raises(ValueError, match="没有包含固定相机"):
        converter.convert(raw, both, cameras="both")
    with writer.RecordDataset(raw, "local/test", "pick", resume=True) as session:
        _write_workspace_episode(session, [40_000_001])
        _write_workspace_episode(session, [40_000_002])
    with writer.RecordDataset(raw, "local/test", "pick", resume=True) as session:
        assert session.workspace_size == (80, 48)
        episode = session.episode(workspace=True)
        with pytest.raises(ValueError, match="分辨率变化"):
            episode.add_workspace(1, _sample(0)[3])
        episode.close()
        _write_episode(session)
    before = _snapshot(raw)
    with pytest.raises(ValueError, match="--cameras wrist"):
        converter.convert(raw, both)
    assert not both.exists()
    converter.convert(raw, both, cameras="both")
    meta = json.loads((both / "meta/handumi_convert.json").read_text())
    assert meta["source_episode_indices"] == [1]
    assert meta["skipped_episodes"] == [
        {"source_episode_index": 0, "reason": "missing_workspace"},
        {"source_episode_index": 2, "reason": "workspace_out_of_sync"},
        {"source_episode_index": 3, "reason": "missing_workspace"},
    ]
    converter.convert(raw, wrist, cameras="wrist")
    info = json.loads((wrist / "meta/info.json").read_text())
    assert info["total_episodes"] == 4 and "observation.images.workspace" not in info["features"]
    assert _snapshot(raw) == before


def test_workspace_alignment_only_for_exported_frames(writer: ModuleType, tmp_path: Path) -> None:
    """指令模式无需匹配回位观测，实测模式若所有回合均超限则不发布结果。"""
    converter = importlib.import_module("convert_record")
    raw, output = tmp_path / "raw", tmp_path / "converted"
    with writer.RecordDataset(raw, "local/test", "pick") as session:
        _write_workspace_episode(session, [1], published=2)
    with pytest.raises(ValueError, match="固定相机无法对齐"):
        converter.convert(raw, output)
    assert not output.exists()
    converter.convert(raw, output, action_source="command")
    assert json.loads((output / "meta/info.json").read_text())["total_frames"] == 1


@pytest.mark.parametrize("fault", ["empty", "invalid", "duplicate", "cancel"])
def test_workspace_rejects_incomplete_episode(writer: ModuleType, tmp_path: Path, fault: str) -> None:
    """缺帧、损坏、时间倒退或取消时不会发布残缺回合或锁定分辨率。"""
    raw = tmp_path / "raw"
    with writer.RecordDataset(raw, "local/test", "pick") as session:
        episode = session.episode(workspace=True)
        for index in range(2):
            episode.add(*_sample(index))
        jpeg = _sample(0)[3]
        if fault == "empty":
            with pytest.raises(ValueError, match="没有固定相机帧"):
                episode.finish()
        else:
            episode.add_workspace(1, jpeg)
            if fault == "invalid":
                with pytest.raises(ValueError, match="JPEG"):
                    episode.add_workspace(2, jpeg[:-2])
            if fault == "duplicate":
                with pytest.raises(ValueError, match="时间戳"):
                    episode.add_workspace(1, jpeg)
            episode.close()
        assert not raw.exists() and session.workspace_size is None
        assert not list(tmp_path.glob(".raw.episode-*"))
        _write_workspace_episode(session, [1, 66_666_667])


@pytest.mark.parametrize("fault", ["missing", "short", "stale"])
def test_workspace_resume_rejects_corrupt_sidecar(writer: ModuleType, tmp_path: Path, fault: str) -> None:
    """续录时检测半套文件、视频和时间表帧数不符及非递增时间轴。"""
    raw = tmp_path / "raw"
    with writer.RecordDataset(raw, "local/test", "pick") as session:
        _write_workspace_episode(session, [1, 66_666_667])
    path = raw / "episodes/000000/workspace.parquet"
    if fault == "missing":
        path.unlink()
    else:
        stamps = [1] if fault == "short" else [1, 1]
        pq.write_table(pa.table({"frame_index": list(range(len(stamps))), "stamp_ns": stamps}), path)
    with pytest.raises(ValueError, match="固定相机"):
        writer.RecordDataset(raw, "local/test", "pick", resume=True)


def test_workspace_rejects_undecodable_jpeg(writer: ModuleType, tmp_path: Path) -> None:
    """保留头尾并引用不存在的 Huffman 表，确保坏帧无法发布且下一回合可保存。"""
    raw = tmp_path / "raw"
    jpeg = _sample(0)[3]
    selector = jpeg.index(b"\xff\xda") + 6
    damaged = jpeg[:selector] + b"\x33" + jpeg[selector + 1:]
    assert cv2.imdecode(np.frombuffer(damaged, np.uint8), cv2.IMREAD_COLOR) is None
    with writer.RecordDataset(raw, "local/test", "pick") as session:
        episode = session.episode(workspace=True)
        for index in range(2):
            episode.add(*_sample(index))
        episode.add_workspace(1, jpeg)
        episode.add_workspace(2, damaged)
        with pytest.raises(ValueError, match="固定相机第 1 帧"):
            episode.finish()
        assert not raw.exists() and session.workspace_size is None
        assert not list(tmp_path.glob(".raw.episode-*"))
        _write_workspace_episode(session, [1, 66_666_667])
        assert session.saved_episodes == 1


@pytest.mark.parametrize("bad_tail", [False, True])
def test_workspace_slow_decoder_does_not_block_writes(
    writer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_tail: bool,
) -> None:
    """暂停后台解码时仍能写入双路，封口须补验全部积压帧并拒绝坏尾帧。"""
    release = Event()
    checked = []
    decode = writer.decode_jpeg_bgr

    def slow_decode(jpeg: bytes, shape: tuple[int, ...], description: str) -> np.ndarray:
        """模拟解码落后于采集，记录每张实际解码的 JPEG。"""
        assert release.wait(timeout=5)
        checked.append(jpeg)
        if bad_tail and jpeg == frames[-1]:
            raise ValueError("固定相机尾帧损坏")
        return decode(jpeg, shape, description)

    monkeypatch.setattr(writer, "decode_jpeg_bgr", slow_decode)
    raw = tmp_path / "raw"
    frames = [cv2.imencode(".jpg", np.full((48, 80, 3), i * 10, np.uint8))[1].tobytes() for i in range(10)]
    with writer.RecordDataset(raw, "local/test", "pick") as session:
        episode = session.episode(workspace=True)
        try:
            for index, jpeg in enumerate(frames):
                episode.add(index + 1, *_sample(index % 4)[1:])
                episode.add_workspace(index + 1, jpeg)
        finally:
            release.set()
        if bad_tail:
            with pytest.raises(ValueError, match="尾帧损坏"):
                episode.finish()
        else:
            episode.finish()
        assert raw.exists() != bad_tail
        assert sorted(checked) == sorted(frames)
