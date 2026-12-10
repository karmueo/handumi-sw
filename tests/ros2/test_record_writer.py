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


def _sample(index: int, offset: float = 0.0) -> tuple[int, list[float], list[float], bytes]:
    """生成独立颜色的腕部图像和随帧变化的实测开度，使其与夹爪指令可区分。"""
    bgr = np.full((64, 96, 3), (45 + index * 35, 60, 200), dtype=np.uint8)
    ok, jpeg = cv2.imencode(".jpg", bgr)
    assert ok
    state = [offset + index / 10 + joint / 100 for joint in range(7)] + [0.8 - index / 10]
    command = [offset + index / 10 + 0.5 + joint / 100 for joint in range(7)] + [0.2]
    return 1 + 33_333_333 * index, state, command, jpeg.tobytes()


def _write_episode(session: object, offset: float = 0.0) -> None:
    """送入四个采样点并保存三个具备下一拍动作的观测。"""
    episode = session.episode()
    for index in range(4):
        episode.add(*_sample(index, offset))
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
    """验证回合顺序、原始 JPEG、下一拍关节指令和实测夹爪开度。"""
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
            _, next_state, next_command, _ = _sample(index + 1, offset)
            np.testing.assert_allclose(frame["action"][:7], next_command[:7])
            assert float(frame["action"][-1]) == pytest.approx(next_state[-1])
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


def test_inherited_ipc_cancels_bad_frame_and_accepts_next_episode(tmp_path: Path) -> None:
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
                    if kind == "frame":
                        header["jpeg_size"] = len(jpeg)
                    send.write(json.dumps(header).encode() + b"\n" + jpeg)
                    send.flush()

                assert _receive(replies) == {"kind": "ready", "saved_episodes": 0}
                command("start", episode=1)
                assert _receive(replies) == {"kind": "started", "episode": 1}
                stamp, state, target, _ = _sample(0)
                command("frame", episode=1, stamp_ns=stamp, state=state, command=target, jpeg=b"bad")
                error = _receive(replies)
                assert (error["kind"], error["episode"]) == ("error", 1)
                command("frame", episode=1, stamp_ns=stamp, state=state, command=target, jpeg=b"bad")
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
