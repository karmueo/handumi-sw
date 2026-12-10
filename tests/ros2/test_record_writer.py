"""验证 ROS 录制工作进程的数据对齐、续录和失败隔离。"""

from __future__ import annotations

import importlib
import json
import os
import select
import socket
import subprocess
import sys
from collections.abc import Callable
from hashlib import sha256
from itertools import islice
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
def test_convert_cli_output(
    writer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], custom_output: bool,
) -> None:
    """验证默认同级目录、显式输出路径、逐帧进度和防覆盖检查。"""
    monkeypatch.chdir(tmp_path)
    source = Path("outputs/umi_teleop_record_20261209162047")
    with writer.RecordDataset(source, "local/test", "pick") as session:
        _write_episode(session)
    output = Path("custom") if custom_output else Path("outputs/lerobot_umi_teleop_record_20261209162047")
    argv = ["convert", str(source), "--encoder", "cpu"]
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


@pytest.mark.parametrize("encoder", ["cpu", "gpu"])
def test_next_frame_labels_and_resume(
    writer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoder: str,
) -> None:
    """验证两种后端按回合顺序写入下一拍关节指令和实测夹爪开度。"""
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
    if encoder == "gpu":
        from lerobot.configs.video import RGBEncoderConfig

        from handumi.scripts import _umi_jetson
        from handumi.scripts._umi_offline_encoding import _UmiOfflineEncoder

        def transcode(
            self: _umi_jetson._JetsonUmiEncoder, video: Path, output: Path, *,
            frame_limit: int, advance: Callable[[int], None],
        ) -> None:
            """以软件编码模拟 Jetson 生成 MP4 和汇报转码进度。"""
            assert frame_limit == 3
            offline = _UmiOfflineEncoder(
                fps=30, config=RGBEncoderConfig(vcodec="h264", pix_fmt="yuvj420p"),
                threads=2, width=self.width, height=self.height,
            )
            offline.set_episode_length(frame_limit)
            try:
                offline.start_episode(["wrist"], output.parent)
                with av.open(str(video)) as source:
                    for frame in islice(source.decode(video=0), frame_limit):
                        bgr = frame.to_ndarray(format="bgr24")
                        offline.feed_frame("wrist", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                        advance(1)
                offline.finish_episode()["wrist"][0].replace(output)
            finally:
                offline.close()

        monkeypatch.setattr(_umi_jetson, "_is_jetson_orin", lambda: True)
        monkeypatch.setattr(_umi_jetson, "which", lambda name: name)
        monkeypatch.setattr(_umi_jetson._JetsonUmiEncoder, "probe", lambda *args, **kwargs: None)
        monkeypatch.setattr(_umi_jetson._JetsonUmiEncoder, "transcode", transcode)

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
    converter.convert(output, converted, encoder=encoder)
    assert _snapshot(output) == before
    with pytest.raises(ValueError, match="尚不存在"):
        converter.convert(output, converted)
    with pytest.raises(ValueError, match="旧 LeRobot"):
        writer.RecordDataset(converted, "local/test", "pick", resume=True)
    dataset = LeRobotDataset("local/test", root=converted, video_backend="pyav")
    assert (dataset.num_episodes, dataset.num_frames, dataset.fps) == (2, 6, 30)
    assert dataset.features["observation.state"]["names"] == writer.JOINT_NAMES
    assert dataset.features["action"]["names"] == writer.JOINT_NAMES
    assert dataset.features[converter.WRIST_KEY]["info"]["video.codec"] == "h264"
    if encoder == "gpu":
        with av.open(str(next((converted / "videos").rglob("*.mp4")))) as merged:
            frames = list(merged.decode(video=0))
            assert len(frames) == 6
            assert all(frame.color_range == 2 and frame.colorspace == 6 for frame in frames)
            rgb = np.stack([frame.to_ndarray(format="rgb24") for frame in frames])
        stats = json.loads((converted / "meta/stats.json").read_text())[converter.WRIST_KEY]
        np.testing.assert_allclose(np.ravel(stats["mean"]), rgb.mean(axis=(0, 1, 2)) / 255, atol=1e-5)
    for start, offset in ((0, 0.0), (3, 1.0)):
        for index in range(3):
            frame = dataset[start + index]
            assert int(frame["episode_index"]) == start // 3
            assert int(frame["frame_index"]) == index
            assert np.allclose(frame["observation.state"], _sample(index, offset)[1])
            _, next_state, next_command, _ = _sample(index + 1, offset)
            np.testing.assert_allclose(frame["action"][:7], next_command[:7])
            assert float(frame["action"][-1]) == pytest.approx(next_state[-1])
            assert frame[converter.WRIST_KEY].shape == (3, 64, 96)
            assert frame[converter.WRIST_KEY][0].mean() > 0.6


def test_convert_encoder_probe_failure(
    writer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """硬件探测失败时，gpu 报错且清理暂存目录，默认策略回退到软件。"""
    from handumi.scripts import _record_encoding, _umi_jetson

    def fail_probe(*args: object, **kwargs: object) -> None:
        """模拟 Jetson 编码器初始化失败。"""
        raise RuntimeError("模拟编码设备不可用")

    monkeypatch.setattr(_umi_jetson, "_is_jetson_orin", lambda: True)
    monkeypatch.setattr(_umi_jetson, "which", lambda name: name)
    monkeypatch.setattr(_umi_jetson._JetsonUmiEncoder, "probe", fail_probe)
    monkeypatch.setattr(_record_encoding, "_available_hardware_vcodecs", lambda: [])
    source, output = tmp_path / "raw", tmp_path / "out"
    with writer.RecordDataset(source, "local/test", "pick") as session:
        _write_episode(session)

    converter = importlib.import_module("convert_record")
    monkeypatch.setattr(sys, "argv", ["convert", str(source), "--output", str(output), "--encoder", "gpu"])
    with pytest.raises(SystemExit) as error:
        converter.main()
    assert error.value.code == 2
    assert "模拟编码设备不可用" in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.glob(".out.convert-*"))

    monkeypatch.setattr(sys, "argv", ["convert", str(source), "--output", str(output)])
    converter.main()
    assert "PyAV h264（软件编码）" in capsys.readouterr().out
    assert (output / "meta/info.json").is_file()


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
        """模拟另一工作线程在首回合暂存后报告转码故障。"""
        if path.name == "000001":
            assert first_saved.wait(timeout=10)
            raise RuntimeError("模拟并行转码失败")
        return prepare(path, *args)

    def save_first(*args: object) -> None:
        """确认首回合已写入临时数据集。"""
        save(*args)
        first_saved.set()

    with pytest.raises(ValueError, match="正整数"):
        converter.convert(source, output, encoder="cpu", workers=0)
    with monkeypatch.context() as patch:
        patch.setattr(converter, "_prepare_episode", prepare_with_failure)
        patch.setattr(converter, "_save_episode", save_first)
        with pytest.raises(RuntimeError, match="模拟并行转码失败"):
            converter.convert(source, output, encoder="cpu", workers=2)

    assert not output.exists()
    assert not list(tmp_path.glob(".derived.convert-*"))
    assert _snapshot(source) == original
    converter.convert(source, output, encoder="cpu", workers=1)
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


def test_fill_origin_and_corrupt_input(writer: ModuleType, tmp_path: Path) -> None:
    """补图保留两种时间，损坏的采样表不能发布半成品。"""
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
    pq.write_table(rows.slice(0, 2), table)
    with pytest.raises(ValueError, match="不匹配"):
        importlib.import_module("convert_record").convert(root, tmp_path / "out")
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
