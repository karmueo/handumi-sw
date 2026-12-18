"""接收 ROS 录制节点的本地消息并管理数据集写盘与 Rerun 预览。"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from record_preview import RecordPreview

if TYPE_CHECKING:
    from record_dataset import RecordDataset, RecordEpisode

_MAX_HEADER_BYTES = 8 * 1024
_FRAME_KINDS = {"frame", "workspace_frame"}
_MAX_JPEG_BYTES = 8 * 1024 * 1024


def _read_message(stream: BinaryIO) -> tuple[dict, bytes, bytes] | None:
    """读取消息头、主 JPEG 和仅预览携带的固定视角 JPEG，缺失的图像返回空字节串。"""
    line = stream.readline(_MAX_HEADER_BYTES + 1)
    if not line:
        return None
    if len(line) > _MAX_HEADER_BYTES or not line.endswith(b"\n"):
        raise ValueError("IPC 消息头过长或不完整")
    header = json.loads(line)
    if not isinstance(header, dict) or not isinstance(header.get("kind"), str):
        raise ValueError("IPC 消息缺少 kind")
    kind = header["kind"]
    if kind not in _FRAME_KINDS and kind != "preview":
        return header, b"", b""
    jpeg = _read_jpeg(stream, header.get("jpeg_size"))
    workspace = _read_jpeg(stream, header.get("workspace_jpeg_size")) if kind == "preview" else b""
    return header, jpeg, workspace


def _read_jpeg(stream: BinaryIO, size: object) -> bytes:
    """按声明的字节数读取单张 JPEG，逐路检查长度和连接中断。"""
    if type(size) is not int or not 0 <= size <= _MAX_JPEG_BYTES:
        raise ValueError("IPC 消息的 JPEG 大小无效")
    jpeg = stream.read(size)
    if len(jpeg) != size:
        raise EOFError("IPC 连接在 JPEG 消息传输中断开")
    return jpeg


def _reply(channel: BinaryIO, kind: str, **fields: str | int) -> None:
    """以 UTF-8 JSON 行返回命令结果。"""
    channel.write((json.dumps({"kind": kind, **fields}, ensure_ascii=False) + "\n").encode())
    channel.flush()


def _handle_messages(
    stream: BinaryIO, channel: BinaryIO, dataset: RecordDataset, preview: RecordPreview | None,
) -> None:
    """顺序执行回合命令，丢弃已经取消或保存回合的晚到帧。"""
    episode: RecordEpisode | None = None
    active_id: int | None = None
    try:
        _reply(channel, "ready", saved_episodes=dataset.saved_episodes)
        while (message := _read_message(stream)) is not None:
            header, jpeg, workspace = message
            kind = header["kind"]
            if kind == "preview":
                if preview is not None:
                    preview.update(header, jpeg, workspace)
                continue
            if kind == "quit":
                break
            episode_id = header.get("episode")
            if type(episode_id) is not int or episode_id < 0:
                raise ValueError("IPC 回合编号必须是非负整数")
            if kind == "start":
                if episode is not None:
                    _reply(channel, "error", episode=episode_id, detail="已有待结束的回合")
                    continue
                episode = dataset.episode(workspace=header.get("workspace", False))
                active_id = episode_id
                _reply(channel, "started", episode=episode_id)
                continue
            if episode is None or episode_id != active_id:
                if kind == "cancel":
                    _reply(channel, "cancelled", episode=episode_id)
                elif kind not in _FRAME_KINDS:
                    _reply(channel, "error", episode=episode_id, detail="回合已结束")
                continue
            try:
                if kind == "workspace_frame":
                    episode.add_workspace(header["stamp_ns"], jpeg)
                    continue
                if kind == "frame":
                    stamp_ns = header["stamp_ns"]
                    if type(stamp_ns) is not int:
                        raise TypeError("采样时间戳须为整数纳秒")
                    episode.add(stamp_ns, header["state"], header["command"], jpeg,
                                actual_tcp=header.get("actual_tcp"), target_tcp=header.get("target_tcp"),
                                image_stamp_ns=header.get("image_stamp_ns", stamp_ns))
                    continue
                if kind == "finish":
                    episode.finish()
                    _reply(channel, "saved", episode=episode_id, saved_episodes=dataset.saved_episodes)
                elif kind == "cancel":
                    episode.close()
                    _reply(channel, "cancelled", episode=episode_id)
                else:
                    raise ValueError(f"未知 IPC 消息类型：{kind}")
            except (BrokenPipeError, ConnectionResetError):
                raise
            except Exception as exc:
                episode.close()
                _reply(channel, "error", episode=episode_id, detail=str(exc))
            episode = None
            active_id = None
    finally:
        if episode is not None:
            episode.close()


def main(argv: list[str] | None = None) -> int:
    """在 ROS 终端进程协调下启动写盘工作进程。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ipc-fd", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args(argv)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.set_inheritable(args.ipc_fd, False)
    # 同一连接的读写缓冲各自独立，避免为接管继承的描述符探测套接字属性。
    with os.fdopen(args.ipc_fd, "rb") as stream, os.fdopen(os.dup(args.ipc_fd), "wb") as channel:
        preview = None
        try:
            import av

            from record_dataset import RecordDataset

            av.logging.set_level(av.logging.ERROR)
            with RecordDataset(args.output_dir, args.repo_id, args.task, resume=args.resume) as dataset:
                if not args.no_preview:
                    try:
                        preview = RecordPreview()
                    except Exception as exc:
                        print(f"Rerun 预览不可用：{exc}", file=sys.stderr, flush=True)
                _handle_messages(stream, channel, dataset, preview)
        except (BrokenPipeError, ConnectionResetError):
            return 0
        except Exception as exc:
            with suppress(OSError):
                _reply(channel, "error", detail=str(exc))
            return 1
        finally:
            if preview is not None:
                preview.close()
        with suppress(BrokenPipeError, ConnectionResetError):
            _reply(channel, "bye")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
