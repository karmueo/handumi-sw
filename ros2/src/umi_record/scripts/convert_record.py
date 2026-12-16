"""将 ROS 采样、腕相机和可选固定视角的原始 JPEG 离线写入 LeRobot v3。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import Event, Lock

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from record_dataset import (
    FPS,
    JOINT_NAMES,
    ROBOT_TYPE,
    RecordDataset,
    _atomic_publish,
    _robot_vector,
    _tcp_pose,
)
from tqdm import tqdm

from handumi.dataset.jpeg import RIGHT_WRIST, decode_jpeg_bgr
from handumi.dataset.ros2_actions import ACTION_SOURCES, convert_action_metadata, training_sample_count
from handumi.dataset.umi_raw import iter_mjpeg_packets

# 判定一次完整夹爪开合动作的归一化开度阈值（0 全闭、1 全开）。
GRIPPER_CYCLE_THRESHOLD = 0.8
DEFAULT_ACTION_SOURCE = "future_state"
CAMERA_MODES = ("auto", "wrist", "both")
WORKSPACE = "observation.images.workspace"
WORKSPACE_SKEW_NS = 40_000_000  # 固定视角相对腕相机采样点的最大时间偏差。
TCP_FIELDS = ("actual_tcp", "target_tcp")
TCP_COMPONENTS = ["x", "y", "z", "qx", "qy", "qz", "qw"]


@dataclass(frozen=True)
class _Episode:
    """工作线程产出的关节样本、同帧 TCP 数据和 JPEG 暂存路径，供主线程按回合写入。"""

    states: list[np.ndarray]
    actions: list[np.ndarray]
    images: dict[str, list[str]]
    tcp: dict[str, list[np.ndarray]]


def _features(image_shape: tuple[int, ...], workspace_size: tuple[int, int] | None) -> dict:
    """声明八维关节状态与动作、基座系 TCP 位姿及有效标记和 RGB 图像。"""
    vector = {"dtype": "float32", "shape": (len(JOINT_NAMES),), "names": JOINT_NAMES}
    shapes = {RIGHT_WRIST: image_shape}
    if workspace_size is not None:
        width, height = workspace_size
        shapes[WORKSPACE] = (height, width, 3)
    return {
        "observation.state": dict(vector),
        "action": dict(vector),
        **{
            f"observation.{key}": {"dtype": "float32", "shape": (7,), "names": TCP_COMPONENTS}
            for key in TCP_FIELDS
        },
        "observation.tcp_valid": {"dtype": "int64", "shape": (2,), "names": list(TCP_FIELDS)},
        **{
            key: {"dtype": "image", "shape": shape, "names": ["height", "width", "channels"]}
            for key, shape in shapes.items()
        },
    }


def _has_complete_gripper_cycle(
    openings: Iterable[float], threshold: float = GRIPPER_CYCLE_THRESHOLD,
) -> bool:
    """检查夹爪开度序列是否包含一次从张开（>= threshold）降至闭合（< threshold）再恢复张开（>= threshold）的完整过程。"""
    limit = np.float32(threshold)
    seen_open = False
    seen_closed = False
    for value in openings:
        opening = np.float32(value)
        if opening >= limit:
            if seen_closed:
                return True
            seen_open = True
        elif seen_open:
            seen_closed = True
    return False


def _use_workspace(raw: RecordDataset, cameras: str) -> bool:
    """按整个原始目录确定统一的 LeRobot 视角，混合目录须显式选择。"""
    if cameras not in CAMERA_MODES:
        raise ValueError("--cameras 必须为 auto、wrist 或 both")
    if cameras == "auto" and 0 < len(raw.workspace_indices) < raw.saved_episodes:
        raise ValueError("原始目录含单路和双路回合，请指定 --cameras wrist 或 --cameras both")
    if cameras == "both" and not raw.workspace_indices:
        raise ValueError("没有包含固定相机的双路回合")
    return cameras != "wrist" and bool(raw.workspace_indices)


def _match_workspace(samples: np.ndarray, stamps: np.ndarray) -> np.ndarray | None:
    """按纳秒时间匹配最近的固定相机帧，等距取较早帧，任一超限则跳过本回合。"""
    pos = np.searchsorted(stamps, samples)
    left = np.maximum(0, pos - 1)
    right = np.minimum(len(stamps) - 1, pos)
    before = np.abs(samples - stamps[left])
    after = np.abs(samples - stamps[right])
    if np.any(np.minimum(before, after) > WORKSPACE_SKEW_NS):
        return None
    return np.where(before <= after, left, right)


def _select_episodes(
    raw: RecordDataset, action_source: str, both: bool,
) -> tuple[list[tuple[int, int]], dict[int, str], dict[int, np.ndarray]]:
    """筛选回合并仅匹配实际导出的观测，末帧标签和不导出的回位段不参与对齐。"""
    matches: dict[int, np.ndarray] = {}
    kept: list[tuple[int, int]] = []
    skipped: dict[int, str] = {}
    for index in range(raw.saved_episodes):
        if both and index not in raw.workspace_indices:
            skipped[index] = "missing_workspace"
            continue
        sample_path = raw.output / "episodes" / f"{index:06d}" / "samples.parquet"
        table = pq.read_table(sample_path)
        count = training_sample_count(table, action_source)
        openings = [_robot_vector(state)[-1] for state in table["state"].to_pylist()]
        if not _has_complete_gripper_cycle(openings):
            skipped[index] = "incomplete_gripper_cycle"
            continue
        if count < 2:
            skipped[index] = "insufficient_commands"
            continue
        if both:
            stamps = pq.read_table(sample_path.with_name("workspace.parquet"), columns=["stamp_ns"])
            match = _match_workspace(table["stamp_ns"][:count - 1].to_numpy(), stamps["stamp_ns"].to_numpy())
            if match is None:
                skipped[index] = "workspace_out_of_sync"
                continue
            matches[index] = match
        kept.append((index, count))
    return kept, skipped, matches


def _episode_samples(
    path: Path, rows: list[dict], size: tuple[int, int], action_source: str,
) -> Iterator[tuple[np.ndarray, np.ndarray, bytes, dict]]:
    """核对时序和帧数，返回当前状态、下一拍动作、当前 JPEG 和对应的原始观测行。"""
    previous_stamp = 0
    state = _robot_vector(rows[0]["state"])
    width, height = size
    with closing(iter_mjpeg_packets(path / "right_wrist.avi", size)) as packets:
        for index, (row, jpeg) in enumerate(zip(rows, packets, strict=True)):
            stamp = row["stamp_ns"]
            if (row["frame_index"] != index or stamp <= previous_stamp
                    or row["image_stamp_ns"] not in (stamp, previous_stamp)
                    or row["image_stamp_ns"] <= 0):
                raise ValueError(f"原始采样时间或序号异常：{path.name} 第 {index} 帧")
            previous_stamp = stamp
            decode_jpeg_bgr(jpeg, (height, width, 3), f"{path.name} 第 {index} 帧")
            if index + 1 < len(rows):
                next_row = rows[index + 1]
                next_state = _robot_vector(next_row["state"])
                if action_source == "command":
                    if next_row["command"] is None:
                        # 已在筛选时确认空指令只出现在回位后缀，继续校验剩余图像和时间戳。
                        continue
                    action = _robot_vector(next_row["command"])
                    action[-1] = next_state[-1]
                else:
                    action = next_state
                yield state, action, jpeg, row
                state = next_state


def _workspace_images(
    path: Path, work: Path, size: tuple[int, int], match: np.ndarray, advance: Callable[[int], None],
) -> list[str]:
    """顺序校验固定视角原始 JPEG，仅暂存需要的图片，复用帧共享同一文件。"""
    width, height = size
    frames = pq.read_metadata(path / "workspace.parquet").num_rows
    selected = set(match)
    with closing(iter_mjpeg_packets(path / "workspace.avi", size)) as packets:
        for index, jpeg in zip(range(frames), packets, strict=True):
            advance(0)
            decode_jpeg_bgr(jpeg, (height, width, 3), f"{path.name} 固定相机第 {index} 帧")
            if index in selected:
                (work / f"workspace-{index:06d}.jpg").write_bytes(jpeg)
    return [str(work / f"workspace-{index:06d}.jpg") for index in match]


def _prepare_episode(
    path: Path, work: Path, size: tuple[int, int], advance: Callable[[int], None],
    action_source: str, workspace_size: tuple[int, int] | None, match: np.ndarray | None,
) -> _Episode:
    """暂存当前帧 JPEG 和基座系 TCP，旧回合缺列或位姿缺失时填零并标为无效。"""
    advance(0)
    work.mkdir()
    rows = pq.read_table(path / "samples.parquet").to_pylist()
    states, actions, images = [], [], []
    tcp: dict[str, list[np.ndarray]] = {f"observation.{key}": [] for key in TCP_FIELDS}
    tcp["observation.tcp_valid"] = []
    with closing(_episode_samples(path, rows, size, action_source)) as samples:
        for index, (state, action, jpeg, row) in enumerate(samples):
            advance(0)
            frame = work / f"{index:06d}.jpg"
            frame.write_bytes(jpeg)
            states.append(state)
            actions.append(action)
            images.append(str(frame))
            valid = []
            for key in TCP_FIELDS:
                pose = _tcp_pose(row.get(key))
                valid.append(pose is not None)
                tcp[f"observation.{key}"].append(
                    np.zeros(7, dtype=np.float32) if pose is None else np.asarray(pose, dtype=np.float32)
                )
            tcp["observation.tcp_valid"].append(np.asarray(valid, dtype=np.int64))
            advance(1)
    views = {RIGHT_WRIST: images}
    if match is not None:
        assert workspace_size is not None
        views[WORKSPACE] = _workspace_images(path, work, workspace_size, match, advance)
    return _Episode(states, actions, views, tcp)


def _save_episode(dataset: LeRobotDataset, episode: _Episode, task: str) -> None:
    """将原始 JPEG、同帧 TCP 观测和关节样本写入 LeRobot Parquet。"""
    writer = dataset.writer
    buffer = writer._create_episode_buffer()
    count = len(episode.states)
    buffer.update({
        "size": count,
        "task": [task] * count,
        "timestamp": [index / FPS for index in range(count)],
        "frame_index": list(range(count)),
        "observation.state": episode.states,
        "action": episode.actions,
        **episode.images,
        **episode.tcp,
    })
    dataset.save_episode(episode_data=buffer)


def _convert_episodes(
    raw: RecordDataset, dataset: LeRobotDataset, episode_indices: list[int],
    workers: int, work: Path, progress: tqdm, action_source: str, matches: dict[int, np.ndarray],
) -> None:
    """并行准备筛选保留的回合，按原顺序写入并在中止时回收任务。"""
    assert raw.size is not None
    size = raw.size
    stopped, progress_lock = Event(), Lock()
    total_episodes = len(episode_indices)
    progress.set_postfix_str(f"并行 {workers}，已保存 0/{total_episodes}")

    def advance(count: int) -> None:
        """累加已准备的图像帧数，收到中止请求时退出工作线程。"""
        if stopped.is_set():
            raise CancelledError()
        if count:
            with progress_lock:
                progress.update(count)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="umi-convert") as pool:
        def submit(raw_index: int) -> Future[_Episode]:
            """为原始回合分配独立的媒体暂存目录。"""
            return pool.submit(
                _prepare_episode, raw.output / "episodes" / f"{raw_index:06d}",
                work / f"episode-{raw_index:06d}", size, advance, action_source,
                raw.workspace_size, matches.get(raw_index),
            )

        pending: deque[Future[_Episode]] = deque()
        try:
            pending.extend(submit(raw_index) for raw_index in episode_indices[:workers])
            for pos, raw_index in enumerate(episode_indices):
                episode = pending.popleft().result()
                _save_episode(dataset, episode, raw.task)
                rmtree(work / f"episode-{raw_index:06d}")
                if pos + workers < total_episodes:
                    pending.append(submit(episode_indices[pos + workers]))
                with progress_lock:
                    progress.set_postfix_str(f"并行 {workers}，已保存 {pos + 1}/{total_episodes}")
        finally:
            stopped.set()
            for future in pending:
                future.cancel()


def convert(
    source: Path, output: Path, *, workers: int | None = None, action_source: str = DEFAULT_ACTION_SOURCE,
    cameras: str = "auto",
) -> None:
    """锁定原始目录并原子发布 LeRobot 数据，按 cameras 选择视角，混合目录须明确指定。"""
    action_metadata = convert_action_metadata(action_source)
    source = source.expanduser().resolve()
    output = output.expanduser().absolute()
    if workers is not None and workers < 1:
        raise ValueError("--workers 必须是正整数")
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("请指定原始目录外尚不存在的输出目录")
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with RecordDataset(source, info["repo_id"], info["task"], resume=True) as raw, TemporaryDirectory(
        prefix=f".{output.name}.convert-", dir=output.parent,
    ) as work:
        both = _use_workspace(raw, cameras)
        kept, skipped, matches = _select_episodes(raw, action_source, both)
        for reason, label in (
            ("incomplete_gripper_cycle", "夹爪开合不完整"),
            ("insufficient_commands", "遥操指令不足两帧"),
            ("missing_workspace", "缺少固定相机"),
            ("workspace_out_of_sync", "固定相机无法在 ±40 ms 内对齐"),
        ):
            indices = [f"{index:06d}" for index, cause in skipped.items() if cause == reason]
            if indices:
                print(f"跳过{label}的回合（{len(indices)}/{raw.saved_episodes}）：{', '.join(indices)}",
                      file=sys.stderr, flush=True)
        if not kept:
            if "workspace_out_of_sync" in skipped.values():
                raise ValueError("没有可用双路回合，固定相机无法对齐，可用 --cameras wrist 导出腕相机")
            if "insufficient_commands" in skipped.values():
                raise ValueError("没有可用回合，遥操指令不足两帧，请使用 --action-source future_state")
            raise ValueError(f"没有包含完整夹爪开合的回合（已跳过全部 {raw.saved_episodes} 个回合）")
        episode_indices = [index for index, _ in kept]
        work_dir = Path(work)
        stage = work_dir / "dataset"
        assert raw.size is not None
        width, height = raw.size
        worker_count = min(2 if workers is None else workers, len(episode_indices))
        total_frames = sum(count - 1 for _, count in kept)
        dataset = LeRobotDataset.create(
            repo_id=raw.repo_id, root=stage, fps=FPS,
            features=_features((height, width, 3), raw.workspace_size if both else None),
            robot_type=ROBOT_TYPE, use_videos=False, video_backend="pyav",
        )
        with tqdm(total=total_frames, desc="转换", unit="帧", dynamic_ncols=True) as progress:
            try:
                _convert_episodes(
                    raw, dataset, episode_indices, worker_count, work_dir, progress, action_source, matches,
                )
                progress.set_postfix_str("发布数据集")
            finally:
                dataset.finalize()
            summary = json.loads((stage / "meta/info.json").read_text(encoding="utf-8"))
            if summary["total_episodes"] != len(episode_indices) or summary["total_frames"] != total_frames:
                raise ValueError("转换结果的回合数或帧数不一致")
            convert_meta = {
                "schema_version": 2,
                **action_metadata,
                "gripper_cycle_threshold": GRIPPER_CYCLE_THRESHOLD,
                "total_raw_episodes": raw.saved_episodes,
                "source_episode_indices": episode_indices,
                "skipped_episodes": [
                    {"source_episode_index": index, "reason": reason}
                    for index, reason in skipped.items()
                ],
            }
            (stage / "meta/handumi_convert.json").write_text(
                json.dumps(convert_meta, indent=2) + "\n", encoding="utf-8",
            )
            _atomic_publish(stage, output)
            progress.set_description_str("转换完成", refresh=False)
            progress.set_postfix_str("", refresh=False)


def main() -> None:
    """解析转换参数，省略输出路径时在输入目录同级创建带 lerobot_ 前缀的目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="已封口的 ROS 原始目录或含 raw/ 的推理录制会话")
    parser.add_argument("--output", type=Path, help="新建的 LeRobot 目录，默认为输入目录同级的 lerobot_<输入目录名>")
    parser.add_argument(
        "--cameras", choices=CAMERA_MODES, default="auto",
        help="自动识别视角（auto），全部仅导出腕相机（wrist），或仅导出双路回合（both）",
    )
    parser.add_argument(
        "--action-source", choices=ACTION_SOURCES, default=DEFAULT_ACTION_SOURCE,
        help="七轴取下一拍实测反馈（future_state）或指令（command），默认 %(default)s，夹爪均取下一拍实测开度",
    )
    parser.add_argument(
        "--workers", type=int, metavar="N",
        help="并行准备回合数（默认 2）",
    )
    args = parser.parse_args()
    from datasets.utils.tqdm import disable_progress_bars

    disable_progress_bars()
    cv2.setNumThreads(1)
    try:
        source = args.source.expanduser()
        if source.name in ("", ".."):
            source = source.resolve()
        output = args.output if args.output is not None else source.with_name(f"lerobot_{source.name}")
        # 推理会话的原始数据在 raw/ 中，输出仍以命令行传入的会话目录命名。
        raw_source = source
        if not (source / "meta/info.json").is_file() and (source / "raw/meta/info.json").is_file():
            raw_source = source / "raw"
        convert(raw_source, output, workers=args.workers, action_source=args.action_source, cameras=args.cameras)
    except BlockingIOError:
        parser.error("原始目录正在使用，请先退出 record")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error, av.error.FFmpegError) as exc:
        parser.error(f"转换失败：{exc}")
    print(f"LeRobot 数据集已保存到 {output}")


if __name__ == "__main__":
    main()
