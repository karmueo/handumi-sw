"""在 Rerun 中同步回放 LeRobot 数据集的画面、跟踪位姿和信号。"""

from __future__ import annotations

import argparse
import gc
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.utils.data
import tqdm

from handumi.dataset.selection import resolve_dataset_selection
from handumi.visualization import LEFT_COLOR, RIGHT_COLOR
from handumi.visualize.dataset_poses import TrackingView, resolve_tracking_view
from handumi.visualize.rerun_viewer import (
    register_viewer_process,
    resolve_rerun_executable,
    terminate_viewer_process,
)

logger = logging.getLogger(__name__)

# 默认远程服务端口，与 lerobot-dataset-viz 保持一致。
DEFAULT_FOXGLOVE_PORT = 8765
DEFAULT_RERUN_PORT = 9090
DEFAULT_GRPC_PORT = 9876
# 临时 .rrd 会话缓存根目录，避免占用空间有限的 /tmp 根分区。
DEFAULT_VIZ_CACHE_DIR = Path.home() / ".cache" / "handumi" / "viz"
# 归一化夹爪开合度（0–1）的纵轴留白范围，避免边界线贴边被裁切。
GRIPPER_NORMALIZED_Y_RANGE = (-0.1, 1.1)
# Rerun 原生 Viewer 解码 H.264 AssetVideo 要求系统 FFmpeg >= 5.1。
MIN_RERUN_ASSET_VIDEO_FFMPEG_VERSION = (5, 1)
# 多线程 JPEG 写入默认质量与滑动窗口并发上限（控制峰值内存）。
DEFAULT_JPEG_QUALITY = 80
MAX_INFLIGHT_JPEG_FRAMES = 32


@dataclass(frozen=True)
class GripperSeriesSpec:
    """描述要在独立夹爪开合度面板中绘制的一条时间序列。"""

    # Rerun 实体路径，如 /gripper/right。
    entity_path: str
    # 图例显示名称。
    label: str
    # 数据集 batch 中的源特征键名。
    source_key: str
    # 若源特征为多维向量，表示所在维度索引；标量或单元素特征为 None。
    dim_index: int | None
    # 线条 RGB 颜色（0–255）。
    color: tuple[int, int, int]
    # 是否为 0–1 归一化开合度（用于决定是否固定 Y 轴范围）。
    normalized: bool


def _get_feature_names(dataset: Any, key: str) -> list[str]:
    """从数据集元数据中提取特征各维度名称，缺失时退化为索引命名。"""
    feature = dataset.features[key]
    dim = int(feature["shape"][-1])
    names = feature.get("names")
    if isinstance(names, list) and len(names) == dim:
        return [str(name) for name in names]
    return [f"{key}_{idx}" for idx in range(dim)]


def _load_handumi_meta(dataset: Any) -> dict[str, Any] | None:
    """读取数据集中的 `handumi` 元数据（优先内存 `meta.info`，缺失时读取磁盘 `meta/info.json`）。"""
    info = getattr(getattr(dataset, "meta", None), "info", None)
    if isinstance(info, dict) and isinstance(info.get("handumi"), dict):
        return info["handumi"]

    root = getattr(dataset, "root", None)
    if root is None:
        root = getattr(getattr(dataset, "meta", None), "root", None)
    if root is not None:
        info_path = Path(root) / "meta" / "info.json"
        if info_path.is_file():
            try:
                disk_info = json.loads(info_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                disk_info = None
            if isinstance(disk_info, dict) and isinstance(disk_info.get("handumi"), dict):
                return disk_info["handumi"]
    return None


def _active_gripper_sides(dataset: Any) -> list[str]:
    """根据 HandUMI 元数据识别启用的夹爪侧别；无元数据时按特征键推断。"""
    handumi_meta = _load_handumi_meta(dataset)
    if isinstance(handumi_meta, dict):
        sources = handumi_meta.get("sources")
        if isinstance(sources, dict) and isinstance(sources.get("gripper"), dict):
            gripper_sources = sources["gripper"]
            enabled = [
                side
                for side in ("left", "right")
                if isinstance(gripper_sources.get(side), dict)
                and gripper_sources[side].get("enabled")
            ]
            if enabled:
                return enabled
        active_sides = handumi_meta.get("active_sides")
        if isinstance(active_sides, list):
            valid = [side for side in active_sides if side in ("left", "right")]
            if valid:
                return valid
    return ["left", "right"]


def resolve_gripper_specs(dataset: Any) -> list[GripperSeriesSpec]:
    """解析数据集中的夹爪开合度信号定义。

    优先读取 `observation.gripper.{side}.normalized`（按启用的侧别过滤）；
    若不存在该字段，则回退到 `observation.state` 中名称包含 `gripper` 的维度。
    """
    features = getattr(dataset, "features", {}) or {}
    specs: list[GripperSeriesSpec] = []

    for side in _active_gripper_sides(dataset):
        key = f"observation.gripper.{side}.normalized"
        if key in features:
            color = LEFT_COLOR if side == "left" else RIGHT_COLOR
            specs.append(
                GripperSeriesSpec(
                    entity_path=f"/gripper/{side}",
                    label=f"{side}_gripper",
                    source_key=key,
                    dim_index=None,
                    color=color,
                    normalized=True,
                )
            )
    if specs:
        return specs

    # 回退：从 observation.state 的命名维度中查找夹爪通道（如 TCP 导出或关节数据集）。
    obs_state_key = "observation.state"
    if obs_state_key in features:
        names = _get_feature_names(dataset, obs_state_key)
        for idx, name in enumerate(names):
            lower = name.lower()
            if "gripper" not in lower:
                continue
            is_left = "left" in lower
            color = LEFT_COLOR if is_left else RIGHT_COLOR
            normalized = "mm" not in lower
            specs.append(
                GripperSeriesSpec(
                    entity_path=f"/gripper/{name}",
                    label=name,
                    source_key=obs_state_key,
                    dim_index=idx,
                    color=color,
                    normalized=normalized,
                )
            )
    return specs


def _to_hwc_uint8_numpy(chw_float32_torch: torch.Tensor) -> np.ndarray:
    """将 CHW float32 图像张量转换为 HWC uint8 数组。"""
    if chw_float32_torch.ndim != 3:
        raise ValueError(f"期望三维 CHW 图像张量，实际形状为 {tuple(chw_float32_torch.shape)}")
    return (chw_float32_torch * 255).type(torch.uint8).permute(1, 2, 0).numpy()


def _to_hwc_float32_numpy(chw_float32_torch: torch.Tensor) -> np.ndarray:
    """将 CHW float32 深度图张量转换为 HWC float32 数组。"""
    if chw_float32_torch.ndim != 3:
        raise ValueError(f"期望三维 CHW 深度张量，实际形状为 {tuple(chw_float32_torch.shape)}")
    return chw_float32_torch.permute(1, 2, 0).numpy()


def _as_numpy_1d(value: Any) -> np.ndarray:
    """将张量、数组或序列安全转换为一维 NumPy 数组。"""
    array = (
        value.detach().cpu().numpy()
        if isinstance(value, torch.Tensor)
        else np.asarray(value)
    )
    return np.asarray(array).reshape(-1)


def _as_scalar_int(value: Any) -> int:
    """从单元素张量、数组或数值中提取整数。"""
    return int(_as_numpy_1d(value)[0])


def _as_scalar_float(value: Any) -> float:
    """从单元素张量、数组或数值中提取浮点数。"""
    return float(_as_numpy_1d(value)[0])


def _extract_scalar(value: Any, dim_index: int | None) -> float:
    """从 batch 样本张量或数组中提取标量浮点值。"""
    flat = _as_numpy_1d(value)
    return float(flat[dim_index]) if dim_index is not None else float(flat[0])


def _create_session_cache_dir(cache_root: Path | None = None) -> Path:
    """在缓存根目录下创建独立的临时会话目录，用于存放本次回放的 `.rrd` 文件。"""
    base_dir = DEFAULT_VIZ_CACHE_DIR if cache_root is None else Path(cache_root)
    base_dir.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="session_", dir=base_dir))


def _resolve_autoplay(display_mode: str, autoplay: bool | None) -> bool:
    """解析最终播放行为：未指定时 Rerun 默认暂停、Foxglove 默认自动播放。"""
    if autoplay is not None:
        return bool(autoplay)
    return display_mode == "foxglove"


def build_blueprint_from_dataset(
    dataset: Any,
    gripper_specs: list[GripperSeriesSpec] | None = None,
    *,
    autoplay: bool = False,
    tracking: TrackingView | None = None,
) -> Any:
    """构建相机、跟踪位姿、夹爪、状态和动作共享时间轴的 Rerun 布局。"""
    import rerun as rr
    import rerun.blueprint as rrb
    from lerobot.utils.constants import ACTION, DONE, OBS_STATE, REWARD, SUCCESS

    specs = resolve_gripper_specs(dataset) if gripper_specs is None else gripper_specs

    views: list[Any] = [
        rrb.Spatial2DView(origin=key, name=key) for key in dataset.meta.camera_keys
    ]
    if tracking is None:
        tracking = resolve_tracking_view(dataset.features, _load_handumi_meta(dataset) or {})
    if tracking is not None:
        stats = getattr(dataset.meta, "stats", None) or {}
        views.append(tracking.create_view(stats.get(OBS_STATE) or {}))

    if specs:
        all_normalized = all(spec.normalized for spec in specs)
        axis_y = (
            rrb.ScalarAxis(range=GRIPPER_NORMALIZED_Y_RANGE)
            if all_normalized
            else None
        )
        views.append(
            rrb.TimeSeriesView(
                origin="/gripper",
                name="Gripper openness",
                axis_y=axis_y,
            )
        )

    for origin, key in ((ACTION, ACTION), ("state", OBS_STATE)):
        if key in dataset.features:
            names = _get_feature_names(dataset, key)
            styling = rr.SeriesLines(names=names)
            views.append(
                rrb.TimeSeriesView(
                    origin=origin,
                    name=origin,
                    overrides={origin: styling},
                )
            )

    for key in (DONE, REWARD, SUCCESS):
        if key in dataset.features:
            views.append(rrb.TimeSeriesView(origin=key, name=key))

    dataset_fps = getattr(dataset, "fps", None)
    if dataset_fps is None:
        dataset_fps = getattr(getattr(dataset, "meta", None), "fps", None)

    time_panel = rrb.TimePanel(
        timeline="timestamp",
        play_state="playing" if autoplay else "paused",
        fps=float(dataset_fps) if dataset_fps is not None else None,
    )
    return rrb.Blueprint(rrb.Grid(*views), time_panel)


def resolve_episode_indices(
    total_episodes: int,
    *,
    start_episode: int | None = None,
    end_episode: int | None = None,
) -> list[int]:
    """根据闭区间 `[start_episode, end_episode]` 解析待回放的回合索引列表。

    参数:
        total_episodes: 数据集包含的总回合数。
        start_episode: 起始回合索引（0-based，含该回合）；为 `None` 时默认从 `0` 开始。
        end_episode: 结束回合索引（0-based，含该回合）；为 `None` 时默认到最后一个回合。

    返回:
        升序排列的回合索引列表；若区间参数不合法或为空则抛出 `ValueError`。
    """
    if start_episode is not None and start_episode < 0:
        raise ValueError("--start-episode 必须为非负整数。")
    if end_episode is not None and end_episode < 0:
        raise ValueError("--end-episode 必须为非负整数。")
    if total_episodes <= 0:
        raise ValueError("数据集不包含任何回合，无法进行回放。")

    start = 0 if start_episode is None else start_episode
    end = total_episodes - 1 if end_episode is None else end_episode

    if start_episode is not None and end_episode is not None and start > end:
        raise ValueError(f"--start-episode ({start}) 不能大于 --end-episode ({end})。")
    if start >= total_episodes:
        raise ValueError(
            f"--start-episode ({start}) 超出数据集最大回合索引 ({total_episodes - 1})。"
        )
    if end >= total_episodes:
        logger.warning(
            "--end-episode (%d) 超出数据集最大回合索引 (%d)，已自动截断至 %d。",
            end,
            total_episodes - 1,
            total_episodes - 1,
        )
        end = total_episodes - 1

    return list(range(start, end + 1))


def _open_rrd_episode_stream(
    app_id: str,
    ep_idx: int,
    rrd_path: Path,
    blueprint: Any,
    gripper_specs: Sequence[GripperSeriesSpec],
    *,
    activate_blueprint: bool,
    tracking: TrackingView | None = None,
) -> Any:
    """打开单回合 `.rrd` 写入流，记录静态夹爪样式和跟踪参考系。"""
    import rerun as rr

    stream = rr.RecordingStream(app_id, recording_id=f"episode_{ep_idx}")
    rrd_path.parent.mkdir(parents=True, exist_ok=True)
    stream.save(rrd_path, default_blueprint=blueprint)
    stream.send_recording_name(f"Episode {ep_idx}")
    # 仅首回合激活蓝图，防止后续回合覆盖用户当前 TimePanel 播放状态或布局。
    if activate_blueprint:
        stream.send_blueprint(blueprint, make_active=True, make_default=True)

    # 静态注册夹爪开合度曲线的颜色、线宽与图例名称。
    for spec in gripper_specs:
        stream.log(
            spec.entity_path,
            rr.SeriesLines(
                colors=[[*spec.color, 255]],
                names=[spec.label],
                widths=[2.5],
            ),
            static=True,
        )
    if tracking is not None:
        tracking.log_reference(stream)
    return stream


def _close_rrd_episode_stream(stream: Any) -> None:
    """安全刷新并断开 `.rrd` 回合写入流。"""
    if stream is None:
        return
    try:
        stream.flush()
    finally:
        stream.disconnect()


def _log_step_signals(
    stream: Any,
    rr: Any,
    *,
    sample: Any,
    gripper_specs: Sequence[GripperSeriesSpec],
    tracking: TrackingView | None,
    batch_idx: int | None = None,
) -> None:
    """向当前帧写入跟踪位姿、夹爪开合度及可选动作、状态和奖惩信号。"""
    from lerobot.utils.constants import ACTION, DONE, OBS_STATE, REWARD, SUCCESS

    def _read_field(key: str) -> Any | None:
        """从普通样本或批次中读取当前帧的一列。"""
        if key not in sample:
            return None
        value = sample[key]
        return value[batch_idx] if batch_idx is not None else value

    for spec in gripper_specs:
        value = _read_field(spec.source_key)
        if value is not None:
            stream.log(
                spec.entity_path,
                rr.Scalars(_extract_scalar(value, spec.dim_index)),
            )

    action_val = _read_field(ACTION)
    if action_val is not None:
        stream.log(ACTION, rr.Scalars(_as_numpy_1d(action_val)))

    state_val = _read_field(OBS_STATE)
    state = _as_numpy_1d(state_val) if state_val is not None else None
    if state is not None:
        stream.log("state", rr.Scalars(state))
    if tracking is not None:
        tracking.log_sample(stream, state, _read_field)

    for key in (DONE, REWARD, SUCCESS):
        scalar_val = _read_field(key)
        if scalar_val is not None:
            stream.log(key, rr.Scalars(_as_scalar_float(scalar_val)))


def _get_episode_meta(dataset: Any, ep_idx: int) -> Any | None:
    """按回合索引从 `dataset.meta.episodes` 中定位对应回合的元数据。"""
    episodes = getattr(getattr(dataset, "meta", None), "episodes", None)
    if episodes is None:
        return None
    try:
        if 0 <= ep_idx < len(episodes):
            candidate = episodes[ep_idx]
            if int(candidate["episode_index"]) == ep_idx:
                return candidate
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    for entry in episodes:
        try:
            if int(entry["episode_index"]) == ep_idx:
                return entry
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _parse_ffmpeg_version(version_output: str) -> tuple[int, int] | None:
    """从 `ffmpeg -version` 输出首行解析 `(major, minor)` 版本号。"""
    first_line = version_output.splitlines()[0] if version_output.strip() else ""
    match = re.search(r"ffmpeg\s+version\s+n?(\d+)\.(\d+)", first_line, re.IGNORECASE)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _detect_system_ffmpeg_version() -> tuple[int, int] | None:
    """探测系统 PATH 中 `ffmpeg` 可执行文件的主次版本号。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return None
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return _parse_ffmpeg_version(proc.stdout)


def _ffmpeg_supports_rerun_asset_video() -> bool:
    """检查系统 FFmpeg 是否满足 Rerun 原生 Viewer 解码 `AssetVideo` 的最低版本要求。"""
    version = _detect_system_ffmpeg_version()
    return (
        version is not None
        and version >= MIN_RERUN_ASSET_VIDEO_FFMPEG_VERSION
    )


def _encode_bgr_to_jpeg(
    bgr_image: np.ndarray,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> bytes:
    """将 BGR 图像数组编码为 JPEG 字节流，优先使用 OpenCV 释放 GIL。"""
    try:
        import cv2

        ok, encoded = cv2.imencode(
            ".jpg",
            bgr_image,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
        )
        if ok:
            return encoded.tobytes()
    except ImportError:
        pass

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(bgr_image[:, :, ::-1]).save(
        buf,
        format="JPEG",
        quality=int(quality),
    )
    return buf.getvalue()


def _can_use_local_mp4_fast_path(
    dataset: Any,
    episode_indices: Sequence[int],
) -> bool:
    """判断数据集是否具备直接读取 `hf_dataset` 与本地 MP4 视频的条件。"""
    if not episode_indices:
        return False
    if getattr(dataset, "hf_dataset", None) is None:
        return False

    meta = getattr(dataset, "meta", None)
    if meta is None:
        return False
    camera_keys = tuple(getattr(meta, "camera_keys", ()) or ())
    depth_keys = tuple(getattr(meta, "depth_keys", ()) or ())
    video_keys = set(getattr(meta, "video_keys", ()) or ())
    if not camera_keys or depth_keys:
        return False
    if not all(key in video_keys for key in camera_keys):
        return False

    root = getattr(dataset, "root", None) or getattr(meta, "root", None)
    get_video_path = getattr(meta, "get_video_file_path", None)
    if root is None or not callable(get_video_path):
        return False

    root_path = Path(root)
    for ep_idx in episode_indices:
        ep_meta = _get_episode_meta(dataset, ep_idx)
        if ep_meta is None:
            return False
        for key in camera_keys:
            if f"videos/{key}/from_timestamp" not in ep_meta:
                return False
            video_path = root_path / get_video_path(ep_idx, key)
            if video_path.suffix.lower() != ".mp4" or not video_path.is_file():
                return False
    return True


def _log_mp4_episode_as_jpeg_frames(
    stream: Any,
    rr: Any,
    *,
    camera_key: str,
    mp4_path: Path,
    from_s: float,
    frame_seqs: Sequence[int],
    timestamps: Sequence[float],
    progress: Any | None = None,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> None:
    """通过 PyAV 顺序解码与滑动窗口多线程 JPEG 编码将单个回合视频写入 Rerun 流。"""
    import av

    if not timestamps:
        return

    target_ts_list = [from_s + ts for ts in timestamps]
    if any(b < a for a, b in zip(target_ts_list, target_ts_list[1:])):
        raise RuntimeError(f"回合时间戳非升序，无法使用顺序视频解码：{mp4_path}")

    max_workers = min(8, os.cpu_count() or 4)
    logged_frames = 0

    def _decode_and_match(use_seek: bool) -> bool:
        nonlocal logged_frames
        with av.open(str(mp4_path)) as inp:
            vstream = inp.streams.video[0]
            vstream.thread_type = "AUTO"
            tb = vstream.time_base
            if tb is None:
                raise RuntimeError(f"视频流缺少 time_base：{mp4_path}")

            if use_seek and from_s > 0.0:
                stream_start = vstream.start_time or 0
                target_pts = stream_start + max(0, int(from_s / float(tb)))
                inp.seek(target_pts, backward=True, stream=vstream)

            pending: deque[tuple[int, float, Future[bytes]]] = deque()
            with ThreadPoolExecutor(max_workers=max_workers) as pool:

                def _drain_one() -> None:
                    nonlocal logged_frames
                    f_seq, f_ts, fut = pending.popleft()
                    jpg_bytes = fut.result()
                    stream.set_time("frame_index", sequence=f_seq)
                    stream.set_time("timestamp", timestamp=f_ts)
                    stream.log(
                        camera_key,
                        rr.EncodedImage(contents=jpg_bytes, media_type="image/jpeg"),
                    )
                    logged_frames += 1
                    if progress is not None:
                        progress.update(1)

                def _submit_frame(idx: int, bgr: np.ndarray) -> None:
                    fut = pool.submit(_encode_bgr_to_jpeg, bgr, quality)
                    pending.append((frame_seqs[idx], timestamps[idx], fut))
                    if len(pending) >= MAX_INFLIGHT_JPEG_FRAMES:
                        _drain_one()

                prev_pts: float | None = None
                prev_bgr: np.ndarray | None = None
                first_frame_pts: float | None = None
                target_idx = 0

                try:
                    for frame in inp.decode(vstream):
                        if frame.pts is None:
                            continue
                        cur_pts = float(frame.pts * tb)
                        if first_frame_pts is None:
                            first_frame_pts = cur_pts
                            # seek 跳过首帧目标时间时立即中止，触发顺序扫描兜底。
                            if use_seek and from_s > 1e-4 and first_frame_pts > target_ts_list[0] + 0.05:
                                return False

                        cur_bgr = frame.to_ndarray(format="bgr24")
                        while (
                            target_idx < len(target_ts_list)
                            and cur_pts >= target_ts_list[target_idx] - 1e-4
                        ):
                            target_ts = target_ts_list[target_idx]
                            if (
                                prev_bgr is not None
                                and prev_pts is not None
                                and abs(prev_pts - target_ts) <= abs(cur_pts - target_ts)
                            ):
                                chosen_bgr = prev_bgr
                            else:
                                chosen_bgr = cur_bgr
                            _submit_frame(target_idx, chosen_bgr)
                            target_idx += 1

                        prev_pts = cur_pts
                        prev_bgr = cur_bgr
                        if target_idx >= len(target_ts_list):
                            break

                    while target_idx < len(target_ts_list) and prev_bgr is not None:
                        _submit_frame(target_idx, prev_bgr)
                        target_idx += 1

                    while pending:
                        _drain_one()
                except Exception:
                    for _, _, fut in pending:
                        fut.cancel()
                    raise

            if target_idx == 0:
                raise RuntimeError(f"未能从 MP4 解码出有效视频帧：{mp4_path}")
            return True

    if from_s > 0.0:
        try:
            if _decode_and_match(use_seek=True):
                return
        except (av.FFmpegError, OSError, RuntimeError):
            # 若 seek 路径已向当前流写入部分帧，禁止重复顺序扫描，交由外层回合级回退重新生成。
            if logged_frames > 0:
                raise
            logger.debug("MP4 seek 解码失败，回退顺序扫描：%s", mp4_path, exc_info=True)

    if not _decode_and_match(use_seek=False):
        raise RuntimeError(f"无法读取 MP4 视频帧：{mp4_path}")


def _remux_mp4_episode_clip(
    src_path: Path,
    from_s: float,
    max_video_ts_s: float,
) -> tuple[bytes, float]:
    """从源 MP4 中按回合时间区间回退至最近关键帧无损切片，返回字节流与起始秒数。"""
    import av

    def _collect_packets(use_seek: bool) -> tuple[bytes, float] | None:
        with av.open(str(src_path)) as inp:
            vstream = inp.streams.video[0]
            tb = vstream.time_base
            if tb is None:
                raise RuntimeError(f"视频流缺少 time_base：{src_path}")

            if use_seek and from_s > 0.0:
                stream_start = vstream.start_time or 0
                target_pts = stream_start + max(0, int(from_s / float(tb)))
                inp.seek(target_pts, backward=True, stream=vstream)

            packets: list[Any] = []
            last_kf_idx: int | None = None
            for pkt in inp.demux(vstream):
                if pkt.dts is None:
                    continue
                dts_s = float(pkt.dts * tb)
                pts_s = float(pkt.pts * tb) if pkt.pts is not None else dts_s
                if packets and pts_s > max_video_ts_s + 1e-3 and dts_s > max_video_ts_s + 1e-3:
                    break
                if pkt.is_keyframe and pts_s <= from_s + 1e-4:
                    last_kf_idx = len(packets)
                packets.append(pkt)

            if use_seek and from_s > 1e-4 and last_kf_idx is None:
                return None

            start_idx = 0 if last_kf_idx is None else last_kf_idx
            selected = packets[start_idx:]
            if not selected:
                raise RuntimeError(
                    f"MP4 回合切片为空：{src_path} [{from_s:.3f}, {max_video_ts_s:.3f}]"
                )

            base_dts = selected[0].dts
            clip_start_s = float(base_dts * tb)
            buf = io.BytesIO()
            with av.open(buf, mode="w", format="mp4") as out:
                out_stream = out.add_stream_from_template(vstream)
                for pkt in selected:
                    pkt.stream = out_stream
                    pkt.dts = pkt.dts - base_dts
                    if pkt.pts is not None:
                        pkt.pts = pkt.pts - base_dts
                    out.mux(pkt)
            return buf.getvalue(), clip_start_s

    if from_s > 0.0:
        try:
            seeked = _collect_packets(use_seek=True)
            if seeked is not None:
                return seeked
        except (av.FFmpegError, OSError, RuntimeError):
            logger.debug("MP4 seek 切片失败，回退顺序扫描：%s", src_path, exc_info=True)

    full_scan = _collect_packets(use_seek=False)
    if full_scan is None:
        raise RuntimeError(f"无法读取 MP4 视频片段：{src_path}")
    return full_scan


def _collect_episode_rows(hf_dataset: Any, episode_indices: Sequence[int]) -> dict[int, list[int]]:
    """从 `hf_dataset` 索引并按回合顺序分组行下标，避免解码视频帧。"""
    target_set = set(episode_indices)
    rows_by_episode: dict[int, list[int]] = {ep_idx: [] for ep_idx in episode_indices}
    total_rows = len(hf_dataset)
    try:
        ep_col = hf_dataset["episode_index"]
        if len(ep_col) == total_rows:
            for row_idx, raw_ep in enumerate(ep_col):
                ep_idx = _as_scalar_int(raw_ep)
                if ep_idx in target_set:
                    rows_by_episode[ep_idx].append(row_idx)
            return rows_by_episode
    except (KeyError, TypeError, IndexError):
        pass

    for row_idx in range(total_rows):
        ep_idx = _as_scalar_int(hf_dataset[row_idx]["episode_index"])
        if ep_idx in target_set:
            rows_by_episode[ep_idx].append(row_idx)
    return rows_by_episode


def _extract_episode_frame_seqs(ep_records: Sequence[dict[str, Any]]) -> list[int]:
    """从回合样本记录序列中提取 `frame_index` 序列号列表。"""
    frame_seqs: list[int] = []
    first_abs_idx: int | None = None
    for local_idx, rec in enumerate(ep_records):
        if "frame_index" in rec:
            frame_seqs.append(_as_scalar_int(rec["frame_index"]))
        elif "index" in rec:
            abs_idx = _as_scalar_int(rec["index"])
            if first_abs_idx is None:
                first_abs_idx = abs_idx
            frame_seqs.append(abs_idx - first_abs_idx)
        else:
            frame_seqs.append(local_idx)
    return frame_seqs


def _write_episode_rrds_fast(
    dataset: Any,
    episode_indices: Sequence[int],
    *,
    target_dir: Path,
    app_id: str,
    safe_repo_id: str,
    blueprint: Any,
    gripper_specs: Sequence[GripperSeriesSpec],
    tracking: TrackingView | None = None,
    video_mode: str = "asset_video",
) -> list[Path]:
    """跳过 DataLoader 图像张量管线，读取 `hf_dataset` 与本地 MP4 生成按回合 `.rrd` 文件。

    参数:
        video_mode: `"asset_video"` 使用无损 MP4 切片 + `VideoFrameReference`；
            `"jpeg"` 使用 PyAV 解码 + 多线程 OpenCV JPEG 写入 `EncodedImage`。
    """
    import rerun as rr

    if video_mode not in ("asset_video", "jpeg"):
        raise ValueError(f"不支持的快速视频写入模式：{video_mode!r}")

    hf_dataset = dataset.hf_dataset
    root_path = Path(getattr(dataset, "root", None) or dataset.meta.root)
    camera_keys = tuple(getattr(dataset.meta, "camera_keys", ()) or ())
    rows_by_episode = _collect_episode_rows(hf_dataset, episode_indices)
    active_episodes = [ep_idx for ep_idx in episode_indices if rows_by_episode[ep_idx]]
    total_frames = sum(len(rows_by_episode[ep_idx]) for ep_idx in active_episodes)
    if total_frames == 0:
        raise ValueError("所选回合不包含任何帧数据。")

    saved_paths: list[Path] = []
    # 仅记录本次调用实际打开/创建的 .rrd 路径，避免异常清理误删目标目录中已有文件。
    created_paths: list[Path] = []
    progress_total = (
        total_frames * len(camera_keys) if video_mode == "jpeg" else total_frames
    )
    progress = tqdm.tqdm(total=progress_total, desc="正在生成 Rerun 回放数据")
    try:
        for order_idx, ep_idx in enumerate(active_episodes):
            rrd_path = target_dir / f"{safe_repo_id}_episode_{ep_idx}.rrd"
            ep_records = [hf_dataset[row_idx] for row_idx in rows_by_episode[ep_idx]]
            timestamps = [_as_scalar_float(rec["timestamp"]) for rec in ep_records]
            frame_seqs = _extract_episode_frame_seqs(ep_records)
            max_frame_ts = max(timestamps)
            ep_meta = _get_episode_meta(dataset, ep_idx)
            if ep_meta is None:
                raise RuntimeError(f"缺少回合 {ep_idx} 的视频元数据。")

            created_paths.append(rrd_path)
            stream = _open_rrd_episode_stream(
                app_id,
                ep_idx,
                rrd_path,
                blueprint,
                gripper_specs,
                activate_blueprint=(order_idx == 0),
                tracking=tracking,
            )
            try:
                if video_mode == "asset_video":
                    video_offsets: dict[str, tuple[float, float]] = {}
                    for key in camera_keys:
                        from_s = float(ep_meta[f"videos/{key}/from_timestamp"])
                        mp4_path = root_path / dataset.meta.get_video_file_path(ep_idx, key)
                        clip_bytes, clip_start_s = _remux_mp4_episode_clip(
                            mp4_path,
                            from_s,
                            from_s + max_frame_ts,
                        )
                        stream.log(
                            key,
                            rr.AssetVideo(contents=clip_bytes, media_type="video/mp4"),
                            static=True,
                        )
                        video_offsets[key] = (from_s, clip_start_s)

                    for local_idx, rec in enumerate(ep_records):
                        frame_ts = timestamps[local_idx]
                        stream.set_time("frame_index", sequence=frame_seqs[local_idx])
                        stream.set_time("timestamp", timestamp=frame_ts)

                        for key, (from_s, clip_start_s) in video_offsets.items():
                            video_sec = max(0.0, from_s + frame_ts - clip_start_s)
                            stream.log(key, rr.VideoFrameReference(seconds=video_sec))

                        _log_step_signals(
                            stream,
                            rr,
                            sample=rec,
                            gripper_specs=gripper_specs,
                            tracking=tracking,
                        )
                        progress.update(1)
                else:
                    for key in camera_keys:
                        from_s = float(ep_meta[f"videos/{key}/from_timestamp"])
                        mp4_path = root_path / dataset.meta.get_video_file_path(ep_idx, key)
                        _log_mp4_episode_as_jpeg_frames(
                            stream,
                            rr,
                            camera_key=key,
                            mp4_path=mp4_path,
                            from_s=from_s,
                            frame_seqs=frame_seqs,
                            timestamps=timestamps,
                            progress=progress,
                        )

                    for local_idx, rec in enumerate(ep_records):
                        stream.set_time("frame_index", sequence=frame_seqs[local_idx])
                        stream.set_time("timestamp", timestamp=timestamps[local_idx])
                        _log_step_signals(
                            stream,
                            rr,
                            sample=rec,
                            gripper_specs=gripper_specs,
                            tracking=tracking,
                        )
            finally:
                _close_rrd_episode_stream(stream)
            saved_paths.append(rrd_path)
    except Exception:
        for partial_path in created_paths:
            partial_path.unlink(missing_ok=True)
        raise
    finally:
        progress.close()

    return saved_paths


def _write_episode_rrds_dataloader(
    dataset: Any,
    default_episode_index: int,
    *,
    target_dir: Path,
    app_id: str,
    safe_repo_id: str,
    blueprint: Any,
    gripper_specs: Sequence[GripperSeriesSpec],
    tracking: TrackingView | None,
    batch_size: int,
    num_workers: int,
    display_compressed_images: bool,
) -> list[Path]:
    """通过 DataLoader 逐帧解码并将每个回合分别写入 `.rrd` 文件。"""
    import rerun as rr
    from lerobot.configs import DEPTH_MILLIMETER_UNIT

    logger.info("正在加载 DataLoader")
    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=num_workers,
        batch_size=batch_size,
    )

    depth_keys = getattr(dataset.meta, "depth_keys", ()) or ()
    depth_meter = (
        1000.0
        if getattr(dataset, "depth_output_unit", None) == DEPTH_MILLIMETER_UNIT
        else 1.0
    )
    depth_ranges: dict[str, tuple[float, float]] = {}
    for key in depth_keys:
        stats = (dataset.meta.stats or {}).get(key)
        if not stats:
            continue
        lo = stats["q01"] if "q01" in stats else stats["min"]
        hi = stats["q99"] if "q99" in stats else stats["max"]
        depth_ranges[key] = (float(np.asarray(lo).item()), float(np.asarray(hi).item()))

    saved_paths: list[Path] = []
    current_ep_idx: int | None = None
    current_stream: Any = None
    first_index_by_episode: dict[int, int] = {}
    gc_collected = False
    activated_blueprint = False

    try:
        for batch in tqdm.tqdm(dataloader, total=len(dataloader), desc="正在生成 Rerun 回放数据"):
            batch_episodes = batch.get("episode_index")
            batch_frames = batch.get("frame_index")

            for idx in range(len(batch["index"])):
                ep_idx = (
                    int(batch_episodes[idx].item())
                    if batch_episodes is not None
                    else default_episode_index
                )
                if ep_idx != current_ep_idx:
                    _close_rrd_episode_stream(current_stream)
                    rrd_path = target_dir / f"{safe_repo_id}_episode_{ep_idx}.rrd"
                    current_stream = _open_rrd_episode_stream(
                        app_id,
                        ep_idx,
                        rrd_path,
                        blueprint,
                        gripper_specs,
                        activate_blueprint=not activated_blueprint,
                        tracking=tracking,
                    )
                    activated_blueprint = True
                    if not gc_collected:
                        # 避免多进程 DataLoader 在 Rerun 初始化后阻塞刷新。
                        gc.collect()
                        gc_collected = True
                    saved_paths.append(rrd_path)
                    current_ep_idx = ep_idx

                abs_idx = int(batch["index"][idx].item())
                if batch_frames is not None:
                    frame_seq = int(batch_frames[idx].item())
                else:
                    first_idx = first_index_by_episode.setdefault(ep_idx, abs_idx)
                    frame_seq = abs_idx - first_idx

                current_stream.set_time("frame_index", sequence=frame_seq)
                current_stream.set_time(
                    "timestamp",
                    timestamp=float(batch["timestamp"][idx].item()),
                )

                for key in dataset.meta.camera_keys:
                    if key in depth_keys:
                        depth = _to_hwc_float32_numpy(batch[key][idx])
                        depth_entity = rr.DepthImage(
                            depth,
                            meter=depth_meter,
                            colormap=rr.components.Colormap.Viridis,
                            depth_range=depth_ranges.get(key),
                        )
                        current_stream.log(key, entity=depth_entity)
                    else:
                        img = _to_hwc_uint8_numpy(batch[key][idx])
                        img_entity = (
                            rr.Image(img).compress()
                            if display_compressed_images
                            else rr.Image(img)
                        )
                        current_stream.log(key, entity=img_entity)

                _log_step_signals(
                    current_stream,
                    rr,
                    sample=batch,
                    gripper_specs=gripper_specs,
                    tracking=tracking,
                    batch_idx=idx,
                )

        _close_rrd_episode_stream(current_stream)
        current_stream = None
    finally:
        if current_stream is not None:
            _close_rrd_episode_stream(current_stream)

    return saved_paths


def _run_managed_rerun_process(
    command: list[str],
    *,
    interrupt_message: str,
) -> None:
    """前台启动并托管 Rerun 进程，等待窗口退出或 Ctrl-C 后回收进程。"""
    proc = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    register_viewer_process(proc)
    try:
        returncode = proc.wait()
        if returncode != 0:
            logger.warning("Rerun 进程退出码为 %d。", returncode)
    except KeyboardInterrupt:
        logger.info("%s", interrupt_message)
    finally:
        terminate_viewer_process(proc)


def visualize_dataset(
    dataset: Any,
    episode_indices: Sequence[int] | None = None,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    mode: str = "local",
    web_port: int | None = None,
    grpc_port: int = DEFAULT_GRPC_PORT,
    save: bool = False,
    output_dir: Path | None = None,
    display_compressed_images: bool = False,
    display_mode: str = "rerun",
    host: str = "127.0.0.1",
    autoplay: bool | None = None,
    cache_dir: Path | None = None,
) -> list[Path]:
    """将指定回合的数据写入按回合 `.rrd` 文件并启动 Rerun 回放（或启动 Foxglove 服务）。

    参数:
        dataset: 已按目标回合过滤的 `LeRobotDataset` 实例。
        episode_indices: 待回放的回合索引序列；在 Rerun 模式下用于快路径定位与
            Foxglove 单回合校验，为 `None` 时从 `dataset.episodes` 推断。
        batch_size: DataLoader 回退路径的批大小。
        num_workers: DataLoader 回退路径的工作进程数。
        mode: Rerun 模式，`local` 写完临时 `.rrd` 后前台弹窗，`distant` 托管远程服务。
        web_port: 远程 Rerun Web 查看器端口或 Foxglove 服务端口。
        grpc_port: 远程 Rerun gRPC 服务端口。
        save: 为 True 时按回合导出 `.rrd` 文件至 `output_dir` 而不弹窗。
        output_dir: `save=True` 时的 `.rrd` 输出目录。
        display_compressed_images: 强制走逐帧解码并以 JPEG 压缩形式写入图像。
        display_mode: 可视化后端，`rerun` 或 `foxglove`。
        host: Foxglove 服务绑定地址。
        autoplay: 加载后是否自动播放；为 `None` 时 Rerun 默认暂停、Foxglove 默认自动播放。
        cache_dir: 覆盖临时会话缓存根目录（测试用）；为 `None` 时使用 `~/.cache/handumi/viz`。

    返回:
        当 `mode == "local"` 且 `save=True` 时返回按回合生成的 `.rrd` 路径列表，否则返回空列表。
    """
    resolved_autoplay = _resolve_autoplay(display_mode, autoplay)

    if episode_indices is not None:
        resolved_episodes = list(episode_indices)
    else:
        dataset_episodes = getattr(dataset, "episodes", None)
        resolved_episodes = (
            list(dataset_episodes) if dataset_episodes is not None else []
        )

    if save and display_mode != "rerun":
        raise ValueError("--save 仅支持 Rerun 模式（--display-mode rerun）。")

    if display_mode == "foxglove":
        from lerobot.utils.foxglove_visualization import serve_foxglove_dataset_playback

        foxglove_episodes = resolved_episodes if resolved_episodes else [0]
        if len(foxglove_episodes) != 1:
            raise ValueError(
                "Foxglove 模式仅支持单个回合回放，请通过 --start-episode 和 --end-episode "
                "指定单个回合（例如 --start-episode 0 --end-episode 0）。"
            )

        logger.info("启动 Foxglove 可视化服务")
        serve_foxglove_dataset_playback(
            dataset,
            foxglove_episodes[0],
            host=host,
            port=web_port if web_port is not None else DEFAULT_FOXGLOVE_PORT,
            compress_images=display_compressed_images,
            autoplay=resolved_autoplay,
        )
        return []

    if mode not in ("local", "distant"):
        raise ValueError(f"不支持的 mode: {mode!r}，仅支持 'local' 或 'distant'")

    if save and mode != "local":
        raise ValueError("--save 仅支持本地模式（--mode local），不可与 --mode distant 同时使用。")

    if save and output_dir is None:
        raise ValueError("启用 --save 时必须同时指定 --output-dir。")

    if len(dataset) == 0:
        raise ValueError("所选回合不包含任何帧数据。")

    repo_id = dataset.repo_id
    gripper_specs = resolve_gripper_specs(dataset)
    tracking = resolve_tracking_view(dataset.features, _load_handumi_meta(dataset) or {})
    default_episode_index = int(resolved_episodes[0]) if resolved_episodes else 0

    blueprint = build_blueprint_from_dataset(
        dataset,
        gripper_specs=gripper_specs,
        autoplay=resolved_autoplay,
        tracking=tracking,
    )
    safe_repo_id = repo_id.replace("/", "_")
    app_id = f"handumi_viz_{safe_repo_id}"

    temp_session_dir = (
        None if (mode == "local" and save) else _create_session_cache_dir(cache_dir)
    )
    target_dir = Path(output_dir) if (mode == "local" and save) else temp_session_dir
    assert target_dir is not None

    try:
        saved_paths: list[Path] | None = None
        if _can_use_local_mp4_fast_path(dataset, resolved_episodes):
            if not display_compressed_images and _ffmpeg_supports_rerun_asset_video():
                fast_video_mode = "asset_video"
            else:
                fast_video_mode = "jpeg"
                if not display_compressed_images:
                    ffmpeg_ver = _detect_system_ffmpeg_version()
                    ver_str = (
                        f"{ffmpeg_ver[0]}.{ffmpeg_ver[1]}"
                        if ffmpeg_ver is not None
                        else "未检测到"
                    )
                    logger.info(
                        "当前系统 FFmpeg 版本为 %s（Rerun 本地 H.264 视频直引需要 >= %d.%d），"
                        "已自动切换为多线程 JPEG 帧写入以确保画面正常显示。",
                        ver_str,
                        MIN_RERUN_ASSET_VIDEO_FFMPEG_VERSION[0],
                        MIN_RERUN_ASSET_VIDEO_FFMPEG_VERSION[1],
                    )
            try:
                saved_paths = _write_episode_rrds_fast(
                    dataset,
                    resolved_episodes,
                    target_dir=target_dir,
                    app_id=app_id,
                    safe_repo_id=safe_repo_id,
                    blueprint=blueprint,
                    gripper_specs=gripper_specs,
                    tracking=tracking,
                    video_mode=fast_video_mode,
                )
            except Exception as exc:  # noqa: BLE001 - 快速切片或编码失败时安全回退逐帧路径
                logger.warning(
                    "本地 MP4 快速路径（%s）失败（%s），自动回退至 DataLoader 逐帧解码模式。",
                    fast_video_mode,
                    exc,
                )
                saved_paths = None

        if saved_paths is None:
            saved_paths = _write_episode_rrds_dataloader(
                dataset,
                default_episode_index,
                target_dir=target_dir,
                app_id=app_id,
                safe_repo_id=safe_repo_id,
                blueprint=blueprint,
                gripper_specs=gripper_specs,
                tracking=tracking,
                batch_size=batch_size,
                num_workers=num_workers,
                display_compressed_images=display_compressed_images,
            )

        if mode == "local" and save:
            return saved_paths

        rerun_exe = str(resolve_rerun_executable())
        rrd_args = [str(path) for path in saved_paths]
        if mode == "local":
            logger.info(
                "已准备 %d 个回合数据，正在打开 Rerun 窗口（关闭窗口或按 Ctrl-C 自动退出并清理临时文件）。",
                len(saved_paths),
            )
            _run_managed_rerun_process(
                [rerun_exe, "--new", "--hide-welcome-screen", *rrd_args],
                interrupt_message="收到 Ctrl-C，正在关闭 Rerun 窗口并清理临时文件。",
            )
        else:
            resolved_web_port = (
                web_port if web_port is not None else DEFAULT_RERUN_PORT
            )
            logger.info(
                "远程 Rerun 服务已启动：本地可执行 `rerun rerun+http://<IP>:%d/proxy`，"
                "或浏览器访问 `http://<IP>:%d`（按 Ctrl-C 退出并清理临时文件）。",
                grpc_port,
                resolved_web_port,
            )
            _run_managed_rerun_process(
                [
                    rerun_exe,
                    "--serve-web",
                    "--port",
                    str(grpc_port),
                    "--web-viewer-port",
                    str(resolved_web_port),
                    *rrd_args,
                ],
                interrupt_message="收到 Ctrl-C，退出远程可视化服务并清理临时文件。",
            )
    finally:
        if temp_session_dir is not None:
            shutil.rmtree(temp_session_dir, ignore_errors=True)

    return []


def build_parser() -> argparse.ArgumentParser:
    """构建 `handumi dataset viz` 命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description=(
            "在 Rerun 中回放指定区间或全部回合的录制画面、三维跟踪位姿、夹爪开合度及状态/动作曲线。"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "dataset",
        help="本地数据集目录路径或 Hugging Face 仓库标识。",
    )
    parser.add_argument(
        "--start-episode",
        type=int,
        default=None,
        help="回放起始回合索引（0-based，含该回合）；不指定则从第 0 回合开始。",
    )
    parser.add_argument(
        "--end-episode",
        type=int,
        default=None,
        help="回放结束回合索引（0-based，含该回合）；不指定则加载至最后一个回合。",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="覆盖写入 Rerun 会话与导出文件名的数据集仓库标识。",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Hub 数据集修订分支。",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["local", "distant"],
        default="local",
        help="Rerun 查看模式：local 生成临时 .rrd 后前台打开窗口，distant 托管远程服务。",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="按回合导出 .rrd 文件至 --output-dir 而不启动本地窗口。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="启用 --save 时的 .rrd 输出目录。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="DataLoader 回退路径读取批大小。",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader 回退路径工作进程数。",
    )
    parser.add_argument(
        "--web-port",
        type=int,
        default=None,
        help="远程 Rerun Web 查看器端口（默认 9090）或 Foxglove 端口（默认 8765）。",
    )
    parser.add_argument(
        "--grpc-port",
        type=int,
        default=9876,
        help="远程 Rerun gRPC 服务端口。",
    )
    parser.add_argument(
        "--tolerance-s",
        type=float,
        default=1e-4,
        help="时间戳对齐容差（s）。",
    )
    parser.add_argument(
        "--video-backend",
        type=str,
        choices=["pyav", "torchcodec"],
        default="pyav",
        help="视频解码后端（默认 pyav，避免无 CUDA/libnvrtc 环境加载 torchcodec 告警）。",
    )
    parser.add_argument(
        "--display-compressed-images",
        action="store_true",
        help="强制回退逐帧解码并以 JPEG 压缩形式写入图像（默认本地 MP4 走无损直引）。",
    )
    parser.add_argument(
        "--display-mode",
        type=str,
        choices=["rerun", "foxglove"],
        default="rerun",
        help="可视化后端选择（foxglove 仅支持单个回合回放）。",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Foxglove WebSocket 服务绑定地址。",
    )
    parser.add_argument(
        "--autoplay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "是否加载完成后自动播放；不指定时 Rerun 模式默认暂停、Foxglove 模式默认自动播放，"
            "传 --autoplay 或 --no-autoplay 可同时覆盖两种模式。"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """命令行入口：解析回合区间并启动数据集可视化回放。"""
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.start_episode is not None and args.start_episode < 0:
        raise SystemExit("--start-episode 必须为非负整数。")
    if args.end_episode is not None and args.end_episode < 0:
        raise SystemExit("--end-episode 必须为非负整数。")
    if (
        args.start_episode is not None
        and args.end_episode is not None
        and args.start_episode > args.end_episode
    ):
        raise SystemExit(
            f"--start-episode ({args.start_episode}) 不能大于 --end-episode ({args.end_episode})。"
        )
    if args.save and args.display_mode != "rerun":
        raise SystemExit("--save 仅支持 Rerun 模式（--display-mode rerun）。")
    if args.save and args.mode != "local":
        raise SystemExit("--save 仅支持本地模式（--mode local），不可与 --mode distant 同时使用。")
    if args.save and args.output_dir is None:
        raise SystemExit("启用 --save 时必须同时指定 --output-dir。")

    logging.basicConfig(level=logging.INFO)
    selection = resolve_dataset_selection(args.dataset, revision=args.revision)
    if selection.local and not selection.root.exists():
        raise SystemExit(f"数据集目录不存在：{selection.root}")

    repo_id = args.repo_id or selection.repo_id

    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(
        repo_id,
        root=selection.root if selection.local else None,
        revision=None if selection.local else selection.revision,
    )
    try:
        episode_indices = resolve_episode_indices(
            meta.total_episodes,
            start_episode=args.start_episode,
            end_episode=args.end_episode,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args.display_mode == "foxglove" and len(episode_indices) != 1:
        raise SystemExit(
            "Foxglove 模式仅支持单个回合回放，请通过 --start-episode 和 --end-episode "
            "指定单个回合（例如 --start-episode 0 --end-episode 0）。"
        )

    if len(episode_indices) == 1:
        logger.info("正在加载数据集 %s（回合 %d）", selection.root, episode_indices[0])
    else:
        logger.info(
            "正在加载数据集 %s（共 %d 个回合：%d..%d）",
            selection.root,
            len(episode_indices),
            episode_indices[0],
            episode_indices[-1],
        )

    dataset = LeRobotDataset(
        repo_id,
        episodes=episode_indices,
        root=selection.root if selection.local else None,
        revision=None if selection.local else selection.revision,
        tolerance_s=args.tolerance_s,
        video_backend=args.video_backend,
    )

    rrd_paths = visualize_dataset(
        dataset,
        episode_indices,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        mode=args.mode,
        web_port=args.web_port,
        grpc_port=args.grpc_port,
        save=args.save,
        output_dir=args.output_dir,
        display_compressed_images=args.display_compressed_images,
        display_mode=args.display_mode,
        host=args.host,
        autoplay=args.autoplay,
    )
    if len(rrd_paths) == 1:
        print(f"已保存 Rerun 回放文件：{rrd_paths[0]}")
    elif rrd_paths:
        print(f"已保存 {len(rrd_paths)} 个 Rerun 回放文件：")
        for rrd_path in rrd_paths:
            print(f"  - {rrd_path}")


if __name__ == "__main__":
    main()
