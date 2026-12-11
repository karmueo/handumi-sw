#!/usr/bin/env python3
"""通过本机桌面和工具标定将原始 HandUMI 录制转换为关节数据集。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from dotenv import load_dotenv

from handumi.calibration.control_tcp import (
    DEFAULT_DEVICE as DEFAULT_CONTROLLER_DEVICE,
)
from handumi.calibration.control_tcp import (
    ControllerTcpCalibration,
    controller_tcp_calibration_metadata,
)
from handumi.calibration.deployment import deployment_calibration_metadata
from handumi.config import DEFAULT_RIG_CONFIG
from handumi.dataset.canonical import (
    canonical_gripper_mode,
    canonical_joint_layout,
    canonical_state_layout_name,
    canonicalize_joint_trajectory,
)
from handumi.dataset.reader import dataset_root_from_repo_id, handumi_metadata
from handumi.dataset.tabular import row_scalar
from handumi.robots.registry import (
    load_embodiment,
    load_robot_config,
    robot_config_metadata,
)
from handumi.scripts.replay import ik_debug
from handumi.scripts.replay.endpoint_crop import GRIPPER_MOTION_EPSILON_M
from handumi.scripts.replay.joint_smoothing import (
    JOINT_SMOOTHING_VERSION,
    smooth_rm75b_rollout,
)
from handumi.scripts.replay.local_tcp import (
    LOCAL_TCP_DEFAULTS,
    LOCAL_TCP_ROBOTS,
    check_local_tcp_input,
)

if TYPE_CHECKING:
    from handumi.dataset import EpisodeResult
    from handumi.dataset.quality import EpisodeQualityConfig, EpisodeQualityReport
    from handumi.dataset.writer import DatasetWriteResult
    from handumi.scripts.replay.replay_in_sim import TcpCalibrationSelection

load_dotenv()


@dataclass(frozen=True)
class ConversionTcpCalibrationSelection:
    """存放实际应用的源 TCP 标定和写入数据集的来源信息。"""

    calibration: ControllerTcpCalibration
    metadata: dict[str, Any]
    source: str

# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _positive_jobs(value: str) -> int:
    """解析正整数进程数，让非法参数在处理数据前报错。"""
    try:
        jobs = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--jobs must be a positive integer") from exc
    if jobs < 1:
        raise argparse.ArgumentTypeError("--jobs must be at least 1")
    return jobs


def build_parser(*, show_advanced: bool = False) -> argparse.ArgumentParser:
    """构建固定本机单臂转换的参数解析器。"""
    def advanced(text: str) -> str:
        return text if show_advanced else argparse.SUPPRESS

    parser = argparse.ArgumentParser(
        description=(
            "Convert a PICO/HandUMI LeRobot dataset to an embodiment-specific "
            "joint-angle dataset via IK retargeting."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ------------------------------------------------------------------
    # Source / output datasets
    # ------------------------------------------------------------------
    ds = parser.add_argument_group("Dataset I/O")
    ds.add_argument(
        "dataset",
        help="Local source dataset path or Hugging Face repo id.",
    )
    ds.add_argument(
        "--output",
        default=None,
        help=(
            "Local output path or Hugging Face repository id. Defaults to a "
            "robot-suffixed dataset under outputs/datasets/."
        ),
    )
    ds.add_argument(
        "--revision",
        default="main",
        help=advanced("Git revision of the source dataset."),
    )
    ds.add_argument(
        "--rig-config",
        type=Path,
        default=DEFAULT_RIG_CONFIG,
        help=advanced("Machine-local rig YAML used to select lab deployment calibration."),
    )
    ds.add_argument(
        "--source",
        default="observation.state",
        help=advanced("Raw 16D HandUMI feature column to convert."),
    )
    ds.add_argument(
        "--episodes",
        default=None,
        help=(
            "Comma-separated list of episode indices to process "
            "(default: all episodes)."
        ),
    )
    ds.add_argument(
        "--task",
        default=None,
        help=(
            "Override the task description for all episodes.  "
            "When not set the script tries to read tasks from the source "
            "dataset's tasks.parquet."
        ),
    )
    ds.add_argument(
        "--push-to-hub",
        action="store_true",
        help=advanced("Push the resulting dataset to the Hugging Face Hub."),
    )
    ds.add_argument(
        "--hub-token",
        default=None,
        help=advanced("Hugging Face token; defaults to HF_TOKEN."),
    )
    ds.add_argument(
        "--quality-config",
        type=Path,
        default=Path("configs/quality.yaml"),
        help=advanced("Offline episode-acceptance thresholds."),
    )
    ds.add_argument(
        "--skip-quality-filter",
        action="store_true",
        help=advanced("Convert rejected episodes too; debugging only."),
    )

    # ------------------------------------------------------------------
    # Embodiment selection
    # ------------------------------------------------------------------
    emb = parser.add_argument_group("Embodiment")
    emb.add_argument(
        "--robot",
        dest="embodiment",
        choices=LOCAL_TCP_ROBOTS,
        default="rm75b",
        help="Target robot; loads its validated retargeting profile.",
    )

    # ------------------------------------------------------------------
    # Shared IK parameters
    # ------------------------------------------------------------------
    ik = parser.add_argument_group("Shared IK parameters")
    ik.add_argument(
        "--gripper-max-width-m",
        type=float,
        default=None,
        help=advanced("HandUMI full opening (m) that maps to the robot gripper fully "
        "open; defaults to the selected robot configuration. Recorded normalized "
        "Feetech values take precedence in replay-parity conversion."),
    )
    ik.add_argument(
        "--controller-device",
        choices=("pico", "meta", "vive"),
        default=None,
        help=advanced(
            "Override the source tracking device. Defaults to dataset metadata, "
            f"then {DEFAULT_CONTROLLER_DEVICE!r} for legacy datasets."
        ),
    )
    ik.add_argument(
        "--controller-tcp-calibration",
        type=Path,
        default=None,
        help=advanced("Override the source robot/device Controller->TCP calibration."),
    )
    ik.add_argument(
        "--robot-tcp-calibration", type=Path, default=None,
        help=advanced("Robot end-link to TCP calibration snapshot."),
    )
    ik.add_argument("--max-ik-position-error-m", type=float, default=0.02, help=advanced("Maximum TCP position error in meters."))
    ik.add_argument("--max-ik-rotation-error-deg", type=float, default=None, help=advanced("Maximum TCP rotation error."))
    ik.add_argument("--table-clearance-warning-m", type=float, default=0.10, help=advanced("Table-clearance warning threshold."))

    parser.add_argument(
        "--help-advanced", action="store_true", help="Show expert IK and calibration options."
    )
    parser.add_argument(
        "--jobs",
        type=_positive_jobs,
        default=12,
        help="Maximum concurrent solves across episodes and RM75B start candidates; "
        "limited by available CPUs. 1 solves in order.",
    )
    parser.add_argument(
        "--no-solve-cache",
        action="store_true",
        help="Solve without reading or writing replay caches.",
    )
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Directory for complete per-episode replay caches.")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="Recompute complete per-episode caches.")
    parser.add_argument(
        "--debug", action="store_true",
        help="Keep finite IK trajectories that exceed TCP error limits for simulation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and print the conversion plan without loading episodes.",
    )

    parser.set_defaults(
        **LOCAL_TCP_DEFAULTS, compose_source="commanded", translation_scale=1.0,
        raw_controller_debug=False, initial_solve_iterations=12, initial_position_tolerance_m=None,
        use_dataset_tcp_calibration=False,
    )
    return parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


JOINT_DATASET_SUFFIX = "joints"


def _default_output_repo_id(source_repo_id: str, embodiment: str) -> str:
    """Derive ``{namespace}/{source_name}-{embodiment}-joints``.

    The name states both halves of what makes the dataset specific: the
    embodiment whose kinematics produced the values, and that they are joint
    angles rather than the robot-agnostic capture. A raw dataset converted for
    two robots then yields two names that cannot be mistaken for each other or
    for their source.
    """
    repo_id = source_repo_id.rstrip("/")
    suffix = f"-{embodiment}-{JOINT_DATASET_SUFFIX}"
    if "/" in repo_id:
        namespace, name = repo_id.rsplit("/", 1)
        return f"{namespace}/{name}{suffix}"
    return f"{repo_id}{suffix}"


def _resolve_conversion_output(
    value: str | None,
    *,
    source_repo_id: str,
    embodiment: str,
    debug: bool = False,
) -> tuple[str, Path]:
    """解析标准关节数据的默认路径或显式输出。"""
    if debug:
        default = dataset_root_from_repo_id(f"{_default_output_repo_id(source_repo_id, embodiment)}-debug")
        root = Path(value).expanduser() if value is not None else default
        return f"local/{root.name}", root
    if value is None:
        repo_id = _default_output_repo_id(source_repo_id, embodiment)
        return repo_id, dataset_root_from_repo_id(repo_id)

    candidate = Path(value).expanduser()
    looks_local = (
        value.startswith((".", "/", "~", "outputs/"))
        or candidate.exists()
        or candidate.parent.exists()
    )
    if looks_local:
        return f"local/{candidate.name}", candidate
    return value, dataset_root_from_repo_id(value)


@contextmanager
def _conversion_destination(root: Path, *, debug: bool) -> Iterator[Path]:
    """正常转换直接写入，调试数据和诊断全部就绪后发布到新目录。"""
    if not debug:
        yield root
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as staging:
        prepared = Path(staging) / root.name
        yield prepared
        if root.exists() or root.is_symlink():
            raise FileExistsError(f"Debug output already exists: {root}")
        os.rename(prepared, root)


def _capture_target_robot(source_info: dict[str, Any]) -> str | None:
    """Name of the robot profile the capture itself recorded, if any."""
    handumi = source_info.get("handumi")
    target = handumi.get("target_robot") if isinstance(handumi, dict) else None
    if isinstance(target, dict) and target.get("name"):
        return str(target["name"])
    return None


def _resolve_cli_profile(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """解析固定工作流的误差门槛并校验缓存选项。"""
    if getattr(args, "refresh_cache", False) and args.no_solve_cache:
        parser.error("--refresh-cache and --no-solve-cache are mutually exclusive.")
    if getattr(args, "debug", False) and args.push_to_hub:
        parser.error("--debug writes a local simulation dataset and cannot be used with --push-to-hub.")
    from handumi.scripts.replay.replay_in_sim import resolve_replay_options

    resolve_replay_options(args)

    if args.initial_solve_iterations < 1:
        parser.error("--initial-solve-iterations must be >= 1.")
    if args.initial_position_tolerance_m <= 0.0:
        parser.error("--initial-position-tolerance-m must be > 0.")
    if args.max_ik_position_error_m <= 0.0:
        parser.error("--max-ik-position-error-m must be > 0.")
    if args.max_ik_rotation_error_deg <= 0.0:
        parser.error("--max-ik-rotation-error-deg must be > 0.")
    if args.table_clearance_warning_m <= 0.0:
        parser.error("--table-clearance-warning-m must be > 0.")


def _deployment_calibration_metadata(args: argparse.Namespace) -> dict[str, Any] | None:
    selection = getattr(args, "deployment_selection", None)
    if selection is None:
        return None
    metadata = deployment_calibration_metadata(selection)
    metadata["sha256"] = (
        hashlib.sha256(selection.path.read_bytes()).hexdigest()
        if selection.path is not None else None
    )
    metadata["robot_from_table_pose7"] = selection.pose7.tolist()
    metadata["role"] = "reference"
    metadata["per_episode"] = True
    return metadata


def _write_calibration_catalog(output_root: Path, args: argparse.Namespace) -> None:
    selection = getattr(args, "controller_tcp_selection", None)
    if selection is None:
        return
    calibration_dir = output_root / "meta" / "calibrations"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    (calibration_dir / "000000.json").write_text(
        json.dumps(
            {
                "calibration_id": 0,
                "type": "controller_tcp",
                "metadata": selection.metadata,
            },
            indent=4,
        )
    )


def _parse_episode_list(value: str | None, max_episodes: int) -> list[int]:
    if value is None:
        return list(range(max_episodes))
    indices = [int(x.strip()) for x in value.split(",") if x.strip()]
    out_of_range = [idx for idx in indices if idx < 0 or idx >= max_episodes]
    if out_of_range:
        raise ValueError(
            f"Episode indices out of range [0, {max_episodes - 1}]: {out_of_range}"
        )
    return indices


def _load_source_tasks(source_root: Path) -> dict[int, str]:
    """Return a mapping ``{episode_index: task_string}`` from tasks.parquet."""
    import pandas as pd

    tasks_path = source_root / "meta" / "tasks.parquet"
    episodes_dir = source_root / "meta" / "episodes"
    task_map: dict[int, str] = {}

    if not tasks_path.exists():
        return task_map

    tasks_df = pd.read_parquet(tasks_path)
    task_idx_to_str: dict[int, str] = {
        int(row_scalar(row, "task_index")): str(task_str)
        for task_str, row in tasks_df.iterrows()
    }

    if not episodes_dir.exists():
        return task_map

    import glob

    for parquet_path in sorted(glob.glob(str(episodes_dir / "**/*.parquet"), recursive=True)):
        ep_df = pd.read_parquet(parquet_path)
        for _, row in ep_df.iterrows():
            ep_idx = int(row_scalar(row, "episode_index"))
            task_list = row.get("tasks", [])
            if task_list and len(task_list) > 0:
                first_task_idx = task_list[0] if isinstance(task_list[0], (int, np.integer)) else 0
                task_map[ep_idx] = task_idx_to_str.get(int(first_task_idx), "task")
    return task_map


def _resolve_conversion_tcp_calibration(
    args: argparse.Namespace,
    source_info: dict[str, Any],
    selection: TcpCalibrationSelection | None = None,
) -> ConversionTcpCalibrationSelection:
    """按共享求解顺序选择源标定，并生成转换数据集的标定快照。"""
    from handumi.scripts.replay.replay_in_sim import select_source_tcp

    if selection is None:
        selection = select_source_tcp(args, source_info, robot=args.embodiment, require_tool_frame=True)
    calibration = selection.calibration
    if calibration.source is None:
        metadata = dict(handumi_metadata(source_info)["controller_tcp_calibration"])
        metadata["applied_to_state"] = True
    else:
        metadata = controller_tcp_calibration_metadata(
            calibration.source,
            applied_to_state=True,
            source_robot=selection.source_robot,
            source_gripper=selection.source_gripper,
            tracking_device=selection.tracking_device,
            controller_mount=selection.controller_mount,
        )
    args.controller_device = selection.tracking_device
    return ConversionTcpCalibrationSelection(calibration, metadata, selection.source)


class _ThreadLocalStdout:
    """将工作线程的标准输出隔离到线程局部缓冲区，避免多线程相互篡改 sys.stdout。"""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped
        self._local = threading.local()

    def set_buffer(self, buffer: io.StringIO | None) -> io.StringIO | None:
        previous = getattr(self._local, "buffer", None)
        self._local.buffer = buffer
        return previous

    def write(self, data: str) -> int:
        buffer = getattr(self._local, "buffer", None)
        if buffer is not None:
            return buffer.write(data)
        return self._wrapped.write(data)

    def writelines(self, lines: Any) -> None:
        buffer = getattr(self._local, "buffer", None)
        if buffer is not None:
            buffer.writelines(lines)
            return
        self._wrapped.writelines(lines)

    def flush(self) -> None:
        buffer = getattr(self._local, "buffer", None)
        if buffer is not None:
            buffer.flush()
            return
        self._wrapped.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._wrapped, "isatty", lambda: False)())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


@contextmanager
def _thread_local_stdout_proxy() -> Iterator[None]:
    """在并发求解期间安装线程局部 stdout 代理，退出时恢复原 stdout。"""
    original = sys.stdout
    if isinstance(original, _ThreadLocalStdout):
        yield
        return
    proxy = _ThreadLocalStdout(original)
    sys.stdout = proxy
    try:
        yield
    finally:
        sys.stdout = original


@contextmanager
def _capture_thread_stdout(buffer: io.StringIO) -> Iterator[None]:
    """在并发代理存在时隔离本线程输出，否则回退单线程 redirect_stdout。"""
    current = sys.stdout
    if isinstance(current, _ThreadLocalStdout):
        previous = current.set_buffer(buffer)
        try:
            yield
        finally:
            current.set_buffer(previous)
        return
    import contextlib

    with contextlib.redirect_stdout(buffer):
        yield


class _JaxlsLogger:
    """屏蔽求解器建模的 INFO 输出，转发其他级别和日志方法。"""

    def __init__(self, logger: Any) -> None:
        """保存求解器原有日志对象及其输出配置。"""
        self._logger = logger

    def info(self, *_args: Any, **_kwargs: Any) -> None:
        """忽略逐次分析最小二乘问题时的 INFO 消息。"""

    def __getattr__(self, name: str) -> Any:
        """把其余方法和级别交给原日志对象。"""
        return getattr(self._logger, name)


@contextmanager
def _quiet_jaxls_info() -> Iterator[None]:
    """转换期间仅替换 JaxLS 问题分析模块的日志对象，退出时恢复。"""
    from jaxls import _problem

    original = _problem.logger
    _problem.logger = _JaxlsLogger(original)
    try:
        yield
    finally:
        _problem.logger = original


def _shared_conversion_runtime(args: argparse.Namespace) -> None:
    """预加载转换共享的机器人模型与基准自碰撞检查器，避免每段重复构建。"""
    collision_kind = (
        "gripper-box"
        if args.embodiment == "rm75b" and args.retarget_mode == "absolute-tcp"
        else "full"
    )
    runtime = load_embodiment(args.embodiment, collision_kind=collision_kind)
    args._runtime = runtime
    checker = None
    if (
        args.embodiment == "rm75b"
        and args.retarget_mode == "absolute-tcp"
        and runtime.config.ik_weights.collision_enabled
    ):
        from handumi.robots.self_collision import GripperBoxCollisionChecker

        solver = runtime.solver_cls()
        checker = GripperBoxCollisionChecker(
            runtime.robot,
            solver.robot_collision,
            runtime.load_urdf(),
            runtime.config.ik_weights.self_collision_margin,
        )
    args._collision_checker = checker


def _presolve_worker_state(*, args: argparse.Namespace) -> dict[str, object]:
    """在共享进程内保存转换配置供多线程预求解读取。"""
    return {"args": args}


def _presolve_one(episode: int, state: dict[str, object]) -> dict[str, object]:
    """预求解一段；失败留给主进程按原有流程处理或复用确定性错误。"""
    args = state["args"]
    captured = io.StringIO()
    try:
        replay_args = _replay_args_for_episode(args, episode)
        with _capture_thread_stdout(captured):
            rollout = _prepare_conversion_rollout(args, replay_args)
    except SystemExit as exc:
        return {
            "episode": episode,
            "error": str(exc),
            "is_system_exit": True,
            "initial_fidelity_failure": _debug_initial_fidelity_failure(args, exc),
        }
    except Exception as exc:
        return {"episode": episode, "error": str(exc)}
    return {
        "episode": episode,
        "rollout": {
            key: np.asarray(value)
            for key, value in rollout.items()
            if isinstance(value, np.ndarray)
        },
    }


def _cached_solve_for(
    args: argparse.Namespace, episode: int
) -> dict[str, np.ndarray] | None:
    """读取与本次求解设置匹配的完整回放缓存。"""
    if args.no_solve_cache or getattr(args, "refresh_cache", False):
        return None
    # 完整回放缓存与消费端使用相同校验；出错时留给逐段处理报告。
    from handumi.scripts.replay.replay_prepare import load_prepared_episode

    try:
        return load_prepared_episode(_replay_args_for_episode(args, episode))
    except (Exception, SystemExit):
        return None


_DEFAULT_CACHED_SOLVE_FOR = _cached_solve_for


def _probe_cached_solve(
    args: argparse.Namespace, episode: int
) -> tuple[str, dict[str, np.ndarray] | str | None]:
    """探测完整回放缓存，区分命中轨迹、确定性失败与未命中。"""
    from handumi.scripts.replay.replay_prepare import load_prepared_episode

    captured = io.StringIO()
    try:
        replay_args = _replay_args_for_episode(args, episode)
        with _capture_thread_stdout(captured):
            cached = load_prepared_episode(replay_args)
    except SystemExit as exc:
        if not _debug_initial_fidelity_failure(args, exc):
            return "failed", str(exc)
        return "miss", None
    except Exception:
        return "miss", None
    if cached is not None:
        return "hit", cached
    return "miss", None


def presolve_episodes(
    args: argparse.Namespace,
    episodes: list[int],
    *,
    jobs: int | None,
) -> dict[int, dict[str, np.ndarray]]:
    """多线程预求解没有完整回放缓存的回合，返回按源回合编号索引的轨迹。"""
    from rich.console import Console
    from rich.progress import BarColumn, Progress, TextColumn

    from handumi.dataset.parallel import resolve_jobs
    from handumi.scripts.replay.endpoint_crop import (
        MAX_ENDPOINT_CANDIDATES,
        EndpointWorkers,
    )

    cached_rollouts: dict[int, dict[str, np.ndarray]] = {}
    presolve_failures: dict[int, str] = {}
    missing: list[int] = []

    use_default_probe = (
        _cached_solve_for is _DEFAULT_CACHED_SOLVE_FOR
        and not getattr(args, "no_solve_cache", False)
        and not getattr(args, "refresh_cache", False)
    )
    if use_default_probe:
        probe_workers = resolve_jobs(jobs, len(episodes), min_episodes_per_job=1)
        if probe_workers > 1:
            with _thread_local_stdout_proxy(), ThreadPoolExecutor(max_workers=probe_workers) as pool:
                probe_results = list(pool.map(lambda ep: (ep, _probe_cached_solve(args, ep)), episodes))
        else:
            probe_results = [(ep, _probe_cached_solve(args, ep)) for ep in episodes]
        for episode, (status, payload) in probe_results:
            if status == "hit":
                assert isinstance(payload, dict)
                cached_rollouts[episode] = payload
            elif status == "failed":
                presolve_failures[episode] = str(payload)
            else:
                missing.append(episode)
    else:
        for episode in episodes:
            cached = _cached_solve_for(args, episode)
            if cached is not None:
                cached_rollouts[episode] = cached
            else:
                missing.append(episode)

    try:
        args._cached_rollouts = cached_rollouts
        args._presolve_failures = presolve_failures
    except Exception:
        pass
    workers = resolve_jobs(jobs, len(missing), min_episodes_per_job=1)
    budget = workers
    if getattr(args, "embodiment", None) == "rm75b" and not getattr(args, "debug", False):
        budget = resolve_jobs(jobs, MAX_ENDPOINT_CANDIDATES * len(missing), min_episodes_per_job=1)
    if not missing:
        print(f"[转换] 预求解已完成 {len(episodes)}/{len(episodes)} 个回合，无需启动求解线程。")
        return {}
    if budget <= 1:
        print(f"[转换] 将逐个求解 {len(missing)} 个未缓存回合。")
        return {}

    cached_count = len(episodes) - len(missing)
    print(f"[转换] 使用 {workers} 个线程预求解，总并发上限 {budget}，待求解 {len(missing)} 个回合，缓存已处理 {cached_count} 个。")
    progress = Progress(
        TextColumn("预求解"), BarColumn(),
        TextColumn("已完成 {task.completed:.0f}/{task.total:.0f} 个回合"),
        console=Console(file=sys.stderr), redirect_stdout=False, redirect_stderr=False,
    )
    with (
        progress, _thread_local_stdout_proxy(),
        ThreadPoolExecutor(max_workers=budget) as helpers,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        task = progress.add_task("预求解", total=len(episodes), completed=cached_count)
        endpoints = EndpointWorkers(helpers, budget)
        worker_args = argparse.Namespace(**vars(args))
        worker_args._endpoint_workers = endpoints
        state = _presolve_worker_state(args=worker_args)

        def run_episode(episode: int) -> dict[str, object]:
            """回合和推测执行的候选共用并发配额。"""
            with endpoints.slots:
                return _presolve_one(episode, state)

        futures = [pool.submit(run_episode, episode) for episode in missing]
        for _ in as_completed(futures):
            progress.advance(task)
            progress.refresh()

    solved: dict[int, dict[str, np.ndarray]] = {}
    for future in futures:
        item = future.result()
        ep = int(item["episode"])
        if "rollout" in item:
            solved[ep] = item["rollout"]
        elif item.get("is_system_exit") and not item.get("initial_fidelity_failure"):
            presolve_failures[ep] = str(item["error"])
    try:
        args._presolve_failures = presolve_failures
    except Exception:
        pass
    return solved


def _replay_args_for_episode(
    args: argparse.Namespace, source_episode_index: int
) -> argparse.Namespace:
    """为单段和并行求解构造相同的回放参数和 IK 精度策略。"""
    from handumi.scripts.replay.replay_in_sim import (
        build_parser as build_replay_parser,
    )

    replay_args = build_replay_parser().parse_args([str(args.root)])
    replay_args.repo_id = args.repo_id
    replay_args.dataset_root = args.root
    replay_args.revision = args.revision
    replay_args.episode = source_episode_index
    replay_args.robot = args.embodiment
    replay_args.source = args.source
    replay_args.retarget_mode = args.retarget_mode
    replay_args.base_placement = args.base_placement
    replay_args.start_reference = args.start_reference
    replay_args.approach_seconds = args.approach_seconds
    replay_args.compose_source = args.compose_source
    replay_args.translation_scale = args.translation_scale
    replay_args.controller_device = args.controller_device
    replay_args.controller_tcp_calibration = args.controller_tcp_calibration
    replay_args.raw_controller_debug = args.raw_controller_debug
    replay_args.deployment_calibration = args.deployment_calibration
    replay_args.deployment_profile = args.deployment_profile
    replay_args.rig_config = args.rig_config
    replay_args.deployment_selection = getattr(args, "deployment_selection", None)
    replay_args.robot_tcp_calibration = getattr(args, "robot_tcp_calibration", None)
    replay_args.absolute_orientation = args.absolute_orientation
    replay_args.initial_solve_iterations = args.initial_solve_iterations
    replay_args.initial_position_tolerance_m = args.initial_position_tolerance_m
    replay_args.gripper_max_width_m = args.gripper_max_width_m
    replay_args.max_ik_position_error_m = args.max_ik_position_error_m
    replay_args.max_ik_rotation_error_deg = args.max_ik_rotation_error_deg
    replay_args.table_clearance_warning_m = args.table_clearance_warning_m
    replay_args.strict_ik = not getattr(args, "debug", False)
    replay_args.report_ik_fidelity_warning = replay_args.strict_ik
    if (
        replay_args.strict_ik
        and args.embodiment == "rm75b"
        and args.retarget_mode == "absolute-tcp"
        and args.base_placement == "fixed"
        and args.start_reference == "absolute"
        and args.approach_seconds == 0.0
    ):
        replay_args._recover_initial_pose = True
        replay_args._recover_contiguous_trajectory = True
        replay_args._crop_failed_ik_endpoints = True
        replay_args._gripper_motion_epsilon_m = GRIPPER_MOTION_EPSILON_M
        replay_args._endpoint_workers = getattr(args, "_endpoint_workers", None)
    replay_args.cache_dir = getattr(args, "cache_dir", None)
    replay_args.no_cache = args.no_solve_cache
    replay_args.refresh_cache = getattr(args, "refresh_cache", False)
    shared_runtime = getattr(args, "_runtime", None)
    if shared_runtime is not None:
        replay_args._episode_runtime = shared_runtime
    shared_checker = getattr(args, "_collision_checker", None)
    if shared_checker is not None:
        replay_args._episode_collision_checker = shared_checker.clone()
    return replay_args


def _debug_initial_fidelity_failure(args: argparse.Namespace, exc: SystemExit) -> bool:
    """识别可在调试模式下继续求解的首帧精度错误。"""
    return getattr(args, "debug", False) and str(exc).startswith(ik_debug.INITIAL_FIDELITY_FAILURE)


def _prepare_conversion_rollout(
    args: argparse.Namespace, replay_args: argparse.Namespace, *, initial_failed: bool = False,
) -> dict[str, np.ndarray]:
    """首帧准备超差时在本次调用内续算，并隔离共享缓存。"""
    from handumi.scripts.replay.replay_prepare import prepare_episode

    if not initial_failed:
        try:
            return prepare_episode(replay_args)
        except SystemExit as exc:
            if not _debug_initial_fidelity_failure(args, exc):
                raise
    debug_args = argparse.Namespace(**vars(replay_args))
    debug_args.no_cache = True
    debug_args.allow_initial_tcp_error = True
    return prepare_episode(debug_args)


def _solve_with_replay_pipeline(
    *,
    args: argparse.Namespace,
    source_episode_index: int,
) -> dict[str, np.ndarray]:
    """优先复用内存预求解或完整缓存轨迹，缺失时求解并验收。"""
    from handumi.scripts.replay.replay_prepare import load_prepared_episode

    presolved = getattr(args, "presolved", {}).get(source_episode_index)
    if presolved is not None:
        _require_absolute_tcp_fidelity(args, presolved)
        return presolved
    cached_mem = getattr(args, "_cached_rollouts", {}).get(source_episode_index)
    if cached_mem is not None:
        _require_absolute_tcp_fidelity(args, cached_mem)
        print(f"[转换] 回合 {source_episode_index} 复用完整回放缓存。")
        return cached_mem
    presolve_failure = getattr(args, "_presolve_failures", {}).get(source_episode_index)
    if presolve_failure is not None:
        raise SystemExit(presolve_failure)

    replay_args = _replay_args_for_episode(args, source_episode_index)
    initial_failed = False
    if not args.no_solve_cache and not getattr(args, "refresh_cache", False):
        try:
            complete = load_prepared_episode(replay_args)
        except SystemExit as exc:
            if not _debug_initial_fidelity_failure(args, exc):
                raise
            initial_failed = True
        else:
            if complete is not None:
                _require_absolute_tcp_fidelity(args, complete)
                print(f"[转换] 回合 {source_episode_index} 复用完整回放缓存。")
                return complete
    return _prepare_conversion_rollout(args, replay_args, initial_failed=initial_failed)


def _require_absolute_tcp_fidelity(args: argparse.Namespace, rollout: dict[str, np.ndarray]) -> None:
    """复核完整轨迹，调试模式仅放宽 TCP 误差门槛。"""
    frames, pos, rot = ik_debug.fidelity_errors(rollout)
    if getattr(args, "debug", False):
        return
    bad = np.flatnonzero((pos > args.max_ik_position_error_m) | (rot > args.max_ik_rotation_error_deg))
    if len(bad):
        failures = ", ".join(f"{int(frames[i])}: {pos[i] * 1000:.2f}mm/{rot[i]:.2f}deg" for i in bad)
        raise SystemExit("IK fidelity threshold exceeded; frames (position/rotation): " + failures)


def _canonical_command_states_from_rollout(
    rollout: dict[str, np.ndarray],
    *,
    runtime,
) -> np.ndarray:
    """Return YAML-derived arm joints plus one logical gripper width per side."""
    qpos = np.asarray(rollout["qpos"], dtype=np.float32)
    openings = rollout.get("gripper_normalized")
    return canonicalize_joint_trajectory(
        qpos,
        runtime=runtime,
        gripper_normalized=None
        if openings is None
        else np.asarray(openings, dtype=np.float32),
    )


def _output_joint_names(
    args: argparse.Namespace,
    runtime,
) -> list[str]:
    del args
    return canonical_joint_layout(runtime).names


def _validated_source_range(
    rollout: dict[str, np.ndarray],
    *,
    frame_count: int,
    source_frame_count: int,
    source_episode_index: int,
) -> tuple[int | None, dict[str, Any]]:
    """验证连续的零基源帧闭区间，返回图像偏移和统一的裁剪报告字段。"""
    range_error = f"Replay solver returned an invalid contiguous source frame range for episode {source_episode_index}."
    frames = np.asarray(rollout.get("frame_indices"))
    if frame_count < 2 or frames.shape != (frame_count,) or not np.issubdtype(frames.dtype, np.integer):
        raise RuntimeError(range_error)

    first = int(frames[0])
    last = first + frame_count - 1
    if first < 0 or last >= source_frame_count or not np.array_equal(frames, np.arange(first, last + 1)):
        raise RuntimeError(range_error)

    endpoint_crop = rollout.get("endpoint_crop_json")
    is_cropped = frame_count != source_frame_count
    if endpoint_crop is None:
        if is_cropped:
            raise RuntimeError(range_error)
        return None, {}

    metadata_error = f"Replay solver returned inconsistent endpoint crop metadata for episode {source_episode_index}."
    try:
        metadata = json.loads(np.asarray(endpoint_crop).item())
    except (TypeError, ValueError) as exc:
        raise RuntimeError(metadata_error) from exc
    if not isinstance(metadata, dict):
        raise TypeError(metadata_error)

    declared_ranges = [
        (metadata.get(start_key), metadata.get(end_key))
        for start_key, end_key in (
            ("source_start_frame_index", "source_end_frame_index"),
            ("source_frame_start", "source_frame_end"),
        )
        if start_key in metadata or end_key in metadata
    ]
    if not declared_ranges or any(
        type(start) is not int or type(end) is not int or (start, end) != (first, last)
        for start, end in declared_ranges
    ):
        raise RuntimeError(metadata_error)
    metadata.update(source_start_frame_index=first, source_end_frame_index=last)
    return first if is_cropped else None, metadata


def process_episode(
    *,
    args: argparse.Namespace,
    states: np.ndarray,
    episode_index: int,
    source_episode_index: int,
    task: str,
) -> EpisodeResult:
    """求解回合，并按保留的连续源帧配对图像、关节状态和下一帧动作。"""
    from handumi.dataset import EpisodeResult

    if len(states) < 2:
        raise ValueError(
            f"Episode {source_episode_index} has fewer than 2 frames; "
            "cannot construct (state, action) pairs."
        )

    try:
        rollout = _solve_with_replay_pipeline(
            args=args,
            source_episode_index=source_episode_index,
        )
        if args.embodiment == "rm75b" and args.retarget_mode == "absolute-tcp" and not getattr(args, "debug", False):
            smooth_kwargs: dict[str, Any] = {}
            shared_runtime = getattr(args, "_runtime", None)
            if shared_runtime is not None:
                smooth_kwargs["runtime"] = shared_runtime
                shared_checker = getattr(args, "_collision_checker", None)
                if shared_checker is not None:
                    smooth_kwargs["checker"] = shared_checker.clone()
            rollout = smooth_rm75b_rollout(
                rollout,
                max_position_m=args.max_ik_position_error_m,
                max_rotation_deg=args.max_ik_rotation_error_deg,
                **smooth_kwargs,
            )
            rejected = rollout["joint_smoothing_rejected_frames"].tolist()
            if rejected:
                print(f"[转换] 回合 {source_episode_index} 在帧 {rejected} 附近保留原关节解。")
        debug_data = (
            ik_debug.diagnostics(
                rollout,
                max_position_m=args.max_ik_position_error_m,
                max_rotation_deg=args.max_ik_rotation_error_deg,
            )
            if getattr(args, "debug", False) else None
        )
    except SystemExit as exc:
        raise RuntimeError(str(exc)) from exc
    qpos = np.asarray(rollout["qpos"], dtype=np.float32)
    source_start, crop_metadata = _validated_source_range(
        rollout,
        frame_count=len(qpos),
        source_frame_count=len(states),
        source_episode_index=source_episode_index,
    )
    runtime = getattr(args, "_runtime", None) or load_embodiment(args.embodiment)
    joint_array = _canonical_command_states_from_rollout(rollout, runtime=runtime)
    initial_pose_recovery = rollout.get("initial_pose_recovery_json")
    args.ik_reports.append(
        {
            **crop_metadata,
            "source_episode_index": source_episode_index,
            "qpos_sha256": hashlib.sha256(qpos.tobytes()).hexdigest(),
            "output_state_sha256": hashlib.sha256(
                joint_array.tobytes()
            ).hexdigest(),
            "frames": len(qpos),
            "retarget_mode": str(rollout["retarget_mode"][0]),
            "base_placement": {
                "policy": str(rollout["base_placement_policy"][0]),
                "scope": str(rollout["base_placement_scope"][0]),
                "verified": bool(rollout["base_placement_verified"][0]),
                "table_from_robot_pose7": rollout["table_from_robot_pose7"][0].tolist(),
                "robot_from_table_pose7": rollout["robot_from_table_pose7"][0].tolist(),
                "diagnostics": json.loads(str(rollout["base_placement_diagnostics_json"][0]) or "{}"),
            },
            "max_position_error_m": float(
                max(
                    np.max(rollout["left_pos_error_m"]),
                    np.max(rollout["right_pos_error_m"]),
                )
            ),
            "max_rotation_error_deg": float(
                max(
                    np.max(rollout["left_rot_error_deg"]),
                    np.max(rollout["right_rot_error_deg"]),
                )
            ),
            "initial_solve_iterations": int(
                rollout["initial_solve_iterations"][0]
            ),
            "gripper_source": str(rollout["gripper_source"][0]),
            **(
                {"initial_pose_recovery": json.loads(initial_pose_recovery.item())}
                if initial_pose_recovery is not None else {}
            ),
            **{
                key: rollout[key].tolist()
                for key in ("joint_smoothing_accepted_frames", "joint_smoothing_rejected_frames")
                if key in rollout
            },
        }
    )
    states = joint_array[:-1]               # t = 0 … T-2
    actions = joint_array[1:]               # t = 1 … T-1

    result = EpisodeResult(
        episode_index=episode_index,
        states=states,
        actions=actions,
        task=task,
        source_episode_index=source_episode_index,
        source_start_frame_index=source_start,
        calibration_id=0,
        source_kind=0,
        gripper_normalized=np.asarray(rollout["gripper_normalized"][:-1], dtype=np.float32) if getattr(args, "umi_v2", False) else None,
        action_gripper_normalized=np.asarray(rollout["gripper_normalized"][1:], dtype=np.float32) if getattr(args, "umi_v2", False) else None,
    )
    if debug_data is not None:
        args.debug_diagnostics[episode_index] = debug_data
        report = args.ik_reports[-1]
        failures = debug_data["source_frame_indices"][ik_debug.failed_frames(debug_data)]
        report["failed_frames"] = len(failures)
        report["initial_fidelity_exceeded"] = bool(debug_data["initial_fidelity_exceeded"].item())
        first = f"，首个超差源帧为 {failures[0]}" if len(failures) else ""
        print(
            f"  调试：{len(failures)}/{len(qpos)} 帧 TCP 超差{first}，"
            f"最大位置误差 {report['max_position_error_m'] * 1000:.2f} mm，"
            f"最大朝向误差 {report['max_rotation_error_deg']:.2f}°"
        )
        if report["initial_fidelity_exceeded"]:
            print(
                "  调试：首帧 TCP 超差，"
                f"位置误差 {debug_data['initial_max_position_error_m'].item() * 1000:.2f} mm，"
                f"朝向误差 {debug_data['initial_max_rotation_error_deg'].item():.2f}°"
            )
    return result


# ---------------------------------------------------------------------------
# Hub upload
# ---------------------------------------------------------------------------


def push_to_hub(
    output_root: Path,
    repo_id: str,
    *,
    token: str | None = None,
) -> None:
    """Push the dataset directory to the HuggingFace Hub."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --push-to-hub.  "
            "Install it with: pip install huggingface_hub"
        ) from exc

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(output_root),
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"数据集已上传至 https://huggingface.co/datasets/{repo_id}")


_DEFAULT_DATASET_CARD_TEMPLATE = """---
# For reference on dataset card metadata, see the spec: https://github.com/huggingface/hub-docs/blob/main/datasetcard.md?plain=1
# Doc / guide: https://huggingface.co/docs/hub/datasets-cards
# prettier-ignore
{{card_data}}
---

This dataset was created using [LeRobot](https://github.com/huggingface/lerobot).

{% if repo_id is defined and repo_id %}
<a class="flex" href="https://huggingface.co/spaces/lerobot/visualize_dataset?path={{ repo_id }}">
<img class="block dark:hidden" src="https://huggingface.co/datasets/huggingface/badges/resolve/main/visualize-this-dataset-xl.svg"/>
<img class="hidden dark:block" src="https://huggingface.co/datasets/huggingface/badges/resolve/main/visualize-this-dataset-xl-dark.svg"/>
</a>
{% endif %}

## Dataset Description

{{ dataset_description | default("", true) }}

- **Homepage:** {{ url | default("[More Information Needed]", true)}}
- **Paper:** {{ paper | default("[More Information Needed]", true)}}
- **License:** {{ license | default("[More Information Needed]", true)}}

## Dataset Structure

{{ dataset_structure | default("[More Information Needed]", true)}}

## Citation

**BibTeX:**

```bibtex
{{ citation_bibtex | default("[More Information Needed]", true)}}
```
"""


def _load_lerobot_card_template() -> str:
    """读取 LeRobot 数据卡片模板而不触发重量级顶层包导入。"""
    spec = importlib.util.find_spec("lerobot")
    if spec is not None and spec.submodule_search_locations:
        for base in spec.submodule_search_locations:
            template = Path(base) / "datasets" / "card_template.md"
            if template.is_file():
                return template.read_text(encoding="utf-8")
    return _DEFAULT_DATASET_CARD_TEMPLATE


def _write_converted_dataset_readme(
    output_root: Path,
    *,
    repo_id: str,
    source_repo_id: str,
    embodiment: str,
) -> None:
    """Write a Hub card that identifies the joint-level derivation."""
    from huggingface_hub import DatasetCard, DatasetCardData

    info = json.loads((output_root / "meta" / "info.json").read_text())
    handumi_info = info.get("handumi", {})
    layout = str(handumi_info.get("state_layout", "full_sim_qpos"))
    if layout in {
        "bipiper_6dof_plus_gripper_width_m_per_side",
        "yaml_arm_joints_plus_logical_gripper_width_m",
    }:
        representation = (
            "Each side stores YAML-declared arm joints in radians and, when "
            "present, one physical gripper opening in meters."
        )
    elif isinstance(handumi_info.get("export"), dict):
        export = handumi_info["export"]
        representation = (
            f"The state is the LeRobot {export.get('robot_type')} follower vector "
            f"({', '.join(export.get('names', [])[:3])}, ...) in that plugin's own "
            "units, so it trains and deploys through its stack unchanged."
        )
    else:
        representation = "The state uses the selected embodiment joint layout."
    debug_note = (
        "Simulation debug data may contain TCP tracking errors. "
        if handumi_info.get(ik_debug.METADATA_KEY) is True else ""
    )
    dataset_structure = (
        "[meta/info.json](meta/info.json):\n"
        f"```json\n{json.dumps(info, indent=4)}\n```\n"
    )
    card_data = DatasetCardData(
        license="other",
        tags=["LeRobot", "HandUMI", embodiment, "joint-level"],
        task_categories=["robotics"],
        configs=[
            {
                "config_name": "default",
                "data_files": "data/*/*.parquet",
            }
        ],
    )
    card = DatasetCard.from_template(
        card_data=card_data,
        template_str=_load_lerobot_card_template(),
        license="other",
        repo_id=repo_id,
        dataset_description=(
            f"{debug_note}Joint-level {embodiment} dataset derived from "
            f"{source_repo_id}. {representation} observation.state[t] contains "
            "the command at t and action[t] contains the command at t+1."
        ),
        dataset_structure=dataset_structure,
        url="https://github.com/murobotics-ai/handumi-sw",
    )
    card.save(output_root / "README.md")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


@_quiet_jaxls_info()
def main() -> None:
    """校验本机标定，逐段转换合格数据并保存成功及失败报告。"""
    raw_argv = list(sys.argv[1:])
    show_advanced = "--help-advanced" in raw_argv
    raw_argv = [value for value in raw_argv if value != "--help-advanced"]
    parser = build_parser(show_advanced=show_advanced)
    if show_advanced:
        parser.print_help()
        return
    args = parser.parse_args(raw_argv)
    args.ik_reports = []
    args.debug_diagnostics = {}

    from handumi.dataset.selection import resolve_dataset_selection

    try:
        selection = resolve_dataset_selection(
            args.dataset,
            revision=args.revision,
        )
    except ValueError as exc:
        parser.error(str(exc))
    args.repo_id = selection.repo_id
    args.root = selection.root
    args.robot = args.embodiment
    _resolve_cli_profile(parser, args)

    # ------------------------------------------------------------------
    # Resolve paths and names
    # ------------------------------------------------------------------
    source_repo_id = args.repo_id
    source_root = selection.root
    output_repo_id, output_root = _resolve_conversion_output(
        args.output,
        source_repo_id=source_repo_id,
        embodiment=args.embodiment,
        debug=args.debug,
    )
    if args.debug and (output_root.exists() or output_root.is_symlink()):
        parser.error(f"Debug output already exists: {output_root}")
    from handumi.dataset import ensure_metadata

    source_info = ensure_metadata(
        repo_id=source_repo_id,
        root=source_root,
        revision=args.revision,
    )
    try:
        source_tcp, args.robot_tcp_selection = check_local_tcp_input(args, source_info)
        args.controller_tcp_selection = _resolve_conversion_tcp_calibration(args, source_info, source_tcp)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    args.umi_v2 = source_info.get("handumi", {}).get("capture_schema") == "synchronized_sources_v2"

    robot_cfg = load_robot_config(args.embodiment)
    layout_summary = {
        "normalized": "关节角（弧度）和归一化夹爪开度 [0, 1]",
        "width_m": "关节角（弧度）和夹爪开度（米）",
        "none": "关节角（弧度）",
    }.get(robot_cfg.canonical_gripper_column, "关节角（弧度）和夹爪开度（米）")
    print(
        "转换计划\n"
        f"  源数据：{source_root}（{source_repo_id}）\n"
        f"  输出目录：{output_root}（{output_repo_id}）\n"
        f"  机器人型号：{args.embodiment}\n"
        f"  重定向模式：{args.retarget_mode}（起始参考 {args.start_reference}）\n"
        f"  基座放置方式：{args.base_placement}\n"
        f"  基座标定文件：{args.deployment_selection.path}\n"
        f"  回合范围：{args.episodes or '全部'}\n"
        f"  输出格式：{layout_summary}",
    )
    if args.debug:
        print("  调试：保留 TCP 超差结果供仿真查看。")
    if args.dry_run:
        return

    print(f"控制器到 TCP 标定来源：{args.controller_tcp_selection.source}")
    total_source_episodes = int(source_info.get("total_episodes", 0))

    if total_source_episodes <= 0:
        parser.error(
            f"Could not determine total_episodes from "
            f"{source_root / 'meta' / 'info.json'}. "
            "Check DATASET and --revision."
        )

    try:
        episode_indices = _parse_episode_list(args.episodes, total_source_episodes)
    except ValueError as exc:
        parser.error(str(exc))

    print(
        f"源数据共 {total_source_episodes} 个回合，本次处理 {len(episode_indices)} 个："
        f"{episode_indices[:5]}{'…' if len(episode_indices) > 5 else ''}"
    )

    # ------------------------------------------------------------------
    # Load task descriptions for each episode
    # ------------------------------------------------------------------
    source_task_map = _load_source_tasks(source_root)
    default_task = args.task or "task"

    def get_task(ep_idx: int) -> str:
        if args.task:
            return args.task
        return source_task_map.get(ep_idx, default_task)

    # ------------------------------------------------------------------
    # Process each episode
    # ------------------------------------------------------------------
    from handumi.dataset import load_raw_episode
    from handumi.dataset.quality import EpisodeQualityConfig, validate_episode

    results = []
    episode_reports: list[dict[str, Any]] = []
    quality_reports = []
    quality_config = None
    if not args.skip_quality_filter:
        try:
            quality_config = EpisodeQualityConfig.from_yaml(args.quality_config)
        except (OSError, ValueError) as exc:
            parser.error(f"Could not load quality config: {exc}")
    from handumi.cache import configure_jax_runtime

    configure_jax_runtime(force_cpu=True, single_thread_ops=True)
    _shared_conversion_runtime(args)
    args.presolved = presolve_episodes(args, list(episode_indices), jobs=args.jobs)

    for position, src_idx in enumerate(episode_indices, start=1):
        print(f"\n处理回合 {position}/{len(episode_indices)}（源回合 {src_idx}）")
        try:
            raw_episode = load_raw_episode(
                repo_id=source_repo_id,
                root=source_root,
                episode=src_idx,
                source=args.source,
                revision=args.revision,
                download_videos=True,
            )
        except Exception as exc:
            episode_reports.append({
                "source_episode_index": src_idx, "status": "failed",
                "stage": "load", "reason": str(exc) or type(exc).__name__,
            })
            print(f"  已跳过，读取失败：{exc}", file=sys.stderr)
            continue

        raw_states = raw_episode.states
        if quality_config is not None:
            report = validate_episode(
                raw_states,
                fps=raw_episode.fps,
                signals=raw_episode.signals,
                episode_index=src_idx,
                config=quality_config,
            )
            quality_reports.append(report)
            if not report.accepted:
                reasons = ", ".join(
                    finding.code
                    for finding in report.findings
                    if finding.severity == "reject"
                )

                episode_reports.append({
                    "source_episode_index": src_idx, "status": "failed",
                    "stage": "quality", "reason": f"Recording quality rejected: {reasons}",
                    "quality": report.to_dict(),
                })
                print(f"  已跳过，录制质量未通过：{reasons}", file=sys.stderr)
                continue

        task = get_task(src_idx)
        try:
            result = process_episode(
                args=args,
                states=raw_states,
                episode_index=len(results),
                source_episode_index=src_idx,
                task=task,
            )
        except Exception as exc:
            episode_reports.append({
                "source_episode_index": src_idx, "status": "failed",
                "stage": "conversion", "reason": str(exc) or type(exc).__name__,
            })
            print(f"  已跳过，IK 转换失败：{exc}", file=sys.stderr)
            continue

        episode_reports.append({
            "source_episode_index": src_idx, "status": "success",
            "output_episode_index": len(results),
        })
        if getattr(result, "source_start_frame_index", None) is not None:
            start = result.source_start_frame_index
            episode_reports[-1].update(
                source_start_frame_index=start,
                source_end_frame_index=start + len(result.states),
                source_retained_frame_count=len(result.states) + 1,
            )
        results.append(result)
        print(
            f"  IK 求解通过：{len(result.states)} 帧，任务 {result.task!r}"
        )

    from handumi.scripts.conversion_report import print_report, write_report

    with _conversion_destination(output_root, debug=args.debug) as destination:
        if results:
            written = _write_conversion(
                destination, output_repo_id, args=args, source_info=source_info,
                results=results, quality_config=quality_config, quality_reports=quality_reports,
            )
            for item in episode_reports:
                if item["status"] != "success":
                    continue
                requested_index = item["output_episode_index"]
                error = written.image_errors.get(requested_index)
                if error is None:
                    item["output_episode_index"] = written.output_episode_indices[requested_index]
                else:
                    item.pop("output_episode_index")
                    item.update(status="failed", stage="load", reason=error)
        try:
            report = write_report(
                destination, source=args.repo_id, robot=args.embodiment,
                output=output_root, episodes=episode_reports,
            )
        except OSError as exc:
            raise SystemExit(f"Could not write conversion report: {exc}") from exc
    print_report(report, output_root / "meta" / "conversion_report.json")
    if report["summary"]["succeeded"] == 0:
        raise SystemExit(1)
    print(f"已将 {output_repo_id} 写入 {output_root}")

    if args.push_to_hub:
        push_to_hub(output_root, output_repo_id, token=args.hub_token)


def _write_conversion(
    output_root: Path,
    output_repo_id: str,
    *,
    args: argparse.Namespace,
    source_info: dict[str, Any],
    results: list[EpisodeResult],
    quality_config: EpisodeQualityConfig | None,
    quality_reports: list[EpisodeQualityReport],
) -> DatasetWriteResult:
    """写入成功回合及其标定与诊断，返回实际编号和 JPEG 读取失败原因。"""
    from handumi.dataset import write_dataset

    runtime = getattr(args, "_runtime", None) or load_embodiment(args.embodiment)
    robot_type = runtime.config.kind
    joint_names = _output_joint_names(args, runtime)

    def metadata_for_written_episodes(written: DatasetWriteResult) -> dict[str, Any]:
        """根据实际写入的回合生成关节布局、标定和求解结果元数据。"""
        written_sources = {
            ep.source_episode_index for ep in results
            if ep.episode_index in written.output_episode_indices
        }
        ik_reports = [
            report for report in args.ik_reports if report["source_episode_index"] in written_sources
        ]
        return {
            # The capture's target_robot is the HandUMI tool used to record;
            # a converted dataset must name the embodiment it was solved for.
            "target_robot": robot_config_metadata(args.embodiment),
            "capture_target_robot": _capture_target_robot(source_info),
            "conversion_source": args.source,
            "retarget_mode": args.retarget_mode,
            "start_reference": args.start_reference,
            "gripper_max_width_override_m": args.gripper_max_width_m,
            "base_placement": getattr(args, "base_placement", "auto"),
            "compose_source": args.compose_source,
            "translation_scale": float(args.translation_scale),
            "replay_qpos_parity": False,
            "replay_arm_qpos_parity": not any(
                report.get("joint_smoothing_accepted_frames") for report in ik_reports
            ),
            **(
                {"joint_smoothing": JOINT_SMOOTHING_VERSION}
                if any("joint_smoothing_accepted_frames" in report for report in ik_reports)
                else {}
            ),
            "state_layout": canonical_state_layout_name(runtime),
            "gripper_representation": (
                {
                    "type": "normalized_opening",
                    "unit": "normalized_0_1",
                    "range": [0.0, 1.0],
                    "source": "recorded normalized opening",
                }
                if canonical_gripper_mode(runtime) == "normalized"
                else {
                    "type": "opening_width",
                    "unit": "m",
                    "max_width_m": float(runtime.config.gripper_max_width_m),
                    "source": (
                        "recorded HandUMI width in meters"
                        if runtime.config.replay_gripper_mode == "physical-width"
                        else "recorded Feetech normalized"
                    ),
                }
            ),
            "deployment_calibration": _deployment_calibration_metadata(args),
            "robot_tcp_calibration": (args.robot_tcp_selection.metadata()
                                      if getattr(args, "robot_tcp_selection", None) is not None else None),
            "absolute_orientation": args.absolute_orientation,
            "initial_solve_iterations": int(args.initial_solve_iterations),
            "initial_position_tolerance_m": float(
                args.initial_position_tolerance_m
            ),
            "max_ik_position_error_m": float(args.max_ik_position_error_m),
            "max_ik_rotation_error_deg": float(args.max_ik_rotation_error_deg),
            "ik_fidelity": ik_reports,
            **({ik_debug.METADATA_KEY: True} if args.debug else {}),
            "controller_device": args.controller_device,
            "raw_controller_debug": False,
            "controller_tcp_calibration": args.controller_tcp_selection.metadata,
            "controller_tcp_calibration_override": (
                args.controller_tcp_selection.metadata.get("source_path")
                if args.controller_tcp_calibration is not None else None
            ),
            "quality_filter_enabled": not args.skip_quality_filter,
            "quality_source_accepted": sum(
                report.accepted for report in quality_reports
            ),
            "quality_source_rejected": sum(
                not report.accepted for report in quality_reports
            ),
            "converted_source_episodes": len(written.output_episode_indices),
        }

    written = write_dataset(
        output_root=output_root,
        source_root=args.root,
        source_info=source_info,
        episodes=results,
        robot_type=robot_type,
        joint_names=joint_names,
        fps=int(source_info.get("fps", 30)),
        handumi_metadata=metadata_for_written_episodes,
        skip_invalid_jpegs=True,
        image_jobs=min(getattr(args, "jobs", None) or 1, 4),
    )
    if not written.output_episode_indices:
        return written

    for requested_index, output_index in written.output_episode_indices.items():
        data = args.debug_diagnostics.get(requested_index)
        if data is not None:
            ik_debug.write_diagnostics(output_root, output_index, data)
    _write_calibration_catalog(output_root, args)
    if quality_config is not None:
        from handumi.dataset.quality import write_quality_report

        write_quality_report(
            output_root / "meta" / "source_quality.json",
            quality_reports,
            config=quality_config,
            dataset=args.repo_id,
        )

    _write_converted_dataset_readme(
        output_root,
        repo_id=output_repo_id,
        source_repo_id=args.repo_id,
        embodiment=args.embodiment,
    )
    return written


if __name__ == "__main__":
    main()
