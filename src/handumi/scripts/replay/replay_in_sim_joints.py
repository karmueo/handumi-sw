#!/usr/bin/env python3
"""Replay a converted joint-level HandUMI dataset in simulation.

``handumi replay`` starts from the robot-agnostic capture and solves IK to
reach each frame. This command starts from a dataset a previous conversion
already solved, so no IK runs at all. The viewer renders the stored arm
joints, and forward kinematics reports where those joints put the TCPs.
The RM75B viewer approximates the physical gripper's opening in millimeters.

That makes it the natural way to inspect what a policy will actually be
trained on, and ``--verify`` closes the loop: it proves the stored joints are
byte-identical to what conversion wrote, then re-solves the same capture
through the TCP replay pipeline and compares the two motions in task space.
The second half is deliberately not a bit-exact check -- the IK solver is not
reproducible run to run -- which is exactly why conversion reuses replay's
trajectory instead of solving again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Any

import numpy as np

from handumi.calibration.deployment import (
    DeploymentCalibration,
    load_deployment_calibration,
)
from handumi.config import DEFAULT_RIG_CONFIG
from handumi.dataset import DatasetRef, handumi_metadata, open_dataset
from handumi.dataset.canonical import (
    canonical_joint_layout,
    expand_canonical_trajectory,
    is_canonical_state_layout,
    resolve_canonical_layout,
)
from handumi.dataset.external_layouts import (
    EXTERNAL_LAYOUTS,
    ExternalJointLayout,
    detect_external_layout,
    external_layout_for_name,
    to_canonical,
)
from handumi.dataset.paths import repo_path
from handumi.dataset.selection import resolve_dataset_selection
from handumi.robots.kinematics import pose_error_arrays
from handumi.robots.registry import EMBODIMENT_NAMES, RobotRuntime, load_embodiment
from handumi.robots.utils import mat_to_pose7, pose_inv, pose_mul
from handumi.scripts.replay import ik_debug
from handumi.scripts.replay.replay_in_sim import (
    _column_float32,
    _render_table,
    _render_task_scene,
    joint_approach_ramp,
)

DEFAULT_OUT_DIR = Path("outputs/replay_in_sim")
JOINT_DATASET_SUFFIX = "joints"
# STL 零位在夹爪坐标系 Z=210 mm 截面的净宽，单位为米。
RM75B_STL_OPEN_WIDTH_M = 0.0410961528
# 中间标定点来自 umi-demo 源 episode 5、3 的最小归一化开度。
RM75B_DISPLAY_OPENINGS = (0.0, 0.6496737599372864, 0.822725236415863, 1.0)
# 同一截面的显示净宽，单位为米。首项保留原闭合姿态。
RM75B_DISPLAY_WIDTHS_M = (RM75B_STL_OPEN_WIDTH_M - 2 * 0.018134, 0.044, 0.059, 0.082)


def build_parser(*, show_advanced: bool = False) -> argparse.ArgumentParser:
    def advanced(text: str) -> str:
        return text if show_advanced else argparse.SUPPRESS

    parser = argparse.ArgumentParser(
        description=(
            "Replay an already-retargeted joint-level HandUMI dataset. No IK "
            "runs; forward kinematics only reports the resulting TCP poses."
        )
    )
    parser.add_argument(
        "dataset",
        help="Local path or Hugging Face repo id of a converted joints dataset.",
    )
    parser.add_argument(
        "--help-advanced", action="store_true", help="Show expert options."
    )
    parser.add_argument(
        "--episode", type=int, default=0,
        help="Initial episode (default: 0); select other episodes in the viewer.",
    )
    parser.add_argument(
        "--robot",
        choices=EMBODIMENT_NAMES,
        default=None,
        help="Embodiment whose URDF renders the joints. Defaults to the "
        "target robot recorded in the dataset.",
    )
    parser.add_argument("--revision", default="main", help=advanced("Hub revision."))
    parser.add_argument(
        "--source",
        choices=("observation.state", "action"),
        default="observation.state",
        help=advanced(
            "Joint column to play. observation.state[t] is the command at t; "
            "action[t] is the command at t+1."
        ),
    )
    parser.add_argument(
        "--state-layout",
        choices=("auto", "handumi", *sorted(EXTERNAL_LAYOUTS)),
        default="auto",
        help=(
            "How the joint columns are encoded. 'handumi' is the canonical "
            "converted layout (radians + meters); an external layout name "
            "denormalizes that stack's vector first. 'auto' reads the dataset "
            "metadata."
        ),
    )
    parser.add_argument(
        "--use-degrees",
        action="store_true",
        help=(
            "With an explicit --state-layout: the dataset was recorded with the "
            "plugin's use_degrees option (arm joints in degrees)."
        ),
    )
    parser.add_argument(
        "--start-frame", type=int, default=0, help=advanced("First frame.")
    )
    parser.add_argument(
        "--max-frames", type=int, default=None, help=advanced("Maximum frames.")
    )
    parser.add_argument("--stride", type=int, default=1, help=advanced("Frame stride."))
    parser.add_argument(
        "--approach-seconds",
        type=float,
        default=1.0,
        help=advanced(
            "Render-only lead-in ramping the robot from home to the first "
            "recorded pose. 0 starts playback directly at the first frame."
        ),
    )
    parser.add_argument(
        "--rig-config",
        type=Path,
        default=DEFAULT_RIG_CONFIG,
        help=advanced("Machine-local rig YAML (unused unless a scene is drawn)."),
    )
    parser.add_argument(
        "--scene",
        default=None,
        help=(
            "Render assets/scenes/<name>/scene.xml in the table frame the "
            "dataset was converted with."
        ),
    )
    parser.add_argument(
        "--hide-trajectories",
        action="store_true",
        help="Hide the TCP paths and markers, showing only the robot and scene.",
    )
    parser.add_argument(
        "--clean-view",
        action="store_true",
        help=(
            "Hide the table grid, axes and placement labels in the Viser viewer "
            "for clean screenshots on a white background."
        ),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "Check the stored joints against the conversion hash and, when the "
            "source capture is available, re-solve the episode through the TCP "
            "replay pipeline and report the difference."
        ),
    )
    parser.add_argument(
        "--source-dataset",
        type=Path,
        default=None,
        help=(
            "Raw capture this dataset was converted from, used by --verify. "
            "Defaults to the sibling directory named without the "
            "'-<robot>-joints' suffix."
        ),
    )
    parser.add_argument(
        "--verify-position-tolerance-mm",
        type=float,
        default=1.0,
        help=advanced(
            "Maximum accepted TCP position difference against the re-solved "
            "replay. The IK solver is not bit-reproducible, so agreement is "
            "measured in task space rather than by comparing joint values."
        ),
    )
    parser.add_argument(
        "--verify-rotation-tolerance-deg",
        type=float,
        default=0.5,
        help=advanced(
            "Maximum accepted TCP orientation difference against the re-solved "
            "replay."
        ),
    )
    parser.add_argument(
        "--strict-verify",
        action="store_true",
        help="Exit non-zero when a --verify check fails.",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--port", type=int, default=8080, help=advanced("Viser port."))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and print the replay plan without loading the dataset.",
    )
    return parser


# ---------------------------------------------------------------------------
# Dataset access
# ---------------------------------------------------------------------------


def dataset_info(root: Path) -> dict[str, object]:
    """Read ``meta/info.json`` for a local dataset root."""
    path = Path(root) / "meta" / "info.json"
    if not path.is_file():
        raise SystemExit(f"Not a LeRobot dataset root: missing {path}.")
    return json.loads(path.read_text())


def resolve_state_layout(
    args: argparse.Namespace, info: dict[str, object]
) -> ExternalJointLayout | None:
    """Return the external layout to denormalize from, or None for canonical.

    Getting this wrong is silent: an external 14-column vector has the same
    shape as the canonical one, so without the check it would render with
    normalized units read as radians.
    """
    requested = str(args.state_layout)
    if requested == "handumi":
        if not is_canonical_state_layout(info):
            raise SystemExit(_not_canonical_message(info))
        return None
    if requested != "auto":
        layout = external_layout_for_name(requested)
        if args.use_degrees:
            try:
                layout = layout.with_use_degrees(True)
            except ValueError as exc:
                raise SystemExit(f"--use-degrees: {exc}") from exc
        return layout
    if is_canonical_state_layout(info):
        return None
    detected = detect_external_layout(info)
    if detected is not None:
        return detected
    raise SystemExit(_not_canonical_message(info))


def _not_canonical_message(info: dict[str, object]) -> str:
    meta = handumi_metadata(info)
    layout = str(meta.get("state_layout", ""))
    known = ", ".join(sorted(EXTERNAL_LAYOUTS))
    return (
        "This command replays a joint-level dataset, but handumi.state_layout is "
        f"{layout or 'absent'!r} and robot_type {info.get('robot_type')!r} matches "
        f"no known external layout ({known}). Convert the capture first "
        "(`handumi convert`), pass --state-layout explicitly, or use "
        "`handumi replay` for a robot-agnostic recording."
    )


def resolved_robot(args: argparse.Namespace, info: dict[str, object]) -> str:
    """Prefer the explicit flag, then the robot recorded by conversion."""
    if args.robot is not None:
        return str(args.robot)
    target = handumi_metadata(info).get("target_robot")
    if isinstance(target, dict) and target.get("name"):
        return str(target["name"])
    robot_type = info.get("robot_type")
    if isinstance(robot_type, str) and robot_type in EMBODIMENT_NAMES:
        return robot_type
    external = getattr(args, "external_layout", None) or detect_external_layout(info)
    if external is not None:
        return external.robot
    raise SystemExit(
        "Dataset records no target robot; pass --robot explicitly."
    )


def _normalized_openings(table, prefix: str) -> np.ndarray | None:
    """读取一组独立归一化开度列；列缺失时返回 None。"""
    keys = [f"{prefix}.gripper.{side}.normalized" for side in ("left", "right")]
    if not all(key in table.column_names for key in keys):
        return None
    openings = np.column_stack(
        [_column_float32(table, key).reshape(-1) for key in keys]
    )
    if not np.isfinite(openings).all() or np.any((openings < 0) | (openings > 1)):
        raise ValueError("转换数据开度无效")
    return openings


def _full_episode_openings(args: argparse.Namespace) -> np.ndarray | None:
    """按 observation 状态与最后一帧 action 重建完整开度序列。

    该重建不依赖 ``--source``：状态提供 t=0..T-2，action 的最后一帧提供
    t=T-1。缺少任一侧独立开度列时返回 None，由调用方跳过夹指差异比较，
    避免把 home 全开误报为转换误差。
    """
    observation = getattr(args, "observation_openings", None)
    action = getattr(args, "action_openings", None)
    if (
        observation is None
        or action is None
        or len(observation) == 0
        or len(action) == 0
    ):
        return None
    return np.concatenate(
        [
            np.asarray(observation, dtype=np.float32),
            np.asarray(action[-1:], dtype=np.float32),
        ],
        axis=0,
    )


def load_joint_episode(
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, float]:
    """读取单段转换数据，返回 ``(states, actions, fps)``。

    同时缓存 observation 与 action 的独立开度列：回放按当前 ``source``
    选择其一，验证流程则用两者重建完整状态序列。
    """
    ref = DatasetRef.from_repo_id(
        args.repo_id,
        root=args.dataset_root,
        revision=args.revision,
    )
    dataset = open_dataset(ref, episode=args.episode, download_videos=False)
    fps = float(getattr(dataset, "fps", 30) or 30)
    table = dataset.hf_dataset
    missing = [
        key for key in ("observation.state", "action") if key not in table.column_names
    ]
    if missing:
        raise SystemExit(f"Dataset has no {', '.join(missing)} feature(s).")
    states = _column_float32(table, "observation.state")
    actions = _column_float32(table, "action")
    if len(states) == 0:
        raise SystemExit(f"Episode {args.episode} is empty.")
    prefix = "action" if getattr(args, "source", "observation.state") == "action" else "observation"
    observation_openings = _normalized_openings(table, "observation")
    action_openings = _normalized_openings(table, "action")
    args.observation_openings = observation_openings
    args.action_openings = action_openings
    args.recorded_openings = (
        action_openings if prefix == "action" else observation_openings
    )
    info = getattr(getattr(dataset, "meta", None), "info", {})
    if (
        info.get("handumi", {}).get("capture_schema")
        == "synchronized_sources_v2"
        and args.recorded_openings is None
    ):
        raise ValueError("转换后的 UMI 数据缺少独立开度列")
    return states, actions, fps


def source_episode_index(root: Path, episode: int) -> int | None:
    """Map an output episode back to the capture episode conversion read."""
    import pyarrow.parquet as pq

    files = sorted((Path(root) / "meta" / "episodes").rglob("*.parquet"))
    for path in files:
        table = pq.read_table(path, columns=["episode_index", "source_episode_index"])
        for row in table.to_pylist():
            if int(row["episode_index"]) == episode:
                value = row.get("source_episode_index")
                return None if value is None else int(value)
    return None


# ---------------------------------------------------------------------------
# Playback
# ---------------------------------------------------------------------------


def _resolve_replay_layout(
    runtime,
    states: np.ndarray,
    info: dict[str, Any],
    *,
    robot_name: str,
):
    """解析关节回放使用的规范布局，向后兼容旧的无夹爪列数据。"""
    try:
        return resolve_canonical_layout(
            runtime, states, info, robot_name=robot_name
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def build_rollout(args: argparse.Namespace) -> dict[str, np.ndarray]:
    """展开录制关节并执行正向运动学，按需对齐逐帧 TCP 诊断。"""
    info = args.dataset_info
    external = args.external_layout
    meta = handumi_metadata(info)
    runtime = load_embodiment(args.robot)

    states, actions, fps = load_joint_episode(args)
    layout = (
        canonical_joint_layout(runtime)
        if external is not None
        else _resolve_replay_layout(runtime, states, info, robot_name=args.robot)
    )
    if external is not None and (states.ndim != 2 or states.shape[1] != external.size):
        width = states.shape[1] if states.ndim == 2 else states.shape
        raise SystemExit(
            f"Expected {external.size} joint columns for {args.robot}, got {width}. "
            "The dataset was converted for a different embodiment."
        )

    uses_action = args.source == "action"
    selected = actions if uses_action else states
    recorded_openings = getattr(args, "recorded_openings", None)
    debug = meta.get(ik_debug.METADATA_KEY) is True
    if debug:
        if args.start_frame < 0 or states.shape != actions.shape:
            raise SystemExit("IK debug replay requires a non-negative start frame and matching state/action shapes.")
        if not uses_action:
            # 状态列末尾缺少原始最后一帧，由最后一条 action 补齐。
            selected = np.concatenate([states, actions[-1:]], axis=0)
            full_openings = _full_episode_openings(args)
            if recorded_openings is not None and full_openings is None:
                raise SystemExit("IK debug replay is missing the final action gripper opening.")
            recorded_openings = full_openings
    frame_indices = np.arange(args.start_frame, len(selected), args.stride, dtype=np.int64)
    if args.max_frames is not None:
        frame_indices = frame_indices[: args.max_frames]
    if not len(frame_indices):
        raise SystemExit("No frames selected for replay.")

    debug_data = {}
    if debug:
        debug_data = ik_debug.read_diagnostics(
            args.dataset_root, args.episode, frames=len(states) + 1,
            selected_frames=frame_indices + int(uses_action),
        )
        failures = debug_data["source_frame_indices"][ik_debug.failed_frames(debug_data)]
        first = f", first source frame={failures[0]}" if len(failures) else ""
        print(f"[replay-joints] DEBUG: {len(failures)}/{len(frame_indices)} selected frames exceeded TCP limits{first}")

    canonical = selected[frame_indices]
    if external is not None:
        canonical = to_canonical(canonical, layout=external, runtime=runtime)
    # 独立开度列优先于规范列中的夹爪值，确保双指与录制开度逐帧一致。
    qpos, gripper_normalized = expand_canonical_trajectory(
        canonical,
        runtime=runtime,
        gripper_normalized=(
            recorded_openings[frame_indices]
            if recorded_openings is not None
            else None
        ),
        layout=layout,
    )
    solver = runtime.solver_cls()
    tool_poses = _recorded_tool_poses(meta, runtime)
    start = time.perf_counter()
    left_tcp = np.empty((len(qpos), 7), dtype=np.float32)
    right_tcp = np.empty((len(qpos), 7), dtype=np.float32)
    for index, q in enumerate(qpos):
        left_tcp[index], right_tcp[index] = solver.fk_pose7(q)
        if "left" in tool_poses:
            left_tcp[index] = pose_mul(left_tcp[index], tool_poses["left"])
        if "right" in tool_poses:
            right_tcp[index] = pose_mul(right_tcp[index], tool_poses["right"])
    elapsed = time.perf_counter() - start

    approach_qpos = joint_approach_ramp(
        np.asarray(runtime.config.home_q, dtype=np.float32),
        qpos[0],
        frames=int(round(fps * args.approach_seconds)),
    )

    recorded_placement = meta.get("deployment_calibration")
    source_index = (source_episode_index(args.dataset_root, args.episode)
                    if isinstance(recorded_placement, dict) and recorded_placement.get("per_episode") else None)
    deployment = _deployment_pose7(meta, source_index=source_index)
    print(
        f"[replay-joints] robot={args.robot} episode={args.episode} "
        f"frames={len(qpos)} fps={fps:g} source={args.source} "
        f"fk={elapsed:.2f}s ({elapsed / len(qpos) * 1000:.1f} ms/frame)"
    )
    print(
        f"[replay-joints] joints: {layout.size} recorded columns -> "
        f"{qpos.shape[1]} URDF actuated joints "
        f"(state_layout={external.name if external else meta.get('state_layout')})"
    )
    if external is not None:
        print(f"[replay-joints] decoded {external.robot_type}: {external.describe()}")
    print(
        "[replay-joints] source conversion: "
        f"retarget={meta.get('retarget_mode')} "
        f"arm_qpos_parity={str(meta.get('replay_arm_qpos_parity')).lower()} "
        f"gripper={_gripper_source(meta)}"
    )
    if len(approach_qpos):
        print(
            f"[replay-joints] approach: {len(approach_qpos)} frames "
            f"({len(approach_qpos) / fps:.2f}s) from home"
        )

    return {
        "qpos": qpos,
        # Render-only lead-in, kept out of qpos so every per-frame array stays
        # index-aligned with the recorded episode.
        "approach_qpos": approach_qpos,
        "canonical_state": canonical,
        "gripper_normalized": gripper_normalized,
        "fk_left_pose7_robot_world": left_tcp,
        "fk_right_pose7_robot_world": right_tcp,
        "frame_indices": frame_indices,
        "fps": np.asarray([fps], dtype=np.float32),
        "joint_names": np.asarray(list(runtime.joint_names)),
        "canonical_names": np.asarray(layout.names),
        "source_column": np.asarray([args.source]),
        "state_layout": np.asarray(
            [external.name if external else str(meta.get("state_layout", ""))]
        ),
        "retarget_mode": np.asarray([str(meta.get("retarget_mode", ""))]),
        "robot_from_table_pose7": (
            np.asarray([deployment], dtype=np.float32)
            if deployment is not None
            else np.empty((0, 7), dtype=np.float32)
        ),
        "table_from_robot_pose7": (
            np.asarray([pose_inv(deployment)], dtype=np.float32)
            if deployment is not None else np.empty((0, 7), dtype=np.float32)
        ),
        **debug_data,
    }


def _gripper_source(meta: dict[str, object]) -> str:
    representation = meta.get("gripper_representation")
    if isinstance(representation, dict):
        return str(representation.get("source", "unknown"))
    return "unknown"


def _recorded_tool_poses(meta: dict[str, Any], runtime) -> dict[str, np.ndarray]:
    """从转换元数据恢复末端到 TCP 外参，用于关节 FK 与轨迹核验。"""
    if meta.get("retarget_mode") != "absolute-tcp":
        return {}
    from handumi.calibration.robot_tcp import rigid_transform

    calibration = meta.get("robot_tcp_calibration")
    if not isinstance(calibration, dict) or not isinstance(calibration.get("arms"), dict):
        raise SystemExit("Missing robot TCP calibration in converted dataset metadata.")
    result = {}
    for side in runtime.arms:
        try:
            arm = calibration["arms"][side]
            if arm["ee_link"] != runtime.config.arms[side].ee_link:
                raise ValueError("ee_link does not match robot configuration")
            result[side] = mat_to_pose7(rigid_transform(arm["ee_to_tcp"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit(f"Invalid recorded {side} robot TCP calibration: {exc}") from exc
    return result


def _deployment_pose7(meta: dict[str, object], *, source_index: int | None = None) -> np.ndarray | None:
    """Load the exact table placement conversion used, if it is still here.

    The transform is only needed to draw the table frame and an optional task
    scene. Resolving a *different* placement would silently move the scene
    away from the one the joints were solved against, so a missing or changed
    file drops the scene instead of substituting one.
    """
    recorded = meta.get("deployment_calibration")
    report = _ik_fidelity_entry(meta, source_index)
    placement = report.get("base_placement") if report is not None else None
    if isinstance(placement, dict):
        pose = np.asarray(placement.get("robot_from_table_pose7"), dtype=np.float32)
        if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-3):
            raise SystemExit(f"Invalid per-episode table placement for source episode {source_index}.")
        return pose
    if isinstance(recorded, dict) and recorded.get("per_episode"):
        raise SystemExit(f"Missing per-episode table placement for source episode {source_index}.")
    if not isinstance(recorded, dict) or not recorded.get("path"):
        return None
    path = repo_path(str(recorded["path"]))
    if path is None or not path.is_file():
        print(
            "[replay-joints] note: table placement "
            f"{recorded['path']} is not available here; skipping table frame."
        )
        return None
    expected = str(recorded.get("sha256", ""))
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and actual != expected:
        print(
            f"[replay-joints] warning: {path} changed since conversion "
            f"(sha256 {actual[:12]} != {expected[:12]}); skipping table frame."
        )
        return None
    calibration = load_deployment_calibration(
        path,
        expected_robot=str(recorded.get("robot")) or None,
        profile=str(recorded.get("profile", "explicit")),
    )
    print(
        "[replay-joints] table placement: "
        f"profile={calibration.profile} scope={calibration.scope} path={path}"
    )
    return np.asarray(calibration.pose7, dtype=np.float32)


# ---------------------------------------------------------------------------
# Verification against the TCP replay pipeline
# ---------------------------------------------------------------------------


def default_source_dataset(root: Path, robot: str) -> Path | None:
    """The sibling capture directory conversion derives its name from."""
    suffix = f"-{robot}-{JOINT_DATASET_SUFFIX}"
    name = Path(root).name
    if not name.endswith(suffix):
        return None
    candidate = Path(root).parent / name[: -len(suffix)]
    return candidate if (candidate / "meta" / "info.json").is_file() else None


def _ik_fidelity_entry(
    meta: dict[str, Any], source_index: int | None
) -> dict[str, Any] | None:
    reports = meta.get("ik_fidelity")
    if not isinstance(reports, list) or source_index is None:
        return None
    for report in reports:
        if (
            isinstance(report, dict)
            and int(report.get("source_episode_index", -1)) == source_index
        ):
            return report
    return None


def verify_episode(args: argparse.Namespace) -> bool:
    """报告存储关节是否仍与回放结果一致。

    包含两项标准不同的检查。完整性检查离线且精确：由重叠的 state/action
    视图重建的轨迹必须逐字节复现转换哈希，不依赖重新求解。求解一致性会
    重新求解采集数据并在任务空间比较；IK 不可逐位复现，因此只判断运动
    是否一致。夹指差异使用 observation 状态加最后一帧 action 重建完整
    独立开度序列，避免按当前 ``--source`` 取列造成错位。
    """
    info = args.dataset_info
    meta = handumi_metadata(info)
    runtime = load_embodiment(args.robot)
    states, actions, _ = load_joint_episode(args)

    source_index = source_episode_index(args.dataset_root, args.episode)
    print(
        f"\n[verify] episode {args.episode} <- source episode "
        f"{'unknown' if source_index is None else source_index}"
    )

    ok = True
    print("[verify] --- integrity: stored joints vs conversion output ---")
    # The dataset splits one solved trajectory into overlapping views:
    # state[t] is the command at t and action[t] the command at t+1, so the
    # original array is the states plus the final action.
    joint_array = np.concatenate([states, actions[-1:]], axis=0).astype(np.float32)
    verification_openings = _full_episode_openings(args)
    if (
        verification_openings is not None
        and len(verification_openings) != len(joint_array)
    ):
        ok = False
        print(
            "[verify] FAIL openings: rebuilt "
            f"{len(verification_openings)} from states/actions, expected "
            f"{len(joint_array)}."
        )
        verification_openings = None
    report = _ik_fidelity_entry(meta, source_index)
    if report is None:
        if meta.get(ik_debug.METADATA_KEY) is True:
            print("[verify] FAIL: the debug dataset is missing its conversion hash.")
            return False
        print("[verify] conversion recorded no ik_fidelity entry; skipping hash check.")
    else:
        expected_frames = int(report.get("frames", -1))
        if expected_frames != len(joint_array):
            ok = False
            print(
                f"[verify] FAIL frames: rebuilt {len(joint_array)} from "
                f"{len(states)} states, conversion solved {expected_frames}."
            )
        digest = hashlib.sha256(joint_array.tobytes()).hexdigest()
        expected = str(report.get("output_state_sha256", ""))
        match = digest == expected
        ok = ok and match
        print(
            f"[verify] {'OK  ' if match else 'FAIL'} stored joints sha256="
            f"{digest[:16]} expected={expected[:16]}"
        )

    if meta.get(ik_debug.METADATA_KEY) is True:
        print("[verify] DEBUG: checked integrity of the stored simulation trajectory.")
        return ok

    source_root = args.source_dataset or default_source_dataset(
        args.dataset_root, args.robot
    )
    if source_root is None:
        print(
            "[verify] no source capture found; pass --source-dataset to also "
            "re-solve the episode through the TCP replay pipeline."
        )
        return ok
    if source_index is None:
        print("[verify] cannot map this episode to a capture episode; skipping re-solve.")
        return ok

    print("\n[verify] --- solver agreement: re-solved capture vs stored joints ---")
    print(f"[verify] re-solving {source_root} episode {source_index} through replay...")
    rollout = _solve_source_episode(args, meta, source_root, source_index)
    replay_qpos = np.asarray(rollout["qpos"], dtype=np.float32)
    if len(replay_qpos) != len(joint_array):
        print(
            f"[verify] FAIL frames: replay solved {len(replay_qpos)}, dataset "
            f"holds {len(joint_array)}."
        )
        return False

    layout = _resolve_replay_layout(
        runtime, joint_array, args.dataset_info, robot_name=args.robot
    )
    expanded, _ = expand_canonical_trajectory(
        joint_array,
        runtime=runtime,
        gripper_normalized=verification_openings,
        layout=layout,
    )
    solver = runtime.solver_cls()
    left = np.empty((len(expanded), 7), dtype=np.float32)
    right = np.empty((len(expanded), 7), dtype=np.float32)
    for index, q in enumerate(expanded):
        left[index], right[index] = solver.fk_pose7(q)
    tools = _recorded_tool_poses(meta, runtime)
    for side, poses in (("left", left), ("right", right)):
        if side in tools:
            for i in range(len(poses)):
                poses[i] = pose_mul(poses[i], tools[side])
    source_left = np.asarray(rollout["achieved_left_pose7_robot_world"], dtype=np.float32)
    source_right = np.asarray(rollout["achieved_right_pose7_robot_world"], dtype=np.float32)
    recorded_base = _deployment_pose7(meta, source_index=source_index)
    source_base = rollout.get("table_from_robot_pose7")
    if recorded_base is not None and source_base is not None and len(source_base) == 1:
        # 两次搜索的 base 可不同；先还原到同一桌面坐标再比较真实 TCP。
        recorded_in_table = pose_inv(recorded_base)
        for poses in (left, right):
            for i in range(len(poses)):
                poses[i] = pose_mul(recorded_in_table, poses[i])
        source_left = np.asarray([pose_mul(source_base[0], p) for p in source_left])
        source_right = np.asarray([pose_mul(source_base[0], p) for p in source_right])
    errors = pose_error_arrays(source_left, source_right, left, right)
    position_mm = 1000.0 * float(
        max(errors[f"{side}_pos_error_m"].max() for side in runtime.arms)
    )
    rotation_deg = float(
        max(errors[f"{side}_rot_error_deg"].max() for side in runtime.arms)
    )
    within = (
        position_mm <= args.verify_position_tolerance_mm
        and rotation_deg <= args.verify_rotation_tolerance_deg
    )
    ok = ok and within
    print(
        f"[verify] {'OK  ' if within else 'FAIL'} TCP agreement: "
        f"pos max={position_mm:.4f}mm (tol {args.verify_position_tolerance_mm:g}) "
        f"rot max={rotation_deg:.4f}deg (tol {args.verify_rotation_tolerance_deg:g})"
    )

    arm_indices = [
        index
        for index, side in zip(layout.indices, layout.gripper_sides, strict=True)
        if side is None and index is not None
    ]
    finger_indices = sorted(
        finger.index
        for fingers in (runtime.finger_joints or {}).values()
        for finger in fingers
    )
    arm_diff = float(
        np.abs(expanded[:, arm_indices] - replay_qpos[:, arm_indices]).max()
    )
    print(f"[verify] .... arm joints: max |diff| = {arm_diff:.3e} rad")
    if finger_indices:
        has_width_column = any(
            side is not None for side in layout.gripper_sides
        )
        if verification_openings is None and not has_width_column:
            print(
                "[verify] .... gripper joints: independent openings "
                "unavailable; skipped."
            )
        else:
            finger_diff = float(
                np.abs(
                    expanded[:, finger_indices] - replay_qpos[:, finger_indices]
                ).max()
            )
            # 宽度列经过归一化/宽度往返，独立开度列则按录制值直接恢复。
            print(
                f"[verify] .... gripper joints: max |diff| = {finger_diff:.3e} "
                "(recorded opening)"
            )
    digest = hashlib.sha256(replay_qpos.tobytes()).hexdigest()
    if report is not None:
        expected = str(report.get("qpos_sha256", ""))
        print(
            f"[verify] .... re-solved qpos sha256={digest[:16]} "
            f"conversion recorded={expected[:16]} "
            f"({'equal' if digest == expected else 'differs, as expected'})"
        )
    args.verify_reference = {
        # viewer 接收机器人 base 坐标，因此先将桌面参考变回本次记录的 base。
        "left": np.asarray([pose_mul(recorded_base, p) for p in source_left]) if recorded_base is not None and source_base is not None and len(source_base) == 1 else source_left,
        "right": np.asarray([pose_mul(recorded_base, p) for p in source_right]) if recorded_base is not None and source_base is not None and len(source_base) == 1 else source_right,
    }
    return ok


def _solve_source_episode(
    args: argparse.Namespace,
    meta: dict[str, Any],
    source_root: Path,
    source_index: int,
) -> dict[str, np.ndarray]:
    """按转换记录的标定、起点、精度与平滑策略重算原始示教。"""
    from handumi.scripts.replay.joint_smoothing import JOINT_SMOOTHING_VERSION, smooth_rm75b_rollout
    from handumi.scripts.replay.replay_in_sim import build_parser as build_replay_parser
    from handumi.scripts.replay.replay_in_sim import solve_episode

    replay_args = build_replay_parser().parse_args([str(source_root)])
    selection = resolve_dataset_selection(str(source_root), revision=args.revision)
    replay_args.repo_id = selection.repo_id
    replay_args.dataset_root = selection.root
    replay_args.revision = args.revision
    replay_args.episode = source_index
    replay_args.robot = args.robot
    replay_args.rig_config = args.rig_config
    replay_args.approach_seconds = 0.0
    replay_args.headless = True

    replay_args.source = str(meta.get("conversion_source", "observation.state"))
    replay_args.retarget_mode = str(meta.get("retarget_mode", "absolute-table"))
    replay_args.base_placement = str(meta.get("base_placement", "auto"))
    replay_args.start_reference = str(meta.get("start_reference", "absolute"))
    replay_args.strict_ik = replay_args.retarget_mode == "absolute-tcp"
    replay_args.compose_source = str(meta.get("compose_source", "commanded"))
    replay_args.translation_scale = float(meta.get("translation_scale", 1.0))
    replay_args.absolute_orientation = str(
        meta.get("absolute_orientation", "relative-start")
    )
    replay_args.initial_solve_iterations = int(
        meta.get("initial_solve_iterations", 12)
    )
    replay_args.initial_position_tolerance_m = float(
        meta.get("initial_position_tolerance_m", 0.005 if replay_args.retarget_mode == "absolute-tcp" else 0.01)
    )
    replay_args.max_ik_position_error_m = float(meta.get("max_ik_position_error_m", 0.005 if replay_args.retarget_mode == "absolute-tcp" else 0.03))
    replay_args.max_ik_rotation_error_deg = float(meta.get("max_ik_rotation_error_deg", 5.0 if replay_args.retarget_mode == "absolute-tcp" else 45.0))
    replay_args.raw_controller_debug = bool(meta.get("raw_controller_debug", False))
    device = meta.get("controller_device")
    replay_args.controller_device = str(device) if device in ("pico", "meta", "vive") else None
    tool = meta.get("robot_tcp_calibration")
    if isinstance(tool, dict) and tool.get("path"):
        tool_path = repo_path(str(tool["path"]))
        if tool_path is None or not tool_path.is_file():
            raise SystemExit("Recorded robot TCP calibration is not available for verification.")
        if tool.get("sha256") and hashlib.sha256(tool_path.read_bytes()).hexdigest() != tool["sha256"]:
            raise SystemExit("Recorded robot TCP calibration changed since conversion.")
        replay_args.robot_tcp_calibration = tool_path
    override = meta.get("controller_tcp_calibration_override")
    if override:
        source_tool = repo_path(str(override))
        if source_tool is None or not source_tool.is_file():
            raise SystemExit("Recorded source TCP override is not available for verification.")
        digest = (meta.get("controller_tcp_calibration") or {}).get("sha256")
        if digest and hashlib.sha256(source_tool.read_bytes()).hexdigest() != digest:
            raise SystemExit("Recorded source TCP override changed since conversion.")
        replay_args.controller_tcp_calibration = source_tool
    if "gripper_max_width_override_m" in meta:
        width = meta["gripper_max_width_override_m"]
        replay_args.gripper_max_width_m = float(width) if width is not None else None
    else:
        representation = meta.get("gripper_representation")
        if isinstance(representation, dict) and representation.get("max_width_m"):
            replay_args.gripper_max_width_m = float(representation["max_width_m"])

    recorded = meta.get("deployment_calibration")
    if isinstance(recorded, dict):
        reference_pose = recorded.get("robot_from_table_pose7")
        if reference_pose is not None:
            pose = np.asarray(reference_pose, dtype=np.float32)
            if pose.shape != (7,) or not np.isfinite(pose).all():
                raise SystemExit("Invalid reference placement in conversion metadata.")
            replay_args.deployment_selection = DeploymentCalibration(
                args.robot, pose, None, str(recorded.get("scope", "assumed")),
                str(recorded.get("source", "recorded_reference")), bool(recorded.get("verified", False)),
                str(recorded.get("profile", "identity")), recorded.get("lab"),
            )
        elif recorded.get("path"):
            path = repo_path(str(recorded["path"]))
            if path is not None and path.is_file():
                replay_args.deployment_calibration = path
    smoothing = meta.get("joint_smoothing")
    if smoothing is not None and (
        smoothing != JOINT_SMOOTHING_VERSION
        or replay_args.robot != "rm75b"
        or replay_args.retarget_mode != "absolute-tcp"
    ):
        raise SystemExit(f"Unsupported joint smoothing for verification: {smoothing!r}")
    rollout = solve_episode(replay_args)
    if smoothing is not None:
        rollout = smooth_rm75b_rollout(
            rollout,
            max_position_m=replay_args.max_ik_position_error_m,
            max_rotation_deg=replay_args.max_ik_rotation_error_deg,
        )
    return rollout


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def save_rollout(args: argparse.Namespace, rollout: dict[str, np.ndarray]) -> Path:
    output = args.output
    if output is None:
        output = (
            DEFAULT_OUT_DIR
            / f"episode_{args.episode:06d}_{args.robot}_from_joints.npz"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "repo_id": np.asarray([args.repo_id]),
        "robot": np.asarray([args.robot]),
        "episode": np.asarray([args.episode], dtype=np.int64),
        **rollout,
    }
    np.savez_compressed(output, **payload)
    print(f"[replay-joints] saved: {output}")
    return output


def _display_poses(pose7: np.ndarray, base: np.ndarray | None) -> np.ndarray:
    """将机器人基座系下的米制位姿转换到查看器坐标系。"""
    poses = np.asarray(pose7)
    if base is not None:
        poses = np.asarray([pose_mul(base, pose) for pose in poses])
    return poses


def _points(pose7: np.ndarray, base: np.ndarray | None = None) -> tuple[tuple[float, float, float], ...]:
    """返回查看器坐标系中的轨迹位置，单位为米。"""
    return tuple(
        (float(x), float(y), float(z)) for x, y, z in _display_poses(pose7, base)[:, :3]
    )


def _prepare_joint_worker(values: dict[str, Any], episode: int, refresh: bool) -> dict:
    """在独立进程中准备关节轨迹，不写入输出文件或运行验证。"""
    del refresh
    args = argparse.Namespace(**values)
    args.episode = episode
    try:
        return {"rollout": build_rollout(args)}
    except (Exception, SystemExit) as exc:
        return {"error": str(exc)}


def _display_data(rollout: dict[str, np.ndarray]):
    """计算显示坐标、桌面参数和非空轨迹点，供切换前检查。"""
    poses = rollout.get("table_from_robot_pose7")
    modes = rollout.get("retarget_mode")
    base = (np.asarray(poses[0]) if modes is not None and str(modes[0]) == "absolute-tcp"
            and poses is not None and len(poses) == 1 else None)
    display = ({**rollout, "robot_from_table_pose7": np.array([[0, 0, 0, 0, 0, 0, 1]])}
               if base is not None else rollout)
    points = {}
    for side in ("left", "right"):
        trajectory = _points(rollout[f"fk_{side}_pose7_robot_world"], base)
        points[side] = trajectory if len(trajectory) > 1 else trajectory * 2
    return base, display, points


class _IkDebugView:
    """显示调试回合的目标与实际 TCP 三轴、逐帧误差及超差跳转。"""

    def __init__(
        self, server: Any, sides: tuple[str, ...], *, show_paths: bool,
    ) -> None:
        """创建可随回合切换复用的控件和目标轨迹节点。"""
        self.sides = sides
        self.status = server.gui.add_text("TCP 精度", "-", disabled=True)
        self.jump = server.gui.add_button("跳到首个超差帧")
        self.paths = {}
        self.markers = {}
        self.axes = {}
        if show_paths:
            server.gui.add_markdown("目标 TCP（绿球、长轴） · 实际 TCP（右红球、左蓝球、短轴）")
            for side in sides:
                color = (80, 220, 130)
                self.paths[side] = server.scene.add_spline_catmull_rom(
                    f"/traj/target_{side}", points=((0, 0, 0), (0, 0, 0)),
                    color=color, line_width=2.0,
                )
                self.markers[side] = server.scene.add_icosphere(
                    f"/target/{side}", radius=0.018, color=color,
                )
                self.axes[side] = (
                    server.scene.add_frame(
                        f"/tcp_axes/target/{side}", axes_length=0.065,
                        axes_radius=0.0015, origin_radius=0.0, visible=False,
                    ),
                    server.scene.add_frame(
                        f"/tcp_axes/actual/{side}", axes_length=0.045,
                        axes_radius=0.002, origin_radius=0.0, visible=False,
                    ),
                )

    def update_episode(self, rollout: dict[str, np.ndarray], base: np.ndarray | None) -> None:
        """以当前回合的桌面变换和采样帧更新目标及超差索引。"""
        self.rollout = rollout
        self.failed = ik_debug.failed_frames(rollout)
        failures = np.flatnonzero(self.failed)
        self.first_failure = int(failures[0]) if len(failures) else None
        self.jump.disabled = self.first_failure is None
        self.tcp_poses = {}
        for side, path in self.paths.items():
            target = _display_poses(rollout[f"target_{side}_pose7_robot_world"], base)
            actual = _display_poses(rollout[f"fk_{side}_pose7_robot_world"], base)
            self.tcp_poses[side] = (target, actual)
            points = _points(target)
            path.points = points if len(points) > 1 else points * 2

    def draw(self, index: int, *, approach: bool) -> None:
        """刷新当前帧的 TCP 标记、三轴与误差，接近段暂时隐藏三轴。"""
        for side, marker in self.markers.items():
            target, actual = self.tcp_poses[side]
            marker.position = tuple(target[index, :3])
            for axes, pose in zip(self.axes[side], (target[index], actual[index]), strict=True):
                if not approach:
                    axes.position = tuple(pose[:3])
                    axes.wxyz = tuple(pose[[6, 3, 4, 5]])
                axes.visible = not approach
        if approach:
            self.status.value = "HOME → 首帧"
            return
        rollout = self.rollout
        source_frame = int(rollout["source_frame_indices"][index])
        status = "超差" if self.failed[index] else "达标"
        errors = [
            f"{'左' if side == 'left' else '右'} "
            f"{rollout[f'{side}_pos_error_m'][index] * 1000:.2f} mm / "
            f"{rollout[f'{side}_rot_error_deg'][index]:.2f}°"
            for side in self.sides
        ]
        if source_frame == 0 and rollout["initial_fidelity_exceeded"].item():
            errors.append(
                f"首帧准备 {rollout['initial_max_position_error_m'].item() * 1000:.2f} mm / "
                f"{rollout['initial_max_rotation_error_deg'].item():.2f}°"
            )
        self.status.value = " · ".join([f"源帧 {source_frame}", status, *errors])


class _EnvironmentApi:
    """为场景与 GUI 创建调用记录句柄，并可为场景节点添加路径前缀。"""

    def __init__(self, api, handles: list, prefix: str = ""):
        """绑定真实接口、待清理的句柄列表和可选场景前缀。"""
        self._api, self._handles, self._prefix = api, handles, prefix

    def __getattr__(self, name):
        """代理非创建操作；创建操作记录句柄以支持失败回滚。"""
        target = getattr(self._api, name)
        if not name.startswith("add_") or not callable(target):
            return target

        def add(*args, **kwargs):
            """创建并记录一个可回收的显示元素。"""
            if self._prefix and args and isinstance(args[0], str) and args[0].startswith("/"):
                args = (self._prefix + args[0], *args[1:])
            handle = target(*args, **kwargs)
            self._handles.append(handle)
            return handle

        return add


class _EnvironmentServer:
    """隔离某个 episode 的场景和控件，其他服务调用交给原服务器。"""

    def __init__(self, server, handles: list, prefix: str):
        """创建记录所有新增节点和控件的代理。"""
        self._server = server
        self.scene = _EnvironmentApi(server.scene, handles, prefix)
        self.gui = _EnvironmentApi(server.gui, handles)

    def __getattr__(self, name):
        """转发服务器操作。"""
        return getattr(self._server, name)


def _remove_environment(handles: list) -> None:
    """倒序清理一组环境节点和侧栏控件。"""
    for handle in reversed(handles):
        handle.remove()


def _build_environment(server, runtime, urdf, args, display, base, serial):
    """在独立隐藏根节点下准备桌面和任务场景，失败时删除所有临时元素。"""
    prefix = f"/joint_environment_{serial}"
    handles = []
    try:
        root = server.scene.add_frame(prefix, show_axes=False, visible=False)
        handles.append(root)
        proxy = _EnvironmentServer(server, handles, prefix)
        _render_task_scene(proxy, args, display)
        _render_table(proxy, runtime, urdf, display, clean=args.clean_view, base_pose7=base)
        return root, handles
    except BaseException:
        _remove_environment(handles)
        raise


def _display_joint_positions(runtime: RobotRuntime, qpos: np.ndarray) -> np.ndarray:
    """返回查看器关节值，按净宽标定插值计算 RM75B 双指的位置（米）。"""
    if runtime.name != "rm75b":
        return qpos
    display_qpos = qpos.copy()
    for finger in runtime.finger_joints["right"]:
        opening = (finger.closed_value - qpos[finger.index]) / (
            finger.closed_value - finger.open_value
        )
        width_m = np.interp(opening, RM75B_DISPLAY_OPENINGS, RM75B_DISPLAY_WIDTHS_M)
        display_qpos[finger.index] = (RM75B_STL_OPEN_WIDTH_M - width_m) / 2
    return display_qpos


def show_viewer(args: argparse.Namespace, rollout: dict[str, np.ndarray]) -> None:
    """后台准备全部 episode，并在选择失败时保留当前显示。"""
    import viser
    from viser.extras import ViserUrdf

    from handumi.scripts.replay.replay_scheduler import EpisodeScheduler
    from handumi.visualize.gripper_curve import add_gripper_curve, gripper_curve_image

    runtime = load_embodiment(args.robot)
    active_episode = int(args.episode)
    verified_episode = active_episode
    episode_count = int(args.dataset_info.get("total_episodes", 0))
    server = viser.ViserServer(port=args.port)
    scheduler = None
    try:
        picker = server.gui.add_dropdown(
            "Episode", options=tuple(str(i) for i in range(episode_count)),
            initial_value=str(active_episode), disabled=episode_count < 2,
            hint="编号从 0 开始，后台准备其他 episode。", order=-10,
        )
        status = server.gui.add_markdown(
            f"Episode **{active_episode}** · **{len(rollout['qpos'])}** 帧", order=-9,
        )
        curve = add_gripper_curve(server, rollout["gripper_normalized"], float(rollout["fps"][0]))
        urdf = runtime.load_urdf(load_meshes=True)
        base, display, points = _display_data(rollout)
        robot_root = server.scene.add_frame(
            "/robot", show_axes=False,
            position=tuple(base[:3]) if base is not None else (0, 0, 0),
            wxyz=tuple(base[[6, 3, 4, 5]]) if base is not None else (1, 0, 0, 0),
        )
        robot_view = ViserUrdf(server, urdf, root_node_name="/robot")
        # 每段环境使用独立根节点，新环境准备完成后再替换旧环境。
        environment_serial = 0
        environment_root, environment_handles = _build_environment(
            server, runtime, urdf, args, display, base, environment_serial,
        )
        environment_root.visible = True
        reference = getattr(args, "verify_reference", None)
        references = {}
        trajectories = {}
        markers = {}
        if not args.hide_trajectories:
            if reference is not None:
                for side, color in (("left", (255, 190, 50)), ("right", (80, 220, 130))):
                    reference_points = _points(reference[side], base)
                    if len(reference_points) == 1:
                        reference_points *= 2
                    references[side] = server.scene.add_spline_catmull_rom(
                        f"/traj/replay_{side}", points=reference_points, color=color, line_width=4.0,
                    )
            for side, color in (("left", (80, 160, 255)), ("right", (255, 90, 90))):
                trajectories[side] = server.scene.add_spline_catmull_rom(
                    f"/traj/tcp_{side}", points=points[side], color=color, line_width=2.0,
                )
                markers[side] = server.scene.add_icosphere(f"/tcp/{side}", radius=0.014, color=color)

        approach = rollout["approach_qpos"]
        approach_frames = len(approach)
        total_frames = approach_frames + len(rollout["qpos"])
        fps = float(rollout["fps"][0])
        play = server.gui.add_checkbox("Play", True)
        frame = server.gui.add_slider("Frame", 0, total_frames - 1, 1, 0)
        gripper_label = "Gripper opening"
        if runtime.name == "rm75b":
            gripper_label += " (全开约 82 mm，显示近似)"
        gripper_text = server.gui.add_text(gripper_label, "-", disabled=True)
        debug_view = None
        if "ik_threshold_exceeded" in rollout:
            debug_view = _IkDebugView(server, runtime.active_sides, show_paths=not args.hide_trajectories)
            debug_view.update_episode(rollout, base)

            @debug_view.jump.on_click
            def jump_to_failure(event: Any) -> None:
                """暂停在当前可见回合的首个超差帧。"""
                first = debug_view.first_failure
                if first is not None:
                    play.value = False
                    frame.value = approach_frames + first

        requests: SimpleQueue[int] = SimpleQueue()
        # 开度和验证结果由每段重建，避免把初始段的大数组传给每个子进程。
        worker_args = argparse.Namespace(**{
            key: value for key, value in vars(args).items()
            if key not in {"recorded_openings", "observation_openings", "action_openings", "verify_reference"}
        })
        scheduler = EpisodeScheduler(worker_args, episode_count, current=active_episode, worker=_prepare_joint_worker)
        pending_episode = None
        failure_status = None

        @picker.on_update
        def request_episode(event) -> None:
            """仅投递选择请求，由主循环处理显示更新。"""
            requested = int(event.target.value)
            if requested != active_episode or pending_episode is not None:
                requests.put(requested)

        def draw(index: int) -> None:
            """绘制当前帧的关节、轨迹标记与夹爪开度。"""
            if index < approach_frames:
                qpos = approach[index]
                i = 0
            else:
                i = index - approach_frames
                qpos = rollout["qpos"][i]
            display_qpos = _display_joint_positions(runtime, qpos)
            robot_view.update_cfg(display_qpos)
            for side, marker in markers.items():
                marker.position = tuple(_points(rollout[f"fk_{side}_pose7_robot_world"][i:i + 1], base)[0])
            if debug_view is not None:
                debug_view.draw(i, approach=index < approach_frames)
            if index < approach_frames:
                gripper_status = "home -> start approach"
            else:
                opening = rollout["gripper_normalized"][i]
                gripper_status = f"L={opening[0] * 100:.0f}% R={opening[1] * 100:.0f}%"
            if runtime.name == "rm75b":
                inward_m = sum(display_qpos[finger.index] for finger in runtime.finger_joints["right"])
                width_mm = (RM75B_STL_OPEN_WIDTH_M - inward_m) * 1000
                gripper_status += f" · {width_mm:.1f} mm"
            gripper_text.value = gripper_status

        with server.atomic():
            draw(0)
        print(f"[replay-joints] viewer: http://localhost:{server.get_port()}")
        current = 0
        while True:
            requested = None
            while True:
                try:
                    requested = requests.get_nowait()
                except Empty:
                    break
            if requested is not None:
                failure_status = None
                pending_episode = None if requested == active_episode else requested
                if pending_episode is not None:
                    scheduler.request(pending_episode)
            scheduler.poll()
            next_rollout = None
            if pending_episode is not None:
                try:
                    next_rollout = scheduler.take(pending_episode)
                except RuntimeError as exc:
                    failure_status = f"Episode **{pending_episode}** 加载失败，继续显示 **{active_episode}**。\n\n{str(exc)[:500]}"
                    pending_episode = None
                    picker.value = str(active_episode)
                if (pending_episode is not None and next_rollout is None
                        and pending_episode not in scheduler.running.values()
                        and pending_episode not in scheduler.queue):
                    scheduler.request(pending_episode)
            if next_rollout is not None:
                requested = pending_episode
                try:
                    next_base, next_display, next_points = _display_data(next_rollout)
                    next_approach = next_rollout["approach_qpos"]
                    next_total = len(next_approach) + len(next_rollout["qpos"])
                    next_fps = float(next_rollout["fps"][0])
                    next_curve = gripper_curve_image(next_rollout["gripper_normalized"], next_fps)
                    if args.scene is not None and len(next_display["robot_from_table_pose7"]) != 1:
                        raise ValueError("--scene requires an absolute table or TCP retarget mode.")
                    environment_serial += 1
                    next_root, next_handles = _build_environment(
                        server, runtime, urdf, args, next_display, next_base, environment_serial,
                    )
                except (Exception, SystemExit) as exc:
                    failure_status = f"Episode **{requested}** 加载失败，继续显示 **{active_episode}**。\n\n{str(exc)[:500]}"
                    pending_episode = None
                    picker.value = str(active_episode)
                else:
                    with server.atomic():
                        next_root.visible = True
                        _remove_environment(environment_handles)
                        environment_root, environment_handles = next_root, next_handles
                        robot_root.position = tuple(next_base[:3]) if next_base is not None else (0, 0, 0)
                        robot_root.wxyz = tuple(next_base[[6, 3, 4, 5]]) if next_base is not None else (1, 0, 0, 0)
                        rollout, base = next_rollout, next_base
                        approach, approach_frames = next_approach, len(next_approach)
                        total_frames, fps = next_total, next_fps
                        active_episode, pending_episode = requested, None
                        frame.value = current = 0
                        frame.max = total_frames - 1
                        for side, trajectory in trajectories.items():
                            trajectory.points = next_points[side]
                        if debug_view is not None:
                            debug_view.update_episode(rollout, base)
                        for side, path in references.items():
                            path.visible = active_episode == verified_episode
                            if path.visible:
                                ref_points = _points(reference[side], base)
                                path.points = ref_points if len(ref_points) > 1 else ref_points * 2
                        curve.image = next_curve
                        picker.value = str(active_episode)
                        failure_status = None
                        draw(0)
            progress = f"后台处理 **{len(scheduler.completed)}/{episode_count}** · 失败 **{len(scheduler.failures)}**"
            if failure_status is not None:
                next_status = failure_status + "\n\n" + progress
            elif pending_episode is not None:
                next_status = f"正在准备 Episode **{pending_episode}**，继续播放 **{active_episode}**。\n\n" + progress
            else:
                next_status = f"Episode **{active_episode}** · **{len(rollout['qpos'])}** 帧\n\n" + progress
            if play.value:
                current = (current + 1) % total_frames
            else:
                current = min(max(int(frame.value), 0), total_frames - 1)
            # 同一帧内的所有关节与界面更新打包原子发送，避免浏览器渲染半更新的撕裂姿态。
            with server.atomic():
                if status.content != next_status:
                    status.content = next_status
                frame.value = current
                draw(current)
            time.sleep(1.0 / fps)
    finally:
        if scheduler is not None:
            scheduler.close()
        server.stop()


def main() -> None:
    raw_argv = list(sys.argv[1:])
    show_advanced = "--help-advanced" in raw_argv
    raw_argv = [value for value in raw_argv if value != "--help-advanced"]
    parser = build_parser(show_advanced=show_advanced)
    if show_advanced:
        parser.print_help()
        return
    args = parser.parse_args(raw_argv)
    try:
        selection = resolve_dataset_selection(args.dataset, revision=args.revision)
    except ValueError as exc:
        parser.error(str(exc))
    args.repo_id = selection.repo_id
    args.dataset_root = selection.root
    if args.stride < 1:
        raise SystemExit("--stride must be >= 1.")
    if args.approach_seconds < 0.0:
        raise SystemExit("--approach-seconds must be >= 0.")
    if args.verify_position_tolerance_mm < 0.0:
        raise SystemExit("--verify-position-tolerance-mm must be >= 0.")
    if args.verify_rotation_tolerance_deg < 0.0:
        raise SystemExit("--verify-rotation-tolerance-deg must be >= 0.")

    args.dataset_info = dataset_info(selection.root)
    episode_count = int(args.dataset_info.get("total_episodes", 0))
    if episode_count <= 0:
        raise SystemExit("Dataset has no episodes.")
    if not 0 <= args.episode < episode_count:
        raise SystemExit(f"Episode {args.episode} is out of range 0..{episode_count - 1}.")
    args.external_layout = resolve_state_layout(args, args.dataset_info)
    if args.external_layout is not None and args.verify:
        raise SystemExit(
            "--verify compares against the conversion hashes and the sibling "
            "HandUMI capture, which an external dataset "
            f"({args.external_layout.name}) does not have."
        )
    args.robot = resolved_robot(args, args.dataset_info)
    print(
        "Joint replay plan\n"
        f"  Dataset: {selection.root}\n"
        f"  Repository: {selection.repo_id}\n"
        f"  Episode: {args.episode}\n"
        f"  Robot profile: {args.robot}\n"
        f"  Joint column: {args.source}\n"
        f"  State layout: {args.external_layout.name if args.external_layout else 'handumi canonical'}"
    )
    if args.dry_run:
        return

    rollout = build_rollout(args)
    save_rollout(args, rollout)

    verified = True
    if args.verify:
        verified = verify_episode(args)
        print(f"[verify] result: {'PASS' if verified else 'FAIL'}")
    if not args.headless:
        show_viewer(args, rollout)
    if args.verify and not verified and args.strict_verify:
        raise SystemExit("Joint-level dataset does not match the replay solver.")


if __name__ == "__main__":
    main()
