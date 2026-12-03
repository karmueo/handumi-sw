"""统一公开重定向命令的本机单臂 TCP 配置与输入检查。"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from handumi.calibration.robot_tcp import RobotTcpCalibration
    from handumi.scripts.replay.replay_in_sim import TcpCalibrationSelection


LOCAL_TCP_ROBOTS = ("rm75b", "franka_emika_panda")
LOCAL_TCP_DEFAULTS = {
    "retarget_mode": "absolute-tcp",
    "base_placement": "fixed",
    "deployment_profile": "local",
    "deployment_calibration": None,
    "start_reference": "absolute",
    "absolute_orientation": "table-absolute",
    "strict_ik": True,
    "approach_seconds": 0.0,
}


def check_local_tcp_input(
    args: argparse.Namespace, source_info: dict[str, Any]
) -> tuple[TcpCalibrationSelection, RobotTcpCalibration]:
    """在读取回合前检查原始录制和工具外参，并记录本机桌面摆放。"""
    from handumi.calibration.deployment import print_deployment_calibration, resolve_deployment_calibration
    from handumi.calibration.robot_tcp import load_robot_tcp_calibration
    from handumi.config import dataset_active_sides
    from handumi.dataset import handumi_metadata, validate_raw_state_metadata
    from handumi.dataset.gripper import require_physical_width
    from handumi.robots.registry import load_robot_config
    from handumi.scripts.replay import replay_in_sim as replay

    replay._reject_joint_level_dataset(source_info)
    validate_raw_state_metadata(source_info)
    metadata = handumi_metadata(source_info)
    if metadata.get("tracking_workspace") != "table":
        raise ValueError("The recording must use the calibrated table workspace. Record with a table calibration.")
    if "right" not in dataset_active_sides(metadata):
        raise ValueError(f"The recording must contain a right-side trajectory for {args.robot}.")
    if (metadata.get("controller_tcp_calibration") or {}).get("applied_to_state") is True:
        raise ValueError("Expected raw UMI poses before applying the source TCP calibration.")

    config = load_robot_config(args.robot)
    if config.replay_gripper_mode == "physical-width":
        try:
            require_physical_width(metadata)
        except ValueError as exc:
            raise ValueError(f"{args.robot} requires a recording with measured gripper width in meters.") from exc
        feetech = (metadata.get("sources") or {}).get("feetech") or {}
        if feetech.get("enabled") is False:
            raise ValueError(f"{args.robot} requires a recording with measured gripper width in meters.")
    width = args.gripper_max_width_m
    if width is not None and (not np.isfinite(width) or width <= 0):
        raise ValueError("--gripper-max-width-m must be finite and greater than zero.")

    args.deployment_selection = resolve_deployment_calibration(
        args.robot, profile="local", rig_config=args.rig_config,
    )
    print_deployment_calibration(args.deployment_selection, prefix="[retarget]")
    tool = load_robot_tcp_calibration(
        args.robot, config.arms, explicit_path=args.robot_tcp_calibration,
        rig_config=args.rig_config,
    )
    source = replay.select_source_tcp(args, source_info, robot=args.robot, require_tool_frame=True)
    return source, tool
