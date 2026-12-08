"""Canonical joint-vector layout shared by conversion and real teleop recording."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from handumi.dataset.raw import LEFT_GRIPPER_INDEX, RIGHT_GRIPPER_INDEX

if TYPE_CHECKING:
    from handumi.robots.registry import RobotRuntime

SIDES = ("left", "right")

# ``handumi.state_layout`` values whose columns are this module's canonical
# vector. Older conversions wrote the Piper-specific name; the meaning is
# identical.
CANONICAL_STATE_LAYOUT = "yaml_arm_joints_plus_logical_gripper_width_m"
CANONICAL_NORMALIZED_STATE_LAYOUT = "yaml_arm_joints_plus_logical_gripper_normalized"
CANONICAL_STATE_LAYOUTS = frozenset(
    {
        CANONICAL_STATE_LAYOUT,
        CANONICAL_NORMALIZED_STATE_LAYOUT,
        "bipiper_6dof_plus_gripper_width_m_per_side",
    }
)
CANONICAL_GRIPPER_MODES = frozenset({"width_m", "normalized", "none"})


def canonical_gripper_mode(runtime) -> str:
    """返回机器人规范向量中的夹爪列模式：``width_m``、``normalized`` 或 ``none``。"""
    config = getattr(runtime, "config", None)
    mode = getattr(config, "canonical_gripper_column", None)
    if mode is None:
        return "width_m" if getattr(config, "canonical_gripper_width_column", True) else "none"
    mode_str = str(mode).strip().lower()
    if mode_str not in CANONICAL_GRIPPER_MODES:
        raise ValueError(f"Unsupported canonical_gripper_column: {mode!r}.")
    return mode_str


def canonical_state_layout_name(runtime) -> str:
    """返回机器人配置对应的 ``handumi.state_layout`` 元数据标识。"""
    if canonical_gripper_mode(runtime) == "normalized":
        return CANONICAL_NORMALIZED_STATE_LAYOUT
    return CANONICAL_STATE_LAYOUT


def is_canonical_state_layout(info: dict) -> bool:
    """True when a dataset's ``handumi.state_layout`` is the canonical vector."""
    handumi = info.get("handumi")
    if not isinstance(handumi, dict):
        return False
    return str(handumi.get("state_layout", "")) in CANONICAL_STATE_LAYOUTS


@dataclass(frozen=True)
class CanonicalJointLayout:
    """IL 数据集使用的机器人命令布局。

    布局先写入机器人 YAML 声明的非夹指臂关节；当配置声明夹指且
    ``canonical_gripper_column`` 不为 ``none`` 时，再为每侧追加一条逻辑夹爪列
    （``width_m`` 为米制物理宽度，``normalized`` 为 ``[0, 1]`` 归一化开度）。
    因此带两个 URDF 夹指关节的平行夹爪只占一个数据维度。
    """

    names: list[str]
    indices: list[int | None]
    gripper_sides: list[str | None]
    gripper_modes: list[str | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.gripper_modes:
            object.__setattr__(
                self,
                "gripper_modes",
                ["width_m" if side is not None else None for side in self.gripper_sides],
            )

    @property
    def size(self) -> int:
        return len(self.names)


def canonical_joint_layout(
    runtime,
    *,
    gripper_mode: str | None = None,
) -> CanonicalJointLayout:
    """构建机器人规范训练向量的列布局，可按需显式指定夹爪列模式。"""
    mode = canonical_gripper_mode(runtime) if gripper_mode is None else str(gripper_mode).strip().lower()
    if mode not in CANONICAL_GRIPPER_MODES:
        raise ValueError(f"Unsupported canonical gripper mode: {mode!r}.")
    actuated_names = list(runtime.robot.joints.actuated_names)
    finger_indices = {
        side: {finger.index for finger in runtime.finger_joints.get(side, ())}
        for side in SIDES
    }
    names: list[str] = []
    indices: list[int | None] = []
    gripper_sides: list[str | None] = []
    gripper_modes: list[str | None] = []

    for side in SIDES:
        for joint_name in runtime.arm_joint_names(side):
            joint_index = actuated_names.index(joint_name)
            if joint_index in finger_indices[side]:
                continue
            names.append(f"{joint_name}.pos")
            indices.append(joint_index)
            gripper_sides.append(None)
            gripper_modes.append(None)
        if finger_indices[side] and mode != "none":
            suffix = "normalized" if mode == "normalized" else "width_m"
            names.append(f"{side}_gripper.{suffix}")
            indices.append(None)
            gripper_sides.append(side)
            gripper_modes.append(mode)

    return CanonicalJointLayout(
        names=names,
        indices=indices,
        gripper_sides=gripper_sides,
        gripper_modes=gripper_modes,
    )


def _recorded_state_names(info: dict[str, Any] | None) -> list[str] | None:
    """提取数据集元数据中记录的 ``observation.state`` 列名列表。"""
    if not isinstance(info, dict):
        return None
    features = info.get("features")
    if not isinstance(features, dict):
        return None
    state_feature = features.get("observation.state")
    if not isinstance(state_feature, dict):
        return None
    recorded_names = state_feature.get("names")
    return list(recorded_names) if recorded_names else None


def resolve_canonical_layout(
    runtime,
    states: np.ndarray,
    info: dict[str, Any] | None = None,
    *,
    robot_name: str | None = None,
) -> CanonicalJointLayout:
    """根据数据列数与元数据解析规范布局，兼容历史无夹爪列或不同夹爪模式数据。

    优先匹配当前机器人配置的默认规范布局；若元数据中明确声明了
    ``observation.state.names``，则按记录的列名核对夹爪模式（避免不同单位
    的同维数据被静默误读）。当数据列数等于纯臂关节数时，若无列名或列名
    与无夹爪列布局一致，则回退为 ``gripper_mode="none"`` 布局。
    """
    layout = canonical_joint_layout(runtime)
    recorded_names = _recorded_state_names(info)
    if states.ndim == 2 and states.shape[1] == layout.size:
        if not recorded_names or recorded_names == layout.names:
            return layout
        if any(side is not None for side in layout.gripper_sides):
            for alt_mode in ("normalized", "width_m"):
                alt_layout = canonical_joint_layout(runtime, gripper_mode=alt_mode)
                if alt_layout.size == states.shape[1] and recorded_names == alt_layout.names:
                    return alt_layout
        display_name = robot_name or getattr(runtime, "name", "robot")
        raise ValueError(
            f"Recorded observation.state names {recorded_names} do not match "
            f"canonical layout for {display_name} ({layout.names})."
        )
    if states.ndim == 2 and any(side is not None for side in layout.gripper_sides):
        arm_only = canonical_joint_layout(runtime, gripper_mode="none")
        if states.shape[1] == arm_only.size:
            if not recorded_names or recorded_names == arm_only.names:
                return arm_only
    width = states.shape[1] if states.ndim == 2 else states.shape
    display_name = robot_name or getattr(runtime, "name", "robot")
    raise ValueError(
        f"Expected {layout.size} joint columns for {display_name}, got {width}. "
        "The dataset was converted for a different embodiment."
    )


def raw_state_gripper_widths_m(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float32)
    return states[:, [LEFT_GRIPPER_INDEX, RIGHT_GRIPPER_INDEX]]


def canonicalize_joint_trajectory(
    qpos: np.ndarray,
    *,
    runtime: RobotRuntime,
    gripper_widths_m: np.ndarray | None = None,
    gripper_normalized: np.ndarray | None = None,
    fallback_gripper: float = 1.0,
) -> np.ndarray:
    """将完整 URDF 关节轨迹投影为规范 IL 命令向量。

    夹爪输入为形状 ``(T, 2)`` 的左右侧开度，单位为米或归一化到 ``[0, 1]``。
    两种开度均未提供时，从夹指关节位置推导，无法推导的一侧使用
    ``fallback_gripper`` 作为归一化开度。
    """

    qpos = np.asarray(qpos, dtype=np.float32)
    if qpos.ndim != 2:
        raise ValueError(f"qpos must be 2-D, got shape {qpos.shape}.")
    layout = canonical_joint_layout(runtime)
    widths_m, normalized = _resolve_gripper_columns(
        qpos,
        runtime=runtime,
        gripper_widths_m=gripper_widths_m,
        gripper_normalized=gripper_normalized,
        fallback_gripper=fallback_gripper,
    )

    out = np.empty((len(qpos), layout.size), dtype=np.float32)
    for column, (joint_index, side, mode) in enumerate(
        zip(layout.indices, layout.gripper_sides, layout.gripper_modes, strict=True)
    ):
        if side is None:
            if joint_index is None:
                raise RuntimeError("Canonical joint column is missing its qpos index.")
            out[:, column] = qpos[:, joint_index]
        else:
            side_column = 0 if side == "left" else 1
            out[:, column] = (
                normalized[:, side_column]
                if mode == "normalized"
                else widths_m[:, side_column]
            )
    return out


def canonicalize_command(
    q: np.ndarray,
    *,
    runtime,
    openings: dict[str, float] | None = None,
) -> np.ndarray:
    qpos = np.asarray(q, dtype=np.float32).reshape(1, -1)
    normalized = None
    if openings is not None:
        normalized = np.asarray(
            [[openings.get("left", 0.0), openings.get("right", 0.0)]],
            dtype=np.float32,
        )
    return canonicalize_joint_trajectory(
        qpos,
        runtime=runtime,
        gripper_normalized=normalized,
    )[0]


def _resolve_gripper_columns(
    qpos: np.ndarray,
    *,
    runtime: RobotRuntime,
    gripper_widths_m: np.ndarray | None,
    gripper_normalized: np.ndarray | None,
    fallback_gripper: float,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(米制宽度, 归一化开度)``，每个数组形状为 ``(T, 2)``。

    两种输入均提供时，各自优先用于同单位的列。
    """
    if not any(runtime.finger_joints.values()):
        openings = np.zeros((len(qpos), 2), dtype=np.float32)
        return openings, openings
    max_width = np.float32(max(float(runtime.config.gripper_max_width_m), 1e-6))
    widths_m = None
    if gripper_widths_m is not None:
        raw_widths = np.asarray(gripper_widths_m, dtype=np.float32)
        if raw_widths.shape != (len(qpos), 2):
            raise ValueError(
                "gripper_widths_m must have shape "
                f"({len(qpos)}, 2), got {raw_widths.shape}."
            )
        widths_m = np.clip(raw_widths, 0.0, max_width)
        if gripper_normalized is None:
            return widths_m, np.clip(raw_widths / max_width, 0.0, 1.0)

    if gripper_normalized is not None:
        normalized = np.asarray(gripper_normalized, dtype=np.float32)
        if normalized.shape != (len(qpos), 2):
            raise ValueError(
                "gripper_normalized must have shape "
                f"({len(qpos)}, 2), got {normalized.shape}."
            )
        normalized = np.clip(normalized, 0.0, 1.0)
        if widths_m is None:
            widths_m = normalized * max_width
        return widths_m, normalized

    normalized = np.full((len(qpos), 2), float(fallback_gripper), dtype=np.float32)
    for side_index, side in enumerate(SIDES):
        fingers = runtime.finger_joints.get(side, ())
        fractions: list[np.ndarray] = []
        for finger in fingers:
            span = float(finger.open_value - finger.closed_value)
            if abs(span) < 1e-9:
                continue
            fractions.append((qpos[:, finger.index] - finger.closed_value) / span)
        if fractions:
            normalized[:, side_index] = np.mean(np.stack(fractions, axis=1), axis=1)
    normalized = np.clip(normalized, 0.0, 1.0)
    return normalized * max_width, normalized


def expand_canonical_trajectory(
    canonical: np.ndarray,
    *,
    runtime,
    gripper_normalized: np.ndarray | None = None,
    layout: CanonicalJointLayout | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """由规范 IL 命令向量重建完整 URDF ``qpos``。

    这是 :func:`canonicalize_joint_trajectory` 的逆操作：臂关节按列写回
    实际关节索引；存在逻辑夹爪列时，按与回放相同的插值写入夹指（支持
    米制宽度列与 ``[0, 1]`` 归一化开度列）。
    ``gripper_normalized`` 用于覆盖规范列中的默认开度，使带独立开度列的
    数据集按录制值显示夹指。没有夹爪列且没有独立开度时，保留
    ``home_q`` 中的实际夹指位置，并据此报告归一化开度。

    转换只保存布局声明的列，因此布局之外的关节（例如被锁定的躯干）无法
    恢复，保持 home 值。返回 ``(qpos, gripper_normalized)``。
    """
    canonical = np.asarray(canonical, dtype=np.float32)
    if canonical.ndim != 2:
        raise ValueError(f"canonical states must be 2-D, got shape {canonical.shape}.")
    active_layout = canonical_joint_layout(runtime) if layout is None else layout
    if canonical.shape[1] != active_layout.size:
        raise ValueError(
            f"Expected {active_layout.size} canonical columns for {runtime.name} "
            f"({', '.join(active_layout.names)}), got {canonical.shape[1]}."
        )

    max_width = np.float32(max(float(runtime.config.gripper_max_width_m), 1e-6))
    qpos = np.tile(
        np.asarray(runtime.config.home_q, dtype=np.float32), (len(canonical), 1)
    )
    normalized = np.zeros((len(canonical), len(SIDES)), dtype=np.float32)
    for column, (joint_index, side, mode) in enumerate(
        zip(
            active_layout.indices,
            active_layout.gripper_sides,
            active_layout.gripper_modes,
            strict=True,
        )
    ):
        if side is None:
            if joint_index is None:
                raise RuntimeError("Canonical joint column is missing its qpos index.")
            qpos[:, joint_index] = canonical[:, column]
        elif mode == "normalized":
            normalized[:, SIDES.index(side)] = np.clip(canonical[:, column], 0.0, 1.0)
        else:
            normalized[:, SIDES.index(side)] = np.clip(
                canonical[:, column] / max_width, 0.0, 1.0
            )

    # 没有夹爪列时保留 home 的夹指值，并用它报告该侧默认开度。
    preserved_sides: set[str] = set()
    for side_index, side in enumerate(SIDES):
        if not runtime.finger_joints.get(side):
            continue
        if any(layout_side == side for layout_side in active_layout.gripper_sides):
            continue
        fractions = []
        for finger in runtime.finger_joints[side]:
            span = float(finger.open_value - finger.closed_value)
            if abs(span) < 1e-9:
                continue
            fractions.append(
                (qpos[:, finger.index] - finger.closed_value) / span
            )
        if fractions:
            normalized[:, side_index] = np.clip(
                np.mean(np.stack(fractions, axis=1), axis=1), 0.0, 1.0
            )
        preserved_sides.add(side)

    if gripper_normalized is not None:
        override = np.asarray(gripper_normalized, dtype=np.float32)
        if override.shape != normalized.shape:
            raise ValueError(
                "gripper_normalized must have shape "
                f"{normalized.shape}, got {override.shape}."
            )
        normalized = np.clip(override, 0.0, 1.0)
        preserved_sides.clear()

    for side_index, side in enumerate(SIDES):
        if side in preserved_sides:
            continue
        for finger in (runtime.finger_joints or {}).get(side, ()):
            span = np.float32(finger.open_value - finger.closed_value)
            qpos[:, finger.index] = (
                np.float32(finger.closed_value) + normalized[:, side_index] * span
            )
    return qpos, normalized
