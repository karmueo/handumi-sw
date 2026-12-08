"""The canonical joint vector must survive a round trip back to URDF qpos.

``handumi replay-joints`` renders a converted dataset by inverting the
projection ``handumi convert`` applied, so anything the inverse loses shows up
as a robot that does not stand where the dataset says it does.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from handumi.dataset.canonical import (
    canonical_gripper_mode,
    canonical_joint_layout,
    canonicalize_joint_trajectory,
    expand_canonical_trajectory,
    resolve_canonical_layout,
)
from handumi.robots.registry import load_embodiment

EMBODIMENTS = ("piper", "openarmv1", "rm75b")


@pytest.fixture(scope="module", params=EMBODIMENTS)
def runtime(request):
    return load_embodiment(request.param)


def _arm_and_finger_indices(runtime) -> tuple[list[int], list[int]]:
    layout = canonical_joint_layout(runtime)
    arm = [
        index
        for index, side in zip(layout.indices, layout.gripper_sides, strict=True)
        if side is None and index is not None
    ]
    fingers = sorted(
        finger.index
        for side_fingers in (runtime.finger_joints or {}).values()
        for finger in side_fingers
    )
    return arm, fingers


def _sample(runtime, frames: int = 16) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    nq = len(runtime.joint_names)
    qpos = np.tile(np.asarray(runtime.config.home_q, dtype=np.float32), (frames, 1))
    arm, _ = _arm_and_finger_indices(runtime)
    qpos[:, arm] += rng.uniform(-0.4, 0.4, size=(frames, len(arm))).astype(np.float32)
    assert qpos.shape[1] == nq
    normalized = rng.uniform(0.0, 1.0, size=(frames, 2)).astype(np.float32)
    # set_finger_positions is what replay writes, so start from its output.
    for frame in range(frames):
        runtime.set_finger_positions(
            qpos[frame], {"left": float(normalized[frame, 0]), "right": float(normalized[frame, 1])}
        )
    return qpos, normalized


def test_arm_joints_round_trip_exactly(runtime) -> None:
    qpos, normalized = _sample(runtime)
    canonical = canonicalize_joint_trajectory(
        qpos, runtime=runtime, gripper_normalized=normalized
    )
    restored, _ = expand_canonical_trajectory(canonical, runtime=runtime)
    arm, _ = _arm_and_finger_indices(runtime)
    # Arm columns are copied, never rescaled: any drift here is a layout bug.
    np.testing.assert_array_equal(restored[:, arm], qpos[:, arm])


def test_gripper_survives_the_width_round_trip(runtime) -> None:
    qpos, normalized = _sample(runtime)
    canonical = canonicalize_joint_trajectory(
        qpos, runtime=runtime, gripper_normalized=normalized
    )
    restored, restored_normalized = expand_canonical_trajectory(
        canonical, runtime=runtime
    )
    _, fingers = _arm_and_finger_indices(runtime)
    if not fingers:
        pytest.skip(f"{runtime.name} declares no gripper joints")
    if not any(side is not None for side in canonical_joint_layout(runtime).gripper_sides):
        pytest.skip(f"{runtime.name} keeps gripper opening outside the canonical vector")
    # Conversion stores a physical width, so the opening passes through
    # normalized * max_width and back in float32 rather than being copied.
    for side_index, side in enumerate(("left", "right")):
        if not runtime.finger_joints.get(side):
            continue
        np.testing.assert_allclose(
            restored_normalized[:, side_index], normalized[:, side_index], atol=1e-6
        )
    np.testing.assert_allclose(restored[:, fingers], qpos[:, fingers], atol=1e-7)


def test_independent_opening_override_restores_fingers(runtime) -> None:
    """独立开度列覆盖规范列默认值时，展开结果同步更新双指。"""
    qpos, normalized = _sample(runtime)
    canonical = canonicalize_joint_trajectory(
        qpos, runtime=runtime, gripper_normalized=normalized
    )
    override = np.clip(normalized[::-1] * 1.3 - 0.1, 0.0, 1.0)
    restored, restored_normalized = expand_canonical_trajectory(
        canonical, runtime=runtime, gripper_normalized=override
    )
    _, fingers = _arm_and_finger_indices(runtime)
    np.testing.assert_allclose(restored_normalized, override, atol=1e-7)
    if not fingers:
        pytest.skip(f"{runtime.name} declares no gripper joints")
    for side_index, side in enumerate(("left", "right")):
        for finger in runtime.finger_joints.get(side, ()):
            expected = finger.closed_value + override[:, side_index] * (
                finger.open_value - finger.closed_value
            )
            np.testing.assert_allclose(
                restored[:, finger.index], expected, atol=1e-7
            )
    default, default_normalized = expand_canonical_trajectory(
        canonical, runtime=runtime
    )
    layout = canonical_joint_layout(runtime)
    if any(side is not None for side in layout.gripper_sides):
        np.testing.assert_allclose(default[:, fingers], qpos[:, fingers], atol=1e-7)
    else:
        # 没有宽度列时，未提供独立开度就沿用 home 的真实夹指姿态。
        np.testing.assert_allclose(
            default[:, fingers],
            np.tile(runtime.home_q()[fingers], (len(default), 1)),
            atol=1e-7,
        )
        for side_index, side in enumerate(("left", "right")):
            if runtime.finger_joints.get(side):
                np.testing.assert_allclose(default_normalized[:, side_index], 1.0)


def test_rm75b_uses_eight_dim_normalized_layout_and_supports_legacy_seven_axis() -> None:
    """RM75B 规范列为七轴加右侧归一化开度，同时支持显式七轴旧布局回放。"""
    runtime = load_embodiment("rm75b")
    layout = canonical_joint_layout(runtime)
    assert layout.size == 8
    assert layout.names == [f"joint{index}.pos" for index in range(1, 8)] + [
        "right_gripper.normalized"
    ]
    assert layout.gripper_sides == [None] * 7 + ["right"]
    assert layout.gripper_modes == [None] * 7 + ["normalized"]

    arm = np.tile(runtime.home_q()[:7], (3, 1)).astype(np.float32)
    openings = np.asarray([[1.0, 1.0], [0.5, 0.5], [0.0, 0.0]], dtype=np.float32)
    canonical_8 = np.column_stack([arm, openings[:, 1]]).astype(np.float32)
    restored, restored_normalized = expand_canonical_trajectory(
        canonical_8, runtime=runtime
    )
    np.testing.assert_array_equal(restored[:, :7], arm)
    np.testing.assert_allclose(restored_normalized[:, 1], openings[:, 1], atol=1e-7)
    expected_travel = 0.018134 * (1.0 - openings[:, 1])
    np.testing.assert_allclose(restored[:, 7], expected_travel, atol=1e-7)
    np.testing.assert_allclose(restored[:, 8], expected_travel, atol=1e-7)
    repacked = canonicalize_joint_trajectory(
        restored, runtime=runtime, gripper_normalized=openings
    )
    assert repacked.shape == (3, 8)
    np.testing.assert_allclose(repacked, canonical_8, atol=1e-7)

    # 显式使用无夹爪列布局可兼容历史七轴数据。
    legacy_layout = canonical_joint_layout(runtime, gripper_mode="none")
    assert legacy_layout.size == 7
    qpos_legacy, norm_legacy = expand_canonical_trajectory(
        arm, runtime=runtime, layout=legacy_layout
    )
    np.testing.assert_array_equal(qpos_legacy[:, :7], arm)
    np.testing.assert_allclose(
        qpos_legacy[:, 7:], np.tile(runtime.home_q()[7:], (3, 1)), atol=1e-7
    )
    np.testing.assert_allclose(norm_legacy[:, 1], 1.0, atol=1e-7)


def test_no_width_layout_preserves_non_open_home() -> None:
    """无夹爪列时保留 home 的真实夹指位置，并如实报告其开度。"""
    runtime = load_embodiment("rm75b")
    home = runtime.config.home_q.copy()
    home[7:] = [0.006, 0.003]
    runtime = replace(
        runtime,
        config=replace(
            runtime.config,
            home_q=home,
            home_poses={runtime.config.default_home_pose: home},
            canonical_gripper_column="none",
        ),
    )
    canonical = np.tile(home[:7], (2, 1)).astype(np.float32)
    qpos, normalized = expand_canonical_trajectory(canonical, runtime=runtime)
    np.testing.assert_allclose(
        qpos[:, 7:], np.tile(home[7:], (2, 1)), atol=1e-7
    )
    fractions = [
        (home[index] - 0.018134) / (0.0 - 0.018134) for index in (7, 8)
    ]
    np.testing.assert_allclose(normalized[:, 1], np.mean(fractions), atol=1e-7)


def test_expansion_rejects_a_foreign_layout(runtime) -> None:
    layout = canonical_joint_layout(runtime)
    wrong = np.zeros((4, layout.size + 1), dtype=np.float32)
    with pytest.raises(ValueError, match="canonical columns"):
        expand_canonical_trajectory(wrong, runtime=runtime)


def test_replacing_canonical_gripper_column_syncs_legacy_flag() -> None:
    """仅修改 canonical_gripper_column 即可生效，且旧布尔属性同步更新。"""
    runtime = load_embodiment("rm75b")
    assert runtime.config.canonical_gripper_width_column is False
    width_cfg = replace(runtime.config, canonical_gripper_column="width_m")
    assert width_cfg.canonical_gripper_width_column is True
    width_runtime = replace(runtime, config=width_cfg)
    assert canonical_gripper_mode(width_runtime) == "width_m"
    assert canonical_joint_layout(width_runtime).names[-1] == "right_gripper.width_m"


def test_canonical_gripper_mode_rejects_invalid_values() -> None:
    """非法夹爪列模式应显式抛出 ValueError。"""
    runtime = load_embodiment("rm75b")
    bad_runtime = replace(
        runtime,
        config=replace(runtime.config, canonical_gripper_column="invalid"),
    )
    with pytest.raises(ValueError, match="Unsupported canonical_gripper_column"):
        canonical_gripper_mode(bad_runtime)
    with pytest.raises(ValueError, match="Unsupported canonical gripper mode"):
        canonical_joint_layout(runtime, gripper_mode="invalid")


def test_resolve_canonical_layout_checks_recorded_names() -> None:
    """同维或七轴数据若声明了列名，应核对夹爪模式并拒绝不匹配的列名。"""
    runtime = load_embodiment("rm75b")
    eight_col = np.zeros((2, 8), dtype=np.float32)
    width_names = [f"joint{i}.pos" for i in range(1, 8)] + ["right_gripper.width_m"]
    width_layout = resolve_canonical_layout(
        runtime,
        eight_col,
        {"features": {"observation.state": {"names": width_names}}},
    )
    assert width_layout.gripper_modes[-1] == "width_m"

    wrong_eight_names = [f"joint{i}.pos" for i in range(1, 8)] + ["other.pos"]
    with pytest.raises(ValueError, match="do not match canonical layout"):
        resolve_canonical_layout(
            runtime,
            eight_col,
            {"features": {"observation.state": {"names": wrong_eight_names}}},
        )

    seven_col = np.zeros((2, 7), dtype=np.float32)
    wrong_seven_names = [f"other{i}.pos" for i in range(1, 8)]
    with pytest.raises(ValueError, match="Expected 8 joint columns"):
        resolve_canonical_layout(
            runtime,
            seven_col,
            {"features": {"observation.state": {"names": wrong_seven_names}}},
        )
