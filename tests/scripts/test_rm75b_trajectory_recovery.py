"""验证 RM75B 连续回合恢复的区间、原阈值和主要夹爪开合。"""

import json
from argparse import Namespace

import numpy as np
import pytest

from handumi.dataset.jpeg import RIGHT_WRIST
from handumi.scripts.replay import rm75b_trajectory_recovery as recovery


@pytest.mark.parametrize("retains_cycle", [True, False])
@pytest.mark.parametrize("endpoint_result", ["disabled", "rejected", "loses_cycle"])
def test_continuous_crop_retries_earlier_end_preserving_gripper_cycle(monkeypatch, retains_cycle, endpoint_result):
    """端点恢复无法保留动作时继续搜索，候选终点仍须保留主要开合。"""
    args = Namespace(initial_position_tolerance_m=0.005, max_ik_position_error_m=0.020,
                     max_ik_rotation_error_deg=5.0)
    grip = np.array([0.9, 0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9])
    if not retains_cycle:
        grip[5:7] = 0.1
    openings = np.column_stack((np.zeros_like(grip), grip))
    info = {"features": {RIGHT_WRIST: {"dtype": "image"}}, "handumi": {"active_sides": ["right"]}}
    loaded = (np.zeros((len(grip), 16)), 30.0, info, openings)
    calls = []

    def solve_fixed(trial):
        """模拟第 0 帧准备失败，并在后续尝试中报告第 7 帧超差。"""
        if hasattr(trial, "_placement_context"):
            trial._placement_context["ready"] = True
        assert trial.strict_ik and trial._retry_tcp_substeps
        first = trial.start_frame
        end = first + trial.max_frames - 1
        calls.append((first, end))
        if first == 0:
            raise SystemExit(f"{recovery.INITIAL_FIDELITY_FAILURE} frame 0")
        if end >= 7:
            raise SystemExit("IK fidelity threshold exceeded: frame 7")
        count = end - first + 1
        return dict(frame_indices=np.arange(first, end + 1), right_pos_error_m=np.zeros(count),
                    right_rot_error_deg=np.zeros(count))

    monkeypatch.setattr(recovery, "_position_lower_bounds", lambda *_: np.r_[0.01, np.zeros(8)])

    def solve(trial, callback):
        """让测试求解器经过生产代码记录失败帧的回调。"""
        return callback(trial)

    endpoint_attempts = []

    def recover_endpoints(trial):
        """模拟端点恢复找不到安全结果，或得到缺少重新张开的区间。"""
        assert trial.strict_ik
        endpoint_attempts.append(trial._episode_loaded)
        if endpoint_result == "rejected":
            raise SystemExit("IK endpoint crop rejected: synthetic failure")
        return {"frame_indices": np.arange(1, 5)}

    endpoint_solver = None if endpoint_result == "disabled" else recover_endpoints
    if retains_cycle:
        result = recovery.solve_contiguous_trajectory(args, loaded, solve, solve_fixed, recover_endpoints=endpoint_solver)
        assert calls == [(0, 8), (1, 1), (1, 8), (1, 6)]
        assert result["frame_indices"].tolist() == list(range(1, 7))
        metadata = json.loads(result["endpoint_crop_json"].item())
        assert (metadata["source_start_frame_index"], metadata["source_end_frame_index"]) == (1, 6)
    else:
        with pytest.raises(SystemExit, match="没有同时保留主要夹爪开合并通过 IK"):
            recovery.solve_contiguous_trajectory(args, loaded, solve, solve_fixed, recover_endpoints=endpoint_solver)
        assert (1, 6) not in calls
    assert len(endpoint_attempts) == (0 if endpoint_result == "disabled" else 1)
