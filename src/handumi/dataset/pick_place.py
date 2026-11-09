"""根据桌面系 TCP 和夹爪开度识别单次抓取放置动作。"""

from dataclasses import dataclass
from math import ceil

import numpy as np


@dataclass(frozen=True)
class PickPlaceConfig:
    """动作检测阈值，距离单位为米，时间单位为秒。"""

    min_aperture_change: float = 0.12
    min_lift_m: float = 0.03
    min_xy_distance_m: float = 0.05
    stable_seconds: float = 0.15


def _events(opening, low, high, stable_frames):
    """按迟滞阈值确认开合状态，记录每次状态切换的首帧。"""
    state = candidate = None
    count = 0
    for frame, value in enumerate(opening):
        observed = None
        if value <= low:
            observed = "closed"
        elif value >= high:
            observed = "open"
        if observed is None or observed == state:
            candidate, count = None, 0
            continue
        if observed != candidate:
            candidate, count = observed, 0
        count += 1
        if count == stable_frames:
            state = observed
            yield state, frame - stable_frames + 1


def _sustained_height(heights, stable_frames):
    """返回连续指定帧数都能达到的最高高度，区间太短时返回空值。"""
    if len(heights) < stable_frames:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(heights, stable_frames)
    return float(windows.min(axis=1).max())


def detect_pick_place(
    tcp: np.ndarray,
    opening: np.ndarray,
    *,
    fps: float,
    config: PickPlaceConfig,
) -> dict:
    """用已核验的逐帧 TCP 和夹爪数据判定动作，返回结果与事件证据。"""
    stable_frames = ceil(config.stable_seconds * fps)
    closed_ref, open_ref = map(float, np.quantile(opening, [0.1, 0.9]))
    change = open_ref - closed_ref
    low = open_ref - 0.7 * change
    high = open_ref - 0.3 * change
    result = {
        "status": "rejected",
        "reasons": [],
        "events": [],
        "metrics": {
            "aperture_change": change,
            "close_threshold": low,
            "open_threshold": high,
        },
    }
    if change < config.min_aperture_change:
        result["reasons"] = ["insufficient_aperture_change"]
        return result

    events = list(_events(opening, low, high, stable_frames))
    result["events"] = [
        {"state": state, "frame_index": frame, "tcp_z_m": float(tcp[frame, 2])}
        for state, frame in events
    ]
    states = [state for state, _ in events]
    if states.count("closed") >= 2:
        result.update(status="needs_review", reasons=["multiple_closures"])
        return result
    if states != ["open", "closed", "open"]:
        result["reasons"] = ["incomplete_cycle"]
        return result

    _, close, release = (frame for _, frame in events)
    z = tcp[:, 2]
    carry_base = max(z[close], z[release])
    carry = _sustained_height(z[close + 1 : release] - carry_base, stable_frames)
    departure = _sustained_height(z[release + 1 :] - z[release], stable_frames)
    distance = float(np.linalg.norm(tcp[release, :2] - tcp[close, :2]))
    result["metrics"].update(
        carry_lift_m=carry, departure_lift_m=departure, xy_distance_m=distance
    )
    reasons = result["reasons"]
    if carry is None or carry < config.min_lift_m:
        reasons.append("insufficient_carry_height")
    if distance < config.min_xy_distance_m:
        reasons.append("insufficient_xy_displacement")
    if departure is None or departure < config.min_lift_m:
        reasons.append("insufficient_departure_height")
    if not reasons:
        result["status"] = "accepted"
    return result
