"""在 Rerun 回放中绘制录制参考系、Tracker 和工具中心点。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from handumi.config import dataset_active_sides
from handumi.dataset.raw import (
    HANDUMI_RAW_STATE_NAMES,
    HANDUMI_RAW_STATE_SIZE,
    HANDUMI_STATE_SEMANTICS,
    LEFT_POSE_SLICE,
    RIGHT_POSE_SLICE,
    TRACKING_VALIDITY_NAMES,
)
from handumi.robots.utils import IDENTITY_POSE7, pose_mul

if TYPE_CHECKING:
    import rerun as rr
    import rerun.blueprint as rrb

# 参考系和各手的位姿实体均位于这一 3D 视图的根节点下。
_TRACKING_ORIGIN = "/tracking"
_WORKSPACE_LABELS = {
    "table": "Table",
    "libsurvive_world": "libsurvive world",
    "hmd_recentered": "HMD-recentered workspace",
}


@dataclass(frozen=True)
class _TrackedSide:
    """存放单侧位姿的数据源以及可选的 Tracker 到 TCP 标定（米、xyzw）。"""

    name: str
    state_slice: slice
    tracked_key: str | None
    pose_valid_index: int | None
    tcp_key: str | None
    tracker_from_tcp: np.ndarray | None


@dataclass(frozen=True)
class TrackingView:
    """定义录制参考系和回放时需要绘制的各侧 Tracker、TCP。"""

    workspace_label: str
    sides: tuple[_TrackedSide, ...]
    validity_size: int

    def create_view(self, state_stats: Mapping[str, Any]) -> rrb.Spatial3DView:
        """用参考原点和录制的 Tracker 位置范围初始化三维取景。"""
        import rerun.blueprint as rrb

        minimum = _finite_vector(state_stats.get("min"), HANDUMI_RAW_STATE_SIZE)
        maximum = _finite_vector(state_stats.get("max"), HANDUMI_RAW_STATE_SIZE)
        eye = None
        if minimum is not None and maximum is not None:
            positions = [np.zeros(3)]
            for side in self.sides:
                positions.extend((minimum[side.state_slice][:3], maximum[side.state_slice][:3]))
            lower = np.min(positions, axis=0)
            upper = np.max(positions, axis=0)
            target = (lower + upper) / 2
            # 最小取景尺度为 0.35 米，为 TCP 偏移、三轴和原点标签留白。
            scale = max(float(np.linalg.norm(upper - lower)), 0.35)
            eye = rrb.EyeControls3D(
                position=target + scale * np.array([0.66, -0.9, 0.54]),
                look_target=target,
                eye_up=[0, 0, 1],
            )
        return rrb.Spatial3DView(
            origin=_TRACKING_ORIGIN,
            name="Tracking poses",
            line_grid=False,
            background=rrb.Background(color=[23, 25, 29, 255]),
            eye_controls=eye,
        )

    def log_reference(self, stream: rr.RecordingStream) -> None:
        """在当前回合的 .rrd 中写入静态参考系和原点标签。"""
        import rerun as rr

        stream.log(_TRACKING_ORIGIN, rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        _log_pose(
            stream,
            f"{_TRACKING_ORIGIN}/reference",
            IDENTITY_POSE7,
            self.workspace_label,
            0.12,
            (230, 230, 230),
            static=True,
        )

    def log_sample(
        self,
        stream: rr.RecordingStream,
        state: np.ndarray | None,
        read_field: Callable[[str], Any],
    ) -> None:
        """在调用方设置的帧时刻写入位姿，清除当前帧无效的标记。"""
        validity = _finite_vector(read_field("observation.valid"), self.validity_size)
        for side in self.sides:
            tracked = _finite_vector(read_field(side.tracked_key), 1) if side.tracked_key else None
            valid = (side.tracked_key is None or (tracked is not None and tracked[0] == 1)) and (
                side.pose_valid_index is None
                or (validity is not None and validity[side.pose_valid_index] == 1)
            )
            tracker = _checked_pose(state[side.state_slice]) if valid and state is not None else None
            path = f"{_TRACKING_ORIGIN}/{side.name}"
            label = side.name.capitalize()
            _log_pose(stream, f"{path}/tracker", tracker, f"{label} Tracker", 0.06, (255, 190, 50))

            if side.tcp_key is not None:
                tcp = _checked_pose(read_field(side.tcp_key)) if valid else None
            elif side.tracker_from_tcp is not None:
                tcp = pose_mul(tracker, side.tracker_from_tcp) if tracker is not None else None
            else:
                continue
            _log_pose(stream, f"{path}/tcp", tcp, f"{label} TCP", 0.08, (80, 220, 255))


def resolve_tracking_view(
    features: Mapping[str, Any], metadata: Mapping[str, Any]
) -> TrackingView | None:
    """通过原始状态布局识别采集数据，并解析各侧的跟踪和 TCP 特征。"""
    state = features.get("observation.state", {})
    if state.get("shape") not in ((HANDUMI_RAW_STATE_SIZE,), [HANDUMI_RAW_STATE_SIZE]):
        return None
    semantics = metadata.get("state_semantics")
    names = state.get("names")
    if semantics is None or names is not None:
        if names not in (HANDUMI_RAW_STATE_NAMES, list(HANDUMI_RAW_STATE_NAMES)):
            return None
    if semantics not in (None, HANDUMI_STATE_SEMANTICS):
        return None

    calibration = metadata.get("controller_tcp_calibration")
    if isinstance(calibration, dict) and calibration.get("applied_to_state") is True:
        return None
    try:
        active_sides = dataset_active_sides(dict(metadata))
    except (TypeError, ValueError):
        return None

    workspace = metadata.get("tracking_workspace")
    workspace_label = _WORKSPACE_LABELS.get(str(workspace), "Recording workspace")
    validity_feature = features.get("observation.valid", {})
    validity_names = validity_feature.get("names")
    if validity_names is None and validity_feature.get("shape") in (
        (len(TRACKING_VALIDITY_NAMES),), [len(TRACKING_VALIDITY_NAMES)]
    ):
        validity_names = TRACKING_VALIDITY_NAMES
    if not isinstance(validity_names, (list, tuple)):
        validity_names = ()

    tcp_metadata = metadata.get("tcp_pose")
    sides = []
    for side in active_sides:
        tracked_key = f"observation.tracking.{side}_tracked"
        pose_valid = f"{side}_pose_valid"
        tcp_key = f"observation.tracking.{side}_tcp_pose"
        mismatched_frame = (
            isinstance(tcp_metadata, dict)
            and tcp_metadata.get("feature") == tcp_key
            and tcp_metadata.get("frame") not in (None, workspace)
        )
        has_tcp = features.get(tcp_key, {}).get("shape") in ((7,), [7]) and not mismatched_frame
        sides.append(
            _TrackedSide(
                name=side,
                state_slice=LEFT_POSE_SLICE if side == "left" else RIGHT_POSE_SLICE,
                tracked_key=tracked_key if tracked_key in features else None,
                pose_valid_index=validity_names.index(pose_valid) if pose_valid in validity_names else None,
                tcp_key=tcp_key if has_tcp else None,
                tracker_from_tcp=None if has_tcp else _calibrated_offset(calibration, side),
            )
        )
    return TrackingView(workspace_label, tuple(sides), len(validity_names))


def _calibrated_offset(calibration: Any, side: str) -> np.ndarray | None:
    """读取数据集内嵌的单侧 Tracker 到 TCP 变换（米、xyzw）。"""
    if not isinstance(calibration, dict):
        return None
    transforms = calibration.get("controller_to_gripper_tcp", calibration)
    transform = transforms.get(side) if isinstance(transforms, dict) else None
    if not isinstance(transform, dict):
        return None
    position = _finite_vector(transform.get("position"), 3)
    quaternion = _finite_vector(transform.get("quaternion"), 4)
    if position is None or quaternion is None:
        return None
    return _checked_pose(np.concatenate((position, quaternion)))


def _finite_vector(value: Any, size: int) -> np.ndarray | None:
    """将数据集列值转成指定长度的有限向量，兼容单个标量。"""
    try:
        vector = np.atleast_1d(np.asarray(value, dtype=np.float64))
    except (TypeError, ValueError, OverflowError):
        return None
    return vector if vector.shape == (size,) and np.isfinite(vector).all() else None


def _checked_pose(value: Any) -> np.ndarray | None:
    """校验位置和四元数，返回米和归一化 xyzw 表示的位姿。"""
    pose = _finite_vector(value, 7)
    if pose is None:
        return None
    norm = np.linalg.norm(pose[3:])
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    result = pose.copy()
    result[3:] /= norm
    return result


def _log_pose(
    stream: rr.RecordingStream,
    path: str,
    pose: np.ndarray | None,
    label: str,
    axis_length_m: float,
    color: tuple[int, int, int],
    *,
    static: bool = False,
) -> None:
    """绘制局部三轴及原点标签，轴长用米表示。无效时清除当前实体。"""
    import rerun as rr

    if pose is None:
        stream.log(path, rr.Clear(recursive=False))
        return
    stream.log(
        path,
        rr.Transform3D(translation=pose[:3], quaternion=pose[3:]),
        rr.TransformAxes3D(axis_length_m),
        rr.Points3D([[0, 0, 0]], radii=0.005, colors=[color], labels=[label], show_labels=True),
        static=static,
    )
