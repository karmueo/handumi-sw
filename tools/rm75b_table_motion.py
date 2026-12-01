"""从散贴 AprilTag 与实测法兰定位规划腕部视角，经 ROS 整臂围栏执行 MoveJ。"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# 此脚本在 ROS 2 Humble 的 Python 3.10 中运行，只加载仓库的纯光学模块。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from handumi.calibration.robot_table_camera import (
    _Camera, _camera, _detect, _flange_from_camera, _yaml, make_detector,
)
from handumi.calibration.umi import transform


class TagVision:
    """用会话相机模型和登记的实际边长，估计各标签在基座系下的位姿。"""

    def __init__(self, session: Path) -> None:
        """加载相对于会话目录的标定文件，检查两个定位锚点的用途。"""
        cfg = _yaml(session / "config.yaml")
        camera_file = _yaml(session / Path(cfg["wrist_intrinsics"]).expanduser())
        node = camera_file.get("cam0", camera_file)
        self.config = _camera(node, node.get("distortion_model"))
        self.camera = _Camera(self.config)
        self.flange_from_camera = _flange_from_camera(session / Path(cfg["hand_eye"]).expanduser())
        self.family = cfg["tag_family"]
        self.detector = make_detector(self.family)
        self.corners = {}
        tags = cfg["tags"]
        if not isinstance(tags, dict):
            raise ValueError("tags 须为非负整数 ID 到标签配置的映射")
        for key, tag in tags.items():
            if type(key) is not int or key < 0 or tag["role"] not in ("fit", "holdout"):
                raise ValueError("tags 需要非负整数 ID 和 fit 或 holdout 用途")
            size = tag["size_m"]
            if type(size) not in (int, float) or not np.isfinite(size) or size <= 0:
                raise ValueError(f"标签 {key} 的 size_m 需要正有限值")
            self.corners[key] = size / 2 * np.array(
                [[-1., 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])
        if tags.get(0, {}).get("role") != "fit" or (1 in tags and tags[1]["role"] != "holdout"):
            raise ValueError("ID 0 须登记为 fit，登记 ID 1 时须标为 holdout")

    def observe(self, sample: dict, jpeg: bytes) -> dict[int, np.ndarray]:
        """从双回读实测法兰及本帧实际检出的四角求 T_base_tag，舍弃高残差或多解观测。"""
        corners, _ = _detect(jpeg, self.config, self.detector, self.corners)
        base_camera = transform(sample["T_base_flange"]) @ self.flange_from_camera
        poses = {}
        for tag, pixels in corners.items():
            points = self.corners[tag]
            fits = []
            for pose in self.camera.square_candidates(points, pixels):
                camera_points = points @ pose[:3, :3].T + pose[:3, 3]
                delta = self.camera.project(camera_points) - pixels
                rms = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
                if rms <= 1.0:
                    fits.append((rms, pose))
            if not fits:
                continue
            fits.sort(key=lambda item: item[0])
            rms, best = fits[0]
            # 平面 PnP 的双解若同样贴合像素却给出不同法线，不据此规划实机运动。
            if len(fits) > 1 and fits[1][0] - rms < .15:
                other = fits[1][1]
                if np.dot(best[:3, 2], other[:3, 2]) < np.cos(np.deg2rad(8)):
                    continue
            poses[tag] = base_camera @ best
        return poses

    def visible(self, tag: int, camera_from_tag: np.ndarray) -> bool:
        """预测正面四角能落在画面边缘以内，且最短边足以解码该标签。"""
        points = self.corners[tag] @ camera_from_tag[:3, :3].T + camera_from_tag[:3, 3]
        if np.min(points[:, 2]) <= 0 or camera_from_tag[:3, 2] @ camera_from_tag[:3, 3] >= 0:
            return False
        pixels = self.camera.project(points)
        resolution = np.asarray(self.config["resolution"])
        min_side_px = {"tag16h5": 6, "tag25h9": 7, "tag36h10": 8, "tag36h11": 8}[self.family] * 5
        return bool(np.all(pixels >= 30) and np.all(pixels < resolution - 30)
                    and np.min(np.linalg.norm(pixels - np.roll(pixels, 1, axis=0), axis=1)) >= min_side_px)


class _TagCenter:
    """向手眼采样器提供单张标签的中心，局部原点位于黑框中心。"""

    @staticmethod
    def center_point() -> np.ndarray:
        """返回标签系下的光轴瞄准点（米）。"""
        return np.zeros(3)


class TableMotion(TagVision):
    """在驱动连接和围栏保护下搜索并执行能观察指定标签的视角。"""

    def __init__(self, source: Any, session: Path, keepout: Path, *,
                 speed: int = 10, seed: int | None = None) -> None:
        """加载现场围栏及标称 RM75 运动学，建立守护服务、停止和 UDP 状态连接。"""
        super().__init__(session)
        from ament_index_python.packages import get_package_share_directory
        from hand_eye_calibration_macpdata.joint_feedback import FEEDBACK_FRESHNESS_SECONDS
        from hand_eye_calibration_macpdata.keepout import Keepout
        from hand_eye_calibration_macpdata.kinematics import ArmKinematics
        from hand_eye_calibration_macpdata.sampler import SamplerSettings
        from rm_ros_interfaces.srv import GuardedMoveJ
        from std_msgs.msg import Bool, Empty

        if type(speed) is not int or not 1 <= speed <= 50:
            raise ValueError("MoveJ 速度须为 1–50 的整数百分比")
        self.speed = speed
        self.rng = np.random.default_rng(seed)
        self.source = source
        share = Path(get_package_share_directory("hand_eye_calibration_macpdata"))
        self.kinematics = ArmKinematics.from_urdf(share / "assets/rm_75_kinematic.urdf")
        self.keepout = Keepout.load(keepout, self.kinematics)
        self.settings = SamplerSettings(distance_m=(.28, .35), tilt_deg=(10., 35.),
                                        roll_deg=20., target_jitter_m=0., keepout=self.keepout)
        self.guard = source.node.create_client(GuardedMoveJ, "/rm_driver/guarded_movej_inside")
        self.request_type = GuardedMoveJ.Request
        self.empty_type = Empty
        self.stop_command = source.node.create_publisher(Empty, "/rm_driver/move_stop_cmd", 10)
        self.udp_at = None
        self.freshness = FEEDBACK_FRESHNESS_SECONDS
        self.connection = ""
        source.node.create_subscription(Bool, "/rm_driver/udp_feedback_valid", self._udp, 1)

    def _udp(self, msg: Any) -> None:
        """记录最近一次有效驱动 UDP 回报的单调时钟；失效回报立即清除。"""
        self.udp_at = time.monotonic() if msg.data else None

    def _spin(self, timeout: float) -> None:
        """在唯一的 ROS 执行线程中接收反馈。"""
        if not self.source.ros.ok():
            raise RuntimeError("ROS 已停止")
        self.source.ros.spin_once(self.source.node, timeout_sec=timeout)

    def _feedback_ready(self) -> bool:
        """确认驱动报告 UDP 有效，同时关节源时标没有过期。"""
        return (self.udp_at is not None and time.monotonic() - self.udp_at <= self.freshness
                and bool(self.source.joints)
                and 0 <= self.source.now() - self.source.joints[-1][0] <= self.freshness * 1e9
                and np.isfinite(self.source.joints[-1][1]).all())

    def _start_joints(self, poll: Callable[[], None]) -> np.ndarray:
        """等到关节反馈新鲜且驱动的停止话题、守护服务都已连接，再复制本段实际起点。"""
        deadline = time.monotonic() + 3
        while True:
            poll()
            self._spin(.01)
            if (self._feedback_ready() and self.guard.service_is_ready()
                    and self.stop_command.get_subscription_count() > 0):
                return np.array(self.source.joints[-1][1], dtype=float)
            if time.monotonic() > deadline:
                raise RuntimeError("运动前反馈或保护接口未就绪，请检查 UDP、停止话题及 guarded_movej_inside")

    def plan(self, tag_id: int, base_tag: np.ndarray, reference_flange: np.ndarray,
             previous: list[np.ndarray], *, poll: Callable[[], None]) -> np.ndarray:
        """在标签同侧球冠上随机采样相机光心，返回通过整段路径预检的七轴弧度。"""
        from hand_eye_calibration_macpdata.sampler import PlanContext, check_reachable, sample_camera_pose

        start = self._start_joints(poll)
        reason = self.keepout.check(start, start)
        if reason:
            raise RuntimeError(f"当前机械臂不在允许范围：{reason}")
        reference_camera = transform(reference_flange) @ self.flange_from_camera
        context = PlanContext(transform(base_tag), self.flange_from_camera, reference_camera, previous)
        # 沿参考图中确实可见的方向瞄准，即使夹爪遮住画面中央也能保持标签的像面位置。
        reference_ray = (np.linalg.inv(reference_camera) @ base_tag)[:3, 3]
        if reference_ray[2] <= 0:
            raise ValueError(f"参考图中 ID {tag_id} 缺少正深度")
        settings = replace(self.settings, aim_direction=tuple(reference_ray / np.linalg.norm(reference_ray)))
        camera_from_flange = np.linalg.inv(self.flange_from_camera)
        accepted = 0
        best_score = -np.inf
        best = None
        reason = "标签投影超出可见范围或姿态缺少区分度"
        for _ in range(self.settings.max_tries):
            poll()
            self._spin(0.)
            base_camera = sample_camera_pose(context, _TagCenter, self.rng, settings)
            if not self.visible(tag_id, np.linalg.inv(base_camera) @ base_tag):
                continue
            flange = base_camera @ camera_from_flange
            joints, rejection = check_reachable(self.kinematics, flange, start, self.settings)
            if joints is None:
                reason = rejection
                continue
            novelty = min((Rotation.from_matrix(flange[:3, :3].T @ pose[:3, :3]).magnitude()
                           for pose in previous), default=np.pi)
            score = novelty - self.settings.joint_distance_weight * np.linalg.norm(joints - start)
            if score > best_score:
                best_score, best = score, joints
            accepted += 1
            if accepted >= self.settings.candidate_count:
                break
        if best is None:
            raise ValueError(f"找不到观察 ID {tag_id} 的可达视角：{reason}")
        return best

    def stop(self) -> None:
        """向 RM 驱动发立即停止命令。"""
        self.stop_command.publish(self.empty_type())

    def _result(self, future: Any) -> Any:
        """读取本次守护请求的最终确认，保留后续请求须核验的驱动连接标识。"""
        result = future.result()
        if result is None or result.motion_state_unknown:
            raise RuntimeError(f"无法确认机械臂已停止：{getattr(result, 'reason', '无服务结果')}")
        if result.connection_id:
            self.connection = result.connection_id
        return result

    def _await_move(self, future: Any, poll: Callable[[], None]) -> None:
        """等待到位并处理暂停；所有中断均请求停机且等待原服务确认。"""
        deadline = time.monotonic() + 60.
        try:
            while not future.done():
                poll()
                self._spin(.02)
                if time.monotonic() >= deadline or not self._feedback_ready():
                    raise RuntimeError("运动等待超时或 UDP 关节反馈失效")
            result = self._result(future)
            if not result.success:
                raise RuntimeError(f"受保护 MoveJ 失败：{result.reason}")
        except BaseException:
            try:
                self.stop()
                deadline = time.monotonic() + 3.
                while not future.done() and time.monotonic() < deadline:
                    self._spin(.02)
                if not future.done():
                    raise RuntimeError("未收到受保护 MoveJ 的最终结果")
                self._result(future)
            except BaseException as exc:
                raise RuntimeError(f"无法确认机械臂已停止，请检查驱动后重启：{exc}") from exc
            raise

    def move(self, joints: np.ndarray, *, poll: Callable[[], None]) -> None:
        """从最新关节角重新检查全路径，串行下发一个受保护的低速 MoveJ。"""
        start = self._start_joints(poll)
        if (not self.kinematics.within_limits(joints, self.settings.joint_limit_margin_rad)
                or np.max(np.abs(joints - start)) > self.settings.max_joint_step_rad):
            raise ValueError("目标不符合关节限位或单次 MoveJ 步长")
        reason = self.keepout.check(start, joints)
        if reason:
            raise ValueError(f"发送前围栏复检未通过：{reason}")
        poll()
        self._spin(0.)
        if not self._feedback_ready():
            raise RuntimeError("发送前关节反馈过期")
        request = self.request_type()
        request.minimum = self.keepout.minimum.tolist()
        request.maximum = self.keepout.maximum.tolist()
        request.base_from_world = self.keepout.pose.tolist()
        request.install_deg = self.keepout.install.tolist()
        request.tool_name = self.keepout.tool_name
        request.spheres = self.keepout.tool.flatten().tolist()
        request.start_rad = start.tolist()
        request.target_rad = np.asarray(joints).tolist()
        request.speed = self.speed
        request.timeout_seconds = 60.
        request.connection_id = self.connection
        request.issued = self.source.node.get_clock().now().to_msg()
        try:
            future = self.guard.call_async(request)
        except BaseException as exc:
            self.stop()
            raise RuntimeError("发送受保护 MoveJ 异常，已请求停止，请检查驱动后重启") from exc
        self._await_move(future, poll)
