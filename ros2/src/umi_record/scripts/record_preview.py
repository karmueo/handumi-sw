"""以独立进程显示腕部画面与 TCP 坐标，不阻塞原始回合写盘。"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from queue import Empty, Full
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from handumi.visualize.rerun_viewer import ManagedRerunViewer


def _status_markdown(header: dict, saved: int, camera_ok: bool) -> str:
    """显示已保存回合、采集时长、电量和设备状态，分别判断手持与末端相机。"""
    from handumi.tracking.battery import TrackerBatteryStatus, format_battery_status_markdown

    battery = TrackerBatteryStatus(
        percent=header.get("battery_percent"), charging=header.get("charging"),
    )
    duration = header.get("elapsed_s")
    phase, _, detail = header.get("status", "等待状态").partition(" · ")
    progress = f"{phase}　·　已保存 {saved} 个 Episode"
    if duration is not None:
        progress += f"　·　{duration:.1f} s"
    tracking = "追踪正常" if header.get("tracker") is not None else "等待定位"
    wrist_camera = "正常" if camera_ok else "等待画面"
    umi_camera = "等待画面"
    if "umi_camera_ok" in header:
        umi_camera = "正常" if header["umi_camera_ok"] else "画面超时"
    arm = "正常" if header.get("actual_tcp") is not None else "等待反馈"
    gripper = "正常" if header.get("gripper_ok") else "等待反馈"
    lines = [
        progress,
        f"Vive Tracker　{tracking}　·　电量 {format_battery_status_markdown(battery)}",
        f"UMI 相机 {umi_camera}　·　末端相机 {wrist_camera}",
        f"机械臂 {arm}　·　夹爪 {gripper}",
        detail,
    ]
    return "\n\n".join(f"# {line}" for line in lines if line)


def _axes(
    viewer: ManagedRerunViewer, path: str, label: str, color: list[int], *,
    length: float = 0.075, static: bool = False,
) -> None:
    """在局部原点绘制红 X、绿 Y、蓝 Z 三轴，长度单位为米。"""
    viewer.log(f"{path}/axes", viewer.Arrows3D(
        vectors=[[length, 0, 0], [0, length, 0], [0, 0, length]],
        colors=[[235, 90, 85], [90, 230, 110], [90, 170, 255]],
        radii=0.002,
    ), static=static)
    viewer.log(f"{path}/origin", viewer.Points3D(
        [[0, 0, 0]], radii=0.006, colors=[color], labels=[label], show_labels=True,
    ), static=static)


_FOV_Y = math.pi / 3
_REFERENCE_LENGTH = 0.12
# 取景和绘制共用坐标轴长度（米），避免缩放时裁掉旋转后的轴端。
_POSES = (
    ("tracker", "umi/tracker", "Vive Tracker", [190, 145, 255], 0.075),
    ("umi_tcp", "umi/tcp", "手持 TCP", [240, 180, 50], 0.075),
    ("target_tcp", "robot/target", "目标 TCP", [100, 220, 110], 0.055),
    ("actual_tcp", "robot/actual", "实测 TCP", [100, 170, 255], 0.075),
)


def _camera_pose(root: str, header: dict, previous: float) -> tuple:
    """从 (+X, -Y, +Z) 正对参考原点，按可见坐标轴端点计算相机距离（米）。"""
    import numpy as np
    from scipy.spatial.transform import Rotation

    # Rerun 针孔相机按右、下、前排列，世界系正 Z 在画面中朝上。
    forward = np.array([-1.0, 1.0, -1.0]) / math.sqrt(3)
    right = np.array([1.0, 1.0, 0.0]) / math.sqrt(2)
    rotation = np.column_stack((right, np.cross(forward, right), forward))
    points = [np.zeros((1, 3)), np.eye(3) * _REFERENCE_LENGTH]
    for key, path, _, _, length in _POSES:
        pose = header.get(key)
        if pose is None or not path.startswith(f"{root}/"):
            continue
        origin = np.asarray(pose[:3])
        axes = Rotation.from_quat(pose[3:]).as_matrix().T
        points.extend((origin[None, :], origin + axes * length))

    # 正方形视锥内保留 15% 边距。深度随各端点变化，近侧端点需要更多空间。
    projected = np.vstack(points) @ rotation
    extent = np.max(np.abs(projected[:, :2]), axis=1)
    slope = math.tan(_FOV_Y / 2) * 0.85
    fit = float(np.max((extent + 0.01) / slope - projected[:, 2]))
    # 拉远立即覆盖新位置，拉近平滑过渡，避免追踪抖动引起画面跳动。
    distance = max(fit, previous * 0.82 + fit * 0.18)
    return -distance * forward, rotation, distance


def _maximize_viewer(pid: int | None) -> None:
    """使用系统 Python 的 GDK 操作本次窗口，桌面不支持时仍保留预览。"""
    if pid is None or not os.environ.get("DISPLAY"):
        return
    helper = Path(__file__).with_name("maximize_viewer.py")
    try:
        subprocess.run(["/usr/bin/python3", str(helper), str(pid)], check=True, timeout=11)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Rerun 窗口未能自动最大化：{exc}", file=sys.stderr, flush=True)


def _run_preview(updates: Any, stop: Any, parent_pid: int) -> None:
    """以较低 CPU 调度优先级显示末端相机、采集状态和两组 TCP。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # 降低预览子进程的优先级，随后启动的 Viewer 会继承该设置。
    with suppress(OSError):
        os.nice(10)
    try:
        import rerun.blueprint as rrb

        from handumi.visualize.rerun_viewer import open_managed_rerun

        # 仅预览子进程在有 XWayland 时使用 X11，便于按进程号操作窗口。
        if os.environ.get("DISPLAY"):
            os.environ.pop("WAYLAND_DISPLAY", None)
        with open_managed_rerun(
            "umi_ros2_record", use_global=False, memory_limit="512MiB", server_memory_limit="64MiB",
        ) as viewer:
            # 窗口可能等到第一帧绘制才出现，等待窗口时继续发送预览。
            if viewer.process_id is not None:
                threading.Thread(target=_maximize_viewer, args=(viewer.process_id,), daemon=True).start()
            viewer.send_blueprint(
                rrb.Blueprint(
                    rrb.Horizontal(
                        rrb.Vertical(
                            rrb.Spatial2DView(origin="/wrist", name="机械臂末端相机"),
                            rrb.TextDocumentView(origin="/status", name="数采状态"),
                            row_shares=[3, 2],
                        ),
                        rrb.Vertical(
                            rrb.Spatial3DView(
                                origin="/umi", name="桌面 · Vive Tracker · 手持 TCP",
                                eye_controls=rrb.EyeControls3D(tracking_entity="/umi/eye"),
                            ),
                            rrb.Spatial3DView(
                                origin="/robot", name="基座 · 实测 TCP · 目标 TCP",
                                eye_controls=rrb.EyeControls3D(tracking_entity="/robot/eye"),
                            ),
                        ),
                    ),
                    collapse_panels=True,
                )
            )
            for path, label in (("umi", "桌面"), ("robot", "基座 base_link")):
                viewer.log(path, viewer.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
                _axes(viewer, f"{path}/reference", label, [230, 230, 230], length=_REFERENCE_LENGTH, static=True)
                viewer.log(f"{path}/eye", viewer.Pinhole(
                    fov_y=_FOV_Y, aspect_ratio=1.0, image_plane_distance=0.001,
                ), static=True)
            _render_updates(viewer, updates, stop, parent_pid)
    except Exception as exc:
        print(f"Rerun 预览不可用：{exc}", file=sys.stderr, flush=True)


def _render_updates(
    viewer: ManagedRerunViewer, updates: Any, stop: Any, parent_pid: int
) -> None:
    """实时显示腕部画面和采集状态，并按时间轴记录 TCP 位姿。"""
    import cv2
    import numpy as np

    visible_poses: set[str] = set()
    distances = {"umi": 0.0, "robot": 0.0}
    wrist_visible = False
    while not stop.is_set() and os.getppid() == parent_pid:
        try:
            header, jpeg, saved_episodes = updates.get(timeout=0.1)
        except Empty:
            continue
        viewer.set_time("preview", duration=time.monotonic())
        # 解码时将预览宽高降至四分之一，减少送往 Viewer 的未压缩像素。
        frame = None
        if jpeg:
            with suppress(cv2.error):
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        # 静态组件用最新值覆盖上一帧，暂停或拖动时间轴时也能监看实时画面。
        if frame is not None:
            viewer.log("wrist", viewer.Image(frame, color_model="BGR"), static=True)
            wrist_visible = True
        elif wrist_visible:
            viewer.log("wrist", viewer.Clear(recursive=False), static=True)
            wrist_visible = False
        summary = _status_markdown(header, saved_episodes, frame is not None)
        viewer.log("status", viewer.TextDocument(summary, media_type="text/markdown"), static=True)
        for key, path, label, color, length in _POSES:
            pose = header.get(key)
            if pose is None:
                if path in visible_poses:
                    viewer.log(path, viewer.Clear(recursive=True))
                    visible_poses.remove(path)
                continue
            viewer.log(path, viewer.Transform3D(
                translation=pose[:3], quaternion=viewer.Quaternion(xyzw=pose[3:]),
            ))
            if path in visible_poses:
                continue
            _axes(viewer, path, label, color, length=length)
            visible_poses.add(path)
        for root in distances:
            position, rotation, distances[root] = _camera_pose(root, header, distances[root])
            viewer.log(f"{root}/eye", viewer.Transform3D(translation=position, mat3x3=rotation))


class RecordPreview:
    """非阻塞投递 ROS 端采样的预览消息，队列满时丢弃本次预览。"""

    def __init__(self) -> None:
        """启动预览进程并创建一个单元素消息队列。"""
        context = mp.get_context("spawn")
        self._updates = context.Queue(maxsize=1)
        self._stop = context.Event()
        self._process = context.Process(
            target=_run_preview, args=(self._updates, self._stop, os.getpid()), daemon=True,
        )
        self._process.start()

    def update(self, header: dict, jpeg: bytes, saved_episodes: int) -> None:
        """提交本次预览状态及可选 JPEG，绘制较慢时不等待。"""
        if not self._process.is_alive():
            return
        with suppress(Full):
            self._updates.put_nowait((header, jpeg, saved_episodes))

    def close(self) -> None:
        """关闭预览进程，并对停止等待设置上限。"""
        self._stop.set()
        self._process.join(timeout=6)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=2)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
        self._process.close()
        self._updates.cancel_join_thread()
        self._updates.close()
