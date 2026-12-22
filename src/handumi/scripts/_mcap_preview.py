"""为 ``handumi mcap`` 提供 Rerun 预览封装与自动降级启动逻辑。"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

import cv2
import numpy as np

from handumi.tracking.base import ControllerPairSample
from handumi.visualize.rerun_viewer import (
    pick_free_port,
    register_viewer_process,
    resolve_rerun_executable,
    terminate_viewer_process,
    wait_viewer_ready,
)


def status_heading(text: str) -> str:
    """合并换行并转义 Markdown 控制字符，将状态行格式化为一级标题。"""
    text = " ".join(text.splitlines())
    for char in "\\`*_{}[]<>()#!|":
        text = text.replace(char, "\\" + char)
    return f"# {text}"


def encode_jpeg(rgb_image: np.ndarray, quality: int) -> bytes:
    """将 RGB 图像数组编码为 JPEG 字节流。"""
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(
        ".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    if not ok:
        raise RuntimeError("JPEG 图像编码失败")
    return encoded.tobytes()


def _resize_preview(image: np.ndarray, max_width: int) -> np.ndarray:
    """按像素宽度上限等比例缩小预览图，保持输入通道顺序。"""
    height, width = image.shape[:2]
    if width > max_width > 0:
        size = (max_width, max(1, round(height * max_width / width)))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image


def decode_mjpeg_preview(jpeg: bytes, width: int, max_width: int = 640) -> np.ndarray | None:
    """按相机宽度（像素）选择解码倍率，返回等比例缩小的 RGB 预览，坏帧返回 None。"""
    mode = cv2.IMREAD_REDUCED_COLOR_2 if width >= 2 * max_width else cv2.IMREAD_COLOR
    try:
        bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), mode)
        if bgr is None:
            return None
        bgr = _resize_preview(bgr, max_width)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except cv2.error:
        return None


class RerunMcapViewer:
    """封装 Rerun 记录流与本地 Viewer 子进程，并在退出时同步关闭显示窗口。"""

    def __init__(
        self,
        stream: Any,
        rr: Any,
        process: subprocess.Popen[bytes] | None = None,
    ) -> None:
        self._stream = stream
        self._rr = rr
        self._process = process
        self._tracker_children_logged = False

    def set_time(self, timeline: str, *, duration_s: float) -> None:
        """设置预览时间轴。"""
        self._stream.set_time(timeline, duration=duration_s)

    def init_scene(self) -> None:
        """初始化 libsurvive 世界参考系三轴与取景边界，并预热图像和位姿序列化器。"""
        rr = self._rr
        self._stream.log("tracking", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        self._stream.log(
            "tracking/world/axes",
            rr.Arrows3D(
                origins=[[0, 0, 0]] * 3,
                vectors=[[0.12, 0, 0], [0, 0.12, 0], [0, 0, 0.12]],
                colors=[[230, 80, 80], [80, 210, 100], [80, 150, 255]],
            ),
            static=True,
        )
        bounds = [
            [x * 0.75, y * 0.75, z * 0.4]
            for x in (-1, 1)
            for y in (-1, 1)
            for z in (-1, 1)
        ]
        self._stream.log(
            "tracking/bounds",
            rr.Points3D(bounds, colors=[[128, 100, 100, 90]] * 8, radii=0.004),
            static=True,
        )
        # 在启动采集前完成一次 PyArrow 类型预热，避免首帧预览抢占 Tracker 线程 GIL。
        rr.TextDocument("init", media_type="text/markdown")
        rr.Transform3D(translation=[0, 0, 0], rotation=rr.Quaternion(xyzw=[0, 0, 0, 1]))
        rr.Image(np.zeros((2, 2, 3), dtype=np.uint8))

    def log_frame(
        self,
        *,
        stamp_ns: int,
        image: np.ndarray | None,
        pose_sample: ControllerPairSample | None,
        status_markdown: str,
        jpeg_bytes: bytes | None = None,
    ) -> None:
        """更新相机画面、位姿和状态，MCAP 使用 RGB 图像，UMI 原始采集沿用 JPEG。"""
        rr = self._rr
        self.set_time("capture", duration_s=stamp_ns / 1e9)
        if image is not None:
            # 直接发送像素，避免 Rerun 在每次切帧时等待 JPEG 解码。
            self._stream.log("camera", rr.Image(_resize_preview(image, 640)))
        elif jpeg_bytes is not None:
            # 相机画面必须按时间轴记录，避免 Rerun 将其当作静态实体缓存导致预览画面停滞。
            self._stream.log(
                "camera",
                rr.EncodedImage(contents=jpeg_bytes, media_type="image/jpeg"),
            )
        if pose_sample is not None and pose_sample.right_tracked:
            pose = pose_sample.right_device_controller_pose
            self._stream.log(
                "tracking/tracker",
                rr.Transform3D(
                    translation=pose[:3],
                    rotation=rr.Quaternion(xyzw=pose[3:]),
                ),
            )
            if not self._tracker_children_logged:
                self._stream.log(
                    "tracking/tracker/axes",
                    rr.Arrows3D(
                        origins=[[0, 0, 0]] * 3,
                        vectors=[[0.08, 0, 0], [0, 0.08, 0], [0, 0, 0.08]],
                        colors=[[255, 90, 90], [90, 230, 110], [90, 170, 255]],
                    ),
                )
                self._stream.log(
                    "tracking/tracker/origin",
                    rr.Points3D(
                        [[0, 0, 0]],
                        radii=0.006,
                        colors=[[255, 190, 50]],
                        labels=["Tracker"],
                        show_labels=True,
                    ),
                )
                self._tracker_children_logged = True
        elif self._tracker_children_logged:
            self._stream.log("tracking/tracker", rr.Clear(recursive=True))
            self._tracker_children_logged = False
        self._stream.log(
            "capture_status",
            rr.TextDocument(status_markdown, media_type="text/markdown"),
            static=True,
        )

    def disconnect(self) -> None:
        """刷新并关闭 Rerun 连接，同时终止本会话拉起的 Viewer 窗口进程。"""
        proc = self._process
        self._process = None
        try:
            try:
                self._stream.flush()
            finally:
                self._stream.disconnect()
        finally:
            terminate_process(proc)


def terminate_process(proc: subprocess.Popen[bytes] | None) -> None:
    """温和终止并回收关联的 Rerun Viewer 子进程。"""
    terminate_viewer_process(proc)


def start_mcap_viewer(
    no_preview: bool, *, table_frame: bool = False, table_from_robot_base: np.ndarray | None = None,
) -> RerunMcapViewer | None:
    """按需启动独立 Rerun 预览窗口；失败时自动清理子进程并降级为无预览模式。"""
    if no_preview:
        return None
    proc: subprocess.Popen[bytes] | None = None
    try:
        import rerun as rr
        import rerun.blueprint as rrb

        executable = resolve_rerun_executable()
        port = pick_free_port()

        env = {**os.environ, "RERUN_APP_ONLY": "true"}
        proc = subprocess.Popen(
            [
                str(executable),
                "--port",
                str(port),
                "--memory-limit",
                "75%",
                "--server-memory-limit",
                "1GiB",
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        register_viewer_process(proc)
        if not wait_viewer_ready(proc, port):
            terminate_process(proc)
            print("Rerun 预览不可用，继续无预览采集。", file=sys.stderr, flush=True)
            return None

        stream = rr.RecordingStream("handumi_mcap")
        rr.connect_grpc(f"rerun+http://127.0.0.1:{port}/proxy", recording=stream)
        blueprint = rrb.Blueprint(
            rrb.Grid(
                rrb.Spatial2DView(origin="/camera", name="Camera"),
                rrb.Spatial3DView(origin="/tracking", name="Vive Tracker"),
                rrb.TextDocumentView(origin="/capture_status", name="MCAP 采集状态"),
                grid_columns=2,
            ),
            rrb.BlueprintPanel(expanded=True),
            rrb.SelectionPanel(state="collapsed"),
        )
        stream.send_blueprint(blueprint, make_active=True, make_default=True)
        viewer = RerunMcapViewer(stream, rr, process=proc)
        if table_frame:
            from handumi.scripts.umi_capture import _RerunCaptureViewer, init_tracking_preview

            init_tracking_preview(_RerunCaptureViewer(stream, rr), {},
                                  table_from_robot_base=table_from_robot_base)
        else:
            viewer.init_scene()
        return viewer
    except (OSError, RuntimeError, ImportError, TimeoutError, ValueError) as exc:
        terminate_process(proc)
        print(f"Rerun 预览不可用，继续无预览采集（{exc}）。", file=sys.stderr, flush=True)
        return None
