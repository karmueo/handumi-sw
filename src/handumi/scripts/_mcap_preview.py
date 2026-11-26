"""为 ``handumi mcap`` 提供 Rerun 预览封装与自动降级启动逻辑。"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from handumi.tracking.base import ControllerPairSample


def encode_jpeg(rgb_image: np.ndarray, quality: int) -> bytes:
    """将 RGB 图像数组编码为 JPEG 字节流。"""
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(
        ".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    if not ok:
        raise RuntimeError("JPEG 图像编码失败")
    return encoded.tobytes()


def encode_preview_jpeg(
    rgb_image: np.ndarray, *, max_width: int = 640, quality: int = 75
) -> bytes:
    """将预览帧按比例缩小后编码为 JPEG，避免 Rerun 压缩大图持住 GIL 拖慢 Tracker。"""
    height, width = rgb_image.shape[:2]
    if width > max_width > 0:
        scale = max_width / float(width)
        target_size = (max_width, max(1, round(height * scale)))
        rgb_image = cv2.resize(rgb_image, target_size, interpolation=cv2.INTER_AREA)
    return encode_jpeg(rgb_image, quality)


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
        """初始化 libsurvive 世界参考系三轴与取景边界，并预热常用序列化器。"""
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
        rr.EncodedImage(contents=b"", media_type="image/jpeg")

    def log_frame(
        self,
        *,
        stamp_ns: int,
        image: np.ndarray | None,
        pose_sample: ControllerPairSample | None,
        status_markdown: str,
        jpeg_bytes: bytes | None = None,
    ) -> None:
        """更新 Rerun 画面、Tracker 位姿与状态文档；优先复用已编码 JPEG。"""
        rr = self._rr
        self.set_time("capture", duration_s=stamp_ns / 1e9)
        if jpeg_bytes is None and image is not None:
            jpeg_bytes = encode_preview_jpeg(image)
        if jpeg_bytes is not None:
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
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=1.0)


def wait_viewer_ready(
    proc: subprocess.Popen[bytes], port: int, *, timeout_s: float = 2.0
) -> bool:
    """等待 Rerun Viewer gRPC 端口就绪；若进程提前退出或超时则返回 False。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def start_mcap_viewer(no_preview: bool) -> RerunMcapViewer | None:
    """按需启动独立 Rerun 预览窗口；失败时自动清理子进程并降级为无预览模式。"""
    if no_preview:
        return None
    proc: subprocess.Popen[bytes] | None = None
    try:
        import rerun as rr
        import rerun.blueprint as rrb
        import rerun_cli

        viewer_dir = Path(rerun_cli.__file__).parent
        if sys.platform == "darwin" and (viewer_dir / "Rerun.app").exists():
            executable = viewer_dir / "Rerun.app/Contents/MacOS/Rerun"
        else:
            executable = viewer_dir / ("rerun.exe" if sys.platform == "win32" else "rerun")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]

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
        )
        stream.send_blueprint(blueprint, make_active=True, make_default=True)
        viewer = RerunMcapViewer(stream, rr, process=proc)
        viewer.init_scene()
        return viewer
    except (OSError, RuntimeError, ImportError, TimeoutError, ValueError) as exc:
        terminate_process(proc)
        print(f"Rerun 预览不可用，继续无预览采集（{exc}）。", file=sys.stderr, flush=True)
        return None
