"""在 Rerun 中并排显示 TCP 标定的相机画面与米制坐标系。"""

from __future__ import annotations

import numpy as np

from handumi.visualize.rerun_viewer import ManagedRerunViewer, open_managed_rerun

FRAMES_PATH = "calibration/frames"


def _log_frame(
    viewer: ManagedRerunViewer,
    name: str,
    pose: np.ndarray,
    *,
    label: str,
    color: tuple[int, int, int],
    axis_length_m: float,
    static: bool = False,
) -> None:
    """记录从局部坐标系到参考系的位姿，并在局部原点绘制名称和 XYZ 三轴。"""
    path = f"{FRAMES_PATH}/{name}"
    viewer.log(
        path, viewer.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]), static=static,
    )
    viewer.log(
        f"{path}/axes",
        viewer.Arrows3D(
            origins=np.zeros((3, 3)),
            vectors=np.eye(3) * axis_length_m,
            radii=viewer.Radius.ui_points(1.5),
            colors=[[255, 0, 0], [0, 128, 0], [0, 0, 139]],
            show_labels=False,
        ),
        static=static,
    )
    viewer.log(
        f"{path}/origin",
        viewer.Points3D(
            [[0, 0, 0]], radii=0.006 if name == "tcp" else 0.005,
            colors=[color], labels=[label], show_labels=True,
        ),
        static=static,
    )


def open_tcp_preview(
    application_id: str,
    *,
    image_path: str,
    reference_name: str,
    reference_from_camera: np.ndarray,
    tag_name: str,
) -> ManagedRerunViewer:
    """打开双栏预览，在参考系下记录固定相机外参（米）。由调用方关闭会话。"""
    import rerun.blueprint as rrb

    viewer = open_managed_rerun(application_id)
    try:
        viewer.send_blueprint(
            rrb.Blueprint(
                rrb.Horizontal(
                    rrb.Spatial2DView(origin=f"/{image_path}", name=f"Camera ({tag_name} & TCP)"),
                    rrb.Spatial3DView(
                        origin=f"/{FRAMES_PATH}",
                        name=f"3D Frames ({reference_name}, Camera, {tag_name}, TCP)",
                    ),
                    column_shares=[3, 2],
                )
            ),
            make_active=True,
            make_default=True,
        )
        viewer.log(FRAMES_PATH, viewer.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        _log_frame(
            viewer, reference_name.lower(), np.eye(4), label=reference_name,
            color=(255, 190, 50), axis_length_m=0.06, static=True,
        )
        _log_frame(
            viewer, "camera", reference_from_camera, label="Camera",
            color=(110, 180, 255), axis_length_m=0.06, static=True,
        )
    except BaseException:
        viewer.close()
        raise
    return viewer


def log_tcp_frames(
    viewer: ManagedRerunViewer,
    *,
    reference_from_camera: np.ndarray,
    tag_name: str,
    camera_from_tag: np.ndarray | None,
    camera_from_tcp: np.ndarray | None,
    final: bool = False,
) -> None:
    """将相机系下的标签和 TCP 变换到参考系，以米绘制位姿和连线，清除缺测项。"""
    points = [np.zeros(3), reference_from_camera[:3, 3]]
    for name, label, camera_pose, color, length in (
        (tag_name, tag_name, camera_from_tag, (255, 220, 60), 0.04),
        ("tcp", "TCP", camera_from_tcp, (80, 220, 255), 0.08),
    ):
        if camera_pose is None:
            viewer.log(f"{FRAMES_PATH}/{name}", viewer.Clear(recursive=True))
            continue
        pose = reference_from_camera @ camera_pose
        _log_frame(
            viewer, name, pose, label=f"{label} (Final)" if final else label,
            color=color, axis_length_m=length,
        )
        points.append(pose[:3, 3])

    if camera_from_tag is None and camera_from_tcp is None:
        viewer.log(f"{FRAMES_PATH}/chain", viewer.Clear(recursive=True))
    else:
        viewer.log(
            f"{FRAMES_PATH}/chain",
            viewer.LineStrips3D([points], colors=[[180, 220, 255]], radii=0.0015, show_labels=False),
        )
