"""从手持 UMI 录包和腕部停稳采样构造散贴标签的标定、验收观测。"""

from __future__ import annotations

import json
import re
import struct
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from mcap.exceptions import McapError
from mcap.reader import make_reader
from scipy.spatial.transform import Rotation, Slerp

from handumi.calibration.umi import transform
from handumi.calibration.vive_frame import load_desk_frame
from handumi.scripts._umi_table_sampling import (
    STATIONARY_POSITION_M,
    STATIONARY_ROTATION_DEG,
    STATIONARY_WINDOW_S,
)
from handumi.utils.ros2_mcap import (
    COMPRESSED_IMAGE_SCHEMA_NAME,
    POSE_STAMPED_SCHEMA_NAME,
    decode_compressed_image,
)

_MAX_TRACKER_GAP_NS = 50_000_000  # 与 Vive 在线插值的上限一致。
_TAG_FAMILIES = {
    "tag16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "tag25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "tag36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "tag36h11": cv2.aruco.DICT_APRILTAG_36h11,
}


class InputObservationError(ValueError):
    """保留截至错误发生时的逐帧诊断，供失败后的现场复核。"""

    def __init__(self, message: str, diagnostics: dict) -> None:
        """附上可直接写入 JSON 的采样记录。"""
        super().__init__(message)
        self.diagnostics = diagnostics


def _yaml(path):
    """读取本机标定文件并检查顶层是否为映射。"""
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} 需要 YAML 映射")
    return value


def _camera(node, model):
    """校验光学模型、焦距、畸变维数和原始流分辨率。"""
    if model in ("equidistant", "fisheye"):
        model, sizes = "equidistant", (4,)
    elif model in ("pinhole", "radtan", "plumb_bob", "rational_polynomial"):
        model, sizes = "pinhole", (4, 5, 8, 12, 14)
    else:
        raise ValueError(f"不支持的相机畸变模型 {model!r}")
    resolution = node["resolution"]
    if not isinstance(resolution, list) or len(resolution) != 2 or any(
        type(x) is not int or x <= 0 for x in resolution
    ):
        raise ValueError("相机标定需要实际分辨率 [width, height]")
    intrinsics = np.asarray(node["intrinsics"], dtype=float)
    distortion = np.asarray(node.get("distortion_coeffs", node.get("distortion")), dtype=float)
    if (intrinsics.shape != (4,) or not np.all(np.isfinite(intrinsics))
            or np.any(intrinsics[:2] <= 0)):
        raise ValueError("相机内参需要 [fx, fy, cx, cy]，焦距为正")
    if distortion.ndim != 1 or len(distortion) not in sizes or not np.all(np.isfinite(distortion)):
        raise ValueError(f"{model} 畸变参数需要 {sizes} 个有限值")
    return dict(model=model, resolution=resolution, intrinsics=intrinsics.tolist(),
                distortion=distortion.tolist())


def _flange_from_camera(path):
    """读取第 2.6 节同一外参的两种保存方向，若两者共存则交叉检查。"""
    source = _yaml(path)
    forward = source.get("T_flange_cam")
    optical = source.get("cam0", {})
    if not isinstance(optical, dict):
        raise TypeError(f"{path} 的 cam0 需要手眼外参映射")
    reverse = optical.get("T_cam_hand")
    if forward is None and reverse is None:
        raise ValueError(f"{path} 缺少手眼外参 T_flange_cam 或 cam0.T_cam_hand")
    if reverse is None:
        return transform(forward)
    inverse = np.linalg.inv(transform(reverse))
    if forward is not None and not np.allclose(inverse, transform(forward), atol=1e-6):
        raise ValueError(f"{path} 的两种手眼外参方向不互逆")
    return inverse


def mcap_files(path: Path) -> list[Path]:
    """按 rosbag2 清单顺序返回全部待解算的录包分片，供输入与实验追溯共用。"""
    root = Path(path)
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"找不到手持录包 {root}")
    metadata = root / "metadata.yaml"
    if metadata.is_file():
        names = _yaml(metadata)["rosbag2_bagfile_information"]["relative_file_paths"]
        if not isinstance(names, list) or any(
            not isinstance(name, str) or Path(name).name != name or Path(name).suffix != ".mcap"
            for name in names
        ):
            raise ValueError(f"{metadata} 的录包分片须为同目录下的 MCAP 文件名")
        if len(names) != len(set(names)):
            raise ValueError(f"{metadata} 包含重复录包分片")
        files = [root / name for name in names]
    else:
        def sort_key(file: Path) -> list:
            """按名称中的自然数排序，避免第 10 片排到第 2 片之前。"""
            return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", file.name)]

        files = sorted(root.glob("*.mcap"), key=sort_key)
    if not files or any(not file.is_file() for file in files):
        raise ValueError(f"{root} 缺少录包分片")
    return files


def _messages(files, topic, schema_name):
    """逐包流式读取指定话题，校验序列化和消息类型。"""
    for path in files:
        with path.open("rb") as stream:
            try:
                for schema, channel, message in make_reader(stream).iter_messages(topics=[topic]):
                    if schema is None or schema.name != schema_name or channel.message_encoding != "cdr":
                        raise ValueError(f"{path} 中 {topic} 需要 CDR {schema_name}")
                    yield path, message.data
            except (McapError, struct.error) as exc:
                raise ValueError(f"无法读取录包 {path} 的 {topic}：{exc}") from exc


def _header(payload):
    """读取小端 CDR 的消息头时间和坐标系，返回头部结束的字节偏移。"""
    if len(payload) < 17 or payload[:2] != b"\x00\x01":
        raise ValueError("ROS2 消息缺少小端 CDR Header")
    seconds, ns, size = struct.unpack_from("<iII", payload, 4)
    end = 16 + size
    if seconds < 0 or ns >= 10**9 or size <= 1 or end > len(payload) or payload[end - 1] != 0:
        raise ValueError("ROS2 消息 Header 的时间或 frame_id 无效")
    return seconds * 10**9 + ns, payload[16:end - 1].decode("utf-8"), end


def _tracker(files, topic):
    """获取桌面下的有效 Tracker 位姿时间线，检查坐标系和时钟连续性。"""
    times, poses = [], []
    for path, data in _messages(files, topic, POSE_STAMPED_SCHEMA_NAME):
        stamp, frame, end = _header(data)
        if frame != "table":
            raise ValueError(f"{path} 中 {topic} 在 {stamp} ns 的 frame_id 为 {frame!r}，要求 table")
        start = end + (-(end - 4) % 8)
        if len(data) < start + 56:
            raise ValueError("PoseStamped 位姿字段被截断")
        times.append(stamp)
        poses.append(struct.unpack_from("<7d", data, start))
    if len(times) < 2:
        raise ValueError(f"{topic} 缺少可插值的两个 Tracker 观测")
    times, poses = np.asarray(times, dtype=np.int64), np.asarray(poses)
    if np.any(np.diff(times) <= 0) or not np.all(np.isfinite(poses)):
        raise ValueError("Tracker 时间须严格递增，位姿须为有限值")
    norms = np.linalg.norm(poses[:, 3:], axis=1)
    if not np.allclose(norms, 1, atol=1e-4):
        raise ValueError("Tracker 四元数不是单位四元数")
    poses[:, 3:] /= norms[:, None]
    return times, poses


def _holds(times, poses):
    """以持续的平移、旋转及跟踪间隔划分停稳组，并为每组前后留出半个稳态窗口。"""
    start = 0
    half_window = round(STATIONARY_WINDOW_S * 1e9 / 2)
    min_dot = np.cos(np.deg2rad(STATIONARY_ROTATION_DEG) / 2)
    first, last = [], []
    for stop in range(1, len(poses) + 1):
        if stop < len(poses):
            same_hold = (
                times[stop] - times[stop - 1] <= _MAX_TRACKER_GAP_NS
                and np.linalg.norm(poses[start, :3] - poses[stop, :3]) <= STATIONARY_POSITION_M
                and abs(poses[start, 3:] @ poses[stop, 3:]) >= min_dot
            )
            if same_hold:
                continue
        if times[stop - 1] - times[start] >= 2 * half_window:
            first.append(times[start] + half_window)
            last.append(times[stop - 1] - half_window)
        start = stop
    return np.asarray(first, dtype=np.int64), np.asarray(last, dtype=np.int64)


def _interpolate(times, poses, target):
    """在已检查的停稳区间内按纳秒时间线性插平移、球面插旋转。"""
    after = np.searchsorted(times, target)
    before = after - 1
    span = times[after] - times[before]
    fraction = (target - times[before]) / span
    pair = poses[before:after + 1]
    matrix = np.eye(4)
    matrix[:3, :3] = Slerp([0., 1.], Rotation.from_quat(pair[:, 3:]))(fraction).as_matrix()
    matrix[:3, 3] = (1 - fraction) * pair[0, :3] + fraction * pair[1, :3]
    return matrix


def _detect(jpeg, camera, detector, accepted):
    """按编码顺序读取登记标签的亚像素四角，按其内部纹理计算局部清晰度。"""
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE) if jpeg else None
    if gray is None:
        raise ValueError("无法解码标定图像")
    if list(gray.shape[::-1]) != camera["resolution"]:
        raise ValueError(f"图像分辨率 {gray.shape[::-1]} 与内参 {camera['resolution']} 不符")
    raw, ids, _ = detector.detectMarkers(gray)
    corners, sharpness = {}, []
    if ids is not None:
        ids = ids.ravel().tolist()
        counts = Counter(ids)
        for tag, polygon in zip(ids, raw, strict=True):
            if tag not in accepted or counts[tag] != 1:
                continue
            points = polygon.reshape(4, 2)
            corners[tag] = points.astype(float)
            x, y, w, h = cv2.boundingRect(points)
            patch = gray[y:y + h, x:x + w]
            mask = np.zeros_like(patch)
            cv2.fillConvexPoly(mask, np.rint(points - (x, y)).astype(np.int32), 1)
            edges = cv2.Laplacian(patch, cv2.CV_32F)
            sharpness.append(float(np.var(edges[mask > 0])))
    return corners, float(np.mean(sharpness)) if sharpness else 0.


def _report(view, **fields):
    """序列化选定视角的矩阵、像素四角和录制来源。"""
    return {**view, "T_parent_cam": view["T_parent_cam"].tolist(),
            "corners": {tag: pts.tolist() for tag, pts in view["corners"].items()}, **fields}


def _umi_views(config, camera, mount, offset_ns, detector, accepted, report):
    """仅解码对准停稳窗口的图像，每组按指定用途标签数和局部清晰度选一帧。"""
    files = mcap_files(config["umi_mcap"])
    times, poses = _tracker(files, config.get("pose_topic", "/tracker/pose"))
    starts, ends = _holds(times, poses)
    winners = {}
    counts = Counter()
    rejected = []
    report.update(counts=counts, rejected=rejected)
    optical_frame = None
    topic = config.get("image_topic", "/camera/image_raw/compressed")
    for index, (source, data) in enumerate(_messages(files, topic, COMPRESSED_IMAGE_SCHEMA_NAME)):
        stamp, frame, _ = _header(data)
        if optical_frame is not None and frame != optical_frame:
            raise ValueError(f"手持图像流在录包中更换了光学坐标系：{optical_frame} → {frame}")
        optical_frame = frame
        counts["images"] += 1
        target = stamp + offset_ns
        origin = dict(mcap=str(source), frame_index=index, frame_id=frame,
                      image_stamp_ns=stamp, tracker_query_ns=target)
        group = int(np.searchsorted(starts, target, side="right")) - 1
        if group < 0 or target > ends[group]:
            counts["outside_steady_window"] += 1
            rejected.append(dict(origin, reason="outside_steady_window"))
            continue
        try:
            _, encoded = decode_compressed_image(data)
            corners, sharpness = _detect(encoded, camera, detector, accepted)
        except (cv2.error, ValueError) as exc:
            rejected.append(dict(origin, reason=str(exc)))
            raise ValueError(f"手持图像 {source} 第 {index} 帧无效：{exc}") from exc
        if not corners:
            counts["no_registered_tag"] += 1
            rejected.append(dict(origin, reason="no_registered_tag"))
            continue
        rank = (len(corners), sharpness)
        if group in winners and rank <= winners[group][0]:
            rejected.append(dict(origin, reason="better_frame_in_same_hold", group=f"U{group + 1:02d}"))
            continue
        if group in winners:
            old = winners[group][2]
            rejected.append({**{k: old[k] for k in origin}, "group": old["group"],
                             "reason": "better_frame_in_same_hold"})
        view = {"group": f"U{group + 1:02d}", "region": None,
                "T_parent_cam": _interpolate(times, poses, target) @ mount, "corners": corners}
        record = _report(view, **origin, sharpness=sharpness)
        winners[group] = rank, view, record
    if not winners:
        raise ValueError(f"{topic} 无满足停稳时间窗且检出本阶段标签的手持帧：{dict(counts)}")
    ordered = [winners[key] for key in sorted(winners)]
    rejected.sort(key=lambda row: row["frame_index"])
    report["selected"] = [r for _, _, r in ordered]
    return [v for _, v, _ in ordered]


def _captured_flange(sample, camera):
    """核对物理坐标系、主机收帧时序及窗口运动记录，并验证所存法兰中点。"""
    if (sample["work_frame"], sample["tool_frame"]) != ("Base", "Arm_Tip"):
        raise ValueError("所需工作系和工具系为 Base / Arm_Tip")
    if sample["resolution"] != camera["resolution"]:
        raise ValueError("腕部采样与内参的分辨率不符")
    timing = sample["timing"]
    if timing["image_stamp_source"] != "host_ros_uvc_receive":
        raise ValueError("腕部时标缺少主机 UVC 收帧来源")
    a, b = sample["state_before"], sample["state_after"]
    times = [a["request_ros_ns"], a["receive_ros_ns"], timing["image_ros_ns"],
             timing["image_callback_ros_ns"], b["request_ros_ns"], b["receive_ros_ns"]]
    if (any(type(ns) is not int or ns < 0 for ns in times)
            or sorted(times) != times or times[1] == times[2]):
        raise ValueError("腕图时间不在两次 SDK 回读之间")
    stable = sample["stability"]
    joint_range = np.asarray(stable["joint_range_rad"], float)
    if (stable["start_ros_ns"] > times[0] - 500_000_000 or stable["end_ros_ns"] < times[-1]
            or stable["joint_count"] < 2 or not 0 < stable["max_joint_gap_ns"] <= 100_000_000
            or joint_range.shape != (7,) or not np.all((joint_range >= 0) & (joint_range <= 1e-4))):
        raise ValueError("关节停稳记录未覆盖查询和图像，或窗口内发生移动")
    positions = np.asarray([a["position_m"], b["position_m"]], float)
    quats = np.asarray([a["quaternion_xyzw"], b["quaternion_xyzw"]], float)
    raw = np.asarray([a["raw_pose_m_rad"], b["raw_pose_m_rad"]], float)
    if (positions.shape != (2, 3) or raw.shape != (2, 6) or not np.all(np.isfinite(raw))
            or quats.shape != (2, 4) or not np.allclose(np.linalg.norm(quats, axis=1), 1, atol=1e-4)
            or not np.allclose(positions, raw[:, :3], rtol=0, atol=1e-6)):
        raise ValueError("原始 SDK 位姿与转换后的实际法兰反馈不一致")
    rotations = Rotation.from_quat(quats)
    if (np.linalg.norm(positions[0] - positions[1]) > .001
            or (rotations[0].inv() * rotations[1]).magnitude() > np.deg2rad(.5)):
        raise ValueError("两次实际法兰反馈超出停稳门限")
    midpoint = np.eye(4)
    midpoint[:3, :3] = Slerp([0., 1.], rotations)(.5).as_matrix()
    midpoint[:3, 3] = np.mean(positions, axis=0)
    flange = transform(sample["T_base_flange"])
    if not np.allclose(midpoint, flange, rtol=0, atol=1e-6):
        raise ValueError("所存 T_base_flange 与两次 SDK 反馈的中点不一致")
    return flange


def _wrist_views(session, phase, camera, mount, detector, accepted, reports):
    """只打开当前阶段的腕部组，独立验收时要求区域明确。"""
    prefix = "R" if phase == "solve" else "V"
    views = []
    for path in sorted((session / "wrist").glob(f"{prefix}*")):
        if not re.fullmatch(rf"{prefix}[0-9]+", path.name) or not path.is_dir():
            continue
        try:
            sample = json.loads((path / "sample.json").read_text(encoding="utf-8"))
            frame = sample["frame_id"]
            if sample["group"] != path.name or frame != "wrist_camera_optical_frame":
                raise ValueError("组名或腕部光学坐标系无效")
            region = sample.get("region")
            if prefix == "V" and region not in ("grasp", "place"):
                raise ValueError("验收区域须为 grasp 或 place")
            flange = _captured_flange(sample, camera)
            corners, sharpness = _detect((path / "image.jpg").read_bytes(), camera, detector, accepted)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            reports.append(dict(group=path.name, image=str(path / "image.jpg"), reason=str(exc)))
            raise ValueError(f"腕部采样 {path} 无效：{exc}") from exc
        view = {"group": path.name, "region": region, "corners": corners,
                "T_parent_cam": flange @ mount}
        views.append(view)
        reports.append(_report(view, image=str(path / "image.jpg"), frame_id=frame,
                               timing=sample.get("timing"), sharpness=sharpness))
    if not views:
        raise ValueError(f"{session}/wrist 缺少 {prefix} 组腕部观测")
    return views


def load_inputs(config: dict, session: Path, phase: str) -> tuple[list, list, dict, dict, dict]:
    """从米制标定和原始图片构造两端观测、两台相机及可序列化的时间与选帧记录。

    solve 只选求解标签和 R 组，verify 只选留出标签和 V 组。手持 Tracker 已在
    table 下表达，desk.frame 仅供追溯其身份。腕部反馈在 SDK 原生 base 下表达。
    """
    if phase not in ("solve", "verify"):
        raise ValueError("phase 须为 solve 或 verify")
    family = config["tag_family"]
    if family not in _TAG_FAMILIES:
        raise ValueError(f"未知标签族 {family!r}，支持 {', '.join(_TAG_FAMILIES)}")
    dictionary = cv2.aruco.getPredefinedDictionary(_TAG_FAMILIES[family])
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    role = "fit" if phase == "solve" else "holdout"
    accepted = {tag for tag, spec in config["tags"].items() if spec["role"] == role}

    desk = load_desk_frame(config["desk_frame"])
    snapshot = _yaml(config["umi_calibration"])
    timing = snapshot.get("time") or {}
    if not isinstance(timing, dict):
        raise TypeError("手持 UMI 的 time 须为包含 offset_s 的映射")
    offset = timing.get("offset_s")
    if (timing.get("accepted") is not True or type(offset) not in (int, float)
            or not np.isfinite(offset)):
        raise ValueError("手持 UMI 缺少已验收的有效时间偏移 time.offset_s")
    uc = _camera(snapshot, snapshot.get("distortion_model", "equidistant"))
    wrist_source = _yaml(config["wrist_intrinsics"])
    wrist_node = wrist_source.get("cam0", wrist_source)
    if not isinstance(wrist_node, dict):
        raise TypeError("腕相机内参须为 cam0 或顶层光学参数映射")
    wc = _camera(wrist_node, wrist_node.get("distortion_model"))
    wrist_mount = _flange_from_camera(config["hand_eye"])
    diagnostics = {"phase": phase, "time_offset_s": offset, "desk_frame_sha256": desk.sha256,
                   "umi": {}, "wrist": []}
    try:
        umi = _umi_views(config, uc, transform(snapshot["tracker_camera"]), round(offset * 1e9),
                         detector, accepted, diagnostics["umi"])
        wrist = _wrist_views(Path(session), phase, wc, wrist_mount, detector, accepted,
                             diagnostics["wrist"])
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise InputObservationError(str(exc), diagnostics) from exc
    return umi, wrist, uc, wc, diagnostics
