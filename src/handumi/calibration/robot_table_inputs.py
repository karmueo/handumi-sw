"""从手持 UMI 录包和腕部停稳采样构造散贴标签的标定、验收观测。"""

from __future__ import annotations

import json
import re
import struct
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from mcap.exceptions import McapError
from mcap.reader import make_reader
from scipy.spatial.transform import Rotation, Slerp

from handumi.calibration.robot_table_camera import (
    _Camera,
    _camera,
    _detect,
    _flange_from_camera,
    _yaml,
    make_detector,
)
from handumi.calibration.umi import transform, v4l2_timing
from handumi.calibration.vive_frame import load_desk_frame
from handumi.scripts._umi_table_sampling import (
    STATIONARY_POSITION_M,
    STATIONARY_ROTATION_DEG,
    STATIONARY_WINDOW_S,
)
from handumi.utils.ros2_mcap import (
    COMPRESSED_IMAGE_SCHEMA_NAME,
    POSE_STAMPED_SCHEMA_NAME,
    V4L2_METADATA_NAME,
    decode_compressed_image,
)

_MAX_TRACKER_GAP_NS = 50_000_000  # 与 Vive 在线插值的上限一致。
_BASE_FRAME = "base_link"
_WRIST_FRAME = "wrist_camera_optical_frame"
_WRIST_SAMPLE_TOPICS = {
    "/hand_eye/sample_image": COMPRESSED_IMAGE_SCHEMA_NAME,
    "/hand_eye/sample_flange_pose": POSE_STAMPED_SCHEMA_NAME,
    "/hand_eye/sample_meta": "std_msgs/msg/String",
}
_WRIST_SESSION_TOPIC = "/hand_eye/session"
_WRIST_REJECTED_TOPIC = "/hand_eye/sample_rejected"
_WRIST_TOPICS = {
    **_WRIST_SAMPLE_TOPICS,
    _WRIST_SESSION_TOPIC: "std_msgs/msg/String",
    _WRIST_REJECTED_TOPIC: "std_msgs/msg/String",
}


class InputObservationError(ValueError):
    """保留截至错误发生时的逐帧诊断，供失败后的现场复核。"""

    def __init__(self, message: str, diagnostics: dict) -> None:
        """附上可直接写入 JSON 的采样记录。"""
        super().__init__(message)
        self.diagnostics = diagnostics


def mcap_files(path: Path) -> list[Path]:
    """按 rosbag2 清单顺序返回全部待解算的录包分片，供输入与实验追溯共用。"""
    root = Path(path)
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"找不到录包 {root}")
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


def wrist_mcap_files(path: Path) -> list[Path]:
    """解析腕部采集会话、bag 目录或单个 MCAP 文件。"""
    path = Path(path)
    if (path / "bag").is_dir():
        path = path / "bag"
    files = [file.resolve() for file in mcap_files(path)]
    if len(files) != len(set(files)):
        raise ValueError(f"{path} 包含重复录包分片")
    return files


def _mcap_records(files, topics):
    """逐包读取指定话题，返回含录包时间（纳秒）的原始消息。"""
    for path in files:
        with path.open("rb") as stream:
            try:
                for schema, channel, message in make_reader(stream).iter_messages(topics=list(topics)):
                    topic = channel.topic
                    schema_name = topics[topic]
                    if schema is None or schema.name != schema_name or channel.message_encoding != "cdr":
                        raise ValueError(f"{path} 中 {topic} 需要 CDR {schema_name}")
                    yield path, topic, message.log_time, message.data
            except (McapError, struct.error) as exc:
                raise ValueError(f"无法读取录包 {path}：{exc}") from exc


def _messages(files, topic, schema_name):
    """读取一路手持录包消息，并保留其来源分片。"""
    for path, _, _, data in _mcap_records(files, {topic: schema_name}):
        yield path, data


def _header(payload):
    """读取小端 CDR 的消息头时间和坐标系，返回头部结束的字节偏移。"""
    if len(payload) < 17 or payload[:2] != b"\x00\x01":
        raise ValueError("ROS2 消息缺少小端 CDR Header")
    seconds, ns, size = struct.unpack_from("<iII", payload, 4)
    end = 16 + size
    if seconds < 0 or ns >= 10**9 or size <= 1 or end > len(payload) or payload[end - 1] != 0:
        raise ValueError("ROS2 消息 Header 的时间或 frame_id 无效")
    return seconds * 10**9 + ns, payload[16:end - 1].decode("utf-8"), end


def _pose_fields(data, end):
    """从 CDR 头部之后读取米制位置及 xyzw 四元数。"""
    start = end + (-(end - 4) % 8)
    if len(data) < start + 56:
        raise ValueError("PoseStamped 位姿字段被截断")
    return struct.unpack_from("<7d", data, start)


def _tracker(files, topic):
    """获取桌面下的有效 Tracker 位姿时间线，检查坐标系和时钟连续性。"""
    times, poses = [], []
    for path, data in _messages(files, topic, POSE_STAMPED_SCHEMA_NAME):
        stamp, frame, end = _header(data)
        if frame != "table":
            raise ValueError(f"{path} 中 {topic} 在 {stamp} ns 的 frame_id 为 {frame!r}，要求 table")
        times.append(stamp)
        poses.append(_pose_fields(data, end))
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


def _report(view, **fields):
    """序列化选定视角的矩阵、像素四角和录制来源。"""
    return {**view, "T_parent_cam": view["T_parent_cam"].tolist(),
            "corners": {tag: pts.tolist() for tag, pts in view["corners"].items()}, **fields}


def umi_topics(config: dict) -> dict[str, str]:
    """返回这次标定实际读取的两路 MCAP 话题，供选帧与求解摘要共用。"""
    return {
        "pose_topic": config.get("pose_topic", "/tracker/pose"),
        "image_topic": config.get("image_topic", "/camera/image_raw/compressed"),
    }


def _check_recorded_source(path: Path, topic: str, expected: str) -> None:
    """核对当前图像分片内嵌的取戳点，拒绝无来源或与标定冲突的录包。"""
    with path.open("rb") as stream:
        try:
            sources = [
                record.metadata.get("timestamp_source")
                for record in make_reader(stream).iter_metadata()
                if record.name == V4L2_METADATA_NAME and record.metadata.get("image_topic") == topic
            ]
        except (McapError, struct.error) as exc:
            raise ValueError(f"无法读取录包 {path} 的取戳点：{exc}") from exc
    if not sources:
        raise ValueError(f"{path} 的 {topic} 缺少驱动取戳点，请使用新版 handumi mcap 重新录制")
    for source in sources:
        if source != expected:
            raise ValueError(f"{path} 的 {topic} 驱动取戳点 {source!r} 与标定 {expected!r} 不一致")


def _umi_views(config, camera, mount, offset_ns, timestamp_source, detector, accepted, report):
    """仅解码对准停稳窗口的图像，每组按登记标签数和局部清晰度选一帧。"""
    files = mcap_files(config["umi_mcap"])
    topics = umi_topics(config)
    times, poses = _tracker(files, topics["pose_topic"])
    starts, ends = _holds(times, poses)
    winners = {}
    counts = Counter()
    rejected = []
    report.update(counts=counts, rejected=rejected)
    checked_shard = None
    optical_frame = None
    topic = topics["image_topic"]
    for index, (source, data) in enumerate(_messages(files, topic, COMPRESSED_IMAGE_SCHEMA_NAME)):
        if source != checked_shard:
            _check_recorded_source(source, topic, timestamp_source)
            checked_shard = source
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
        view = {"group": f"U{group + 1:02d}",
                "T_parent_cam": _interpolate(times, poses, target) @ mount, "corners": corners}
        record = _report(view, **origin, sharpness=sharpness)
        winners[group] = rank, view, record
    if not winners:
        raise ValueError(f"{topic} 无满足停稳时间窗且检出登记标签的手持帧：{dict(counts)}")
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
    """从旧目录读取当前阶段的腕部组，核对停稳记录并检测登记标签。"""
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
            flange = _captured_flange(sample, camera)
            corners, sharpness = _detect((path / "image.jpg").read_bytes(), camera, detector, accepted)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            reports.append(dict(group=path.name, image=str(path / "image.jpg"), reason=str(exc)))
            raise ValueError(f"腕部采样 {path} 无效：{exc}") from exc
        view = {"group": path.name, "corners": corners,
                "T_parent_cam": flange @ mount}
        views.append(view)
        reports.append(_report(view, image=str(path / "image.jpg"), frame_id=frame,
                               timing=sample.get("timing"), sharpness=sharpness))
    if not views:
        raise ValueError(f"{session}/wrist 缺少 {prefix} 组腕部观测")
    return views


def _cdr_json(data):
    """读取 ROS 2 小端 CDR 字符串承载的 JSON 映射。"""
    if len(data) < 9 or data[:2] != b"\x00\x01":
        raise ValueError("录包元数据缺少小端 CDR 字符串")
    size = struct.unpack_from("<I", data, 4)[0]
    if not 1 < size <= len(data) - 8 or data[7 + size] != 0:
        raise ValueError("录包元数据字符串长度无效")
    value = json.loads(data[8:7 + size].decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("录包元数据须为 JSON 映射")
    return value


def _sample_index(meta):
    """读取采集器从零开始的样本编号。"""
    index = meta["index"]
    if type(index) is not int or index < 0:
        raise ValueError("样本编号须为非负整数")
    return index


def _check_wrist_session(info, config, camera, mount):
    """核对录包的坐标系及光学标定，返回采集时使用的主标签编号。"""
    board = info["board"]
    if info["capture_mode"] != "discrete_apriltags" or board["target_type"] != "discrete_apriltags":
        raise ValueError("腕部录包须使用 discrete_apriltags 模式")
    primary = board["primaryTagId"]
    if type(primary) is not int or primary not in config["tags"]:
        raise ValueError(f"录包主标签 ID {primary} 须在 config.yaml 的 tags 中登记")
    if board["tagFamily"] != config["tag_family"]:
        raise ValueError("录包标签族与 config.yaml 的 tag_family 不符")
    if (info["base_frame"], info["flange_frame"], info["camera_frame"], info["pose_convention"]) != (
        _BASE_FRAME, "Link7", _WRIST_FRAME, "base_from_flange, xyz m, quaternion xyzw"
    ):
        raise ValueError(f"录包位姿须为 {_BASE_FRAME} 下的 Link7，图像须为 {_WRIST_FRAME}")
    if info["extrinsic_locked"] is not True or not np.allclose(
        transform(info["prior_flange_from_camera"]), mount, atol=1e-6, rtol=0,
    ):
        raise ValueError("录包锁定的手眼外参与会话配置不符")
    recorded = info["camera"]
    expected = _Camera(camera)
    if (recorded["model"] != "fisheye" or not expected.fisheye
            or [recorded["width"], recorded["height"]] != camera["resolution"]
            or not np.allclose(np.asarray(recorded["K"]).reshape(3, 3), expected.matrix, rtol=0, atol=1e-6)
            or not np.allclose(np.asarray(recorded["D"]).reshape(4), expected.dist, rtol=0, atol=1e-6)):
        raise ValueError("录包鱼眼内参与会话配置不符")
    sizes = board.get("tagSizes", {})
    if not np.isclose(sizes.get(str(primary), board["tagSize"]), config["tags"][primary]["size_m"],
                      rtol=0, atol=1e-6):
        raise ValueError(f"录包主标签 ID {primary} 的边长与会话配置不符")
    return primary


def _wrist_sample_pose(data, stamp):
    """核对样本时间、参考系和四元数，返回 URDF 正运动学给出的米制法兰位姿。"""
    recorded, frame, end = _header(data)
    if frame != _BASE_FRAME or recorded != stamp:
        raise ValueError(f"法兰位姿须在 {_BASE_FRAME} 下，且时间须与录包样本一致")
    pose = np.asarray(_pose_fields(data, end))
    if not np.all(np.isfinite(pose)) or not np.isclose(np.linalg.norm(pose[3:]), 1, rtol=0, atol=1e-4):
        raise ValueError("法兰位姿须为有限值，旋转须为单位四元数")
    flange = np.eye(4)
    flange[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    flange[:3, 3] = pose[:3]
    return flange


def _wrist_mcap_views(path, config, phase, camera, mount, detector, accepted, diagnostics):
    """以录包时间配对静止图像和法兰位姿，应用撤销记录并从原图读取角点。"""
    files = wrist_mcap_files(path)
    reports = diagnostics["wrist"]
    header = None
    groups, revoked = {}, set()
    for file, topic, stamp, data in _mcap_records(files, _WRIST_TOPICS):
        try:
            if topic == _WRIST_SESSION_TOPIC:
                if header is not None:
                    raise ValueError(f"重复的 {topic} 会话记录")
                header = stamp, _check_wrist_session(_cdr_json(data), config, camera, mount)
            elif topic == _WRIST_REJECTED_TOPIC:
                revoked.add(_sample_index(_cdr_json(data)))
            else:
                group = groups.setdefault(stamp, {})
                if topic in group:
                    raise ValueError(f"重复的 {topic} 样本消息")
                group[topic] = file, data
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"腕部录包 {file} 在 {stamp} ns：{exc}") from exc
    if header is None:
        raise ValueError(f"腕部录包 {path} 缺少 {_WRIST_SESSION_TOPIC}")
    start, primary = header
    diagnostics["wrist_mcap"] = {"files": [str(file) for file in files],
                                 "started_ns": min(start, min(groups, default=start)),
                                 "primary_tag_id": primary,
                                 "flange_pose_source": "urdf_forward_kinematics"}
    views, seen_indices = [], set()
    prefix = "R" if phase == "solve" else "V"
    for stamp, batch in sorted(groups.items()):
        origin = {"mcap": str(next(iter(batch.values()))[0]), "log_time_ns": stamp}
        try:
            if batch.keys() != _WRIST_SAMPLE_TOPICS.keys():
                missing = sorted(_WRIST_SAMPLE_TOPICS.keys() - batch.keys())
                raise ValueError(f"样本消息不完整，缺少 {', '.join(missing)}")
            meta = _cdr_json(batch["/hand_eye/sample_meta"][1])
            index = _sample_index(meta)
            name = f"{prefix}{index + 1:02d}"
            origin.update(index=index, group=name)
            if index in seen_indices:
                raise ValueError("重复的样本编号")
            seen_indices.add(index)
            if index in revoked:
                reports.append(dict(origin, reason="已撤销"))
                continue
            if meta["image_receive_ns"] != stamp or meta["primary_tag_id"] != primary:
                raise ValueError("样本接收时间或主标签与录包信息不符")
            flange = _wrist_sample_pose(batch["/hand_eye/sample_flange_pose"][1], stamp)
            file, image = batch["/hand_eye/sample_image"]
            image_stamp, frame, _ = _header(image)
            origin.update(mcap=str(file), frame_id=frame, image_stamp_ns=image_stamp)
            if frame != _WRIST_FRAME:
                raise ValueError(f"腕部图像坐标系须为 {_WRIST_FRAME}")
            _, encoded = decode_compressed_image(image)
            corners, sharpness = _detect(encoded, camera, detector, accepted)
        except (KeyError, TypeError, ValueError, cv2.error) as exc:
            reports.append(dict(origin, reason=str(exc)))
            sample = origin.get("group", "样本")
            raise ValueError(f"腕部录包 {origin['mcap']} 在 {stamp} ns 的 {sample} 无效：{exc}") from exc
        if not corners:
            reports.append(dict(origin, reason="未检出登记标签"))
            continue
        view = {"group": name, "corners": corners, "T_parent_cam": flange @ mount}
        views.append((index, view))
        reports.append(_report(view, **origin, sharpness=sharpness))
    if not views:
        raise ValueError(f"腕部录包 {path} 无检出登记标签的有效样本")
    return [view for _, view in sorted(views)]


def load_inputs(
    config: dict, session: Path, phase: str, *, wrist_mcap: str | Path | None = None,
) -> tuple[list, list, dict, dict, dict]:
    """从米制标定和原始图片构造两端观测、两台相机及可序列化的时间与选帧记录。

    求解读取手持录包和 R 组，验收只读取 V 组，返回空的手持观测和相机配置。
    手持 Tracker 已在 table 下表达，desk.frame 用于追溯。腕部位姿在 SDK base 下表达。
    """
    if phase not in ("solve", "verify"):
        raise ValueError("phase 须为 solve 或 verify")
    family = config["tag_family"]
    detector = make_detector(family)
    accepted = set(config["tags"])
    if phase == "solve" and wrist_mcap is None:
        wrist_mcap = config.get("wrist_solve_mcap")
    wrist_source = _yaml(config["wrist_intrinsics"])
    wrist_node = wrist_source.get("cam0", wrist_source)
    if not isinstance(wrist_node, dict):
        raise TypeError("腕相机内参须为 cam0 或顶层光学参数映射")
    wc = _camera(wrist_node, wrist_node.get("distortion_model", "fisheye" if wrist_mcap else None))
    wrist_mount = _flange_from_camera(config["hand_eye"])
    diagnostics = {"phase": phase, "wrist": []}
    umi, uc = [], {}
    try:
        if phase == "solve":
            desk = load_desk_frame(config["desk_frame"])
            snapshot = _yaml(config["umi_calibration"])
            offset_ns, timestamp_source = v4l2_timing(snapshot)
            offset = float(snapshot["time"]["offset_s"])
            uc = _camera(snapshot, snapshot.get("distortion_model", "equidistant"))
            diagnostics.update(
                time_offset_s=offset,
                time_timestamp_source=timestamp_source,
                desk_frame_sha256=desk.sha256,
                umi={},
            )
            umi = _umi_views(config, uc, transform(snapshot["tracker_camera"]), offset_ns,
                             timestamp_source, detector, accepted, diagnostics["umi"])
        if wrist_mcap:
            wrist = _wrist_mcap_views(Path(wrist_mcap), config, phase, wc, wrist_mount,
                                      detector, accepted, diagnostics)
        else:
            wrist = _wrist_views(Path(session), phase, wc, wrist_mount, detector, accepted, diagnostics["wrist"])
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise InputObservationError(str(exc), diagnostics) from exc
    return umi, wrist, uc, wc, diagnostics
