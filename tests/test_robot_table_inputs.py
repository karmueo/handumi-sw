"""用真实压缩图片和 ROS2 MCAP 验证实物基座标定的观测读取。"""

import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from mcap.writer import Writer
from scipy.spatial.transform import Rotation

from handumi.calibration.robot_table_inputs import load_inputs, mcap_files
from handumi.utils.ros2_mcap import Ros2McapBagWriter, encode_compressed_image, encode_pose_stamped


def _image(*tags):
    """生成带多枚独立标签的原始灰度图，编码方向始终向上。"""
    image = np.full((240, 320), 255, np.uint8)
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for index, tag in enumerate(tags):
        x = 15 + 100 * index
        image[45:125, x:x + 80] = cv2.aruco.generateImageMarker(family, tag, 80)
    return cv2.imencode(".jpg", image)[1].tobytes()


def _matrix(translation):
    """创建带平移的齐次矩阵以识别方向错误和重复连接。"""
    result = np.eye(4)
    result[:3, 3] = translation
    return result


def _inputs(tmp_path, *, frame="table", gap=False, wrist_fisheye=False, recorded_source="eof"):
    """创建一个有不同标签组合的停稳区间，图像记录时间故意偏离图像头。"""
    snapshot = {
        "intrinsics": [200., 200., 160., 120.], "resolution": [320, 240],
        "distortion": [0.] * 4, "tracker_camera": _matrix([0., .2, 0.]).tolist(),
        "time": {"capture_backend": "v4l2", "timestamp_source": "eof", "offset_s": .015},
    }
    wrist = dict(intrinsics=snapshot["intrinsics"], resolution=snapshot["resolution"],
                 distortion_model="equidistant" if wrist_fisheye else "radtan",
                 distortion_coeffs=[0.] * (4 if wrist_fisheye else 5))
    cfg = {"tag_family": "tag36h11", "anchor_tag_id": 0,
           "tags": {tag: {"size_m": .055} for tag in (0, 1, 2)}}
    for key, data in (("umi_calibration", snapshot), ("wrist_intrinsics", {"cam0": wrist}),
                      ("hand_eye", {"cam0": {"T_cam_hand": _matrix([.04, 0, 0]).tolist()}})):
        cfg[key] = tmp_path / (key + ".yaml")
        cfg[key].write_text(yaml.safe_dump(data))
    cfg["desk_frame"] = tmp_path / "desk.frame"
    cfg["desk_frame"].write_text("8 9 10 1 0 0 0\n")
    cfg["umi_mcap"] = tmp_path / "bag"
    with Ros2McapBagWriter(cfg["umi_mcap"]) as writer:
        if recorded_source is not None:
            writer.write_timestamp_source(recorded_source)
        for ms in range(0, 1001, 20):
            if gap and 300 <= ms <= 700:
                continue
            quat = Rotation.from_euler("z", ms * 0.001, degrees=True).as_quat()
            writer.write_pose_stamped(ms * 10**6, frame, [ms * 1e-6, 0., 0., *quat])
        for ms, ids in ((420, (0, 1, 2)), (440, (0, 2)), (460, (1,))):
            writer.write_compressed_image(ms * 10**6, "camera", _image(*ids),
                                          log_time_ns=(ms + 500) * 10**6)
    for group in ("R01", "V01"):
        directory = tmp_path / "wrist" / group
        directory.mkdir(parents=True)
        state = {"position_m": [1., 0., 0.], "quaternion_xyzw": [0., 0., 0., 1.],
                 "raw_pose_m_rad": [1., 0., 0., 0., 0., 0.]}
        sample = {"group": group, "frame_id": "wrist_camera_optical_frame",
                  "region": "grasp" if group == "V01" else None,
                  "resolution": [320, 240], "work_frame": "Base", "tool_frame": "Arm_Tip",
                  "state_before": dict(state, request_ros_ns=600000000, receive_ros_ns=620000000),
                  "state_after": dict(state, request_ros_ns=680000000, receive_ros_ns=690000000),
                  "timing": {"image_stamp_source": "host_ros_uvc_receive", "image_ros_ns": 640000000,
                             "image_callback_ros_ns": 660000000},
                  "stability": {"start_ros_ns": 90000000, "end_ros_ns": 700000000,
                                "joint_count": 62, "max_joint_gap_ns": 10000000,
                                "joint_range_rad": [0.] * 7},
                  "T_base_flange": _matrix([1., 0., 0.]).tolist()}
        (directory / "sample.json").write_text(json.dumps(sample))
        (directory / "image.jpg").write_bytes(_image(0, 1, 2))
    return cfg


def test_load_inputs_ranks_all_registered_tags_and_applies_transform_once(tmp_path):
    """求解帧按全部登记标签挑选，插值采用图像头加偏移，desk.frame 不再相乘。"""
    cfg = _inputs(tmp_path)
    umi, wrist, umi_cam, wrist_cam, diagnostics = load_inputs(cfg, tmp_path, "solve")
    assert len(umi) == len(wrist) == 1
    assert set(umi[0]["corners"]) == set(wrist[0]["corners"]) == {0, 1, 2}
    assert wrist[0]["group"] == "R01"
    np.testing.assert_allclose(wrist[0]["T_parent_cam"][:3, 3], [.96, 0, 0])
    expected = _matrix([.000435, 0, 0])
    expected[:3, :3] = Rotation.from_euler("z", .435, degrees=True).as_matrix()
    np.testing.assert_allclose(umi[0]["T_parent_cam"], expected @ _matrix([0, .2, 0]), atol=1e-9)
    assert np.shape(umi[0]["corners"][0]) == (4, 2)
    assert umi_cam["model"] == "equidistant" and wrist_cam["model"] == "pinhole"
    assert diagnostics["time_timestamp_source"] == "eof"
    assert "435000000" in json.dumps(diagnostics, allow_nan=False)
    (tmp_path / "wrist/R01/sample.json").write_text("broken fit sample")
    del cfg["umi_mcap"]
    umi, wrist, *_ = load_inputs(cfg, tmp_path, "verify")
    assert umi == [] and len(wrist) == 1
    assert set(wrist[0]["corners"]) == {0, 1, 2}
    assert wrist[0]["group"] == "V01"


@pytest.mark.parametrize(("options", "error"), [({"gap": True}, "停稳"), ({"frame": "world"}, "table")])
def test_load_inputs_refuses_tracking_gap_or_wrong_frame(tmp_path, options, error):
    """跟踪中断不可跨越，非桌面系输入不可沿用桌面坐标。"""
    with pytest.raises(ValueError, match=error):
        load_inputs(_inputs(tmp_path, **options), tmp_path, "solve")


@pytest.mark.parametrize(
    ("bad_time", "error"),
    [
        ({"capture_backend": "opencv", "offset_s": .015}, "OpenCV"),
        ({"capture_backend": "opencv", "timestamp_source": "eof", "offset_s": .015}, "OpenCV"),
        ({"offset_s": .015}, "取戳来源"),
        ({"acceptance": "external", "offset_s": .015}, "--timestamp-source"),
        ({"capture_backend": "v4l2", "timestamp_source": "invalid", "offset_s": .015}, "取戳来源"),
        (None, "缺少时间标定"),
        ({"capture_backend": "v4l2", "timestamp_source": "eof", "offset_s": float("nan")}, "offset_s"),
    ],
)
def test_load_inputs_refuses_non_v4l2_or_untagged_umi_time(tmp_path, bad_time, error):
    """桌面求解阶段必须拒绝 OpenCV 用户态偏移和缺少 V4L2 取戳来源的 UMI 时间标定。"""
    cfg = _inputs(tmp_path)
    snapshot = yaml.safe_load(cfg["umi_calibration"].read_text())
    snapshot["time"] = bad_time
    cfg["umi_calibration"].write_text(yaml.safe_dump(snapshot))
    with pytest.raises(ValueError, match=error):
        load_inputs(cfg, tmp_path, "solve")


@pytest.mark.parametrize("recorded_source, error", [("soe", "soe.*eof"), (None, "缺少.*取戳点")])
def test_solve_rejects_mismatched_or_missing_recorded_source(tmp_path, recorded_source, error):
    """直接读取单个 MCAP 时也必须按其内嵌取戳点核对标定。"""
    cfg = _inputs(tmp_path, recorded_source=recorded_source)
    cfg["umi_mcap"] = mcap_files(cfg["umi_mcap"])[0]
    with pytest.raises(ValueError, match=error):
        load_inputs(cfg, tmp_path, "solve")


def test_solve_checks_source_in_later_image_shards(tmp_path):
    """首片与标定一致时，后续图像分片仍须单独核对取戳点。"""
    cfg = _inputs(tmp_path)
    root = cfg["umi_mcap"]
    with Ros2McapBagWriter(tmp_path / "second") as writer:
        writer.write_timestamp_source("soe")
        writer.write_compressed_image(480_000_000, "camera", _image(0))
    first, = mcap_files(root)
    second = writer.mcap_path.rename(root / "bag_1.mcap")
    manifest = root / "metadata.yaml"
    metadata = yaml.safe_load(manifest.read_text())
    metadata["rosbag2_bagfile_information"]["relative_file_paths"] = [first.name, second.name]
    manifest.write_text(yaml.safe_dump(metadata))
    with pytest.raises(ValueError, match=r"bag_1\.mcap.*soe.*eof"):
        load_inputs(cfg, tmp_path, "solve")


def test_legacy_wrist_observations_can_verify_with_new_configuration(tmp_path):
    """旧目录采样可直接用于新验收流程，区域和采集容差记录可省略。"""
    cfg = _inputs(tmp_path)
    path = tmp_path / "wrist/V01/sample.json"
    sample = json.loads(path.read_text())
    del sample["region"]
    path.write_text(json.dumps(sample))
    _, wrist, *_ = load_inputs(cfg, tmp_path, "verify")
    assert wrist[0]["group"] == "V01" and set(wrist[0]["corners"]) == {0, 1, 2}


def test_wrist_optics_and_hand_eye_convention(tmp_path):
    """外参两个方向应相符，图像尺寸必须与腕部流自身的内参一致。"""
    cfg = _inputs(tmp_path)
    path = Path(cfg["hand_eye"])
    payload = yaml.safe_load(path.read_text())
    payload["T_flange_cam"] = np.eye(4).tolist()
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="外参"):
        load_inputs(cfg, tmp_path, "solve")
    path.write_text(yaml.safe_dump({"T_flange_cam": np.eye(4).tolist()}))
    path = Path(cfg["wrist_intrinsics"])
    intrinsics = yaml.safe_load(path.read_text())
    intrinsics["cam0"]["resolution"] = [640, 480]
    path.write_text(yaml.safe_dump(intrinsics))
    with pytest.raises(ValueError, match="分辨率"):
        load_inputs(cfg, tmp_path, "solve")


def test_no_steady_frames_retains_source_time_and_reason(tmp_path):
    """无任何代表帧时仍能在失败诊断中找到每个 MCAP 原图。"""
    with pytest.raises(ValueError, match="停稳") as error:
        load_inputs(_inputs(tmp_path, gap=True), tmp_path, "solve")
    rejected = error.value.diagnostics["umi"]["rejected"]
    assert [row["frame_index"] for row in rejected] == [0, 1, 2]
    assert [row["image_stamp_ns"] for row in rejected] == [420000000, 440000000, 460000000]
    assert all(row["reason"] == "outside_steady_window" for row in rejected)


@pytest.mark.parametrize("field", ["work_frame", "timing", "state_before", "T_base_flange", "stability"])
def test_reject_wrist_sample_with_inconsistent_evidence(tmp_path, field):
    """坐标系、来源、时序、法兰均值和静止记录必须能由原始采样核对。"""
    cfg = _inputs(tmp_path)
    path = tmp_path / "wrist/R01/sample.json"
    sample = json.loads(path.read_text())
    if field == "work_frame":
        sample[field] = "User"
    elif field == "timing":
        sample[field]["image_ros_ns"] = 600000000
    elif field == "state_before":
        del sample[field]
    elif field == "stability":
        sample[field]["joint_range_rad"][4] = .02
    else:
        sample[field][0][3] += .05
    path.write_text(json.dumps(sample))
    with pytest.raises(ValueError, match="R01") as error:
        load_inputs(cfg, tmp_path, "solve")
    assert error.value.diagnostics["wrist"][-1]["group"] == "R01"


def test_stationary_view_groups_select_sharp_tag_once_and_skip_motion(tmp_path):
    """两处停稳各选一帧，移动段无权拉高覆盖。"""
    cfg = _inputs(tmp_path)
    sharp = _image(0)
    gray = cv2.imdecode(np.frombuffer(sharp, np.uint8), cv2.IMREAD_GRAYSCALE)
    blurred = cv2.imencode(".jpg", cv2.GaussianBlur(gray, (11, 11), 1.8))[1].tobytes()
    with Ros2McapBagWriter(cfg["umi_mcap"], overwrite=True) as writer:
        writer.write_timestamp_source("eof")
        for ms in range(0, 2001, 20):
            x = np.clip((ms - 800) / 400, 0, 1) * .15
            writer.write_pose_stamped(ms * 10**6, "table", [x, 0, 0, 0, 0, 0, 1])
        for ms, jpeg in [(200, blurred), (440, sharp), (500, blurred),
                         (980, _image(0, 2)), (1500, sharp)]:
            writer.write_compressed_image(ms * 10**6, "camera", jpeg)
    umi, _, _, _, report = load_inputs(cfg, tmp_path, "solve")
    assert [view["group"] for view in umi] == ["U01", "U02"]
    assert [row["frame_index"] for row in report["umi"]["selected"]] == [1, 4]
    assert [row["frame_index"] for row in report["umi"]["rejected"]] == [0, 2, 3]


def test_mcap_files_matches_ros_manifest_then_numeric_split_sequence(tmp_path):
    """来源摘要与实际读取共用同一分片清单，无清单时编号 2 在 10 之前。"""
    splits = ["umi_1.mcap", "umi_2.mcap", "umi_10.mcap"]
    for name in splits:
        (tmp_path / name).touch()
    assert [f.name for f in mcap_files(tmp_path)] == splits
    meta = tmp_path / "metadata.yaml"
    meta.write_text(yaml.safe_dump({"rosbag2_bagfile_information": {"relative_file_paths": [splits[2]]}}))
    assert mcap_files(tmp_path) == [tmp_path / splits[2]]
    meta.write_text(yaml.safe_dump({"rosbag2_bagfile_information": {"relative_file_paths": ["../other.mcap"]}}))
    with pytest.raises(ValueError, match="分片"):
        mcap_files(tmp_path)


def _write_wrist_bag(root, *, primary=0, frame="base_link", fault=None, split=True):
    """按 ROS 2 采集器格式写入分片，故意令图像头时间与录包时间不同。"""
    root.mkdir(parents=True)
    board = {"target_type": "discrete_apriltags", "tagFamily": "tag36h11",
             "primaryTagId": primary, "tagSize": .055}
    session = {
        "capture_mode": "discrete_apriltags", "extrinsic_locked": True, "board": board,
        "base_frame": "base_link", "flange_frame": "Link7",
        "camera_frame": "wrist_camera_optical_frame",
        "pose_convention": "base_from_flange, xyz m, quaternion xyzw",
        "prior_flange_from_camera": _matrix([-.04, 0, 0]).tolist(),
        "camera": {"model": "fisheye", "K": [200, 0, 160, 0, 200, 120, 0, 0, 1],
                   "D": [0] * 4, "width": 320, "height": 240},
    }
    if fault == "intrinsics":
        session["camera"]["K"][0] = 210
    if fault == "extrinsics":
        session["prior_flange_from_camera"][0][3] = .04
    schemas = {
        "sample_image": "sensor_msgs/msg/CompressedImage",
        "sample_flange_pose": "geometry_msgs/msg/PoseStamped",
        **dict.fromkeys(("sample_meta", "sample_rejected", "session"), "std_msgs/msg/String"),
    }

    def cdr_json(value):
        """编码 std_msgs/msg/String 的小端 CDR 负载。"""
        data = json.dumps(value).encode() + b"\0"
        return b"\x00\x01\x00\x00" + struct.pack("<I", len(data)) + data

    records = [("session", 100, cdr_json(session))]
    tags = (0, 1, 2) if primary in (0, 1) else (primary, 2)
    for index, stamp in enumerate((120, 140, 160)):
        records.extend([
            ("sample_image", stamp, encode_compressed_image(stamp - 10, session["camera_frame"],
                                                           "jpeg", _image(*tags))),
            ("sample_flange_pose", stamp, encode_pose_stamped(stamp, frame, [1., index, 0., 0., 0., 0., 1.])),
            ("sample_meta", stamp, cdr_json({"index": index, "primary_tag_id": primary,
                                             "image_receive_ns": stamp})),
        ])
    records.append(("sample_rejected", 180, cdr_json({"index": 1})))
    if fault == "missing":
        del records[2]
    if fault == "duplicate":
        records.insert(3, records[2])
    batches = (records[:2], records[2:]) if split else (records,)
    for i, batch in enumerate(batches):
        with (root / f"part_{i}.mcap").open("wb") as stream:
            writer = Writer(stream)
            writer.start(profile="ros2")
            channels = {key: writer.register_channel(
                f"/hand_eye/{key}", "cdr", writer.register_schema(name, "ros2msg", b"")
            ) for key, name in schemas.items()}
            for key, stamp, data in batch:
                writer.add_message(channels[key], log_time=stamp, publish_time=stamp, data=data)
            writer.finish()


@pytest.mark.parametrize("phase", ["solve", "verify"])
def test_wrist_mcap_pairs_across_files_and_applies_undo(tmp_path, phase):
    """独立录包按 log_time 配对，撤销的样本跳过，外参只乘一次。"""
    cfg = _inputs(tmp_path, wrist_fisheye=True)
    capture = tmp_path / "capture"
    _write_wrist_bag(capture / "bag", primary=int(phase == "verify"))
    bag = capture if phase == "solve" else capture / "bag"
    _, wrist, _, _, diagnostics = load_inputs(cfg, tmp_path, phase, wrist_mcap=bag)
    prefix = "R" if phase == "solve" else "V"
    assert [view["group"] for view in wrist] == [f"{prefix}01", f"{prefix}03"]
    assert set(wrist[0]["corners"]) == {0, 1, 2}
    np.testing.assert_allclose(wrist[1]["T_parent_cam"][:3, 3], [.96, 2., 0.])
    assert diagnostics["wrist_mcap"]["started_ns"] == 100
    assert [row["index"] for row in diagnostics["wrist"] if row.get("reason") == "已撤销"] == [1]


def test_wrist_mcap_accepts_registered_primary_other_than_anchor(tmp_path):
    """单文件录包可用任意已登记的采集主标签。"""
    cfg = _inputs(tmp_path, wrist_fisheye=True)
    cfg["tags"][5] = {"size_m": .055}
    root = tmp_path / "capture"
    _write_wrist_bag(root, primary=5, split=False)
    cfg["wrist_solve_mcap"] = root / "part_0.mcap"
    _, wrist, *_ = load_inputs(cfg, tmp_path, "solve")
    assert all(set(view["corners"]) == {2, 5} for view in wrist)


@pytest.mark.parametrize(("options", "message"), [
    ({"frame": "world"}, "base_link"), ({"primary": 9}, "主标签"),
    ({"fault": "intrinsics"}, "内参"), ({"fault": "extrinsics"}, "外参"),
    ({"fault": "missing"}, "不完整"), ({"fault": "duplicate"}, "重复"),
])
def test_wrist_mcap_reports_invalid_input(tmp_path, options, message):
    """录包结构或采集信息不符时失败，并报告来源和原因。"""
    cfg = _inputs(tmp_path, wrist_fisheye=True)
    cfg["wrist_solve_mcap"] = tmp_path / "wrist-bag"
    _write_wrist_bag(cfg["wrist_solve_mcap"], **options)
    with pytest.raises(ValueError, match=message) as error:
        load_inputs(cfg, tmp_path, "solve")
    assert "wrist-bag" in str(error.value)
