"""用真实压缩图片和 ROS2 MCAP 验证实物基座标定的观测读取。"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from handumi.calibration.robot_table_inputs import load_inputs, mcap_files
from handumi.utils.ros2_mcap import Ros2McapBagWriter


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


def _inputs(tmp_path, *, frame="table", gap=False):
    """创建一个有不同标签组合的停稳区间，图像记录时间故意偏离图像头。"""
    snapshot = {
        "intrinsics": [200., 200., 160., 120.], "resolution": [320, 240],
        "distortion": [0.] * 4, "tracker_camera": _matrix([0., .2, 0.]).tolist(),
        "time": {"accepted": True, "offset_s": .015},
    }
    wrist = dict(intrinsics=snapshot["intrinsics"], resolution=snapshot["resolution"],
                 distortion_model="radtan", distortion_coeffs=[0.] * 5)
    cfg = {"tag_family": "tag36h11",
           "limits_mm": {zone: {"horizontal": 4, "height": 2} for zone in ("grasp", "place")},
           "tags": {id_: {"size_m": .055, "role": "holdout" if id_ == 1 else "fit"}
                    for id_ in (0, 1, 2)}}
    for key, data in (("umi_calibration", snapshot), ("wrist_intrinsics", {"cam0": wrist}),
                      ("hand_eye", {"cam0": {"T_cam_hand": _matrix([.04, 0, 0]).tolist()}})):
        cfg[key] = tmp_path / (key + ".yaml")
        cfg[key].write_text(yaml.safe_dump(data))
    cfg["desk_frame"] = tmp_path / "desk.frame"
    cfg["desk_frame"].write_text("8 9 10 1 0 0 0\n")
    cfg["umi_mcap"] = tmp_path / "bag"
    with Ros2McapBagWriter(cfg["umi_mcap"]) as writer:
        for ms in range(0, 1001, 20):
            if gap and 300 <= ms <= 700:
                continue
            quat = Rotation.from_euler("z", ms * 0.001, degrees=True).as_quat()
            writer.write_pose_stamped(ms * 10**6, frame, [ms * 1e-6, 0., 0., *quat])
        for ms, ids in ((420, (0, 1)), (440, (0, 2)), (460, (1,))):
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


def test_load_inputs_selects_role_before_ranking_and_applies_transform_once(tmp_path):
    """求解帧按求解标签单独挑选，插值采用图像头加偏移，desk.frame 不再相乘。"""
    cfg = _inputs(tmp_path)
    umi, wrist, umi_cam, wrist_cam, diagnostics = load_inputs(cfg, tmp_path, "solve")
    assert len(umi) == len(wrist) == 1
    assert set(umi[0]["corners"]) == set(wrist[0]["corners"]) == {0, 2}
    assert wrist[0]["group"] == "R01"
    np.testing.assert_allclose(wrist[0]["T_parent_cam"][:3, 3], [.96, 0, 0])
    expected = _matrix([.000455, 0, 0])
    expected[:3, :3] = Rotation.from_euler("z", .455, degrees=True).as_matrix()
    np.testing.assert_allclose(umi[0]["T_parent_cam"], expected @ _matrix([0, .2, 0]), atol=1e-9)
    assert np.shape(umi[0]["corners"][0]) == (4, 2)
    assert umi_cam["model"] == "equidistant" and wrist_cam["model"] == "pinhole"
    assert "455000000" in json.dumps(diagnostics, allow_nan=False)
    (tmp_path / "wrist/R01/sample.json").write_text("broken fit sample")
    umi, wrist, *_ = load_inputs(cfg, tmp_path, "verify")
    assert len(umi) == len(wrist) == 1
    assert set(umi[0]["corners"]) == set(wrist[0]["corners"]) == {1}
    assert wrist[0]["group"] == "V01" and wrist[0]["region"] == "grasp"


@pytest.mark.parametrize(("options", "error"), [({"gap": True}, "停稳"), ({"frame": "world"}, "table")])
def test_load_inputs_refuses_tracking_gap_or_wrong_frame(tmp_path, options, error):
    """跟踪中断不可跨越，非桌面系输入不可沿用桌面坐标。"""
    with pytest.raises(ValueError, match=error):
        load_inputs(_inputs(tmp_path, **options), tmp_path, "solve")


def test_unzoned_holdout_accepts_absent_region_and_legacy_still_checks_it(tmp_path):
    """平铺容差的新会话省略区域，旧双区会话仍拒绝区域缺失的验收样本。"""
    cfg = _inputs(tmp_path)
    path = tmp_path / "wrist/V01/sample.json"
    sample = json.loads(path.read_text())
    del sample["region"]
    sample["capture_limits_mm"] = {"horizontal": 5, "height": 3}
    path.write_text(json.dumps(sample))
    cfg["limits_mm"] = {"horizontal": 5, "height": 3}
    _, wrist, *_ = load_inputs(cfg, tmp_path, "verify")
    assert wrist[0]["group"] == "V01" and wrist[0].get("region") is None
    cfg["limits_mm"] = {zone: {"horizontal": 4, "height": 2} for zone in ("grasp", "place")}
    with pytest.raises(ValueError, match="区域"):
        load_inputs(cfg, tmp_path, "verify")


def test_holdout_binds_flat_limits_as_registered_before_capture(tmp_path):
    """新采集的 V 组仅供采集前已确定的水平和高度容差验收。"""
    cfg = _inputs(tmp_path)
    cfg["limits_mm"] = {"horizontal": 5, "height": 3}
    path = tmp_path / "wrist/V01/sample.json"
    sample = json.loads(path.read_text())
    with pytest.raises(ValueError, match="容差"):
        load_inputs(cfg, tmp_path, "verify")
    sample["capture_limits_mm"] = {"horizontal": 5., "height": 3.}
    path.write_text(json.dumps(sample))
    assert load_inputs(cfg, tmp_path, "verify")[1][0]["group"] == "V01"
    cfg["limits_mm"]["height"] = 4
    with pytest.raises(ValueError, match="容差"):
        load_inputs(cfg, tmp_path, "verify")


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
    """两处停稳各选一帧，留出模糊标签不影响求解帧，移动段无权拉高覆盖。"""
    cfg = _inputs(tmp_path)
    sharp = _image(0)
    gray = cv2.imdecode(np.frombuffer(sharp, np.uint8), cv2.IMREAD_GRAYSCALE)
    blurred = cv2.imencode(".jpg", cv2.GaussianBlur(gray, (11, 11), 1.8))[1].tobytes()
    with Ros2McapBagWriter(cfg["umi_mcap"], overwrite=True) as writer:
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
