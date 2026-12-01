"""验证 RM75B 腕部停稳采集的时序、实际位姿和文件发布。"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/capture_rm75b_table.py"
SPEC = importlib.util.spec_from_file_location("capture_rm75b_table", SCRIPT)
capture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capture)
NSEC = 1_000_000_000


def arm_responses(x=0.3):
    """构造来自同一次 SDK 查询的原始和四元数状态。"""
    pose = NS(position=NS(x=x, y=0.2, z=0.1), orientation=NS(x=0, y=0, z=0, w=1))
    values = dict(dof=7, err=0, err_len=0, joint=[0] * 7)
    return NS(pose=pose, **values), NS(pose=[x, 0.2, 0.1, 0, 0, 0], **values)


class Source:
    """提供停稳段、同机图像与两次 SDK 读数的模拟 ROS 数据源。"""

    def __init__(self):
        """初始化带有正深度和静止关节记录的正常样本。"""
        self.names = ("Base", "Arm_Tip")
        self.end_x = 0.3005
        self.samples = [(t, np.zeros(7)) for t in range(NSEC, 3 * NSEC, 10_000_000)]
        self.clock = 2 * NSEC
        self.image = NS(header=NS(stamp=NS(sec=2, nanosec=40_000_000),
                                  frame_id="wrist_camera_optical_frame"),
                        format="jpeg", data=cv2.imencode(".jpg", np.zeros((8, 10), np.uint8))[1])
        self.read_count = 0

    def prepare(self):
        """模拟已覆盖当前停稳窗口。"""

    def read_frames(self):
        """返回当前坐标系名称。"""
        return self.names

    def state(self):
        """生成一次控制器实际法兰反馈。"""
        self.read_count += 1
        self.clock += 20_000_000
        result, raw = arm_responses(0.3 if self.read_count == 1 else self.end_x)
        return capture.arm_reading(result, raw, self.clock - 15_000_000, self.clock)

    def fresh_image(self, after_ns):
        """模拟依次收到新鲜图像，推进同机时钟。"""
        self.clock += 20_000_000
        return self.image, self.clock

    def motion_window(self, start_ns, end_ns):
        """验证连续关节位置反馈。"""
        return capture.joint_window(self.samples, start_ns, end_ns)


def test_sample_preserves_sdk_measurements_group_and_timing(tmp_path):
    """原始 JPEG 和 SDK 时序完整落盘，同一组号不能覆盖。"""
    source = Source()
    sample, jpeg = capture.capture_group(source, "V01", "grasp")
    capture.save_group(tmp_path, sample, jpeg)
    saved = json.loads((tmp_path / "wrist/V01/sample.json").read_text())
    assert saved["group"] == "V01" and saved["region"] == "grasp"
    assert saved["frame_id"] == "wrist_camera_optical_frame"
    assert saved["T_base_flange"][0][3] == pytest.approx(0.30025)
    assert saved["timing"]["image_stamp_source"] == "host_ros_uvc_receive"
    assert saved["state_before"]["raw_pose_m_rad"] == [0.3, 0.2, 0.1, 0, 0, 0]
    assert (tmp_path / "wrist/V01/image.jpg").read_bytes() == jpeg
    with pytest.raises(FileExistsError):
        capture.save_group(tmp_path, sample, jpeg)


@pytest.mark.parametrize("cause", ["frames", "motion", "stale_image", "wrong_optics"])
def test_rejects_invalid_capture(cause):
    """拒绝错误坐标系、移动、过时腕图和相机帧不匹配。"""
    source = Source()
    if cause == "frames":
        source.names = ("User", "Arm_Tip")
    elif cause == "motion":
        source.end_x = 0.36
    elif cause == "stale_image":
        source.image.header.stamp.nanosec = 10
    else:
        source.image.header.frame_id = "different_optical_frame"
    with pytest.raises(ValueError):
        capture.capture_group(source, "R01", None)


def test_joint_coverage_rejects_gaps_and_transient_motion():
    """两端相同的反馈也必须覆盖中间整个窗口。"""
    samples = Source().samples
    capture.joint_window(samples, 1_100_000_000, 1_900_000_000)
    samples[50][1][2] = 0.03
    with pytest.raises(ValueError, match="移动"):
        capture.joint_window(samples, 1_100_000_000, 1_900_000_000)
    with pytest.raises(ValueError, match="中断"):
        capture.joint_window(samples[:25] + samples[55:], 1_100_000_000, 1_900_000_000)


@pytest.mark.parametrize(("err_len", "err"), [(0, 0), (0, 4100), (1, 0)])
def test_accepts_driver_no_error_states(err_len, err):
    """驱动错误列表为空时忽略首码，单个零码也表示成功。"""
    converted, raw = arm_responses()
    for msg in (converted, raw):
        msg.err_len, msg.err = err_len, err
    reading = capture.arm_reading(converted, raw, 0, 100)
    assert reading["position_m"] == [0.3, 0.2, 0.1]


@pytest.mark.parametrize("reply", ["converted", "raw"])
@pytest.mark.parametrize(("err_len", "err"), [(1, 4100), (2, 0)])
def test_rejects_sdk_errors_in_either_reply(reply, err_len, err):
    """任一反馈含非零错误码或多个错误时拒绝采样。"""
    converted, raw = arm_responses()
    msg = converted if reply == "converted" else raw
    msg.err_len, msg.err = err_len, err
    with pytest.raises(ValueError, match="SDK"):
        capture.arm_reading(converted, raw, 0, 100)


def test_rejects_invalid_group_or_region():
    """非法组号和缺少区域的验收记录不能进入会话。"""
    for text in ("../R01", "V03", "R01 place", "V01 other"):
        with pytest.raises(ValueError):
            capture.parse_group(text)
    assert capture.parse_group("v03 place") == ("V03", "place")


def test_timeout_drains_previous_reply_before_retry():
    """无请求 ID 的两种回复全部到齐后，才能发下一次同类请求。"""
    batch = capture.ReplyBatch(("raw", "state"))
    queued = []
    sent = []
    clock = iter(range(100, 1000))

    def wait_for(predicate):
        """逐个投递模拟回复，到达超时边界即停止。"""
        while not predicate():
            if not queued:
                raise TimeoutError
            key, value = queued.pop(0)
            batch.receive(key, value)

    def publish():
        """记录查询批次并准备新请求的两个回复。"""
        sent.append(True)
        if len(sent) == 2:
            queued.extend([("state", "new state"), ("raw", "new raw")])

    queued.append(("state", "old state"))
    with pytest.raises(TimeoutError):
        batch.query(publish, wait_for, clock.__next__)
    with pytest.raises(TimeoutError):
        batch.query(publish, wait_for, clock.__next__)
    assert len(sent) == 1
    queued.append(("raw", "old raw"))
    _, _, actual = batch.query(publish, wait_for, clock.__next__)
    assert actual == {"state": "new state", "raw": "new raw"}


def test_next_interactive_capture_rebuilds_stability_history():
    """操作者停顿后清空旧反馈，并在第一次 SDK 查询前取得新的连续 0.5 秒。"""
    from collections import deque

    inputs = capture.RosInputs.__new__(capture.RosInputs)
    inputs.joints = deque([(NSEC // 2, np.zeros(7)), (NSEC, np.zeros(7))])
    inputs.now = lambda: 4 * NSEC

    def wait_for(predicate):
        """在全新关节窗口内重放 50 个等长间隔。"""
        assert not inputs.joints
        for i in range(50):
            inputs.joints.append((4 * NSEC + i * 10_000_000, np.zeros(7)))
            assert not predicate()
        inputs.joints.append((4 * NSEC + 500_000_000, np.zeros(7)))
        assert predicate()

    inputs.wait = wait_for
    inputs.prepare()
