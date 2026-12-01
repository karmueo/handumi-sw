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


class FakeMotion:
    """按可控位置模拟受保护运动和腕图目标检测。"""

    def __init__(self):
        """准备虚拟手眼外参和可控的丢标时刻。"""
        self.flange_from_camera = np.eye(4)
        self.corners = {0: None, 1: None}
        self.moves = 0
        self.hidden = {1}

    def observe(self, sample, jpeg):
        """第一次运动后模拟标签短暂离开视野。"""
        return {} if self.moves in self.hidden else {0: np.eye(4), 1: np.eye(4)}

    def plan(self, tag, target, reference, previous, *, poll):
        """以实测关节为起点规划下一姿态。"""
        poll()
        return np.zeros(7)

    def move(self, joints, *, poll):
        """模拟运动并在等待中响应键盘。"""
        self.moves += 1
        poll()


def test_auto_skips_hidden_target_and_resumes(tmp_path, monkeypatch):
    """失去标签不增加组数，运动中暂停可继续，已保存编号不会覆盖。"""
    motion = FakeMotion()
    events = iter(["r", "a", "a"])

    def key(timeout):
        """按采集状态模拟开始和暂停按键。"""
        if timeout > 0:
            return next(events)
        if motion.moves == 2 and not getattr(motion, "paused_once", False):
            motion.paused_once = True
            return " "
        return None

    def frame(source, group, region):
        """为当前位置构造腕图与实测法兰记录。"""
        pose = np.eye(4)
        pose[0, 3] = motion.moves * 0.01
        return {"group": group, "region": region, "T_base_flange": pose.tolist()}, b"jpeg"

    monkeypatch.setattr(capture, "capture_group", frame)
    capture.run_auto(NS(now=lambda: 0, read_frames=lambda: ("Base", "Arm_Tip")), motion, tmp_path, "solve", 2, key)
    assert sorted(p.name for p in (tmp_path / "wrist").iterdir()) == ["R01", "R02"]
    assert motion.moves == 4
    assert "ID 0" in (tmp_path / "wrist_failures.jsonl").read_text()
    capture.run_auto(NS(now=lambda: 0, read_frames=lambda: ("Base", "Arm_Tip")), motion, tmp_path, "solve", 2, key)
    assert motion.moves == 4


def test_frame_change_after_reference_prevents_motion(tmp_path, monkeypatch):
    """锁定参考位后发生工具系切换，应在首次发令前中止。"""
    motion = FakeMotion()
    keys = iter(["r", "a"])
    monkeypatch.setattr(capture, "capture_group", lambda *_: (
        {"T_base_flange": np.eye(4).tolist()}, b"jpeg"))
    with pytest.raises(RuntimeError, match="Arm_Tip"):
        capture.run_auto(NS(now=lambda: 0, read_frames=lambda: ("Base", "Tool")), motion,
                         tmp_path, "solve", 2,
                         lambda wait: next(keys) if wait else None)
    assert motion.moves == 0


def test_missing_target_has_bounded_attempts(tmp_path, monkeypatch):
    """持续丢标必须有界结束，失败的腕图不占用任何编号。"""
    motion = FakeMotion()
    motion.hidden = set(range(1, 20))
    keys = iter(["r", "a"])
    monkeypatch.setattr(capture, "capture_group", lambda *_: (
        {"T_base_flange": np.eye(4).tolist()}, b"jpeg"))
    with pytest.raises(RuntimeError, match="仅获得 0/2"):
        capture.run_auto(NS(now=lambda: 0, read_frames=lambda: ("Base", "Arm_Tip")), motion,
                         tmp_path, "solve", 2,
                         lambda wait: next(keys) if wait else None)
    assert motion.moves == 6
    assert not (tmp_path / "wrist").exists()


def test_verify_needs_registered_id1_before_keys_or_motion(tmp_path):
    """没有登记留出标签时提示先编辑会话，不等待按键或移动手臂。"""
    motion = FakeMotion()
    motion.corners = {0: np.zeros((4, 3))}
    with pytest.raises(ValueError, match="登记 ID 1"):
        capture.run_auto(None, motion, tmp_path, "verify", 4, lambda _: pytest.fail("进入了键盘等待"))


def test_verify_excludes_existing_fit_pose_and_records_predeclared_limits(tmp_path, monkeypatch):
    """首个候选重复求解姿态时换点，并将事前容差绑定到实际采集的四张 V 图。"""
    (tmp_path / "config.yaml").write_text("limits_mm: {horizontal: 4, height: 2}")
    motion = FakeMotion()
    motion.hidden.clear()
    keys = iter(["r", "a"])

    def frame(source, group, region):
        """为当前位置构造腕图与实测法兰记录。"""
        pose = np.eye(4)
        pose[0, 3] = motion.moves * .02
        return {"T_base_flange": pose.tolist(), "group": group, "region": region}, b"jpeg"

    motion.moves = 1
    capture.save_group(tmp_path, *frame(None, "R01", None))
    motion.moves = 0
    monkeypatch.setattr(capture, "capture_group", frame)
    capture.run_auto(NS(now=lambda: 0, read_frames=lambda: ("Base", "Arm_Tip")),
                     motion, tmp_path, "verify", 4, lambda wait: next(keys) if wait else None)
    assert motion.moves == 5
    for path in (tmp_path / "wrist").glob("V*/sample.json"):
        assert json.loads(path.read_text())["capture_limits_mm"] == {"horizontal": 4, "height": 2}


def test_resume_solve_replaces_missing_independent_view(tmp_path, monkeypatch, capsys):
    """两个相同的历史 R 位姿只计一次，续采保留原编号并报告重复组。"""
    motion = FakeMotion()
    motion.hidden.clear()
    for group in ("R01", "R02"):
        capture.save_group(tmp_path, {"group": group, "T_base_flange": np.eye(4).tolist()}, b"old")

    def frame(source, group, region):
        """返回当前位置的模拟法兰位姿。"""
        pose = np.eye(4)
        pose[0, 3] = .02 * motion.moves
        return {"group": group, "T_base_flange": pose.tolist()}, b"new"

    monkeypatch.setattr(capture, "capture_group", frame)
    keys = iter(["r", "a"])
    capture.run_auto(NS(read_frames=lambda: ("Base", "Arm_Tip")), motion, tmp_path, "solve", 2,
                     lambda timeout: next(keys) if timeout else None)
    assert (tmp_path / "wrist/R03/image.jpg").read_bytes() == b"new"
    output = capsys.readouterr().out
    assert "R01" in output and "R02" in output and "重复" in output


@pytest.mark.parametrize("existing", ["R01", "V01"])
def test_resume_verify_reports_conflicting_groups(tmp_path, existing):
    """恢复验收时指出与历史 R 组或 V 组重复的组号。"""
    limits = {"horizontal": 4, "height": 2}
    (tmp_path / "config.yaml").write_text(json.dumps({"limits_mm": limits}))
    for group in (existing, "V02"):
        capture.save_group(tmp_path, {"group": group, "T_base_flange": np.eye(4).tolist(),
                                      "capture_limits_mm": limits}, b"image")
    with pytest.raises(ValueError, match="重复") as exc:
        capture.run_auto(None, FakeMotion(), tmp_path, "verify", 4, lambda _: "q")
    assert existing in str(exc.value) and "V02" in str(exc.value)


@pytest.mark.parametrize("record", [{}, {"capture_limits_mm": {"horizontal": True, "height": 2}}])
def test_resume_verify_requires_recorded_limits(tmp_path, record):
    """恢复历史 V 组前必须核对采集时记录的数值容差。"""
    (tmp_path / "config.yaml").write_text("limits_mm: {horizontal: 1, height: 2}")
    capture.save_group(tmp_path, {"group": "V01", "T_base_flange": np.eye(4).tolist(), **record}, b"image")
    with pytest.raises(ValueError, match="容差") as exc:
        capture.run_auto(None, FakeMotion(), tmp_path, "verify", 4, lambda _: "q")
    assert "V01" in str(exc.value)


def test_prepare_waits_for_settling_after_move():
    """MoveJ 返回后仍有余振时，必须等到完整半秒静止再发首次查询。"""
    from collections import deque

    source = capture.RosInputs.__new__(capture.RosInputs)
    source.joints = deque()
    source.now = lambda: NSEC

    def wait_for(predicate):
        """依次注入含余振的关节反馈，直到移动窗口完全静止。"""
        for i in range(71):
            position = .02 if i < 20 else 0.
            source.joints.append((NSEC + i * 10_000_000, np.full(7, position)))
            if i < 70:
                assert not predicate()
        assert predicate()

    source.wait = wait_for
    source.prepare()
