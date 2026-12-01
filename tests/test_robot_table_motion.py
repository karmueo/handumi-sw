"""用合成标签和模拟驱动验证腕部自动视角与受保护运动。"""

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest
import yaml

MODULE = Path(__file__).resolve().parents[1] / "tools/rm75b_table_motion.py"
spec = importlib.util.spec_from_file_location("rm75b_table_motion", MODULE)
motion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(motion)


def test_reference_uses_measured_flange_and_configured_camera(tmp_path):
    """从实测法兰和反向手眼参数还原登记标签，无须桌面标定。"""
    cam = dict(intrinsics=[550, 550, 319.5, 239.5], distortion_model="pinhole",
               distortion_coeffs=[0.] * 5, resolution=[640, 480])
    inverse = np.eye(4)
    inverse[0, 3] = -.04
    cfg = dict(tag_family="tag36h11", wrist_intrinsics="cam.yaml", hand_eye="ext.yaml",
               tags={0: dict(role="fit", size_m=.055), 1: dict(role="holdout", size_m=.055)})
    for name, data in (("config.yaml", cfg), ("cam.yaml", {"cam0": cam}),
                       ("ext.yaml", {"cam0": {"T_cam_hand": inverse.tolist()}})):
        (tmp_path / name).write_text(yaml.safe_dump(data))
    vision = motion.TagVision(tmp_path)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    gray = np.full((480, 640), 255, dtype=np.uint8)
    gray[190:290, 270:370] = cv2.aruco.generateImageMarker(dictionary, 0, 100)
    gray[10:60, 10:60] = cv2.aruco.generateImageMarker(dictionary, 3, 50)
    jpeg = cv2.imencode(".jpg", gray)[1].tobytes()
    flange = np.eye(4)
    flange[1, 3] = .2
    poses = vision.observe({"T_base_flange": flange.tolist()}, jpeg)
    assert set(poses) == {0}
    np.testing.assert_allclose(poses[0][:3, 3], [.04, .2, .304], atol=.003)
    assert poses[0][2, 2] < -.99


def test_guarded_dispatch_rechecks_path_before_submitting(monkeypatch):
    """若路径复检失败，即使之前规划成功也不得向机械臂下发。"""
    driver = object.__new__(motion.TableMotion)
    driver.source = NS(read_frames=lambda: ("Base", "Arm_Tip"))
    driver.settings = NS(joint_limit_margin_rad=.1, max_joint_step_rad=1.2)
    driver.kinematics = NS(within_limits=lambda *args: True)
    driver.keepout = NS(check=lambda *args: "越界")
    monkeypatch.setattr(driver, "_start_joints", lambda poll: np.zeros(7))
    with pytest.raises(ValueError, match="越界"):
        driver.move(np.ones(7), poll=lambda: None)


@pytest.mark.parametrize("unknown", [True, False])
def test_pause_waits_for_controller_stop_result(unknown):
    """暂停发停止并等待本次服务的最终结果，只有已确认状态才能继续。"""
    events = []

    def spin(_timeout):
        """模拟驱动返回停止结果。"""
        events.append("spin")

    driver = object.__new__(motion.TableMotion)
    driver._spin = spin
    driver.stop = lambda: events.append("stop")
    driver.connection = ""
    result = NS(motion_state_unknown=unknown, success=False, reason="stopped", connection_id="controller1")
    future = NS(done=lambda: "spin" in events, result=lambda: result)

    def pause():
        """模拟运动中收到暂停输入。"""
        raise InterruptedError("暂停")

    with pytest.raises(RuntimeError if unknown else InterruptedError):
        driver._await_move(future, pause)
    assert events == ["stop", "spin"]
    if not unknown:
        assert driver.connection == "controller1"


def test_single_anchor_session_can_collect_fit_samples(tmp_path):
    """只登记求解锚点时允许启动 R 组，保留缺失 ID 1 供验收入口判定。"""
    camera = dict(intrinsics=[550, 550, 320, 240], distortion_model="equidistant",
                  distortion_coeffs=[0.] * 4, resolution=[640, 480])
    cfg = dict(tag_family="tag36h11", wrist_intrinsics="cam.yaml", hand_eye="ext.yaml",
               tags={0: dict(role="fit", size_m=.055)})
    for name, data in (("config.yaml", cfg), ("cam.yaml", camera),
                       ("ext.yaml", {"T_flange_cam": np.eye(4).tolist()})):
        (tmp_path / name).write_text(yaml.safe_dump(data))
    vision = motion.TagVision(tmp_path)
    assert set(vision.corners) == {0}
    front = np.diag([1., -1., -1., 1.])
    front[2, 3] = .3
    assert vision.visible(0, front)
    front[0, 3] = 1.0
    assert not vision.visible(0, front)
    cfg["tags"]["0"] = cfg["tags"].pop(0)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="整数"):
        motion.TagVision(tmp_path)


def test_plan_chooses_visible_reachable_view_and_polls(monkeypatch):
    """候选经过预测成像和 IK 筛选，跳过不可达解，使用当前关节选取新视角。"""
    import sys

    module = "hand_eye_calibration_macpdata.sampler"
    points = iter([-.1, .1, .2, .3])
    seen = []

    @dataclass
    class Settings:
        """模拟外部采样器的不可变参数。"""

        max_tries: int = 4
        candidate_count: int = 2
        joint_distance_weight: float = .05
        aim_direction: tuple = (0., 0., 1.)

    def camera_pose(context, spec, rng, settings):
        """构造光心不同的四个候选。"""
        assert not np.any(spec.center_point())
        expected_ray = np.array([0., -.1, .3]) / np.hypot(.1, .3)
        np.testing.assert_allclose(settings.aim_direction, expected_ray)
        candidate = np.eye(4)
        candidate[0, 3] = next(points)
        return candidate

    def check(kinematics, flange, start, settings):
        """第一可视候选模拟不可达，随后返回两个通过者。"""
        x = flange[0, 3]
        seen.append(x)
        return (None, "IK") if x < .2 else (np.full(7, x), "")

    monkeypatch.setitem(sys.modules, module, NS(PlanContext=lambda *args: args,
                                                check_reachable=check, sample_camera_pose=camera_pose))
    solver = object.__new__(motion.TableMotion)
    solver.settings = Settings()
    solver.kinematics = solver.rng = None
    solver.keepout = NS(check=lambda a, b: "")
    solver.flange_from_camera = np.eye(4)
    solver._start_joints = lambda poll: np.zeros(7)
    solver._spin = lambda delay: None
    solver.visible = lambda tag, camera_from_tag: camera_from_tag[0, 3] < 0
    polls = []
    tag = np.eye(4)
    tag[:3, 3] = [0., -.1, .3]
    joints = solver.plan(0, tag, np.eye(4), [], poll=lambda: polls.append(1))
    np.testing.assert_allclose(joints, .2)
    assert seen == [.1, .2, .3] and len(polls) == 4
    solver.keepout.check = lambda a, b: "越界"
    with pytest.raises(RuntimeError, match="越界"):
        solver.plan(0, np.eye(4), np.eye(4), [], poll=lambda: None)


def test_known_motion_failure_is_fatal():
    """驱动明确拒绝运动时发停止并终止，不将其当成可以继续采图的成功结果。"""
    result = NS(motion_state_unknown=False, success=False, reason="驱动重连", connection_id="")
    future = NS(done=lambda: True, result=lambda: result)
    driver = object.__new__(motion.TableMotion)
    stopped = []
    driver.stop = lambda: stopped.append(True)
    with pytest.raises(RuntimeError, match="驱动重连"):
        driver._await_move(future, lambda: None)
    assert stopped == [True]


def test_motion_requires_fresh_feedback_but_allows_stop_monitors():
    """除驱动之外还有只读诊断订阅者时，仍能以最新有效关节作为运动起点。"""
    driver = object.__new__(motion.TableMotion)
    driver.source = NS(joints=[(100, [0.] * 7)], now=lambda: 100)
    driver.freshness = .5
    driver.udp_at = motion.time.monotonic()
    driver.guard = NS(service_is_ready=lambda: True)
    driver.stop_command = NS(get_subscription_count=lambda: 2)
    spins = []

    def spin(timeout):
        """模拟一次反馈处理，避免未识别监视订阅者时无限等待。"""
        assert not spins
        spins.append(timeout)

    driver._spin = spin
    np.testing.assert_array_equal(driver._start_joints(lambda: None), np.zeros(7))
    driver._udp(NS(data=False))
    assert not driver._feedback_ready()
