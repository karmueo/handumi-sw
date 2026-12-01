#!/usr/bin/env python3
"""在第 2.6 节的 ROS 2 Humble 环境自动移动 RM75B，采集实测法兰反馈和静止腕图。"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import re
import shlex
import signal
import sys
import time
from collections import deque
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

# ROS Humble 的 Python 3.10 环境直接读取仓库中的样本校验规则。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from handumi.calibration.robot_table_session import (
    check_capture_limits,
    flat_limits_mm,
    same_camera_pose,
)

NS = 1_000_000_000
SETTLE_NS = 500_000_000
MAX_JOINT_GAP_NS = 100_000_000
JOINT_TOLERANCE_RAD = 1e-4
MAX_FLANGE_MM = 1.0
MAX_FLANGE_DEG = 0.5
JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
CAMERA_FRAME = "wrist_camera_optical_frame"
IMAGE_TOPIC = "/wrist_camera/image_raw/compressed"
DRIVER = "/rm_driver/"


def stamp_ns(message: Any) -> int:
    """将 ROS 消息头的秒和纳秒合为纳秒。"""
    stamp = message.header.stamp
    return stamp.sec * NS + stamp.nanosec


def arm_reading(converted: Any, raw: Any, request_ns: int, receive_ns: int) -> dict:
    """按驱动的错误列表约定核对两种回复，保存米、弧度、度及主机请求边界。"""
    for msg in (converted, raw):
        # ROS 回复只携带首个错误码，列表为空时该字段无意义。
        no_error = msg.err_len == 0 or (msg.err_len == 1 and msg.err == 0)
        if msg.dof != 7 or not no_error:
            raise ValueError("SDK 返回错误或反馈并非七轴 RM75B")
    p = converted.pose.position
    q = converted.pose.orientation
    position = [p.x, p.y, p.z]
    quaternion = np.array([q.x, q.y, q.z, q.w])
    raw_pose = np.array(raw.pose)
    joints_deg = np.array(raw.joint)
    joints_rad = np.array(converted.joint)
    if (raw_pose.shape != (6,) or joints_deg.shape != (7,) or joints_rad.shape != (7,)
            or not np.all(np.isfinite(raw_pose)) or not np.all(np.isfinite(joints_deg))
            or not np.allclose(raw_pose[:3], position, rtol=0, atol=1e-6)
            or not np.allclose(np.deg2rad(joints_deg), joints_rad, rtol=0, atol=1e-5)
            or not math.isclose(np.linalg.norm(quaternion), 1.0, abs_tol=1e-4)):
        raise ValueError("SDK 原始与转换反馈不一致，或姿态包含非法值")
    return {"request_ros_ns": request_ns, "receive_ros_ns": receive_ns,
            "raw_pose_m_rad": raw_pose.tolist(), "joint_deg": joints_deg.tolist(),
            "position_m": position, "quaternion_xyzw": quaternion.tolist(),
            "joint_rad": joints_rad.tolist()}


def joint_window(samples: list, start_ns: int, end_ns: int) -> dict:
    """核对覆盖两次查询及停稳期的所有七轴反馈，限制连续采样间隙与各轴行程。"""
    stamps = np.asarray([stamp for stamp, _ in samples], dtype=np.int64)
    left = np.searchsorted(stamps, start_ns, side="right") - 1
    right = np.searchsorted(stamps, end_ns)
    if left < 0 or right >= len(samples) or right <= left:
        raise ValueError("关节反馈没有覆盖整个停稳窗口")
    window = list(samples)[left:right + 1]
    if np.max(np.diff(stamps[left:right + 1])) > MAX_JOINT_GAP_NS:
        raise ValueError("停稳窗口内关节反馈中断")
    ranges = np.ptp(np.asarray([joints for _, joints in window]), axis=0)
    if not np.all(np.isfinite(ranges)) or np.max(ranges) > JOINT_TOLERANCE_RAD:
        raise ValueError("停稳窗口内关节移动")
    return {"start_ros_ns": int(stamps[left]), "end_ros_ns": int(stamps[right]),
            "joint_count": len(window), "joint_range_rad": ranges.tolist(),
            "max_joint_gap_ns": int(np.max(np.diff(stamps[left:right + 1]))),
            "joint_limit_rad": JOINT_TOLERANCE_RAD}


def capture_group(source: Any, group: str, region: str | None) -> tuple[dict, bytes]:
    """两次回读夹住一张新腕图，返回桌面标定求解器使用的样本及原始 JPEG。"""
    def check_frames() -> None:
        """默认工作系和工具系使控制器当前位姿对应 base 至实际法兰。"""
        work, tool = source.read_frames()
        if (work, tool) != ("Base", "Arm_Tip"):
            raise ValueError(f"当前工作系/工具系为 {work}/{tool}，需要 Base/Arm_Tip")

    source.prepare()
    check_frames()
    before = source.state()
    message, arrival = source.fresh_image(before["receive_ros_ns"])
    image_ns = stamp_ns(message)
    after = source.state()
    if not (before["request_ros_ns"] <= before["receive_ros_ns"] < image_ns <= arrival
            <= after["request_ros_ns"] <= after["receive_ros_ns"]):
        raise ValueError("新腕图的主机收帧时标未落在两次 SDK 查询之间")
    if message.header.frame_id != CAMERA_FRAME:
        raise ValueError(f"腕图的光学系必须是 {CAMERA_FRAME}")
    if "jpeg" not in message.format.lower() and "jpg" not in message.format.lower():
        raise ValueError("腕图未采用 MJPEG/JPEG 编码")
    jpeg = bytes(message.data)
    if not jpeg or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        raise ValueError("腕图 JPEG 不完整")
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("腕图 JPEG 无法解码")
    positions = np.array([before["position_m"], after["position_m"]])
    first, last = np.array([before["quaternion_xyzw"], after["quaternion_xyzw"]])
    if first @ last < 0:
        last = -last
    delta_deg = math.degrees((Rotation.from_quat(first).inv() * Rotation.from_quat(last)).magnitude())
    delta_mm = float(np.linalg.norm(positions[1] - positions[0]) * 1000)
    if delta_mm > MAX_FLANGE_MM or delta_deg > MAX_FLANGE_DEG:
        raise ValueError(f"法兰移动 {delta_mm:.2f} mm、{delta_deg:.2f}°，请停稳后重采")
    stability = source.motion_window(before["request_ros_ns"] - SETTLE_NS, after["receive_ros_ns"])
    stability.update(flange_delta_mm=delta_mm, flange_delta_deg=delta_deg,
                     limit_mm=MAX_FLANGE_MM, limit_deg=MAX_FLANGE_DEG, settle_ns=SETTLE_NS)
    check_frames()
    transform = np.eye(4)
    transform[:3, 3] = np.mean(positions, axis=0)
    transform[:3, :3] = Rotation.from_quat(first + last).as_matrix()
    record = {"group": group, "region": region, "image": "image.jpg", "frame_id": CAMERA_FRAME,
              "resolution": [image.shape[1], image.shape[0]], "image_topic": IMAGE_TOPIC,
              "work_frame": "Base", "tool_frame": "Arm_Tip", "T_base_flange": transform.tolist(),
              "state_before": before, "state_after": after, "stability": stability,
              "timing": {"image_stamp_source": "host_ros_uvc_receive", "image_ros_ns": image_ns,
                         "image_callback_ros_ns": arrival}}
    return record, jpeg


def save_group(session: Path, sample: dict, jpeg: bytes) -> None:
    """用同一文件系统的目录重命名一次发布 JSON 和 JPEG，已有组号拒绝覆盖。"""
    wrist = session / "wrist"
    wrist.mkdir(exist_ok=True, parents=True)
    target = wrist / sample["group"]
    if target.exists():
        raise FileExistsError(f"组号已存在 {target}")
    with TemporaryDirectory(prefix=".wrist-", dir=session) as directory:
        stage = Path(directory) / "sample"
        stage.mkdir()
        (stage / "image.jpg").write_bytes(jpeg)
        (stage / "sample.json").write_text(
            json.dumps(sample, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
        # 并发写入的样本目录至少有这两个文件，POSIX rename 不会替换已有的非空目录。
        stage.rename(target)


class ReplyBatch:
    """串行保存无关联 ID 的 ROS 回复，超时后先收齐上一轮的剩余回复。"""

    def __init__(self, expected: tuple[str, ...]):
        """登记一次查询应收到的全部话题。"""
        self.expected = expected
        self.pending: dict | None = None

    def receive(self, key: str, message: Any) -> None:
        """忽略未发出请求时的回复，每个话题只取第一条。"""
        if self.pending is not None:
            self.pending.setdefault(key, message)

    def query(self, publish: Callable, wait: Callable, now: Callable) -> tuple[int, int, dict]:
        """有未决请求时等待排清，随后发出新请求并返回本次完整回复及主机时间。"""
        def complete() -> bool:
            """检查每个预期回复是否已收到。"""
            return all(key in self.pending for key in self.expected)

        if self.pending is not None:
            try:
                wait(complete)
            except TimeoutError as exc:
                raise TimeoutError("上一条查询仍缺少回复，已暂停发送；若驱动已丢弃查询，"
                                   "重启 rm_driver 与采集器以清空旧请求后重采") from exc
        self.pending = {}
        started = now()
        publish()
        wait(complete)
        finished = now()
        result, self.pending = self.pending, None
        return started, finished, result


class RosInputs:
    """连接只读驱动查询、腕图和七轴反馈，不依赖 HandUMI 的 Python 环境。"""

    def __init__(self, node: Any) -> None:
        """注册只读话题和查询发布器，ROS 模块在 Humble 环境内导入。"""
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from rm_ros_interfaces.msg import Armoriginalstate, Armstate
        from sensor_msgs.msg import CompressedImage, JointState
        from std_msgs.msg import Empty, String

        self.ros = rclpy
        self.node = node
        if node.get_parameter("use_sim_time").value:
            raise ValueError("实物停稳采集需使用主机 ROS 系统时钟")
        self.empty = Empty
        self.batches = {}
        self.commands = {}
        self.image = None
        self.joints = deque(maxlen=8192)
        queries = {
            "get_curr_workFrame": {"get_curr_workFrame": String},
            "get_current_tool_frame": {"get_current_tool_frame": String},
            "get_current_arm_state": {"get_current_arm_state": Armstate,
                                      "get_current_arm_original_state": Armoriginalstate},
        }
        for name, replies in queries.items():
            command = node.create_publisher(Empty, DRIVER + name + "_cmd", 10)
            self.commands[name] = command
            batch = ReplyBatch(tuple(replies))
            self.batches[name] = batch
            for key, msg_type in replies.items():
                # Humble 用一个参数调用订阅回调；绑定当前循环的请求与话题。
                node.create_subscription(
                    msg_type, DRIVER + key + "_result", partial(batch.receive, key), 10)
        node.create_subscription(CompressedImage, IMAGE_TOPIC, self._image, qos_profile_sensor_data)
        node.create_subscription(JointState, "/joint_states", self._joint, qos_profile_sensor_data)

    def now(self) -> int:
        """返回主机 ROS 纳秒，用来比较同机图像头和关节头。"""
        return self.node.get_clock().now().nanoseconds

    def _image(self, message: Any) -> None:
        """只保留最新腕图和本进程收到它的时间。"""
        self.image = (message, self.now())

    def _joint(self, message: Any) -> None:
        """按 joint1 到 joint7 顺序缓存同机新反馈，异常时间令窗口失效。"""
        stamp = stamp_ns(message)
        if not 0 <= self.now() - stamp <= MAX_JOINT_GAP_NS:
            return
        values = dict(zip(message.name, message.position))
        if any(name not in values for name in JOINT_NAMES):
            return
        if self.joints and stamp <= self.joints[-1][0]:
            return
        if self.joints and stamp - self.joints[-1][0] > MAX_JOINT_GAP_NS:
            self.joints.clear()
        self.joints.append((stamp, [values[name] for name in JOINT_NAMES]))

    def wait(self, predicate: Callable[[], bool]) -> None:
        """仅用主机单调时钟执行限时等待，等待期间持续处理 ROS 消息。"""
        deadline = time.monotonic() + 3.0
        while self.ros.ok() and not predicate():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("ROS 反馈超时；检查驱动、腕相机和查询独占情况，再重采此组")
            self.ros.spin_once(self.node, timeout_sec=min(remaining, 0.05))
        if not self.ros.ok():
            raise KeyboardInterrupt

    def query(self, name: str) -> tuple[int, int, dict]:
        """仅允许当前采集器向唯一驱动发送此类查询，以区分无序号的回复。"""
        command = self.commands[name]
        replies = [DRIVER + key + "_result" for key in self.batches[name].expected]
        self.wait(lambda: command.get_subscription_count() > 0
                  and all(self.node.count_publishers(topic) > 0 for topic in replies))
        if (command.get_subscription_count() != 1 or self.node.count_publishers(command.topic_name) != 1
                or any(self.node.count_publishers(topic) != 1 for topic in replies)):
            raise ValueError(f"需要独占单个 rm_driver 查询话题 {command.topic_name}")
        return self.batches[name].query(lambda: command.publish(self.empty()), self.wait, self.now)

    def read_frames(self) -> tuple[str, str]:
        """查询当前工作系与工具系名称，不更改控制器配置。"""
        names = []
        for query in ("get_curr_workFrame", "get_current_tool_frame"):
            _, _, fields = self.query(query)
            names.append(fields[query].data)
        return tuple(names)

    def prepare(self) -> None:
        """清空历史后积累新一组的连续关节反馈。"""
        self.joints.clear()
        ready_ns = self.now() + SETTLE_NS
        def settled() -> bool:
            """在最近半秒七轴全部停稳后开始双回读。"""
            if not self.joints or self.joints[-1][0] < ready_ns:
                return False
            end = self.joints[-1][0]
            try:
                joint_window(list(self.joints), end - SETTLE_NS, end)
            except ValueError:
                return False
            return True

        self.wait(settled)

    def state(self) -> dict:
        """读取控制器实时位姿的原始欧拉角与 SDK 输出的 ROS 四元数。"""
        start, end, readings = self.query("get_current_arm_state")
        return arm_reading(readings["get_current_arm_state"], readings["get_current_arm_original_state"],
                           start, end)

    def fresh_image(self, after_ns: int) -> tuple[Any, int]:
        """丢弃第一张带新收帧时标的图，选随后一张，减少 USB 缓冲对静止近似的影响。"""
        for _ in range(2):
            self.wait(lambda: self.image is not None and stamp_ns(self.image[0]) > after_ns)
            after_ns = stamp_ns(self.image[0])
        return self.image

    def motion_window(self, start_ns: int, end_ns: int) -> dict:
        """等关节流覆盖后一次 SDK 回复后检查整个窗口。"""
        self.wait(lambda: bool(self.joints) and self.joints[-1][0] >= end_ns)
        return joint_window(list(self.joints), start_ns, end_ns)


class Paused(Exception):
    """操作员暂停本次自动轨迹。"""


class Finished(Exception):
    """操作员结束本次采集，保留已落盘的数据。"""


def _verification_limits(session: Path) -> dict:
    """在采集独立图像前冻结本次全桌验收的毫米容差。"""
    config = yaml.safe_load((session / "config.yaml").read_text(encoding="utf8"))
    limits = config.get("limits_mm") if isinstance(config, dict) else None
    return flat_limits_mm(limits)


def _capture_history(session: Path, motion: Any, prefix: str, tag: int,
                     limits: dict | None) -> tuple[list[np.ndarray], int, int]:
    """按独立光心位姿恢复计数与编号，并保留规划时要避开的所有历史法兰位姿。"""
    previous = []
    camera_poses = {}
    accepted = 0
    next_index = 1
    for path in sorted((session / "wrist").glob("*")):
        if not re.fullmatch(r"[RV]\d{2,}", path.name):
            continue
        if prefix == "R" and path.name.startswith("V"):
            continue
        sample = json.loads((path / "sample.json").read_text(encoding="utf8"))
        flange = np.asarray(sample["T_base_flange"], dtype=float)
        previous.append(flange)
        camera_pose = flange @ motion.flange_from_camera
        if not path.name.startswith(prefix):
            # 验收机位须避开所有 R 组，即使其中没有检出验收标签。
            camera_poses[path.name] = camera_pose
            continue
        next_index = max(next_index, int(path.name[1:]) + 1)
        if limits is not None:
            check_capture_limits(path.name, sample, limits)
        visible = tag in motion.observe(sample, (path / "image.jpg").read_bytes())
        if prefix == "R" and not visible:
            continue
        duplicate = next((name for name, pose in camera_poses.items()
                          if same_camera_pose(camera_pose, pose)), None)
        if duplicate is not None:
            reason = f"{path.name} 与 {duplicate} 的实测相机位姿重复"
            if prefix == "V":
                raise ValueError(f"{reason}，请移出重复的 {path.name} 后重新采集")
            print(f"{reason}，仅计一个求解视角。", flush=True)
            continue
        camera_poses[path.name] = camera_pose
        if visible:
            accepted += 1
    return previous, accepted, next_index


def run_auto(source: Any, motion: Any, session: Path, phase: str, count: int,
             read_key: Callable[[float], str | None]) -> None:
    """从一次参考观测自动采集 count 个不同视角，暂停和重启均保留已成功样本。"""
    prefix, tag = ("R", 0) if phase == "solve" else ("V", 1)
    if tag not in motion.corners:
        raise ValueError(f"采集前须在 config.yaml 中登记 ID {tag}")
    limits = _verification_limits(session) if phase == "verify" else None
    previous, accepted, next_index = _capture_history(session, motion, prefix, tag, limits)
    if accepted >= count:
        print(f"{prefix} 组已有 {accepted} 个视角。")
        return

    def poll() -> None:
        """只在运动和规划中接收暂停或退出请求。"""
        key = read_key(0)
        if key == " ":
            raise Paused
        if key in ("q", ""):
            raise Finished

    def log_failure(group: str, error: Exception) -> None:
        """记录本次未采纳的目标和主机时间。"""
        failure = {"group": group, "ros_ns": source.now(), "reason": str(error)}
        with (session / "wrist_failures.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(failure, ensure_ascii=False) + "\n")
        print(f"{group} 未采纳：{error}", flush=True)

    running = False
    target = reference = None
    attempts = 0
    budget = 3 * (count - accepted)
    print(f"将 ID {tag} 放进腕相机视野，停稳按 r，再按 a 启动；空格暂停，q 结束。", flush=True)
    while accepted < count:
        group = f"{prefix}{next_index:02d}"
        try:
            if not running:
                key = read_key(0.1)
                if key in ("q", ""):
                    return
                if key == "r":
                    target = None
                    record, jpeg = capture_group(source, "reference", None)
                    target = motion.observe(record, jpeg).get(tag)
                    if target is None:
                        raise ValueError(f"参考图缺少清晰的 ID {tag}")
                    reference = np.array(record["T_base_flange"])
                    print("已记录参考位，按 a 启动。", flush=True)
                running = key == "a" and target is not None
                continue

            if attempts >= budget:
                raise RuntimeError(f"已尝试 {attempts} 次，仅获得 {accepted}/{count} 个有效视角")
            attempts += 1
            joints = motion.plan(tag, target, reference, previous, poll=poll)
            poll()
            if source.read_frames() != ("Base", "Arm_Tip"):
                raise RuntimeError("发令前工作系和工具系必须为 Base/Arm_Tip")
            poll()
            motion.move(joints, poll=poll)
            poll()
            sample, jpeg = capture_group(source, group, None)
            if tag not in motion.observe(sample, jpeg):
                raise ValueError(f"保存图像未看清 ID {tag}")
            flange = np.array(sample["T_base_flange"])
            mount = motion.flange_from_camera
            if any(same_camera_pose(flange @ mount, other @ mount) for other in previous):
                raise ValueError("实测相机位姿重复")
            poll()
            if limits is not None:
                sample["capture_limits_mm"] = limits
            save_group(session, sample, jpeg)
            previous.append(flange)
            accepted += 1
            next_index += 1
            print(f"已保存 {group}（{accepted}/{count}）", flush=True)
        except Paused:
            running = False
            attempts -= 1
            print("已暂停，按 a 继续。", flush=True)
        except Finished:
            return
        except ValueError as exc:
            log_failure(group, exc)
        except (RuntimeError, TimeoutError, OSError) as exc:
            log_failure(group, exc)
            raise
    print(f"已采满 {accepted} 个视角。回到 HandUMI 环境运行：")
    print(f"uv run handumi calibrate robot-table {phase} --session {shlex.quote(str(session.resolve()))}")


def main() -> int:
    """在 ROS 工作区载入自动运动接口，并独占会话直至采满或退出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True, help="桌面实物标定会话目录")
    parser.add_argument("--phase", choices=("solve", "verify"), default="solve")
    parser.add_argument("--num-samples", type=int, help="求解视角数，默认 18")
    parser.add_argument("--keepout-config", required=True, type=Path, help="现场实测运动围栏 YAML")
    args = parser.parse_args()
    if args.num_samples is not None and (args.num_samples < 2 or args.phase != "solve"):
        parser.error("--num-samples 仅用于 solve，需要至少两个不同视角")
    import rclpy
    from hand_eye_calibration_macpdata.terminal import TerminalKeyReader
    from rclpy.signals import SignalHandlerOptions
    from rm75b_table_motion import TableMotion

    # 在驱动确认停止前保留 ROS 上下文；信号只设置标记，由运动轮询响应。
    interrupted = False

    def interrupt(signum: int, frame: Any) -> None:
        """通知主循环在下次轮询时停止运动。"""
        nonlocal interrupted
        interrupted = True

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("handumi_rm75b_table_capture")
    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with (args.session / ".robot-table.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            source = RosInputs(node)
            motion = TableMotion(source, args.session, args.keepout_config)
            with TerminalKeyReader(sys.stdin) as keyboard:
                def read_key(timeout: float) -> str | None:
                    """让终端和系统信号共用受保护运动的停止等待逻辑。"""
                    if interrupted:
                        raise KeyboardInterrupt
                    return keyboard.read_key(timeout)

                run_auto(source, motion, args.session, args.phase,
                         (args.num_samples or 18) if args.phase == "solve" else 4,
                         read_key)
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, yaml.YAMLError) as exc:
        print(f"采集终止：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
