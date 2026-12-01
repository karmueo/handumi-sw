#!/usr/bin/env python3
"""在第 2.6 节的 ROS 2 Humble 环境只读采集 RM75B 实测法兰反馈和静止腕图。"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import deque
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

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


def parse_group(text: str) -> tuple[str, str | None]:
    """解析求解组 R01 或带操作区的验收组 V01 grasp、V03 place。"""
    fields = text.strip().split()
    group = fields[0].upper() if fields else ""
    if re.fullmatch(r"R\d{2,}", group) and len(fields) == 1:
        return group, None
    if re.fullmatch(r"V\d{2,}", group) and len(fields) == 2 and fields[1] in ("grasp", "place"):
        return group, fields[1]
    raise ValueError("请输入求解组 R01，或带区域的验收组 V01 grasp、V03 place")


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
        """交互输入期间未处理订阅，清空历史后积累新一组的连续关节反馈。"""
        self.joints.clear()
        ready_ns = self.now() + SETTLE_NS
        self.wait(lambda: (len(self.joints) >= 2 and self.joints[-1][0] >= ready_ns
                           and self.joints[-1][0] - self.joints[0][0] >= SETTLE_NS))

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


def main() -> int:
    """交互采集不同组号；成功样本和单独的失败记录写入用户给定的会话目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True, help="桌面实物标定会话目录")
    args = parser.parse_args()
    import rclpy

    rclpy.init(args=[])
    node = rclpy.create_node("handumi_rm75b_table_capture")
    try:
        source = RosInputs(node)
        print("手动停稳至少 0.5 s 后输入 R01 或 V01 grasp、V03 place，输入 q 结束。")
        while rclpy.ok():
            try:
                text = input("组号> ").strip()
            except EOFError:
                break
            if text.lower() in ("q", "quit"):
                break
            try:
                group, region = parse_group(text)
                if (args.session / "wrist" / group).exists():
                    raise FileExistsError(f"组号 {group} 已存在")
                sample, jpeg = capture_group(source, group, region)
                save_group(args.session, sample, jpeg)
                print(f"已保存 {args.session / 'wrist' / group}")
            except (ValueError, TimeoutError, OSError) as exc:
                args.session.mkdir(parents=True, exist_ok=True)
                failure = {"group_input": text, "ros_ns": source.now(), "reason": str(exc)}
                with (args.session / "wrist_failures.jsonl").open("a", encoding="utf8") as stream:
                    stream.write(json.dumps(failure, ensure_ascii=False) + "\n")
                print(f"未采纳 {text}：{exc}")
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
