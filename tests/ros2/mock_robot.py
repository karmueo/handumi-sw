"""从系统 Python 发布模拟腕部相机、关节、夹爪和遥操状态。"""

import argparse
import signal
import time
from pathlib import Path
from types import FrameType

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Empty, Float32, Header
from std_srvs.srv import SetBool, Trigger
from umi_teleop.msg import TeleopCommand, TeleopStatus


class MockRobot(Node):
    """在隔离的 ROS 域中模拟录制器所需的话题与服务。"""

    def __init__(self, jpeg: bytes, *, reliable: bool = False) -> None:
        """用固定 JPEG 启动指定可靠性的 30 Hz 相机和独立的遥操反馈时钟。"""
        super().__init__("handumi_mock_robot")
        self.jpeg = jpeg
        self.frame = 0
        self.enabled = False
        self.engagement_id = 0
        self.stop_at = 0.0
        self.withhold_stop = False
        self.heartbeat_seen = False
        self.subscriber_seen = False
        self.fault_requested = False
        self.delayed_fault: TeleopStatus | None = None
        self.fault_deadline = 0.0
        self.joints = self.create_publisher(JointState, "/joint_states", 10)
        self.gripper = self.create_publisher(Float32, "/motion_control/gripper_state", 10)
        self.commands = self.create_publisher(TeleopCommand, "/umi/teleop/command", 10)
        self.status = self.create_publisher(TeleopStatus, "/umi/teleop/status", 10)
        self.camera = self.create_publisher(
            CompressedImage, "/usb_camera/image_raw/compressed", 20 if reliable else qos_profile_sensor_data
        )
        self.create_subscription(
            Empty, "/umi/teleop/operator_heartbeat", self._heartbeat, 10
        )
        self.create_service(SetBool, "/umi/teleop/set_enabled", self._enable)
        self.create_service(Trigger, "/umi/teleop/set_initial_pose", self._save)
        self.create_service(Trigger, "/umi/teleop/return_home", self._home)
        self.create_service(Trigger, "/umi/teleop/return_home_and_open", self._home_and_open)
        self.create_timer(0.01, self._feedback)
        self.create_timer(1 / 30, self._camera)

    def _save(self, _request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        """模拟控制器保存当前关节角。"""
        response.success = not self.enabled
        print("MOCK_SAVE", flush=True)
        return response

    def _home_and_open(self, request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        """仅在收到手动回位服务请求时记录全开意图。"""
        with Path("open_calls.log").open("a", encoding="utf-8") as log:
            log.write(f"{self.engagement_id}\n")
        return self._home(request, response)

    def _home(self, _request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        """拒绝在模拟二次停止确认前回位，并记录所有请求用于检查重复调用。"""
        response.success = not self.enabled and (
            not self.engagement_id or self._stopped()
        )
        with Path("home_calls.log").open("a", encoding="utf-8") as log:
            log.write(f"{self.engagement_id} {response.success}\n")
        print("MOCK_HOME", flush=True)
        return response

    def _heartbeat(self, _message: Empty) -> None:
        """让测试端确认操作终端已建立 ROS 通信。"""
        if not self.heartbeat_seen:
            print("MOCK_HEARTBEAT", flush=True)
            self.heartbeat_seen = True

    def _enable(self, request: SetBool.Request, response: SetBool.Response) -> SetBool.Response:
        """切换接合状态，并为每次接合分配独立编号。"""
        if request.data and Path("reject_enable").exists():
            response.success = False
            response.message = "mock rejected"
            return response
        if request.data and not self.enabled:
            self.engagement_id += 1
        if not request.data and self.enabled:
            self.stop_at = time.monotonic() + 0.25
        elif request.data:
            self.stop_at = 0.0
        self.enabled = request.data
        self._feedback()
        response.success = True
        response.message = "mock"
        print(f"MOCK_{'ON' if self.enabled else 'OFF'}", flush=True)
        return response

    def _stopped(self) -> bool:
        """模拟驱动延迟确认停止，故障时不发送成功标志。"""
        return not self.withhold_stop and 0 < self.stop_at <= time.monotonic()

    def suppress_stop(self, _signum: int, _frame: FrameType | None) -> None:
        """模拟本次二次停止没有收到成功应答。"""
        self.withhold_stop = True

    def request_fault(self, _signum: int, _frame: FrameType | None) -> None:
        """模拟状态消息迟到，在信号回调中仅设置故障标记。"""
        self.fault_requested = True

    def _feedback(self) -> None:
        """发布与帧号相关的关节样本，以及可区分的实测与命令开度。"""
        stamp = self.get_clock().now().to_msg()
        angle = self.frame * 0.001
        self.joints.publish(JointState(
            header=Header(stamp=stamp),
            name=[f"joint{index}" for index in range(7, 0, -1)],
            position=[angle + index * 0.01 for index in range(7)][::-1],
        ))
        self.gripper.publish(Float32(data=0.35))
        if self.fault_requested:
            self.fault_requested = False
            self.enabled = False
            self.delayed_fault = TeleopStatus(
                header=Header(stamp=stamp), engagement_id=self.engagement_id,
                enabled=False, detail="offline mock fault",
            )
            self.fault_deadline = time.monotonic() + 0.065
            print("MOCK_FAULT_PENDING", flush=True)
        status = TeleopStatus(
            header=Header(stamp=stamp), engagement_id=self.engagement_id,
            enabled=self.enabled, detail="mock", operator_stop_confirmed=self._stopped(),
        )
        if self.delayed_fault is not None:
            if time.monotonic() < self.fault_deadline:
                return
            status = self.delayed_fault
            self.delayed_fault = None
        self.status.publish(status)
        if self.enabled and not Path("pause_commands").exists():
            self.commands.publish(TeleopCommand(
                header=Header(stamp=stamp), engagement_id=self.engagement_id,
                joint_position_rad=[angle + 0.20 + index * 0.01 for index in range(7)],
                gripper_opening=0.70,
            ))

    def _camera(self) -> None:
        """发布一帧并推进合成轨迹，按测试请求注入一次延迟或丢帧。"""
        if not self.subscriber_seen and self.camera.get_subscription_count():
            self.subscriber_seen = True
            print("MOCK_STREAMS", flush=True)
        self.frame += 1
        self._feedback()
        if Path("skip_frame").exists():
            Path("skip_frame").unlink()
            return
        if Path("delay_frame").exists():
            Path("delay_frame").unlink()
            time.sleep(0.022)
        self.camera.publish(CompressedImage(
            header=Header(stamp=self.get_clock().now().to_msg()), format="jpeg", data=self.jpeg,
        ))


def main() -> None:
    """读取固定 JPEG，运行模拟 ROS 节点直到测试退出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jpeg", type=Path)
    parser.add_argument("--reliable", action="store_true")
    args = parser.parse_args()
    rclpy.init(args=[])
    robot = MockRobot(args.jpeg.read_bytes(), reliable=args.reliable)
    signal.signal(signal.SIGUSR1, robot.request_fault)
    signal.signal(signal.SIGUSR2, robot.suppress_stop)
    try:
        rclpy.spin(robot)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
