"""从系统 Python 发布模拟腕部相机、关节、夹爪和遥操状态。"""

import argparse
import signal
import time
from pathlib import Path
from threading import Event
from types import FrameType

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rm_ros_interfaces.msg import Dex1Opening
from sensor_msgs.msg import BatteryState, CompressedImage, JointState
from std_msgs.msg import Empty, Header
from std_srvs.srv import SetBool, Trigger
from umi_teleop.msg import TeleopCommand, TeleopStatus
from usb_camera.msg import TimestampStatus


class MockRobot(Node):
    """在隔离的 ROS 域中模拟录制器所需的话题与服务。"""

    def __init__(self, jpeg: bytes, *, reliable: bool = False) -> None:
        """启动 30 Hz 录制相机、手持相机帧时间和独立的遥操反馈时钟。"""
        super().__init__("handumi_mock_robot")
        self.jpeg = jpeg
        self.fixed_jpeg = Path("fixed.jpg").read_bytes() if Path("fixed.jpg").exists() else jpeg
        self.frame = 0
        self.enabled = False
        self.engagement_id = 0
        self.home_stopped = Event()
        self.stop_at = 0.0
        self.withhold_stop = False
        self.heartbeat_seen = False
        self.subscriber_seen = False
        self.fault_requested = False
        self.delayed_fault: TeleopStatus | None = None
        self.fault_deadline = 0.0
        self.joints = self.create_publisher(JointState, "/joint_states", 10)
        self.gripper = self.create_publisher(Dex1Opening, "/motion_control/right_gripper_state", 10)
        self.commands = self.create_publisher(TeleopCommand, "/umi/teleop/command", 10)
        self.status = self.create_publisher(TeleopStatus, "/umi/teleop/status", 10)
        self.tracker = self.create_publisher(PoseStamped, "/umi/teleop/tracker", qos_profile_sensor_data)
        self.target_tcp = self.create_publisher(PoseStamped, "/umi/teleop/target_tcp", qos_profile_sensor_data)
        self.actual_tcp = self.create_publisher(PoseStamped, "/umi/teleop/actual_tcp", qos_profile_sensor_data)
        self.battery = self.create_publisher(BatteryState, "/umi/teleop/tracker_battery", qos_profile_sensor_data)
        self.umi_camera = self.create_publisher(Header, "/umi/teleop/umi_camera_frame", qos_profile_sensor_data)
        self.camera = self.create_publisher(
            CompressedImage, "/usb_camera/wrist/image_raw/compressed", 20 if reliable else qos_profile_sensor_data
        )
        self.workspace = self.create_publisher(
            CompressedImage, "/usb_camera/fixed/image_raw/compressed",
            qos_profile_sensor_data if Path("fixed_best_effort").exists() else 20,
        ) if Path("workspace").exists() else None
        self.wrist_timing = self.create_publisher(TimestampStatus, "/usb_camera/wrist/timestamp_status", 20)
        self.workspace_timing = self.create_publisher(TimestampStatus, "/usb_camera/fixed/timestamp_status", 20)
        self.timer_group = MutuallyExclusiveCallbackGroup()
        self.service_group = MutuallyExclusiveCallbackGroup()
        self.create_subscription(
            Empty, "/umi/teleop/operator_heartbeat", self._heartbeat, 10,
            callback_group=self.timer_group,
        )
        self.create_service(
            SetBool, "/umi/teleop/set_enabled", self._enable,
            callback_group=self.service_group,
        )
        self.create_service(
            Trigger, "/umi/teleop/set_initial_pose", self._save,
            callback_group=self.service_group,
        )
        self.create_service(
            Trigger, "/umi/teleop/return_home", self._home,
            callback_group=self.service_group,
        )
        self.create_service(
            Trigger, "/umi/teleop/return_home_and_open", self._home_and_open,
            callback_group=MutuallyExclusiveCallbackGroup() if Path("hold_home").exists() else self.service_group,
        )
        self.create_timer(0.01, self._feedback, callback_group=self.timer_group)
        self.create_timer(1 / 30, self._camera, callback_group=self.timer_group)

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
        """拒绝在模拟二次停止确认前回位，支持慢速回位和失败回位测试标记。"""
        if Path("hold_home").exists():
            self.home_stopped.clear()
            print("MOCK_MOVING", flush=True)
            if self.home_stopped.wait(timeout=4):
                print("MOCK_STOP_DURING_HOME", flush=True)
                time.sleep(0.5)  # 保持请求在途，以便检查停止后是否仍在续发心跳。
            response.success = False
            return response
        if Path("slow_home").exists():
            Path("slow_home").unlink()
            time.sleep(0.35)
        if Path("fail_home").exists():
            Path("fail_home").unlink()
            response.success = False
            response.message = "mock home failed"
            with Path("home_calls.log").open("a", encoding="utf-8") as log:
                log.write(f"{self.engagement_id} False\n")
            print("MOCK_HOME_FAIL", flush=True)
            return response
        response.success = not self.enabled and (
            not self.engagement_id or self._stopped()
        )
        with Path("home_calls.log").open("a", encoding="utf-8") as log:
            log.write(f"{self.engagement_id} {response.success}\n")
        print("MOCK_HOME", flush=True)
        return response

    def _heartbeat(self, _message: Empty) -> None:
        """让测试端确认操作终端已建立 ROS 通信。"""
        if self.home_stopped.is_set() and Path("hold_home").exists():
            Path("late_heartbeat").touch()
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
        if not request.data and not self.enabled:
            self.home_stopped.set()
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
        opening = 0.35 if (self.frame % 6) in (2, 3) else 0.95
        epoch = 2 if Path("new_epoch").exists() else 1
        self.gripper.publish(Dex1Opening(opening=opening, right_feedback_epoch=epoch))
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
            target = PoseStamped(header=Header(stamp=stamp, frame_id="base_link"))
            target.pose.position.x = angle + 0.20
            target.pose.orientation.w = 1.0
            self.target_tcp.publish(target)
            self.commands.publish(TeleopCommand(
                header=Header(stamp=stamp), engagement_id=self.engagement_id,
                joint_position_rad=[angle + 0.20 + index * 0.01 for index in range(7)],
                gripper_opening=0.70,
            ))

    def _publish_camera(self, name: str, image: CompressedImage) -> None:
        """两路使用相反的交付顺序，按标记模拟旧驱动、取戳失败或取戳位置切换。"""
        workspace = name == "workspace"
        timing = self.workspace_timing if workspace else self.wrist_timing
        if Path(f"invalid_{name}").exists():
            timing.publish(TimestampStatus(valid=False, reason="V4L2 时间戳无效"))
            return
        source = TimestampStatus.SOURCE_SOE if Path(f"soe_{name}").exists() else TimestampStatus.SOURCE_EOF
        status = TimestampStatus(stamp=image.header.stamp, source=source, valid=True)
        hold = Path(f"hold_{name}_status")
        if hold.exists():
            publisher = self.workspace if workspace else self.camera
            publisher.publish(image)
            Path("pending_stamp").write_text(str(Time.from_msg(status.stamp).nanoseconds))
            print("MOCK_PENDING_STATUS", flush=True)
            # 等测试端收到保存确认后再交付状态，阻止后续帧抢先越过这一帧。
            deadline = time.monotonic() + 0.5
            while hold.exists() and time.monotonic() < deadline:
                time.sleep(0.001)
            timing.publish(status)
        elif workspace:
            if Path("unmatched_workspace").exists():
                status.stamp = (Time.from_msg(status.stamp) + Duration(nanoseconds=1)).to_msg()
            if not Path("sparse_workspace").exists() or self.frame % 2 == 0:
                self.workspace.publish(image)
            timing.publish(status)
        else:
            if not Path("legacy_wrist").exists():
                timing.publish(status)
            self.camera.publish(image)

    def _camera(self) -> None:
        """模拟腕相机、手持及可选固定相机、定位、机械臂位姿以及低电量和充电状态。"""
        header = Header(stamp=self.get_clock().now().to_msg())
        self.tracker.publish(PoseStamped(header=header))
        actual = PoseStamped(header=Header(stamp=header.stamp, frame_id="base_link"))
        actual.pose.position.z = 0.42
        actual.pose.orientation.w = 1.0
        self.actual_tcp.publish(actual)
        self.battery.publish(BatteryState(
            header=header, present=True, percentage=0.09,
            power_supply_status=(BatteryState.POWER_SUPPLY_STATUS_CHARGING
                                 if Path("charging").exists() else BatteryState.POWER_SUPPLY_STATUS_DISCHARGING),
        ))
        if not Path("pause_umi_camera").exists():
            stamp = self.get_clock().now().to_msg()
            if Path("stale_umi_camera").exists():
                stamp.sec -= 1
            self.umi_camera.publish(Header(stamp=stamp))
        if not self.subscriber_seen and self.camera.get_subscription_count():
            self.subscriber_seen = True
            print("MOCK_STREAMS", flush=True)
        self.frame += 1
        self._feedback()
        if self.workspace is not None and not Path("pause_workspace").exists():
            stamp = self.get_clock().now().to_msg()
            if Path("sparse_workspace").exists():
                # 模拟采集比腕图早 11 ms，驱动的最新帧缓存只交付一半固定视角 JPEG。
                stamp = (Time.from_msg(header.stamp) - Duration(nanoseconds=11_000_000)).to_msg()
            if Path("stale_workspace").exists():
                stamp.sec -= 1
            self._publish_camera("workspace", CompressedImage(
                header=Header(stamp=stamp), format="jpeg",
                data=b"bad" if Path("bad_workspace").exists() else self.fixed_jpeg,
            ))
        if Path("skip_frame").exists():
            Path("skip_frame").unlink()
            return
        if Path("delay_frame").exists():
            Path("delay_frame").unlink()
            time.sleep(0.022)
        if Path("pause_wrist").exists():
            return
        jpeg = b"\xff\xd8bad" if Path("bad_wrist").exists() else self.jpeg
        stamp = header.stamp if Path("sparse_workspace").exists() else self.get_clock().now().to_msg()
        self._publish_camera("wrist", CompressedImage(
            header=Header(stamp=stamp), format="jpeg", data=jpeg,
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
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(robot)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        robot.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
