/**
 * @file teleop.cpp
 * @brief 将桌面系 UMI 相对运动转换为受约束的 RM75B 和 Dex1-1 ROS 命令。
 */
#include "canfd.hpp"
#include "hardware.hpp"
#include "initial_pose.hpp"
#include "stop_sequence.hpp"

#include <ament_index_cpp/get_package_prefix.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/battery_state.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <umi_teleop/msg/teleop_command.hpp>
#include <umi_teleop/msg/teleop_status.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace umi_teleop
{
namespace
{
using Battery = sensor_msgs::msg::BatteryState;  ///< Vive 电量与充电状态。
using JointState = sensor_msgs::msg::JointState;
using PoseStamped = geometry_msgs::msg::PoseStamped;
using SetBool = std_srvs::srv::SetBool;
using Trigger = std_srvs::srv::Trigger;
using Header = std_msgs::msg::Header;  ///< 手持相机已解码帧的采集时间。
using Empty = std_msgs::msg::Empty;
using TeleopCommand = msg::TeleopCommand;
using TeleopStatus = msg::TeleopStatus;
using namespace std::chrono_literals;

constexpr int64_t kNsPerMs = 1'000'000;  ///< 毫秒转换为单调时钟纳秒。
constexpr int64_t kNsPerSec = 1'000'000'000;  ///< 秒转换为纳秒。
constexpr int64_t kStopTimeoutNs = 500 * kNsPerMs;  ///< 驱动停止服务的应答期限。
constexpr int64_t kStopQuietNs = 80 * kNsPerMs;  ///< 停发后等待 DDS 旧透传过期的窗口。
constexpr auto kExitStopWait = 1200ms;  ///< 为两次驱动停止请求留出应答和定时器调度时间。
static_assert(kStopQuietNs > std::chrono::nanoseconds(ControlMode{false}.lifespan()).count());
static_assert(kStopQuietNs > std::chrono::nanoseconds(ControlMode{true}.lifespan()).count());
volatile std::sig_atomic_t exit_requested = 0;  ///< 信号处理程序只设置退出请求。

/** @brief 请求在 ROS 上下文仍存活时停止机械臂并正常退出。 */
void request_exit(int)
{
  exit_requested = 1;
}

/** @brief 将反馈按 joint1 至 joint7 重排，缺轴、重复或无效角度时拒绝整包。 */
std::optional<Joints> ordered_joints(const JointState &message)
{
  if (message.position.size() != message.name.size()) {
    return std::nullopt;
  }
  Joints position_rad{};  // 按驱动关节顺序存储七个弧度值。
  for (size_t index = 0; index < position_rad.size(); ++index) {
    const std::string joint_name = "joint" + std::to_string(index + 1);
    const auto entry = std::find(message.name.begin(), message.name.end(), joint_name);
    if (entry == message.name.end() ||
      std::find(entry + 1, message.name.end(), joint_name) != message.name.end())
    {
      return std::nullopt;
    }
    position_rad[index] = message.position[std::distance(message.name.begin(), entry)];
    if (!std::isfinite(position_rad[index])) {
      return std::nullopt;
    }
  }
  return position_rad;
}

/** @brief 将米制刚体变换转换为 ROS 位姿，四元数按 XYZW 填充。 */
PoseStamped pose_message(const Eigen::Isometry3d &transform, const rclcpp::Time &time, const char *frame)
{
  PoseStamped message;  // 同一控制时刻发布的带坐标系位姿。
  const Eigen::Vector3d position = transform.translation();
  const Eigen::Quaterniond orientation(transform.linear());
  message.header.frame_id = frame;
  message.header.stamp = time;
  message.pose.position.x = position.x();
  message.pose.position.y = position.y();
  message.pose.position.z = position.z();
  message.pose.orientation.x = orientation.x();
  message.pose.orientation.y = orientation.y();
  message.pose.orientation.z = orientation.z();
  message.pose.orientation.w = orientation.w();
  return message;
}
}  // namespace

/** @brief 单线程 ROS 控制节点，专用工作线程和进程提供现成的输入快照。 */
class TeleopNode final : public rclcpp::Node
{
public:
  /** @brief 验证配置并启动追踪、视觉子进程和默认脱开的运动循环。 */
  TeleopNode() : Node("umi_teleop")
  {
    if (get_parameter("use_sim_time").as_bool()) {
      throw std::runtime_error("真机遥操需要系统 ROS 时钟");
    }
    const auto umi_calibration = path_parameter("umi_calibration");
    const auto desk_frame = path_parameter("desk_frame");
    const auto handumi_python = path_parameter("handumi_python");
    const auto survive_config = path_parameter("survive_configfile", false);
    const auto tracker_serial = setting<std::string>("tracker_serial", "");
    geometry_ = load_geometry(
      umi_calibration, path_parameter("robot_table_calibration"),
      path_parameter("robot_tcp_calibration"));

    tracker_timeout_ns_ = timeout_parameter("tracker_timeout_ms", 100);
    feedback_timeout_ns_ = timeout_parameter("feedback_timeout_ms", 100);
    operator_timeout_ns_ = timeout_parameter("operator_timeout_ms", 500);
    gripper_loss_ns_ = timeout_parameter("gripper_loss_timeout_ms", 500);
    MotionLimits limits{};  // 经配置与机械臂 URDF 限制后的运动约束。
    limits.max_ik_jump_rad = positive_parameter("max_ik_jump_rad", 0.15);
    limits.max_tracking_error_rad = positive_parameter("max_tracking_error_rad", 0.20);
    limits.max_fk_position_m = positive_parameter("max_fk_position_m", 0.003);
    limits.max_fk_angle_rad = positive_parameter("max_fk_angle_rad", 0.03);
    limits.gripper_slew_per_s = positive_parameter("gripper_slew_per_s", 2.0);
    limits.gripper_fresh_ns = std::min(timeout_parameter("gripper_fresh_ms", 100), gripper_loss_ns_);
    limits.gripper_loss_ns = gripper_loss_ns_;
    limits.command_period_ns = mode_.period_ns();
    load_joint_limits(path_parameter("robot_urdf"),
      positive_parameter("max_joint_speed_rad_s", 1.0), limits);
    motion_ = std::make_unique<RelativeMotion>(
      kinematics_, limits, geometry_.base_rotation_table, geometry_.flange_from_tcp,
      translation_scale_parameter());
    const auto worker_script = ament_index_cpp::get_package_prefix("umi_teleop") +
      "/lib/umi_teleop/gripper_worker.py";
    gripper_worker_ = std::make_unique<GripperWorker>(handumi_python, worker_script, umi_calibration);
    tracker_ = std::make_unique<ViveTracker>(desk_frame, survive_config, tracker_serial);

    auto live_feedback = rclcpp::SensorDataQoS().keep_last(1);  // 运动循环只需最新一包反馈。
    joint_sub_ = create_subscription<JointState>(
      "/joint_states", live_feedback, [this](const JointState &message) { accept_joints(message); });
    gripper_sub_ = create_subscription<Opening>(
      "/motion_control/right_gripper_state", live_feedback, [this](const Opening &message) {
        if (enabled_ && (!valid_right(message) ||
          message.right_feedback_epoch != gripper_feedback_.right_feedback_epoch))
        {
          disengage("右夹爪反馈失效或代次改变，请重新接合", false);
        }
        gripper_feedback_ns_ = valid_right(message) ? monotonic_ns() : 0;
        gripper_feedback_ = message;
      });
    heartbeat_sub_ = create_subscription<Empty>(
      "/umi/teleop/operator_heartbeat", rclcpp::QoS(1).best_effort(),
      [this](const Empty &) { operator_ns_ = monotonic_ns(); });

    // 透传目标只适用于当前控制时刻，禁止 DDS 在超龄后再次交付旧目标。
    const auto control_qos = rclcpp::QoS(1).lifespan(rclcpp::Duration(mode_.lifespan()));
    joint_pub_ = create_publisher<Jointpos>("/rm_driver/movej_canfd_cmd", control_qos);
    gripper_pub_ = create_publisher<Opening>("/motion_control/right_gripper_command", control_qos);
    command_pub_ = create_publisher<TeleopCommand>("/umi/teleop/command", rclcpp::QoS(20));
    status_pub_ = create_publisher<TeleopStatus>(
      "/umi/teleop/status", rclcpp::QoS(1).reliable().transient_local());
    tracker_pub_ = create_publisher<PoseStamped>("/umi/teleop/tracker", 1);
    battery_pub_ = create_publisher<Battery>("/umi/teleop/tracker_battery", 1);
    umi_camera_pub_ = create_publisher<Header>("/umi/teleop/umi_camera_frame", live_feedback);
    umi_tcp_pub_ = create_publisher<PoseStamped>("/umi/teleop/umi_tcp", 1);
    target_tcp_pub_ = create_publisher<PoseStamped>("/umi/teleop/target_tcp", 1);
    actual_tcp_pub_ = create_publisher<PoseStamped>("/umi/teleop/actual_tcp", 1);
    stop_client_ = create_client<Trigger>("/robot_control/emergency_stop");
    initial_pose_ = std::make_unique<InitialPose>(*this,
      [this] {return initial_pose_problem();},
      [this](const std::string &reason) {disengage(reason, false);}, gripper_pub_,
      [this]() -> std::optional<Opening> {
        if (!fresh(monotonic_ns(), gripper_feedback_ns_, feedback_timeout_ns_)) {
          return std::nullopt;
        }
        return gripper_feedback_;
      });
    enable_service_ = create_service<SetBool>(
      "/umi/teleop/set_enabled", [this](const SetBool::Request::SharedPtr request,
      SetBool::Response::SharedPtr response) { set_enabled(request->data, *response); });

    timer_ = create_wall_timer(mode_.period(), [this] {
      if (enabled_) {monitor_.begin_tick(monotonic_ns());}
      tick();
      if (enabled_ && monitor_.end_tick(monotonic_ns())) {
        report_timing();
      }
    });
    RCLCPP_INFO(get_logger(), "CANFD %s，轨迹参数由 rm_driver 配置",
      mode_.high_follow ? "高跟随 100 Hz" : "低跟随 50 Hz");
    publish_status("等待硬件反馈与操作终端");
  }

  /** @brief 退出前停发控制并请求驱动停止。 */
  void stop_for_exit()
  {
    exiting_ = true;
    disengage("遥操节点退出", false);
  }

  /** @brief 判断退出前是否仍在处理两次停止请求。 */
  bool stop_pending() const
  {
    return stop_sequence_.running();
  }

  /** @brief 判断退出前最近的停止请求是否失败或仍未完成。 */
  bool stop_unconfirmed() const
  {
    return stop_sequence_.failed() || stop_pending();
  }

private:
  /** @brief 读取只在启动时生效的参数，避免运行期间配置和实际运动状态分离。 */
  template<typename T>
  T setting(const std::string &name, T default_value)
  {
    rcl_interfaces::msg::ParameterDescriptor descriptor;  // 所有约束在启动时固定。
    descriptor.read_only = true;
    return declare_parameter<T>(name, default_value, descriptor);
  }

  /** @brief 读取启动后只读的平移倍率，兼容 YAML 中的整数和浮点数写法。 */
  double translation_scale_parameter()
  {
    rcl_interfaces::msg::ParameterDescriptor descriptor;  // 允许 2 和 2.0 两种输入类型。
    descriptor.read_only = true;
    descriptor.dynamic_typing = true;
    const auto &value = declare_parameter(
      "translation_scale", rclcpp::ParameterValue(1.0), descriptor);  // 默认等比例跟随。
    if (value.get_type() == rclcpp::PARAMETER_INTEGER) {
      return static_cast<double>(value.get<int64_t>());
    }
    if (value.get_type() == rclcpp::PARAMETER_DOUBLE) {
      return value.get<double>();
    }
    throw std::invalid_argument("translation_scale 必须是数值");
  }

  /** @brief 校验配置使用可读的绝对路径，使 ROS 启动目录不影响路径解析。 */
  std::string path_parameter(const std::string &name, bool required = true)
  {
    const auto path = setting<std::string>(name, "");
    if (path.empty() && !required) {
      return path;
    }
    if (!std::filesystem::path(path).is_absolute() || !std::filesystem::is_regular_file(path)) {
      throw std::runtime_error(name + " 必须指定现有普通文件的绝对路径");
    }
    return path;
  }

  /** @brief 将正整数毫秒参数转换为纳秒，拒绝无效和溢出的值。 */
  int64_t timeout_parameter(const std::string &name, int64_t default_ms)
  {
    const int64_t ms = setting(name, default_ms);
    if (ms <= 0 || ms > INT64_MAX / kNsPerMs) {
      throw std::runtime_error(name + " 必须是正整数毫秒数");
    }
    return ms * kNsPerMs;
  }

  /** @brief 读取正有限浮点运动约束。 */
  double positive_parameter(const std::string &name, double default_value)
  {
    const auto value = setting(name, default_value);
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::runtime_error(name + " 必须是正有限数值");
    }
    return value;
  }

  /** @brief 验证实测关节顺序与驱动时间戳，用单调时钟记录收包寿命。 */
  void accept_joints(const JointState &message)
  {
    const auto position = ordered_joints(message);
    const auto stamp = message.header.stamp;  // 驱动提供的有效 ROS 时间戳。
    const int64_t stamp_ns = stamp.sec * kNsPerSec + stamp.nanosec;
    if (!position || stamp.sec < 0 || stamp.nanosec >= kNsPerSec ||
      !fresh(now().nanoseconds(), stamp_ns, feedback_timeout_ns_))
    {
      joints_ns_ = 0;
      return;
    }
    joints_ = *position;
    joints_stamp_ns_ = stamp_ns;
    joints_ns_ = monotonic_ns();
  }

  /**
   * @brief 更新手持夹爪结果，向预览端发布成功解码的帧时间，标签漏检仍上报。
   * @return 超出漏检上限的新旧有效识别间隔（纳秒），否则返回零。
   */
  int64_t update_gripper()
  {
    const auto frame = gripper_worker_->latest();  // 视觉进程返回的最新一帧。
    int64_t gap_ns = 0;  // 防止控制循环卡顿后用迟到的新帧掩盖超长漏检。
    if (frame && frame->stamp_ns > vision_.frame_ns && frame->stamp_ns <= monotonic_ns()) {
      vision_.frame_ns = frame->stamp_ns;
      if (frame->opening != -2.0 && umi_camera_pub_->get_subscription_count() > 0) {
        // 保留采集到解码的延迟，避免积压的旧帧在发布时被当成新画面。
        const auto age_ns = monotonic_ns() - frame->stamp_ns;  // V4L2 单调帧龄，单位 ns。
        Header header;  // 只发送采集时刻，不传输手持相机图像。
        header.stamp = now() - rclcpp::Duration::from_nanoseconds(age_ns);
        umi_camera_pub_->publish(header);
      }
      if (std::isfinite(frame->opening) && frame->opening >= 0 && frame->opening <= 1) {
        if (vision_.last_valid_ns > 0 && frame->stamp_ns - vision_.last_valid_ns > gripper_loss_ns_) {
          gap_ns = frame->stamp_ns - vision_.last_valid_ns;
        }
        vision_.opening = frame->opening;
        vision_.last_valid_ns = frame->stamp_ns;
      } else {
        vision_.opening.reset();
      }
    }
    return gap_ns;
  }

  /** @brief 从同一采样计算手持 TCP，可选同步发布 Tracker、电量和尖端位姿。 */
  std::optional<Eigen::Isometry3d> current_umi_tcp(
    const std::optional<TrackerPose> &tracker, bool preview = false) const
  {
    if (!tracker || !fresh(monotonic_ns(), tracker->stamp_ns, tracker_timeout_ns_)) {
      return std::nullopt;
    }
    const auto tcp = tracker->table_from_tracker * geometry_.tracker_from_tcp;  // 桌面系手持尖端。
    if (preview) {
      const auto stamp = now();  // 两种位姿共享同一 ROS 时刻。
      tracker_pub_->publish(pose_message(tracker->table_from_tracker, stamp, "umi_table"));
      umi_tcp_pub_->publish(pose_message(tcp, stamp, "umi_table"));
      if (tracker->battery_percent >= 0 && tracker->battery_percent <= 100) {
        Battery battery;  // ROS 电量以 0 至 1 的比例表示。
        battery.header.stamp = stamp;
        battery.present = true;
        battery.percentage = tracker->battery_percent / 100.0F;
        battery.power_supply_status = tracker->charging ?
          Battery::POWER_SUPPLY_STATUS_CHARGING : Battery::POWER_SUPPLY_STATUS_DISCHARGING;
        battery_pub_->publish(battery);
      }
    }
    return tcp;
  }

  /** @brief 初始位姿操作独立于手持追踪，但必须已脱开、停止确认且反馈新鲜。 */
  std::string initial_pose_problem() const
  {
    const auto time = monotonic_ns();  // 与遥操共用反馈和操作员超时。
    if (exiting_ || enabled_ || stop_unconfirmed()) {
      return "请先脱开遥操并等待停止确认";
    }
    if (!fresh(time, operator_ns_, operator_timeout_ns_) ||
      !fresh(time, joints_ns_, feedback_timeout_ns_) || !stop_client_->service_is_ready())
    {
      return "操作终端心跳、关节反馈或驱动停止服务不可用";
    }
    return "";
  }

  /** @brief 检查执行器、追踪、反馈和终端是否允许接合或继续运动。 */
  std::string readiness(int64_t now_ns, bool tracker_valid, bool require_operator = true) const
  {
    if (stop_sequence_.running() || stop_sequence_.failed()) {
      return stop_sequence_.failed() ? "二次停止未确认，按 D 重试" : "等待二次停止确认";
    }
    if (require_operator && !fresh(now_ns, operator_ns_, operator_timeout_ns_)) {
      return "操作终端心跳超时";
    }
    if (!stop_client_->service_is_ready() || joint_pub_->get_subscription_count() == 0 ||
      gripper_pub_->get_subscription_count() == 0)
    {
      return "等待 RM75B、Dex1-1 和驱动停止服务";
    }
    if (!tracker_valid) {
      const auto error = tracker_->error();
      return error.empty() ? "Vive Tracker 追踪无效或超时" : error;
    }
    if (gripper_worker_->exited()) {
      return "手持夹爪视觉进程已退出";
    }
    if (!fresh(now_ns, joints_ns_, feedback_timeout_ns_)) {
      return "RM75B 实测关节反馈无效或超时";
    }
    if (!fresh(now_ns, gripper_feedback_ns_, feedback_timeout_ns_)) {
      return "Dex1-1 实测开度无效或超时";
    }
    return "";
  }

  /** @brief 立即停发关节与夹爪目标并启动两次停止序列，显式脱开可以重试失败。 */
  void disengage(const std::string &reason, bool retry)
  {
    const bool was_enabled = enabled_;  // 仅在本次接合结束后输出剩余统计。
    const bool should_stop = enabled_ || initial_pose_->moving() ||
      (retry && stop_sequence_.failed());  // 回位期间 D 和退出同样要停机。
    if (initial_pose_->moving()) {
      initial_pose_->cancel();
    }
    operator_detached_ = retry && enabled_;  // 只接受由终端从接合状态发起的正常脱开。
    enabled_ = false;
    operator_ns_ = 0;  // 脱开前的心跳不能授权下一次回位或接合。
    last_stop_reason_ = reason;
    if (should_stop && !stop_sequence_.running()) {
      RCLCPP_WARN(get_logger(), "%s", reason.c_str());
      stop_sequence_.begin(monotonic_ns());
      send_stop_request();
    }
    if (was_enabled) {report_timing();}
    publish_status(reason);
  }

  /** @brief 发送当前阶段的停止请求，回调更新状态但不重新启用遥操。 */
  void send_stop_request()
  {
    const char *stage = stop_sequence_.final_request() ? "二次" : "首次";  // 日志中的停止阶段。
    try {
      const auto future = stop_client_->async_send_request(
        std::make_shared<Trigger::Request>(), [this, stage](rclcpp::Client<Trigger>::SharedFuture result) {
          stop_request_id_.reset();
          try {
            const auto response = result.get();  // 驱动报告的停止结果。
            stop_sequence_.complete(response->success);
            if (!response->success) {
              RCLCPP_ERROR(get_logger(), "%s停止请求失败：%s", stage, response->message.c_str());
            }
          } catch (const std::exception &error) {
            stop_sequence_.complete(false);
            RCLCPP_ERROR(get_logger(), "%s停止应答读取失败：%s", stage, error.what());
          }
        });
      stop_request_id_ = future.request_id;
    } catch (const std::exception &error) {
      stop_sequence_.complete(false);
      RCLCPP_ERROR(get_logger(), "%s停止请求发送失败：%s", stage, error.what());
    }
  }

  /** @brief 超时后取消等待，并在静默窗口后再次请求驱动停止。 */
  void advance_stop(int64_t now_ns)
  {
    if (stop_sequence_.expired(now_ns)) {
      if (stop_request_id_) {
        stop_client_->remove_pending_request(*stop_request_id_);
        stop_request_id_.reset();
      }
      const char *stage = stop_sequence_.final_request() ? "二次" : "首次";  // 超时的请求阶段。
      RCLCPP_ERROR(get_logger(), "%s停止服务应答超时", stage);
      stop_sequence_.complete(false);
    }
    // 首次停止与队列内的 CANFD 可能交错。静默后重复请求以降低残留透传的影响。
    if (stop_sequence_.begin_final(now_ns)) {
      send_stop_request();
    }
  }

  /** @brief 从新鲜实测状态接合，首个命令等于机器人当前实测状态。 */
  void set_enabled(bool enable, SetBool::Response &response)
  {
    if (exiting_) {
      response.success = !enable;
      response.message = "遥操节点正在退出";
      return;
    }
    if (!enable) {
      disengage("操作员脱开遥操", true);
      response.success = true;
      response.message = "已脱开";
      return;
    }
    if (initial_pose_->busy()) {
      response.message = "初始位姿操作尚未结束";
      return;
    }
    if (enabled_) {
      response.success = true;
      response.message = "已接合";
      return;
    }
    update_gripper();
    const auto tracker = tracker_->latest();  // 与接合锚点同一份原生样本。
    const auto umi_tcp = current_umi_tcp(tracker);
    const int64_t now_ns = monotonic_ns();
    response.message = readiness(now_ns, umi_tcp.has_value());
    if (!response.message.empty() || !umi_tcp) {
      return;
    }
    try {
      const BodySample body{tracker->table_from_tracker, tracker->device_time_s, tracker->sequence};
      const auto start = motion_->engage(*umi_tcp, joints_, gripper_feedback_.opening, vision_, now_ns, tracker->device_time_s, &body);
      tracker_history_.clear();
      tracker_history_.push_back(*tracker);
      tracker_holding_ = false;
      ++engagement_id_;
      enabled_ = true;
      operator_detached_ = false;
      last_stop_reason_.clear();
      monitor_.engage(now_ns);
      // 从接合首条指令重新起算高跟随周期，避免与原有定时器紧邻发出两条目标。
      if (mode_.high_follow) {timer_->reset();}
      publish_command(start);
      RCLCPP_INFO(get_logger(),
        "遥操接合，joint1 至 joint7 起始实测角 [%.5f, %.5f, %.5f, %.5f, %.5f, %.5f, %.5f] rad",
        joints_[0], joints_[1], joints_[2], joints_[3], joints_[4], joints_[5], joints_[6]);
      publish_status("遥操已接合");
      response.success = true;
      response.message = "遥操已接合";
    } catch (const std::exception &failure) {
      response.message = failure.what();
      if (enabled_) {
        disengage(response.message, false);
      }
    }
  }

  /** @brief 发送七轴和夹爪命令，供录制器记录的命令只在两条消息成功发布后发出。 */
  void publish_command(const MotionCommand &motion)
  {
    TeleopCommand command;  // 先统一转换为驱动的 float32 弧度值，发布成功后再记录。
    std::copy(motion.joint_rad.begin(), motion.joint_rad.end(), command.joint_position_rad.begin());
    const auto joint = joint_command(mode_, command.joint_position_rad);  // 本模式的七轴指令。
    const auto gripper = right_target(gripper_feedback_, motion.gripper_opening);  // 跟随当前右侧代次。
    monitor_.publish(monotonic_ns());
    joint_pub_->publish(joint);
    gripper_pub_->publish(gripper);
    command.header.stamp = now();
    command.engagement_id = engagement_id_;
    command.gripper_opening = gripper.opening;
    command_pub_->publish(command);
    target_tcp_pub_->publish(pose_message(motion.base_from_tcp, command.header.stamp, "base_link"));
  }

  /** @brief 发布当前遥操状态与本次接合编号。 */
  void publish_status(const std::string &detail)
  {
    TeleopStatus status;  // 供 Rerun 和录制状态机区分当前接合与旧消息。
    status.header.stamp = now();
    status.engagement_id = engagement_id_;
    status.enabled = enabled_;
    status.operator_stop_confirmed = operator_detached_ && !stop_unconfirmed() &&
      !initial_pose_->busy();
    status.detail = detail;
    status_pub_->publish(status);
  }

  /** @brief 在故障或恢复时输出最近控制拍使用的样本，重复序号表示复用了定位。 */
  void log_tracker_history(int64_t now_ns) const
  {
    for (size_t i = 1; i < tracker_history_.size(); ++i) {
      const auto &sample = tracker_history_[i];  // 当前控制拍读取的定位。
      const auto &previous = tracker_history_[i - 1];  // 上一控制拍读取的定位。
      const Eigen::Quaterniond q(sample.table_from_tracker.linear());  // 本体桌面系姿态。
      const auto pos = sample.table_from_tracker.translation();  // Tracker 本体位置，m。
      RCLCPP_WARN(get_logger(),
        "Tracker 序号 %llu，设备时间 %.6f s，采样间隔 %.2f ms，回调间隔 %.2f ms，"
        "距当前 %.2f ms，本体 xyz(m) %.5f %.5f %.5f，xyzw %.5f %.5f %.5f %.5f",
        static_cast<unsigned long long>(sample.sequence), sample.device_time_s,
        (sample.device_time_s - previous.device_time_s) * 1000,
        (sample.stamp_ns - previous.stamp_ns) * 1e-6, (now_ns - sample.stamp_ns) * 1e-6,
        pos.x(), pos.y(), pos.z(), q.x(), q.y(), q.z(), q.w());
    }
  }

  /** @brief 输出本窗口的控制节拍，间隔达到两拍或计算超期时输出警告。 */
  void report_timing()
  {
    const auto &interval = monitor_.interval;  // 控制回调之间的间隔。
    const auto &duration = monitor_.duration;  // 回调开始到完成的时间。
    const auto &command = monitor_.command;  // ROS 发布间隔，不含驱动和网络传输。
    if (!duration.count && !command.count) {return;}
    const auto two_periods = std::chrono::nanoseconds(mode_.lifespan()).count();  // 两拍，ns。
    std::ostringstream out;  // 只在汇总时格式化日志。
    out << std::fixed << std::setprecision(3) << "控制周期 " << mode_.period().count()
        << " ms，均值/最大值(ms)/超周期次数/样本数";
    const auto append = [&out](const char *name, const TimingStats &stats) {  // 各项共用相同单位和顺序。
      out << "，" << name << " " << stats.mean_ms() << "/" << stats.max_ns * 1e-6
          << "/" << stats.over << "/" << stats.count;
    };
    append("回调间隔", interval);
    append("执行耗时", duration);
    append("ROS 关节发布间隔", command);
    if (duration.over || interval.max_ns >= two_periods || command.max_ns >= two_periods) {
      RCLCPP_WARN(get_logger(), "%s", out.str().c_str());
    } else {
      RCLCPP_INFO(get_logger(), "%s", out.str().c_str());
    }
    monitor_.clear_window(monotonic_ns());
  }

  /** @brief 检查所有输入和停止应答，运行单次控制及状态刷新。 */
  void tick()
  {
    const int64_t before_input_ns = monotonic_ns();
    advance_stop(before_input_ns);
    if (exiting_) {
      return;
    }
    initial_pose_->poll();
    const auto vision_gap_ns = update_gripper();  // 新旧有效识别间超限的间隔，纳秒。
    const auto tracker = tracker_->latest();  // 同一份快照同时用于控制和时序诊断。
    const auto umi_tcp = current_umi_tcp(tracker, true);
    const int64_t now_ns = monotonic_ns();
    auto problem = readiness(now_ns, umi_tcp.has_value(), enabled_);  // 空表明主要硬件和终端已就绪。
    if (enabled_ && vision_gap_ns > 0) {
      problem = "手持夹爪视觉开度超时，恢复识别前有效开度间隔 " +
        std::to_string(vision_gap_ns / kNsPerMs) + " ms";
    }
    std::optional<Eigen::Isometry3d> actual;  // 复用本拍实测正解，反馈过期时不报告高度。
    try {
      if (fresh(now_ns, joints_ns_, feedback_timeout_ns_)) {
        actual = motion_->actual_tcp(joints_);
        actual_tcp_pub_->publish(pose_message(*actual, now(), "base_link"));
      }
      if (enabled_) {
        if (!problem.empty() || !umi_tcp) {
          disengage(problem, false);
          return;
        }
        tracker_history_.push_back(*tracker);
        if (tracker_history_.size() > 6) {
          tracker_history_.pop_front();
        }
        const BodySample body{tracker->table_from_tracker, tracker->device_time_s, tracker->sequence};
        const auto command = motion_->advance(*umi_tcp, joints_, vision_, now_ns, tracker->device_time_s, &body);  // 已验算的目标。
        publish_command(command);
        std::string status = "遥操已接合";  // 预览需区分主动保持与异常脱开。
        if (command.tracker_hold != tracker_holding_) {
          // 高频保持切换时限制日志写盘频率，故障脱开始终输出完整窗口。
          if (command.tracker_hold && now_ns - last_tracker_dump_ns_ >= kNsPerSec) {
            log_tracker_history(now_ns);
            last_tracker_dump_ns_ = now_ns;
          }
          RCLCPP_WARN(get_logger(), "%s，保持 %.1f ms，%s", command.tracker_hold ?
            "Tracker 输入突变，暂时保持" : "Tracker 输入恢复，继续限速跟随", command.tracker_hold ? 0.0 : (now_ns - tracker_hold_start_) * 1e-6, motion_->tracker_detail().c_str());
          if (command.tracker_hold) {tracker_hold_start_ = now_ns;}
          tracker_holding_ = command.tracker_hold;
        }
        if (command.tracker_hold) {
          status += "，Tracker 输入突变，保持上一指令";
        } else if (command.held_joint != 0) {
          status += "，joint" + std::to_string(std::abs(command.held_joint)) +
            " 接近运动边界，机械臂保持，请回撤";
          if (actual) {
            const auto dz = motion_->height_changes(*umi_tcp, *actual);  // 桌面系相对高度，mm。
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000,
              "%s，接合后高度变化（mm）手持 %.2f，目标 %.2f，实测 %.2f",
              status.c_str(), dz.umi_mm, dz.target_mm, dz.actual_mm);
          }
        }
        problem = motion_->gripper_problem(vision_, now_ns);
        publish_status(problem.empty() ? status : status + "，" + problem + "，开度保持");
        return;
      }
    } catch (const std::exception &failure) {
      if (enabled_) {
        // 用本周期参与计算的关节包时间戳，区分反馈传输延迟和机械臂执行滞后。
        const auto age_ms = (now().nanoseconds() - joints_stamp_ns_) / kNsPerMs;
        disengage(std::string(failure.what()) + "，关节反馈年龄 " +
          std::to_string(age_ms) + " ms", false);
        log_tracker_history(now_ns);
        if (umi_tcp && actual) {
          const auto dz = motion_->height_changes(*umi_tcp, *actual);  // 先发停止请求，再输出诊断。
          const auto step = motion_->input_step(*umi_tcp, now_ns);  // 距最近接受指令的时间与手持增量。
          RCLCPP_WARN(get_logger(),
            "接合后高度变化（mm）手持 %.2f，最近接受的目标 %.2f，实测 %.2f。"
            "距最近接受指令 %.2f ms，手持位移 %.2f mm，转角 %.4f rad",
            dz.umi_mm, dz.target_mm, dz.actual_mm,
            step.interval_ms, step.translation_mm, step.rotation_rad);
        }
        return;
      }
      problem = failure.what();
    }
    if (problem.empty()) {
      problem = motion_->gripper_problem(vision_, now_ns);
    }
    if (initial_pose_->busy()) {
      publish_status(initial_pose_->detail());
      return;
    }
    if (!last_stop_reason_.empty()) {
      problem = last_stop_reason_ + (problem.empty() ? "。按 E 重新接合" : "。 " + problem);
    }
    publish_status(problem.empty() ? "已就绪，按 E 接合" : problem);
  }

  const ControlMode mode_ = ControlMode::parse(
    setting<std::string>("control_mode", "low_50hz"));  ///< 启动时固定跟随模式和周期。
  ControlMonitor monitor_{mode_};  ///< 仅统计接合期间的控制节拍。
  std::deque<TrackerPose> tracker_history_;  ///< 最近六个控制拍的原生定位快照。
  int64_t last_tracker_dump_ns_{0};  ///< 上次保持诊断输出的单调时刻，单位 ns。
  int64_t tracker_hold_start_{0};  ///< 保持开始的单调时间 ns。
  bool tracker_holding_{false};  ///< 上一拍是否因 Tracker 突变保持。
  Rm75Kinematics kinematics_;  ///< SDK 离线正逆解实例。
  std::unique_ptr<InitialPose> initial_pose_;  ///< 串行代理驱动初始位姿服务。
  Geometry geometry_;  ///< 本次运行固定使用的几何标定。
  std::unique_ptr<RelativeMotion> motion_;  ///< 一次接合的运动锚点和限速状态。
  std::unique_ptr<GripperWorker> gripper_worker_;  ///< 手持夹爪视觉子进程。
  std::unique_ptr<ViveTracker> tracker_;  ///< Vive Tracker 轮询线程。
  Joints joints_{};  ///< 最近的有序机械臂反馈，单位弧度。
  GripperVision vision_;  ///< 手持相机的开度及其单调时间戳。
  Opening gripper_feedback_;  ///< 右侧 Dex1-1 实测开度及反馈代次。
  int64_t joints_ns_{0};  ///< 关节反馈收到时间，单调纳秒。
  int64_t joints_stamp_ns_{0};  ///< 当前关节包的驱动时间戳，ROS 时钟纳秒。
  int64_t gripper_feedback_ns_{0};  ///< 夹爪反馈收到时间，单调纳秒。
  int64_t operator_ns_{0};  ///< 操作终端上次心跳时间，单调纳秒。
  int64_t tracker_timeout_ns_{0};  ///< Tracker 位姿超时时间，单调纳秒。
  int64_t feedback_timeout_ns_{0};  ///< 实测机器人反馈超时时间，单调纳秒。
  int64_t operator_timeout_ns_{0};  ///< 独立操作终端心跳超时时间，单调纳秒。
  int64_t gripper_loss_ns_{0};  ///< 手持夹爪识别连续漏检的最大时长，单调纳秒。
  StopSequence stop_sequence_{kStopQuietNs, kStopTimeoutNs};  ///< 停止静默、二次请求与失败锁定。
  std::optional<int64_t> stop_request_id_;  ///< 尚未获得应答的驱动停止请求。
  bool exiting_{false};  ///< 退出期间仅驱动停止序列，禁止重新接合。
  bool operator_detached_{false};  ///< 本次接合由终端主动脱开，故障和停止重试均为假。
  bool enabled_{false};  ///< 是否已捕获有效锚点且可发送运动命令。
  uint64_t engagement_id_{0};  ///< 单个遥操进程内递增的主动接合编号。
  std::string last_stop_reason_;  ///< 上次脱开原因，保留到下一次成功接合。
  rclcpp::Subscription<JointState>::SharedPtr joint_sub_;  ///< 实测机械臂反馈订阅。
  rclcpp::Subscription<Opening>::SharedPtr gripper_sub_;  ///< 实测夹爪状态订阅。
  rclcpp::Subscription<Empty>::SharedPtr heartbeat_sub_;  ///< 终端操作心跳订阅。
  rclcpp::Publisher<Jointpos>::SharedPtr joint_pub_;  ///< 两种模式共用驱动的标准透传话题。
  rclcpp::Publisher<Opening>::SharedPtr gripper_pub_;  ///< Dex1-1 开度命令发布。
  rclcpp::Publisher<TeleopCommand>::SharedPtr command_pub_;  ///< 录制使用的带时间戳命令流。
  rclcpp::Publisher<TeleopStatus>::SharedPtr status_pub_;  ///< 接合状态和异常原因。
  rclcpp::Publisher<PoseStamped>::SharedPtr tracker_pub_;  ///< 桌面系 Tracker 原始定位。
  rclcpp::Publisher<Battery>::SharedPtr battery_pub_;  ///< 预览专用 Tracker 电量。
  rclcpp::Publisher<Header>::SharedPtr umi_camera_pub_;  ///< 预览专用手持相机帧时间。
  rclcpp::Publisher<PoseStamped>::SharedPtr umi_tcp_pub_;  ///< 桌面坐标系 UMI TCP 位姿。
  rclcpp::Publisher<PoseStamped>::SharedPtr target_tcp_pub_;  ///< 机器人基座系目标 TCP 位姿。
  rclcpp::Publisher<PoseStamped>::SharedPtr actual_tcp_pub_;  ///< 机器人基座系实测 TCP 位姿。
  rclcpp::Service<SetBool>::SharedPtr enable_service_;  ///< 交互终端独立接合和脱开。
  rclcpp::Client<Trigger>::SharedPtr stop_client_;  ///< 现有机器人驱动的停止服务。
  rclcpp::TimerBase::SharedPtr timer_;  ///< 按启动模式调度的控制循环。
};
}  // namespace umi_teleop

/** @brief 运行遥操节点，收到 SIGINT 或 SIGTERM 时先调用驱动停止服务。 */
int main(int argc, char **argv)
{
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, umi_teleop::request_exit);
  std::signal(SIGTERM, umi_teleop::request_exit);
  std::shared_ptr<umi_teleop::TeleopNode> node;  // 必须先停止真机控制，再销毁 ROS 上下文。
  rclcpp::executors::SingleThreadedExecutor executor;  // 控制状态仅在此执行器访问。
  int exit_code = 0;  // 启动或执行失败时返回非零状态。
  try {
    node = std::make_shared<umi_teleop::TeleopNode>();
    executor.add_node(node);
    while (!umi_teleop::exit_requested && rclcpp::ok()) {
      executor.spin_once(std::chrono::milliseconds(100));
    }
  } catch (const std::exception &error) {
    RCLCPP_ERROR(rclcpp::get_logger("umi_teleop"), "%s", error.what());
    exit_code = 1;
  }
  if (node && rclcpp::ok()) {
    try {
      node->stop_for_exit();
      const auto deadline = std::chrono::steady_clock::now() + umi_teleop::kExitStopWait;
      while (node->stop_pending() && std::chrono::steady_clock::now() < deadline) {
        executor.spin_once(std::chrono::milliseconds(20));
      }
      if (node->stop_unconfirmed()) {
        RCLCPP_ERROR(node->get_logger(), "退出前未确认二次停止");
        exit_code = 1;
      }
    } catch (const std::exception &error) {
      RCLCPP_ERROR(node->get_logger(), "遥操退出失败：%s", error.what());
      exit_code = 1;
    }
  }
  rclcpp::shutdown();
  return exit_code;
}
