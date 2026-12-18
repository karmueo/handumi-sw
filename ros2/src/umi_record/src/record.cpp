/**
 * @file record.cpp
 * @brief ROS 订阅、帧对齐和 UMI 录制终端；数据集写入由独立 Python 进程负责。
 */
#include "record_terminal.hpp"
#include "synchronization.hpp"
#include "worker_bridge.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <poll.h>
#include <signal.h>
#include <termios.h>
#include <unistd.h>

#include <ament_index_cpp/get_package_prefix.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/parameter_map.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/battery_state.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/empty.hpp>
#include <rm_ros_interfaces/msg/dex1_opening.hpp>
#include <usb_camera/msg/timestamp_status.hpp>
#include <std_msgs/msg/header.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <umi_teleop/msg/teleop_command.hpp>
#include <umi_teleop/msg/teleop_status.hpp>
#include <yaml-cpp/yaml.h>

namespace umi_record
{
namespace
{
using namespace std::chrono_literals;
using Steady = std::chrono::steady_clock;  ///< 本机看门狗使用单调时钟。
using Arm = std::array<float, 7>;  ///< 按 RM75B 关节顺序排列的弧度。
using Image = sensor_msgs::msg::CompressedImage;  ///< 腕部或固定相机 JPEG。
using Timing = usb_camera::msg::TimestampStatus;  ///< 对应一帧的 V4L2 取戳状态。
using Opening = rm_ros_interfaces::msg::Dex1Opening;  ///< 仅使用右侧开度和反馈代次。
using Command = umi_teleop::msg::TeleopCommand;  ///< 控制节点实际发布的目标。
using Pose = geometry_msgs::msg::PoseStamped;  ///< Rerun 预览使用的位姿。
using Status = umi_teleop::msg::TeleopStatus;  ///< 当前遥操接合状态及诊断。
using Battery = sensor_msgs::msg::BatteryState;  ///< Tracker 电池状态。
using Header = std_msgs::msg::Header;  ///< 手持相机成功解码的帧时间。
using Trigger = std_srvs::srv::Trigger;  ///< 控制器初始位姿请求。
using PoseClient = rclcpp::Client<Trigger>;  ///< 异步操作服务，等待期间不阻塞键盘。
using EnableClient = rclcpp::Client<std_srvs::srv::SetBool>;  ///< 启用和脱开遥操的服务。

volatile sig_atomic_t exit_signal = 0;  ///< 信号处理器只写此标志，主循环负责释放资源。

/** @brief 标记进程需要退出，供终端信号处理器调用。 */
void on_signal(int)
{
  exit_signal = 1;
}

/** @brief 把 ROS header 中的时间转换成整数纳秒。 */
Timestamp stamp_ns(const builtin_interfaces::msg::Time & stamp)
{
  return static_cast<Timestamp>(stamp.sec) * 1'000'000'000 + stamp.nanosec;
}

/** @brief 校验 0 表示全闭、1 表示全开的归一化开度。 */
bool valid_opening(float opening)
{
  return std::isfinite(opening) && opening >= 0 && opening <= 1;
}

/** @brief 为 IPC 构造七轴弧度加归一化夹爪的 8 维数组。 */
Json::Value vector_json(const Arm & joints, float opening)
{
  Json::Value values(Json::arrayValue);  // 按训练数据要求的关节顺序编码。
  for (float angle : joints) {
    values.append(angle);
  }
  values.append(opening);
  return values;
}

/**
 * @brief 编码录制与预览共用的 TCP 或追踪位姿。
 * @param message ROS 带坐标系的位姿。
 * @return 米制 xyz 和四元数 xyzw，存在非有限值时返回空值。
 */
Json::Value pose_json(const Pose & message)
{
  const auto & p = message.pose.position;  // 位于消息 frame_id 中的平移，单位 m。
  const auto & q = message.pose.orientation;  // ROS 四元数按 xyzw 排列。
  Json::Value values(Json::arrayValue);  // 按 ROS 分量顺序保存。
  for (double element : {p.x, p.y, p.z, q.x, q.y, q.z, q.w}) {
    if (!std::isfinite(element)) {
      return {};
    }
    values.append(element);
  }
  return values;
}

/** @brief 创建一个控制包，编号用于关联异步回复。 */
Json::Value message(const char * kind, std::uint64_t episode = 0)
{
  Json::Value value(Json::objectValue);  // 发送到写盘进程的 JSON 行。
  value["kind"] = kind;
  if (episode != 0) {
    value["episode"] = Json::UInt64(episode);
  }
  return value;
}

/** @brief 解析具名反馈，忽略附加关节并拒绝缺失或重复的七轴字段。 */
std::optional<Arm> ordered_joints(const sensor_msgs::msg::JointState & message)
{
  if (message.name.size() != message.position.size()) {
    return std::nullopt;
  }
  Arm joints{};  // 按 joint1 至 joint7 排列，不依赖驱动的消息字段顺序。
  for (std::size_t offset = 0; offset < joints.size(); ++offset) {
    const std::string name = "joint" + std::to_string(offset + 1);  // 此轴在 URDF 中的名称。
    const auto match = std::find(message.name.begin(), message.name.end(), name);
    if (match == message.name.end() || std::find(match + 1, message.name.end(), name) != message.name.end()) {
      return std::nullopt;
    }
    const auto index = std::distance(message.name.begin(), match);  // 该关节在当前消息中的位置。
    joints[offset] = static_cast<float>(message.position[index]);
    if (!std::isfinite(joints[offset])) {
      return std::nullopt;
    }
  }
  return joints;
}

/** @brief 控制终端进入逐字符输入模式，退出时恢复终端配置。 */
class Keyboard
{
public:
  /** @brief 在交互终端关闭回显和行缓冲，支持按键即时生效。 */
  Keyboard()
  {
    if (isatty(STDIN_FILENO)) {
      if (tcgetattr(STDIN_FILENO, &original_) < 0) {
        throw std::runtime_error("无法读取终端设置");
      }
      auto raw = original_;  // 仅修改当前 recorder 的终端模式。
      cfmakeraw(&raw);
      // 保留 OPOST，避免子进程和 rclcpp 仅含 \n 的日志在终端阶梯状错行。
      raw.c_oflag |= OPOST;
      if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) < 0) {
        throw std::runtime_error("无法切换到逐键输入模式");
      }
      restore_ = true;
    }
  }

  /** @brief 恢复进入程序前的终端配置。 */
  ~Keyboard()
  {
    if (restore_) {
      tcsetattr(STDIN_FILENO, TCSANOW, &original_);
    }
  }

  /** @brief 读取当前可用的按键；终端关闭视作 Ctrl+C。 */
  std::string read_keys()
  {
    pollfd input{STDIN_FILENO, POLLIN, 0};  // 轮询一次，避免阻塞 ROS。
    std::string keys;  // 只向录制状态机交付真正的操作键。
    const auto time = Steady::now();  // 短等待用于区分独立 Esc 和方向键前缀。
    if (time >= escape_deadline_) {
      if (escape_) {
        keys.push_back('\x1b');
      }
      escape_ = false;
      escape_sequence_ = false;
    }
    if (poll(&input, 1, 0) > 0) {
      if (input.revents & (POLLERR | POLLNVAL)) {
        return "\x03";
      }
      char bytes[64];  // 单次最多读取 64 个终端字符。
      const auto received = read(STDIN_FILENO, bytes, sizeof(bytes));
      if (received == 0 || (received < 0 && errno != EINTR && errno != EAGAIN)) {
        return "\x03";
      }
      for (ssize_t index = 0; index < received; ++index) {
        const char key = bytes[index];  // 当前字符，可能是终端转义码的一部分。
        if (key == '\x03') {
          return "\x03";
        }
        if (escape_sequence_) {
          escape_sequence_ = key < '\x40' || key > '\x7e';
          continue;
        }
        if (escape_) {
          escape_ = false;
          if (key == '[' || key == 'O') {
            escape_sequence_ = true;
            continue;
          }
          keys.push_back('\x1b');
        }
        if (key == '\x1b') {
          escape_ = true;
          escape_deadline_ = time + 40ms;
        } else {
          keys.push_back(key);
        }
      }
    }
    return keys;
  }

private:
  termios original_{};  ///< 原始终端配置。
  bool restore_{false};  ///< 是否成功进入过逐字符输入模式。
  bool escape_{false};  ///< 等待确认是否是独立 Esc 按键。
  bool escape_sequence_{false};  ///< 忽略方向键等终端转义序列。
  Steady::time_point escape_deadline_{};  ///< 等待余下转义序列的截止时刻。
};

/** @brief 录制文件中的节点默认值和本次写盘任务的命令行选项。 */
struct Options
{
  std::vector<rclcpp::Parameter> defaults;  ///< 只取 umi_record 节点的配置，显式 ROS 参数优先。
  std::optional<rclcpp::QoS> fixed_qos;  ///< 固定视角关闭时为空，否则匹配清单中的图像可靠性。
  std::string python;  ///< HandUMI 环境的 Python 解释器。
  std::string output_dir;  ///< 原始 MJPEG 和逐帧数据的输出目录。
  std::string repo_id;  ///< 数据集标识，格式为 OWNER/NAME。
  std::string task;  ///< 写入每条样本的任务文本。
  bool resume{false};  ///< 是否续录已有数据集。
  bool preview{true};  ///< 是否启动 Rerun 并向它发送预览。

  /**
   * @brief 从录制文件中读取 ROS 参数默认值。
   * @param name 录制节点参数名。
   * @param fallback 文件缺项时的内置值。
   * @return 声明节点参数时使用的默认值。
   */
  template<typename T>
  T configured(const std::string & name, T fallback) const
  {
    for (const auto & parameter : defaults) {
      if (parameter.get_name() == name) {
        return parameter.get_value<T>();
      }
    }
    return fallback;
  }
};

/** @brief 构造写盘进程入口与数据集参数。 */
std::vector<std::string> writer_arguments(const Options & options)
{
  std::vector<std::string> arguments{
    ament_index_cpp::get_package_prefix("umi_record") + "/lib/umi_record/record_worker.py",
    "--output-dir", options.output_dir, "--repo-id", options.repo_id, "--task", options.task,
  };  // 不包含解释器路径，由 WorkerBridge 添加。
  if (options.resume) {
    arguments.push_back("--resume");
  }
  if (!options.preview) {
    arguments.push_back("--no-preview");
  }
  return arguments;
}

/** @brief 用启动时的本地年月日时分秒为本次录制生成相对目录。 */
std::string default_output_dir()
{
  const std::time_t now = std::time(nullptr);  // 启动时的系统时间，单位秒。
  std::tm local{};  // 按工作站时区换算的日期和时间。
  char stamp[15]{};  // 14 位年月日时分秒及字符串结束符。
  if (now == -1 || !localtime_r(&now, &local) ||
    std::strftime(stamp, sizeof(stamp), "%Y%m%d%H%M%S", &local) == 0)
  {
    throw std::runtime_error("无法获取本地时间，请用 --output-dir 指定录制目录");
  }
  return std::string("outputs/umi_teleop_record_") + stamp;
}

/**
 * @brief 按组合启动清单选择固定视角订阅，设备是否在线由实时话题判断。
 * @param path robot_control_bringup 的相机清单路径。
 * @return 固定相机图像 QoS，未配置或关闭时返回空值。
 */
std::optional<rclcpp::QoS> fixed_camera_qos(const std::string & path)
{
  const auto cameras = YAML::LoadFile(path)["cameras"];  // 以驱动命名空间后缀为键的设备映射。
  if (!cameras.IsMap() || !cameras["wrist"] || !cameras["wrist"].IsMap() ||
    (cameras["wrist"]["enabled"] && !cameras["wrist"]["enabled"].as<bool>()))
  {
    throw std::invalid_argument(path + " 需要启用 cameras.wrist");
  }
  const auto fixed = cameras["fixed"];  // 未声明固定视角时只录腕相机。
  if (!fixed) {
    return std::nullopt;
  }
  if (!fixed.IsMap()) {
    throw std::invalid_argument(path + " 中 cameras.fixed 须为映射");
  }
  if (fixed["enabled"] && !fixed["enabled"].as<bool>()) {
    return std::nullopt;
  }
  const auto defaults = YAML::LoadFile(
    ament_index_cpp::get_package_share_directory("usb_camera") + "/config/usb_camera.yaml")
    ["/**"]["ros__parameters"];  // 多相机驱动也使用这份默认配置。
  const auto reliability = fixed["publish_reliability"].as<std::string>(
    defaults["publish_reliability"].as<std::string>("reliable"));  // 仅图像可靠性可选。
  if (reliability == "best_effort") {
    return rclcpp::QoS(20).best_effort();
  }
  if (reliability != "reliable") {
    throw std::invalid_argument(path + " 中 cameras.fixed.publish_reliability 无效");
  }
  return rclcpp::QoS(20).reliable();
}

/**
 * @brief 补齐终端和写盘进程共用的参数，显式值仍由写盘进程在加锁后校验。
 * @param[in,out] options 已解析的命令行参数，空字符串表示未指定。
 * @throws std::invalid_argument 续录所需的元数据无法读取或字段无效。
 */
void fill_dataset_options(Options & options)
{
  if (!options.resume) {
    if (options.repo_id.empty()) {
      options.repo_id = "crystal/umi";
    }
    if (options.task.empty()) {
      options.task = "pick and place";
    }
    return;
  }
  if (!options.repo_id.empty() && !options.task.empty()) {
    return;
  }

  const auto path = std::filesystem::path(options.output_dir) / "meta/info.json";  // 原始数据集清单。
  std::ifstream input(path);  // 只读打开，不创建或修改数据集。
  Json::Value info;  // 数据集发布时保存的录制参数。
  std::string errors;  // JSON 解析失败的位置和原因。
  if (!input) {
    throw std::invalid_argument("无法读取续录元数据：" + path.string());
  }
  if (!Json::parseFromStream(Json::CharReaderBuilder{}, input, &info, &errors) || !info.isObject()) {
    throw std::invalid_argument("续录元数据格式错误：" + path.string() + " " + errors);
  }
  const auto read_field = [&](const char * key) {  // 缺失或无效的字段不能回退到新建默认值。
      const auto & value = info[key];  // 原样保留任务文本中的空格。
      if (!value.isString() || value.asString().find_first_not_of(" \t\r\n") == std::string::npos) {
        throw std::invalid_argument(path.string() + " 缺少有效的 " + key);
      }
      return value.asString();
    };
  if (options.repo_id.empty()) {
    options.repo_id = read_field("repo_id");
  }
  if (options.task.empty()) {
    options.task = read_field("task");
  }
}

/** @brief 解析录制命令，新建时补齐默认值，续录时要求明确选择已有目录。 */
Options parse_options(const std::vector<std::string> & arguments)
{
  Options options;  // 传递给录制节点和写盘进程的参数。
  std::string record_config;  // 录制同步参数文件。
  std::string cameras_config;  // 联合启动和录制终端共用的相机清单。
  const char * configured_python = std::getenv("HANDUMI_PYTHON");  // 可由工作区脚本设置。
  options.python = configured_python ? configured_python :
    (std::filesystem::current_path() / ".venv/bin/python").string();
  for (std::size_t index = 1; index < arguments.size(); ++index) {
    const auto & argument = arguments[index];  // 当前选项或标志。
    if (argument == "--resume") {
      options.resume = true;
      continue;
    }
    if (argument == "--no-preview") {
      options.preview = false;
      continue;
    }
    std::string * value = nullptr;  // 当前命令行选项要覆盖的字段。
    if (argument == "--record-config") {
      value = &record_config;
    } else if (argument == "--cameras-config") {
      value = &cameras_config;
    } else if (argument == "--output-dir") {
      value = &options.output_dir;
    } else if (argument == "--repo-id") {
      value = &options.repo_id;
    } else if (argument == "--task") {
      value = &options.task;
    } else if (argument == "--handumi-python") {
      value = &options.python;
    } else {
      throw std::invalid_argument("未知参数：" + argument);
    }
    if (++index == arguments.size() || arguments[index].empty() ||
      arguments[index].compare(0, 2, "--") == 0)
    {
      throw std::invalid_argument("缺少参数值：" + argument);
    }
    *value = arguments[index];
  }
  if (options.output_dir.empty()) {
    if (options.resume) {
      throw std::invalid_argument("续录时请用 --output-dir 指定已有数据集目录");
    }
    options.output_dir = default_output_dir();
  }
  fill_dataset_options(options);
  if (record_config.empty()) {
    record_config = ament_index_cpp::get_package_share_directory("umi_record") +
      "/config/record.yaml";
  }
  // 直接把错误节点的 YAML 传给 ROS 会静默使用默认值，可能漏录固定视角。
  auto nodes = rclcpp::parameter_map_from_yaml_file(record_config);  // 按节点全名分组的参数。
  const auto record = nodes.find("/umi_record");  // 录制节点对应的配置段。
  if (record == nodes.end()) {
    throw std::invalid_argument(record_config + " 缺少 umi_record.ros__parameters");
  }
  options.defaults = std::move(record->second);
  if (cameras_config.empty()) {
    cameras_config = ament_index_cpp::get_package_share_directory("robot_control_bringup") +
      "/config/usb_cameras.yaml";
  }
  options.fixed_qos = fixed_camera_qos(cameras_config);
  return options;
}
}  // namespace

/** @brief 在单个 ROS 执行器内维护采集状态和时间对齐。 */
class RecordNode : public rclcpp::Node
{
public:
  /**
   * @brief 启动录制子进程并连接遥操和腕部相机话题。
   * @param options 终端传入的解释器、预览和数据集参数。
   */
  explicit RecordNode(const Options & options)
  : Node("umi_record"),
    preview_(options.preview),
    sync_skew_(milliseconds_param(options, "sync_skew_ms", 40, 1, 150)),
    max_camera_gap_(milliseconds_param(options, "camera_gap_ms", 50, 34, 150)),
    source_timeout_(milliseconds_param(options, "source_timeout_ms", 150, 50, 1000)),
    bridge_(options.python, writer_arguments(options))
  {
    const auto sensor_qos = rclcpp::SensorDataQoS().keep_last(16);  // 兼容可靠和 best effort 驱动。
    const auto teleop_qos = rclcpp::QoS(32).reliable();  // 保留接合边沿与已发送的连续动作标签。
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", sensor_qos, [this](sensor_msgs::msg::JointState::ConstSharedPtr data) {
        const auto joints = ordered_joints(*data);  // 收到的七轴实测弧度。
        const auto stamp = stamp_ns(data->header.stamp);  // ROS 驱动反馈时间。
        if (joints && stamp > 0) {
          joints_.push(stamp, *joints);
          joint_rx_ = Steady::now();
        }
      });
    gripper_sub_ = create_subscription<Opening>(
      "/motion_control/right_gripper_state", sensor_qos, [this](const Opening & data) {
        const bool valid = valid_opening(data.opening) && data.left_feedback_epoch == 0 &&
          data.right_feedback_epoch != 0;  // 排除共用开度和未连接的右夹爪。
        if (!valid || (gripper_epoch_ && gripper_epoch_ != data.right_feedback_epoch)) {
          grippers_ = {};
          gripper_rx_ = {};
          // 保存等待期间仍会对齐末帧，必须在插入新代次反馈前丢弃未封口回合。
          cancel("右夹爪反馈失效或代次改变");
        }
        gripper_epoch_ = valid ? data.right_feedback_epoch : 0;
        if (valid) {
          // Dex1Opening 无 header，按本订阅收到右侧实测开度的 ROS 时间匹配。
          grippers_.push(now().nanoseconds(), data.opening);
          gripper_rx_ = Steady::now();
        }
      });
    subscribe_timing(wrist_, "/usb_camera/wrist/timestamp_status");
    if (options.fixed_qos) {
      // 驱动离线时保持订阅，重启后可在下一回合重新加入。
      subscribe_timing(workspace_, "/usb_camera/fixed/timestamp_status");
      workspace_sub_ = create_subscription<Image>(
        "/usb_camera/fixed/image_raw/compressed", *options.fixed_qos,
        [this](Image::ConstSharedPtr image) {queue_image(workspace_, std::move(image));});
    }
    command_sub_ = create_subscription<Command>(
      "/umi/teleop/command", teleop_qos, [this](Command::ConstSharedPtr data) {
        const auto stamp = stamp_ns(data->header.stamp);  // 控制节点实际发布的 ROS 时间。
        if (stamp > 0 && valid_opening(data->gripper_opening) &&
          std::all_of(data->joint_position_rad.begin(), data->joint_position_rad.end(),
          [](float angle) {return std::isfinite(angle);}))
        {
          command_rx_ = Steady::now();
          latest_command_id_ = data->engagement_id;
          commands_.push(stamp, std::move(data));
        }
      });
    status_sub_ = create_subscription<Status>(
      "/umi/teleop/status", teleop_qos, [this](Status::ConstSharedPtr status) {
        receive_status(std::move(status));
      });
    if (preview_ || terminal_.interactive()) {
      umi_camera_sub_ = create_subscription<Header>(
        "/umi/teleop/umi_camera_frame", sensor_qos, [this](const Header & frame) {
          umi_camera_stamp_ = stamp_ns(frame.stamp);
          umi_camera_rx_ = Steady::now();
        });
      battery_sub_ = create_subscription<Battery>(
        "/umi/teleop/tracker_battery", sensor_qos, [this](Battery::ConstSharedPtr data) {
          battery_ = std::move(data);
          battery_rx_ = Steady::now();
        });
    }
    const std::array<std::string, 4> topics{  // 下标与预览位姿顺序一致。
      "/umi/teleop/umi_tcp", "/umi/teleop/target_tcp", "/umi/teleop/actual_tcp",
      "/umi/teleop/tracker"};
    for (std::size_t index = 0; index < topics.size(); ++index) {
      if (!preview_ && (index == 0 || (index == 3 && !terminal_.interactive()))) {
        continue;
      }
      pose_subs_[index] = create_subscription<Pose>(
        topics[index], sensor_qos, [this, index](Pose::ConstSharedPtr pose) {
          const auto stamp = stamp_ns(pose->header.stamp);  // ROS 发布时间，单位 ns。
          if ((index == 1 || index == 2) && stamp > 0 && pose->header.frame_id == "base_link") {
            auto & timeline = index == 1 ? target_tcp_ : actual_tcp_;  // 仅录制基座系位姿。
            timeline.push(stamp, pose);
          }
          poses_[index] = std::move(pose);
          pose_rx_[index] = Steady::now();
        });
    }
    heartbeat_pub_ = create_publisher<std_msgs::msg::Empty>("/umi/teleop/operator_heartbeat", 1);
    home_client_ = create_client<Trigger>("/umi/teleop/return_home");
    open_home_client_ = create_client<Trigger>("/umi/teleop/return_home_and_open");
    save_client_ = create_client<Trigger>("/umi/teleop/set_initial_pose");
    enable_client_ = create_client<std_srvs::srv::SetBool>("/umi/teleop/set_enabled");
    timer_ = create_wall_timer(10ms, [this] {tick();});
    print_banner(options);
  }

  /** @brief 返回程序退出码，数据桥故障返回非零。 */
  int exit_code() const {return exit_code_;}

private:
  enum class Phase {Waiting, Idle, Capturing, ReturningToSave, Saving, Cancelling};  ///< 当前终端录制状态。

  /** @brief 按 H 或保存成功后只回位一次，任何中断均不补发。 */
  enum class AutoHome {Off, Saving, WaitingForStop, Queued};

  struct PendingImage
  {
    Image::ConstSharedPtr image;  ///< 原始相机消息，保留 JPEG 字节。
    Timestamp stamp;  ///< 映射后的 ROS 采集时间，单位 ns。
    Steady::time_point arrival;  ///< 收到帧后的单调时间，用于等待匹配反馈。
    std::uint64_t episode{0};  ///< 收到 JPEG 时所属回合，零表示不参与录制。
  };

  /** @brief 单路相机独立缓存两个 DDS 话题，按相同采集时间确认图像。 */
  struct CameraTiming
  {
    rclcpp::Subscription<Timing>::SharedPtr subscription;  ///< 可靠接收取戳异常和有效状态。
    std::deque<Timestamp> stamps;  ///< 尚未收到 JPEG 的状态，驱动可能丢弃旧图像。
    std::deque<PendingImage> images;  ///< 先于取戳状态到达的 JPEG。
    WorkerBridge::Jpeg preview;  ///< 本路最近一帧有效的原始 JPEG，仅供低帧率预览取样。
    Timestamp last_status{0};  ///< 最近有效状态的 ROS 纳秒时间。
    uint8_t source{Timing::SOURCE_UNKNOWN};  ///< 本路当前使用的 SOE 或 EOF。
    std::string problem;  ///< 尚未恢复的取戳故障，供开录诊断使用。
  };

  /** @brief 声明毫秒参数，检查区间并转换成纳秒。 */
  std::chrono::nanoseconds milliseconds_param(
    const Options & options, const std::string & name, int64_t value, int minimum, int maximum)
  {
    const auto configured = declare_parameter<int64_t>(name, options.configured(name, value));  // 毫秒值。
    if (configured < minimum || configured > maximum) {
      throw std::invalid_argument(
        name + " 须在 " + std::to_string(minimum) + "～" + std::to_string(maximum) + " 毫秒之间");
    }
    return std::chrono::milliseconds(configured);
  }

  /** @brief 按当前按键处理顺序生成操作引导，不触发服务或改变录制状态。 */
  RecordGuide terminal_guide() const
  {
    if (save_pending_) {
      return {"确认覆盖初始位姿", "待确认 " + std::to_string(remaining_seconds_) + " 秒",
        {"请确认机械臂已静止，将覆盖控制器初始位姿", "[Enter] 确认覆盖    [Esc] 取消"}, "[D] 停止"};
    }
    if (phase_ == Phase::ReturningToSave) {
      if (auto_home_ == AutoHome::WaitingForStop) {
        return {"等待停止后回位录制", "录制继续", {"正在等待停止确认"}, "[D] 或 [Esc] 取消并停止"};
      }
      return {"回位录制中", "录制继续", {"正在回位并张爪，到位后自动保存"}, "[D] 或 [Esc] 取消并停止"};
    }
    if (auto_home_ == AutoHome::WaitingForStop) {
      return {"等待停止后回位", "准备回位", {"正在等待脱开和停止确认"}, "[D] 或 [Esc] 取消回位"};
    }
    if (pose_queued_ || pose_request_) {
      if (!returning_) {
        return {"设置初始位姿中", "请等待", {"正在写入控制器"}, pose_queued_ ? "[Esc] 取消" : ""};
      }
      if (pose_stopping_) {
        return {"正在停止回位", "请等待", {"请确认机械臂已静止"}, ""};
      }
      return {"回位中", "请等待", {"请等待机械臂回位并停稳"}, "[D] 或 [Esc] 请求停止"};
    }
    if (start_deadline_) {
      return {"等待开录", "准备录制", {"等待遥操接合及采集反馈"}, "[D] 或 [Esc] 取消并脱开"};
    }
    if (phase_ == Phase::Waiting) {
      return {"初始化中", "请等待", {"正在准备数据集"}, "[Esc] 退出"};
    }
    if (phase_ == Phase::Capturing) {
      return {"录制中", "结束录制",
        {"[空格] 立即保存，再回位", "[H]    录制回位及张爪过程，到位后保存"},
        "[Esc] 取消本回合    [D] 脱开并取消"};
    }
    if (phase_ == Phase::Saving) {
      return {"保存中", "请等待", {"正在保存当前回合"},
        auto_home_ == AutoHome::Saving ? "[D] 或 [Esc] 取消自动回位" : "[D] 脱开"};
    }
    if (phase_ == Phase::Cancelling) {
      return {"取消中", "请等待", {"正在取消当前回合"}, "[D] 脱开"};
    }
    if (engaged()) {
      return {"待录制", "遥操已接合", {"[空格] 开始录制"}, "[H] 脱开并回位张爪    [D] 脱开    [Esc] 退出"};
    }
    if (operator_enabled_ || request_ || enable_request_ || !status_ || !fresh(status_rx_) ||
      status_->enabled)
    {
      return {"待录制", "请等待", {"等待遥操状态确认"}, "[D] 脱开    [Esc] 退出"};
    }
    return {"待录制", "下一步", {"[空格] 接合并开始录制    [E] 仅接合遥操"},
      "[H] 回位并张爪    [S] 设置初始位姿    [D] 脱开    [Esc] 退出"};
  }

  /**
   * @brief 在日志下方刷新数采状态及当前有效的按键，退出时清除面板。
   * @param text 需要保留的事件日志，空字符串表示仅刷新面板。
   */
  void print(const std::string & text)
  {
    if (!show_prompt_ || quitting_ || !terminal_.interactive()) {
      terminal_.print(text);
      return;
    }
    const auto time_ns = now().nanoseconds();  // 用同一 ROS 时刻判断各设备反馈是否有效。
    const auto header = status_header(time_ns);  // 设备信息沿用预览的时效判断。
    // 遥操节点的常规操作提示已由引导框提供，其他诊断原样保留。
    auto detail = status_ && fresh(status_rx_) ? status_->detail : "等待遥操状态";
    if (detail == "已就绪，按 E 接合") {
      detail = "已就绪，等待接合";
    } else if (detail == "遥操已接合") {
      detail = "已接合";
    }
    // 本轮刷新只使用同一份设备快照。
    const RecordPanel panel{header, terminal_guide(), saved_episodes_, episode_, wrist_fresh(time_ns),
      std::move(detail), recording_active()};
    terminal_.print(text, &panel);
    next_panel_ = Steady::now() + 100ms;
  }

  /** @brief 集中显示录制目标、模式和操作按键。 */
  void print_banner(const Options & options)
  {
    // 会话标题同时显示续录和预览开关。
    const std::string title = std::string("  HandUMI  数据采集    ") +
      (options.resume ? "续录" : "新建") + (options.preview ? " · Rerun ON" : " · Rerun OFF");
    print(terminal_.interactive() ? "\033[1;36m" + title + "\033[0m" : title);
    print("  " + options.repo_id + "  ·  " + options.task);
    print("  " + options.output_dir);
    print("  MJPEG AVI + Parquet → LeRobot");
    show_prompt_ = true;
    if (!terminal_.interactive()) {
      print(kRecordKeys);
    }
    print("【初始化】正在准备数据集");
  }

  /** @brief 判断反馈是否在允许的时间内到达过。 */
  bool fresh(Steady::time_point received) const
  {
    return received != Steady::time_point{} && Steady::now() - received <= source_timeout_;
  }

  /** @brief 确认接合状态与最近命令属于同一次接合。 */
  bool engaged() const
  {
    return operator_enabled_ && status_ && status_->enabled && fresh(status_rx_) &&
           fresh(command_rx_) && latest_command_id_ == status_->engagement_id;
  }

  /** @brief 判断当前是否处于采集图像并写入帧队列的阶段。 */
  bool recording_active() const
  {
    return phase_ == Phase::Capturing || phase_ == Phase::ReturningToSave;
  }

  /** @brief 同时确认本回合所需的图像、关节和夹爪均有鲜活输入。 */
  bool sources_ready() const
  {
    return engaged() && wrist_fresh(now().nanoseconds()) && fresh(joint_rx_) && fresh(gripper_rx_);
  }

  /** @brief 确认回位保存期间同一接合状态及图像、关节、夹爪反馈均鲜活。 */
  bool return_save_sources_ready() const
  {
    return status_ && fresh(status_rx_) && status_->engagement_id == active_engagement_ &&
           wrist_fresh(now().nanoseconds()) && fresh(joint_rx_) && fresh(gripper_rx_);
  }

  /** @brief 消费控制状态并因脱开或接合编号变更取消正在采样的回合。 */
  void receive_status(Status::ConstSharedPtr status)
  {
    const auto previous = status_;  // 用于识别从已接合变为脱开的边沿。
    const auto stamp = stamp_ns(status->header.stamp);  // 防止过旧的 DDS 状态恢复使能。
    if (stamp <= 0) {
      return;
    }
    // 晚到的旧状态也可能证明回合录制期间已经失效，因此先判断回合再刷新状态缓存。
    if (phase_ == Phase::Capturing && stamp >= capture_start_stamp_ &&
      (!status->enabled || status->engagement_id != active_engagement_))
    {
      cancel("遥操已脱开：" + status->detail);
    } else if (phase_ == Phase::ReturningToSave && stamp >= capture_start_stamp_ &&
      (status->engagement_id != active_engagement_ ||
      (return_save_start_stamp_ && stamp <= *return_save_start_stamp_ && !status->enabled)))
    {
      cancel("回位保存前遥操已脱开或切换接合：" + status->detail);
    } else if (phase_ == Phase::Saving && !finish_sent_ && save_cutoff_->invalidated_by(
        stamp, status->enabled, status->engagement_id == active_engagement_))
    {
      cancel("发出保存请求前遥操已脱开：" + status->detail);
    }
    if (previous && stamp < stamp_ns(previous->header.stamp)) {
      return;
    }
    status_ = std::move(status);
    status_rx_ = Steady::now();
    if (auto_home_ == AutoHome::Saving &&
      (!status_->enabled || status_->engagement_id != active_engagement_))
    {
      auto_home_ = AutoHome::Off;  // 写盘期间异常脱开或切换接合，禁止恢复后补发。
    }
    if (previous && previous->enabled && !status_->enabled) {
      operator_enabled_ = false;
      print("【遥操】已脱开：" + status_->detail);
    }
  }

  /** @brief 在空闲时匹配腕相机发布端的可靠性，避免大 JPEG 分片丢失后无法重传。 */
  void connect_camera(Steady::time_point time)
  {
    if (time < next_camera_check_ || (phase_ != Phase::Waiting && phase_ != Phase::Idle)) {
      return;
    }
    next_camera_check_ = time + 250ms;
    if (image_sub_ && image_sub_->get_publisher_count() > 0) {
      return;
    }
    constexpr auto topic = "/usb_camera/wrist/image_raw/compressed";  // 腕部相机原生 JPEG 话题。
    const auto publishers = get_publishers_info_by_topic(topic);  // 允许先启动录制端。
    if (publishers.empty()) {
      return;
    }
    const auto reliable = std::any_of(publishers.begin(), publishers.end(), [](const auto & endpoint) {
      return endpoint.qos_profile().reliability() == rclcpp::ReliabilityPolicy::Reliable;
    });  // 优先可靠传输，兼容仅提供 best effort 的相机。
    if (image_sub_ && image_sub_->get_actual_qos().reliability() ==
      (reliable ? rclcpp::ReliabilityPolicy::Reliable : rclcpp::ReliabilityPolicy::BestEffort))
    {
      return;
    }
    auto qos = rclcpp::QoS(20);  // 与默认腕相机发布队列等深。
    if (!reliable) {
      qos.best_effort();
    }
    image_sub_ = create_subscription<Image>(
      topic, qos, [this](Image::ConstSharedPtr image) {queue_image(wrist_, std::move(image));});
  }

  /** @brief 判断当前回合是否仍能接收已在采集期间入队的帧。 */
  bool episode_open() const
  {
    return recording_active() || (phase_ == Phase::Saving && !finish_sent_);
  }

  /** @brief 判断本路是否还有属于当前回合、等待同戳状态的 JPEG。 */
  bool pending_timing(const CameraTiming & camera) const
  {
    return episode_open() && std::any_of(camera.images.begin(), camera.images.end(),
      [this](const PendingImage & frame) {return frame.episode == episode_;});
  }

  /** @brief 清空本路未确认帧及可用标志，只取消实际使用该路的回合。 */
  void timing_fault(CameraTiming & camera, const std::string & reason)
  {
    const bool pending = pending_timing(camera);  // 清队列前保留保存窗口内的故障归属。
    camera.stamps.clear();
    camera.images.clear();
    camera.last_status = 0;
    camera.source = Timing::SOURCE_UNKNOWN;
    camera.problem = reason;
    camera.preview.reset();
    const bool wrist = &camera == &wrist_;  // 腕相机是所有回合必需的主采样源。
    if (wrist) {
      image_rx_ = {};
    } else {
      workspace_rx_ = {};
    }
    if (pending || (recording_active() && (wrist || record_workspace_))) {
      cancel((wrist ? "腕部相机" : "固定相机") + reason);
    }
  }

  /** @brief 独立监听每台设备的取戳位置和时间错误，无效状态无需等待 JPEG。 */
  void subscribe_timing(CameraTiming & camera, const std::string & topic)
  {
    camera.subscription = create_subscription<Timing>(topic, rclcpp::QoS(20).reliable(),
      [this, &camera](const Timing & status) {
        const auto stamp = stamp_ns(status.stamp);  // 与本路图像头完全相同的 ROS 纳秒时间。
        if (!status.valid || stamp <= camera.last_status || status.stamp.nanosec >= 1'000'000'000 ||
          (status.source != Timing::SOURCE_EOF && status.source != Timing::SOURCE_SOE))
        {
          timing_fault(camera, "取戳无效或未递增 " + status.reason);
          return;
        }
        if (camera.source != Timing::SOURCE_UNKNOWN && camera.source != status.source) {
          timing_fault(camera, "取戳来源发生变化");
        }
        camera.last_status = stamp;
        camera.source = status.source;
        if (camera.stamps.size() == 20) {
          camera.stamps.pop_front();
        }
        camera.stamps.push_back(stamp);
        match_timing(camera);
      });
  }

  /** @brief 保留 JPEG 实际接收时刻，允许状态与图像以任一顺序交付。 */
  void queue_image(CameraTiming & camera, Image::ConstSharedPtr image)
  {
    const auto stamp = stamp_ns(image->header.stamp);  // 图像携带的采集时间，单位 ns。
    if (stamp <= 0 || image->header.stamp.nanosec >= 1'000'000'000) {
      timing_fault(camera, "图像时间戳无效");
      return;
    }
    if (camera.images.size() == 20) {
      timing_fault(camera, "缺少匹配的 timestamp_status，请升级 usb_camera");
    }
    // 以 JPEG 到达时的阶段划定边界，不让两个话题的交付顺序改变回合归属。
    const bool capture = recording_active() && stamp >= capture_start_stamp_ &&
      (&camera == &wrist_ || record_workspace_);  // 固定视角在开录时锁定。
    camera.images.push_back({std::move(image), stamp, Steady::now(), capture ? episode_ : 0});
    match_timing(camera);
  }

  /** @brief 仅在同一路内精确关联。允许有状态无图像，禁止用相邻帧的状态代替。 */
  void match_timing(CameraTiming & camera)
  {
    while (!camera.images.empty() && !camera.stamps.empty()) {
      const auto stamp = camera.images.front().stamp;  // 两个话题各自按帧序交付。
      if (camera.stamps.front() < stamp) {
        camera.stamps.pop_front();
        continue;
      }
      if (camera.stamps.front() > stamp) {
        // 初次订阅时可能先收到状态队列之前的旧图像。
        if (episode_open() && camera.images.front().episode == episode_) {
          timing_fault(camera, "图像缺少匹配的时间状态");
          return;
        }
        camera.images.pop_front();
        continue;
      }
      auto frame = std::move(camera.images.front());  // 不复制压缩数据。
      camera.images.pop_front();
      camera.stamps.pop_front();
      camera.problem.clear();
      if (&camera == &wrist_) {
        receive_image(std::move(frame));
      } else {
        receive_workspace(frame);
      }
    }
  }

  /** @brief 有图无状态时明确提示驱动升级，避免把旧版接收时间当作采集时间。 */
  std::string timing_problem(const CameraTiming & camera) const
  {
    if (!camera.problem.empty()) {
      return camera.problem;
    }
    if (!camera.images.empty() && camera.subscription->get_publisher_count() == 0) {
      return "缺少 timestamp_status，请升级 usb_camera";
    }
    return {};
  }

  /**
   * @brief 判断固定视角的接收时间和 ROS 帧时间是否都在超时阈值内。
   * @param time_ns 当前 ROS 时间，单位 ns。
   * @return 设备已配置且最近收到有效图像时为真。
   */
  bool workspace_fresh(Timestamp time_ns) const
  {
    return workspace_sub_ && fresh(workspace_rx_) &&
           std::abs(time_ns - workspace_stamp_) <= source_timeout_.count();
  }

  /**
   * @brief 按独立时间轴转发固定相机原始帧，回合内断流、坏帧或背压会取消整个回合。
   * @param frame 已匹配取戳状态的固定相机帧，保留原始接收时刻。
   */
  void receive_workspace(const PendingImage & frame)
  {
    const auto & bytes = frame.image->data;  // 与写盘队列共享原始 JPEG。
    const bool active = episode_open() && frame.episode == episode_;  // 包括保存前收到的末帧。
    constexpr std::array<uint8_t, 2> end{0xff, 0xd9};  // 部分设备在结束标记后附带填充。
    if (frame.stamp <= 0 || bytes.size() < 4 || bytes.size() > WorkerBridge::kMaxJpegBytes ||
      bytes[0] != 0xff || bytes[1] != 0xd8 ||
      std::find_end(bytes.begin(), bytes.end(), end.begin(), end.end()) == bytes.end())
    {
      workspace_rx_ = {};
      if (active) {
        cancel("固定相机的 JPEG 图像或时间戳无效");
      }
      return;
    }
    if (active && (frame.stamp <= workspace_stamp_ || frame.stamp - workspace_stamp_ > source_timeout_.count() ||
      !fresh(workspace_rx_)))
    {
      cancel("固定相机时间戳未递增或画面超时");
    }
    workspace_rx_ = frame.arrival;
    workspace_stamp_ = frame.stamp;
    if (preview_) {
      workspace_.preview = WorkerBridge::Jpeg(frame.image, &bytes);
    }
    if (!active || !episode_open()) {
      return;
    }
    auto header = message("workspace_frame", episode_);  // 不附加腕相机采样点或机器人反馈。
    header["stamp_ns"] = Json::Int64(frame.stamp);
    if (!bridge_.enqueue(std::move(header), WorkerBridge::Jpeg(frame.image, &bytes))) {
      cancel("固定相机写入队列已满");
    }
  }

  /**
   * @brief 更新腕部预览和保存进度，采样期间将有效帧移入同步队列。
   * @param frame 已匹配取戳状态的腕部相机帧，保留原始接收时刻。
   */
  void receive_image(PendingImage frame)
  {
    const bool active = episode_open() && frame.episode == episode_;  // 晚到状态不改变图像归属。
    const auto & bytes = frame.image->data;  // 从 ROS 消息借用压缩字节以规避额外拷贝。
    if (frame.stamp <= 0 || bytes.size() < 2 || bytes.size() > WorkerBridge::kMaxJpegBytes ||
      bytes[0] != 0xff || bytes[1] != 0xd8)
    {
      if (active) {
        cancel("腕部相机的 JPEG 图像或时间戳无效");
      }
      return;
    }
    image_rx_ = frame.arrival;
    image_stamp_ = frame.stamp;
    if (preview_) {
      wrist_.preview = WorkerBridge::Jpeg(frame.image, &bytes);
    }
    if (phase_ == Phase::Saving && !active && !after_save_stamp_) {
      after_save_stamp_ = frame.stamp;
    }
    if (!active) {
      return;
    }
    if (pending_images_.size() == 12) {
      cancel("腕部相机同步队列已满");
      return;
    }
    pending_images_.push_back(std::move(frame));
  }

  /** @brief 按采样点时间匹配反馈和已发命令，无法对齐或写入时取消回合。 */
  bool send_frame(const PendingImage & frame)
  {
    const auto * joints = joints_.nearest(frame.stamp, sync_skew_.count());
    const auto * gripper = grippers_.nearest(frame.stamp, sync_skew_.count());
    const auto * command = commands_.at_or_before(
      frame.stamp, sync_skew_.count(), [this](const Command::ConstSharedPtr & value) {
        return value->engagement_id == active_engagement_;
      });
    const bool return_frame =
      return_save_start_stamp_ && frame.stamp >= *return_save_start_stamp_;  // 按 H 后不再复用脱开前的末条遥操指令。
    if (!joints || !gripper || (!command && !return_frame)) {
      cancel("腕部图像、机器人反馈和遥操指令未能对齐");
      return false;
    }
    auto header = message("frame", episode_);  // 数据向量是当前采样点，Python 负责下一拍偏移。
    header["stamp_ns"] = Json::Int64(frame.stamp);
    // 补图时保留被复用的原始帧时间，离线可区分实拍与补图。
    header["image_stamp_ns"] = Json::Int64(stamp_ns(frame.image->header.stamp));
    header["state"] = vector_json(joints->value, gripper->value);
    // 回位由驱动内部规划，空值表示本拍没有可用于训练的遥操指令。
    header["command"] = return_frame ? Json::Value(Json::nullValue) :
      vector_json(command->value->joint_position_rad, command->value->gripper_opening);
    const auto * actual = actual_tcp_.nearest(frame.stamp, sync_skew_.count());  // 最近的实测反馈。
    // 目标与命令由遥操端同一拍发布，禁止借用相邻指令的目标或回位前的目标。
    const auto * target = return_frame ? nullptr : target_tcp_.nearest(command->stamp, 0);
    header["actual_tcp"] = actual ? pose_json(*actual->value) : Json::Value(Json::nullValue);
    header["target_tcp"] = target ? pose_json(*target->value) : Json::Value(Json::nullValue);
    if (!bridge_.enqueue(std::move(header), WorkerBridge::Jpeg(frame.image, &frame.image->data))) {
      cancel("写盘队列已满");
      return false;
    }
    return true;
  }

  /** @brief 对齐当前待处理的帧，将带同拍命令的数据送给 Python。 */
  void send_ready_frames()
  {
    while (!pending_images_.empty() &&
      (pending_images_.size() > 1 || phase_ == Phase::Saving) &&
      Steady::now() - pending_images_.front().arrival >= sync_skew_)
    {
      const auto frame = std::move(pending_images_.front());  // FIFO 保持相机原始帧序。
      pending_images_.pop_front();
      std::optional<Timestamp> next;  // 下一张图仅用于判断节拍，不提前使用其观测和指令。
      if (!pending_images_.empty()) {
        next = pending_images_.front().stamp;
      } else {
        next = after_save_stamp_;  // 只参考封口后的第一张，避免等待对齐时跨过多帧。
      }
      if (const auto fault = camera_clock_.accept(frame.stamp, max_camera_gap_.count(), next)) {
        cancel(*fault);
        return;
      }
      if (const auto fill = camera_clock_.fill_stamp()) {
        // 只复用像素，真实反馈和因果命令均按缺口中点重新匹配。
        if (!send_frame({previous_image_, *fill, frame.arrival})) {
          return;
        }
        print("【录制】腕部相机疑似漏一帧，间隔 " +
          std::to_string((frame.stamp - stamp_ns(previous_image_->header.stamp)) / 1'000'000) +
          " ms，已复用上一张图并重新对齐反馈，继续录制");
      }
      if (!send_frame(frame)) {
        return;
      }
      previous_image_ = frame.image;
    }
    if (phase_ == Phase::Saving && !finish_sent_ && pending_images_.empty() &&
      save_cutoff_->grace_elapsed(Steady::now()))
    {
      if (pending_timing(wrist_) || pending_timing(workspace_)) {
        cancel("保存超时，图像缺少匹配的时间状态");
        return;
      }
      if (!bridge_.enqueue(message("finish", episode_))) {
        throw std::runtime_error("保存前写入进程已断开");
      }
      finish_sent_ = true;
    }
  }

  /** @brief E 和空格共用接合请求，先建立心跳，禁止与脱开或其他请求交错。 */
  bool request_enable()
  {
    if (phase_ != Phase::Idle || request_ || enable_request_ || !status_ ||
      status_->enabled || !fresh(status_rx_))
    {
      print("【遥操】请等待录制就绪、遥操状态更新并确认已脱开");
      return false;
    }
    operator_enabled_ = true;
    enable_request_ = true;
    next_heartbeat_ = Steady::now();
    request_after_ = next_heartbeat_ + 50ms;
    return true;
  }

  /** @brief 空格只登记一次开始意图，接合应答和同一接合的反馈齐备后才创建回合。 */
  void request_start()
  {
    if (!operator_enabled_ && !request_enable()) {
      return;
    }
    start_deadline_ = Steady::now() + 2s;
    if (!sources_ready() || request_ || enable_request_) {
      print("【录制】等待遥操接合及采集反馈，按 D 或 Esc 取消并脱开");
    }
  }

  /** @brief 等待接合成功和采集输入就绪，超时脱开，失败后禁止延迟开录。 */
  void pump_start(Steady::time_point time)
  {
    if (!start_deadline_) {
      return;
    }
    if (!operator_enabled_) {
      start_deadline_.reset();
      print("【录制】遥操未接合，未开始录制");
      return;
    }
    if (time >= *start_deadline_) {
      const auto problem = timing_problem(wrist_);  // 旧版驱动只有 JPEG 话题。
      if (!problem.empty()) {
        print("【录制】腕部相机" + problem);
      }
      print("【录制】等待采集反馈超时，未开始录制，正在脱开遥操");
      disable();
      return;
    }
    if (request_ || enable_request_ || !sources_ready()) {
      return;
    }
    start_deadline_.reset();
    ++episode_;
    active_engagement_ = status_->engagement_id;
    capture_start_stamp_ = now().nanoseconds();
    camera_clock_ = FrameClock{};
    previous_image_.reset();
    after_save_stamp_.reset();
    record_workspace_ = workspace_fresh(capture_start_stamp_);
    if (record_workspace_ && workspace_.source != wrist_.source) {
      record_workspace_ = false;
      print("【录制】两路相机取戳时刻不一致（SOE/EOF），仅录腕相机");
    } else if (workspace_sub_ && !record_workspace_) {
      const auto problem = timing_problem(workspace_);  // 不延长开录等待。
      if (!problem.empty()) {
        print("【录制】固定相机" + problem);
      }
    }
    auto start = message("start", episode_);  // 写盘端需区分未选用与选用后未收到任何图像。
    start["workspace"] = record_workspace_;
    if (!bridge_.enqueue(std::move(start))) {
      throw std::runtime_error("开始录制前写入进程已断开");
    }
    finish_sent_ = false;
    save_cutoff_.reset();
    return_save_start_stamp_.reset();
    phase_ = Phase::Capturing;
    print("【录制】回合 " + std::to_string(episode_) + " 已开始" +
      (record_workspace_ ? "，腕相机和固定相机双路录制" :
      (workspace_sub_ ? "，固定相机不可用，仅录腕相机" : "，仅录腕相机")));
  }

  /** @brief 丢弃尚未封口的回合，并在子进程确认前拒绝开始新回合。 */
  void cancel(const std::string & reason)
  {
    if (!episode_open()) {
      return;
    }
    if (phase_ == Phase::ReturningToSave) {
      pose_queued_ = false;
      if (pose_request_ && !pose_stopping_) {
        request_stop();
      }
    }
    pending_images_.clear();
    bridge_.discard_frames(episode_);
    auto_home_ = AutoHome::Off;
    return_save_start_stamp_.reset();
    phase_ = Phase::Cancelling;
    if (!bridge_.enqueue(message("cancel", episode_))) {
      throw std::runtime_error("取消回合时写入进程已断开");
    }
    if (!reason.empty()) {
      print("【取消】正在取消回合 " + std::to_string(episode_) + "：" + reason);
    }
  }

  /**
   * @brief 判断最近一张有效末端 JPEG 的接收时间和帧时间是否均未超时。
   * @param time_ns 当前 ROS 时间，单位 ns。
   */
  bool wrist_fresh(Timestamp time_ns) const
  {
    return fresh(image_rx_) && std::abs(time_ns - image_stamp_) <= source_timeout_.count();
  }

  /**
   * @brief 为终端和 Rerun 生成同一套采集状态，不依赖预览图像是否投递。
   * @param time_ns 用于判断数据时效和计算回合时长的 ROS 时间，单位 ns。
   * @return 含录制进度、遥操诊断和有效设备反馈的预览消息头。
   */
  Json::Value status_header(Timestamp time_ns) const
  {
    const auto * phase = phase_ == Phase::Waiting ? "初始化中" : "待录制";  // 当前录制阶段。
    if (phase_ == Phase::ReturningToSave) {
      phase = auto_home_ == AutoHome::WaitingForStop ? "等待停止后回位录制" : "回位录制中";
    } else if (auto_home_ == AutoHome::WaitingForStop) {
      phase = "等待停止后回位";
    } else if (start_deadline_) {
      phase = "等待接合及采集反馈";
    } else if (save_pending_) {
      phase = "设置待确认，请按回车";
    } else if (phase_ == Phase::Capturing) {
      phase = "录制中";
    } else if (phase_ == Phase::Saving) {
      phase = "保存中";
    } else if (phase_ == Phase::Cancelling) {
      phase = "取消中";
    }
    auto header = message("preview");  // 仅用于显示，不包含训练数据。
    header["status"] = std::string(phase) + " · " +
      (status_ && fresh(status_rx_) ? status_->detail : "等待遥操状态");
    header["workspace_configured"] = workspace_sub_ != nullptr;
    header["workspace_recording"] = recording_active() && record_workspace_;
    if (workspace_stamp_ > 0) {
      header["workspace_ok"] = workspace_fresh(time_ns);
    }
    if (umi_camera_rx_ != Steady::time_point{}) {
      header["umi_camera_ok"] = fresh(umi_camera_rx_) &&
        std::abs(time_ns - umi_camera_stamp_) <= source_timeout_.count();
    }
    const std::array<const char *, 4> keys{"umi_tcp", "target_tcp", "actual_tcp", "tracker"};  // 对应预览话题。
    if (battery_ && fresh(battery_rx_) && battery_->present && valid_opening(battery_->percentage) &&
      std::abs(time_ns - stamp_ns(battery_->header.stamp)) <= source_timeout_.count())
    {
      header["battery_percent"] = static_cast<int>(std::lround(battery_->percentage * 100));
      header["charging"] = battery_->power_supply_status == Battery::POWER_SUPPLY_STATUS_CHARGING;
    }
    header["gripper_ok"] = fresh(gripper_rx_);
    if (recording_active() || phase_ == Phase::Saving) {
      const auto end = save_cutoff_ ? save_cutoff_->save_requested : time_ns;  // 截止保存时的回合时长。
      header["elapsed_s"] = std::max(0.0, (end - capture_start_stamp_) * 1e-9);
    }
    for (std::size_t index = 0; index < keys.size(); ++index) {
      if (poses_[index] && fresh(pose_rx_[index]) &&
        std::abs(time_ns - stamp_ns(poses_[index]->header.stamp)) <= source_timeout_.count() &&
        (index != 1 || (status_ && status_->enabled && fresh(status_rx_))))
      {
        auto pose = pose_json(*poses_[index]);  // 忽略非有限预览值。
        if (!pose.isNull()) {
          header[keys[index]] = std::move(pose);
        }
      }
    }
    return header;
  }

  /** @brief 每 100 ms 独立取样两路最新有效图像，超时只清空对应视角，TCP 继续更新。 */
  void send_preview()
  {
    // 写盘进程完成初始化后才接收消息，避免它启动时集中处理旧预览帧。
    if (!preview_ || quit_sent_ || phase_ == Phase::Waiting) {
      return;
    }
    const auto time = Steady::now();  // 判断本轮是否到达预览发送时间。
    if (time < next_preview_) {
      return;
    }
    const auto time_ns = now().nanoseconds();  // 预览数据源使用同一台机器的 ROS 时钟。
    if (!wrist_fresh(time_ns)) {
      wrist_.preview.reset();
    }
    if (!workspace_fresh(time_ns)) {
      workspace_.preview.reset();
    }
    // 仅共享图像缓冲区，背压时跳过预览，不改变两路原始帧的入队节拍。
    bridge_.enqueue(status_header(time_ns), wrist_.preview, workspace_.preview);
    next_preview_ = Steady::now() + 100ms;
  }

  /** @brief 处理 Python 回复，区分启动、回合错误和连接退出。 */
  void receive_reply(const Json::Value & reply)
  {
    const auto kind = reply["kind"].asString();  // 工作进程回复类别。
    if (kind == "ready") {
      saved_episodes_ = reply.get("saved_episodes", 0).asUInt64();
      phase_ = Phase::Idle;
      print("【就绪】已保存 " + std::to_string(saved_episodes_) + " 个回合");
      return;
    }
    if (kind == "bye") {
      quit_ack_ = true;
      return;
    }
    if (kind == "error" && reply["episode"].isNull()) {
      throw std::runtime_error(reply.get("detail", "数据集写入进程出错").asString());
    }
    if (!reply["episode"].isUInt64() || reply["episode"].asUInt64() != episode_) {
      return;
    }
    if (kind == "saved") {
      if (phase_ != Phase::Saving || !finish_sent_) {
        return;  // 忽略重复或未封口的成功消息，不再次触发运动。
      }
      saved_episodes_ = reply["saved_episodes"].asUInt64();
      print("【保存】回合 " + std::to_string(episode_) + " 已保存，累计 " +
        std::to_string(saved_episodes_) + " 个回合");
      return_save_start_stamp_.reset();
      phase_ = Phase::Idle;
      if (auto_home_ == AutoHome::Saving && !quitting_) {
        detach_and_home(active_engagement_, false);
      }
    } else if (kind == "cancelled") {
      if (phase_ != Phase::Cancelling) {
        return;
      }
      print("【取消】回合 " + std::to_string(episode_) + " 已取消");
      phase_ = Phase::Idle;
    } else if (kind == "error") {
      if (phase_ == Phase::ReturningToSave) {
        // 与同步失败共用中止流程，即使写盘端已关闭回合，也会应答取消消息。
        cancel("写盘失败：" + reply.get("detail", "数据集写入出错").asString());
        return;
      }
      auto_home_ = AutoHome::Off;
      return_save_start_stamp_.reset();
      pending_images_.clear();
      bridge_.discard_frames(episode_);
      print("【错误】回合 " + std::to_string(episode_) + " 处理失败：" +
        reply.get("detail", "数据集写入出错").asString());
      if (phase_ != Phase::Cancelling) {
        phase_ = Phase::Idle;
      }
    }
  }

  /** @brief 停止维持运动心跳并排队请求脱开，保留在途回位请求以接收最终应答。 */
  void request_stop()
  {
    if (auto_home_ != AutoHome::Off) {
      print("【自动回位】已取消自动回位");
      auto_home_ = AutoHome::Off;
    }
    start_deadline_.reset();
    save_pending_ = false;
    pose_queued_ = false;
    if (pose_request_ && returning_) {
      pose_stopping_ = true;
      print("【回位】已请求停止，请确认机械臂已静止");
    }
    operator_enabled_ = false;
    enable_request_ = false;
    request_after_ = Steady::now();
  }

  /** @brief 操作员脱开或反馈超时时停止运动，同时丢弃在录回合。 */
  void disable()
  {
    request_stop();
    if (phase_ == Phase::Capturing) {
      cancel("操作员已请求脱开遥操");
    } else if (phase_ == Phase::ReturningToSave) {
      cancel("操作员已取消回位保存");
    }
  }

  /** @brief 串行提交 ROS 使能服务并周期发送操作终端心跳。 */
  void pump_enable(Steady::time_point time)
  {
    const bool pose_active = pose_queued_ || (pose_request_ && !pose_stopping_);  // 等待保存确认时不发送心跳。
    if ((operator_enabled_ || pose_active) && time >= next_heartbeat_) {
      heartbeat_pub_->publish(std_msgs::msg::Empty{});
      next_heartbeat_ = time + 100ms;
    }
    if (request_) {
      if (request_->wait_for(0ms) == std::future_status::ready) {
        const auto response = request_->get();  // SetBool 返回启用或脱开结果。
        request_.reset();
        if (enable_inflight_ && operator_enabled_) {
          if (response->success) {
            print(start_deadline_ ? "【遥操】已接合，等待采集反馈" :
              "【遥操】已接合，按空格开始录制");
          } else {
            operator_enabled_ = false;
            print("【遥操】接合失败：" + response->message);
          }
        } else if (!enable_inflight_) {
          if (!response->success) {
            auto_home_ = AutoHome::Off;
            if (phase_ == Phase::ReturningToSave) {
              cancel("脱开失败：" + response->message);
            }
          }
          print(response->success ? "【遥操】已确认脱开" :
            "【遥操】脱开失败：" + response->message);
        }
      } else if (time >= request_deadline_) {
        enable_client_->remove_pending_request(*request_);
        request_.reset();
        if (enable_inflight_) {
          operator_enabled_ = false;
        }
        auto_home_ = AutoHome::Off;
        if (!enable_inflight_ && phase_ == Phase::ReturningToSave) {
          cancel("脱开请求超时");
        }
        print(enable_inflight_ ? "【遥操】接合请求超时" : "【遥操】脱开请求超时");
      }
    }
    if (!request_ && enable_request_ && time >= request_after_) {
      if (!enable_client_->service_is_ready()) {
        if (*enable_request_) {
          print("【遥操】接合服务不可用，请确认遥操节点已启动");
          operator_enabled_ = false;
        } else {
          auto_home_ = AutoHome::Off;
          if (phase_ == Phase::ReturningToSave) {
            cancel("脱开服务不可用，已取消回位保存");
          }
          print("【遥操】脱开服务不可用，已停止发送操作终端心跳");
        }
        enable_request_.reset();
        return;
      }
      auto request = std::make_shared<std_srvs::srv::SetBool::Request>();  // 操作员独立选择启用或脱开。
      request->data = *enable_request_;
      enable_inflight_ = request->data;
      enable_request_.reset();
      request_deadline_ = time + 1s;
      request_.emplace(enable_client_->async_send_request(request));
    }
  }

  /** @brief 录制中按 H 发起脱开、回位并张爪，保持录制直到回位成功后再保存。 */
  void begin_return_to_save()
  {
    if (phase_ != Phase::Capturing || !sources_ready() || request_ || enable_request_) {
      print("【回位保存】请等待遥操接合且采集反馈就绪");
      return;
    }
    return_save_start_stamp_ = now().nanoseconds();
    phase_ = Phase::ReturningToSave;
    operator_enabled_ = false;
    enable_request_ = false;
    request_after_ = Steady::now();
    home_engagement_ = active_engagement_;
    open_gripper_ = true;
    auto_home_ = AutoHome::WaitingForStop;
    stop_deadline_ = Steady::now() + 2s;
    print("【回位保存】正在脱开遥操并准备返回初始位姿，录制继续，按 D 或 Esc 取消并停止");
  }

  /**
   * @brief H 和保存成功共用脱开流程，采集中的回合由 disable 取消。
   * @param engagement 本次回位所对应的接合编号。
   * @param open_gripper 仅手动 H 请求同时全开夹爪。
   */
  void detach_and_home(std::uint64_t engagement, bool open_gripper)
  {
    const bool can_return = engaged() && status_->engagement_id == engagement &&
      fresh(joint_rx_) && !request_ && !enable_request_;  // 异常脱开不触发运动。
    auto_home_ = AutoHome::Off;
    disable();
    if (!can_return) {
      print("【自动回位】反馈或接合状态异常，已跳过回位");
      return;
    }
    home_engagement_ = engagement;
    open_gripper_ = open_gripper;
    auto_home_ = AutoHome::WaitingForStop;
    stop_deadline_ = Steady::now() + 2s;
    print("【自动回位】正在脱开遥操并等待停止确认，按 D 或 Esc 取消");
  }

  /** @brief 等待回合结束、脱开服务成功及同一接合的二次停止确认，超时不重试。 */
  void pump_auto_home(Steady::time_point time)
  {
    if (auto_home_ != AutoHome::WaitingForStop) {
      return;
    }
    if (time >= stop_deadline_ || !fresh(status_rx_) || !fresh(joint_rx_) ||
      !status_ || status_->engagement_id != home_engagement_)
    {
      auto_home_ = AutoHome::Off;
      if (phase_ == Phase::ReturningToSave) {
        cancel("未确认本回合已安全停止，无法回位保存");
      } else {
        print("【自动回位】未确认本回合已安全停止，已跳过回位，请检查反馈及停止状态");
      }
      return;
    }
    if ((phase_ == Phase::Idle || phase_ == Phase::ReturningToSave) &&
      !request_ && !enable_request_ &&
      !status_->enabled && status_->operator_stop_confirmed)
    {
      queue_pose(true, open_gripper_);
      if (!pose_queued_ && phase_ == Phase::ReturningToSave) {
        cancel("回位前状态检查未通过，已取消回位保存");
        return;
      }
      auto_home_ = pose_queued_ ? AutoHome::Queued : AutoHome::Off;
    }
  }

  /** @brief 选择、确认及实际提交时均校验终端状态和反馈新鲜度。 */
  bool pose_ready(bool allow_return_save = false)
  {
    const bool phase_ok = phase_ == Phase::Idle ||
      (allow_return_save && phase_ == Phase::ReturningToSave);
    if (!phase_ok || operator_enabled_ || request_ || enable_request_ ||
      !status_ || status_->enabled || !fresh(status_rx_) || !fresh(joint_rx_) ||
      std::abs(now().nanoseconds() - stamp_ns(status_->header.stamp)) > source_timeout_.count())
    {
      print("【初始位姿】请等待录制空闲、遥操脱开且关节反馈就绪");
      return false;
    }
    return true;
  }

  /** @brief 等待明确的回车确认，超时只取消本次选择，不调用驱动。 */
  void expire_save_confirmation()
  {
    save_pending_ = false;
    print("【初始位姿】未在 15 秒内按回车，未发送请求。请重新按 S，再按回车确认");
  }

  /** @brief 仅为写入控制器初始位姿开启 15 秒回车确认窗口。 */
  void request_save_confirmation()
  {
    if (!pose_ready()) {
      return;
    }
    save_pending_ = true;
    remaining_seconds_ = 15;
    confirm_until_ = Steady::now() + std::chrono::seconds(remaining_seconds_);
    print("【设置】将当前关节角写为控制器初始位姿，确认机械臂静止后按回车，Esc 取消");
  }

  /**
   * @brief 校验状态后先发送心跳，再异步提交初始位姿操作。
   * @param returning 为真时直接回位，为假时要求仍在有效的保存确认窗口内。
   * @param open_gripper 回位时是否同时全开夹爪。
   */
  void queue_pose(bool returning, bool open_gripper = false)
  {
    if (!returning && (!save_pending_ || Steady::now() >= confirm_until_)) {
      expire_save_confirmation();
      return;
    }
    save_pending_ = false;
    if (!pose_ready(returning)) {
      return;
    }
    returning_ = returning;
    open_gripper_ = returning && open_gripper;
    pose_stopping_ = false;
    pose_queued_ = true;
    next_heartbeat_ = Steady::now();
    pose_after_ = next_heartbeat_ + 60ms;  // 避免服务请求先于首个心跳到达遥操节点。
    if (phase_ == Phase::ReturningToSave) {
      print("【回位保存】正在检查反馈和服务，按 D 或 Esc 停止");
    } else {
      print(returning_ ? "【回位】正在检查反馈和服务，按 D 停止" : "【设置】已确认，正在检查反馈和服务");
    }
  }

  /** @brief 提交与超时清理使用同一客户端，区分手动张爪和保存后的普通回位。 */
  const PoseClient::SharedPtr & pose_client() const
  {
    if (!returning_) {
      return save_client_;
    }
    return open_gripper_ ? open_home_client_ : home_client_;
  }

  /** @brief 在预留心跳传递时间后提交一次操作，停止、退出和过期时不补发。 */
  void submit_pose()
  {
    pose_queued_ = false;
    if (auto_home_ == AutoHome::Queued) {
      auto_home_ = AutoHome::Off;
      if (!status_ || status_->engagement_id != home_engagement_ ||
        !status_->operator_stop_confirmed)
      {
        if (phase_ == Phase::ReturningToSave) {
          cancel("停止状态已改变，已跳过回位保存");
        } else {
          print("【自动回位】停止状态已改变，已跳过回位");
        }
        return;
      }
    }
    if (Steady::now() - pose_after_ > 200ms) {
      if (phase_ == Phase::ReturningToSave) {
        cancel("终端调度延迟，未能发起回位保存");
      } else {
        print("【初始位姿】终端调度延迟，未发送请求，请重新确认");
      }
      return;
    }
    if (!pose_ready(returning_)) {
      if (phase_ == Phase::ReturningToSave) {
        cancel("回位前状态未就绪，已取消回位保存");
      }
      return;
    }
    const auto &client = pose_client();  // 遥操节点统一管理运动互斥。
    if (!client->service_is_ready()) {
      if (phase_ == Phase::ReturningToSave) {
        cancel("回位服务不可用，已取消回位保存");
      } else {
        print("【初始位姿】服务不可用，请确认已重新启动 launch");
      }
      return;
    }
    pose_deadline_ = Steady::now() + (returning_ ? 130s : 10s);
    pose_request_.emplace(client->async_send_request(std::make_shared<Trigger::Request>()));
    if (phase_ == Phase::ReturningToSave) {
      print("【回位保存】正在返回初始位姿并张开夹爪至 1.0，到位后自动保存，按 D 或 Esc 取消并停止");
    } else if (open_gripper_) {
      print("【回位】正在返回初始位姿并张开夹爪至 1.0，按 D 停止机械臂");
    } else {
      print(returning_ ? "【回位】正在返回初始位姿，按 D 停止" : "【设置】正在保存初始位姿");
    }
  }

  /** @brief 处理确认超时和代理应答，操作中断时停止维持回位心跳。 */
  void pump_pose(Steady::time_point time)
  {
    if (save_pending_) {
      const auto seconds = std::chrono::ceil<std::chrono::seconds>(confirm_until_ - time).count();
      if (time >= confirm_until_) {
        expire_save_confirmation();
      } else if (seconds < remaining_seconds_) {
        remaining_seconds_ = seconds;
        print("");
      }
    }
    if (phase_ == Phase::ReturningToSave && !return_save_sources_ready()) {
      cancel("回位保存期间机器人、状态或腕部相机数据超时");
    }
    if (pose_queued_ && time >= pose_after_) {
      submit_pose();
    }
    if (!pose_request_) {
      return;
    }
    if (pose_request_->wait_for(0ms) == std::future_status::ready) {
      const auto reply = pose_request_->get();  // 到达目标或写入控制器后才显示成功。
      pose_request_.reset();
      if (!reply->success) {
        if (phase_ == Phase::ReturningToSave) {
          cancel("回位失败：" + reply->message);
        } else {
          print("【初始位姿】" + reply->message);
        }
      } else if (pose_stopping_) {
        if (phase_ == Phase::ReturningToSave) {
          cancel("回位已停止，未保存回合");
        }
      } else if (phase_ == Phase::ReturningToSave) {
        save_cutoff_ = SaveCutoff{
          capture_start_stamp_, now().nanoseconds(), Steady::now() + sync_skew_,
          return_save_start_stamp_};
        phase_ = Phase::Saving;
        auto_home_ = AutoHome::Off;
        print("【回位保存】已返回初始位姿，正在保存回合 " + std::to_string(episode_));
      } else {
        print(returning_ ? "【回位】已返回初始位姿" : "【设置】已保存初始位姿");
      }
    } else if (time >= pose_deadline_) {
      pose_client()->remove_pending_request(*pose_request_);
      pose_request_.reset();
      print("【初始位姿】服务超时，结果未知，请核实控制器状态");
      disable();
    } else if (returning_ && !pose_stopping_ && (!fresh(status_rx_) || !fresh(joint_rx_))) {
      disable();
    }
  }

  /** @brief 处理录制和位姿按键，等待期间禁止重复提交或交叉触发。 */
  void on_key(char key)
  {
    if (save_pending_) {
      if (key == '\r' || key == '\n') {
        queue_pose(false);
        return;
      }
      save_pending_ = false;  // 等待保存时其他按键只取消，避免误触回位。
      if (key != 3 && key != 'd' && key != 'D') {
        print("【初始位姿】已取消，未发送请求");
        return;
      }
    }
    if (key == 3) {
      begin_exit();
    } else if (key == 'd' || key == 'D') {
      disable();
    } else if (auto_home_ == AutoHome::WaitingForStop ||
      (key == 27 && auto_home_ == AutoHome::Saving))
    {
      if (key == 27) {
        disable();
      } else {
        print("【自动回位】正在等待停止确认，按 D 或 Esc 取消");
      }
    } else if (pose_queued_ || pose_request_) {
      if (key == 27 && pose_queued_) {
        pose_queued_ = false;
        auto_home_ = AutoHome::Off;
        if (phase_ == Phase::ReturningToSave) {
          cancel("操作员已取消回位保存");
        } else {
          print("【初始位姿】已取消，未发送请求");
        }
      } else if (key == 27 && returning_) {
        disable();
      } else {
        print("【初始位姿】操作尚未结束，请等待");
      }
    } else if (key == 'h' || key == 'H') {
      if (phase_ == Phase::Capturing) {
        begin_return_to_save();
      } else if (phase_ == Phase::Idle && operator_enabled_) {
        detach_and_home(status_ ? status_->engagement_id : 0, true);
      } else {
        queue_pose(true, true);
      }
    } else if (start_deadline_) {
      if (key == 27) {
        disable();
        print("【录制】已取消开始录制，正在脱开遥操");
      }
    } else if (key == 's' || key == 'S') {
      request_save_confirmation();
    } else if (key == 'e' || key == 'E') {
      if (!operator_enabled_) {
        request_enable();
      }
    } else if (key == ' ') {
      if (phase_ == Phase::Idle) {
        request_start();
      } else if (phase_ == Phase::Capturing && sources_ready()) {
        save_cutoff_ = SaveCutoff{capture_start_stamp_, now().nanoseconds(), Steady::now() + sync_skew_};
        phase_ = Phase::Saving;
        auto_home_ = AutoHome::Saving;
        print("【保存】正在保存回合 " + std::to_string(episode_) +
          "，成功后将自动脱开并回位，按 D 或 Esc 取消回位");
      }
    } else if (key == 27) {
      if (phase_ == Phase::Capturing) {
        cancel("操作员已按 Esc");
      } else if (phase_ == Phase::Idle || phase_ == Phase::Waiting) {
        begin_exit();
      }
    }
  }

  /** @brief 发起有序退出，允许已经要求保存的回合完成。 */
  void begin_exit()
  {
    quitting_ = true;
    print("【退出】正在结束录制会话");
    disable();
  }

  /** @brief ROS 计时器上的非阻塞轮询和录制状态转换。 */
  void tick()
  {
    const auto time = Steady::now();  // 本轮检查的单调时间。
    try {
      // 先检查断流，避免同一拍的保存按键或回位完成掩盖故障。
      if (recording_active() && record_workspace_ && !workspace_fresh(now().nanoseconds())) {
        cancel("固定相机画面超时");
      }
      if (!quitting_) {
        if (exit_signal) {
          begin_exit();
        } else {
          for (const char key : keyboard_.read_keys()) {
            on_key(key);
            if (quitting_) {
              break;
            }
          }
        }
      }
      connect_camera(time);
      pump_auto_home(time);
      pump_pose(time);
      pump_enable(time);
      pump_start(time);
      for (const auto & reply : bridge_.pump()) {
        receive_reply(reply);
      }
      if (bridge_.closed() && !quit_ack_) {
        throw std::runtime_error("数据集写入进程已断开");
      }
      if (phase_ == Phase::Waiting && time >= startup_deadline_ && !quitting_) {
        throw std::runtime_error("数据集写入进程初始化超过 60 秒");
      }
      if (phase_ == Phase::Capturing && !sources_ready()) {
        cancel("机器人、遥操或腕部相机数据超时");
      }
      if (operator_enabled_ && status_ && status_->enabled && !fresh(status_rx_)) {
        disable();
      }
      send_ready_frames();
      send_preview();
      if (terminal_.interactive() && !quitting_ && time >= next_panel_) {
        print("");
      }
      if (quitting_ && phase_ != Phase::Saving && !quit_sent_) {
        bridge_.enqueue(message("quit"));
        quit_sent_ = true;
        quit_deadline_ = time + 10s;
      }
      if (quit_sent_ && (quit_ack_ || time >= quit_deadline_) && !request_ && !enable_request_) {
        if (!quit_ack_) {
          print("【错误】数据集写入进程未确认退出");
          exit_code_ = 1;
        } else {
          print("【退出】录制会话结束，累计已保存 " + std::to_string(saved_episodes_) + " 个回合");
        }
        rclcpp::shutdown();
      }
    } catch (const std::exception & error) {
      // IPC 失效时首先停掉心跳，即便服务不可达也由遥操侧看门狗触发脱开。
      operator_enabled_ = false;
      quitting_ = true;
      exit_code_ = 1;
      print(std::string("【错误】录制终端异常：") + error.what());
      if (enable_client_->service_is_ready()) {
        auto request = std::make_shared<std_srvs::srv::SetBool::Request>();
        request->data = false;
        enable_client_->async_send_request(request);
      }
      rclcpp::shutdown();
    }
  }

  bool show_prompt_{false};  ///< 启动横幅结束后始终显示按键提示。
  RecordTerminal terminal_;  ///< 日志和交互式状态面板共用的输出端。
  Steady::time_point next_panel_{};  ///< 下次检查终端状态的单调时刻。
  std::optional<Steady::time_point> start_deadline_;  ///< 空格请求开始录制后的反馈等待期限。
  AutoHome auto_home_{AutoHome::Off};  ///< H 或保存后自动回位的进度。
  std::uint64_t home_engagement_{0};  ///< 必须确认已停止的接合编号，空闲回位时也适用。
  Steady::time_point stop_deadline_{};  ///< 等待本次二次停止确认的截止时刻。
  bool save_pending_{false};  ///< 只有覆盖初始位姿时才等待回车确认。
  int remaining_seconds_{0};  ///< 已显示的确认倒计时，单位秒。
  bool pose_queued_{false};  ///< 回位或已确认的保存请求正在等待首个心跳送达。
  Steady::time_point pose_after_{};  ///< 预留心跳传递时间后允许提交请求的最早时刻。
  Steady::time_point confirm_until_{};  ///< 确认键的最晚有效时刻。
  Steady::time_point pose_deadline_{};  ///< 初始位姿代理应答期限。
  bool returning_{false};  ///< 在途请求是回位还是写入初始位姿。
  bool pose_stopping_{false};  ///< 已请求停止回位，不再发送心跳。
  bool open_gripper_{false};  ///< 仅手动 H 请求回位并全开。
  PoseClient::SharedPtr open_home_client_;  ///< 手动回位并全开夹爪服务。
  PoseClient::SharedPtr home_client_, save_client_;  ///< 回位及设置初始位姿服务。
  std::optional<PoseClient::FutureAndRequestId> pose_request_;  ///< 等待初始位姿操作结果。
  Keyboard keyboard_;  ///< 交互终端原始输入和退出恢复。
  const bool preview_;  ///< 是否向 Rerun 发送预览。
  const std::chrono::nanoseconds sync_skew_;  ///< 允许的最大观察偏差、命令年龄和对齐等待时间。
  const std::chrono::nanoseconds max_camera_gap_;  ///< 相邻相机帧允许的最大时间间隔。
  const std::chrono::nanoseconds source_timeout_;  ///< ROS 输入的本机接收超时。
  WorkerBridge bridge_;  ///< 同步参数校验通过后启动的非阻塞 Python 子进程桥。
  Timeline<Pose::ConstSharedPtr> actual_tcp_;  ///< 基座系实测 TCP，按反馈发布时间索引。
  Timeline<Pose::ConstSharedPtr> target_tcp_;  ///< 基座系目标 TCP，按指令发布时间索引。
  Timeline<Arm> joints_;  ///< 实测关节时间线。
  uint64_t gripper_epoch_{0};  ///< 当前右夹爪反馈代次，零表示尚无有效反馈。
  Timeline<float> grippers_;  ///< 按接收时间记录的 Dex1-1 实测开度。
  Timeline<Command::ConstSharedPtr> commands_;  ///< 带接合编号的已发目标。
  std::deque<PendingImage> pending_images_;  ///< 同步等待窗口内的待处理图像。
  FrameClock camera_clock_;  ///< 当前回合使用的 30 FPS 时间轴检查。
  std::optional<Timestamp> after_save_stamp_;  ///< 保存后首张图的时间戳（ns），只用于判断节拍。
  Image::ConstSharedPtr previous_image_;  ///< 同一回合上一次已对齐的真实图像，仅供孤立缺帧复用。
  Status::ConstSharedPtr status_;  ///< 最新遥操状态。
  rclcpp::Subscription<Header>::SharedPtr umi_camera_sub_;  ///< 手持相机帧时间订阅。
  Timestamp umi_camera_stamp_{0};  ///< 手持相机最近解码帧的 ROS 采集时间，单位 ns。
  Steady::time_point umi_camera_rx_{};  ///< 最近一次收到手持相机帧时间的本机单调时刻。
  rclcpp::Subscription<Battery>::SharedPtr battery_sub_;  ///< Tracker 电量订阅。
  Battery::ConstSharedPtr battery_;  ///< 最近一次有效电量上报。
  Steady::time_point battery_rx_{};  ///< 电量消息接收时间。
  std::array<Pose::ConstSharedPtr, 4> poses_;  ///< 手持 TCP、目标 TCP、实测 TCP、Tracker。
  std::array<Steady::time_point, 4> pose_rx_{};  ///< 对应四路预览位姿的本机接收时间。
  CameraTiming wrist_;  ///< 腕相机图像和取戳状态的关联队列。
  CameraTiming workspace_;  ///< 固定相机独立关联，不等待腕相机。
  bool record_workspace_{false};  ///< 本回合开录时锁定的固定相机参与标志。
  Timestamp workspace_stamp_{0};  ///< 最近有效固定相机帧的 ROS 时间，单位 ns。
  Steady::time_point workspace_rx_{};  ///< 最近有效固定相机帧的本机接收时间。
  rclcpp::Subscription<Image>::SharedPtr workspace_sub_;  ///< 固定视角原始 JPEG 订阅。
  Timestamp image_stamp_{0};  ///< 最近一张有效腕相机图像的 ROS 帧时间，单位 ns。
  Steady::time_point image_rx_{};  ///< 最新有效图像接收时间。
  Steady::time_point next_camera_check_{};  ///< 下一次检查腕相机发布端的单调时刻。
  Steady::time_point joint_rx_{};  ///< 最新有效机械臂反馈接收时间。
  Steady::time_point gripper_rx_{};  ///< 最新有效 Dex1-1 反馈接收时间。
  Steady::time_point command_rx_{};  ///< 最新有效目标消息的本机接收时间。
  Steady::time_point status_rx_{};  ///< 最新遥操状态接收时间。
  Steady::time_point next_preview_{};  ///< 本机下一次可尝试投递预览的单调时刻。
  Steady::time_point next_heartbeat_{};  ///< 本机下一次操作员心跳发送时间。
  Steady::time_point request_after_{};  ///< 服务请求的最早发送时间。
  Steady::time_point request_deadline_{};  ///< 在途服务调用截止时间。
  const Steady::time_point startup_deadline_{Steady::now() + 60s};  ///< 等待 Python 完成初始化的截止时刻。
  Steady::time_point quit_deadline_{};  ///< Python 有序退出允许等待的截止时间。
  std::uint64_t active_engagement_{0};  ///< 录制回合关联的接合编号。
  std::uint64_t latest_command_id_{0};  ///< 最近收到的目标对应的接合编号。
  std::uint64_t episode_{0};  ///< 进程内的回合请求编号，不作为数据集回合索引。
  std::uint64_t saved_episodes_{0};  ///< Python 确认成功保存的回合数。
  Timestamp capture_start_stamp_{0};  ///< 接合和反馈就绪后实际开始采集的 ROS 时间。
  Phase phase_{Phase::Waiting};  ///< 当前录制状态。
  bool finish_sent_{false};  ///< 已把封口命令交给数据集子进程。
  std::optional<SaveCutoff> save_cutoff_;  ///< 当前保存请求的 ROS 时间和晚到状态等待窗口。
  std::optional<Timestamp> return_save_start_stamp_;  ///< 录制中按 H 发起回位保存的 ROS 时间，单位 ns。
  bool operator_enabled_{false};  ///< 操作者明确请求了遥操，继续发送心跳。
  bool enable_inflight_{false};  ///< 当前在途请求的目标接合状态。
  bool quitting_{false};  ///< 操作者已退出，等待取消或封口。
  bool quit_sent_{false};  ///< 已要求工作进程退出。
  bool quit_ack_{false};  ///< 工作进程确认退出。
  int exit_code_{0};  ///< 记录工作进程的退出状态。
  std::optional<bool> enable_request_;  ///< 等待提交给遥操节点的 SetBool 值。
  std::optional<EnableClient::FutureAndRequestId> request_;  ///< 正在处理的服务请求。
  rclcpp::Subscription<Image>::SharedPtr image_sub_;  ///< 机器人腕部相机。
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;  ///< 机械臂反馈。
  rclcpp::Subscription<Opening>::SharedPtr gripper_sub_;  ///< 夹爪反馈。
  rclcpp::Subscription<Command>::SharedPtr command_sub_;  ///< 已发布的遥操关节及夹爪目标。
  rclcpp::Subscription<Status>::SharedPtr status_sub_;  ///< 遥操接合及错误状态。
  std::array<rclcpp::Subscription<Pose>::SharedPtr, 4> pose_subs_;  ///< 四路 Rerun 位姿。
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr heartbeat_pub_;  ///< 操作者在场心跳。
  EnableClient::SharedPtr enable_client_;  ///< 接合及脱开服务。
  rclcpp::TimerBase::SharedPtr timer_;  ///< 非阻塞 IPC、键盘和看门狗轮询。
};
}  // namespace umi_record

/** @brief 运行 ROS 录制节点并在退出时恢复终端。 */
int main(int argc, char ** argv)
{
  try {
    const auto arguments = rclcpp::remove_ros_arguments(argc, argv);  // 用户 CLI，不包含 ROS 参数。
    if (std::find(arguments.begin(), arguments.end(), "--help") != arguments.end() ||
      std::find(arguments.begin(), arguments.end(), "-h") != arguments.end())
    {
      std::cout <<
        "HandUMI 录制终端\n\n"
        "用法\n"
        "  ros2 run umi_record record [选项]\n\n"
        "可选参数\n"
        "  --cameras-config 路径 指定组合启动的相机清单，默认使用已安装的 usb_cameras.yaml\n"
        "  --record-config 路径  录制参数 YAML，默认使用已安装的 config/record.yaml\n"
        "  --output-dir 路径     默认 outputs/umi_teleop_record_YYYYMMDDHHMMSS（本地时间）\n"
        "  --repo-id OWNER/NAME  新建默认 crystal/umi，续录默认沿用原标识\n"
        "  --task 任务           新建默认 \"pick and place\"，续录默认沿用原任务\n"
        "  --handumi-python 路径 指定写入进程的 Python 解释器\n"
        "  --resume             续录已有 ROS 原始目录，需指定 --output-dir\n"
        "  --no-preview         关闭 Rerun 预览，保留交互终端数采状态\n"
        "  --ros-args ...       设置 ROS 参数\n"
        "  -h, --help           显示帮助\n";
      return 0;
    }
    std::setlocale(LC_CTYPE, "C.UTF-8");  // 按 UTF-8 计算终端列宽，不改变数值格式。
    const auto options = umi_record::parse_options(arguments);  // 录制和写盘进程配置。
    rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    struct sigaction handler{};  // SIGINT/SIGTERM 通知节点有序退出。
    handler.sa_handler = umi_record::on_signal;
    sigemptyset(&handler.sa_mask);
    sigaction(SIGINT, &handler, nullptr);
    sigaction(SIGTERM, &handler, nullptr);
    handler.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &handler, nullptr);
    auto node = std::make_shared<umi_record::RecordNode>(options);  // 进入 ROS 单线程执行器。
    rclcpp::spin(node);
    return node->exit_code();
  } catch (const std::exception & error) {
    std::cerr << "【错误】录制终端启动失败：" << error.what() << '\n';
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
    return 1;
  }
}
