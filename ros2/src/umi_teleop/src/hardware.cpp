/**
 * @file hardware.cpp
 * @brief 读取外参与限位、连接本机硬件库并管理手持夹爪子进程。
 */
#include "hardware.hpp"

#include <handumi_survive.h>
#include <rm_service.h>
#include <urdf/model.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <spawn.h>
#include <stdexcept>
#include <system_error>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <utility>
#include <vector>

extern char **environ;

namespace umi_teleop
{
namespace
{
constexpr double kDegreesPerRad = 180.0 / 3.14159265358979323846;  ///< 弧度转换为 SDK 所需的度。
constexpr int kGripperPipeFd = 3;  ///< Python 子进程继承的私有管道描述符。

/** @brief 校验旋转矩阵是有限的右手正交矩阵。 */
void check_rotation(const Eigen::Matrix3d &rotation, const std::string &field)
{
  const Eigen::Matrix3d gram = rotation.transpose() * rotation;  // 检查列向量是否正交归一。
  if (!rotation.allFinite() || (gram - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-5 ||
    std::abs(rotation.determinant() - 1.0) > 1e-5)
  {
    throw std::runtime_error(field + " 需要右手正交旋转矩阵");
  }
}

/** @brief 读取以米计的四阶齐次矩阵并校验刚体变换。 */
Eigen::Isometry3d rigid_transform(const YAML::Node &value, const std::string &field)
{
  if (!value.IsSequence() || value.size() != 4) {
    throw std::runtime_error(field + " 需要 4×4 齐次矩阵");
  }
  Eigen::Matrix4d matrix;  // 按 YAML 行列顺序读取的齐次矩阵，平移以米计。
  for (std::size_t row = 0; row < 4; ++row) {
    if (!value[row].IsSequence() || value[row].size() != 4) {
      throw std::runtime_error(field + " 需要 4×4 齐次矩阵");
    }
    for (std::size_t col = 0; col < 4; ++col) {
      matrix(row, col) = value[row][col].as<double>();
    }
  }
  if (!matrix.allFinite() ||
    (matrix.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).cwiseAbs().maxCoeff() > 1e-7)
  {
    throw std::runtime_error(field + " 不是有限的刚体变换");
  }
  check_rotation(matrix.topLeftCorner<3, 3>(), field);
  // 齐次矩阵可能因 YAML 精度稍有舍入，后续仍需严格的 SO(3) 逆变换。
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.linear() = Eigen::Quaterniond(matrix.topLeftCorner<3, 3>()).normalized().toRotationMatrix();
  transform.translation() = matrix.topRightCorner<3, 1>();
  return transform;
}

/** @brief 将有限位置及近似单位四元数转换为刚体变换。 */
Eigen::Isometry3d quaternion_pose(
  const Eigen::Vector3d &position, const Eigen::Quaterniond &rotation,
  const std::string &field)
{
  if (!position.allFinite() || !rotation.coeffs().allFinite() ||
    std::abs(rotation.norm() - 1.0) > 1e-3)
  {
    throw std::runtime_error(field + " 的位置或四元数无效");
  }
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();  // 输入的米制位置和右手旋转。
  pose.translation() = position;
  pose.linear() = rotation.normalized().toRotationMatrix();
  return pose;
}

/** @brief 读取经现场核验的 RM75B 工作站桌面方向标定。 */
Eigen::Matrix3d calibrated_rotation(const YAML::Node &value)
{
  if (value["schema_version"].as<int>() != 1 ||
    value["kind"].as<std::string>() != "handumi_robot_table_calibration" ||
    value["robot"].as<std::string>() != "rm75b" ||
    value["scope"].as<std::string>() != "physical" || !value["verified"].as<bool>())
  {
    throw std::runtime_error("机器人桌面标定须为已验证的 RM75B physical 标定");
  }
  const auto frame = value["calibration"]["robot_from_table"];  // 桌面系到机器人底座。
  const auto position = frame["position"].as<std::vector<double>>();  // 标定原点，单位米。
  const auto q = frame["quaternion"].as<std::vector<double>>();  // XYZW 方向。
  if (position.size() != 3 || q.size() != 4) {
    throw std::runtime_error("robot_from_table 需要三维位置和 XYZW 四元数");
  }
  return quaternion_pose(
    Eigen::Vector3d(position.data()), Eigen::Quaterniond(q[3], q[0], q[1], q[2]),
    "robot_from_table").linear();
}

/** @brief 读取实测工具偏移，兼容现有 T_end_tcp 与带版本的标定文件。 */
Eigen::Isometry3d calibrated_tool(const YAML::Node &value)
{
  if (value.IsMap() && value.size() == 1 && value["T_end_tcp"]) {
    return rigid_transform(value["T_end_tcp"], "T_end_tcp");
  }
  if (value["schema_version"].as<int>() != 1 ||
    value["kind"].as<std::string>() != "handumi_robot_tcp_calibration" ||
    value["robot"].as<std::string>() != "rm75b" || !value["verified"].as<bool>())
  {
    throw std::runtime_error("机器人标定须为已验证的 RM75B 工具 TCP 标定");
  }
  const auto arm = value["calibration"]["arms"]["right"];  // 单臂 RM75B 的工具记录。
  if (arm["ee_link"].as<std::string>() != "Link7") {
    throw std::runtime_error("RM75B 的工具外参必须相对于 Link7 法兰");
  }
  return rigid_transform(arm["ee_to_tcp"], "ee_to_tcp");
}

/** @brief 非零 POSIX 状态转为包含系统错误信息的异常。 */
void check_posix(int code, const char *operation)
{
  if (code != 0) {
    throw std::system_error(code, std::generic_category(), operation);
  }
}

/** @brief 将弧度关节目标转换为 SDK 的单精度角度。 */
void to_sdk_degrees(const Joints &joint_rad, float *result)
{
  std::transform(joint_rad.begin(), joint_rad.end(), result, [](double angle) {
    return static_cast<float>(angle * kDegreesPerRad);
  });
}

/** @brief 在有限时间内非阻塞回收子进程，已退出时返回 true。 */
bool wait_until_exited(pid_t child, std::chrono::milliseconds timeout)
{
  const auto deadline = std::chrono::steady_clock::now() + timeout;  // 回收子进程的截止时刻。
  while (std::chrono::steady_clock::now() < deadline) {
    const auto status = ::waitpid(child, nullptr, WNOHANG);  // 非阻塞查询子进程状态。
    if (status == child || (status < 0 && errno == ECHILD)) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}
}  // namespace

/** @brief 只加载机器人 TCP，不依赖桌面或手持端标定。 */
Eigen::Isometry3d load_robot_tcp(const std::string &path)
{
  return calibrated_tool(YAML::LoadFile(path));
}

Geometry load_geometry(
  const std::string &umi_calibration, const std::string &robot_table_calibration,
  const std::string &robot_tcp_calibration)
{
  return {
    rigid_transform(YAML::LoadFile(umi_calibration)["tracker_tcp"], "tracker_tcp"),
    calibrated_rotation(YAML::LoadFile(robot_table_calibration)),
    load_robot_tcp(robot_tcp_calibration)
  };
}

void load_joint_limits(const std::string &urdf_path, double max_joint_speed_rad_s, MotionLimits &limits)
{
  urdf::Model model;  // RM75B 的关节名称、类型和限制。
  if (!model.initFile(urdf_path)) {
    throw std::runtime_error("无法读取 RM75B URDF");
  }
  for (size_t index = 0; index < limits.lower_rad.size(); ++index) {
    const auto name = "joint" + std::to_string(index + 1);  // RM 驱动与 URDF 共用的七轴顺序。
    const auto joint = model.getJoint(name);
    if (!joint || joint->type != urdf::Joint::REVOLUTE || !joint->limits ||
      !std::isfinite(joint->limits->lower) || !std::isfinite(joint->limits->upper) ||
      !std::isfinite(joint->limits->velocity) || joint->limits->lower >= joint->limits->upper ||
      joint->limits->velocity <= 0)
    {
      throw std::runtime_error("URDF 缺少 " + name + " 的有效旋转关节限制");
    }
    limits.lower_rad[index] = joint->limits->lower;
    limits.upper_rad[index] = joint->limits->upper;
    limits.velocity_rad_s[index] = std::min(joint->limits->velocity, max_joint_speed_rad_s);
  }
}

Rm75Kinematics::Rm75Kinematics()
{
  rm_algo_init_sys_data(RM_MODEL_RM_75_E, RM_MODEL_RM_B_E);
  rm_algo_set_redundant_parameter_traversal_mode(false);
}

Eigen::Isometry3d Rm75Kinematics::forward(const Joints &joint_rad) const
{
  float sdk_angles[ARM_DOF]{};  // SDK 所用的关节角度，单位度。
  to_sdk_degrees(joint_rad, sdk_angles);
  const auto flange = rm_algo_forward_kinematics(nullptr, sdk_angles);  // 米及 WXYZ 四元数。
  return quaternion_pose(
    {flange.position.x, flange.position.y, flange.position.z},
    Eigen::Quaterniond(
      flange.quaternion.w, flange.quaternion.x, flange.quaternion.y, flange.quaternion.z),
    "RM75B 正解");
}

std::optional<Joints> Rm75Kinematics::inverse(
  const Eigen::Isometry3d &base_from_flange, const Joints &seed_rad) const
{
  rm_inverse_kinematics_params_t params{};  // 角度采用度，目标姿态用米和 WXYZ 四元数。
  to_sdk_degrees(seed_rad, params.q_in);
  const Eigen::Vector3d position = base_from_flange.translation();
  const Eigen::Quaterniond rotation(base_from_flange.linear());
  if (!position.allFinite() || !rotation.coeffs().allFinite()) {
    return std::nullopt;
  }
  params.q_pose.position = {
    static_cast<float>(position.x()), static_cast<float>(position.y()),
    static_cast<float>(position.z())};
  params.q_pose.quaternion = {
    static_cast<float>(rotation.w()), static_cast<float>(rotation.x()),
    static_cast<float>(rotation.y()), static_cast<float>(rotation.z())};
  params.flag = 0;
  float solved[ARM_DOF]{};  // SDK 返回的七轴绝对关节角度，单位度。
  if (rm_algo_inverse_kinematics(nullptr, params, solved) != 0) {
    return std::nullopt;
  }
  Joints result{};  // 控制逻辑使用的七轴弧度。
  std::transform(solved, solved + result.size(), result.begin(), [](float degrees) {
    return degrees / kDegreesPerRad;
  });
  return result;
}

int64_t monotonic_ns()
{
  timespec stamp{};  // Linux 单调时钟，AV/Tracker 使用同一时基。
  if (clock_gettime(CLOCK_MONOTONIC, &stamp) != 0) {
    throw std::system_error(errno, std::generic_category(), "clock_gettime");
  }
  return stamp.tv_sec * 1'000'000'000LL + stamp.tv_nsec;
}

ViveTracker::ViveTracker(std::string frame, std::string config, std::string serial)
: thread_(&ViveTracker::run, this, std::move(frame), std::move(config), std::move(serial))
{
}

ViveTracker::~ViveTracker()
{
  stop_.store(true);
  thread_.join();
}

std::optional<TrackerPose> ViveTracker::latest() const
{
  const std::lock_guard<std::mutex> guard(mutex_);  // 最短持锁期内复制 Tracker 样本。
  return latest_;
}

std::string ViveTracker::error() const
{
  const std::lock_guard<std::mutex> guard(mutex_);  // 与写入错误的轮询线程同步。
  return error_;
}

void ViveTracker::run(const std::string &frame, const std::string &config, const std::string &serial)
{
  char error[512]{};  // 追踪 C ABI 填写的错误说明。
  try {
    using TrackerHandle = std::unique_ptr<HandumiSurviveHandle, decltype(&handumi_survive_close)>;
    TrackerHandle tracker(handumi_survive_open_with_frame(
      serial.empty() ? nullptr : serial.c_str(), config.empty() ? nullptr : config.c_str(),
      frame.c_str(), 1, 0, error, sizeof(error)), handumi_survive_close);
    if (!tracker) {
      throw std::runtime_error(error);
    }
    uint64_t sequence = 0;  // 最近一次追踪定位序号，避免重复复制。
    while (!stop_.load()) {
      HandumiSurviveSample sample{};  // 原生返回的最新桌面定位。
      if (handumi_survive_step(tracker.get(), &sample, error, sizeof(error)) != 0) {
        throw std::runtime_error(error);
      }
      if (!sample.connected || !sample.pose_valid || sample.pose_monotonic_ns <= 0) {
        const std::lock_guard<std::mutex> guard(mutex_);  // 立即使失效样本对控制线程可见。
        latest_.reset();
        sequence = 0;
      } else if (sample.pose_sequence != sequence) {
        sequence = sample.pose_sequence;
        const double *q = sample.quat_wxyz;  // C ABI 四元数按 WXYZ 排列。
        std::optional<TrackerPose> pose;  // 单个异常定位只让本次样本失效。
        try {
          pose = TrackerPose{
            quaternion_pose(Eigen::Vector3d(sample.pos),
              Eigen::Quaterniond(q[0], q[1], q[2], q[3]), "Vive Tracker 位姿"),
            sample.pose_monotonic_ns, sample.pose_sequence, sample.device_time_s,
            sample.battery_valid ? sample.battery_percent : -1,
            sample.battery_charging != 0};
        } catch (const std::runtime_error &) {
          // 追踪线程继续轮询，后续有效样本可以恢复定位。
        }
        const std::lock_guard<std::mutex> guard(mutex_);  // 仅在替换样本时持锁。
        latest_ = std::move(pose);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  } catch (const std::exception &failure) {
    const std::lock_guard<std::mutex> guard(mutex_);  // 同步追踪失败和错误详情。
    latest_.reset();
    error_ = *failure.what() ? failure.what() : "libsurvive 追踪终止";
  }
}

GripperWorker::GripperWorker(
  const std::string &python, const std::string &script, const std::string &calibration)
{
  int pipe_fds[2];  // 私有非阻塞管道，单向传输开度样本。
  if (::pipe2(pipe_fds, O_CLOEXEC | O_NONBLOCK) < 0) {
    check_posix(errno, "创建手持夹爪管道");
  }
  posix_spawn_file_actions_t actions;  // 子进程只继承管道的固定写端。
  const int init = posix_spawn_file_actions_init(&actions);
  if (init != 0) {
    ::close(pipe_fds[0]);
    ::close(pipe_fds[1]);
    check_posix(init, "初始化手持夹爪进程文件描述符");
  }
  try {
    check_posix(posix_spawn_file_actions_addclose(&actions, pipe_fds[0]), "设置子进程关闭读取端");
    check_posix(posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], kGripperPipeFd),
      "设置手持夹爪进程写入端");
    std::string fd = std::to_string(kGripperPipeFd);  // Python 脚本接收的管道描述符。
    char *argv[] = {
      const_cast<char *>(python.c_str()), const_cast<char *>(script.c_str()),
      const_cast<char *>(calibration.c_str()), fd.data(), nullptr};
    check_posix(posix_spawn(&pid_, python.c_str(), &actions, nullptr, argv, environ),
      "启动手持夹爪 Python 进程");
  } catch (...) {
    posix_spawn_file_actions_destroy(&actions);
    ::close(pipe_fds[0]);
    ::close(pipe_fds[1]);
    throw;
  }
  posix_spawn_file_actions_destroy(&actions);
  ::close(pipe_fds[1]);
  read_fd_ = pipe_fds[0];
}

GripperWorker::~GripperWorker()
{
  if (read_fd_ >= 0) {
    ::close(read_fd_);
  }
  if (pid_ > 0) {
    if (!wait_until_exited(pid_, std::chrono::milliseconds(100))) {
      ::kill(pid_, SIGTERM);
      if (!wait_until_exited(pid_, std::chrono::milliseconds(500))) {
        ::kill(pid_, SIGKILL);
        while (::waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {
        }
      }
    }
  }
}

std::optional<GripperFrame> GripperWorker::latest()
{
  static_assert(sizeof(GripperFrame) == 16);
  if (exited_) {
    return std::nullopt;
  }
  std::optional<GripperFrame> newest;  // 本轮取出的最新记号估计。
  // 写端每次原子写入 16 字节。限制每周期的读取量，避免干扰运动节拍。
  for (size_t index = 0; index < 64; ++index) {
    GripperFrame sample{};  // Python 的原生字节序 int64_t + double 记录。
    const auto count = ::read(read_fd_, &sample, sizeof(sample));
    if (count == static_cast<ssize_t>(sizeof(sample))) {
      newest = sample;
      continue;
    }
    if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
      break;
    }
    // 管道对端关闭或出现非瞬时读错误，标记子进程已退出并尝试非阻塞回收。
    exited_ = true;
    if (pid_ > 0 && ::waitpid(pid_, nullptr, WNOHANG) == pid_) {
      pid_ = -1;
    }
    break;
  }
  return newest;
}
}  // namespace umi_teleop
