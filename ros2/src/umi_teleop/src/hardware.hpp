/**
 * @file hardware.hpp
 * @brief 生效标定、RM75B 运动学、Vive Tracker 和 UMI 开度采集接口。
 */
#pragma once

#include "motion.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <sys/types.h>

namespace umi_teleop
{
/** @brief 机器人、手持 TCP 和工具外参。 */
struct Geometry
{
  Eigen::Isometry3d tracker_from_tcp;  ///< UMI TCP 到 Tracker 的刚体变换。
  Eigen::Matrix3d base_rotation_table;  ///< 桌面方向到机器人底座方向的旋转。
  Eigen::Isometry3d flange_from_tcp;  ///< Dex1-1 TCP 到 Link7 法兰的刚体变换。
};

/**
 * @brief 读取并校验 RM75B 右臂工具标定，供遥操和离线正解共用。
 * @param path 工具标定 YAML 路径。
 * @return Link7 法兰系下的 TCP 变换，平移单位为米。
 */
Eigen::Isometry3d load_robot_tcp(const std::string &path);

/** @brief 读取米制 UMI 与机器人标定，拒绝不一致的机器人、坐标系和刚体变换。 */
Geometry load_geometry(
  const std::string &umi_calibration, const std::string &robot_table_calibration,
  const std::string &robot_tcp_calibration);

/** @brief 从 RM75B 的 URDF 读取七轴的限制，并与应用速度上限取交集。 */
void load_joint_limits(const std::string &urdf_path, double max_joint_speed_rad_s, MotionLimits &limits);

/** @brief 用睿尔曼 SDK 执行离线 RM75B 运动学，无需连接控制器。 */
class Rm75Kinematics final : public Kinematics
{
public:
  /** @brief 初始化当前进程唯一的 RM75B 离线求解器并锁定单步分支。 */
  Rm75Kinematics();

  /** @brief 计算法兰位姿，入参为弧度，返回位置用米。 */
  Eigen::Isometry3d forward(const Joints &joint_rad) const override;

  /** @brief 使用上一组关节弧度当作种子逆解，失败时返回空值。 */
  std::optional<Joints> inverse(
    const Eigen::Isometry3d &base_from_flange, const Joints &seed_rad) const override;
};

/** @brief 读取 Linux CLOCK_MONOTONIC 时间，单位纳秒，与 V4L2 和 libsurvive 一致。 */
int64_t monotonic_ns();

/** @brief 专用线程最近收到的有效桌面系 Tracker 位姿。 */
struct TrackerPose
{
  Eigen::Isometry3d table_from_tracker;  ///< Tracker 到桌面系的位姿，平移单位米。
  int64_t stamp_ns;  ///< 位姿回调单调时间戳，单位纳秒。
  uint64_t sequence;  ///< 原生定位回调序号。
  double device_time_s;  ///< 本次回调的设备采样时间，单位 s。
  int battery_percent{-1};  ///< 尚未收到有效上报时为 -1，正常为 0 至 100。
  bool charging{false};  ///< 有效电量对应的充电状态。
};

/** @brief 在同一专用线程中串行开关和轮询 libsurvive。 */
class ViveTracker
{
public:
  /** @brief 使用指定桌面帧开启追踪线程，空序列号自动绑定设备。 */
  ViveTracker(std::string frame, std::string config, std::string serial);

  /** @brief 通知轮询线程停止并等待释放 USB。 */
  ~ViveTracker();

  /** @brief 复制最新有效位姿，追踪断开或失败时返回空值。 */
  std::optional<TrackerPose> latest() const;

  /** @brief 获取追踪线程终止前记录的错误信息。 */
  std::string error() const;

private:
  /** @brief 在线程内创建、推进、关闭原生追踪句柄。 */
  void run(const std::string &frame, const std::string &config, const std::string &serial);

  mutable std::mutex mutex_;  ///< 保护最新位姿和线程错误。
  std::optional<TrackerPose> latest_;  ///< 无可用定位时为空，不返回旧有效位置。
  std::string error_;  ///< libsurvive 初始化或轮询错误。
  std::atomic<bool> stop_{false};  ///< 析构时请求轮询退出。
  std::thread thread_;  ///< libsurvive 调用专属线程。
};

/** @brief 手持 UMI 相机单帧视觉结果。 */
struct GripperFrame
{
  int64_t stamp_ns;  ///< V4L2 驱动帧单调时间戳，单位纳秒。
  double opening;  ///< 归一化开度，-1 表示标签漏检，-2 表示图像解码失败。
};

/** @brief 管理复用 HandUMI 双 ArUco 的 Python 子进程及最新结果非阻塞通道。 */
class GripperWorker
{
public:
  /** @brief 启动指定 Python 解释器运行独立夹爪视觉进程。 */
  GripperWorker(const std::string &python, const std::string &script, const std::string &calibration);

  /** @brief 结束子进程并释放管道和相机资源。 */
  ~GripperWorker();

  GripperWorker(const GripperWorker &) = delete;
  GripperWorker &operator=(const GripperWorker &) = delete;

  /** @brief 非阻塞读取挂起的夹爪观测，最多处理当前管道中的数据。 */
  std::optional<GripperFrame> latest();

  /** @brief 返回视觉子进程是否已异常退出或关闭管道。 */
  bool exited() const {return exited_;}

private:
  pid_t pid_{-1};  ///< 视觉子进程 PID，负值表示尚未启动。
  int read_fd_{-1};  ///< 非阻塞私有管道的读取端。
  bool exited_{false};  ///< 管道对端关闭或发生非瞬时读错误。
};
}  // namespace umi_teleop
