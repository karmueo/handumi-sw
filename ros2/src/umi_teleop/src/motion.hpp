/**
 * @file motion.hpp
 * @brief 实现与 ROS 收发无关的相对位姿映射及运动约束。
 */
#pragma once

#include <Eigen/Geometry>
#include "tracker_recovery.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace umi_teleop
{
using Joints = std::array<double, 7>;  ///< joint1 至 joint7 的弧度或弧度每秒。

/** @brief 底座到法兰的运动学，求解器内部处理厂商角度单位。 */
class Kinematics
{
public:
  virtual ~Kinematics() = default;

  /** @brief 从关节弧度计算底座坐标系中的法兰位姿，平移以米计。 */
  virtual Eigen::Isometry3d forward(const Joints &joint_rad) const = 0;

  /** @brief 以当前分支为种子求目标法兰位姿的七轴关节角，单位弧度。 */
  virtual std::optional<Joints> inverse(
    const Eigen::Isometry3d &base_from_flange, const Joints &seed_rad) const = 0;
};

/** @brief 控制器每周期检查的运动上限及时间约束。 */
struct MotionLimits
{
  Joints lower_rad;  ///< 七轴各自允许的最小关节角。
  Joints upper_rad;  ///< 七轴各自允许的最大关节角。
  Joints velocity_rad_s;  ///< 七轴各自的最大指令变化率。
  double max_ik_jump_rad;  ///< 当前逆解与上一拍已接受的参考关节角之间允许的最大单轴差。
  double max_tracking_error_rad;  ///< 实测关节与上一指令之间允许的最大单轴差。
  double max_fk_position_m;  ///< IK 验回平移误差上限。
  double max_fk_angle_rad;  ///< IK 验回旋转误差上限。
  double gripper_slew_per_s;  ///< 归一化开度每秒允许的最大变化量。
  int64_t gripper_fresh_ns;  ///< 视觉结果允许直接驱动夹爪的时间窗口。
  int64_t gripper_loss_ns;  ///< 上一次有效识别到现在允许的最大间隔。
  int64_t command_period_ns;  ///< 用于限速的最大指令步进时长。
  double elbow_margin_rad{0.30};  ///< RM75B 第四轴距伸直零位的预留弯曲角，单位 rad。
  double joint_margin_rad{0.08};  ///< 距 URDF 各轴硬限位的预留角，单位 rad。
};

/** @brief 保存手持 UMI 视觉夹爪最近处理的图像与最近一次成功识别的时间。 */
struct GripperVision
{
  int64_t frame_ns{0};  ///< 最近图像的单调采集时间，单位纳秒。
  int64_t last_valid_ns{0};  ///< 最近有效识别的单调采集时间，单位纳秒。
  std::optional<double> opening;  ///< 最近一帧的开度，漏检时为空。
};

/** @brief 运动约束拒绝了接合或下一次控制。 */
class MotionRejected : public std::runtime_error
{
public:
  using std::runtime_error::runtime_error;
};

/** @brief 待下发的七轴和夹爪目标及对应的机器人 TCP 参考。 */
struct MotionCommand
{
  Joints joint_rad;  ///< 限速后的绝对关节目标，单位弧度。
  double gripper_opening;  ///< 限速后的归一化夹爪开度。
  Eigen::Isometry3d base_from_tcp;  ///< 待发关节指令的 TCP 正解，平移单位米。
  int held_joint{0};  ///< 保持时为带受阻方向符号的关节编号（1 至 7），正常为零。
  bool tracker_hold{false};  ///< 正在等待新的 Tracker 样本确认大幅输入。
};

/** @brief 相对接合起点的桌面法向位移，仅供故障诊断，单位 mm。 */
struct HeightChanges
{
  double umi_mm;  ///< 手持夹爪尖端的高度变化。
  double target_mm;  ///< 最近通过检查的机器人 TCP 参考高度变化。
  double actual_mm;  ///< 当前实测关节正解对应的 TCP 高度变化。
};

/** @brief 从最近接受的手持位姿到当前手持位姿的控制步进，仅供故障诊断。 */
struct MotionInputStep
{
  double interval_ms;  ///< 距最近接合或接受指令的单调时间，单位 ms。
  double translation_mm;  ///< 桌面系下手持尖端的平移距离，单位 mm。
  double rotation_rad;  ///< 手持尖端的最短弧转角，单位 rad。
};

/** @brief 检查单调时间戳是否非空、未超龄且没有来自未来。 */
bool fresh(int64_t now_ns, int64_t sample_ns, int64_t max_age_ns);

/**
 * @brief 按桌面方向映射相对运动，倍率只作用于手持尖端的平移增量。
 * @param[in] base_rotation_table 桌面方向到机器人底座方向的旋转。
 * @param[in] table_from_umi_at_enable 手持 TCP 的桌面系锚点。
 * @param[in] base_from_tcp_at_enable 机器人 TCP 的底座系锚点。
 * @param[in] table_from_umi 当前手持 TCP 的桌面系位姿。
 * @param[in] translation_scale 三轴共用的无量纲平移倍率。
 * @return 底座系的机器人 TCP 目标，平移单位 m。
 */
Eigen::Isometry3d relative_tcp(
  const Eigen::Matrix3d &base_rotation_table, const Eigen::Isometry3d &table_from_umi_at_enable,
  const Eigen::Isometry3d &base_from_tcp_at_enable, const Eigen::Isometry3d &table_from_umi,
  double translation_scale = 1.0);

/** @brief 保存一次接合的参考，按周期产生有限的运动指令。 */
class RelativeMotion
{
public:
  /** @brief 保存运动学、限值、桌面与工具外参及启动时指定的正平移倍率。 */
  RelativeMotion(const Kinematics &kinematics, MotionLimits limits,
    Eigen::Matrix3d base_rotation_table, Eigen::Isometry3d flange_from_tcp,
    double translation_scale = 1.0);

  /** @brief 锚定最新实测关节和开度，返回等于实测状态的第一条指令。 */
  MotionCommand engage(const Eigen::Isometry3d &table_from_umi,
    const Joints &measured_rad, double measured_gripper, const GripperVision &vision, int64_t now_ns,
    std::optional<double> tracker_time_s = std::nullopt, const BodySample *body = nullptr);

  /**
   * @brief 沿 TCP 路径求通过运动约束的短步，以实际指令更新锚点。
   * @param[in] table_from_umi 当前手持 TCP 在桌面系下的位姿。
   * @param[in] measured_rad 实测七轴位置，单位 rad。
   * @param[in] vision 最新夹爪识别结果。
   * @param[in] now_ns 单调时间，单位 ns。
   * @param[in] tracker_time_s 设备采样时间（秒），缺省时大幅输入须整步验算。
   * @return 通过所有保护检查的指令，拒绝时抛出 MotionRejected 并保留上次参考。
   */
  MotionCommand advance(const Eigen::Isometry3d &table_from_umi,
    const Joints &measured_rad, const GripperVision &vision, int64_t now_ns,
    std::optional<double> tracker_time_s = std::nullopt, const BodySample *body = nullptr);

  /** @brief 返回最近保持窗口的收敛证据。 */
  std::string tracker_detail() const {return recovery_.detail();}

  /** @brief 计算底座坐标系中的实测 TCP，平移单位米。 */
  Eigen::Isometry3d actual_tcp(const Joints &measured_rad) const;

  /**
   * @brief 比较手持、已接受目标和实测 TCP 的桌面高度变化。
   * @param[in] table_from_umi 手持尖端的桌面系位姿。
   * @param[in] base_from_actual 当前实测 TCP 的底座系位姿。
   * @return 以接合点为零、垂直桌面向上为正的三项位移，单位 mm。
   */
  HeightChanges height_changes(
    const Eigen::Isometry3d &table_from_umi, const Eigen::Isometry3d &base_from_actual) const;

  /**
   * @brief 查询当前手持位姿与最近接受的手持位姿之间的时间和空间差量。
   * @param[in] table_from_umi 手持尖端的桌面系位姿，平移单位 m。
   * @param[in] now_ns 当前控制周期的单调时刻，单位 ns。
   * @return 未截短的时间间隔（ms）、平移距离（mm）和最短弧转角（rad）。
   * @pre 已成功接合，当前单调时刻不早于上一次接受指令的时刻。
   */
  MotionInputStep input_step(const Eigen::Isometry3d &table_from_umi, int64_t now_ns) const;

  /**
   * @brief 检查最近一帧手持夹爪开度。
   * @param[in] vision 手持相机最新识别结果。
   * @param[in] now_ns 当前单调时间，单位纳秒。
   * @return 可用时返回空字符串，否则说明未收到、超时或漏检原因。
   */
  std::string gripper_problem(const GripperVision &vision, int64_t now_ns) const;

private:
  /** @brief 按设备时刻检查两段手持运动的连续性，返回本拍跟随起点，空值表示保持。
   * @param[in] table_from_umi 当前手持桌面系位姿。
   * @param[in] large 距可信锚点的增量是否超出局部试算范围。
   * @param[in] tracker_time_s 原生设备时刻，单位 s。
   * @param[in] now_ns 单调控制时刻，单位 ns。
   */
  std::optional<Eigen::Isometry3d> tracker_step_origin(const Eigen::Isometry3d &table_from_umi,
    bool large, double tracker_time_s, int64_t now_ns);

  /**
   * @brief 以上次下发角求逆解，检查关节范围、法兰验回误差和分支连续性。
   * @param[in] target_tcp 机器人底座系中的 TCP 目标，位置单位 m。
   * @param[in] stage 试算阶段名称，记录于验回异常。
   * @return 通过校验的关节角和对应的 TCP 正解，失败时抛出 MotionRejected。
   */
  MotionCommand checked_inverse(const Eigen::Isometry3d &target_tcp, const char *stage) const;

  /**
   * @brief 比较指令正解变化与路径请求的位移、方向和转角，超出方向或幅度约束时拒绝。
   * @param[in] goal 本拍完整 TCP 目标，平移单位 m。
   * @param[in] end 候选指令的 TCP 正解，平移单位 m。
   */
  void check_direction(const Eigen::Isometry3d &goal, const Eigen::Isometry3d &end) const;

  /** @brief 保存本拍指令及下次规划使用的路径与回撤参考。 */
  struct PlannedStep
  {
    MotionCommand command;  ///< 实际待发指令，TCP 位姿来自关节正解。
    Eigen::Isometry3d path_tcp;  ///< 接受的底座系 TCP 路径点，位置单位 m。
    double retreat_rad;  ///< 保持期间累计的有效回撤角，单位 rad。
  };

  /**
   * @brief 从最近接受的 TCP 路径点出发，试算有限个候选进度并校验待发关节角。
   * @param[in] goal 本拍完整 TCP 目标，平移单位 m。
   * @param[in] measured_rad 实测角度，单位 rad。
   * @param[in] dt 本拍使用的限速时间，单位 s。
   * @return 通过校验的指令和路径参考，求解或检查异常时抛出 MotionRejected。
   */
  PlannedStep plan_step(const Eigen::Isometry3d &goal, const Joints &measured_rad, double dt) const;

  /**
   * @brief 按接合后实际保留的位移和转角折算回程，避免重复抬放积累偏移。
   * @param[in] hand 本拍可信输入的起点。
   * @param[in] table_from_umi 当前手持 TCP 位姿。
   * @param[in,out] target_tcp 底座系中的机器人目标，平移单位 m。
   */
  void compensate_return(
    const Eigen::Isometry3d &hand, const Eigen::Isometry3d &table_from_umi, Eigen::Isometry3d &target_tcp) const;

  /**
   * @brief 对接近边界的运动先试算短距离位姿，按剩余角度减速或保持。
   * @param[in,out] target_tcp 输入本拍请求，返回受限的底座系目标。
   * @param[out] retreat_rad 保持期间已确认的回撤量，仅用于判断解除保持，单位 rad。
   * @return 带方向符号的受阻关节编号，零表示可试算下一步。
   */
  int limit_target(Eigen::Isometry3d &target_tcp, double &retreat_rad) const;

  /** @brief 确认七轴数值有限且位于有效范围内。 */
  bool joints_valid(const Joints &joints) const;

  const Kinematics &kinematics_;  ///< 底座到法兰的运动学计算。
  MotionLimits limits_;  ///< 每次接合固定使用的关节、夹爪和时间约束。
  Eigen::Matrix3d base_rotation_table_;  ///< 桌面方向到机器人底座方向的旋转。
  Eigen::Isometry3d flange_from_tcp_;  ///< 工具 TCP 坐标到 Link7 法兰坐标的刚体变换。
  double translation_scale_;  ///< 机器人 TCP 请求位移与手持尖端位移的比值。
  Eigen::Isometry3d initial_umi_{Eigen::Isometry3d::Identity()};  ///< 接合时手持 TCP 的桌面系位姿。
  Eigen::Isometry3d initial_tcp_{Eigen::Isometry3d::Identity()};  ///< 接合时机器人 TCP 的底座系位姿。
  Eigen::Isometry3d table_from_umi_anchor_{Eigen::Isometry3d::Identity()};  ///< 手持 TCP 锚点。
  Eigen::Isometry3d sampled_hand_{Eigen::Isometry3d::Identity()};  ///< 上个不同设备时刻的手持位姿。
  std::optional<double> sampled_time_s_;  ///< 上个样本的设备时钟秒数。
  Eigen::Vector3d linear_speed_{Eigen::Vector3d::Zero()};  ///< 前一新样本区间的手持速度，m/s。
  Eigen::Vector3d angular_speed_{Eigen::Vector3d::Zero()};  ///< 桌面系旋转速度，rad/s。
  int64_t hold_since_ns_{0};  ///< 首次异常输入的单调时间，0 表示正常。
  bool can_confirm_{false};  ///< 前一段运动可用于确认方向和速度。
  TrackerRecovery recovery_;  ///< 收敛检查及可信本体历史。
  Eigen::Isometry3d compensation_hand_, compensation_tcp_;  ///< 回程补偿的手持和机器人参考。
  Eigen::Isometry3d path_tcp_{Eigen::Isometry3d::Identity()};  ///< 最近接受的 TCP 插值目标，位置单位 m。
  double retreat_rad_{0.0};  ///< 保持时净回撤角度，允许慢速分多拍解除保持，绝不补发。
  MotionCommand previous_{};  ///< 上一个成功计算的命令。
  int64_t previous_ns_{0};  ///< 上次控制时刻，使用单调时钟纳秒。
};
}  // namespace umi_teleop
