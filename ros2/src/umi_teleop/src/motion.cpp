/**
 * @file motion.cpp
 * @brief 相对位姿映射、逆解验回及关节和夹爪的运动约束。
 */
#include "motion.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <utility>
#include <sstream>

namespace umi_teleop
{
namespace
{
constexpr double kPreviewDistanceM = 0.03;  ///< 仅对单拍不超过 30 mm 的输入预判边界。
constexpr double kPreviewAngleRad = 0.10;  ///< 单拍转角预判范围，单位 rad。
constexpr double kPreviewFraction = 0.125;  ///< 用输入的八分之一估计局部关节变化。
constexpr double kHoldMarginRad = 0.002;  ///< 进入保持的剩余角度，单位 rad。
constexpr double kRetreatRad = 0.0008;  ///< 退出保持所需的反向关节量，单位 rad。

constexpr int kStepTrials = 7;  ///< 一拍最多试算的 TCP 候选数。
constexpr int kLimitPreviewTrials = 3;  ///< 局部边界预判的最多逆解次数。
constexpr double kPositionNoiseM = 1e-12;  ///< 局部平移阈值比较的浮点容差，单位 m。
constexpr double kAngleNoiseRad = 1e-12;  ///< 步长比较的双精度误差，单位 rad。

/**
 * @brief 比较映射后的局部步长，允许阈值处的浮点舍入误差。
 * @param[in] from 步进起点，平移单位 m。
 * @param[in] to 步进终点，平移单位 m。
 * @param[in] scale 无量纲平移倍率。
 * @return 平移和转角都在局部试算范围内时返回 true。
 */
bool local_step(const Eigen::Isometry3d &from, const Eigen::Isometry3d &to, double scale = 1.0)
{
  return scale * (to.translation() - from.translation()).norm() <= kPreviewDistanceM + kPositionNoiseM &&
         Eigen::Quaterniond(from.linear()).angularDistance(Eigen::Quaterniond(to.linear())) <=
           kPreviewAngleRad + kAngleNoiseRad;
}

/**
 * @brief 检查已发或待发关节目标，超过跟随上限时拒绝本周期并报告具体轴。
 * @param[in] measured 实测关节角，单位 rad。
 * @param[in] target 要检查的关节目标，单位 rad。
 * @param[in] limit 最大允许误差，单位 rad。
 * @param[in] pending 是否为尚未发出的候选指令。
 */
void check_tracking(const Joints &measured, const Joints &target, double limit, bool pending)
{
  for (size_t i = 0; i < measured.size(); ++i) {
    const double error = std::abs(target[i] - measured[i]);  // 当前轴的绝对偏差，单位 rad。
    if (error > limit) {
      const std::string reason = pending ? "下一指令将超过跟随误差上限" : "实测关节跟随误差过大";
      throw MotionRejected(reason + "，joint" + std::to_string(i + 1) +
        " 实测 " + std::to_string(measured[i]) + (pending ? "，待发 " : "，上次指令 ") +
        std::to_string(target[i]) + "，误差 " + std::to_string(error) +
        "，上限 " + std::to_string(limit) + " rad");
    }
  }
}

/**
 * @brief 根据跟随滞后计算七轴共用的减速比例。
 * @param[in] issued 上次下发的关节角，单位 rad。
 * @param[in] measured 实测关节角，单位 rad。
 * @param[in] target 当前候选关节角，单位 rad。
 * @param[in] limit 最大允许跟随误差，单位 rad。
 * @return 仅在运动会加重滞后时减速，范围为 0.25 至 1。
 */
double following_scale(const Joints &issued, const Joints &measured, const Joints &target,
  double limit)
{
  double scale = 1.0;  // 所有轴使用最严格的比例。
  for (size_t i = 0; i < issued.size(); ++i) {
    const double lead = issued[i] - measured[i];  // 实测关节落后于上次指令的有符号角度。
    if (lead * (target[i] - issued[i]) > 0.0) {
      // 偏差超过上限的一半才减速。保留非零比例，避免持续卡滞被无限逼近上限掩盖。
      const double remaining = 1.0 - std::abs(lead) / limit;  // 剩余误差余量比例。
      scale = std::min(scale, std::clamp(2.0 * remaining, 0.25, 1.0));
    }
  }
  return scale;
}

/**
 * @brief 计算各轴在给定方向上可用的角度，第四轴不允许穿过伸直位。
 * @param[in] limits 各轴角度范围和软件余量。
 * @param[in] index 从零开始的关节下标。
 * @param[in] angle 当前参考角，单位 rad。
 * @param[in] delta 计划运动增量，单位 rad。
 * @return 该方向剩余弧度，负值表示已在余量区内，只允许退出。
 */
double available_angle(const MotionLimits &limits, size_t index, double angle, double delta)
{
  if (index == 3 && angle * delta < 0.0) {
    return std::abs(angle) - limits.elbow_margin_rad;
  }
  const double distance = delta > 0 ? limits.upper_rad[index] - angle :
    angle - limits.lower_rad[index];  // 距运动方向硬限位的角度。
  return distance - limits.joint_margin_rad;
}

/**
 * @brief 以直线和最短弧球面插值缩短单拍 TCP 请求。
 * @param[in] from 上一拍已接受的 TCP 参考。
 * @param[in] to 当前请求的 TCP。
 * @param[in] fraction 保留比例，范围为零至一。
 * @return 底座系下的插值位姿，位置单位 m。
 */
Eigen::Isometry3d interpolate_tcp(
  const Eigen::Isometry3d &from, const Eigen::Isometry3d &to, double fraction)
{
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();  // 缩短后的目标。
  pose.translation() = from.translation() + fraction * (to.translation() - from.translation());
  pose.linear() = Eigen::Quaterniond(from.linear()).slerp(
    fraction, Eigen::Quaterniond(to.linear())).normalized().toRotationMatrix();
  return pose;
}

/** @brief 将相对旋转转为最短弧旋转向量，向量长度为转角（rad）。 */
Eigen::Vector3d rotation_vector(const Eigen::Matrix3d &rotation)
{
  const Eigen::AngleAxisd turn(rotation);  // 避免欧拉角奇异和四元数符号翻转。
  return turn.angle() * turn.axis();
}

/**
 * @brief 计算桌面各轴回程中应扣除的部分，只缩短朝接合点返回的分量。
 * @param[in] hand 接合后映射到机器人侧的请求去程，单位 m 或 rad。
 * @param[in] kept 同一坐标系下机器人目标实际保留的去程。
 * @param[in] change 这一拍映射到机器人侧的请求增量。
 * @return 需要从增量中扣除的部分，越过接合点后的新行程不受影响。
 */
Eigen::Vector3d dropped_return(const Eigen::Vector3d &hand, const Eigen::Vector3d &kept,
  const Eigen::Vector3d &change)
{
  Eigen::Vector3d dropped = Eigen::Vector3d::Zero();  // 仅扣除去程因限速或保持而丢弃的部分。
  for (int i = 0; i < 3; ++i) {
    if (hand[i] * change[i] < 0.0) {
      const double ratio = std::clamp(kept[i] / hand[i], 0.0, 1.0);  // 去程保留比例。
      const double back = std::copysign(
        std::min(std::abs(hand[i]), std::abs(change[i])), change[i]);  // 朝接合点回撤的部分。
      dropped[i] = (1.0 - ratio) * back;
    }
  }
  return dropped;
}
}  // namespace

bool fresh(int64_t now_ns, int64_t sample_ns, int64_t max_age_ns)
{
  return sample_ns > 0 && now_ns >= sample_ns && now_ns - sample_ns <= max_age_ns;
}

Eigen::Isometry3d relative_tcp(
  const Eigen::Matrix3d &base_rotation_table, const Eigen::Isometry3d &table_from_umi_at_enable,
  const Eigen::Isometry3d &base_from_tcp_at_enable, const Eigen::Isometry3d &table_from_umi,
  double translation_scale)
{
  // 旋转增量在桌面坐标系表达，再换到机器人底座坐标系。
  const Eigen::Matrix3d delta_table =
    table_from_umi.linear() * table_from_umi_at_enable.linear().transpose();
  Eigen::Isometry3d target = base_from_tcp_at_enable;  // 绕实测 TCP 原点旋转，不绕底座转。
  target.linear() =
    base_rotation_table * delta_table * base_rotation_table.transpose() * target.linear();
  target.translation() += base_rotation_table *
    (translation_scale * (table_from_umi.translation() - table_from_umi_at_enable.translation()));
  return target;
}

RelativeMotion::RelativeMotion(const Kinematics &kinematics, MotionLimits limits,
  Eigen::Matrix3d base_rotation_table, Eigen::Isometry3d flange_from_tcp, double translation_scale)
: kinematics_(kinematics), limits_(std::move(limits)),
  base_rotation_table_(std::move(base_rotation_table)), flange_from_tcp_(std::move(flange_from_tcp)),
  translation_scale_(translation_scale)
{
  if (!std::isfinite(translation_scale_) || translation_scale_ <= 0.0) {
    throw std::invalid_argument("translation_scale 必须是正有限数值");
  }
}

bool RelativeMotion::joints_valid(const Joints &joints) const
{
  for (size_t index = 0; index < joints.size(); ++index) {
    if (!std::isfinite(joints[index]) || joints[index] < limits_.lower_rad[index] ||
      joints[index] > limits_.upper_rad[index])
    {
      return false;
    }
  }
  return true;
}

std::string RelativeMotion::gripper_problem(const GripperVision &vision, int64_t now_ns) const
{
  if (vision.frame_ns <= 0) {
    return "尚未收到手持夹爪视觉帧";
  }
  if (vision.frame_ns > now_ns) {
    return "手持夹爪视觉时间戳超前";
  }
  if (!fresh(now_ns, vision.frame_ns, limits_.gripper_fresh_ns)) {
    using namespace std::chrono;
    // 向上取整，避免刚超限时提示帧龄和阈值相等。
    const auto age = ceil<milliseconds>(nanoseconds(now_ns - vision.frame_ns)).count();
    const auto limit = duration_cast<milliseconds>(nanoseconds(limits_.gripper_fresh_ns)).count();
    return "手持夹爪视觉超时，帧龄 " + std::to_string(age) +
           " ms，允许 " + std::to_string(limit) + " ms";
  }
  if (!vision.opening || !std::isfinite(*vision.opening) ||
    *vision.opening < 0.0 || *vision.opening > 1.0)
  {
    return "手持夹爪开度识别失败，请检查双 ArUco 标签";
  }
  return {};
}

Eigen::Isometry3d RelativeMotion::actual_tcp(const Joints &measured_rad) const
{
  if (!joints_valid(measured_rad)) {
    throw MotionRejected("实测关节超出角度范围");
  }
  return kinematics_.forward(measured_rad) * flange_from_tcp_;
}

HeightChanges RelativeMotion::height_changes(
  const Eigen::Isometry3d &table_from_umi, const Eigen::Isometry3d &base_from_actual) const
{
  const Eigen::Vector3d up = base_rotation_table_.col(2);  // 桌面向上的单位向量，表达在底座系。
  const auto origin = initial_tcp_.translation();  // 接合时机器人 TCP 的底座系位置。
  return {
    1000.0 * (table_from_umi.translation().z() - initial_umi_.translation().z()),
    1000.0 * up.dot(previous_.base_from_tcp.translation() - origin),
    1000.0 * up.dot(base_from_actual.translation() - origin)
  };
}

MotionInputStep RelativeMotion::input_step(const Eigen::Isometry3d &table_from_umi, int64_t now_ns) const
{
  return {
    (now_ns - previous_ns_) * 1e-6,
    (table_from_umi.translation() - table_from_umi_anchor_.translation()).norm() * 1000.0,
    Eigen::Quaterniond(table_from_umi_anchor_.linear()).angularDistance(
      Eigen::Quaterniond(table_from_umi.linear()))
  };
}

MotionCommand RelativeMotion::engage(const Eigen::Isometry3d &table_from_umi,
  const Joints &measured_rad, double measured_gripper, const GripperVision &vision, int64_t now_ns,
  std::optional<double> tracker_time_s, const BodySample *body)
{
  if (const auto problem = gripper_problem(vision, now_ns); !problem.empty()) {
    throw MotionRejected(problem);
  }
  if (!std::isfinite(measured_gripper) || measured_gripper < 0.0 || measured_gripper > 1.0) {
    throw MotionRejected("Dex1-1 实测开度无效");
  }
  if (!table_from_umi.matrix().allFinite()) {
    throw MotionRejected("手持 TCP 位姿无效");
  }
  if (tracker_time_s && !std::isfinite(*tracker_time_s)) {
    throw MotionRejected("Tracker 接合采样时刻无效");
  }
  initial_tcp_ = actual_tcp(measured_rad);
  initial_umi_ = table_from_umi;
  compensation_hand_ = initial_umi_;
  compensation_tcp_ = path_tcp_ = initial_tcp_;
  recovery_.reset_history();
  if (body) {recovery_.accept(*body);}
  sampled_hand_ = table_from_umi;
  sampled_time_s_ = tracker_time_s;
  hold_since_ns_ = 0;
  can_confirm_ = false;
  table_from_umi_anchor_ = table_from_umi;
  retreat_rad_ = 0.0;
  previous_ = {measured_rad, measured_gripper, initial_tcp_};
  previous_ns_ = now_ns;
  return previous_;
}

MotionCommand RelativeMotion::checked_inverse(const Eigen::Isometry3d &target_tcp, const char *stage) const
{
  const Eigen::Isometry3d target_flange = target_tcp * flange_from_tcp_.inverse();
  const auto &seed = previous_.joint_rad;  // 上一条实际下发的关节角，单位 rad。
  const auto solution = kinematics_.inverse(target_flange, seed);
  if (!solution) {
    throw MotionRejected("法兰逆解失败，joint4 参考角 " +
      std::to_string(seed[3]) + " rad");
  }
  if (!joints_valid(*solution)) {
    throw MotionRejected("法兰逆解返回无效或越限关节");
  }
  const Eigen::Isometry3d solved_flange = kinematics_.forward(*solution);
  const double translation_error_m =
    (solved_flange.translation() - target_flange.translation()).norm();
  const double rotation_error_rad =
    Eigen::Quaterniond(solved_flange.linear()).angularDistance(
    Eigen::Quaterniond(target_flange.linear()));
  if (!(translation_error_m <= limits_.max_fk_position_m &&
      rotation_error_rad <= limits_.max_fk_angle_rad))
  {
    std::ostringstream detail;  // 保留候选目标和种子供 SDK 离线复算。
    detail.precision(9);
    detail << "逆解的法兰位姿验回超差（" << stage << "），位置 " << translation_error_m * 1000
           << "/" << limits_.max_fk_position_m * 1000 << " mm，姿态 " << rotation_error_rad
           << "/" << limits_.max_fk_angle_rad << " rad，目标 xyz(m) "
           << target_flange.translation().transpose() << "，目标 xyzw "
           << Eigen::Quaterniond(target_flange.linear()).coeffs().transpose()
           << "，种子(rad) " << Eigen::Map<const Eigen::Matrix<double, 1, 7>>(seed.data());
    throw MotionRejected(detail.str());
  }

  for (size_t i = 0; i < solution->size(); ++i) {
    const double jump = std::abs((*solution)[i] - seed[i]);  // 单拍逆解变化，单位 rad。
    if (jump > limits_.max_ik_jump_rad) {
      throw MotionRejected("逆解发生关节跳变，joint" + std::to_string(i + 1) +
        " 与上次指令相差 " + std::to_string(jump) +
        " rad，上限 " + std::to_string(limits_.max_ik_jump_rad) +
        " rad，参考角 " + std::to_string(seed[i]) +
        " rad，逆解角 " + std::to_string((*solution)[i]) + " rad");
    }
  }
  return {*solution, previous_.gripper_opening, solved_flange * flange_from_tcp_};
}

void RelativeMotion::compensate_return(
  const Eigen::Isometry3d &hand, const Eigen::Isometry3d &table_from_umi, Eigen::Isometry3d &target_tcp) const
{
  const auto &robot = path_tcp_;  // 上一拍接受的插值目标，避免把验回偏差当作保留的去程。
  const auto &axes = base_rotation_table_;  // 桌面方向到机器人底座的旋转。
  // 去程和回程均按机器人侧请求位移计算，避免把低倍率误判为丢弃行程。
  const Eigen::Vector3d move =
    translation_scale_ * (table_from_umi.translation() - hand.translation());  // 本拍请求，m。
  const auto turn = rotation_vector(table_from_umi.linear() * hand.linear().transpose());  // 本拍转角。
  const auto drop_m = dropped_return(
    translation_scale_ * (hand.translation() - compensation_hand_.translation()),
    axes.transpose() * (robot.translation() - compensation_tcp_.translation()), move);  // 多余回程，m。
  const auto drop_rad = dropped_return(
    rotation_vector(hand.linear() * compensation_hand_.linear().transpose()),
    axes.transpose() * rotation_vector(robot.linear() * compensation_tcp_.linear().transpose()),
    turn);  // 用桌面轴比较相对接合姿态的转角，仅扣除已丢弃的转动。
  if (drop_m.isZero(1e-9) && drop_rad.isZero(1e-9)) {
    return;
  }
  target_tcp.translation() -= axes * drop_m;
  if (!drop_rad.isZero(1e-9)) {
    const Eigen::Vector3d kept = axes * (turn - drop_rad);  // 底座系下本拍保留的旋转向量。
    target_tcp.linear() = robot.linear();
    if (kept.norm() > 1e-12) {
      target_tcp.linear() = Eigen::AngleAxisd(kept.norm(), kept.normalized()) * robot.linear();
    }
  }
}

int RelativeMotion::limit_target(Eigen::Isometry3d &target_tcp, double &retreat_rad) const
{
  const auto &seed = previous_.joint_rad;  // 上次指令的七轴角度，单位 rad。
  bool near_limit = previous_.held_joint != 0;  // 接近运动边界才额外试算。
  for (size_t i = 0; i < seed.size() && !near_limit; ++i) {
    near_limit = std::min(available_angle(limits_, i, seed[i], 1),
      available_angle(limits_, i, seed[i], -1)) < 2 * limits_.max_ik_jump_rad;
  }
  if (!near_limit) {
    return 0;
  }

  const auto &start = path_tcp_;  // 上一拍接受的 TCP 路径点，位置单位 m。
  const bool local = local_step(start, target_tcp);  // 大步先以完整候选确认边界方向。
  double preview = local ? kPreviewFraction : 1.0;  // 边界探测所用的路径比例。
  MotionCommand probe;  // 用当前解分支确认靠近或远离边界的方向。
  for (int trial = 1; ; ++trial) {
    try {
      probe = checked_inverse(interpolate_tcp(start, target_tcp, preview), "边界预判");
      break;
    } catch (const MotionRejected &) {
      if (!local) {
        throw;
      }
      if (trial >= kLimitPreviewTrials) {
        if (previous_.held_joint != 0) {
          throw;  // 无可靠回撤证据时不能解除保持。
        }
        return 0;  // 由主循环校验各候选的实际关节余量。
      }
      preview *= 0.5;
    }
  }
  if (previous_.held_joint != 0) {
    const size_t i = std::abs(previous_.held_joint) - 1;  // 上次受阻的关节下标。
    const double sign = previous_.held_joint > 0 ? 1.0 : -1.0;  // 上次受阻方向。
    const double retreat = sign * (seed[i] - probe.joint_rad[i]) / preview;  // 回撤角，rad。
    if (retreat_rad_ + retreat < kRetreatRad) {
      retreat_rad = std::max(0.0, retreat_rad_ + retreat);
      return previous_.held_joint;
    }
  }

  double scale = 1.0;  // 接近边界时，按剩余关节角预先缩短 TCP 进度。
  for (size_t i = 0; i < seed.size(); ++i) {
    const double delta = probe.joint_rad[i] - seed[i];  // 试算的单轴变化，单位 rad。
    if (std::abs(delta) < 1e-7) {
      continue;
    }
    const double room = available_angle(limits_, i, seed[i], delta);  // 运动方向余量，单位 rad。
    if (local ? room <= kHoldMarginRad : std::abs(delta) > room) {
      return static_cast<int>(i + 1) * (delta > 0 ? 1 : -1);
    }
    if (local) {
      scale = std::min(scale, preview * 0.5 * std::min(room, limits_.max_ik_jump_rad) /
        std::abs(delta));
    }
  }
  target_tcp = interpolate_tcp(start, target_tcp, scale);
  return 0;
}

void RelativeMotion::check_direction(
  const Eigen::Isometry3d &goal, const Eigen::Isometry3d &end) const
{
  const auto &issued = previous_.base_from_tcp;  // 已发指令的 TCP 正解，排除实测的跟随延迟。
  const Eigen::Vector3d requested = goal.translation() - path_tcp_.translation();  // 完整请求位移，m。
  const Eigen::Vector3d step = end.translation() - issued.translation();  // 候选指令位移，m。
  const Eigen::Vector3d up = base_rotation_table_.col(2);  // 桌面正 Z 在基座系中的方向。
  const double goal_z = up.dot(requested);  // 原目标高度差，单位 m。
  const double step_z = up.dot(step);  // 候选高度差，单位 m。
  constexpr double height_deadband_m = 0.0001;  // 小于 0.1 mm 时不假定操作者的垂向意图。
  constexpr double overshoot_noise_m = 20e-6;  // 容许 SDK 的微小数值残差，单位 m。
  const double distance = requested.norm();  // 完整目标的平移距离，单位 m。
  if (!end.matrix().allFinite() || !std::isfinite(distance) ||
    (distance > height_deadband_m && step.dot(requested) < -1e-9 * distance) ||
    (std::abs(goal_z) > height_deadband_m && std::abs(step_z) > 1e-9 && goal_z * step_z < 0.0) ||
    step.norm() > distance + overshoot_noise_m ||
    std::abs(step_z) > std::max(std::abs(goal_z), height_deadband_m) + overshoot_noise_m)
  {
    throw MotionRejected("限速后 TCP 方向异常，目标高度差 " +
      std::to_string(goal_z * 1000) + " mm，待发高度变化 " + std::to_string(step_z * 1000) + " mm");
  }
  const auto requested_turn = rotation_vector(goal.linear() * path_tcp_.linear().transpose());  // 请求转角，rad。
  const auto step_turn = rotation_vector(end.linear() * issued.linear().transpose());  // 指令转角，rad。
  const double angle = requested_turn.norm();  // 原目标转角，单位 rad。
  constexpr double turn_noise_rad = 1e-4;  // SDK 姿态验回的数值容差。
  if (!step_turn.allFinite() || !std::isfinite(angle) ||
    step_turn.norm() > angle + turn_noise_rad ||
    step_turn.dot(requested_turn) < -turn_noise_rad * angle)
  {
    throw MotionRejected("限速后 TCP 姿态方向或转角异常");
  }
}

RelativeMotion::PlannedStep RelativeMotion::plan_step(
  const Eigen::Isometry3d &goal, const Joints &measured_rad, double dt) const
{
  const auto &start = path_tcp_;  // TCP 路径起点。
  PlannedStep hold{previous_, start, retreat_rad_};  // 保持时继续使用上一条指令和路径点。
  if (goal.matrix().isApprox(start.matrix(), 1e-12)) {
    checked_inverse(previous_.base_from_tcp, "静止保持");  // 校验解分支，保持已发关节角。
    return hold;
  }

  const auto &seed = previous_.joint_rad;  // 本拍全部候选使用同一个分支种子。
  auto target = goal;  // 关节边界预判可能缩短完整 TCP 目标。
  double retreat_rad = 0.0;  // 预判试算确认的回撤量，单位 rad。
  hold.command.held_joint = limit_target(target, retreat_rad);
  if (hold.command.held_joint != 0) {
    hold.retreat_rad = retreat_rad;
    return hold;
  }
  hold.command.held_joint = previous_.held_joint;

  std::exception_ptr rejection;  // 搜索耗尽时报告最先观察到的运动异常。
  double fraction = 1.0;  // 候选 TCP 进度，共用于位置和姿态。
  for (int trial = 0; trial < kStepTrials; ++trial) {
    const auto candidate_tcp = interpolate_tcp(start, target, fraction);  // 当前候选的插值目标。
    MotionCommand candidate;  // 只有这一候选的全部检查通过后才可下发。
    double scale = 1.0;  // 按各轴步长和软限位估计下一次试算比例。
    int blocked_joint = 0;  // 记录余量不足的受阻方向和关节编号。
    try {
      candidate = checked_inverse(candidate_tcp, "路径候选");
      if (previous_.held_joint != 0) {
        const size_t held = std::abs(previous_.held_joint) - 1;  // 上一拍受阻关节下标。
        const double delta = candidate.joint_rad[held] - seed[held];  // 待发候选的实际回撤量。
        if (previous_.held_joint * delta >= 0.0) {
          fraction *= 0.5;
          continue;
        }
      }
      const double follow = following_scale(seed, measured_rad, candidate.joint_rad,
        limits_.max_tracking_error_rad);  // 有滞后时相应缩小候选关节步长。
      for (size_t i = 0; i < seed.size(); ++i) {
        const double delta = candidate.joint_rad[i] - seed[i];  // 候选单轴增量，单位 rad。
        const double magnitude = std::abs(delta);  // 忽略数值误差后才比较步长。
        if (magnitude <= kAngleNoiseRad) {
          continue;
        }
        const double room = available_angle(limits_, i, seed[i], delta);  // 剩余关节角，rad。
        const double budget = limits_.velocity_rad_s[i] * dt * follow;  // 本拍单轴上限，rad。
        if (magnitude > 1e-7 && (room <= kHoldMarginRad || magnitude > room)) {
          blocked_joint = static_cast<int>(i + 1) * (delta > 0 ? 1 : -1);
          scale = std::min(scale, room <= kHoldMarginRad ? 0.0 : room / magnitude);
        }
        if (magnitude > budget + kAngleNoiseRad) {
          scale = std::min(scale, budget / magnitude);
        }
      }
      if (scale >= 1.0) {
        check_direction(goal, candidate.base_from_tcp);
      }
    } catch (const MotionRejected &) {
      if (!rejection) {
        rejection = std::current_exception();
      }
      fraction *= 0.5;
      continue;
    }

    if (scale >= 1.0) {
      check_tracking(measured_rad, candidate.joint_rad, limits_.max_tracking_error_rad, true);
      // 逆解返回原关节角时保持路径点，避免把未执行的小步变成积压。
      if (candidate.joint_rad == seed) {
        return hold;
      }
      return {candidate, candidate_tcp, 0.0};
    }
    if (hold.command.held_joint == 0) {
      hold.command.held_joint = blocked_joint;
    }
    if (scale <= 0.0) {
      break;
    }
    fraction *= std::min(0.999, scale);
  }
  if (rejection) {
    std::rethrow_exception(rejection);
  }
  return hold;
}

std::optional<Eigen::Isometry3d> RelativeMotion::tracker_step_origin(
  const Eigen::Isometry3d &table_from_umi, bool large, double tracker_time_s, int64_t now_ns)
{
  auto from = table_from_umi_anchor_;  // 故障回归按可信锚点恢复，快动作丢弃保持时的积压。
  constexpr int64_t hold_timeout_ns = 80'000'000;  // 疑似跳点最多保持 80 ms。
  if (hold_since_ns_ && now_ns - hold_since_ns_ >= hold_timeout_ns) {
    throw MotionRejected("Tracker 保持超时，实际 " + std::to_string((now_ns - hold_since_ns_) * 1e-6) + " ms，" + recovery_.detail());
  }
  if (!sampled_time_s_ || !std::isfinite(tracker_time_s) ||
    tracker_time_s < *sampled_time_s_) {
    throw MotionRejected("Tracker 设备采样时间无效或倒退");
  }
  const double interval = tracker_time_s - *sampled_time_s_;  // 两个控制观测间的设备秒数。
  const bool repeated = interval == 0 && table_from_umi.matrix().isApprox(sampled_hand_.matrix(), 1e-12);
  bool confirmed = false;  // 重复样本不能作为快动作的连续性证据。
  if (interval > 0) {
    const Eigen::Vector3d velocity =
      (table_from_umi.translation() - sampled_hand_.translation()) / interval;  // m/s。
    const Eigen::Vector3d spin = rotation_vector(
      table_from_umi.linear() * sampled_hand_.linear().transpose()) / interval;  // rad/s。
    const bool plausible = interval <= 0.060 && velocity.norm() <= 6.0 && spin.norm() <= 24.0;
    confirmed = plausible && can_confirm_ &&
      (velocity - linear_speed_).norm() <= 0.15 + 0.45 * linear_speed_.norm() &&
      (spin - angular_speed_).norm() <= 0.4 + 0.45 * angular_speed_.norm() &&
      !local_step(sampled_hand_, table_from_umi, translation_scale_);
    if (large && confirmed) {
      from = sampled_hand_;
    }
    // 一旦后续样本也不一致，只允许回到可信锚点或超时脱开，避免接受偏移后的新轨迹。
    can_confirm_ = plausible && (!hold_since_ns_ || confirmed || !large);
    linear_speed_ = velocity;
    angular_speed_ = spin;
    sampled_time_s_ = tracker_time_s;
    sampled_hand_ = table_from_umi;
  }
  if ((large && !confirmed) || (interval == 0 && !repeated)) {
    if (!hold_since_ns_) {
      hold_since_ns_ = now_ns;
    }
    return std::nullopt;
  }
  hold_since_ns_ = 0;
  return from;
}

MotionCommand RelativeMotion::advance(const Eigen::Isometry3d &table_from_umi,
  const Joints &measured_rad, const GripperVision &vision, int64_t now_ns,
  std::optional<double> tracker_time_s, const BodySample *body)
{
  if (!fresh(now_ns, vision.last_valid_ns, limits_.gripper_loss_ns)) {
    using namespace std::chrono;
    const auto frame_age = ceil<milliseconds>(nanoseconds(now_ns - vision.frame_ns)).count();  // 帧龄，ms。
    const auto valid_age = ceil<milliseconds>(
      nanoseconds(now_ns - vision.last_valid_ns)).count();  // 有效开度年龄，ms。
    throw MotionRejected("手持夹爪视觉开度超时，距有效开度 " + std::to_string(valid_age) +
      " ms，最新帧龄 " + std::to_string(frame_age) + " ms，" + gripper_problem(vision, now_ns));
  }
  if (!joints_valid(measured_rad)) {
    throw MotionRejected("实测关节超出角度范围");
  }
  check_tracking(measured_rad, previous_.joint_rad, limits_.max_tracking_error_rad, false);

  if (!table_from_umi.matrix().allFinite()) {
    throw MotionRejected("手持 TCP 位姿无效");
  }
  const bool large = !local_step(table_from_umi_anchor_, table_from_umi, translation_scale_);
  auto from = table_from_umi_anchor_;  // 确认快动作后仅跟随最新采样区间。
  if (tracker_time_s) {
    const bool was_held = hold_since_ns_ != 0;  // 旧状态机可能在本拍进入或退出保持。
    const bool adjacent_local = local_step(sampled_hand_, table_from_umi, translation_scale_);
    const auto origin = tracker_step_origin(table_from_umi, large, *tracker_time_s, now_ns);
    if (!origin) {
      if (body && !was_held) {
        recovery_.begin(*body);
      } else if (body && recovery_.observe(*body, adjacent_local)) {
        // 两个锚点成对重置，恢复拍原样发布上一指令，接合高度参考继续沿用。
        compensation_hand_ = table_from_umi_anchor_ = table_from_umi;
        compensation_tcp_ = path_tcp_ = previous_.base_from_tcp;
        previous_ns_ = now_ns;
        retreat_rad_ = 0;
        hold_since_ns_ = 0;
        can_confirm_ = false;
        recovery_.reset_history();
        recovery_.accept(*body);
        return previous_;
      }
      auto held = previous_;  // 已检查反馈和视觉有效期，保持关节和夹爪。
      held.tracker_hold = true;
      return held;
    }
    if (was_held) {recovery_.reset_history();}
    from = *origin;
  }
  auto goal = relative_tcp(base_rotation_table_, from, path_tcp_,
    table_from_umi, translation_scale_);
  if (large && !tracker_time_s) {
    checked_inverse(goal, "无采样时刻的整步");
  }
  compensate_return(from, table_from_umi, goal);
  if (large && tracker_time_s) {
    const auto &start = path_tcp_;  // 只对可信快动作限制候选路径长度。
    const double distance = (goal.translation() - start.translation()).norm();
    const double angle = Eigen::Quaterniond(start.linear()).angularDistance(
      Eigen::Quaterniond(goal.linear()));
    const double ratio = std::max({1.0, distance / kPreviewDistanceM, angle / kPreviewAngleRad});
    goal = interpolate_tcp(start, goal, 1.0 / ratio);
  }

  // 迟到一拍仍最多按一个正常周期前进。
  const double dt = std::clamp(now_ns - previous_ns_, int64_t{0}, limits_.command_period_ns) * 1e-9;
  auto planned = plan_step(goal, measured_rad, dt);  // 通过检查的指令和插值路径点。
  auto &command = planned.command;  // 与本拍路径点一起提交的关节及夹爪目标。
  if (gripper_problem(vision, now_ns).empty()) {
    const double step = limits_.gripper_slew_per_s * dt;
    command.gripper_opening += std::clamp(*vision.opening - command.gripper_opening, -step, step);
  }
  // 仅接受本拍通过试算的路径进度，停手或保持后不追发剩余运动。
  table_from_umi_anchor_ = table_from_umi;
  path_tcp_ = planned.path_tcp;
  retreat_rad_ = planned.retreat_rad;
  previous_ns_ = now_ns;
  if (body) {recovery_.accept(*body);}
  previous_ = command;
  return command;
}
}  // namespace umi_teleop
