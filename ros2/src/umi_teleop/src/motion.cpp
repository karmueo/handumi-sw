/**
 * @file motion.cpp
 * @brief 相对位姿映射、逆解验回及关节和夹爪的运动约束。
 */
#include "motion.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace umi_teleop
{
namespace
{
constexpr double kPreviewDistanceM = 0.03;  ///< 仅对单拍不超过 30 mm 的输入预判边界。
constexpr double kPreviewAngleRad = 0.10;  ///< 单拍转角预判范围，单位 rad。
constexpr double kPreviewFraction = 0.125;  ///< 用输入的八分之一估计局部关节变化。
constexpr double kHoldMarginRad = 0.002;  ///< 进入保持的剩余角度，单位 rad。
constexpr double kRetreatRad = 0.0008;  ///< 退出保持所需的反向关节量，单位 rad。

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

MotionCommand RelativeMotion::engage(const Eigen::Isometry3d &table_from_umi,
  const Joints &measured_rad, double measured_gripper, const GripperVision &vision, int64_t now_ns)
{
  if (const auto problem = gripper_problem(vision, now_ns); !problem.empty()) {
    throw MotionRejected(problem);
  }
  if (!std::isfinite(measured_gripper) || measured_gripper < 0.0 || measured_gripper > 1.0) {
    throw MotionRejected("Dex1-1 实测开度无效");
  }
  initial_tcp_ = actual_tcp(measured_rad);
  initial_umi_ = table_from_umi;
  table_from_umi_anchor_ = table_from_umi;
  reference_rad_ = measured_rad;
  retreat_rad_ = 0.0;
  previous_ = {measured_rad, measured_gripper, initial_tcp_};
  previous_ns_ = now_ns;
  return previous_;
}

Joints RelativeMotion::checked_inverse(const Eigen::Isometry3d &target_tcp) const
{
  const Eigen::Isometry3d target_flange = target_tcp * flange_from_tcp_.inverse();
  const auto solution = kinematics_.inverse(target_flange, reference_rad_);  // 以已验算的参考为种子。
  if (!solution) {
    throw MotionRejected("法兰逆解失败，joint4 参考角 " +
      std::to_string(reference_rad_[3]) + " rad");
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
    throw MotionRejected("逆解的法兰位姿验回超差");
  }

  for (size_t i = 0; i < solution->size(); ++i) {
    const double jump = std::abs((*solution)[i] - reference_rad_[i]);  // 单拍逆解变化，单位 rad。
    if (jump > limits_.max_ik_jump_rad) {
      const double delta = std::abs((*solution)[i] - previous_.joint_rad[i]);  // 相对上次指令。
      throw MotionRejected("逆解发生关节跳变，joint" + std::to_string(i + 1) +
        " 与上一拍参考相差 " + std::to_string(jump) +
        " rad，上限 " + std::to_string(limits_.max_ik_jump_rad) +
        " rad，与上次指令相差 " + std::to_string(delta) +
        " rad，参考角 " + std::to_string(reference_rad_[i]) +
        " rad，逆解角 " + std::to_string((*solution)[i]) + " rad");
    }
  }
  return *solution;
}

void RelativeMotion::compensate_return(
  const Eigen::Isometry3d &table_from_umi, Eigen::Isometry3d &target_tcp) const
{
  const auto &hand = table_from_umi_anchor_;  // 上一拍手持尖端在桌面系的位姿。
  const auto &robot = previous_.base_from_tcp;  // 上一拍保留的机器人目标。
  const auto &axes = base_rotation_table_;  // 桌面方向到机器人底座的旋转。
  // 去程和回程均按机器人侧请求位移计算，避免把低倍率误判为丢弃行程。
  const Eigen::Vector3d move =
    translation_scale_ * (table_from_umi.translation() - hand.translation());  // 本拍请求，m。
  const auto turn = rotation_vector(table_from_umi.linear() * hand.linear().transpose());  // 本拍转角。
  const auto drop_m = dropped_return(
    translation_scale_ * (hand.translation() - initial_umi_.translation()),
    axes.transpose() * (robot.translation() - initial_tcp_.translation()), move);  // 多余回程，m。
  const auto drop_rad = dropped_return(
    rotation_vector(hand.linear() * initial_umi_.linear().transpose()),
    axes.transpose() * rotation_vector(robot.linear() * initial_tcp_.linear().transpose()),
    turn);  // 用桌面轴比较相对接合姿态的转角，仅扣除已丢弃的转动。
  if (drop_m.isZero(1e-9) && drop_rad.isZero(1e-9)) {
    return;
  }
  if (move.norm() > kPreviewDistanceM || turn.norm() > kPreviewAngleRad) {
    // 大幅输入先按原始请求校验，避免回程折算掩盖追踪跳变。
    checked_inverse(target_tcp);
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

Joints RelativeMotion::plan_target(
  Eigen::Isometry3d &target_tcp, int &held_joint, double &retreat_rad) const
{
  const auto &start = previous_.base_from_tcp;  // 上一拍已接受的参考，不含已丢弃的位移。
  const double distance = (target_tcp.translation() - start.translation()).norm();  // 单拍米数。
  const double rotation = Eigen::Quaterniond(start.linear()).angularDistance(
    Eigen::Quaterniond(target_tcp.linear()));  // 单拍转角，单位 rad。
  held_joint = 0;
  retreat_rad = 0.0;
  // 固定已发关节角，并清除此前参考仍待执行的运动。
  const auto hold = [&](int joint) {
      held_joint = joint;
      target_tcp = actual_tcp(previous_.joint_rad);
      return previous_.joint_rad;
    };
  // 小幅反向运动可以分多拍超过滞回阈值。只累计方向证据，恢复后仍只走当拍增量。
  const auto still_held = [&](const Joints &angles, double fraction) {
      if (previous_.held_joint == 0) {
        return false;
      }
      const size_t i = std::abs(previous_.held_joint) - 1;  // 上一拍受阻的关节下标。
      const double sign = previous_.held_joint > 0 ? 1.0 : -1.0;  // 受阻方向。
      const double retreat = sign * (reference_rad_[i] - angles[i]) / fraction;  // 回撤为正。
      if (retreat_rad_ + retreat < kRetreatRad) {
        retreat_rad = std::max(0.0, retreat_rad_ + retreat);
        return true;
      }
      return false;
    };
  bool near_limit = previous_.held_joint != 0;  // 接近余量区才额外求一次局部逆解。
  for (size_t i = 0; i < reference_rad_.size(); ++i) {
    const double angle = reference_rad_[i];  // 上次参考角，单位 rad。
    if (std::min(available_angle(limits_, i, angle, 1), available_angle(limits_, i, angle, -1))
      < 2 * limits_.max_ik_jump_rad)
    {
      near_limit = true;
      break;
    }
  }

  // 仅对短距离连续输入预判。异常的大幅输入必须原样通过跳变检查，不能切碎后放行。
  if (near_limit && distance <= kPreviewDistanceM && rotation <= kPreviewAngleRad) {
    const Joints probe = checked_inverse(
      interpolate_tcp(start, target_tcp, kPreviewFraction));  // 试算短步的关节变化。
    if (still_held(probe, kPreviewFraction)) {
      return hold(previous_.held_joint);
    }
    double scale = 1.0;  // 平移和旋转使用共同进度，防止姿态改变时工具尖端偏离路径。
    for (size_t i = 0; i < probe.size(); ++i) {
      const double delta = probe[i] - reference_rad_[i];  // 局部关节增量。
      const int joint = static_cast<int>(i + 1);  // 用户可见的关节编号。
      if (std::abs(delta) < 1e-7) {
        continue;
      }
      const double room = available_angle(limits_, i, reference_rad_[i], delta);  // 余量，rad。
      if (room <= kHoldMarginRad) {
        return hold(delta > 0 ? joint : -joint);
      }
      // 最多使用余量的一半，给非线性逆解保留空间。最终目标仍须重新验算。
      const double allowed = 0.5 * std::min(room, limits_.max_ik_jump_rad);  // 预判步长，rad。
      scale = std::min(scale, kPreviewFraction * allowed / std::abs(delta));
    }
    if (scale < 1.0) {
      target_tcp = interpolate_tcp(start, target_tcp, scale);
    }
  }
  const Joints solution = checked_inverse(target_tcp);  // 完整校验实际采用的目标。
  if (still_held(solution, 1.0)) {
    return hold(previous_.held_joint);
  }
  for (size_t i = 0; i < solution.size(); ++i) {
    const double delta = solution[i] - reference_rad_[i];  // 复核非线性逆解是否仍有余量。
    if (std::abs(delta) > 1e-7 &&
      std::abs(delta) > available_angle(limits_, i, reference_rad_[i], delta))
    {
      return hold(static_cast<int>(i + 1) * (delta > 0 ? 1 : -1));
    }
  }
  return solution;
}

void RelativeMotion::check_direction(const MotionCommand &command) const
{
  // 必须比较两条指令的正解，不能把执行器本身的跟随延迟算成规划位移。
  const auto start = actual_tcp(previous_.joint_rad);  // 上一指令对应的 TCP。
  const auto end = actual_tcp(command.joint_rad);  // 本拍限速后的 TCP。
  const Eigen::Vector3d goal = command.base_from_tcp.translation() - start.translation();  // 目标位移，m。
  const Eigen::Vector3d step = end.translation() - start.translation();  // 实际指令位移，m。
  const Eigen::Vector3d up = base_rotation_table_.col(2);  // 桌面正 Z 在基座系中的方向。
  const double goal_z = up.dot(goal);  // 剩余目标高度，单位 m。
  const double step_z = up.dot(step);  // 预计本拍高度变化，单位 m。
  constexpr double tolerance = 0.0001;  // 忽略 0.1 mm 内的浮点与逆解微小残差。
  if (!step.allFinite() || !goal.allFinite() ||
    (goal.norm() > tolerance && step.dot(goal) < -tolerance * goal.norm()) ||
    (std::abs(goal_z) > tolerance && std::abs(step_z) > tolerance && goal_z * step_z < 0.0))
  {
    throw MotionRejected("限速后 TCP 方向异常，目标高度差 " + std::to_string(goal_z * 1000) +
      " mm，待发高度变化 " + std::to_string(step_z * 1000) + " mm");
  }
}

MotionCommand RelativeMotion::advance(const Eigen::Isometry3d &table_from_umi,
  const Joints &measured_rad, const GripperVision &vision, int64_t now_ns)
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

  MotionCommand command = previous_;  // 漏检时保留上次实际发布的夹爪开度。
  command.base_from_tcp = relative_tcp(
    base_rotation_table_, table_from_umi_anchor_, previous_.base_from_tcp, table_from_umi,
    translation_scale_);
  compensate_return(table_from_umi, command.base_from_tcp);
  double retreat_rad = 0.0;  // 所有检查通过后再提交保持状态。
  const Joints solution = plan_target(command.base_from_tcp, command.held_joint, retreat_rad);

  // 迟到一拍时最多按正常周期前进一步，避免调度停顿后追赶。
  const double dt = std::clamp(now_ns - previous_ns_, int64_t{0}, limits_.command_period_ns) * 1e-9;
  Joints steps{};  // 保存完整逆解增量，单位 rad。逐轴截断会改变末端运动方向。
  double speed_scale = 1.0;  // 由最慢到达目标的轴决定七轴共同进度。
  double tracking_scale = 1.0;  // 跟随滞后时进一步同比减速。
  for (size_t index = 0; index < command.joint_rad.size(); ++index) {
    const double delta_rad = solution[index] - previous_.joint_rad[index];  // 到指令的距离。
    const double step_rad = limits_.velocity_rad_s[index] * dt;  // 本周期最大步长。
    steps[index] = delta_rad;
    if (std::abs(delta_rad) > step_rad) {
      speed_scale = std::min(speed_scale, step_rad / std::abs(delta_rad));
    }
    const double lead = previous_.joint_rad[index] - measured_rad[index];  // 有符号领先量。
    if (lead * steps[index] > 0.0) {
      // 偏差超过上限的一半才减速。保留非零比例，避免持续卡滞被无限逼近上限掩盖。
      const double remaining = 1.0 - std::abs(lead) / limits_.max_tracking_error_rad;
      tracking_scale = std::min(tracking_scale, std::clamp(2.0 * remaining, 0.25, 1.0));
    }
  }
  for (size_t index = 0; index < steps.size(); ++index) {
    command.joint_rad[index] += speed_scale * tracking_scale * steps[index];
  }
  check_tracking(measured_rad, command.joint_rad, limits_.max_tracking_error_rad, true);
  check_direction(command);
  if (gripper_problem(vision, now_ns).empty()) {
    const double step = limits_.gripper_slew_per_s * dt;
    command.gripper_opening += std::clamp(*vision.opening - command.gripper_opening, -step, step);
  }
  // 以本拍实际可发位置为起点，七轴同比截短未执行的位移，避免停手后长时间追赶。
  const double horizon_s = 2.0 * limits_.command_period_ns * 1e-9;  // 两个正常周期，单位秒。
  double keep = 1.0;  // 保留的剩余位移比例。
  for (size_t i = 0; i < steps.size(); ++i) {
    const double residual = std::abs(solution[i] - command.joint_rad[i]);  // 剩余弧度。
    const double bound = limits_.velocity_rad_s[i] * horizon_s;  // 该轴积压上限，单位 rad。
    if (residual > bound) {
      keep = std::min(keep, bound / residual);
    }
  }
  Joints reference = solution;  // 未截短时保留原始逆解。
  if (keep < 1.0) {
    for (size_t i = 0; i < reference.size(); ++i) {
      reference[i] = command.joint_rad[i] + keep * (reference[i] - command.joint_rad[i]);
    }
    // 以截短关节对应的 TCP 和当前手持位姿重新建立映射，丢弃的位移不在下一拍补发。
    command.base_from_tcp = actual_tcp(reference);
  }
  // 每一拍都以已接受的目标和当前手持位姿为新锚点，不积压减速或保持期间的位移。
  table_from_umi_anchor_ = table_from_umi;
  retreat_rad_ = retreat_rad;
  reference_rad_ = reference;
  previous_ns_ = now_ns;
  previous_ = command;
  return command;
}
}  // namespace umi_teleop
