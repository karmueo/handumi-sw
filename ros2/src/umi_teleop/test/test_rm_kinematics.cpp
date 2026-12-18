/**
 * @file test_rm_kinematics.cpp
 * @brief 使用本机 SDK 离线验证 RM75B 法兰正逆解及弧度接口。
 */
#include "control.hpp"
#include "hardware.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

namespace umi_teleop
{
namespace
{
TEST(RmKinematics, InverseRecoversNearbyFlangePoseWithoutConnectingToRobot)
{
  Rm75Kinematics solver;
  const Joints joints{0.21, -0.4, -0.31, 1.25, 0.2, 0.79, 0.53};  // 非奇异姿态，单位弧度。
  Joints seed = joints;  // 模拟前一周期的关节指令。
  seed[0] += 0.01;
  seed[3] -= 0.01;
  const auto flange = solver.forward(joints);
  // 用仓库 URDF 的 base_link → Link7 链独立计算的参考位姿。
  const Eigen::Vector3d reference_position(0.204290714, -0.038689225, 0.602805468);
  const Eigen::Quaterniond reference_orientation(0.621785875, 0.258822136, 0.679794549, 0.290297775);
  EXPECT_LT((flange.translation() - reference_position).norm(), 1e-4);
  EXPECT_LT(Eigen::Quaterniond(flange.linear()).angularDistance(reference_orientation), 1e-4);
  const auto solution = solver.inverse(flange, seed);
  ASSERT_TRUE(solution.has_value());
  const auto reconstructed = solver.forward(*solution);
  EXPECT_LT((reconstructed.translation() - flange.translation()).norm(), 0.003);
  EXPECT_LT(Eigen::Quaterniond(reconstructed.linear()).angularDistance(
    Eigen::Quaterniond(flange.linear())), 0.03);
  for (size_t index = 0; index < seed.size(); ++index) {
    EXPECT_NEAR((*solution)[index], seed[index], 0.15);
  }
}

/** @brief 返回离线测试用的 RM75B 关节范围和 50 Hz 遥操限制。 */
MotionLimits rm_test_limits()
{
  MotionLimits limits{};  // 角度和速度分别以 rad、rad/s 表示。
  limits.upper_rad = {3.1, 2.268, 3.1, 2.355, 3.1, 2.233, 6.28};
  for (size_t i = 0; i < limits.upper_rad.size(); ++i) {
    limits.lower_rad[i] = -limits.upper_rad[i];
  }
  limits.velocity_rad_s.fill(1.0);
  limits.max_ik_jump_rad = 0.15;
  limits.max_tracking_error_rad = 0.20;
  limits.max_fk_position_m = 0.003;
  limits.max_fk_angle_rad = 0.03;
  limits.command_period_ns = 20'000'000;
  limits.gripper_fresh_ns = 100'000'000;
  limits.gripper_loss_ns = 500'000'000;
  return limits;
}

/** @brief 使用相同的离线 RM75B 运动学输入验证两种控制周期。 */
class RmControlPeriod : public testing::TestWithParam<ControlMode> {};

/** @brief 验证第四轴带动 TCP 快速移动时限速、同向和停手不补发。 */
TEST_P(RmControlPeriod, ContinuousJointFourMotionDropsExcessWithoutFalseJump)
{
  Rm75Kinematics solver;  // 仅使用 SDK 离线运动学。
  auto limits = rm_test_limits();  // 模拟两种模式下相同的单轴速度限制。
  limits.command_period_ns = GetParam().period_ns();
  RelativeMotion controller(
    solver, limits, Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  Joints input{0.21, -0.4, -0.31, 1.25, 0.2, 0.79, 0.53};  // 用正解构造手持输入。
  Joints measured = input;  // 反馈完全跟随上一拍指令，以隔离逆解和限速的影响。
  int64_t now = 1'000'000'000;  // 模拟单调时间，单位 ns。
  auto hand = solver.forward(input);  // 以相同姿态模拟手持的初始 TCP。
  auto issued = controller.engage(hand, measured, 0.2, {now, now, 0.2}, now);
  for (int tick = 1; tick <= 24; ++tick) {
    SCOPED_TRACE(tick);
    now += limits.command_period_ns;
    input[3] = 1.25 + 0.04 * std::min(tick, 12);
    const auto next_hand = solver.forward(input);  // 根据虚拟关节位置生成下一手持位姿。
    const auto command = controller.advance(
      next_hand, measured, {now, now, 0.2}, now);
    for (size_t i = 0; i < measured.size(); ++i) {
      EXPECT_LE(std::abs(command.joint_rad[i] - measured[i]), limits.command_period_ns * 1e-9 + 1e-6);
    }
    const auto tcp = controller.actual_tcp(command.joint_rad);  // 以 SDK 正解检查指令位姿。
    EXPECT_TRUE(command.base_from_tcp.matrix().isApprox(tcp.matrix(), 1e-9));
    if (tick <= 12) {
      const Eigen::Vector3d requested = next_hand.translation() - hand.translation();  // 手持增量，m。
      const Eigen::Vector3d step = tcp.translation() - issued.base_from_tcp.translation();  // 指令增量，m。
      EXPECT_GT(step.dot(requested), 0.0);
      EXPECT_GT(command.joint_rad[3], measured[3]);
    } else {
      EXPECT_EQ(command.joint_rad, measured);
    }
    measured = command.joint_rad;
    issued = command;
    hand = next_hand;
  }
}

INSTANTIATE_TEST_SUITE_P(FollowModes, RmControlPeriod,
  testing::Values(ControlMode::parse("low_50hz"), ControlMode::parse("high_100hz")));

/** @brief 用 SDK 正解产生连续快转腕，验证首拍保持、后续七轴限速及停手不补发。 */
TEST(RmKinematics, ConfirmedFastWristRotationFollowsWithJointBudget)
{
  Rm75Kinematics solver;  // 厂商离线运动学。
  const auto limits = rm_test_limits();  // 50 Hz 和 1 rad/s 的单轴限速。
  RelativeMotion controller(solver, limits, Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  Joints input{0.21, -0.4, -0.31, 1.25, 0.2, 0.79, 0.53};  // 手持运动对应的虚拟关节角。
  int64_t now = 1'000'000'000;  // 控制单调时间，单位 ns。
  auto issued = controller.engage(solver.forward(input), input, 0.2, {now, now, 0.2}, now, 1.0);
  for (int tick = 1; tick <= 5; ++tick) {
    now += limits.command_period_ns;
    if (tick < 5) {
      input[6] += 0.16;
    }
    const auto next = controller.advance(solver.forward(input), issued.joint_rad,
      {now, now, 0.2}, now, 1.0 + tick * 0.020);  // 独立设备样本连续绕腕旋转。
    EXPECT_EQ(next.tracker_hold, tick == 1);
    if (tick == 1 || tick == 5) {
      EXPECT_EQ(next.joint_rad, issued.joint_rad);
    } else {
      EXPECT_GT(next.joint_rad[6], issued.joint_rad[6]);
      for (size_t joint = 0; joint < input.size(); ++joint) {
        EXPECT_LE(std::abs(next.joint_rad[joint] - issued.joint_rad[joint]), 0.020001);
      }
    }
    issued = next;
  }
}

/** @brief 连续斜向快抬截短后，靠近肘部边界时还能试算更小的步长。 */
TEST(RmKinematics, ConfirmedFastLiftUsesLocalPreviewNearElbowLimit)
{
  Rm75Kinematics solver;  // 厂商离线运动学。
  const auto limits = rm_test_limits();  // 采用 50 Hz、1 rad/s 的控制限制。
  auto tool = Eigen::Isometry3d::Identity();  // 带夹爪的工具外参，平移单位 m。
  tool.translation().z() = 0.227;
  RelativeMotion controller(solver, limits, Eigen::Matrix3d::Identity(), tool);
  const Joints measured{0.0, 0.349, 0.0, 0.50, 0.0, 1.57, 1.57};  // 肘部靠近伸直边界，单位 rad。
  auto hand = Eigen::Isometry3d::Identity();  // 桌面系手持 TCP。
  const Eigen::Vector3d direction = Eigen::Vector3d(-0.3, -0.3, 1.0).normalized();  // 斜向上抬的单位向量。
  int64_t now = 1'000'000'000;  // 控制单调时间，单位 ns。
  const auto start = controller.engage(hand, measured, 0.2, {now, now, 0.2}, now, 1.0);  // 接合指令。
  hand.translation() += 0.05 * direction;
  now += limits.command_period_ns;
  const auto held = controller.advance(hand, measured, {now, now, 0.2}, now, 1.020);  // 首拍等待确认。
  ASSERT_TRUE(held.tracker_hold);
  ASSERT_EQ(held.joint_rad, measured);

  hand.translation() += 0.05 * direction;
  now += limits.command_period_ns;
  const auto step = controller.advance(hand, measured, {now, now, 0.2}, now, 1.040);  // 第二拍确认快抬。
  EXPECT_FALSE(step.tracker_hold);
  EXPECT_EQ(step.held_joint, 0);
  const Eigen::Vector3d moved =
    step.base_from_tcp.translation() - start.base_from_tcp.translation();  // 指令 TCP 位移，单位 m。
  EXPECT_GT(moved.dot(direction), 0.0);
  EXPECT_LT(moved.norm(), 0.03);
  for (size_t joint = 0; joint < measured.size(); ++joint) {
    EXPECT_LE(std::abs(step.joint_rad[joint] - measured[joint]), 0.020001);
  }
}

/** @brief 回放纯 Y 轴往返，检查横向和高度偏差并验证停手后保持。 */
TEST(RmKinematics, RepeatedHorizontalMotionDoesNotAccumulateTcpDrift)
{
  Rm75Kinematics solver;  // 厂商离线运动学。
  const auto limits = rm_test_limits();  // 采用 50 Hz、1 rad/s 的控制限制。
  auto tool = Eigen::Isometry3d::Identity();  // 带夹爪的工具外参，平移单位 m。
  tool.translation().z() = 0.227;
  RelativeMotion controller(solver, limits, Eigen::Matrix3d::Identity(), tool);
  const Joints measured{0.21, -0.4, -0.31, 0.65, 0.2, 0.79, 0.53};  // 初始关节角，单位 rad。
  auto hand = Eigen::Isometry3d::Identity();  // 桌面系手持 TCP。
  int64_t now = 1'000'000'000;  // 控制单调时间，单位 ns。
  auto issued = controller.engage(hand, measured, 0.2, {now, now, 0.2}, now, 1.0);  // 最近一次下发指令。
  const Eigen::Vector3d origin = issued.base_from_tcp.translation();  // 接合时机器人 TCP，单位 m。
  constexpr int ticks_per_round_trip = 40;  // 每次往返包含两个各 20 拍的行程。
  double max_x_m = 0.0;  // 累计观测到的最大横向偏差，单位 m。
  double max_z_m = 0.0;  // 累计观测到的最大高度偏差，单位 m。
  double max_y_m = 0.0;  // 沿请求方向的最大位移，单位 m。
  for (int tick = 1; tick <= 20 * ticks_per_round_trip; ++tick) {
    SCOPED_TRACE(tick);
    const int phase = tick % ticks_per_round_trip;  // 当前往返内的帧号。
    hand.translation().y() = 0.004 * std::min(phase, ticks_per_round_trip - phase);
    now += limits.command_period_ns;
    issued = controller.advance(hand, issued.joint_rad, {now, now, 0.2}, now, now * 1e-9);
    const auto tcp = controller.actual_tcp(issued.joint_rad);  // 以关节指令正解核对位移。
    const Eigen::Vector3d moved = tcp.translation() - origin;  // 相对接合点的实际指令位移，单位 m。
    max_x_m = std::max(max_x_m, std::abs(moved.x()));
    max_z_m = std::max(max_z_m, std::abs(moved.z()));
    max_y_m = std::max(max_y_m, moved.y());
  }
  EXPECT_GT(max_y_m, 0.02);
  EXPECT_LT(max_x_m, 0.001);
  EXPECT_LT(max_z_m, 0.001);

  now += limits.command_period_ns;
  const auto still = controller.advance(hand, issued.joint_rad, {now, now, 0.2}, now, now * 1e-9);  // 停手指令。
  EXPECT_EQ(still.joint_rad, issued.joint_rad);
}

/** @brief 验证肘部接近伸直时上抬不会反向，保持后放回也不会多走被丢弃的行程。 */
TEST(RmKinematics, LiftSlowsAndHoldsAtElbowThenRetreatsWithoutDiving)
{
  Rm75Kinematics solver;  // 无网络连接的厂商运动学。
  const auto limits = rm_test_limits();  // 采用与真机相同的角度保护。
  auto tool = Eigen::Isometry3d::Identity();  // 模拟带夹爪的长工具，平移单位 m。
  tool.translation().z() = 0.227;
  RelativeMotion controller(solver, limits, Eigen::Matrix3d::Identity(), tool);
  Joints measured{0, 0.349, 0, 0.65, 0, 1.57, 1.57};  // 初始肘角较小，抬升行程受限。
  auto umi = Eigen::Isometry3d::Identity();  // 手持尖端只沿桌面 Z 轴平移。
  int64_t now = 1'000'000'000;  // 模拟单调时钟，单位 ns。
  const auto start = controller.engage(umi, measured, 0.2, {now, now, 0.2}, now);
  double height = 0.0;  // 上一拍已发 TCP 相对接合点的高度，单位 m。
  bool held = false;  // 确认确实触发了边界保持。
  bool resumed = false;  // 确认回撤后恢复跟随。
  for (int tick = 1; tick <= 116; ++tick) {
    SCOPED_TRACE(tick);
    now += limits.command_period_ns;
    // 上抬 100 mm，静止 8 拍，按原路返回再静止 8 拍。
    umi.translation().z() = 0.002 * std::clamp(std::min(tick, 108 - tick), 0, 50);
    const auto command = controller.advance(umi, measured, {now, now, 0.2}, now);
    const double next = controller.actual_tcp(command.joint_rad).translation().z() -
      start.base_from_tcp.translation().z();  // 用限速指令的正解核对真实规划方向。
    for (size_t i = 0; i < measured.size(); ++i) {
      EXPECT_LE(std::abs(command.joint_rad[i] - measured[i]), 0.020001);
    }
    EXPECT_GE(command.joint_rad[3], limits.elbow_margin_rad);
    EXPECT_GE(next, -0.001);
    if (tick <= 58) {
      EXPECT_GE(next, height - 0.0001);
      if (command.held_joint != 0 || held) {
        EXPECT_EQ(command.held_joint, -4);
        EXPECT_EQ(command.joint_rad, measured);
        EXPECT_GT(next, 0.01);
        held = true;
      }
    } else if (held && command.held_joint == 0 && next < height) {
      resumed = true;
    }
    measured = command.joint_rad;
    height = next;
  }
  EXPECT_TRUE(held);
  EXPECT_TRUE(resumed);
  EXPECT_NEAR(height, 0.0, 0.001);
}

}  // namespace
}  // namespace umi_teleop
