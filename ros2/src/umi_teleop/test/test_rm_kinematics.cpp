/**
 * @file test_rm_kinematics.cpp
 * @brief 使用本机 SDK 离线验证 RM75B 法兰正逆解及弧度接口。
 */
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

/** @brief 用离线 SDK 复现第四轴连续快于指令限速，停手后只保留两拍位移。 */
TEST(RmKinematics, ContinuousJointFourMotionDropsExcessWithoutFalseJump)
{
  Rm75Kinematics solver;  // 仅使用 SDK 离线运动学。
  const auto limits = rm_test_limits();  // 模拟 50 Hz、1 rad/s 的遥操限制。
  RelativeMotion controller(
    solver, limits, Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  Joints input{0.21, -0.4, -0.31, 1.25, 0.2, 0.79, 0.53};  // 用正解构造手持输入。
  Joints measured = input;  // 反馈完全跟随上一拍指令，以隔离逆解和限速的影响。
  int64_t now = 1'000'000'000;  // 模拟单调时间，单位 ns。
  controller.engage(solver.forward(input), measured, 0.2, {now, now, 0.2}, now);
  for (int tick = 1; tick <= 24; ++tick) {
    now += limits.command_period_ns;
    input[3] = 1.25 + 0.04 * std::min(tick, 12);
    const auto command = controller.advance(
      solver.forward(input), measured, {now, now, 0.2}, now);
    for (size_t i = 0; i < measured.size(); ++i) {
      EXPECT_LE(std::abs(command.joint_rad[i] - measured[i]), 0.020001);
    }
    measured = command.joint_rad;
    EXPECT_NEAR(measured[3], 1.25 + 0.02 * std::min(tick, 14), 1e-4);
  }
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
