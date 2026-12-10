/**
 * @file test_motion.cpp
 * @brief 不使用 ROS 或实机验证相对映射、IK 约束与夹爪漏检边界。
 */
#include "motion.hpp"
#include "stop_sequence.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace umi_teleop
{
namespace
{
constexpr int64_t kMs = 1'000'000;  ///< 一毫秒对应的纳秒数。
constexpr int64_t kStart = 1'000 * kMs;  ///< 模拟接合的单调时钟时刻。

/** @brief 用第一、二关节分别表示法兰 X 位置和绕 Z 的转角，独立验证控制约束。 */
class StubKinematics final : public Kinematics
{
public:
  /** @brief 将模拟关节映射为 X 轴米制位置和 Z 轴旋转。 */
  Eigen::Isometry3d forward(const Joints &joint_rad) const override
  {
    Eigen::Isometry3d flange = Eigen::Isometry3d::Identity();  // 模拟的法兰位姿。
    flange.translation().x() = joint_rad.front() + bias;
    flange.linear() = Eigen::AngleAxisd(joint_rad[1], Eigen::Vector3d::UnitZ()).toRotationMatrix();
    if (reversed_step && joint_rad.front() > 0.0 && joint_rad.front() < 0.03) {
      flange.translation().x() *= -1.0;
    }
    return flange;
  }

  /** @brief 模拟成功或失败的目标法兰逆解。 */
  std::optional<Joints> inverse(const Eigen::Isometry3d &pose, const Joints &seed) const override
  {
    if (reject) {
      return std::nullopt;
    }
    Joints solution = seed;  // 使用本次种子确保不擅自改变无关轴。
    solution.front() = pose.translation().x();
    solution[1] = std::atan2(pose.linear()(1, 0), pose.linear()(0, 0));
    solution.back() += jump;
    return solution;
  }

  bool reject{false};  ///< 模拟目标不可达。
  double bias{0.0};  ///< 模拟逆解验回平移误差。
  double jump{0.0};  ///< 模拟冗余关节发生跳变。
  bool reversed_step{false};  ///< 完整目标正确，但靠近起点的中间指令会反向。
};

/** @brief 创建用于测试的限速和失效判定阈值。 */
MotionLimits test_limits()
{
  MotionLimits limits{};  // 单轴不超过 1 rad/s，漏检超过 500 ms 拒绝运动。
  limits.lower_rad.fill(-1.0);
  limits.upper_rad.fill(1.0);
  limits.velocity_rad_s.fill(1.0);
  limits.max_ik_jump_rad = 0.15;
  limits.max_tracking_error_rad = 0.2;
  limits.max_fk_position_m = 0.003;
  limits.max_fk_angle_rad = 0.03;
  limits.gripper_slew_per_s = 2.0;
  limits.gripper_fresh_ns = 100 * kMs;
  limits.gripper_loss_ns = 500 * kMs;
  limits.command_period_ns = 20 * kMs;
  return limits;
}

TEST(Motion, RelativeTranslationAndRotationUseCalibratedTableAxes)
{
  const Eigen::Matrix3d base_rotation_table =
    Eigen::AngleAxisd(1.5707963267948966, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  Eigen::Isometry3d anchor_umi = Eigen::Isometry3d::Identity();  // 持握方向故意不与底座对齐。
  anchor_umi.rotate(Eigen::AngleAxisd(0.8, Eigen::Vector3d::UnitY()));
  anchor_umi.translation() = Eigen::Vector3d(1, 2, 3);
  Eigen::Isometry3d anchor_robot = Eigen::Isometry3d::Identity();  // 机器人实测位置。
  anchor_robot.translation() = Eigen::Vector3d(0.1, 0.2, 0.3);
  const auto anchor = relative_tcp(base_rotation_table, anchor_umi, anchor_robot, anchor_umi);
  EXPECT_TRUE(anchor.isApprox(anchor_robot));
  Eigen::Isometry3d moving_umi = anchor_umi;  // 在桌面系 X 平移，并围绕桌面 X 转动。
  moving_umi.translation().x() += 0.05;
  moving_umi.linear() = Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitX()) * anchor_umi.linear();
  const auto moved = relative_tcp(base_rotation_table, anchor_umi, anchor_robot, moving_umi);
  EXPECT_TRUE(moved.translation().isApprox(Eigen::Vector3d(0.1, 0.25, 0.3)));
  EXPECT_TRUE(moved.linear().isApprox(
    Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitY()).toRotationMatrix()));
  moving_umi.translation() += Eigen::Vector3d(0.0, -0.02, 0.03);
  const auto scaled = relative_tcp(
    base_rotation_table, anchor_umi, anchor_robot, moving_umi, 2.0);  // 三轴等比例映射。
  EXPECT_TRUE(scaled.translation().isApprox(Eigen::Vector3d(0.14, 0.30, 0.36)));
  EXPECT_TRUE(scaled.linear().isApprox(moved.linear()));
}

/** @brief 以非零锚点往返 100 mm，验证不同倍率下的平移、姿态和夹爪开度。 */
TEST(Motion, TranslationScaleAppliesOnlyToRelativePosition)
{
  StubKinematics solver;  // 第一轴表示 X 坐标，第二轴表示绕 Z 的转角。
  for (double scale : {0.5, 1.0, 2.0}) {
    SCOPED_TRACE(scale);
    RelativeMotion controller(
      solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity(), scale);
    auto umi = Eigen::Isometry3d::Identity();  // 手持尖端与机器人起点不同。
    umi.translation().x() = 0.35;
    Joints measured{0.1};  // 每拍模拟机械臂到达上一次指令。
    const auto start = controller.engage(umi, measured, 0.2, {kStart, kStart, 0.2}, kStart);
    EXPECT_EQ(start.joint_rad, measured);
    for (int tick = 1; tick <= 40; ++tick) {
      const int64_t now = kStart + tick * 20 * kMs;  // 50 Hz 控制时钟。
      const double offset = 0.005 * std::min(tick, 40 - tick);  // 手持 X 位移，m。
      umi.translation().x() = 0.35 + offset;
      umi.linear() = Eigen::AngleAxisd(offset, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      const auto command = controller.advance(umi, measured, {now, now, 0.2 + offset}, now);
      EXPECT_NEAR(command.base_from_tcp.translation().x(), 0.1 + scale * offset, 1e-10);
      EXPECT_NEAR(command.joint_rad[0], 0.1 + scale * offset, 1e-10);
      EXPECT_NEAR(command.joint_rad[1], offset, 1e-10);
      EXPECT_NEAR(command.gripper_opening, 0.2 + offset, 1e-10);
      measured = command.joint_rad;
    }
  }
}

/** @brief 放大后仍检查逆解跳变，且回撤只抵消实际保留的行程。 */
TEST(Motion, ScaledTranslationRespectsJumpAndBacklogLimits)
{
  StubKinematics solver;  // 第一轴直接表示平移，便于核对丢弃量。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity(), 2.0);
  auto umi = Eigen::Isometry3d::Identity();  // 手持起点为零。
  const GripperVision vision{kStart, kStart, 0.2};  // 各拍均在有效期内。
  controller.engage(umi, {}, 0.2, vision, kStart);
  umi.translation().x() = 0.08;
  EXPECT_THROW(controller.advance(umi, {}, vision, kStart + 20 * kMs), MotionRejected);
  umi.translation().x() = 0.05;
  const auto out = controller.advance(umi, {}, vision, kStart + 40 * kMs);  // 请求 100 mm。
  EXPECT_NEAR(out.joint_rad[0], 0.02, 1e-10);
  EXPECT_NEAR(out.base_from_tcp.translation().x(), 0.06, 1e-10);
  umi.translation().x() = 0.025;
  const auto half = controller.advance(umi, out.joint_rad, vision, kStart + 60 * kMs);
  EXPECT_NEAR(half.base_from_tcp.translation().x(), 0.03, 1e-10);
  umi.translation().x() = 0.0;
  const auto back = controller.advance(umi, half.joint_rad, vision, kStart + 80 * kMs);
  EXPECT_NEAR(back.base_from_tcp.translation().x(), 0.0, 1e-10);
}

/** @brief 启动时拒绝反向、零和非有限的平移倍率。 */
TEST(Motion, RejectsInvalidTranslationScale)
{
  StubKinematics solver;  // 无需连接任何硬件。
  for (double scale : {0.0, -1.0, std::numeric_limits<double>::infinity(),
    std::numeric_limits<double>::quiet_NaN()})
  {
    EXPECT_THROW(RelativeMotion(solver, test_limits(), Eigen::Matrix3d::Identity(),
      Eigen::Isometry3d::Identity(), scale), std::invalid_argument);
  }
}

TEST(Motion, StartsFromFeedbackThenLimitsAppliedJointAndGripperCommands)
{
  StubKinematics solver;
  Eigen::Isometry3d tool = Eigen::Isometry3d::Identity();  // TCP 到法兰的固定偏移。
  tool.translation().x() = 0.12;
  RelativeMotion controller(solver, test_limits(), Eigen::Matrix3d::Identity(), tool);
  Joints measured{};  // 模拟开始时的关节反馈。
  measured.front() = 0.2;
  Eigen::Isometry3d umi = Eigen::Isometry3d::Identity();
  const GripperVision valid{kStart, kStart, 1.0};
  const auto initial = controller.engage(umi, measured, 0.2, valid, kStart);
  EXPECT_EQ(initial.joint_rad, measured);
  EXPECT_DOUBLE_EQ(initial.base_from_tcp.translation().x(), 0.32);
  EXPECT_DOUBLE_EQ(initial.gripper_opening, 0.2);
  umi.translation().x() = 0.1;
  const auto stepped = controller.advance(umi, measured, valid, kStart + 40 * kMs);
  EXPECT_DOUBLE_EQ(stepped.joint_rad[0], 0.22);
  // 限速后预览显示保留的目标，含两拍积压和工具偏移。
  EXPECT_DOUBLE_EQ(stepped.base_from_tcp.translation().x(), 0.22 + 0.04 + 0.12);
  EXPECT_DOUBLE_EQ(stepped.gripper_opening, 0.24);
}

/** @brief 桌面正 Z 对准基座 X 时，诊断仍区分手持、保留目标和实测三种高度。 */
TEST(Motion, ReportsRelativeTableHeightForEachPoseAndResetsAtEngagement)
{
  StubKinematics solver;  // 用关节一模拟桌面法向位移。
  const auto axes = Eigen::AngleAxisd(
    1.5707963267948966, Eigen::Vector3d::UnitY()).toRotationMatrix();  // 桌面转到底座。
  RelativeMotion controller(solver, test_limits(), axes, Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 手持接合位置高于桌面 0.2 m。
  umi.translation().z() = 0.2;
  Joints measured{0.1};  // 机器人初始位置与手持位置不同。
  const GripperVision vision{kStart, kStart, 0.2};  // 唯一控制周期内有效。
  controller.engage(umi, measured, 0.2, vision, kStart);
  umi.translation().z() += 0.1;
  controller.advance(umi, measured, vision, kStart + 20 * kMs);
  measured[0] -= 0.003;
  const auto actual = controller.actual_tcp(measured);  // 模拟实际向下偏移 3 mm。
  const auto dz = controller.height_changes(umi, actual);  // 保留的目标包含两拍积压。
  EXPECT_NEAR(dz.umi_mm, 100.0, 1e-8);
  EXPECT_NEAR(dz.target_mm, 60.0, 1e-8);
  EXPECT_NEAR(dz.actual_mm, -3.0, 1e-8);
  controller.engage(umi, measured, 0.2, vision, kStart + 40 * kMs);
  const auto reset = controller.height_changes(umi, actual);  // 接合后全部重新归零。
  EXPECT_DOUBLE_EQ(reset.umi_mm, 0.0);
  EXPECT_DOUBLE_EQ(reset.target_mm, 0.0);
  EXPECT_DOUBLE_EQ(reset.actual_mm, 0.0);
}

/** @brief 区分无帧、漏检、超龄与实测开度无效，保留 100 ms 的闭区间边界。 */
TEST(Motion, ReportsGripperReadinessAndKeepsFreshnessBoundary)
{
  StubKinematics solver;  // 用固定运动学隔离视觉判定。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  const GripperVision valid{kStart, kStart, 0.8};  // 有效的手持开度。
  const auto umi = Eigen::Isometry3d::Identity();  // 静止的手持位姿。
  EXPECT_EQ(controller.gripper_problem({}, kStart), "尚未收到手持夹爪视觉帧");
  EXPECT_EQ(controller.gripper_problem(valid, kStart - 1), "手持夹爪视觉时间戳超前");
  EXPECT_EQ(controller.gripper_problem({kStart, 0, std::nullopt}, kStart),
    "手持夹爪开度识别失败，请检查双 ArUco 标签");
  EXPECT_NO_THROW(controller.engage(umi, {}, 0.2, valid, kStart + 100 * kMs));
  EXPECT_EQ(controller.gripper_problem(valid, kStart + 100 * kMs + 1),
    "手持夹爪视觉超时，帧龄 101 ms，允许 100 ms");
  try {
    controller.engage(umi, {}, 0.2, valid, kStart + 132 * kMs);
    FAIL() << "超龄帧不应接合";
  } catch (const MotionRejected &error) {
    EXPECT_STREQ(error.what(), "手持夹爪视觉超时，帧龄 132 ms，允许 100 ms");
  }
  try {
    controller.engage(umi, {}, -1.0, valid, kStart);
    FAIL() << "无效夹爪反馈不应接合";
  } catch (const MotionRejected &error) {
    EXPECT_STREQ(error.what(), "Dex1-1 实测开度无效");
  }
}

TEST(Motion, MarkerLossFreezesTheGripperButKeepsMovingUntilTimeout)
{
  StubKinematics solver;
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  Eigen::Isometry3d umi = Eigen::Isometry3d::Identity();
  const Joints measured{};
  controller.engage(umi, measured, 0.2, {kStart, kStart, 1.0}, kStart);
  umi.translation().x() = 0.1;
  const GripperVision missing{kStart + 50 * kMs, kStart, std::nullopt};
  const auto frozen = controller.advance(umi, measured, missing, kStart + 60 * kMs);
  EXPECT_DOUBLE_EQ(frozen.joint_rad[0], 0.02);
  EXPECT_DOUBLE_EQ(frozen.gripper_opening, 0.2);
  const GripperVision recovered{kStart + 70 * kMs, kStart + 70 * kMs, 0.0};
  const auto resumed = controller.advance(umi, measured, recovered, kStart + 80 * kMs);
  EXPECT_DOUBLE_EQ(resumed.gripper_opening, 0.16);
  const GripperVision missing_again{kStart + 570 * kMs, kStart + 70 * kMs, std::nullopt};
  EXPECT_NO_THROW(controller.advance(umi, measured, missing_again, kStart + 570 * kMs));
  try {
    controller.advance(umi, measured, missing_again, kStart + 570 * kMs + 1);
    FAIL() << "连续漏检超时必须脱开";
  } catch (const MotionRejected &error) {
    EXPECT_STREQ(error.what(), "手持夹爪视觉开度超时，距有效开度 501 ms，最新帧龄 1 ms，"
      "手持夹爪开度识别失败，请检查双 ArUco 标签");
  }
  try {
    controller.advance(umi, measured, recovered, kStart + 600 * kMs);
    FAIL() << "相机停帧必须脱开";
  } catch (const MotionRejected &error) {
    EXPECT_STREQ(error.what(), "手持夹爪视觉开度超时，距有效开度 530 ms，最新帧龄 530 ms，"
      "手持夹爪视觉超时，帧龄 530 ms，允许 100 ms");
  }
}

TEST(Motion, RejectsInvalidFeedbackSolutionJumpAndForwardResidual)
{
  StubKinematics solver;
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  const Eigen::Isometry3d umi = Eigen::Isometry3d::Identity();
  Joints measured{};
  const GripperVision vision{kStart, kStart, 0.0};
  EXPECT_THROW(controller.engage(umi, measured, 0.2, vision, kStart + 101 * kMs), MotionRejected);
  controller.engage(umi, measured, 0.2, vision, kStart);
  measured[0] = 0.5;
  EXPECT_THROW(controller.advance(umi, measured, vision, kStart + 20 * kMs), MotionRejected);
  measured[0] = 0.0;
  solver.jump = 0.8;
  EXPECT_THROW(controller.advance(umi, measured, vision, kStart + 20 * kMs), MotionRejected);
  solver.jump = 0.0;
  solver.bias = 0.1;
  EXPECT_THROW(controller.advance(umi, measured, vision, kStart + 20 * kMs), MotionRejected);
  solver.bias = 0.0;
  solver.reject = true;
  EXPECT_THROW(controller.advance(umi, measured, vision, kStart + 20 * kMs), MotionRejected);
}

/** @brief 模拟反馈连续更新但执行滞后 12 个周期，确认双向运动均能减速并恢复。 */
TEST(Motion, SlowsBeforeLimitAndRecoversAfterDelayedFollowing)
{
  StubKinematics solver;  // 将手持 X 位移映射到第一轴。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  for (const double direction : {-1.0, 1.0}) {
    auto umi = Eigen::Isometry3d::Identity();  // 接合时的手持位姿。
    std::array<Joints, 33> history{};  // 每 20 ms 保存一次模拟下发位置。
    controller.engage(umi, {}, 0.2, {kStart, kStart, 0.2}, kStart);
    for (size_t tick = 1; tick < history.size(); ++tick) {
      const int64_t now = kStart + tick * 20 * kMs;  // 每次反馈和视觉均为新包。
      const auto &measured = history[tick > 12 ? tick - 12 : 0];  // 模拟执行滞后。
      umi.translation().x() = direction * std::min(0.24, tick * 0.02);
      history[tick] = controller.advance(umi, measured, {now, now, 0.2}, now).joint_rad;
      EXPECT_LE(std::abs(history[tick][0] - measured[0]), 0.20);
      EXPECT_LE(std::abs(history[tick][0] - history[tick - 1][0]), 0.02000001);
    }
    EXPECT_DOUBLE_EQ(history[5][0], direction * 0.10);
    EXPECT_LT(std::abs(history[12][0]), 0.20);
    // 停手后只追到第 12 拍已发指令加两拍余量，不再补足原始 0.24 rad 目标。
    EXPECT_NEAR(history.back()[0], history[12][0] + direction * 0.04, 1e-9);
    EXPECT_NEAR(history.back()[0], history[30][0], 1e-9);
  }
}

/** @brief 多轴同比减速，反向缩小误差时允许正常回退，夹爪仍按原速限更新。 */
TEST(Motion, PreservesStepDirectionAndAllowsRetreat)
{
  StubKinematics solver;  // 冗余轴提供另一个运动分量。
  solver.jump = 0.01;
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 模拟静止接合后开始移动。
  const GripperVision vision{kStart, kStart, 1.0};  // 允许独立更新夹爪。
  controller.engage(umi, {}, 0.2, vision, kStart);
  Joints measured{};  // 第一轴落后 0.15 rad。
  measured.front() = -0.15;
  umi.translation().x() = 0.1;
  const auto slowed = controller.advance(umi, measured, vision, kStart + 20 * kMs);
  EXPECT_NEAR(slowed.joint_rad.front(), 0.01, 1e-9);
  // 两轴原始目标比为 10:1，即使最快的轴受限也不能分别截断。
  EXPECT_NEAR(slowed.joint_rad.back(), 0.001, 1e-9);
  EXPECT_DOUBLE_EQ(slowed.gripper_opening, 0.24);
  umi.translation().x() = -0.02;  // 单拍回撤 0.12 rad，跨过接合点后保留新位移。
  const auto retreat = controller.advance(umi, measured, vision, kStart + 40 * kMs);
  EXPECT_NEAR(retreat.joint_rad.front(), -0.01, 1e-9);
}

/** @brief 最终逆解验回正确时，限速产生的反向中间步也必须在下发前拒绝。 */
TEST(Motion, RejectsReversedLimitedStepBeforeUpdatingState)
{
  StubKinematics solver;  // 模拟非线性正解在指令步长内发生反向。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 单轴移动，目标超出单拍速度。
  const GripperVision vision{kStart, kStart, 0.2};  // 保持有效的夹爪输入。
  controller.engage(umi, {}, 0.2, vision, kStart);
  umi.translation().x() = 0.1;
  solver.reversed_step = true;
  try {
    controller.advance(umi, {}, vision, kStart + 20 * kMs);
    FAIL() << "反向的限速指令不应通过";
  } catch (const MotionRejected &failure) {
    EXPECT_NE(std::string(failure.what()).find("限速后 TCP 方向异常"), std::string::npos);
  }
  solver.reversed_step = false;
  const auto retry = controller.advance(umi, {}, vision, kStart + 40 * kMs);
  EXPECT_NEAR(retry.joint_rad[0], 0.02, 1e-9);
}

/** @brief 关节上下限均提前减速，保持不积压，回撤时恢复，期间保留全部异常保护。 */
TEST(Motion, HoldsBothJointMarginsAndChecksFaultsWhileHeld)
{
  StubKinematics solver;  // 第一轴直接映射手持 X。
  const auto limits = test_limits();  // 两端软边界为 ±0.92 rad。
  RelativeMotion controller(
    solver, limits, Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  for (const double sign : {-1.0, 1.0}) {
    auto umi = Eigen::Isometry3d::Identity();  // 每次重新接合应清除保持状态。
    Joints measured{};  // 从距软件边界 0.01 rad 处开始。
    measured[0] = sign * 0.91;
    auto now = kStart;  // 每拍反馈按时更新。
    const auto start = controller.engage(umi, measured, 0.2, {now, now, 0.2}, now);
    EXPECT_EQ(start.held_joint, 0);
    for (int tick = 1; tick <= 5; ++tick) {
      now += limits.command_period_ns;
      umi.translation().x() += sign * 0.01;
      const auto cmd = controller.advance(umi, measured, {now, now, 1.0}, now);
      EXPECT_LT(sign * cmd.joint_rad[0], 0.92);
      if (tick == 1) {
        EXPECT_NEAR(sign * cmd.joint_rad[0], 0.915, 1e-9);
      } else if (tick >= 4) {
        EXPECT_EQ(cmd.held_joint, sign);
        EXPECT_EQ(cmd.joint_rad, measured);
        EXPECT_NEAR(cmd.gripper_opening, 0.2 + 0.04 * tick, 1e-9);
      }
      measured = cmd.joint_rad;
    }
    now += limits.command_period_ns;
    const GripperVision vision{now, now, 0.2};  // 除单项故障外其余输入有效。
    solver.reject = true;
    EXPECT_THROW(controller.advance(umi, measured, vision, now), MotionRejected);
    solver.reject = false;
    solver.jump = 0.183460;
    EXPECT_THROW(controller.advance(umi, measured, vision, now), MotionRejected);
    solver.jump = 0.0;
    Joints stalled = measured;  // 模拟停在更早位置的关节。
    stalled[0] -= sign * 0.21;
    EXPECT_THROW(controller.advance(umi, stalled, vision, now), MotionRejected);
    umi.translation().x() -= sign * 0.01;
    const auto retreat = controller.advance(umi, measured, vision, now);
    EXPECT_EQ(retreat.held_joint, 0);
    EXPECT_LT(sign * retreat.joint_rad[0], sign * measured[0]);
    EXPECT_GT(sign * retreat.joint_rad[0], 0.91);
  }
}

/** @brief 验证多次受限后沿原路线放回，不会累加已丢弃的转角和位移。 */
TEST(Motion, RepeatedLimitedTurnsPreserveReturnPose)
{
  StubKinematics solver;  // 同时平移和转动，平移受第一轴上限约束。
  const auto limits = test_limits();  // 固定控制周期为 20 ms。
  RelativeMotion controller(
    solver, limits, Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 起始手持姿态与机器人不同。
  const auto initial = Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitY()).toRotationMatrix();
  umi.linear() = initial;
  Joints measured{0.91, 0.15};  // 机器人初始 X 和偏航角。
  auto now = kStart;  // 模拟单调时间。
  controller.engage(umi, measured, 0.2, {now, now, 0.2}, now);
  for (int cycle = 0; cycle < 5; ++cycle) {
    for (int tick = 1; tick <= 10; ++tick) {
      const int progress = std::min(tick, 10 - tick);  // 先转动五拍，再按原路径返回。
      umi.translation().x() = progress * 0.01;
      umi.linear() = Eigen::AngleAxisd(0.02 * progress, Eigen::Vector3d::UnitZ()) * initial;
      now += limits.command_period_ns;
      const auto cmd = controller.advance(umi, measured, {now, now, 0.2}, now);
      if (tick == 5) {
        EXPECT_EQ(cmd.held_joint, 1);
        EXPECT_GT(cmd.joint_rad[1], 0.15);
        EXPECT_LT(cmd.joint_rad[1], 0.17);
      }
      measured = cmd.joint_rad;
    }
    EXPECT_NEAR(measured[0], 0.91, 1e-9);
    EXPECT_NEAR(measured[1], 0.15, 1e-9);
  }
}

/** @brief 低速回撤的每一拍都小于滞回阈值，仍应解除保持且不追补前几拍。 */
TEST(Motion, SlowRetreatReleasesHoldWithoutReplayingTheDeadband)
{
  StubKinematics solver;  // 第一轴直接对应手持 X。
  const auto limits = test_limits();  // 位置上限扣除余量后为 0.92。
  RelativeMotion controller(
    solver, limits, Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  Joints measured{0.91};  // 以靠近边界的关节位置接合。
  auto umi = Eigen::Isometry3d::Identity();  // 初始手持位置。
  auto now = kStart;  // 模拟单调时间。
  controller.engage(umi, measured, 0.2, {now, now, 0.2}, now);
  bool resumed = false;  // 确认无需突然加速也能退出保持。
  for (int tick = 1; tick <= 20; ++tick) {
    now += limits.command_period_ns;
    umi.translation().x() += tick <= 5 ? 0.01 : -0.0005;
    const auto cmd = controller.advance(umi, measured, {now, now, 0.2}, now);
    if (tick == 5 || tick == 6) {
      EXPECT_EQ(cmd.held_joint, 1);
    }
    if (tick > 5 && cmd.held_joint == 0) {
      EXPECT_LT(cmd.joint_rad[0], measured[0]);
      EXPECT_LE(measured[0] - cmd.joint_rad[0], 0.0005);
      resumed = true;
    }
    measured = cmd.joint_rad;
  }
  EXPECT_TRUE(resumed);
}

/** @brief 已截短的参考仍能识别反向真实跳变，失败后不污染锚点或重新接合状态。 */
TEST(Motion, RejectsRealJumpEvenWhenCloseToLastCommand)
{
  StubKinematics solver;  // 第一轴直接映射手持 X。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 初始手持位姿。
  const GripperVision vision{kStart, kStart, 0.2};  // 短时间内保持有效。
  controller.engage(umi, {}, 0.2, vision, kStart);
  umi.translation().x() = 0.10;
  const auto first = controller.advance(umi, {}, vision, kStart + 20 * kMs);
  // 反向跳变 0.172637 rad，与已发指令仅差 0.132637 rad，仍应拒绝。
  umi.translation().x() = 0.10 - 0.172637;
  try {
    controller.advance(umi, first.joint_rad, vision, kStart + 40 * kMs);
    FAIL() << "不能用累积滞后抵消真实跳变";
  } catch (const MotionRejected &failure) {
    const std::string detail = failure.what();  // 验证两种差值分开报告。
    EXPECT_NE(detail.find("上一拍参考相差 0.172637"), std::string::npos);
    EXPECT_NE(detail.find("上次指令相差 0.132637"), std::string::npos);
  }
  umi.translation().x() = 0.10;
  const auto resumed = controller.advance(umi, first.joint_rad, vision, kStart + 60 * kMs);
  EXPECT_NEAR(resumed.base_from_tcp.translation().x(), 0.06, 1e-9);
  Joints measured{};  // 重新接合以新实测位置为准。
  measured[0] = -0.5;
  controller.engage(umi, measured, 0.2, vision, kStart + 80 * kMs);
  const auto reset = controller.advance(umi, measured, vision, kStart + 100 * kMs);
  EXPECT_EQ(reset.joint_rad, measured);
}

/** @brief 持续不动时必须拒绝越界候选，实测已越界时不得因回撤或减速跳过保护。 */
TEST(Motion, RejectsStallAndReportsTheOffendingJoint)
{
  StubKinematics solver;  // 保持逆解连续以单独检查跟随保护。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 逐步增加目标，避免触发逆解跳变。
  Joints measured{};  // 整个模拟期间机械臂保持不动。
  controller.engage(umi, measured, 0.2, {kStart, kStart, 0.2}, kStart);
  bool stopped = false;  // 确认限速不会永久掩盖卡滞。
  for (int tick = 1; tick <= 25; ++tick) {
    const auto now = kStart + tick * 20 * kMs;  // 单调时间，单位纳秒。
    umi.translation().x() = std::min(0.26, tick * 0.02);
    try {
      const auto command = controller.advance(umi, measured, {now, now, 0.2}, now);
      EXPECT_LE(command.joint_rad.front(), 0.20);
    } catch (const MotionRejected &failure) {
      EXPECT_NE(std::string(failure.what()).find("下一指令将超过跟随误差上限，joint1"),
        std::string::npos);
      stopped = true;
      break;
    }
  }
  ASSERT_TRUE(stopped);
  umi.setIdentity();
  controller.engage(umi, {}, 0.2, {kStart, kStart, 0.2}, kStart);
  measured[6] = -0.201;
  try {
    controller.advance(umi, measured, {kStart, kStart, 0.2}, kStart + 20 * kMs);
    FAIL() << "已超限的关节应立即脱开";
  } catch (const MotionRejected &failure) {
    EXPECT_NE(std::string(failure.what()).find("实测关节跟随误差过大，joint7 实测 -0.201"),
      std::string::npos);
  }
}

TEST(Motion, RejectsMissingFutureAndStaleTimestamps)
{
  EXPECT_FALSE(fresh(kStart, 0, 100 * kMs));
  EXPECT_FALSE(fresh(kStart, kStart + 1, 100 * kMs));
  EXPECT_FALSE(fresh(kStart, kStart - 100 * kMs - 1, 100 * kMs));
  EXPECT_TRUE(fresh(kStart, kStart - 100 * kMs, 100 * kMs));
}

TEST(StopSequence, FirstAckStillWaitsForQuietWindowAndFinalAck)
{
  StopSequence stop(80 * kMs, 500 * kMs);  // 模拟驱动的两次异步停止请求。
  EXPECT_FALSE(stop.running());
  stop.begin(kStart);
  EXPECT_TRUE(stop.running());
  EXPECT_FALSE(stop.final_request());
  stop.complete(true);
  EXPECT_FALSE(stop.begin_final(kStart + 80 * kMs - 1));
  EXPECT_TRUE(stop.begin_final(kStart + 80 * kMs));
  EXPECT_TRUE(stop.final_request());
  EXPECT_TRUE(stop.running());
  EXPECT_FALSE(stop.begin_final(kStart + 100 * kMs));
  stop.complete(true);
  EXPECT_FALSE(stop.running());
  EXPECT_FALSE(stop.failed());
}

TEST(StopSequence, FirstTimeoutAllowsFinalAttemptAndFinalFailureRequiresRetry)
{
  StopSequence stop(80 * kMs, 500 * kMs);  // 首次超时后仍须发出二次停止。
  stop.begin(kStart);
  EXPECT_FALSE(stop.begin_final(kStart + 80 * kMs));
  EXPECT_FALSE(stop.expired(kStart + 500 * kMs - 1));
  EXPECT_TRUE(stop.expired(kStart + 500 * kMs));
  stop.complete(false);
  EXPECT_TRUE(stop.begin_final(kStart + 500 * kMs));
  EXPECT_TRUE(stop.running());
  EXPECT_TRUE(stop.expired(kStart + 1'000 * kMs));
  stop.complete(false);
  EXPECT_TRUE(stop.failed());
  EXPECT_FALSE(stop.begin_final(kStart + 1'050 * kMs));
  stop.begin(kStart + 1'100 * kMs);
  EXPECT_FALSE(stop.failed());
  stop.complete(true);
  ASSERT_TRUE(stop.begin_final(kStart + 1'180 * kMs));
  stop.complete(true);
  EXPECT_FALSE(stop.running());
  EXPECT_FALSE(stop.failed());
}
}  // namespace
}  // namespace umi_teleop
