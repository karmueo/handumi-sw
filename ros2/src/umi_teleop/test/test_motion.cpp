/**
 * @file test_motion.cpp
 * @brief 不使用 ROS 或实机验证相对映射、IK 约束与夹爪漏检边界。
 */
#include "control.hpp"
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
    flange.linear() =
      Eigen::AngleAxisd(joint_rad[1] + yaw_bias_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    if (reversed_step && joint_rad.front() > 0.0 && joint_rad.front() < 0.03) {
      flange.translation().x() *= -1.0;
    }
    return flange;
  }

  /** @brief 模拟成功或失败的目标法兰逆解。 */
  std::optional<Joints> inverse(const Eigen::Isometry3d &pose, const Joints &seed) const override
  {
    ++inverse_calls;
    if (reject || pose.translation().x() > max_x_m) {
      return std::nullopt;
    }
    Joints solution = seed;  // 使用本次种子确保不擅自改变无关轴。
    solution.front() = pose.translation().x();
    solution[1] = std::atan2(pose.linear()(1, 0), pose.linear()(0, 0));
    solution.back() += jump;
    return solution;
  }

  bool reject{false};  ///< 模拟目标不可达。
  double max_x_m{std::numeric_limits<double>::infinity()};  ///< 超过此 X 位置的目标无法求解，单位 m。
  mutable int inverse_calls{0};  ///< 当前测试累计的逆解调用数。
  double bias{0.0};  ///< 模拟逆解验回平移误差。
  double yaw_bias_rad{0.0};  ///< 模拟逆解验回的偏航角误差，单位 rad。
  double jump{0.0};  ///< 模拟冗余关节发生跳变。
  bool reversed_step{false};  ///< 完整目标正确，但靠近起点的中间指令会反向。
};

/** @brief 模拟关节空间直线插值时 TCP 高度发生弯曲的运动学。 */
class CurvedKinematics final : public Kinematics
{
public:
  /**
   * @brief 用前两轴计算 X 位置和非线性 Z 高度。
   * @param[in] joint_rad 模拟关节角，单位 rad。
   * @return 模拟法兰位姿，位置单位 m。
   */
  Eigen::Isometry3d forward(const Joints &joint_rad) const override
  {
    Eigen::Isometry3d flange = Eigen::Isometry3d::Identity();  // 模拟法兰位姿。
    flange.translation().x() = joint_rad[0];
    flange.translation().z() = joint_rad[1] - 3.0 * joint_rad[0] * joint_rad[0];
    return flange;
  }

  /**
   * @brief 求模拟逆解，为不足 25 mm 的正向目标计数并可注入高度偏差。
   * @param[in] pose 模拟法兰目标，位置单位 m。
   * @param[in] seed 保持无关轴的参考关节角，单位 rad。
   * @return 模拟关节角，单位 rad。
   */
  std::optional<Joints> inverse(const Eigen::Isometry3d &pose, const Joints &seed) const override
  {
    Joints solution = seed;  // 只更新用于模拟 X 和 Z 的两个轴。
    solution[0] = pose.translation().x();
    solution[1] = pose.translation().z() + 3.0 * solution[0] * solution[0];
    if (solution[0] > 0.0 && solution[0] < 0.025) {
      ++shortened_targets;
      solution[1] += shortened_height_error_m;
    }
    return solution;
  }

  mutable int shortened_targets{0};  ///< 记录缩短目标的逆解次数。
  double shortened_height_error_m{0.0};  ///< 缩短目标的逆解验回高度偏差，单位 m。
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
TEST(Motion, ScaledTranslationRespectsJumpAndDropsUnsentMotion)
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
  EXPECT_GT(out.joint_rad[0], 0.0);
  EXPECT_LE(out.joint_rad[0], 0.02 + 1e-10);
  EXPECT_NEAR(out.base_from_tcp.translation().x(), out.joint_rad[0], 1e-10);
  umi.translation().x() = 0.025;
  const auto half = controller.advance(umi, out.joint_rad, vision, kStart + 60 * kMs);
  EXPECT_NEAR(half.base_from_tcp.translation().x(), 0.5 * out.joint_rad[0], 1e-10);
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

/** @brief 验证启动选项同时决定跟随模式、控制周期和 DDS 寿命。 */
TEST(ControlMode, CouplesFollowAndPeriodAndRejectsUnknownValues)
{
  using namespace std::chrono_literals;
  const auto low = ControlMode::parse("low_50hz");  // 兼容原始控制模式。
  EXPECT_FALSE(low.high_follow);
  EXPECT_EQ(low.period(), 20ms);
  EXPECT_EQ(low.lifespan(), 40ms);
  const auto high = ControlMode::parse("high_100hz");  // 透传周期不超过 10 ms。
  EXPECT_TRUE(high.high_follow);
  EXPECT_EQ(high.period(), 10ms);
  EXPECT_EQ(high.lifespan(), 20ms);
  EXPECT_THROW(ControlMode::parse("high_50hz"), std::invalid_argument);
  EXPECT_THROW(ControlMode::parse(""), std::invalid_argument);
}

/** @brief 用模拟时钟区分回调、耗时与发布超期，跨窗口保留节拍，跨接合清空。 */
TEST(ControlMonitor, TracksDeadlinesAndResetsAtEngagement)
{
  for (const auto mode : {ControlMode::parse("low_50hz"), ControlMode::parse("high_100hz")}) {
    const auto period = mode.period_ns();  // 目标周期，ns。
    ControlMonitor monitor(mode);  // 不依赖 ROS 调度。
    monitor.engage(kStart);
    monitor.publish(kStart);
    monitor.begin_tick(kStart + period);
    monitor.publish(kStart + period);
    EXPECT_FALSE(monitor.end_tick(kStart + period + kMs));
    EXPECT_EQ(monitor.interval.count, 0u);
    EXPECT_EQ(monitor.command.over, 0u);
    monitor.begin_tick(kStart + 2 * period);
    monitor.publish(kStart + 2 * period + kMs);
    EXPECT_FALSE(monitor.end_tick(kStart + 3 * period + kMs));
    EXPECT_EQ(monitor.interval.over, 0u);
    EXPECT_EQ(monitor.duration.over, 1u);
    EXPECT_EQ(monitor.command.over, 1u);
    EXPECT_DOUBLE_EQ(monitor.command.mean_ms(), mode.period().count() + 0.5);
    const auto boundary = kStart + 5000 * kMs;  // 汇总时刻，单调纳秒。
    monitor.begin_tick(boundary - kMs);
    EXPECT_TRUE(monitor.end_tick(boundary));
    EXPECT_EQ(monitor.interval.over, 1u);
    monitor.clear_window(boundary);
    EXPECT_EQ(monitor.duration.count, 0u);
    monitor.begin_tick(boundary + period);
    EXPECT_EQ(monitor.interval.max_ns, period + kMs);
    monitor.publish(boundary + period);
    EXPECT_EQ(monitor.command.over, 1u);
    monitor.engage(boundary + 1000 * kMs);
    monitor.publish(boundary + 1000 * kMs);
    monitor.begin_tick(boundary + 1000 * kMs);
    EXPECT_EQ(monitor.interval.count, 0u);
    EXPECT_EQ(monitor.command.count, 0u);
  }
}

/** @brief 控制拍迟到时两种模式都只允许前进一拍，夹爪与关节使用同一时间预算。 */
TEST(Motion, LimitsLateStepInBothModes)
{
  for (const auto mode : {ControlMode::parse("low_50hz"), ControlMode::parse("high_100hz")}) {
    StubKinematics solver;  // 第一轴直接映射为法兰 X。
    auto limits = test_limits();  // 关节速度 1 rad/s，夹爪开度每秒变化 2。
    limits.command_period_ns = mode.period_ns();
    RelativeMotion controller(solver, limits, Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
    auto hand = Eigen::Isometry3d::Identity();  // 起始手持位姿。
    const GripperVision vision{kStart, kStart, 1.0};  // 目标全开。
    controller.engage(hand, {}, 0.2, vision, kStart);
    hand.translation().x() = 0.1;
    const auto step = controller.advance(hand, {}, vision, kStart + 50 * kMs);  // 模拟一次迟到。
    const double seconds = limits.command_period_ns * 1e-9;  // 单拍时间上限，s。
    EXPECT_GT(step.joint_rad[0], 0.0);
    EXPECT_LE(step.joint_rad[0], seconds + 1e-10);
    EXPECT_NEAR(step.gripper_opening, 0.2 + 2.0 * seconds, 1e-10);
  }
}

/** @brief 从实测反馈接合，验证指令步长上限和 TCP 预览一致性。 */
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
  EXPECT_GT(stepped.joint_rad[0], 0.2);
  EXPECT_LE(stepped.joint_rad[0], 0.22 + 1e-10);
  EXPECT_DOUBLE_EQ(stepped.base_from_tcp.translation().x(), stepped.joint_rad[0] + 0.12);
  EXPECT_DOUBLE_EQ(stepped.gripper_opening, 0.24);
}

/** @brief 桌面正 Z 对准基座 X 时，诊断区分手持、下发指令和实测三种高度。 */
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
  const auto command = controller.advance(umi, measured, vision, kStart + 20 * kMs);  // 本拍已发位姿。
  measured[0] -= 0.003;
  const auto actual = controller.actual_tcp(measured);  // 模拟实际向下偏移 3 mm。
  const auto dz = controller.height_changes(umi, actual);  // 目标高度取自本拍实际下发的指令。
  EXPECT_NEAR(dz.umi_mm, 100.0, 1e-8);
  EXPECT_NEAR(dz.target_mm, (command.joint_rad[0] - 0.1) * 1000.0, 1e-8);
  EXPECT_GT(dz.target_mm, 0.0);
  EXPECT_LE(dz.target_mm, 20.0 + 1e-8);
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
  EXPECT_GT(frozen.joint_rad[0], 0.0);
  EXPECT_LE(frozen.joint_rad[0], 0.02 + 1e-10);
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
  solver.inverse_calls = 0;
  auto local = umi;  // 使用有效的短距离请求，检查重试有界。
  local.translation().x() = 0.01;
  EXPECT_THROW(controller.advance(local, measured, vision, kStart + 20 * kMs), MotionRejected);
  EXPECT_GT(solver.inverse_calls, 1);
  EXPECT_LE(solver.inverse_calls, 7);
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
      const auto moving_ticks = std::min<size_t>(tick, 12) + (tick > 26 ? tick - 26 : 0);  // 手持移动拍数。
      umi.translation().x() = direction * static_cast<double>(moving_ticks) * 0.02;
      history[tick] = controller.advance(umi, measured, {now, now, 0.2}, now).joint_rad;
      EXPECT_LE(std::abs(history[tick][0] - measured[0]), 0.20);
      EXPECT_LE(std::abs(history[tick][0] - history[tick - 1][0]), 0.02000001);
    }
    EXPECT_NEAR(history[5][0], direction * 0.10, 1e-9);
    EXPECT_LT(direction * (history[12][0] - history[11][0]), 0.02);
    // 手持静止期间保持原指令，反馈追上后继续响应新输入。
    for (size_t tick = 13; tick <= 26; ++tick) {
      EXPECT_EQ(history[tick], history[12]);
    }
    EXPECT_NEAR(history[27][0] - history[26][0], direction * 0.02, 1e-9);
  }
}

/** @brief 跟随误差减慢 TCP 路径进度，回撤允许恢复，夹爪独立限速。 */
TEST(Motion, PreservesStepDirectionAndAllowsRetreat)
{
  StubKinematics solver;  // 同时跟随手持平移和偏航。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 模拟静止接合后开始移动。
  const GripperVision vision{kStart, kStart, 1.0};  // 允许独立更新夹爪。
  controller.engage(umi, {}, 0.2, vision, kStart);
  Joints measured{};  // 第一轴落后 0.15 rad。
  measured.front() = -0.15;
  umi.translation().x() = 0.1;
  umi.rotate(Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitZ()));
  const auto slowed = controller.advance(umi, measured, vision, kStart + 20 * kMs);
  EXPECT_GT(slowed.joint_rad.front(), 0.0);
  EXPECT_LE(slowed.joint_rad.front(), 0.01 + 1e-9);
  EXPECT_NEAR(slowed.joint_rad[1], 0.8 * slowed.joint_rad.front(), 1e-9);
  EXPECT_DOUBLE_EQ(slowed.gripper_opening, 0.24);
  umi.translation().x() = -0.02;  // 单拍回撤 0.12 rad，跨过接合点后保留新位移。
  const auto retreat = controller.advance(umi, measured, vision, kStart + 40 * kMs);
  EXPECT_LT(retreat.joint_rad.front(), 0.0);
  EXPECT_LE(slowed.joint_rad.front() - retreat.joint_rad.front(), 0.02 + 1e-9);
}

/** @brief 大目标验回通过后，各个短步仍要拒绝反向正解，并保留失败前锚点。 */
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
  EXPECT_THROW(controller.advance(umi, {}, vision, kStart + 20 * kMs), MotionRejected);
  EXPECT_NEAR(controller.input_step(umi, kStart + 20 * kMs).translation_mm, 100.0, 1e-9);
  solver.reversed_step = false;
  const auto retry = controller.advance(umi, {}, vision, kStart + 40 * kMs);
  EXPECT_GT(retry.joint_rad[0], 0.0);
  EXPECT_LE(retry.joint_rad[0], 0.02 + 1e-9);
}

/** @brief 受限时沿请求的 TCP 直线推进，停手后丢弃未执行位移。 */
TEST(Motion, PlansFirstCommandAlongCartesianPathAndDropsUnsentMotion)
{
  CurvedKinematics solver;  // 均匀缩短关节步长会让小幅下降变成上升。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 桌面系手持位姿。
  const GripperVision vision{kStart, kStart, 0.2};  // 试算和停手两拍均有有效夹爪反馈。
  controller.engage(umi, {}, 0.2, vision, kStart);
  umi.translation() = Eigen::Vector3d(0.025, 0.0, -0.000100169);

  const auto command = controller.advance(umi, {}, vision, kStart + 20 * kMs);  // 本拍待发指令。
  const auto tcp = controller.actual_tcp(command.joint_rad);  // 用已选关节角验回实际方向。
  EXPECT_GT(solver.shortened_targets, 0);
  EXPECT_GT(tcp.translation().x(), 0.0);
  EXPECT_LE(tcp.translation().x(), 0.02 + 1e-9);
  EXPECT_LT(tcp.translation().z(), 0.0);
  const double progress = tcp.translation().x() / umi.translation().x();  // TCP 路径的推进比例。
  EXPECT_NEAR(tcp.translation().z(), progress * umi.translation().z(), 1e-12);
  EXPECT_TRUE(command.base_from_tcp.matrix().isApprox(tcp.matrix(), 1e-9));

  const auto still = controller.advance(umi, command.joint_rad, vision, kStart + 40 * kMs);  // 停手后的指令。
  // 逐轴比较关节目标（rad），确认停手后没有补发剩余运动。
  for (size_t axis = 0; axis < command.joint_rad.size(); ++axis) {
    EXPECT_NEAR(still.joint_rad[axis], command.joint_rad[axis], 1e-9);
  }
}

/** @brief 短步反向或越过原始高度时拒绝候选，保留上一拍状态。 */
TEST(Motion, RejectsShortStepOutsideOriginalHeightRange)
{
  // 两种验回偏差都小于 3 mm 公差，分别产生细微反向和同向超调。
  for (const double height_error_m : {0.00015, -0.002}) {
    SCOPED_TRACE(height_error_m);
    CurvedKinematics solver;  // 只给短步注入误差。
    solver.shortened_height_error_m = height_error_m;
    RelativeMotion controller(
      solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
    const auto initial = Eigen::Isometry3d::Identity();  // 桌面系接合位姿。
    auto umi = initial;  // 当前手持位姿。
    const GripperVision vision{kStart, kStart, 0.2};  // 夹爪反馈在检查时保持有效。
    const auto start = controller.engage(umi, {}, 0.2, vision, kStart);  // 接合时的安全指令。
    umi.translation() = Eigen::Vector3d(0.025, 0.0, -0.000100169);

    EXPECT_THROW(controller.advance(umi, {}, vision, kStart + 20 * kMs), MotionRejected);
    EXPECT_GT(solver.shortened_targets, 0);
    EXPECT_LE(solver.shortened_targets, 7);
    const auto rejected_step = controller.input_step(umi, kStart + 20 * kMs);  // 以接合时刻为参考。
    EXPECT_NEAR(rejected_step.interval_ms, 20.0, 1e-9);
    EXPECT_NEAR(rejected_step.translation_mm, umi.translation().norm() * 1000.0, 1e-9);
    const auto returned = controller.advance(initial, {}, vision, kStart + 40 * kMs);  // 手持返回接合位姿。
    EXPECT_EQ(returned.joint_rad, start.joint_rad);
  }
}

/** @brief 法兰姿态验回误差虽在容差内，仍拒绝与原方向相反的纯旋转。 */
TEST(Motion, RejectsReverseRotationWithinForwardResidualTolerance)
{
  StubKinematics solver;  // 法兰的偏航角由关节二决定。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 接合时没有旋转目标。
  const GripperVision vision{kStart, kStart, 0.2};  // 有效夹爪反馈。
  controller.engage(umi, {}, 0.2, vision, kStart);
  umi.rotate(Eigen::AngleAxisd(0.006, Eigen::Vector3d::UnitZ()));
  solver.yaw_bias_rad = -0.01;
  try {
    controller.advance(umi, {}, vision, kStart + 20 * kMs);
    FAIL() << "正解偏航反向必须拒绝";
  } catch (const MotionRejected &error) {
    EXPECT_NE(std::string(error.what()).find("TCP 姿态"), std::string::npos);
  }
  solver.yaw_bias_rad = 0.0;
  const auto command = controller.advance(umi, {}, vision, kStart + 40 * kMs);  // 故障后重新试算。
  EXPECT_NEAR(command.joint_rad[1], 0.006, 1e-9);
  EXPECT_TRUE(command.base_from_tcp.linear().isApprox(umi.linear(), 1e-9));
}

/** @brief 用现场量级的转腕确认快动作可限速，重复源帧不能确认，停手不追发。 */
TEST(Motion, FastTrackerMotionNeedsDistinctCoherentSamples)
{
  StubKinematics solver;  // 两轴独立表达平移和转角。
  RelativeMotion motion(solver, test_limits(), Eigen::Matrix3d::Identity(),
    Eigen::Isometry3d::Identity(), 1.5);
  auto hand = Eigen::Isometry3d::Identity();  // 桌面系手持位姿。
  const GripperVision vision{kStart, kStart, 0.2};  // 全程有效的视觉反馈。
  auto issued = motion.engage(hand, {}, 0.2, vision, kStart, 1.0);
  hand.translation().x() = 0.09277;
  hand.rotate(Eigen::AngleAxisd(0.3571, Eigen::Vector3d::UnitZ()));
  EXPECT_TRUE(motion.advance(hand, {}, vision, kStart + 20 * kMs, 1.020).tracker_hold);
  EXPECT_TRUE(motion.advance(hand, {}, vision, kStart + 40 * kMs, 1.020).tracker_hold);
  for (int i = 2; i <= 3; ++i) {
    hand.translation().x() += 0.09277;
    hand.rotate(Eigen::AngleAxisd(0.3571, Eigen::Vector3d::UnitZ()));
    const auto next = motion.advance(hand, issued.joint_rad, vision,
      kStart + (i + 1) * 20 * kMs, 1.0 + i * 0.020);  // 新样本延续相同的六维运动。
    EXPECT_FALSE(next.tracker_hold);
    for (int joint : {0, 1}) {
      EXPECT_GT(next.joint_rad[joint], issued.joint_rad[joint]);
      EXPECT_LE(next.joint_rad[joint] - issued.joint_rad[joint], 0.020001);
    }
    issued = next;
  }
  EXPECT_EQ(motion.advance(hand, issued.joint_rad, vision, kStart + 100 * kMs, 1.080).joint_rad,
    issued.joint_rad);
}

/** @brief 突跳后回到原轨迹可恢复，停留或在偏移后的新轨迹上移动则按时脱开。 */
TEST(Motion, TrackerSpikeRecoveryAndPersistentOffset)
{
  StubKinematics solver;  // 只在可信的小步上进行求解。
  RelativeMotion motion(solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  const auto origin = Eigen::Isometry3d::Identity();  // 最近可信锚点。
  auto hand = origin;
  const GripperVision vision{kStart, kStart, 0.2};  // 手持开度。
  motion.engage(hand, {}, 0.2, vision, kStart, 1.0);
  hand.translation().x() = 0.09;
  const auto held = motion.advance(hand, {}, vision, kStart + 20 * kMs, 1.020);
  EXPECT_TRUE(held.tracker_hold);
  EXPECT_EQ(held.joint_rad, Joints{});
  Joints stalled{};  // 保持期间实测仍需满足跟随误差检查。
  stalled[0] = 0.3;
  EXPECT_THROW(motion.advance(hand, stalled, vision, kStart + 30 * kMs, 1.020), MotionRejected);
  const auto recovered = motion.advance(origin, {}, vision, kStart + 40 * kMs, 1.040);
  EXPECT_FALSE(recovered.tracker_hold);
  EXPECT_EQ(recovered.joint_rad, Joints{});
  motion.engage(origin, {}, 0.2, vision, kStart, 1.0);
  EXPECT_TRUE(motion.advance(hand, {}, vision, kStart + 20 * kMs, 1.020).tracker_hold);
  EXPECT_TRUE(motion.advance(hand, {}, vision, kStart + 40 * kMs, 1.040).tracker_hold);
  for (int i = 3; i <= 4; ++i) {
    hand.translation().x() += 0.09;
    EXPECT_TRUE(motion.advance(hand, {}, vision, kStart + i * 20 * kMs, 1.0 + i * 0.020).tracker_hold);
  }
  EXPECT_THROW(motion.advance(hand, {}, vision, kStart + 100 * kMs, 1.080), MotionRejected);
}

/** @brief 验回失败包含候选阶段、两项误差和目标及种子，便于离线复算。 */
TEST(Motion, LogsFlangeResidualsWithUnitsAndStage)
{
  StubKinematics solver;
  RelativeMotion motion(solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto hand = Eigen::Isometry3d::Identity();
  const GripperVision vision{kStart, kStart, 0.2};
  motion.engage(hand, {}, 0.2, vision, kStart, 1.0);
  solver.bias = 0.01;
  hand.translation().x() = 0.005;
  try {
    motion.advance(hand, {}, vision, kStart + 20 * kMs, 1.020);
    FAIL() << "超差候选必须拒绝";
  } catch (const MotionRejected &failure) {
    const std::string reason = failure.what();
    for (const auto fragment : {"路径候选", "10/3 mm", "0/0.03 rad", "目标 xyzw", "种子(rad)"}) {
      EXPECT_NE(reason.find(fragment), std::string::npos) << reason;
    }
  }
}

/** @brief 100 Hz 遥操下兼容短历史间隔和重复定位，满 40 ms 前不恢复，超时仍脱开。 */
TEST(Motion, HighRateRecoveryWaitsForElapsedDeviceTime)
{
  for (bool converges : {true, false}) {
    StubKinematics solver;  // 不连接硬件的运动学。
    auto limits = test_limits();  // 高跟随时间预算。
    limits.command_period_ns = 10 * kMs;
    RelativeMotion motion(solver, limits, Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
    BodySample body{Eigen::Isometry3d::Identity(), 100.0, 1};  // 非零设备时钟，覆盖秒数相减的舍入。
    const GripperVision vision{kStart, kStart, 0.2};  // 保持夹爪不动。
    motion.engage(body.pose, {}, 0.2, vision, kStart, body.time, &body);
    for (int i = 1; i <= 4; ++i) {
      ++body.seq;
      body.time = 100.0 + i * 0.008;  // 最近四个样本只跨 24 ms，需要回溯第五个。
      motion.advance(body.pose, {}, vision, kStart + i * 10 * kMs, body.time, &body);
    }
    const auto hold_start = kStart + 50 * kMs;  // 第一次异常定位的控制时刻。
    for (int tick = 0; tick <= 5; ++tick) {
      if (tick != 4) {  // 第三次收敛之后复用一拍，设备时间不前进。
        ++body.seq;
        const int index = std::min(tick, 4);  // 独立定位样本编号。
        body.time = 100.042 + index * 0.010;
        const double angle = converges ? 0.25 - index * 0.03 : 0.25;  // 偏离可信姿态，rad。
        body.pose.linear() = Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      }
      const auto now = hold_start + tick * 10 * kMs;  // 当前控制时刻。
      const auto step = motion.advance(body.pose, {}, vision, now, body.time, &body);  // 恢复拍不跳动。
      EXPECT_EQ(step.tracker_hold, !converges || tick < 5);
      EXPECT_EQ(step.joint_rad, Joints{});
    }
    const auto deadline = hold_start + 80 * kMs;  // 保持超时与频率无关。
    if (converges) {
      EXPECT_FALSE(motion.advance(body.pose, {}, vision, deadline, body.time, &body).tracker_hold);
    } else {
      EXPECT_THROW(motion.advance(body.pose, {}, vision, deadline, body.time, &body), MotionRejected);
    }
  }
}

/** @brief 回放脱敏的相对轨迹，覆盖收敛恢复、零步重锚及异常截止边界。 */
TEST(Motion, ReplaysTrackerConvergenceAndRejectsPersistentOffsets)
{
  // 使用设备相对毫秒、本体外推残差和相对可信姿态角，省去现场绝对标定。
  const std::array<double, 8> times{0, 15.98, 31.97, 55.94, 79.92, 95.90, 119.88, 135.86};
  const std::array<double, 8> errors{0, 0, 0, 0, 7.59, 8.00, 10.59, 12.94};
  const std::array<double, 8> angles{-0.025, -0.017, -0.0104, 0, 0.2639, 0.2342, 0.199, 0.1785};
  enum Scenario { Recovery, Offset, Oscillation, Drift, Duplicate, Reordered, Deadline };
  for (auto scenario : {Recovery, Offset, Oscillation, Drift, Duplicate, Reordered, Deadline}) {
    SCOPED_TRACE(scenario);
    StubKinematics solver;
    RelativeMotion motion(solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity(), 1.5);
    MotionCommand issued{};
    BodySample sample{};
    Eigen::Isometry3d hand;
    for (size_t i = 0; i < times.size(); ++i) {
      const double t = times[i] * 0.001;
      sample.time = 1.0 + t;
      sample.seq = i + 1;
      sample.pose.setIdentity();
      sample.pose.translation() = Eigen::Vector3d(0.4575 * t, errors[i] * 0.001, 0);
      double turn = angles[i];
      if (scenario == Offset && i > 4) {turn = angles[4];}
      if (scenario == Oscillation && i == 6) {turn = angles[5] + 0.01;}
      if (scenario == Drift && i == 6) {sample.pose.translation().y() = 0.025;}
      if (scenario == Duplicate && i == 6) {sample.seq = i; sample.time = 1 + times[5] * 0.001;}
      if (scenario == Reordered && i == 6) {sample.time = 1 + times[4] * 0.001;}
      sample.pose.linear() = Eigen::AngleAxisd(turn, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      hand = sample.pose;  // 模拟求解器只映射 X 和偏航，独立传入本体平移。
      hand.translation().y() = 0;
      const int64_t now = kStart + (scenario == Deadline && i == 7 ? 160 : i * 20) * kMs;
      const GripperVision vision{now, now, i >= 7 ? 0.9 : 0.2};
      if (i == 0) {
        issued = motion.engage(hand, {}, 0.2, vision, now, sample.time, &sample);
        continue;
      }
      if ((scenario == Reordered && i == 6) || (scenario == Deadline && i == 7)) {
        EXPECT_THROW(motion.advance(hand, issued.joint_rad, vision, now, sample.time, &sample), MotionRejected);
        break;
      }
      const auto next = motion.advance(hand, issued.joint_rad, vision, now, sample.time, &sample);
      if (i >= 4) {
        EXPECT_EQ(next.tracker_hold, i < 7 || scenario != Recovery);
        EXPECT_EQ(next.joint_rad, issued.joint_rad);
        EXPECT_EQ(next.gripper_opening, issued.gripper_opening);
      }
      issued = next;
    }
    if (scenario == Reordered || scenario == Deadline) {continue;}
    const auto now = kStart + 160 * kMs;
    const GripperVision vision{now, now, 0.2};
    ++sample.seq;
    sample.time += 0.020;
    if (scenario != Recovery) {
      EXPECT_THROW(motion.advance(hand, issued.joint_rad, vision, now, sample.time, &sample), MotionRejected);
      continue;
    }
    const auto stationary = motion.advance(hand, issued.joint_rad, vision, now, sample.time, &sample);
    EXPECT_EQ(stationary.joint_rad, issued.joint_rad);
    hand.translation().x() -= 0.005;
    sample.pose.translation().x() -= 0.005;
    ++sample.seq;
    sample.time += 0.020;
    const auto reversed = motion.advance(hand, issued.joint_rad, vision, now + 20*kMs, sample.time, &sample);
    EXPECT_NEAR(reversed.joint_rad[0] - issued.joint_rad[0], -0.0075, 1e-8);
  }
}

/** @brief 整个小幅目标逆解失败时，可以沿同一路径求可行短步。 */
TEST(Motion, RetriesSmallTargetAfterEndpointInverseFailure)
{
  StubKinematics solver;  // 超过 18 mm 的目标失败，较短的候选可以精确求解。
  solver.max_x_m = 0.018;
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 手持起点，对应关节零位。
  const GripperVision vision{kStart, kStart, 0.2};  // 全程有效的夹爪反馈。
  controller.engage(umi, {}, 0.2, vision, kStart);
  umi.translation().x() = 0.025;
  umi.rotate(Eigen::AngleAxisd(0.04, Eigen::Vector3d::UnitZ()));

  const auto cmd = controller.advance(umi, {}, vision, kStart + 20 * kMs);  // 通过验回的缩短指令。
  EXPECT_GT(cmd.joint_rad[0], 0.0);
  EXPECT_LE(cmd.joint_rad[0], solver.max_x_m);
  EXPECT_NEAR(cmd.joint_rad[1], 0.04 * cmd.joint_rad[0] / 0.025, 1e-9);
  EXPECT_GT(solver.inverse_calls, 1);
  EXPECT_LE(solver.inverse_calls, 7);
}

/** @brief 平移或转角超出局部范围时，整步失败仍须脱开。 */
TEST(Motion, RejectsLargeInputBeforeShorteningFailedEndpoint)
{
  StubKinematics solver;  // 若允许缩短，存在通过逆解的更短目标。
  solver.max_x_m = 0.018;
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  const auto initial = Eigen::Isometry3d::Identity();  // 手持起点锚点。
  const GripperVision vision{kStart, kStart, 0.2};  // 全程有效的夹爪反馈。
  controller.engage(initial, {}, 0.2, vision, kStart);

  auto long_translation = initial;  // 仅平移量超出局部范围。
  long_translation.translation().x() = 0.032;
  EXPECT_THROW(controller.advance(long_translation, {}, vision, kStart + 20 * kMs), MotionRejected);
  auto large_turn = initial;  // 平移量正常，仅转角超出局部范围。
  large_turn.translation().x() = 0.025;
  large_turn.rotate(Eigen::AngleAxisd(0.11, Eigen::Vector3d::UnitZ()));
  EXPECT_THROW(controller.advance(large_turn, {}, vision, kStart + 20 * kMs), MotionRejected);
  EXPECT_EQ(solver.inverse_calls, 2);
  EXPECT_NEAR(controller.input_step(large_turn, kStart + 20 * kMs).rotation_rad, 0.11, 1e-9);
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

/** @brief 回程折算前先检查大幅反向跳变，失败后保留本次锚点。 */
TEST(Motion, RejectsRealJumpBeforeReturnCompensation)
{
  StubKinematics solver;  // 第一轴直接映射手持 X。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 初始手持位姿。
  const GripperVision vision{kStart, kStart, 0.2};  // 短时间内保持有效。
  controller.engage(umi, {}, 0.2, vision, kStart);
  umi.translation().x() = 0.10;
  const auto first = controller.advance(umi, {}, vision, kStart + 20 * kMs);
  // 在回程折算前，原始反向请求超过 0.15 rad 的逆解连续性阈值。
  umi.translation().x() = 0.10 - 0.172637;
  try {
    controller.advance(umi, first.joint_rad, vision, kStart + 40 * kMs);
    FAIL() << "回程折算前应拒绝大幅反向跳变";
  } catch (const MotionRejected &failure) {
    const std::string detail = failure.what();  // 大幅请求触发逆解连续性保护。
    EXPECT_NE(detail.find("逆解发生关节跳变"), std::string::npos);
    EXPECT_NE(detail.find("0.172637"), std::string::npos);
  }
  umi.translation().x() = 0.10;
  const auto resumed = controller.advance(umi, first.joint_rad, vision, kStart + 60 * kMs);
  EXPECT_EQ(resumed.joint_rad, first.joint_rad);
  EXPECT_TRUE(resumed.base_from_tcp.matrix().isApprox(first.base_from_tcp.matrix(), 1e-9));
  Joints measured{};  // 重新接合以新实测位置为准。
  measured[0] = -0.5;
  controller.engage(umi, measured, 0.2, vision, kStart + 80 * kMs);
  const auto reset = controller.advance(umi, measured, vision, kStart + 100 * kMs);
  EXPECT_EQ(reset.joint_rad, measured);
}

/** @brief 拒绝后仍以最近接受的手持位姿和控制时刻为诊断参考。 */
TEST(Motion, ReportsUnclampedInputStepAfterRejection)
{
  StubKinematics solver;  // 以模拟关节跳变触发拒绝。
  RelativeMotion controller(
    solver, test_limits(), Eigen::Matrix3d::Identity(), Eigen::Isometry3d::Identity());
  auto umi = Eigen::Isometry3d::Identity();  // 手持尖端在桌面系中的位姿。
  const GripperVision vision{kStart, kStart, 0.2};  // 三次计算间视觉数据保持有效。
  controller.engage(umi, {}, 0.2, vision, kStart);

  umi.translation().x() = 0.010;
  umi.rotate(Eigen::AngleAxisd(0.04, Eigen::Vector3d::UnitZ()));
  const auto accepted = controller.advance(umi, {}, vision, kStart + 20 * kMs);  // 最近接受指令。
  umi.translation().x() += 0.003;
  umi.rotate(Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitZ()));
  solver.jump = 0.2;
  const int64_t now_ns = kStart + 56 * kMs;  // 模拟超过正常控制周期的间隔。
  EXPECT_THROW(controller.advance(umi, accepted.joint_rad, vision, now_ns), MotionRejected);

  const auto step = controller.input_step(umi, now_ns);  // 失败前的两个手持样本间隔与差量。
  EXPECT_NEAR(step.interval_ms, 36.0, 1e-9);
  EXPECT_NEAR(step.translation_mm, 3.0, 1e-9);
  EXPECT_NEAR(step.rotation_rad, 0.08, 1e-9);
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
    umi.translation().x() = tick * 0.02;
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
