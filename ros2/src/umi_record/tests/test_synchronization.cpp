/**
 * @file test_synchronization.cpp
 * @brief 验证相机时间线和下一拍动作所需的 ROS 对齐边界。
 */
#include "synchronization.hpp"
#include <gtest/gtest.h>

namespace umi_record
{
/** @brief 观测允许前后对齐，命令禁止取相机时刻之后的值。 */
TEST(Synchronization, MatchesObservationsAndCausalCommands)
{
  Timeline<int> samples;  // 以样本值区别不同接合带来的命令。
  samples.push(120, 2);
  samples.push(60, 1);
  samples.push(80, 2);

  EXPECT_EQ(samples.nearest(109, 40)->stamp, 120);
  EXPECT_EQ(samples.nearest(100, 40)->stamp, 80);
  EXPECT_EQ(samples.at_or_before(109, 40, [](int id) {return id == 2;})->stamp, 80);
  EXPECT_EQ(samples.at_or_before(109, 40, [](int id) {return id == 1;}), nullptr);
  EXPECT_EQ(samples.nearest(200, 40), nullptr);
}

/** @brief 缺帧和倒退不能被固定帧率的时间轴压缩。 */
TEST(Synchronization, RejectsMissingAndNonmonotonicFrames)
{
  FrameClock frames;  // 只有新回合可以重置时钟。
  constexpr Timestamp gap = 50'000'000;  // 30 Hz 时允许的最大间隔。
  ASSERT_FALSE(frames.accept(1, gap));
  ASSERT_FALSE(frames.accept(33'333'334, gap));
  EXPECT_EQ(frames.accept(33'333'334, gap), "腕部相机时间戳重复，时间戳 33333334 ns");
  EXPECT_EQ(frames.accept(30'000'000, gap), "腕部相机时间戳倒退 3.33 ms");
  EXPECT_EQ(frames.accept(133'333'334, gap), "腕部相机帧间隔 100.00 ms，上限 50.00 ms");
  EXPECT_TRUE(frames.accept(100'000'000, gap));  // 无后续帧，不猜测缺口。
  EXPECT_TRUE(frames.accept(100'000'000, gap, 166'666'667));  // 两次连续丢帧。
}

/** @brief 只给孤立缺帧生成中间时刻，禁止一秒内反复复制图像。 */
TEST(Synchronization, FillsOneIsolatedGap)
{
  FrameClock frames;  // 从真实帧时间估算缺帧中点。
  constexpr Timestamp gap = 50'000'000;  // 默认触发检查的间隔。
  ASSERT_FALSE(frames.accept(1, gap));
  ASSERT_FALSE(frames.accept(66'666'667, gap, 100'000'000));
  EXPECT_EQ(frames.fill_stamp(), 33'333'334);
  ASSERT_FALSE(frames.accept(100'000'000, gap));
  EXPECT_FALSE(frames.fill_stamp());
  EXPECT_EQ(frames.accept(166'666'666, gap, 200'000'000),
    "腕部相机帧间隔 66.67 ms，上限 50.00 ms，1 秒内再次缺帧");
}

/** @brief 延迟后赶回的真实帧全部保留，跨过一秒统计边界时也能恢复。 */
TEST(Synchronization, AcceptsRecoveredCameraJitter)
{
  FrameClock frames;  // 第 31 张图像晚到 23 ms，下一张回到正常时刻。
  constexpr Timestamp gap = 50'000'000;  // 默认相邻间隔阈值。
  for (int index = 0; index < 30; ++index) {
    ASSERT_FALSE(frames.accept(1 + index * 33'333'333, gap));
  }
  ASSERT_FALSE(frames.accept(1'023'000'000, gap, 1'033'333'333));
  EXPECT_FALSE(frames.fill_stamp());
  ASSERT_FALSE(frames.accept(1'033'333'333, gap));
  EXPECT_FALSE(frames.fill_stamp());
  ASSERT_FALSE(frames.accept(1'066'666'667, gap));
}

/** @brief 持续偏离 30 FPS 会被检查出来，实际 30 Hz 会继续写入。 */
TEST(Synchronization, RejectsIncompatibleCadence)
{
  FrameClock early;  // 40 FPS 相机。
  FrameClock nominal;  // 30 FPS 相机。
  constexpr Timestamp gap = 50'000'000;  // 两者单帧间隔均会通过该阈值。
  for (int index = 0; index < 30; ++index) {
    ASSERT_FALSE(early.accept(1 + index * 25'000'000, gap));
    ASSERT_FALSE(nominal.accept(1 + index * 33'333'333, gap));
  }
  EXPECT_TRUE(early.accept(1 + 30 * 25'000'000, gap));
  EXPECT_FALSE(nominal.accept(1 + 30 * 33'333'333, gap));
}

/** @brief 回合只会被录制与保存按键之间的脱开状态取消。 */
TEST(Synchronization, LateStatusCannotInvalidateBeyondSaveCutoff)
{
  using namespace std::chrono_literals;
  const auto time = std::chrono::steady_clock::time_point{};  // 以单调零点测试等待边界。
  const SaveCutoff cutoff{100, 200, time + 40ms};  // 两个 ROS 时间戳限定此回合。

  EXPECT_FALSE(cutoff.grace_elapsed(time + 39ms));
  EXPECT_TRUE(cutoff.grace_elapsed(time + 40ms));
  EXPECT_FALSE(cutoff.invalidated_by(99, false, false));
  EXPECT_FALSE(cutoff.invalidated_by(150, true, true));
  EXPECT_TRUE(cutoff.invalidated_by(150, false, true));
  EXPECT_TRUE(cutoff.invalidated_by(199, true, false));
  EXPECT_TRUE(cutoff.invalidated_by(200, false, false));
  EXPECT_FALSE(cutoff.invalidated_by(201, false, false));
}

/** @brief 录制中按 H 回位保存时，计划脱开之后同一接合的脱开状态有效，但仍拒绝脱开前故障或切换接合。 */
TEST(Synchronization, SaveCutoffAllowsPlannedDisengageDuringReturnToSave)
{
  using namespace std::chrono_literals;
  const auto time = std::chrono::steady_clock::time_point{};  // 以单调零点构造测试边界。
  const SaveCutoff cutoff{100, 300, time + 40ms, Timestamp{200}};  // 200 ns 为按 H 主动脱开的时刻。

  EXPECT_FALSE(cutoff.invalidated_by(99, false, false));
  EXPECT_FALSE(cutoff.invalidated_by(150, true, true));
  EXPECT_TRUE(cutoff.invalidated_by(150, false, true));
  EXPECT_TRUE(cutoff.invalidated_by(200, false, true));
  EXPECT_TRUE(cutoff.invalidated_by(200, true, false));
  EXPECT_FALSE(cutoff.invalidated_by(201, false, true));
  EXPECT_FALSE(cutoff.invalidated_by(300, false, true));
  EXPECT_TRUE(cutoff.invalidated_by(250, false, false));
  EXPECT_FALSE(cutoff.invalidated_by(301, false, false));
}
}  // namespace umi_record
