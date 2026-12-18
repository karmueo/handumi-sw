/**
 * @file test_canfd.cpp
 * @brief 不连接控制器，验证两种跟随模式共用标准 CANFD 透传接口。
 */
#include "canfd.hpp"

#include <gtest/gtest.h>

namespace umi_teleop
{
namespace
{
constexpr std::array<float, 7> kAngles{0.1F, -0.2F, 0.3F, 0.4F, -0.5F, 0.6F, 0.7F};  ///< 模拟七轴弧度。

/** @brief 两种模式都使用驱动配置，七轴消息仅跟随标志不同。 */
TEST(Canfd, BothModesUseStandardDriverParameters)
{
  const Jointpos low = joint_command(ControlMode::parse("low_50hz"), kAngles);  // 低跟随消息。
  const Jointpos high = joint_command(ControlMode::parse("high_100hz"), kAngles);  // 高频透传消息。
  EXPECT_FALSE(low.follow);
  EXPECT_TRUE(high.follow);
  for (const auto *msg : {&low, &high}) {
    EXPECT_EQ(msg->dof, 7);
    EXPECT_FLOAT_EQ(msg->expand, 0.0F);
    ASSERT_EQ(msg->joint.size(), kAngles.size());
    EXPECT_TRUE(std::equal(msg->joint.begin(), msg->joint.end(), kAngles.begin()));
  }
}
}  // namespace
}  // namespace umi_teleop
