/**
 * @file canfd.hpp
 * @brief 将录制和控制共用的七轴目标转换为 RM75B CANFD 消息。
 */
#pragma once

#include "control.hpp"

#include <rm_ros_interfaces/msg/jointpos.hpp>
#include <array>

namespace umi_teleop
{
using Jointpos = rm_ros_interfaces::msg::Jointpos;  ///< 使用驱动轨迹配置的标准透传消息。

/**
 * @brief 两种跟随模式均交由 RM 驱动应用轨迹参数。
 * @param mode 节点启动时选择的跟随模式。
 * @param joints 从 joint1 到 joint7 的目标角度，单位 rad。
 * @return 七轴标准关节消息，扩展轴固定为零。
 */
inline Jointpos joint_command(ControlMode mode, const std::array<float, 7> &joints)
{
  Jointpos target;  // 与录制标签一致的七轴目标。
  target.joint.assign(joints.begin(), joints.end());
  target.dof = 7;
  target.expand = 0.0F;
  target.follow = mode.high_follow;
  return target;
}
}  // namespace umi_teleop
