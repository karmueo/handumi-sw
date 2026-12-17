/**
 * @file test_initial_pose.cpp
 * @brief 将全部服务重映射到测试专用路径，验证回位互斥和失联停止。
 */
#include "initial_pose.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

namespace umi_teleop
{
namespace
{
using Trigger = std_srvs::srv::Trigger;  ///< 模拟控制器与操作终端共用接口。
using namespace std::chrono_literals;

/** @brief 使用独立上下文和进程专用服务名，保证只访问本测试的模拟驱动。 */
TEST(InitialPose, RejectsConflictsAndStopsOnHeartbeatLoss)
{
  auto context = std::make_shared<rclcpp::Context>();  // 不使用任何外部命令行重映射。
  context->init(0, nullptr);
  const auto prefix = "/test_umi_pose_" + std::to_string(getpid());  // 隔离所有驱动服务。
  rclcpp::NodeOptions options;  // 对所有客户端和服务使用相同重映射。
  options.context(context).arguments({"--ros-args",
    "-r", "/robot_control/return_home:=" + prefix + "/driver_home",
    "-r", "/robot_control/set_initial_pose:=" + prefix + "/driver_save",
    "-r", "/umi/teleop/return_home_and_open:=" + prefix + "/open",
    "-r", "/umi/teleop/return_home:=" + prefix + "/home",
    "-r", "/umi/teleop/set_initial_pose:=" + prefix + "/save"});
  auto node = std::make_shared<rclcpp::Node>("mock_pose", options);  // 代替三个真机进程。
  std::string fault = "遥操已接合";  // 模拟遥操节点的门控原因。
  int stops = 0;  // 看门狗要求停止的次数。
  int saves = 0;  // 真实送达模拟驱动的保存请求数。
  std::shared_ptr<rmw_request_id_t> pending;  // 回位的模拟驱动故意延迟应答。
  auto driver = node->create_service<Trigger>(prefix + "/driver_home",
    [&](std::shared_ptr<rmw_request_id_t> id, Trigger::Request::SharedPtr) {pending = id;});
  auto saver = node->create_service<Trigger>(prefix + "/driver_save",
    [&](Trigger::Request::SharedPtr, Trigger::Response::SharedPtr response) {
      ++saves;
      response->success = true;
    });
  std::optional<Opening> feedback;  // 初始缺失夹爪反馈。
  std::vector<Opening> goals;  // 模拟驱动收到的全部开度命令。
  auto gripper = node->create_publisher<Opening>(prefix + "/gripper", 1);  // 仅测试话题。
  auto listener = node->create_subscription<Opening>(prefix + "/gripper", 1,
    [&](const Opening &goal) {goals.push_back(goal);});  // 模拟 Dex1-1。
  InitialPose proxy(*node, [&] {return fault;}, [&](const std::string &) {
    ++stops;
    proxy.cancel();
  }, gripper, [&] {return feedback;});
  auto home = node->create_client<Trigger>(prefix + "/home");  // 保存后普通回位。
  auto open = node->create_client<Trigger>(prefix + "/open");  // 手动 H 回位。
  auto save = node->create_client<Trigger>(prefix + "/save");  // 模拟终端 S。
  rclcpp::ExecutorOptions config;  // 保持与遥操相同的单线程执行顺序。
  config.context = context;
  rclcpp::executors::SingleThreadedExecutor executor(config);  // 只处理本测试节点。
  executor.add_node(node);
  const auto spin = [&](auto ready) {
      const auto end = std::chrono::steady_clock::now() + 3s;  // 防止测试无限等待。
      while (!ready() && std::chrono::steady_clock::now() < end) {
        executor.spin_once(5ms);
        proxy.poll();
      }
      return ready();
    };
  ASSERT_TRUE(home->wait_for_service(2s) && save->wait_for_service(2s));
  auto rejected = home->async_send_request(std::make_shared<Trigger::Request>());  // 已接合。
  ASSERT_TRUE(spin([&] {return rejected.wait_for(0ms) == std::future_status::ready;}));
  EXPECT_FALSE(rejected.get()->success);
  EXPECT_FALSE(pending);
  fault.clear();
  auto storing = save->async_send_request(std::make_shared<Trigger::Request>());  // 正常保存。
  ASSERT_TRUE(spin([&] {return storing.wait_for(0ms) == std::future_status::ready;}));
  EXPECT_TRUE(storing.get()->success);
  auto moving = home->async_send_request(std::make_shared<Trigger::Request>());  // 等待回位。
  ASSERT_TRUE(spin([&] {return pending != nullptr;}));
  EXPECT_TRUE(proxy.moving());
  auto conflict = save->async_send_request(std::make_shared<Trigger::Request>());  // 回位中禁止保存。
  ASSERT_TRUE(spin([&] {return conflict.wait_for(0ms) == std::future_status::ready;}));
  EXPECT_FALSE(conflict.get()->success);
  EXPECT_EQ(saves, 1);
  fault = "心跳丢失";
  proxy.poll();
  proxy.poll();
  EXPECT_EQ(stops, 1);
  EXPECT_TRUE(proxy.busy());
  EXPECT_FALSE(proxy.moving());
  Trigger::Response late;  // 停止之后即使收到成功应答也不报告到位。
  late.success = true;
  driver->send_response(*pending, late);
  ASSERT_TRUE(spin([&] {return moving.wait_for(0ms) == std::future_status::ready;}));
  EXPECT_FALSE(moving.get()->success);
  EXPECT_FALSE(proxy.busy());
  EXPECT_TRUE(goals.empty());
  pending.reset();
  fault.clear();
  ASSERT_TRUE(open->wait_for_service(2s));
  ASSERT_TRUE(spin([&] {return gripper->get_subscription_count() > 0;}));
  auto missing = open->async_send_request(std::make_shared<Trigger::Request>());  // 无反馈。
  ASSERT_TRUE(spin([&] {return missing.wait_for(0ms) == std::future_status::ready;}));
  EXPECT_FALSE(missing.get()->success);
  EXPECT_FALSE(pending);
  EXPECT_TRUE(goals.empty());
  feedback.emplace();
  feedback->opening = 0.25F;
  EXPECT_FALSE(valid_right(*feedback));
  feedback->right_feedback_epoch = 42;
  feedback->left_feedback_epoch = 7;
  EXPECT_FALSE(valid_right(*feedback));
  feedback->left_feedback_epoch = 0;
  EXPECT_TRUE(valid_right(*feedback));
  auto manual = open->async_send_request(std::make_shared<Trigger::Request>());  // 手动回位。
  ASSERT_TRUE(spin([&] {return pending && !goals.empty();}));
  ASSERT_EQ(goals.size(), 1u);
  EXPECT_EQ(goals.front().opening, 1.0F);
  EXPECT_EQ(goals.front().left_feedback_epoch, 0u);
  EXPECT_EQ(goals.front().right_feedback_epoch, 42u);
  driver->send_response(*pending, late);
  for (int i = 0; i < 5; ++i) {
    executor.spin_once(5ms);
    proxy.poll();
  }
  EXPECT_TRUE(proxy.busy());
  EXPECT_NE(manual.wait_for(0ms), std::future_status::ready);
  feedback->opening = 0.995F;
  ASSERT_TRUE(spin([&] {return manual.wait_for(0ms) == std::future_status::ready;}));
  EXPECT_TRUE(manual.get()->success);
  EXPECT_EQ(goals.size(), 1u);
  EXPECT_EQ(stops, 1);
  pending.reset();
  auto interrupted = open->async_send_request(std::make_shared<Trigger::Request>());  // 回位中重连。
  ASSERT_TRUE(spin([&] {return pending && goals.size() == 2;}));
  ++feedback->right_feedback_epoch;
  proxy.poll();
  EXPECT_EQ(stops, 2);
  driver->send_response(*pending, late);
  ASSERT_TRUE(spin([&] {return interrupted.wait_for(0ms) == std::future_status::ready;}));
  EXPECT_FALSE(interrupted.get()->success);
  context->shutdown("测试完成");
}
}  // namespace
}  // namespace umi_teleop
