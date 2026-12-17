/**
 * @file initial_pose.hpp
 * @brief 在遥操节点的单线程执行器内串行代理控制器初始位姿服务。
 */
#pragma once

#include <rclcpp/rclcpp.hpp>
#include <rm_ros_interfaces/msg/dex1_opening.hpp>
#include <std_srvs/srv/trigger.hpp>

#include <chrono>
#include <cmath>
#include <functional>
#include <future>
#include <optional>
#include <string>

namespace umi_teleop
{
using Opening = rm_ros_interfaces::msg::Dex1Opening;  ///< 右侧实测开度或同代目标。

/** @brief 仅接受带有效右侧反馈代次的归一化实测值。 */
inline bool valid_right(const Opening &state)
{
  return state.left_feedback_epoch == 0 && state.right_feedback_epoch != 0 &&
         std::isfinite(state.opening) && state.opening >= 0.0F && state.opening <= 1.0F;
}

/** @brief 构造只作用于当前右夹爪反馈代次的目标。 */
inline Opening right_target(const Opening &state, float ratio)
{
  Opening target;  // 左侧代次保持零，不控制左爪。
  target.right_feedback_epoch = state.right_feedback_epoch;
  target.opening = ratio;
  return target;
}

/** @brief 调用驱动并延迟答复终端，等待期间继续处理反馈、心跳及停止请求。 */
class InitialPose
{
  using Trigger = std_srvs::srv::Trigger;  ///< 驱动和终端共用的操作接口。
  using Gripper = rclcpp::Publisher<Opening>;  ///< 与遥操共用开度发布器。
  using Clock = std::chrono::steady_clock;  ///< 驱动应答超时使用单调时钟。
  using Server = rclcpp::Service<Trigger>;  ///< 面向录制终端的代理服务。
  using Client = rclcpp::Client<Trigger>;  ///< 面向 RM 驱动的异步客户端。

public:
  /**
   * @brief 注册回位和保存服务，不在构造时发送任何驱动请求。
   * @param node 所属的单线程遥操节点。
   * @param problem 返回当前禁止操作的原因，空字符串表示允许。
   * @param stop 请求遥操节点执行完整停止序列。
   * @param gripper 夹爪开度命令发布器。
   * @param feedback 返回新鲜实测开度，缺失或过期时为空。
   */
  InitialPose(rclcpp::Node &node, std::function<std::string()> problem,
    std::function<void(const std::string &)> stop, Gripper::SharedPtr gripper,
    std::function<std::optional<Opening>()> feedback)
  : logger_(node.get_logger()), problem_(std::move(problem)), stop_(std::move(stop)),
    gripper_(std::move(gripper)), feedback_(std::move(feedback))
  {
    home_ = node.create_client<Trigger>("/robot_control/return_home");
    save_ = node.create_client<Trigger>("/robot_control/set_initial_pose");
    home_service_ = serve(node, "return_home", true);
    open_service_ = serve(node, "return_home_and_open", true, true);
    save_service_ = serve(node, "set_initial_pose", false);
  }

  /** @brief 有未结束的驱动请求时，禁止接合或启动另一项操作。 */
  bool busy() const {return request_.has_value();}

  /** @brief 判断是否需要对在途回位请求执行停止。 */
  bool moving() const {return busy() && returning_ && !cancelled_;}

  /** @brief 标记已要求停止，仍等待原请求结束，避免与接合交错。 */
  void cancel() {cancelled_ = true;}

  /** @brief 返回用于预览的进度文字。 */
  std::string detail() const
  {
    if (!returning_) {
      return "正在保存初始位姿";
    }
    if (cancelled_) {
      return "正在停止回位";
    }
    return opening_ ? "正在回位并张开夹爪" : "正在返回初始位姿，按 D 停止";
  }

  /** @brief 非阻塞检查驱动结果，回位期间失去操作员或关节反馈时请求停止。 */
  void poll()
  {
    using namespace std::chrono_literals;
    if (!busy()) {
      return;
    }
    const auto state = opening_ ? feedback_() : std::nullopt;  // 防止重连后的全开反馈完成旧请求。
    if (moving() && opening_ &&
      (!state || !valid_right(*state) || state->right_feedback_epoch != opening_epoch_))
    {
      stop_("右夹爪反馈失效或代次改变，停止回位");
    }
    Trigger::Response response;  // 仅有驱动明确确认成功才报告完成。
    if (arm_arrived_) {
      response.success = true;
    } else if (request_->wait_for(0ms) == std::future_status::ready) {
      try {
        response = *request_->get();
      } catch (const std::exception &error) {
        response.message = error.what();
      }
    } else if (Clock::now() >= deadline_) {
      (returning_ ? home_ : save_)->remove_pending_request(*request_);
      response.message = "驱动应答超时，结果未知，请核实控制器状态";
    } else {
      if (moving()) {
        const auto reason = problem_();  // 操作过程中仍需持续满足回位条件。
        if (!reason.empty()) {
          stop_(reason);
        }
      }
      return;
    }
    if (cancelled_ && returning_) {
      response.success = false;
      response.message = "已请求停止回位，请确认机械臂已静止";
    } else if (moving() && !response.success) {
      stop_("回位失败，已请求停止");
    }
    if (opening_ && response.success) {
      // 机械臂原地回位时可能先于夹爪完成，给 Dex1-1 留出全行程时间。
      arm_arrived_ = true;
      if (!state || state->opening < 0.98F) {
        if (Clock::now() < started_ + 2s && problem_().empty()) {
          return;
        }
        response.success = false;
        response.message = "机械臂已回位，未确认夹爪全开，请检查 Dex1-1";
      }
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      Clock::now() - started_).count();  // 驱动应答耗时，单位毫秒。
    RCLCPP_INFO(logger_, "%s%s，耗时 %ld ms，驱动应答 %s",
      returning_ ? "返回初始位姿" : "设置初始位姿", response.success ? "成功" : "失败",
      static_cast<long>(elapsed), response.message.c_str());
    request_.reset();
    server_->send_response(*header_, response);
    server_.reset();
    header_.reset();
  }

private:
  /** @brief 建立服务并在同一回调内完成互斥检查与驱动请求提交。 */
  Server::SharedPtr serve(rclcpp::Node &node, const std::string &name, bool returning,
    bool opening = false)
  {
    return node.create_service<Trigger>("/umi/teleop/" + name,
      [this, returning, opening](Server::SharedPtr server, std::shared_ptr<rmw_request_id_t> header,
        Trigger::Request::SharedPtr) {
        using namespace std::chrono_literals;
        const auto &client = returning ? home_ : save_;  // 仅转发当前选择的操作。
        Trigger::Response rejected;  // 请求未提交时立即答复。
        rejected.message = busy() ? "初始位姿操作尚未结束" : problem_();
        if (rejected.message.empty() && !client->service_is_ready()) {
          rejected.message = "机械臂驱动初始位姿服务不可用";
        }
        const auto state = opening ? feedback_() : std::nullopt;  // 检查和下发使用同一份反馈。
        if (rejected.message.empty() && opening &&
          (gripper_->get_subscription_count() == 0 || !state || !valid_right(*state)))
        {
          rejected.message = "Dex1-1 命令订阅或开度反馈不可用，未执行回位和张爪";
        }
        if (rejected.message.empty()) {
          try {
            request_.emplace(client->async_send_request(std::make_shared<Trigger::Request>()));
            header_ = header;
            server_ = server;
            returning_ = returning;
            opening_ = opening;
            arm_arrived_ = false;
            cancelled_ = false;
            started_ = Clock::now();
            deadline_ = started_ + (returning ? 125s : 5s);
            if (opening_) {
              opening_epoch_ = state->right_feedback_epoch;
              try {
                gripper_->publish(right_target(*state, 1.0F));
              } catch (const std::exception &error) {
                RCLCPP_ERROR(logger_, "夹爪命令发送失败，%s", error.what());
                stop_("张爪失败，已请求停止回位");
                return;
              }
            }
            RCLCPP_INFO(logger_, "已提交%s请求", opening ? "回位并张爪" :
              (returning ? "回位" : "设置初始位姿"));
            return;
          } catch (const std::exception &error) {
            rejected.message = error.what();
          }
        }
        RCLCPP_WARN(logger_, "%s请求被拒绝，%s",
          returning ? "回位" : "设置初始位姿", rejected.message.c_str());
        server->send_response(*header, rejected);
      });
  }

  rclcpp::Logger logger_;  ///< 持久记录驱动请求、耗时与失败原因。
  Clock::time_point started_{};  ///< 当前驱动请求提交时间。
  std::function<std::string()> problem_;  ///< 接合、停止与反馈状态检查。
  std::function<void(const std::string &)> stop_;  ///< 复用遥操的两次停止请求。
  Gripper::SharedPtr gripper_;  ///< 仅手动回位时发布一次全开目标。
  std::function<std::optional<Opening>()> feedback_;  ///< 读取右夹爪实时开度和代次。
  uint64_t opening_epoch_{0};  ///< 本次手动张爪绑定的右侧代次。
  Server::SharedPtr open_service_;  ///< H 专用回位并张爪入口。
  bool opening_{false};  ///< 当前回位需要确认夹爪全开。
  bool arm_arrived_{false};  ///< 已消费机械臂成功应答，仍在等待夹爪。
  Client::SharedPtr home_, save_;  ///< 控制器回位、保存服务。
  Server::SharedPtr home_service_, save_service_;  ///< 终端回位、保存入口。
  Server::SharedPtr server_;  ///< 等待答复的终端服务。
  std::shared_ptr<rmw_request_id_t> header_;  ///< 原始终端请求编号。
  std::optional<Client::FutureAndRequestId> request_;  ///< 唯一的在途驱动请求。
  Clock::time_point deadline_{};  ///< 最迟允许的应答时间。
  bool returning_{false};  ///< 当前操作是否会驱动机械臂运动。
  bool cancelled_{false};  ///< 已请求停止，禁止将迟到应答报告为回位成功。
};
}  // namespace umi_teleop
