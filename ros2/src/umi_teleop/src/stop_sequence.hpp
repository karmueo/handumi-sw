/**
 * @file stop_sequence.hpp
 * @brief CANFD 停发后的两次停止请求与重接合门控。
 */
#pragma once

#include <cstdint>

namespace umi_teleop
{
/** @brief 首次停止立即发送，二次停止等待首个请求结束且透传命令静默。 */
class StopSequence
{
public:
  /**
   * @brief 配置停止请求的静默窗口与应答期限。
   * @param quiet_ns 停发透传到允许发送二次停止的间隔，单位纳秒。
   * @param timeout_ns 单次停止请求的应答期限，单位纳秒。
   */
  StopSequence(int64_t quiet_ns, int64_t timeout_ns)
  : quiet_ns_(quiet_ns), timeout_ns_(timeout_ns)
  {
  }

  /** @brief 开始或重试完整序列，调用方随后立即发出首次请求。 */
  void begin(int64_t now_ns)
  {
    phase_ = Phase::first_request;
    command_stopped_ns_ = now_ns;
    request_ns_ = now_ns;
  }

  /** @brief 返回是否正在等待首次或二次应答，或等待静默窗口。 */
  bool running() const
  {
    return phase_ != Phase::idle && phase_ != Phase::failed;
  }

  /** @brief 返回二次停止是否失败，失败需操作员发起一次完整重试。 */
  bool failed() const
  {
    return phase_ == Phase::failed;
  }

  /** @brief 区分待应答的是首次还是二次停止，供错误状态说明。 */
  bool final_request() const
  {
    return phase_ == Phase::final_request;
  }

  /** @brief 判断尚待应答的请求是否超过单调时钟期限。 */
  bool expired(int64_t now_ns) const
  {
    return (phase_ == Phase::first_request || phase_ == Phase::final_request) &&
      now_ns - request_ns_ >= timeout_ns_;
  }

  /** @brief 接受当前请求的成功、失败或超时结果，只有二次成功允许重新接合。 */
  void complete(bool success)
  {
    if (phase_ == Phase::first_request) {
      phase_ = Phase::quiet;
    } else if (phase_ == Phase::final_request) {
      phase_ = success ? Phase::idle : Phase::failed;
    }
  }

  /** @brief 首次请求已结束且静默足够久时，开始二次请求并由调用方立即发送。 */
  bool begin_final(int64_t now_ns)
  {
    if (phase_ != Phase::quiet || now_ns - command_stopped_ns_ < quiet_ns_) {
      return false;
    }
    phase_ = Phase::final_request;
    request_ns_ = now_ns;
    return true;
  }

private:
  /** @brief 停止序列或故障锁定的当前阶段。 */
  enum class Phase {idle, first_request, quiet, final_request, failed};

  int64_t quiet_ns_;  ///< 停发透传到二次停止之间的静默窗口。
  int64_t timeout_ns_;  ///< 每次停止的单独应答期限。
  int64_t command_stopped_ns_{0};  ///< 本轮停发透传的单调时钟时刻。
  int64_t request_ns_{0};  ///< 当前待应答请求的单调时钟起点。
  Phase phase_{Phase::idle};  ///< 初始与成功结束时允许正常接合检查。
};
}  // namespace umi_teleop
