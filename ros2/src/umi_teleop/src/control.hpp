/**
 * @file control.hpp
 * @brief 绑定 CANFD 发送周期与跟随模式，按单调时间统计接合期间的节拍。
 */
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace umi_teleop
{
/** @brief 节点启动时固定的控制模式。 */
struct ControlMode
{
  bool high_follow;  ///< 写入标准关节透传消息的跟随标志。

  /**
   * @brief 校验启动参数，拒绝未知模式。
   * @param name 跟随模式名称。
   * @return 发送周期和跟随标志固定配对的控制模式。
   */
  static ControlMode parse(const std::string &name)
  {
    if (name == "low_50hz") {return {false};}
    if (name == "high_100hz") {return {true};}
    throw std::invalid_argument("control_mode 仅支持 low_50hz 或 high_100hz，收到 " + name);
  }

  /** @brief 返回控制循环和限速共用的目标周期，单位 ms。 */
  constexpr std::chrono::milliseconds period() const
  {
    return std::chrono::milliseconds(high_follow ? 10 : 20);
  }

  /** @brief 返回限速与节拍统计共用的控制周期，单位 ns。 */
  constexpr int64_t period_ns() const {return std::chrono::nanoseconds(period()).count();}

  /** @brief 返回两拍后失效的 DDS 指令寿命。 */
  constexpr std::chrono::milliseconds lifespan() const {return 2 * period();}
};

/** @brief 固定空间的时间窗口统计，避免每拍写日志或分配内存。 */
struct TimingStats
{
  unsigned count{0};  ///< 样本总数。
  unsigned over{0};  ///< 严格超过目标周期的样本数。
  int64_t sum_ns{0};  ///< 累计时长，单位 ns。
  int64_t max_ns{0};  ///< 最大时长，单位 ns。

  /** @brief 累计实测时长 elapsed_ns 并与周期 period_ns 比较，两者均为 ns。 */
  void add(int64_t elapsed_ns, int64_t period_ns)
  {
    ++count;
    over += elapsed_ns > period_ns;
    sum_ns += elapsed_ns;
    max_ns = std::max(max_ns, elapsed_ns);
  }

  /** @brief 返回平均毫秒数，窗口为空时返回零。 */
  double mean_ms() const {return count ? sum_ns * 1e-6 / count : 0.0;}
};

/** @brief 区分调度间隔、执行耗时和发布间隔，窗口切换时保留上拍时刻。 */
class ControlMonitor
{
public:
  /** @brief 以当前模式的控制周期作为超期判据。 */
  explicit ControlMonitor(ControlMode mode)
  : period_ns_(mode.period_ns()) {}

  /** @brief 开始新接合，清除上次接合的单调时钟基准与统计。 */
  void engage(int64_t now_ns)
  {
    last_tick_.reset();
    last_publish_.reset();
    clear_window(now_ns);
  }

  /** @brief 记录定时器回调入口的单调时间，单位 ns。 */
  void begin_tick(int64_t now_ns)
  {
    if (last_tick_) {interval.add(now_ns - *last_tick_, period_ns_);}
    last_tick_ = now_ns;
  }

  /** @brief 记录调用 ROS 关节发布接口前的单调时间，单位 ns。 */
  void publish(int64_t now_ns)
  {
    if (last_publish_) {command.add(now_ns - *last_publish_, period_ns_);}
    last_publish_ = now_ns;
  }

  /** @brief 与 begin_tick 配对计算耗时，窗口满五秒时返回 true。 */
  bool end_tick(int64_t now_ns)
  {
    duration.add(now_ns - last_tick_.value(), period_ns_);
    return now_ns - window_ns_ >= 5'000'000'000;
  }

  /** @brief 从指定单调时刻（ns）开始新窗口，跨窗口间隔计入下一窗口。 */
  void clear_window(int64_t now_ns)
  {
    window_ns_ = now_ns;
    interval = {};
    duration = {};
    command = {};
  }

  TimingStats interval;  ///< 定时器回调间隔。
  TimingStats duration;  ///< 控制回调执行时长。
  TimingStats command;  ///< 相邻 ROS 关节指令发布间隔。

private:
  int64_t period_ns_;  ///< 目标发送周期，单位 ns。
  int64_t window_ns_{0};  ///< 当前统计窗口起点，单位 ns。
  std::optional<int64_t> last_tick_;  ///< 最近的回调入口，单位 ns。
  std::optional<int64_t> last_publish_;  ///< 最近的关节指令发布时刻，单位 ns。
};
}  // namespace umi_teleop
