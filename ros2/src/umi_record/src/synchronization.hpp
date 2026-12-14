/**
 * @file synchronization.hpp
 * @brief 以腕部相机为基准关联 ROS 时间线，检查固定 30 FPS 的连续性。
 */
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

namespace umi_record
{
using Timestamp = std::int64_t;  ///< 同一 ROS 时钟的时间戳，单位 ns。

/** @brief 封口时等待晚到的接合状态，区分普通保存与回位保存的脱开边界。 */
struct SaveCutoff
{
  Timestamp capture_started;  ///< 开始录制的 ROS 时间，单位 ns。
  Timestamp save_requested;  ///< 按下保存或回位保存完成的 ROS 时间，单位 ns。
  std::chrono::steady_clock::time_point grace_until;  ///< 等待晚到状态的单调时钟截止时刻。
  std::optional<Timestamp> teleop_ended{};  ///< 录制中按 H 主动脱开遥操的 ROS 时间，单位 ns；普通保存为空。

  /**
   * @brief 判断一条状态是否证明录制期间在允许范围内异常脱开或切换接合。
   * @param stamp 状态发布的 ROS 时间，单位 ns。
   * @param enabled 遥操是否仍接合。
   * @param same_engagement 状态是否属于录制对应的接合编号。
   */
  bool invalidated_by(Timestamp stamp, bool enabled, bool same_engagement) const
  {
    if (stamp < capture_started || stamp > save_requested) {
      return false;
    }
    if (!same_engagement) {
      return true;
    }
    const Timestamp enabled_until = teleop_ended.value_or(save_requested);  // 计划脱开后允许处于脱开状态。
    return stamp <= enabled_until && !enabled;
  }

  /** @brief 判断晚到状态的等待窗口是否已经结束。 */
  bool grace_elapsed(std::chrono::steady_clock::time_point current) const
  {
    return current >= grace_until;
  }
};

/**
 * @brief 保存有限数量的时间样本，允许不同 DDS 回调乱序到达。
 * @tparam T 传感器数值或目标。
 */
template<typename T>
class Timeline
{
public:
  struct Sample
  {
    Timestamp stamp;  ///< 样本时间戳，单位 ns。
    T value;  ///< 此时刻对应的数据。
  };

  /**
   * @brief 按时间插入样本，同时间戳的新样本替换旧样本。
   * @param stamp 样本时间戳，单位 ns。
   * @param value 样本值。
   */
  void push(Timestamp stamp, T value)
  {
    const auto position = std::lower_bound(
      samples_.begin(), samples_.end(), stamp,
      [](const Sample & sample, Timestamp time) {return sample.stamp < time;});
    if (position != samples_.end() && position->stamp == stamp) {
      position->value = std::move(value);
    } else {
      samples_.insert(position, {stamp, std::move(value)});
    }
    if (samples_.size() > kCapacity) {
      samples_.pop_front();
    }
  }

  /**
   * @brief 选取偏差允许范围内的最近观测，等距时取较早的一条。
   * @param stamp 相机时间戳，单位 ns。
   * @param skew 最大绝对偏差，单位 ns。
   * @return 能对齐的观测，缺少观测时为空。
   */
  const Sample * nearest(Timestamp stamp, Timestamp skew) const
  {
    const Sample * closest = nullptr;  // 遍历过程中偏差最小的样本。
    for (const auto & sample : samples_) {
      if (std::abs(sample.stamp - stamp) <= skew &&
        (!closest || std::abs(sample.stamp - stamp) < std::abs(closest->stamp - stamp)))
      {
        closest = &sample;
      }
    }
    return closest;
  }

  /**
   * @brief 按命令发布时间选取相机帧时刻已发出的最新命令。
   * @param stamp 相机时间戳，单位 ns。
   * @param skew 最大允许命令年龄，单位 ns。
   * @param matches 判断命令是否属于当前接合。
   * @return 满足接合和时间约束的命令，缺少命令时为空。
   */
  template<typename Predicate>
  const Sample * at_or_before(Timestamp stamp, Timestamp skew, Predicate matches) const
  {
    for (auto sample = samples_.rbegin(); sample != samples_.rend(); ++sample) {
      if (sample->stamp <= stamp && stamp - sample->stamp <= skew && matches(sample->value)) {
        return &*sample;
      }
    }
    return nullptr;
  }

private:
  static constexpr std::size_t kCapacity = 128;  ///< 每路最多保留的样本数。
  std::deque<Sample> samples_;  ///< 按 ROS 时间从早到晚排列的样本。
};

/** @brief 检查真实腕相机的帧率，区分调度抖动、孤立缺帧和持续丢帧。 */
class FrameClock
{
public:
  /**
   * @brief 校验相机时间线，疑似延迟的单帧等待下一张确认是否赶回正常节拍。
   * @param stamp 相机时间戳，单位 ns。
   * @param max_gap 连续图像之间允许的最大间隔，单位 ns。
   * @param next 下一张真实图像的时间戳（ns），保存末尾可能没有后续图像。
   * @return 无错误时为空；失败时包含可用于终端提示的原因。
   */
  std::optional<std::string> accept(
    Timestamp stamp, Timestamp max_gap, std::optional<Timestamp> next = std::nullopt)
  {
    fill_stamp_.reset();
    if (!stamps_.empty()) {
      const auto interval = stamp - stamps_.back();  // 当前图片距上一张图片的时间。
      if (interval == 0) {
        return "腕部相机时间戳重复，时间戳 " + std::to_string(stamp) + " ns";
      }
      if (interval < 0) {
        return "腕部相机时间戳倒退 " + milliseconds(-interval);
      }
      if (interval > max_gap) {
        const auto reason = "腕部相机帧间隔 " + milliseconds(interval) +
          "，上限 " + milliseconds(max_gap);  // 首次超限原因。
        if (!next || *next <= stamp || interval > 80'000'000) {
          return reason;
        }
        const auto following = *next - stamp;  // 后一真实帧间隔，单位 ns。
        const auto span = *next - stamps_.back();  // 三张真实图像的总跨度，单位 ns。
        if (span > 75'000'000 || following > max_gap) {
          // 两个实际间隔约等于三个周期，且后一间隔正常，才判为孤立缺帧。
          if (interval < 55'000'000 || following < 22'000'000 ||
            following > std::min<Timestamp>(max_gap, 45'000'000) ||
            span < 88'000'000 || span > 112'000'000)
          {
            return reason + "，下一帧间隔 " + milliseconds(following);
          }
          const auto midpoint = stamps_.back() + interval / 2;  // 估计缺帧的 ROS 时刻，单位 ns。
          if (last_fill_ && midpoint - *last_fill_ < 1'000'000'000) {
            return reason + "，1 秒内再次缺帧";
          }
          fill_stamp_ = last_fill_ = midpoint;
        }
      }
    }
    // 只用真实帧核验持续帧率，补图不能掩盖相机降帧。
    stamps_.push_back(stamp);
    if (stamps_.size() == 31) {
      // 每 30 帧间隔应覆盖约 1 秒，容许 ROS 相机接收时间有 60 ms 的窗口抖动。
      if (std::abs(stamp - stamps_.front() - 1'000'000'000) > 60'000'000) {
        return "腕部相机帧率超出 30 FPS 的允许偏差，最近 30 个间隔共 " +
               milliseconds(stamp - stamps_.front());
      }
      stamps_.pop_front();
    }
    return std::nullopt;
  }

  /** @brief 返回当前真实帧之前需复用上一张图像的时刻（ns），无需补图时为空。 */
  std::optional<Timestamp> fill_stamp() const {return fill_stamp_;}

private:
  std::optional<Timestamp> fill_stamp_;  ///< 当前间隔内缺失的采样时间，单位 ns。
  std::optional<Timestamp> last_fill_;  ///< 限制一秒内只允许补一张图，单位 ns。

  /** @brief 将纳秒时间差转换为毫秒，终端保留两位小数。 */
  static std::string milliseconds(Timestamp duration)
  {
    std::ostringstream value;  // 毫秒诊断只在超限时生成。
    value << std::fixed << std::setprecision(2) << duration / 1e6 << " ms";
    return value.str();
  }

  std::deque<Timestamp> stamps_;  ///< 最近一秒用于估算帧率的相机时间戳。
};
}  // namespace umi_record
