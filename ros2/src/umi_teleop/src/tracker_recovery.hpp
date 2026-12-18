/**
 * @file tracker_recovery.hpp
 * @brief 用可信本体速度和姿态收敛证据判断定位突变后的恢复。
 */
#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <sstream>

namespace umi_teleop
{
/** @brief 对应一次控制观测的原生 Tracker 本体样本。 */
struct BodySample
{
  Eigen::Isometry3d pose;  ///< 桌面系本体位姿，位置单位 m。
  double time;  ///< 设备秒数。
  uint64_t seq;  ///< 原生序号。
};

/** @brief 仅积累通过运动检查的历史，在有限保持窗口中验证局部轨迹。 */
class TrackerRecovery
{
public:
  /** @brief 保存可信样本，重复观测不会挤出历史。 */
  void accept(const BodySample &sample)
  {
    if (size_ && sample.seq == history_[size_ - 1].seq) {return;}
    if (size_ == history_.size()) {
      std::move(history_.begin() + 1, history_.end(), history_.begin());
      --size_;
    }
    history_[size_++] = sample;
  }

  /** @brief 初始化一次保持窗口，保存初始误差和历史趋势。 */
  void begin(const BodySample &sample)
  {
    count_ = 0;
    eligible_ = false;
    first_ = last_ = sample;
    error_m_ = initial_angle_ = angle_ = 0;
    reason_ = "可信历史不足";
    if (size_ < 4) {return;}
    const auto &anchor = history_[size_ - 1];  // 最后可信的本体位姿。
    // 优先沿用最近四个样本。100 Hz 下若跨度不足，向前补取独立样本。
    size_t start = size_ - 4;  // 外推速度使用的历史起点。
    while (start > 0 && anchor.time - history_[start].time < 0.030 - kTimeToleranceS) {--start;}
    const double span = anchor.time - history_[start].time;  // 可信历史跨度，s。
    reason_ = "历史间隔或角速度超限";
    if (span < 0.030 - kTimeToleranceS || span > 0.080 + kTimeToleranceS ||
      sample.seq <= anchor.seq || sample.time <= anchor.time)
    {
      return;
    }
    for (size_t i = start + 1; i < size_; ++i) {
      const double dt = history_[i].time - history_[i-1].time;  // 设备间隔，s。
      if (dt <= 0 || history_[i].seq <= history_[i-1].seq ||
        angle(history_[i], history_[i-1]) > dt) {return;}
    }
    velocity_ = (anchor.pose.translation() - history_[start].pose.translation()) / span;
    measure(sample);
    initial_angle_ = angle_;
    eligible_ = error_m_ <= 0.015 && angle_ >= 0.10 && angle_ <= 0.40;
    reason_ = eligible_ ? "等待收敛样本" : "初始偏差超出恢复范围";
  }

  /** @brief 仅计入不同的新样本，任一步失配则关闭本窗口的收敛恢复。 */
  bool observe(const BodySample &sample, bool local)
  {
    if (!eligible_ || (sample.seq == last_.seq && sample.time == last_.time)) {return false;}
    const double previous_angle = angle_;  // 上个独立样本相对可信姿态的偏差，rad。
    measure(sample);
    if (sample.seq <= last_.seq || sample.time <= last_.time ||
      sample.time - last_.time > 0.040 + kTimeToleranceS)
    {
      reason_ = "样本时序异常";
    } else if (!local || error_m_ > 0.015) {
      reason_ = "局部步长或位置外推误差超限";
    } else if (previous_angle - angle_ < 0.005) {
      reason_ = "姿态未连续收敛";
    } else {
      last_ = sample;
      ++count_;
      // 三个新样本在 100 Hz 下仅跨过 30 ms，继续验证后续样本直至满 40 ms。
      if (count_ < 3 || sample.time - first_.time < 0.040 - kTimeToleranceS) {return false;}
      if (angle_ <= 0.18 && angle_ <= 0.70 * initial_angle_) {
        reason_ = "姿态连续收敛";
        return true;
      }
      reason_ = "姿态收敛幅度不足";
    }
    eligible_ = false;
    return false;
  }

  /** @brief 丢弃保持前的速度历史，避免跨跳变外推。 */
  void reset_history() {size_ = 0;}

  /** @brief 输出最后一项判据及其现场观测值。 */
  std::string detail() const
  {
    std::ostringstream out;
    out << reason_ << "，有效样本 " << count_ << "，位置外推误差 " << 1000 * error_m_
        << " mm，姿态初始/当前 " << initial_angle_ << "/" << angle_ << " rad";
    return out.str();
  }

private:
  /** @brief 两个本体姿态间最短弧转角，单位 rad。 */
  static double angle(const BodySample &a, const BodySample &b)
  {
    return Eigen::Quaterniond(a.pose.linear()).angularDistance(Eigen::Quaterniond(b.pose.linear()));
  }
  /** @brief 更新相对可信轨迹的位置误差和相对可信姿态的角度。 */
  void measure(const BodySample &sample)
  {
    const auto &anchor = history_[size_ - 1];
    error_m_ = (sample.pose.translation() - anchor.pose.translation() -
      velocity_ * (sample.time - anchor.time)).norm();
    angle_ = angle(sample, anchor);
  }
  static constexpr double kTimeToleranceS = 1e-9;  ///< 设备秒数相减的边界舍入容差，1 ns。
  std::array<BodySample, 8> history_;  ///< 最近的独立可信样本，允许高频采样时回溯。
  size_t size_{0};  ///< 有效历史长度。
  BodySample first_, last_;  ///< 保持起点和最近参与收敛检查的样本。
  Eigen::Vector3d velocity_;  ///< 桌面系本体外推速度，m/s。
  bool eligible_{false};  ///< 本窗口是否允许收敛恢复。
  int count_{0};  ///< 连续通过的独立样本数。
  double initial_angle_{0}, angle_{0}, error_m_{0};  ///< 起始和当前转角 rad、外推误差 m。
  const char *reason_{"尚未保持"};  ///< 可输出的最近检查结果。
};
}  // namespace umi_teleop
