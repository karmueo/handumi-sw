/**
 * @file record_terminal.hpp
 * @brief 格式化录制状态和按键提示，在交互终端的最新日志下方原地更新。
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cwchar>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <json/json.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace umi_record
{
/** @brief 录制终端常规按键，确认覆盖初始位姿时另列当时有效的操作。 */
inline constexpr char kRecordKeys[] =
  "【按键】字母不区分大小写\n"
  "  空格 接合并录制 / 保存并回位\tE 接合遥操\tD 脱开/停止\n"
  "  H 录制中回位并保存 / 空闲回位+张爪\tS+回车 设初始位姿\n"
  "  Esc 取消 / 空闲时退出\tCtrl+C 脱开并退出";

/** @brief 由录制节点按当前操作阶段选择的提示。 */
struct RecordGuide
{
  std::string phase;  ///< 当前阶段。
  std::string title;  ///< 引导框标题。
  std::vector<std::string> actions;  ///< 主要操作或等待原因。
  std::string keys;  ///< 当前阶段的辅助按键。
};

/** @brief 一次刷新使用的只读快照，引用仅在同步绘制期间有效。 */
struct RecordPanel
{
  const Json::Value & header;  ///< 与预览共享的有效设备反馈和时长。
  RecordGuide guide;  ///< 按键引导。
  std::uint64_t saved;  ///< 已确认写盘的回合数。
  std::uint64_t episode;  ///< 本次进程的回合请求编号，与事件日志一致。
  bool wrist_ok;  ///< 末端相机是否有新鲜画面。
  std::string detail;  ///< 遥操诊断。
  bool recording;  ///< 是否仍在采集帧。
};

/** @brief 按显示列宽排版，完成换行后才插入终端颜色。 */
class PanelLayout
{
public:
  /** @brief 使用窗口的实际列数和行数，行数为零表示不限高。 */
  PanelLayout(int columns, int rows)
  : width_(std::min(columns, 64)), rows_(rows), wide_(columns >= 64 && (!rows || rows >= 16)) {}

  /** @brief 生成逐行可独立输出的面板，矮窗口优先保留阶段、提醒和按键。 */
  std::vector<std::string> render(const RecordPanel & panel)
  {
    render_progress(panel);
    const auto devices_begin = lines_.size();  // 矮窗口先折叠设备详情。
    const auto devices_end = render_devices(panel);  // 提醒保留在折叠范围之外。
    render_guide(panel.guide);
    if (rows_ && lines_.size() > rows_) {
      lines_.erase(lines_.begin() + devices_begin, lines_.begin() + devices_end);
      if (lines_.size() > rows_) {
        lines_.erase(lines_.begin() + rows_ - 1, lines_.end() - 1);
      }
    }
    return std::move(lines_);
  }

private:
  static constexpr auto cyan = "\033[1;36m";  ///< 标题和操作。
  static constexpr auto green = "\033[32m";  ///< 正常设备。
  static constexpr auto yellow = "\033[33m";  ///< 等待或提醒。
  static constexpr auto red = "\033[1;31m";  ///< 录制或超时。
  static constexpr auto gray = "\033[90m";  ///< 分隔线。
  static constexpr auto bold = "\033[1m";  ///< 进度。
  int width_;  ///< 可用显示列数。
  std::size_t rows_;  ///< 可用行数。
  bool wide_;  ///< 是否使用双列和引导框。
  std::vector<std::string> lines_;  ///< 已排版的物理行。

  /**
   * @brief 追加阶段和已保存回合数，有计时时再显示当前回合和时长。
   * @param panel 本次刷新的录制快照。
   */
  void render_progress(const RecordPanel & panel)
  {
    columns("● " + panel.guide.phase, panel.recording ? red : cyan,
      "已保存 " + std::to_string(panel.saved) + " 回合", bold);
    if (panel.header.isMember("elapsed_s")) {
      const auto ticks = std::llround(panel.header["elapsed_s"].asDouble() * 10);  // 先取整到十分之一秒再进位。
      std::ostringstream number;  // 与日志中的回合编号一致。
      number << "当前回合 " << std::setfill('0') << std::setw(3) << panel.episode;
      std::ostringstream elapsed;  // 分钟不限制上限。
      elapsed << "录制时长 " << std::setfill('0') << std::setw(2) << ticks / 600
              << ':' << std::setw(2) << ticks / 10 % 60 << '.' << ticks % 10;
      columns(number.str(), bold, elapsed.str(), bold);
    }
  }

  /**
   * @brief 追加设备详情和需要单独保留的提醒。
   * @param panel 本次刷新的设备反馈和遥操诊断。
   * @return 可折叠设备详情的结束行索引（不含该行）。
   */
  std::size_t render_devices(const RecordPanel & panel)
  {
    const auto & h = panel.header;  // 与预览共享的有效设备反馈。
    if (wide_) {
      line(rule(64), gray);
    }
    line("遥操      " + panel.detail);
    const bool charging = h["charging"].asBool();  // 充电时屏蔽低电提醒。
    const bool low = h.isMember("battery_percent") && h["battery_percent"].asInt() < 15 && !charging;  // 低电阈值与预览一致。
    const bool timeout = h.isMember("umi_camera_ok") && !h["umi_camera_ok"].asBool();  // 区分首帧等待与断流。
    // 保留电量未知与零电量的区别。
    const std::string battery = h.isMember("battery_percent") ?
      std::to_string(h["battery_percent"].asInt()) + "%" + (charging ? " 充电中" : "") : "等待上报";
    device("Tracker", h.isMember("tracker"), "追踪正常", "等待定位",
      "电量 " + battery, low || !h.isMember("battery_percent") ? yellow : green);
    device("UMI 相机", h["umi_camera_ok"].asBool(), "正常", timeout ? "画面超时" : "等待画面",
      panel.wrist_ok ? "● 末端相机 正常" : "▲ 末端相机 等待画面", panel.wrist_ok ? green : yellow, timeout);
    if (!h["workspace_configured"].asBool()) {
      line("  固定相机  未启用", gray);
    } else if (h["workspace_ok"].asBool()) {
      line(h["workspace_recording"].asBool() ? "● 固定相机  录制中" :
        (panel.recording ? "● 固定相机  正常，本回合未录制" : "● 固定相机  正常"), green);
    } else if (h.isMember("workspace_ok")) {
      line("✕ 固定相机  画面超时", red);
    } else {
      line("▲ 固定相机  等待画面", yellow);
    }
    device("机械臂", h.isMember("actual_tcp"), "正常", "等待反馈",
      h["gripper_ok"].asBool() ? "● 夹爪 正常" : "▲ 夹爪 等待反馈",
      h["gripper_ok"].asBool() ? green : yellow);
    const auto devices_end = lines_.size();  // 后面的提醒在折叠时仍保留。
    if (timeout) {
      line("✕ UMI 相机画面超时，请检查相机连接", red);
    }
    if (low) {
      line("▲ Tracker 低电量 " + battery + "，请及时充电或更换", yellow);
    }
    return devices_end;
  }

  /**
   * @brief 追加操作引导和退出提示，宽度不足时取消边框并按键分行。
   * @param guide 录制节点按当前阶段选出的操作说明。
   */
  void render_guide(const RecordGuide & guide)
  {
    if (wide_ && cells(guide.title) <= 59 &&
      std::all_of(guide.actions.begin(), guide.actions.end(),
      [](const auto & action) {return cells(action) <= 60;}))
    {
      const auto title_width = cells(guide.title);  // 标题和框线共占 64 列。
      line("┌─ " + guide.title + " " + rule(59 - title_width) + "┐", cyan);
      for (const auto & action : guide.actions) {
        line("│  " + action + std::string(60 - cells(action), ' ') + "│", cyan);
      }
      line("└" + rule(62) + "┘", cyan);
    } else {
      line(guide.title, cyan);
      for (const auto & action : guide.actions) {
        shortcuts(action, bold);
      }
    }
    if (!guide.keys.empty()) {
      shortcuts(guide.keys, cyan);
    }
    line("[Ctrl+C] 脱开并退出", cyan);
  }

  /** @brief 生成指定列数的横线。 */
  static std::string rule(int count)
  {
    std::string result;  // 框线字符占一列，编码占多个字节。
    for (int i = 0; i < count; ++i) {
      result += "─";
    }
    return result;
  }

  /** @brief 逐字符过滤控制符，超宽时按列拆行，返回末行宽度。 */
  static int layout(const std::string & text, int limit, std::vector<std::string> * output)
  {
    std::mbstate_t state{};  // UTF-8 解码状态。
    int used = 0;  // 当前行占用的列数。
    for (std::size_t pos = 0; pos < text.size();) {
      wchar_t ch{};  // 当前字符。
      // 当前 UTF-8 字符的字节数。
      const auto length = std::mbrtowc(&ch, text.data() + pos, text.size() - pos, &state);
      if (!length || length > text.size() - pos) {
        state = {};
        ++pos;
        continue;
      }
      const int width = wcwidth(ch);  // 控制字符的宽度为负数。
      if (width >= 0) {
        if (output && used && used + width > limit) {
          output->emplace_back();
          used = 0;
        }
        if (output) {
          output->back().append(text, pos, length);
        }
        used += width;
      }
      pos += length;
    }
    return used;
  }

  /** @brief 计算不含样式的文本宽度，单位为终端列。 */
  static int cells(const std::string & text) {return layout(text, 0, nullptr);}

  /** @brief 追加纯文本并为每个物理行单独设置和复位颜色。 */
  void line(const std::string & text, const std::string & color = {})
  {
    const auto start = lines_.size();  // 本次追加的首行。
    lines_.emplace_back();
    layout(text, width_, &lines_);
    if (!color.empty()) {
      for (auto i = start; i < lines_.size(); ++i) {
        lines_[i] = color + lines_[i] + "\033[0m";
      }
    }
  }

  /** @brief 优先在两个按键之间折行，避免把按键和操作说明拆开。 */
  void shortcuts(const std::string & text, const std::string & color)
  {
    std::size_t start = 0;  // 当前行第一个按键的字节位置。
    for (auto pos = text.find("    ["); pos != std::string::npos; ) {
      const auto next = text.find("    [", pos + 4);  // 下一个完整按键组的结尾。
      if (cells(text.substr(start, next - start)) > width_) {
        line(text.substr(start, pos - start), color);
        start = pos + 4;
      }
      pos = next;
    }
    line(text.substr(start), color);
  }

  /** @brief 分别着色同一行的两项设备反馈，窄窗口改为单列。 */
  void device(
    const std::string & name, bool ok, const std::string & normal, const std::string & waiting,
    const std::string & right, const std::string & color, bool error = false)
  {
    // 左侧设备状态带有独立的文字及符号。
    const auto left = (ok ? "● " : error ? "✕ " : "▲ ") + name + " " + (ok ? normal : waiting);
    columns(left, ok ? green : error ? red : yellow, right, color);
  }

  /** @brief 右侧字段从第 33 列开始，任一字段超出半行时改用单列。 */
  void columns(
    const std::string & left, const std::string & left_color,
    const std::string & right, const std::string & color)
  {
    line(left, left_color);
    if (wide_ && cells(left) < 32 && cells(right) <= 32) {
      lines_.back() += std::string(32 - cells(left), ' ') + color + right + "\033[0m";
    } else {
      line(right, color);
    }
  }
};

/** @brief 将事件追加到面板上方，退出时仅清除上一帧。 */
class RecordTerminal
{
public:
  /** @brief 判断标准输出是否适合原地刷新。 */
  bool interactive() const {return interactive_;}

  /** @brief 写入事件并同步刷新可选面板，相同帧不重复输出。 */
  void print(const std::string & log, const RecordPanel * panel = nullptr)
  {
    winsize size{};  // 未设置窗口大小时按 80 列处理。
    std::vector<std::string> lines;  // 包含颜色的物理行。
    if (interactive_ && panel) {
      ioctl(STDOUT_FILENO, TIOCGWINSZ, &size);
      lines = PanelLayout(size.ws_col ? size.ws_col : 80, size.ws_row).render(*panel);
    }
    if (log.empty() && lines == previous_ && size.ws_col == columns_ && size.ws_row == rows_) {
      return;
    }
    std::ostringstream out;  // 合并输出以减少闪烁。
    if (!previous_.empty()) {
      out << '\r';
      // 窗口缩小时只回退仍然可见的行。
      const auto visible = size.ws_row ? std::min<std::size_t>(size.ws_row, previous_.size()) :
        previous_.size();
      if (visible > 1) {
        out << "\033[" << visible - 1 << 'A';
      }
      out << "\033[J";
    }
    if (!log.empty()) {
      out << log << "\r\n";
    }
    for (std::size_t i = 0; i < lines.size(); ++i) {
      out << (i ? "\r\n" : "") << lines[i];
    }
    previous_ = std::move(lines);
    columns_ = size.ws_col;
    rows_ = size.ws_row;
    std::cout << out.str() << std::flush;
  }

private:
  const bool interactive_{isatty(STDOUT_FILENO) != 0};  ///< 重定向输出只保留纯文本日志。
  std::vector<std::string> previous_;  ///< 上次绘制的物理行。
  unsigned short columns_{0};  ///< 上次窗口列数。
  unsigned short rows_{0};  ///< 上次窗口行数。
};
}  // namespace umi_record
