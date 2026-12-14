/**
 * @file record_terminal.hpp
 * @brief 格式化录制状态和按键提示，在交互终端的最新日志下方原地更新。
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cwchar>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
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

/**
 * @brief 用 Rerun 的状态字段生成终端面板。
 * @param header 当前采集状态和有效设备反馈。
 * @param saved 已确认写盘的回合数。
 * @param wrist_ok 最近收到的末端 JPEG 是否仍在有效期。
 * @param confirm_seconds 覆盖初始位姿的剩余秒数，零表示无需确认。
 * @return 按逻辑行分隔的纯文本。
 */
inline std::string record_panel(
  const Json::Value & header, std::uint64_t saved, bool wrist_ok, int confirm_seconds)
{
  const auto status = header["status"].asString();  // 阶段和遥操诊断之间使用固定分隔符。
  const std::string separator = " · ";  // 与预览中的首个分隔符一致。
  const auto split = status.find(separator);  // 保留诊断内部的其他分隔符。
  std::ostringstream out;  // 先组装完整面板，避免分段刷新。
  out << "【数采状态】" << status.substr(0, split) << "\t已保存 " << saved << " 个 Episode";
  if (header.isMember("elapsed_s")) {
    out << "\t时长 " << std::fixed << std::setprecision(1) << header["elapsed_s"].asDouble() << " s";
  }
  out << "\n  Vive Tracker " << (header.isMember("tracker") ? "追踪正常" : "等待定位")
      << "\t电量 ";
  if (header.isMember("battery_percent")) {
    const int percent = header["battery_percent"].asInt();  // 电量百分比，与预览使用相同的低电阈值。
    out << percent << '%';
    if (header["charging"].asBool()) {
      out << "（充电中）";
    } else if (percent < 15) {
      out << "（低电量报警，请及时充电或更换 Tracker）";
    }
  } else {
    out << "未知（等待上报）";
  }
  const auto umi = !header.isMember("umi_camera_ok") ? "等待画面" :
    (header["umi_camera_ok"].asBool() ? "正常" : "画面超时");  // 区分未出图和已断流。
  out << "\n  UMI 相机 " << umi << "\t末端相机 " << (wrist_ok ? "正常" : "等待画面")
      << "\n  机械臂 " << (header.isMember("actual_tcp") ? "正常" : "等待反馈")
      << "\t夹爪 " << (header["gripper_ok"].asBool() ? "正常" : "等待反馈");
  if (split != std::string::npos) {
    out << "\n  遥操 " << status.substr(split + separator.size());
  }
  if (confirm_seconds > 0) {
    out << "\n【覆盖初始位姿】待确认 " << confirm_seconds << " 秒"
        << "\n  Enter 回车确认\tEsc 取消\tD 停止\tCtrl+C 退出";
  } else {
    out << '\n' << kRecordKeys;
  }
  return out.str();
}

/** @brief 记录上次面板占用的实际行数，日志插入面板上方，退出时只擦除面板。 */
class RecordTerminal
{
public:
  /** @brief 判断标准输出是否适合原地刷新。 */
  bool interactive() const {return interactive_;}

  /**
   * @brief 输出事件及最新面板，跳过内容相同的周期刷新。
   * @param log 新的日志，空字符串表示仅更新状态。
   * @param panel 最新面板，空字符串表示结束显示。
   */
  void print(const std::string & log, const std::string & panel = {})
  {
    winsize size{};  // 伪终端未设置窗口大小时按常见的 80 列处理。
    if (interactive_) {
      ioctl(STDOUT_FILENO, TIOCGWINSZ, &size);
    }
    if (log.empty() && panel == previous_ && size.ws_col == columns_ && size.ws_row == rows_) {
      return;
    }
    std::ostringstream out;  // 合并擦除、事件和面板，减少终端闪烁。
    if (visible_lines_) {
      out << '\r';
      if (visible_lines_ > 1) {
        out << "\033[" << visible_lines_ - 1 << 'A';
      }
      out << "\033[J";
    }
    if (!log.empty()) {
      out << log << "\r\n";
    }
    previous_ = panel;
    columns_ = size.ws_col;
    rows_ = size.ws_row;
    visible_lines_ = 0;
    if (!panel.empty()) {
      const auto lines = wrap(panel, columns_ ? columns_ : 80);  // 显式折行后光标停在最后一行。
      visible_lines_ = rows_ ? std::min<std::size_t>(rows_, lines.size()) : lines.size();
      const auto first = lines.size() - visible_lines_;  // 极矮窗口优先保留底部可用操作。
      for (auto index = first; index < lines.size(); ++index) {
        if (index != first) {
          out << "\r\n";
        }
        if (lines[index].find("【覆盖初始位姿】") == 0) {
          out << "\033[1;33m" << lines[index] << "\033[0m";
        } else {
          out << lines[index];
        }
      }
    }
    std::cout << out.str() << std::flush;
  }

private:
  /**
   * @brief 按终端显示宽度拆分 UTF-8 文本，过滤诊断中的控制字符。
   * @param text 换行符分行，制表符划分优先保持完整的字段。
   * @param columns 可用列数，中文字符通常占两列。
   * @return 不依赖终端自动换行的物理行。
   */
  static std::vector<std::string> wrap(const std::string & text, int columns)
  {
    std::vector<std::string> lines(1);  // 屏幕上实际需要的各行。
    std::mbstate_t state{};  // UTF-8 解码状态。
    int used = 0;  // 当前行已经写入的列数。
    std::string field;  // 延迟到字段结束再决定是否整组换行。
    int width = 0;  // 当前字段显示宽度，单位为列。
    // 追加完整字段，超宽时才按字符折行。
    const auto append_field = [&]() {
      if (used > 0) {
        // 常规状态的第二列对齐到 Tracker 后方，长按键说明至少保留四列间隔。
        const int start = std::max(26, used + 4);  // 本字段在当前行的候选起始列。
        if (start + width > columns) {
          lines.emplace_back();
          used = width + 2 <= columns ? 2 : 0;
          lines.back().append(used, ' ');
        } else {
          lines.back().append(start - used, ' ');
          used = start;
        }
      }
      lines.back() += field;
      used += width;
      field.clear();
      width = 0;
    };
    for (std::size_t pos = 0; pos < text.size();) {
      wchar_t ch{};  // 当前 Unicode 字符。
      const auto length = std::mbrtowc(&ch, text.data() + pos, text.size() - pos, &state);  // UTF-8 字节数。
      if (length == 0 || length > text.size() - pos) {
        state = {};
        ++pos;
        continue;
      }
      if (ch == '\n' || ch == '\t') {
        append_field();
        if (ch == '\n') {
          lines.emplace_back();
          used = 0;
        }
      } else {
        const int cells = wcwidth(ch);  // 控制字符返回负数，不允许其移动光标。
        if (cells >= 0) {
          if (width + cells > columns) {
            append_field();
            lines.emplace_back();
            used = 0;
          }
          field.append(text, pos, length);
          width += cells;
        }
      }
      pos += length;
    }
    append_field();
    return lines;
  }

  const bool interactive_{isatty(STDOUT_FILENO) != 0};  ///< 重定向输出只保留纯文本日志。
  std::string previous_;  ///< 上次绘制的逻辑文本。
  unsigned short columns_{0};  ///< 上次绘制时的窗口宽度，单位为列。
  unsigned short rows_{0};  ///< 上次绘制时的窗口高度，单位为行。
  std::size_t visible_lines_{0};  ///< 上次面板实际占用的屏幕行数。
};
}  // namespace umi_record
