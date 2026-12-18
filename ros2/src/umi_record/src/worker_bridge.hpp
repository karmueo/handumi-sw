/**
 * @file worker_bridge.hpp
 * @brief 用非阻塞 Unix socket 把 Humble ROS 进程与 Python 3.12 写盘进程隔离。
 */
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <json/json.h>
#include <sys/types.h>

namespace umi_record
{
/** @brief 保持消息和 JPEG 的顺序，避免编码和写盘阻塞 ROS 回调。 */
class WorkerBridge
{
public:
  using Jpeg = std::shared_ptr<const std::vector<std::uint8_t>>;  ///< 持有原始 ROS JPEG 缓冲区。

  static constexpr std::size_t kMaxJpegBytes = 8 * 1024 * 1024;  ///< 子进程允许的 JPEG 尺寸。

  /**
   * @brief 启动指定 Python 解释器和写入脚本，标准错误保留在当前终端。
   * @param python 指向 HandUMI Python 3.12 解释器的路径。
   * @param arguments 脚本路径及数据集参数，构造时补充 IPC 文件描述符。
   */
  WorkerBridge(const std::string & python, std::vector<std::string> arguments);

  /** @brief 关 socket 并在有限时间内回收子进程。 */
  ~WorkerBridge();

  WorkerBridge(const WorkerBridge &) = delete;
  WorkerBridge & operator=(const WorkerBridge &) = delete;

  /**
   * @brief 排队发送一条控制、录制或预览消息，不等待子进程。
   * @param header JSON 行头部。
   * @param jpeg 头部之后发送的原始 JPEG，无图时为空。
   * @param workspace_jpeg 仅双视角预览使用，跟在腕相机数据后，可独立为空。
   * @return 是否入队；预览可跳过，录制帧未入队时必须丢弃回合。
   */
  bool enqueue(Json::Value header, const Jpeg & jpeg = {}, const Jpeg & workspace_jpeg = {});

  /**
   * @brief 丢掉尚未发送的回合帧，继续发送已开始的消息以保持协议对齐。
   * @param episode 要取消的回合请求编号。
   */
  void discard_frames(std::uint64_t episode);

  /**
   * @brief 收发已就绪的数据，单次处理有限字节数。
   * @return 本次收到的 JSON 回复列表。
   */
  std::vector<Json::Value> pump();

  /** @brief 返回子进程连接是否已关闭。 */
  bool closed() const {return closed_;}

private:
  struct Packet
  {
    std::string header;  ///< 带换行分隔符的 JSON 头。
    Jpeg jpeg;  ///< 正文中的图片，可为空。
    Jpeg workspace_jpeg;  ///< 预览包中可选的固定视角原图，与录制队列共享缓冲区。
    std::size_t sent{0};  ///< 已发送头和正文的总字节数。
    bool preview{false};  ///< 是否允许在队列满时丢掉此包。
    bool frame{false};  ///< 是否为回合数据包。
    std::uint64_t episode{0};  ///< 数据包所属的回合请求编号。

    /** @brief 返回头和正文占用的总字节数。 */
    std::size_t size() const
    {
      return header.size() + (jpeg ? jpeg->size() : 0) +
             (workspace_jpeg ? workspace_jpeg->size() : 0);
    }
  };

  /** @brief 在非阻塞 socket 上发送队列中已经就绪的数据。 */
  void send_pending();

  int fd_{-1};  ///< 父进程负责的 Unix socket 文件描述符。
  pid_t child_{-1};  ///< Python 子进程 PID。
  bool closed_{false};  ///< socket 是否已失去连接。
  std::size_t pending_bytes_{0};  ///< 仍在队列中的包占用的总字节数，包括正发送的包。
  std::deque<Packet> pending_;  ///< 按 FIFO 保持帧和控制的顺序。
  std::string input_;  ///< 子进程回复中尚未读完的一行。
};
}  // namespace umi_record
