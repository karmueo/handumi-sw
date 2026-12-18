/**
 * @file worker_bridge.cpp
 * @brief ROS 与写盘进程之间的有界 IPC。
 */
#include "worker_bridge.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;  ///< 由 C 运行时提供的子进程环境。

namespace umi_record
{
namespace
{
constexpr int kWorkerFd = 3;  ///< 子进程使用的协议文件描述符。
constexpr std::size_t kMaxPendingBytes = 32 * 1024 * 1024;  ///< 写盘队列的内存上限。
constexpr std::size_t kMaxPendingPackets = 60;  ///< 排队帧上限，约一秒双路视频。
constexpr std::size_t kMaxJsonBytes = 8 * 1024;  ///< 协议允许的单行 JSON 字节数。
constexpr std::size_t kSendBudget = 4 * 1024 * 1024;  ///< 一次轮询允许发送的字节数。

/** @brief 子进程创建失败时清理进程文件操作对象并给出 errno 信息。 */
void require_spawn_success(int code, const char * operation)
{
  if (code != 0) {
    throw std::system_error(code, std::generic_category(), operation);
  }
}

/** @brief 非阻塞等待子进程；返回 true 表示已经没有待回收的子进程。 */
bool wait_until(pid_t child, std::chrono::milliseconds timeout)
{
  const auto deadline = std::chrono::steady_clock::now() + timeout;  // 回收时限。
  while (std::chrono::steady_clock::now() < deadline) {
    const auto status = waitpid(child, nullptr, WNOHANG);  // 子进程是否已退出。
    if (status == child || (status < 0 && errno == ECHILD)) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}
}  // namespace

WorkerBridge::WorkerBridge(const std::string & python, std::vector<std::string> arguments)
{
  arguments.insert(arguments.begin(), python);
  arguments.insert(arguments.end(), {"--ipc-fd", std::to_string(kWorkerFd)});
  std::vector<char *> argv;  // posix_spawn 只在调用期间读取参数。
  argv.reserve(arguments.size() + 1);
  for (auto & argument : arguments) {
    argv.push_back(argument.data());
  }
  argv.push_back(nullptr);

  int sockets[2];  // 父进程和子进程各自持有一端。
  if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) < 0) {
    throw std::system_error(errno, std::generic_category(), "无法创建写入进程通信套接字");
  }
  posix_spawn_file_actions_t actions;  // 只向子进程传递写盘端 socket。
  const int initialized = posix_spawn_file_actions_init(&actions);
  try {
    require_spawn_success(initialized, "无法初始化写入进程文件操作");
    if (fcntl(sockets[0], F_SETFL, O_NONBLOCK) < 0) {
      throw std::system_error(errno, std::generic_category(), "无法将写入进程套接字设为非阻塞");
    }
    require_spawn_success(
      posix_spawn_file_actions_addclose(&actions, sockets[0]), "无法设置子进程关闭父端套接字");
    require_spawn_success(
      posix_spawn_file_actions_adddup2(&actions, sockets[1], kWorkerFd), "无法传递子进程套接字");
    if (sockets[1] != kWorkerFd) {
      require_spawn_success(
        posix_spawn_file_actions_addclose(&actions, sockets[1]), "无法关闭子进程中冗余的套接字");
    }
    require_spawn_success(
      posix_spawnp(&child_, python.c_str(), &actions, nullptr, argv.data(), environ),
      "无法启动 HandUMI Python 写入进程");
  } catch (...) {
    if (initialized == 0) {
      posix_spawn_file_actions_destroy(&actions);
    }
    close(sockets[0]);
    close(sockets[1]);
    throw;
  }
  posix_spawn_file_actions_destroy(&actions);
  close(sockets[1]);
  fd_ = sockets[0];
}

WorkerBridge::~WorkerBridge()
{
  close(fd_);
  if (!wait_until(child_, std::chrono::milliseconds(500))) {
    kill(child_, SIGTERM);
    if (!wait_until(child_, std::chrono::milliseconds(500))) {
      kill(child_, SIGKILL);
      while (waitpid(child_, nullptr, 0) < 0 && errno == EINTR) {}
    }
  }
}

bool WorkerBridge::enqueue(Json::Value header, const Jpeg & jpeg, const Jpeg & workspace_jpeg)
{
  if (closed_) {
    return false;
  }
  const auto kind = header["kind"].asString();  // 消息用途决定背压策略。
  Packet packet;  // 本次要入队的消息。
  packet.preview = kind == "preview";
  packet.frame = kind == "frame" || kind == "workspace_frame";
  if (packet.frame) {
    packet.episode = header["episode"].asUInt64();
  }
  if (packet.frame || packet.preview) {
    if (jpeg && jpeg->size() > kMaxJpegBytes) {
      return false;
    }
    header["jpeg_size"] = Json::UInt64(jpeg ? jpeg->size() : 0);
    packet.jpeg = jpeg;
  }
  if (packet.preview) {
    // 两张预览图一起入队或丢弃，避免其中一路长期抢占唯一的预览名额。
    if ((workspace_jpeg && workspace_jpeg->size() > kMaxJpegBytes) ||
      std::any_of(pending_.begin(), pending_.end(), [](const Packet & queued) {
        return queued.preview;
      }))
    {
      return false;
    }
    header["workspace_jpeg_size"] = Json::UInt64(workspace_jpeg ? workspace_jpeg->size() : 0);
    packet.workspace_jpeg = workspace_jpeg;
  }
  Json::StreamWriterBuilder writer;  // JSON 头部按单行编码。
  writer["indentation"] = "";
  packet.header = Json::writeString(writer, header) + '\n';
  if (packet.header.size() > kMaxJsonBytes ||
    ((packet.frame || packet.preview) &&
    (pending_.size() >= kMaxPendingPackets || pending_bytes_ + packet.size() > kMaxPendingBytes)))
  {
    return false;
  }
  pending_bytes_ += packet.size();
  pending_.push_back(std::move(packet));
  return true;
}

void WorkerBridge::discard_frames(std::uint64_t episode)
{
  auto packet = pending_.begin();  // 逐个检查尚未写完的待发送包。
  while (packet != pending_.end()) {
    if (packet->frame && packet->episode == episode && packet->sent == 0) {
      pending_bytes_ -= packet->size();
      packet = pending_.erase(packet);
    } else {
      ++packet;
    }
  }
}

void WorkerBridge::send_pending()
{
  std::size_t budget = kSendBudget;  // 防止一轮收发占用 ROS 执行器过久。
  while (!closed_ && !pending_.empty() && budget > 0) {
    auto & packet = pending_.front();  // 只能从队首续写，避免 JPEG 被交叉写入。
    const char * data = nullptr;  // 下一块待发送数据起点。
    std::size_t remaining = 0;  // 当前块未发送的字节数。
    if (packet.sent < packet.header.size()) {
      data = packet.header.data() + packet.sent;
      remaining = packet.header.size() - packet.sent;
    } else {
      const auto offset = packet.sent - packet.header.size();  // 正文内已发送的字节数。
      const auto first_size = packet.jpeg ? packet.jpeg->size() : 0;  // 腕相机断流时可为零。
      if (offset < first_size) {
        data = reinterpret_cast<const char *>(packet.jpeg->data()) + offset;
        remaining = first_size - offset;
      } else {
        data = reinterpret_cast<const char *>(packet.workspace_jpeg->data()) + (offset - first_size);
        remaining = packet.size() - packet.sent;
      }
    }
    const auto count = write(fd_, data, std::min(budget, remaining));
    if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
      return;
    }
    if (count <= 0) {
      closed_ = true;
      return;
    }
    budget -= static_cast<std::size_t>(count);
    packet.sent += static_cast<std::size_t>(count);
    if (packet.sent == packet.size()) {
      pending_bytes_ -= packet.size();
      pending_.pop_front();
    }
  }
}

std::vector<Json::Value> WorkerBridge::pump()
{
  std::vector<Json::Value> replies;  // 本轮可交给状态机处理的回复。
  Json::CharReaderBuilder parser;  // 解析回复时拒绝意外的尾随内容。
  parser["failIfExtra"] = true;
  parser["rejectDupKeys"] = true;
  for (int read_count = 0; read_count < 16 && !closed_; ++read_count) {
    char buffer[4096];  // 每轮限制接收次数和块大小。
    const auto count = read(fd_, buffer, sizeof(buffer));
    if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
      break;
    }
    if (count <= 0) {
      closed_ = true;
      break;
    }
    input_.append(buffer, static_cast<std::size_t>(count));
    auto newline = input_.find('\n');  // 已收到的完整 JSON 行边界。
    while (newline != std::string::npos) {
      if (newline > kMaxJsonBytes) {
        throw std::runtime_error("写入进程回复超出 IPC 单行长度限制");
      }
      std::istringstream line(input_.substr(0, newline));  // 单条子进程回复。
      Json::Value reply;  // 解析后的 JSON 消息。
      std::string errors;  // JsonCpp 的详细解析错误。
      if (!Json::parseFromStream(parser, line, &reply, &errors) || !reply.isObject() ||
        !reply["kind"].isString())
      {
        throw std::runtime_error("数据集写入进程回复格式无效");
      }
      replies.push_back(std::move(reply));
      input_.erase(0, newline + 1);
      newline = input_.find('\n');
    }
    if (input_.size() > kMaxJsonBytes) {
      throw std::runtime_error("写入进程回复超出 IPC 单行长度限制");
    }
  }
  send_pending();
  return replies;
}
}  // namespace umi_record
