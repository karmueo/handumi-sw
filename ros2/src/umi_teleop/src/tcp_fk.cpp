/**
 * @file tcp_fk.cpp
 * @brief 使用遥操端的 RM75B SDK 和工具标定批量计算基座系 TCP，无需连接控制器。
 */
#include "hardware.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

/**
 * @brief 从标准输入逐行读取七轴弧度，按行输出米制 xyz 和四元数 xyzw。
 * @param argc 包含程序名的参数数量。
 * @param argv 唯一参数为工具标定文件路径。
 * @return 成功返回 0，输入、标定或正解异常时写入标准错误并返回 1。
 */
int main(int argc, char **argv)
{
  try {
    if (argc != 2) {
      throw std::invalid_argument("用法：tcp_fk <机器人 TCP 标定文件>");
    }
    const auto tool = umi_teleop::load_robot_tcp(argv[1]);  // Link7 到 TCP 的工具变换。
    umi_teleop::Rm75Kinematics solver;  // 仅初始化离线 SDK。
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::string line;  // 一组关节角，单位 rad。
    while (std::getline(std::cin, line)) {
      std::istringstream row(line);  // 独立解析每行，避免错位。
      umi_teleop::Joints joints{};  // joint1 至 joint7。
      for (auto &angle : joints) {
        if (!(row >> angle) || !std::isfinite(angle)) {
          throw std::invalid_argument("每行须有七个有限关节角");
        }
      }
      if (!(row >> std::ws).eof()) {
        throw std::invalid_argument("关节角后存在多余字段");
      }
      const auto tcp = solver.forward(joints) * tool;  // base_link 下的工具位姿。
      const Eigen::Quaterniond q(tcp.linear());  // Eigen 的 coeffs 按 xyzw 排列。
      std::cout << tcp.translation().transpose() << ' ' << q.normalized().coeffs().transpose() << '\n';
    }
    if (!std::cin.eof() || !std::cout.flush()) {
      throw std::runtime_error("正解数据读写失败");
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
