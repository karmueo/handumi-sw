# Vive UMI 遥操 RM75B 与 LeRobot 录制

在 Ubuntu 22.04（aarch64）和 ROS 2 Humble 上，用 Vive UMI 遥操 RM75B 与 Dex1-1，将腕相机视频、可选固定相机视频、实测关节角与开度、下发目标录制为原始数据，再转换为 LeRobot v3 数据集。

从仓库根目录开始。准备 ROS 2 Humble、`colcon`、vcstool（Ubuntu 软件包 `python3-vcstool`）和 HandUMI 的 Vive 环境。真机启动还需现场标定、机械臂网络连通及夹爪串口和相机设备的读写权限。[Vive 安装](../README.md#12-安装项目依赖并编译原生-libsurvive-模块)

## 1 构建

### 1.1 导入驱动

新开 Bash 终端，确认 HandUMI 虚拟环境未激活，使用系统 Python 构建。ArUco、Rerun 和 LeRobot 使用 HandUMI 的 Python 3.12 环境。

```bash
# 加载 ROS 2 Humble
source \
  /opt/ros/humble/setup.bash
```

表 1 环境加载参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 脚本路径（位置参数） | 将环境加载到当前 Shell | 输入文件 | 必填。构建前用 `/opt/ros/humble/setup.bash`，构建后用工作区的 `install/setup.bash` |
| 脚本参数（位置参数） | 传给被加载的脚本 | 输入值列表 | 可省略，本流程无需传入 |

```bash
# 进入 ROS 2 工作区
cd \
  ./ros2
```

表 2 切换目录参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 目录（位置参数） | 设置当前工作目录 | 输入目录 | 省略时进入主目录，此处从仓库根目录进入 `ros2/` |

[依赖清单](dependencies.repos)跟踪 `robot_control` 的 `master` 分支。首次在 `ros2/` 中用 vcstool 导入该分支的最新提交。

```bash
# 导入 robot_control 驱动源码
vcs import \
  --input dependencies.repos
```

导入后，源码位于 `ros2/3rd_ros2/robot_control`。继续构建前，按驱动文档安装夹爪的构建依赖。[夹爪构建依赖](3rd_ros2/robot_control/src/unitree_gripper/README.md#首次准备与构建)

表 3 驱动导入参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--input` | 读取依赖清单 | 输入文件或 URL | 省略时从标准输入读取，此处用 `dependencies.repos` |
| 目录（位置参数） | 选择导入根目录 | 输出目录 | 省略时使用当前目录，此处为 `ros2/` |

已有工作区不会随构建自动更新。在 `ros2/` 中先检查并备份本机配置改动。若之前按提交号导入，先切换到 `master`，再快进到远端版本。

```bash
git -C 3rd_ros2/robot_control status --short --branch
git -C 3rd_ros2/robot_control switch master
git -C 3rd_ros2/robot_control pull --ff-only origin master
```

更新后按第 1.2 节核对网络配置，再按第 1.3 节重新构建并加载工作区。

### 1.2 配置机械臂网络

首次导入、重新拉取驱动、主机换网或重新获取地址后，核对 [RM75 网络配置](3rd_ros2/robot_control/src/rm_driver/config/rm_75_config.yaml)。下例会原地修改文件。若控制器地址不同，先替换脚本中两处 `10.6.6.50`。

```bash
# 在 ros2/ 下更新刚导入的 RM75 配置，保留其他驱动参数
arm_config=3rd_ros2/robot_control/src/rm_driver/config/rm_75_config.yaml
# 查询控制器的 IPv4 路由，提取本机源地址
udp_ip=$(ip -4 route get 10.6.6.50 | awk '{for (i=1;i<NF;i++) if ($i=="src") {print $(i+1); exit}}')
if [ -n "$udp_ip" ]; then
  # 只替换两个地址，保留端口等其他配置
  sed -i -E 's/^( +arm_ip: )"[^"]+"/\1"10.6.6.50"/; s/^( +udp_ip: )"[^"]+"/\1"'"$udp_ip"'"/' "$arm_config"
fi
```

构建前检查 YAML 中的两个地址。如果路由没有返回 `src`，脚本不会写入，请检查网络后重试或手动填写。

表 4 RM75 网络配置（`rm_driver.ros__parameters`）

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `arm_config`（Shell 变量） | 指定要修改的驱动配置 | 输入兼输出文件 | 脚本使用上方链接的 YAML |
| `udp_ip`（Shell 变量） | 保存查询到的本机地址 | 中间值 | 自动提取首个 `src`，未找到时为空 |
| `arm_ip` | 连接机械臂控制器 | 输入 IPv4 地址 | 示例值为 `10.6.6.50` |
| `tcp_port` | 连接控制器 TCP 服务 | 输入端口号 | 默认 `8080` |
| `udp_ip` | 接收状态反馈 | 输入 IPv4 地址 | 随附值为 `10.6.6.183`，改为路由中的本机 `src` |
| `udp_port` | 接收 UDP 状态包 | 输入端口号 | 默认 `8089` |

### 1.3 编译并加载工作区

从旧的独立驱动工作区迁移时，首次构建在 `--cmake-args` 前插入 `--cmake-clean-cache`。[遥操 CMake 配置](src/umi_teleop/CMakeLists.txt) · [录制 CMake 配置](src/umi_record/CMakeLists.txt)

```bash
# 构建设备驱动、遥操和录制包
colcon build \
  --base-paths src 3rd_ros2/robot_control/src \
  --cmake-args \
  -DPython3_EXECUTABLE=/usr/bin/python3 \
  -DCMAKE_BUILD_TYPE=Release
```

表 5 构建参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--base-paths` | 递归查找 ROS 包 | 输入目录列表 | 默认当前目录，此处指定两处源码目录 |
| `--build-base` | 存放中间构建产物 | 输入兼输出目录 | 默认 `build` |
| `--install-base` | 存放已安装的包 | 输出目录 | 默认 `install` |
| `--cmake-clean-cache` | 删除 CMake 缓存后重新配置 | 行为控制项 | 默认保留缓存 |
| `--cmake-args` | 将后续参数传给 CMake | 输入参数列表 | 可省略 |
| `-DPython3_EXECUTABLE` | 指定构建用的 Python | 输入可执行文件 | 省略时由 CMake 查找，此处用 `/usr/bin/python3` |
| `-DCMAKE_BUILD_TYPE` | 指定构建类型 | 输入值 | 省略时由 CMake 环境决定。可选 `Release`、`Debug`、`RelWithDebInfo`、`MinSizeRel` |
| `-DHANDUMI_SURVIVE_LIBRARY` | 指定遥操链接的 Vive 原生库 | 输入 `.so` 文件 | 省略时由 CMake 查找，仓库内搜索路径为 `external_dependencies/libsurvive/build/handumi_survive/` |
| `-DBUILD_TESTING` | 控制测试目标的构建 | 行为控制项 | 默认 `ON`，可设为 `OFF` |

构建成功后仍在 `ros2/` 执行。

```bash
# 加载刚安装的驱动、遥操和录制包
source \
  install/setup.bash
```

## 2 软件验证

### 2.1 C++ 测试

在已加载工作区的构建终端执行，构建时须启用 `BUILD_TESTING`。

```bash
# 运行遥操和录制包的 C++ 测试
colcon test \
  --packages-select umi_teleop umi_record
```

表 6 ROS 包测试参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--packages-select` | 选择待测包 | 输入包名列表 | 省略时测试发现的包 |
| `--build-base` | 指定已有构建目录 | 输入兼输出目录 | 默认 `build` |
| `--install-base` | 指定已安装的工作区 | 输入目录 | 默认 `install` |
| `--test-result-base` | 指定测试结果位置 | 输出目录 | 默认使用构建目录 |
| `--return-code-on-test-failure` | 有测试失败时返回非零退出码 | 行为控制项 | 默认不因测试断言失败返回非零退出码 |

```bash
# 汇总测试结果并展开失败详情
colcon test-result \
  --verbose
```

确认汇总包含测试结果，且错误与失败数均为 0。

表 7 测试结果参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--test-result-base` | 指定结果根目录 | 输入目录 | 默认 `build` |
| `--all` | 同时列出通过的结果文件 | 行为控制项 | 默认仅列出有错误或失败的文件 |
| `--result-files-only` | 仅输出结果文件路径 | 行为控制项 | 默认显示结果统计 |
| `--verbose` | 显示失败和错误详情 | 行为控制项 | 默认显示摘要 |
| `--delete` | 删除结果文件 | 行为控制项 | 默认保留，启用后需终端确认 |
| `--delete-yes` | 删除结果文件并跳过确认 | 行为控制项 | 默认保留 |

### 2.2 Python 与模拟录制测试

另开终端，从仓库根目录执行。

```bash
# 验证数据写入、续录和预览
uv run pytest \
  tests/ros2
```

表 8 Python 测试参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 测试路径（位置参数） | 指定 pytest 收集范围 | 输入文件或目录 | 省略时按项目配置收集 `tests/` |
| `HANDUMI_ROS_INTEGRATION`（环境变量） | 启用模拟 ROS 录制测试 | 行为控制项 | 默认跳过，设为 `1` 时启用 |

模拟录制需要本机 DDS 回环。在同一终端继续，确认能保存和取消回合，且 LeRobot 能读回转换后的视频和动作。[Python 测试配置](../pyproject.toml) · [模拟录制测试](../tests/ros2/test_mock_recording.py)

```bash
# 加载已安装的 ROS 工作区
source \
  "$PWD/ros2/install/setup.bash"
# 用 ROS 系统 Python 检查清单、单路启动和固定相机重启策略，不连接硬件
/usr/bin/python3 -m pytest --confcutdir=tests/ros2 tests/ros2/test_teleop_launch.py
# 验证模拟 ROS 录制和数据读取
HANDUMI_ROS_INTEGRATION=1 \
uv run pytest \
  tests/ros2
```

<a id="13-标定与启动"></a>

## 3 标定与启动

### 3.1 填写现场配置

编辑 `ros2/src/umi_teleop/config/teleop.yaml` 中的 `umi_teleop.ros__parameters`，填写本机标定和依赖文件的绝对路径。两份桌面标定须使用相同的轴方向。改动在节点重启后生效。[遥操配置](src/umi_teleop/config/teleop.yaml) · [节点参数](src/umi_teleop/src/teleop.cpp) · [标定校验](src/umi_teleop/src/hardware.cpp)

表 9 遥操配置

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `control_mode` | 选择 CANFD 跟随模式与周期 | 输入字符串 | 随附配置及缺省值均为 `low_50hz`（20 ms，低跟随），可选 `high_100hz`（10 ms，高跟随） |
| `umi_calibration` | 载入手持端 `tracker_tcp`、相机与夹爪标定 | 输入 YAML | 必填，见 [Vive Tracker 到 TCP 标定](../README.md#25-vivetracker到tcp标定) |
| `desk_frame` | 载入 Vive 三点桌面标定 | 输入 `desk.frame` | 必填，见 [桌面坐标系标定](../README.md#23-桌面坐标系标定) |
| `robot_table_calibration` | 载入 `robot_from_table` 的旋转 | 输入 YAML | 必填，使用已核验的 [RM75B 桌面标定](../README.md#28-机械臂基坐标系到桌面坐标系的标定) |
| `robot_tcp_calibration` | 载入 Dex1-1 相对 `Link7` 的 TCP 外参，也是 TCP 标定的默认输出 | 输入兼输出 YAML | 遥操必填，使用 [法兰到 TCP 标定](../README.md#27-机械臂末端法兰到-tcp-标定) 的结果或已核验的 HandUMI 标定 |
| `robot_urdf` | 载入关节限位 | 输入 URDF | 必填，使用 [RM75B URDF](../assets/rm75b/rm75b.urdf) |
| `handumi_python` | 启动 ArUco 识别进程 | 输入可执行文件 | 必填，使用仓库的 `.venv/bin/python` |
| `survive_configfile` | 指定 Vive 配置 | 输入文件 | 默认空，沿用 libsurvive 默认配置 |
| `tracker_serial` | 绑定指定 Vive Tracker | 输入字符串 | 默认空，绑定首个 Tracker |
| `use_sim_time` | 选择 ROS 时钟 | 行为控制项 | 默认 `false`，真机必须使用 `false` |
| `tracker_timeout_ms` | 限制 Tracker 定位年龄 | 输入正整数 | 默认 100 ms |
| `feedback_timeout_ms` | 限制关节与夹爪反馈年龄 | 输入正整数 | 默认 100 ms |
| `operator_timeout_ms` | 限制录制终端心跳间隔 | 输入正整数 | 默认 500 ms |
| `gripper_fresh_ms` | 限制可更新开度命令的识别年龄 | 输入正整数 | 默认 100 ms，有效值取配置值与 `gripper_loss_timeout_ms` 中的较小值 |
| `gripper_loss_timeout_ms` | 漏检超时后脱开并取消录制 | 输入正整数 | 默认 500 ms |
| `translation_scale` | 缩放桌面三轴的相对平移 | 输入正有限数值 | 随附 `teleop.yaml` 为 **1.5**，未加载配置时节点默认为 1.0。手持端移动 10 cm 时，随附配置请求 TCP 移动 15 cm，姿态和开度不缩放 |
| `max_joint_speed_rad_s` | 限制关节速度 | 输入正有限浮点数 | 默认 1.0 rad/s，同时受 URDF 限制 |
| `max_ik_jump_rad` | 限制逆解相对上一条已发指令的单轴跳变 | 输入正有限浮点数 | 默认 0.15 rad |
| `max_tracking_error_rad` | 限制实测角与上一条及待发指令的单轴偏差 | 输入正有限浮点数 | 默认 0.20 rad |
| `max_fk_position_m` | 限制正解位置误差 | 输入正有限浮点数 | 默认 0.003 m |
| `max_fk_angle_rad` | 限制正解姿态误差 | 输入正有限浮点数 | 默认 0.03 rad |
| `gripper_slew_per_s` | 限制归一化开度变化率 | 输入正有限浮点数 | 默认 2.0/s |

**切换控制模式**。在 `teleop.yaml` 中用 `control_mode` 选择跟随模式。两种模式都向 `/rm_driver/movej_canfd_cmd` 发布标准关节指令，`high_100hz` 设置 `follow=true`，`low_50hz` 设置 `follow=false`。

**高跟随平滑设置**。在驱动的 [rm_75_config.yaml](3rd_ros2/robot_control/src/rm_driver/config/rm_75_config.yaml) 的 `rm_driver.ros__parameters` 下设置 `trajectory_mode: 1` 启用曲线拟合，`radio` 为 0 至 100 的整数。系数越大，平滑效果越强，跟随滞后也会增加。使用同一驱动标准透传接口的其他高跟随程序也会使用这些设置。该驱动是独立仓库，重新导入后请核对这两个值。修改源码配置后重新构建对应包，或按第 3.2 节用 `arm_config` 和 `teleop_config` 指定各自的 YAML 绝对路径，再重启节点。

**检查控制节拍**。接合期间每 5 秒及脱开时汇总回调间隔、执行耗时和 ROS 关节指令发布间隔，依次显示均值、最大值（均为 ms）、超周期次数和样本数。执行耗时超过一拍或间隔达到两拍时输出警告，统计本身不触发停机。[厂商透传协议](https://develop.realman-robotics.com/robot/json/motionConfig/)要求高跟随周期不超过 10 ms。ROS 发布统计无法确认控制器实际收包间隔。真机验收时需核对驱动发送节拍、抖动和停手后的残余运动。

目标预览显示已下发关节指令对应的 TCP 位姿。受限时仅执行通过检查的部分，停手后保持。疑似定位跳变时机械臂和夹爪先保持，恢复跟随前可能重置手持锚点。异常持续 80 ms 会脱开。请在启动终端检查 Tracker 采样间隔和法兰验回误差。

**录制相机统一使用 [robot_control_bringup 的 usb_cameras.yaml](3rd_ros2/robot_control/src/robot_control_bringup/config/usb_cameras.yaml)。** 联合启动和录制终端默认读取已安装的同一份清单。编辑源码后按第 1.3 节重建并重新加载工作区。手持 UMI 相机继续从 `umi_calibration` 读取参数，用于夹爪开度识别。

| 清单条目 | 用途 | 设置 |
| --- | --- | --- |
| `cameras.wrist` | 必需的腕相机 | `enabled: true`，发布 `/usb_camera/wrist/image_raw/compressed` |
| `cameras.fixed` | 可选的固定视角 | 设 `enabled: false` 或省略该条目即可只录腕相机，启用后发布 `/usb_camera/fixed/image_raw/compressed` |

每路启用的相机填写不同的 `video_device`，使用 `/dev/v4l/by-path/*-video-index0`。省略 `enabled` 表示启用。清单中的 `width`、`height`、`fps` 和 `publish_reliability` 可覆盖[相机驱动默认值](3rd_ros2/robot_control/src/usb_camera/config/usb_camera.yaml)。录制使用 MJPEG、30 FPS。更多设置见[驱动清单说明](3rd_ros2/robot_control/src/robot_control_bringup/README.md#sec-2-2)。

[录制参数](src/umi_record/config/record.yaml)只包含 `sync_skew_ms`、`camera_gap_ms` 和 `source_timeout_ms`，取值见表 11。录制无需标定文件。

从旧版迁移时，先核对清单中的设备路径、分辨率和帧率。将 `end_camera_intrinsics` 和 `end_camera_hand_eye` 迁到 [TCP 标定配置](../README.md#27-机械臂末端法兰到-tcp-标定)，相对路径以新文件所在目录为准。如有自定义同步参数，将它们写入 `record.yaml`。核对后即可删除旧的 `record.local.yaml`。更新驱动、遥操与录制包后重新构建。

两台相机都要求 V4L2 提供有效的 `CLOCK_MONOTONIC` 时间戳。驱动在出队时用 ROS 系统时间减去帧龄，将采集时间写入 `CompressedImage.header.stamp`。不支持仿真时钟，不用接收时间补戳。每路还可靠发布 `usb_camera/msg/TimestampStatus`，腕相机为 `/usb_camera/wrist/timestamp_status`，固定相机为 `/usb_camera/fixed/timestamp_status`。录制端只在同一路内按完全相同的时间戳核对图像和状态。

遥操和录制仅使用逻辑右夹爪的 `rm_ros_interfaces/msg/Dex1Opening`。两端订阅 `/motion_control/right_gripper_state`，跟随和按 **H** 张爪向 `/motion_control/right_gripper_command` 发布目标。右侧反馈代次必须非零，目标沿用当前代次，左侧代次保持零。反馈代次变化后需重新接合。录制的实测开度按该消息的 ROS 接收时间参与匹配。

驱动默认将 ID 0 作为右侧、ID 1 作为左侧。若单个夹爪的物理 ID 为 1，请在 `ros2/3rd_ros2/robot_control/src/unitree_gripper/config/` 下复制 `gripper.yaml` 为 `gripper.local.yaml`，同时设置 `right_motor_id: 1`、`left_motor_id: 0`。按第 1.3 节重新构建并加载环境。HandUMI 组合启动会优先使用这份本机配置。若单独启动夹爪驱动，请用 `config_file` 显式指定该文件。接合前核对驱动启动日志中的右侧串口及电机 ID。

### 3.2 启动驱动与遥操

**启动前在控制器上配置现场电子围栏。** 按驱动文档核对网络、设备权限和现场 YAML，关闭占用夹爪串口的节点或旧服务。腕相机与手持 UMI 相机使用独立设备，腕相机设为 MJPEG、30 FPS。[机械臂和夹爪配置](3rd_ros2/robot_control/src/robot_control_bringup/README.md#21-机械臂与夹爪) · [录制相机配置](3rd_ros2/robot_control/src/robot_control_bringup/config/usb_cameras.yaml)

在新终端从仓库根目录执行。

```bash
# 加载已安装的 ROS 工作区
source \
  "$PWD/ros2/install/setup.bash"
```

```bash
# 启动机械臂、夹爪、遥操节点、腕相机和可选的固定相机
ros2 launch umi_record rm75b.launch.py
```

[联合启动入口](src/umi_record/launch/rm75b.launch.py)调用 [robot_control_bringup](3rd_ros2/robot_control/src/robot_control_bringup/README.md#sec-3-2) 启动机械臂、夹爪和腕相机。固定视角启用时，入口自动生成不含 `fixed` 的临时清单传给组合驱动，并独立启动固定相机，退出时清理临时文件。固定相机暂未连接或驱动退出时每 5 秒重试，遥操继续运行。腕相机驱动退出会结束联合启动。请勿同时运行第三方组合启动命令。

使用未安装的现场清单时，在本命令后追加 `cameras_config:="/绝对路径/usb_cameras.yaml"`，并在第 4.1 节的录制命令后追加 `--cameras-config "/绝对路径/usb_cameras.yaml"`。改动后重启两端。

只需启动控制设备时，单独运行 `ros2 launch umi_teleop rm75b.launch.py`。该[遥操入口](src/umi_teleop/launch/rm75b.launch.py)不启动录制相机，接合仍需操作终端心跳。联合启动已包含此入口，请勿重复启动。

表 10 组合启动参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 包名（位置参数） | 定位联合启动包 | 输入包名 | 此处为 `umi_record` |
| 启动文件（位置参数） | 选择启动入口 | 输入文件名 | 使用包名时必填，此处为 `rm75b.launch.py` |
| `teleop_config` | 指定表 9 的配置 | 输入 YAML 绝对路径 | 默认用已安装的 `umi_teleop/config/teleop.yaml` |
| `cameras_config` | 指定录制相机清单 | 输入 YAML 文件 | 默认使用已安装的 `robot_control_bringup/config/usb_cameras.yaml` |
| `arm_config` | 指定机械臂驱动配置 | 输入 YAML 绝对路径 | 默认用已安装的 `rm_driver/config/rm_75_config.yaml`，修改源码配置后需重新构建 `rm_driver` |
| `gripper_config_file` | 指定夹爪串口配置 | 输入 YAML 绝对路径 | 优先用已安装的 `unitree_gripper/config/gripper.local.yaml`，缺省时使用同目录的 `gripper.yaml` |

## 4 录制与真机验收

### 4.1 启动录制终端

另开交互式 Bash 终端，从仓库根目录执行。新录制使用尚不存在的输出目录。

```bash
# 加载已安装的 ROS 工作区
source \
  "$PWD/ros2/install/setup.bash"
```

```bash
# 启动录制终端和 Rerun 预览
ros2 run umi_record record
```

确认终端显示的数据集标识、目录、任务和模式。仅用终端时追加 `--no-preview`。续录时追加 `--resume --output-dir 已有原始目录`。省略的 `--repo-id` 和 `--task` 会分别从已有目录的 `meta/info.json` 读取。显式指定的值和腕相机分辨率须与原数据集一致。[录制参数定义](src/umi_record/src/record.cpp) · [续录校验](src/umi_record/scripts/record_dataset.py)

表 11 录制参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 包名（位置参数） | 定位录制包 | 输入包名 | 必填，此处为 `umi_record` |
| 可执行名（位置参数） | 选择录制节点 | 输入名称 | 必填，此处为 `record` |
| `--prefix` | 在录制程序前加启动命令 | 输入命令字符串 | 默认直接运行，指定时放在包名前 |
| `--cameras-config` | 指定联合启动使用的相机清单 | 输入 YAML 文件 | 默认使用已安装的 `robot_control_bringup/config/usb_cameras.yaml` |
| `--record-config` | 指定同步和超时参数 | 输入 YAML 文件 | 默认使用已安装的 `umi_record/config/record.yaml` |
| `--handumi-python` | 指定写入和预览进程的 Python | 输入可执行文件 | 默认取 `HANDUMI_PYTHON`，未设置时用当前目录的 `.venv/bin/python` |
| `HANDUMI_PYTHON`（环境变量） | 提供 Python 路径 | 输入可执行文件 | 默认未设置，显式命令行参数优先 |
| `--output-dir` | 保存 ROS 原始回合 | 输出目录，续录时兼作输入 | 默认按本地时间生成 `outputs/umi_teleop_record_YYYYMMDDHHMMSS`，续录时必填且须已有保存的回合 |
| `--repo-id` | 设置数据集标识 | 输入字符串 | 续录沿用原标识，新建默认 `crystal/umi`，格式为 `OWNER/NAME` |
| `--task` | 设置样本任务文本 | 输入字符串 | 续录沿用原任务，新建默认 `pick and place`，含空格时加引号 |
| `--resume` | 向已有兼容的数据集追加回合 | 行为控制项 | 默认创建新数据集 |
| `--no-preview` | 关闭 Rerun 预览，保留交互终端数采状态和按键提示 | 行为控制项 | 省略时开启预览 |
| `-h`、`--help` | 显示录制命令用法 | 行为控制项 | 默认运行录制 |
| `--ros-args` | 向录制节点传递 ROS 参数 | 输入参数列表 | 显式 `-p` 优先于录制文件，其次使用节点默认值 |
| `-p`、`--param` | 在 `--ros-args` 后覆盖节点参数 | 输入 `名称:=值` | 可重复指定下列节点参数 |
| `sync_skew_ms` | 设置图像对齐容差和等待上限 | 输入整数 | 默认 40 ms，范围 1～150 ms |
| `camera_gap_ms` | 触发腕相机帧间隔检查 | 输入整数 | 默认 50 ms，范围 34～150 ms |
| `source_timeout_ms` | 限制 ROS 数据源接收超时 | 输入整数 | 默认 150 ms，范围 50～1000 ms |

### 4.2 检查预览和设备状态

- 接合前即可预览。终端顶部显示数据集、任务、输出目录和预览开关。下方操作区按当前阶段更新按键提示。窗口不足 64 列时切换为单列。重定向标准输出时仅打印一次完整按键说明并保留纯文本事件日志。
- 「当前回合」与本次启动后的录制日志编号一致，取消的回合也占用编号。「已保存」只统计写盘成功的回合，续录时包含之前保存的回合。录制时长按分、秒和十分之一秒显示。
- 设备区显示 Tracker 定位与电量、三路相机、机械臂和夹爪反馈。● 表示正常，▲ 表示等待或提醒，✕ 表示超时。Tracker 未充电且电量低于 15% 或 UMI 相机画面超时时，操作区上方显示提醒，恢复后自动消失。
- 手持 UMI 相机只报告解码状态，不写入数据集。首帧前显示「等待画面」，帧龄或接收间隔超过 `source_timeout_ms` 时显示「画面超时」，恢复后自动更新。夹爪标签漏检不影响相机状态。
- 腕相机缺少有效取戳状态时不能开录。录制期间，任一参与录制的相机报告时间无效、时间倒退或取戳时刻变化会取消整回合。驱动和遥操节点继续运行，时间恢复后可重新开录。
- 按空格保存或按 **H** 回位完成后，录制端继续等待保存前已收到的 JPEG 取得同戳状态，等待上限为 `sync_skew_ms`。保存后收到的新图像不写入本回合。若超时仍有图像缺少状态，或封口前右夹爪反馈失效、代次改变，整回合取消，不触发保存后的自动回位。
- 固定相机显示「未启用」「等待画面」「正常」「录制中」或「画面超时」。开录时，两路最近有效帧的接收时间和 ROS 采集时间都须在 `source_timeout_ms` 内，且取戳时刻相同（均为曝光开始 SOE 或均为帧结束 EOF），才录双路。否则立即只录腕相机，恢复后从下一回合加入。终端日志会注明本回合录制的视角。
- 双路录制期间，包括按 **H** 录回位时，固定相机漏帧不补图。断流超过 `source_timeout_ms`（默认 150 ms）、JPEG 无效、时间戳不递增、队列满或写盘失败都会取消整回合。固定相机 JPEG 在后台解码校验，写盘保留原始字节。若校验跟不上采集，保存时会补验剩余帧，全部通过后才发布回合。单路与双路可在同一目录续录。首个保存的双路回合确定固定相机分辨率，变更时请使用新目录。
- Rerun 左上显示机械臂末端相机，左下显示固定相机，右侧显示两组 TCP。采集状态在终端查看。两路画面和 TCP 共用预览时间轴，暂停或回看不影响录制。要查看实时画面，请恢复跟随最新时间。未启用或超时的视角留空，恢复后自动显示。
- 两路预览宽高各为原图的四分之一，最高 10 FPS。gRPC 代理的 64 MiB 缓存会淘汰旧的预览帧。录制按各自原始分辨率和采集帧率（30 FPS）保存原始 JPEG。若画面持续为空，请[检查相机话题](3rd_ros2/robot_control/src/usb_camera/README.md#41-检查运行中的相机)。
- 自动最大化需要 X11 或 XWayland 及 `python3-gi`、`gir1.2-gtk-3.0`、`x11-utils`。不支持时可手动最大化。

<a id="142-接合录制与回位"></a>

### 4.3 接合、录制与回位

等待终端显示「【就绪】已保存 … 个回合」。**按 E 或空格接合前握稳 UMI。按空格保存或按 H 前，确认初始位姿和回位路径安全。按 H 前还须确认可以松开物体。** 回位路径可能弯曲。启动前核对[驱动实现](3rd_ros2/robot_control/src/rm_driver/src/rm_driver.cpp)和实际加载的配置。当前驱动的关节回位速度为 20%，更新后请重新核对。逆解和第四轴余量检查仅适用于手持跟随。回位结束且机械臂停稳后再接合。[驱动回位服务](3rd_ros2/robot_control/src/robot_control_bringup/README.md)

表 12 录制终端按键

| 按键 | 操作 |
| --- | --- |
| **E** | 以当前机器人和 UMI 位姿接合，机械臂开始跟随。 |
| **空格** | 接合，待同次接合的指令、腕相机、关节和夹爪反馈就绪后开录。再次按下立即保存，确认停止后自动回位，回位指令只作用于机械臂（不录回位轨迹）。停稳后按空格开始下一回合。 |
| **D** | 脱开并取消在录回合（含回位保存中）或待执行的回位。回位中请求停止。 |
| **H** | 录制中按下会脱开遥操、执行回位并张爪至 `1.0`，同时继续录制腕相机和回位轨迹，到位后再保存回合；空闲或已接合未开录时脱开并直接请求回位和张爪至 `1.0`。 |
| **S**，再按 **Enter** | 先按 **D** 并确认机械臂静止。录制空闲且关节反馈有效时，15 秒内确认，将当前七轴关节角写入控制器并覆盖初始位姿。结果见启动日志。 |
| **Esc** | 取消待确认操作或在录回合（含回位保存中）。等待开录时取消并脱开，等待回位时取消回位，回位中请求停止，空闲时退出。 |
| **Ctrl+C** | 取消在录回合、脱开并退出。已封口的保存会完成。 |

- 接合失败会终止开录。反馈等待超过 2 秒会请求脱开。按空格保存期间机械臂仍跟随 UMI。
- 按空格保存成功或非录制状态下按 **H** 后，须在 2 秒内收到同次接合的二次停止确认才会回位。反馈异常、意外脱开、取消、保存失败或退出会跳过自动回位。回位失败或取消后，已保存的回合仍在。
- 录制中按 **H** 后，终端在 2 秒内等待同次接合的二次停止确认，确认后才发起回位和张爪。回位期间继续录制，到位后封口保存。若回位途中按 **D** 或 **Esc**、采集超时、帧对齐失败或写盘出错，终端会丢弃当前回合、停发运动心跳并请求停止。收到停止提示后，请现场确认机械臂已静止。
- 手动或回位保存时的张爪回位均要求有效的夹爪反馈和命令订阅。回位失败或停止时也可能已张爪。机械臂到位且实测开度达到 `0.98` 才报告成功。等待 **S** 的确认时，**H** 或 **Esc** 只取消写入初始位姿。
- 回位中退出终端或丢失操作员心跳、关节反馈会触发停止请求。收到提示后，在现场确认机械臂静止。

## 5 数据与训练

<a id="151-转换原始录制"></a>

### 5.1 转换原始录制

更新转换脚本后，先按第 1.3 节重新构建。退出 `record` 后，从仓库根目录执行。将示例路径换为实际原始目录，转换完成后再续录。[离线转换入口](src/umi_record/scripts/convert) · [转换实现](src/umi_record/scripts/convert_record.py)

```bash
# 加载 ROS 2 Humble
source \
  /opt/ros/humble/setup.bash
# 加载已安装的 ROS 工作区
source \
  ros2/install/setup.bash
```

```bash
# 将 ROS 原始回合转换为 LeRobot 数据集
ros2 run \
  umi_record \
  convert \
  outputs/umi_teleop_record_20261209162047
```

默认使用 **`future_state`**，动作取下一拍实测的七轴关节角和夹爪开度，保留按 **H** 录入的回位段。终端显示进度和剩余时间。成功后检查 `outputs/lerobot_umi_teleop_record_20261209162047`。若目录已存在，用 `--output` 指定新目录。通用的 `--prefix` 见表 11。

表 13 离线转换参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 包名（位置参数） | 定位录制包 | 输入包名 | 必填，此处为 `umi_record` |
| 可执行名（位置参数） | 选择转换程序 | 输入名称 | 必填，此处为 `convert` |
| `source`（位置参数） | 选择 ROS 原始录制或包含 `raw/` 的推理录制会话 | 输入目录 | 必填，原始录制目录须含 `meta/info.json` 和已保存的回合 |
| `--cameras` | 选择要导出的相机 | 输入字符串 | 默认 `auto`，单路和双路混合目录必须指定 `wrist` 或 `both` |
| `--action-source` | 选择下一拍七轴动作来源 | 输入字符串 | 默认 `future_state`，可选 `command`。两种模式的夹爪都取下一拍实测开度 |
| `--output` | 写入 LeRobot v3 数据集 | 输出目录 | 可选，默认在 `source` 同级创建 `lerobot_<输入目录名>`。输出目录须位于原始目录外且尚不存在 |
| `--workers` | 控制并行准备的回合数 | 正整数 | 默认 2，实际并行数最多为筛选后保留的回合数 |
| `HANDUMI_PYTHON`（环境变量） | 指定转换用 Python | 输入可执行文件 | 未设置或为空时，使用当前目录的 `.venv/bin/python` |
| `-h`、`--help` | 显示转换帮助 | 行为控制项 | 省略时执行转换 |

纯单路目录默认仅导出腕图，纯双路目录默认导出两个视角。混合目录可以按需分别转换，原始回合保持不变。

```bash
# 全部可用回合，只导出腕图
ros2 run umi_record convert outputs/umi_teleop_record_20261209162047 --cameras wrist --output outputs/ros2-wrist
# 仅导出可对齐的双路回合
ros2 run umi_record convert outputs/umi_teleop_record_20261209162047 --cameras both --output outputs/ros2-both
```

需要七轴指令标签时，使用下例。该模式只取按 **H** 前的连续遥操帧，少于两帧则跳过该回合。夹爪仍取下一拍实测开度。

```bash
# 另存七轴指令数据集
ros2 run \
  umi_record \
  convert \
  outputs/umi_teleop_record_20261209162047 \
  --action-source command \
  --output outputs/ros2-command
```

#### 5.1.1 核对转换结果

- **筛选**。两种模式都检查完整原始回合（含回位段）。实测开度须至少一次从 ≥ 0.8 降至 < 0.8，再回到 ≥ 0.8。终端列出跳过的回合。全部跳过时转换失败，不生成输出目录。
- **样本**。选中片段的 N 帧生成 N−1 条样本，末帧只提供动作标签。`observation.state` 为 `state[t]`，七轴单位为 rad，开度 0 全闭、1 全开。`observation.images.right_wrist` 内嵌 30 FPS 原始 JPEG。
- 双路输出额外提供 `observation.images.workspace`，保留固定相机自身的分辨率和 JPEG。每个待导出的腕相机采样点按 `stamp_ns` 选取 ±40 ms 内最近的固定相机帧，等距取较早帧，可复用。任一点无法匹配时跳过整个回合。转换报告用 `missing_workspace` 标记单路回合，用 `workspace_out_of_sync` 标记对齐失败的回合。
- **末端位姿**。`observation.actual_tcp` 和 `observation.target_tcp` 分别保留第 t 帧的实测和目标位姿，两种动作模式都与 `observation.state` 同帧。两列均为 `base_link` 下的七维 float32，顺序为 `[x, y, z, qx, qy, qz, qw]`，位置单位为米。读取时先检查 `observation.tcp_valid`，两项依次对应实测和目标，1 表示有效，0 表示缺失。缺失位姿（包括旧回合缺列和回位段缺少目标）用七个零占位。
- **标签**。`future_state` 使用 `state[t+1]`。`command` 使用 `command[t+1, :7]` 和 `state[t+1, 7]`。按录制顺序写入，输出的 `meta/handumi_convert.json` 记录回合映射和跳过原因，版本 2 还记录 `action_source`、`arm_action` 和 `gripper_action`。[动作定义](../src/handumi/dataset/ros2_actions.py)

#### 5.1.2 排查原始数据

`meta/info.json` 保存配置和分辨率。`episodes/000000/` 等回合目录包含原始 JPEG 视频 `right_wrist.avi` 和逐帧数据 `samples.parquet`。帧号、实测 `state` 和指令 `command` 按时间对齐。`stamp_ns` 与 `image_stamp_ns` 单位为纳秒，值不同时表示复用了上一帧。[数据集定义](src/umi_record/scripts/record_dataset.py) · [时间对齐](src/umi_record/src/synchronization.hpp)

双路回合另有 `workspace.avi` 与 `workspace.parquet`。后者逐帧记录从零开始的 `frame_index` 和 ROS 纳秒时间戳 `stamp_ns`。两路独立录制，帧数可以不同。时间表只保存映射后的 ROS 时间。关节、右夹爪、命令和 TCP 与腕相机在线匹配，两路图像在转换时按第 5.1 节的规则对齐。旧版单路目录无需迁移。

新录制的 `samples.parquet` 还保存机械臂基座系 `base_link` 下的两列 TCP 位姿，关闭预览也会记录。每列按 `[x, y, z, qx, qy, qz, qw]` 排列，位置单位为米，姿态为四元数。

- `actual_tcp` 取同步窗口内最接近采样时间 `stamp_ns` 的实测位姿，回位期间继续记录。
- `target_tcp` 取与该行 `command` 发布时间戳完全相同的目标位姿，回位时为空。

缺少匹配消息、坐标系不符、分量非有限或四元数范数与 1 的偏差超过 `1e-7` 时，对应位姿为空，其他数据照常保存。续录不会为旧回合补列。

新录制的 `command_semantics` 为 `published_or_null_during_return`。遥操时 `command_source` 为 `published`，保存同拍已发指令。从按 **H** 起（含等待停止）标为 `return`，指令为空，保留图像与反馈。旧回合缺少来源列时，非空指令视为已发布。若旧数据把回位反馈写入指令列，请用 `future_state`。续录首次保存时只更新清单，保留旧回合文件。

#### 5.1.3 为旧录制补齐机械臂 TCP

旧版 ROS 原始目录可以直接续录。需要为历史回合补齐 TCP 时，先停止录制和转换，按第 1.3 节重新构建并加载 `umi_teleop` 与 `umi_record`。从仓库根目录运行以下命令。离线正解无需连接机器人。

```bash
raw=outputs/umi_teleop_record_20261210111549
ros2 run umi_record migrate_tcp "$raw" --dry-run
ros2 run umi_record migrate_tcp "$raw"
ros2 run umi_record record --resume --output-dir "$raw"
```

默认使用已安装的 `umi_teleop/config/teleop.yaml` 中的 `robot_tcp_calibration`。若录制时使用了其他工具外参，预检和正式迁移都要加上 `--tcp-calibration /path/to/T_end_tcp.yaml`。续录时保持原来的数据集标识、任务和分辨率。

旧表缺少 `command_source` 且存在空指令时，预检和正式迁移都会报错。请先核实这些帧的指令来源，脚本不会自动将它们标记为回位。

脚本按同一行的 `state[:7]` 和 `command[:7]` 分别调用 RM75B SDK 正解，再右乘工具变换 `T_end_tcp`。历史位姿由关节样本重建，可能与当时在线话题的采样时刻略有差异。空指令对应空目标。旧数据若曾用反馈代替回位指令，无法自动识别该段。已有两列 TCP 的回合整段跳过，即使个别帧缺值也不改写。

- `--dry-run` 只做计算和校验。正式迁移在原目录旁创建 `<原目录名>_backup_before_tcp`，保存原始清单和待迁移的采样表，视频保持原位。原目录的 `meta/tcp_migration.json` 记录标定 SHA-256、重建方式、回合编号、帧数与文件摘要。
- 若迁移意外中断，先用相同标定重跑迁移命令，脚本核对已有备份后继续。需要手动恢复时，停止所有写入，只将备份中各回合的 `samples.parquet` 复制回对应路径，移出原目录的 `meta/tcp_migration.json`。保留原目录当前的 `meta/info.json`，以兼容迁移后追加的回合。不要用备份目录整体覆盖原目录。
- 迁移不会更新已有 LeRobot 数据集。按第 5.1 节重新转换到新目录即可使用补齐的位姿。

<a id="混合-umi-与-ros2-遥操数据"></a>

<a id="152-混合-umi-与-ros2-遥操数据"></a>

### 5.2 混合 UMI 与 ROS 2 遥操数据

从仓库根目录执行。准备 `handumi convert` 输出的 RM75B 关节数据集和第 5.1 节的 ROS 2 数据集。两份 LeRobot v3.0 数据集须使用相同的八维关节字段、腕相机格式、分辨率和帧率。两路均为旧视频格式时也可混合。[混合实现](../src/handumi/dataset/act_mix.py)

**`prepare-act-mix` 默认使用 `command`。** 接续第 5.1 节的默认转换结果时，混合命令必须显式指定 `--action-source future_state`。旧版转换结果需从原始录制重新转换才能使用此模式。

```bash
# 混合 UMI 关节轨迹和 ROS 2 实测轨迹
uv run --no-sync handumi dataset prepare-act-mix \
  --umi outputs/umi-joints-jpeg \
  --ros2 outputs/lerobot_umi_teleop_record_20261209162047 \
  --action-source future_state \
  --output outputs/umi-act-mixed-jpeg
```

实测模式逐回合核对两路 `action[:-1] == observation.state[1:]`，保留末条标签。追加 `--ros2-raw` 可独立核对含末帧在内的 ROS 2 实测反馈。[命令参数](../src/handumi/scripts/prepare_act_mix.py)

表 14 ACT 混合数据集参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--no-sync`（`uv run`） | 使用已有环境运行 | 行为控制项 | 省略时由 uv 检查并同步环境 |
| `--umi` | 读取 RM75B 关节数据集 | 输入目录 | 必填，使用 `handumi convert` 的输出 |
| `--ros2` | 读取 ROS 2 转换数据集 | 输入目录 | 必填，使用第 5.1 节的输出 |
| `--action-source` | 指定与 ROS 2 转换一致的动作来源 | 输入字符串 | 默认 `command`，可选 `future_state` |
| `--ros2-raw` | 读取对应 ROS 2 录制的原始样本 | 输入目录 | `command` 必填，`future_state` 可选，须与 `--ros2` 对应 |
| `--output` | 保存混合训练集 | 输出目录 | 必填，须尚不存在 |
| `--repo-id` | 设置训练集标识 | 输入字符串 | 默认 `local/<输出目录名>` |
| `-h`、`--help` | 显示命令帮助 | 行为控制项 | 省略时准备混合数据集 |

任一输入包含第 5.1.1 节的 TCP 字段时，混合结果按当前帧原样保留 `observation.actual_tcp`、`observation.target_tcp` 和 `observation.tcp_valid`。缺少整组字段的来源（如仅有关节轨迹的 UMI 数据）填零，有效标记为 `[0, 0]`。两侧都没有 TCP 时沿用原有字段。两种动作模式均不对位姿做下一拍偏移。

表 15 两种模式的动作来源

| 混合模式 | UMI 动作 | ROS 2 七轴动作 | ROS 2 夹爪动作 | `--ros2-raw` |
| --- | --- | --- | --- | --- |
| `future_state` | 下一拍 IK 轨迹 | 下一拍实测关节角 | 下一拍实测开度 | 可选 |
| `command`（混合默认） | 下一拍 IK 轨迹 | 下一拍指令 | 下一拍指令 | 必填 |

使用第 5.1 节另存的 `command` 数据集或兼容的旧版数据时，须提供原始目录。混合时按回位边界截取遥操段，恢复完整的 `command[t+1]`，夹爪指令可能与单独转换时的实测开度不同。

```bash
# 从原始录制恢复完整指令并混合
uv run --no-sync handumi dataset prepare-act-mix \
  --umi outputs/umi-joints-jpeg \
  --ros2 outputs/ros2-command \
  --ros2-raw outputs/umi_teleop_record_20261209162047 \
  --output outputs/umi-act-mixed-command
```

两种模式均保留 UMI 的 IK 观测和 ROS 2 的实测观测，按回合复制 JPEG，重建索引和归一化统计。`meta/handumi_act_mix.json` 版本 2 记录动作来源与语义、总帧数和回合范围（不含上界）。仅提供原始目录时记录 `raw_path`。

<a id="152-训练-act"></a>
<a id="153-训练-act"></a>

### 5.3 训练 ACT

JPEG 数据集使用带动作列投影的 LeRobot 训练环境，避免取每个动作窗口时重复解码图像。本机使用相邻 `lerobot` 工作区的 0.6.2。部署到以 1920×1080、30 FPS JPEG 取帧的 RM75B ACT 时，选择对应规格的图像数据，并关闭训练图像增强。按混合命令的输出填写数据集标识和路径。[LeRobot 按列读取实现](../../lerobot/src/lerobot/datasets/dataset_reader.py)

```bash
# 从 HandUMI 仓库根目录使用相邻的训练环境
../lerobot/.venv/bin/lerobot-train \
  --dataset.repo_id=local/umi-act-mixed-jpeg \
  --dataset.root="$PWD/outputs/umi-act-mixed-jpeg" \
  --dataset.image_transforms.enable=false \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/act_umi_ros2
```

表 16 ACT 训练参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--dataset.repo_id` | 指定数据集标识 | 输入字符串 | 必填，填写待训练数据集的标识 |
| `--dataset.root` | 指定本地数据集 | 输入目录 | 省略时按标识查找 LeRobot 缓存，此处填转换或混合后的目录 |
| `--dataset.image_transforms.enable` | 配置训练图像增强 | 行为控制项 | [默认 `false`](../../lerobot/src/lerobot/transforms/transforms.py)，可设为 `true` |
| `--policy.type` | 选择策略类型 | 输入值 | 新训练需选择策略，本例为 `act` |
| `--policy.device` | 选择训练设备 | 输入值 | 省略或所选设备不可用时自动选择，可指定 `cuda`、`cpu` 等可用设备 |
| `--policy.push_to_hub` | 控制是否上传模型 | 行为控制项 | 默认 `true`，本例用 `false` 仅保存到本地 |
| `--output_dir` | 保存训练产物与权重 | 输出目录 | 省略时在 `outputs/train/` 下按日期、时间和运行名生成目录 |
