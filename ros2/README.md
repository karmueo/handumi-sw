# Vive UMI 遥操 RM75B 与 LeRobot 录制

在 Ubuntu 22.04（aarch64）和 ROS 2 Humble 上，用 Vive UMI 遥操 RM75B 与 Dex1-1，将腕相机视频、实测关节角与开度、下发目标录制为原始数据，再转换为 LeRobot v3 数据集。

从仓库根目录开始。准备 ROS 2 Humble、`colcon`、vcstool（Ubuntu 软件包 `python3-vcstool`）和 HandUMI 的 Vive 环境。真机启动还需现场标定、机械臂网络连通及夹爪串口和相机设备的读写权限。[Vive 安装](../README.md#12-安装项目依赖并编译原生-libsurvive-模块)

## 1.1 构建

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

在 `ros2/` 中用 vcstool 导入驱动。清单固定了构建使用的版本。[依赖清单](dependencies.repos)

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

从旧的独立驱动工作区迁移时，首次构建在 `--cmake-args` 前插入 `--cmake-clean-cache`。[遥操 CMake 配置](src/umi_teleop/CMakeLists.txt) · [录制 CMake 配置](src/umi_record/CMakeLists.txt)

```bash
# 构建设备驱动、遥操和录制包
colcon build \
  --base-paths src 3rd_ros2/robot_control/src \
  --cmake-args \
  -DPython3_EXECUTABLE=/usr/bin/python3 \
  -DCMAKE_BUILD_TYPE=Release
```

表 4 构建参数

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

## 1.2 软件验证

### 1.2.1 C++ 测试

在已加载工作区的构建终端执行，构建时须启用 `BUILD_TESTING`。

```bash
# 运行遥操和录制包的 C++ 测试
colcon test \
  --packages-select umi_teleop umi_record
```

表 5 ROS 包测试参数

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

表 6 测试结果参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--test-result-base` | 指定结果根目录 | 输入目录 | 默认 `build` |
| `--all` | 同时列出通过的结果文件 | 行为控制项 | 默认仅列出有错误或失败的文件 |
| `--result-files-only` | 仅输出结果文件路径 | 行为控制项 | 默认显示结果统计 |
| `--verbose` | 显示失败和错误详情 | 行为控制项 | 默认显示摘要 |
| `--delete` | 删除结果文件 | 行为控制项 | 默认保留，启用后需终端确认 |
| `--delete-yes` | 删除结果文件并跳过确认 | 行为控制项 | 默认保留 |

### 1.2.2 Python 与模拟录制测试

另开终端，从仓库根目录执行。

```bash
# 验证数据写入、续录和预览
uv run pytest \
  tests/ros2
```

表 7 Python 测试参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 测试路径（位置参数） | 指定 pytest 收集范围 | 输入文件或目录 | 省略时按项目配置收集 `tests/` |
| `HANDUMI_ROS_INTEGRATION`（环境变量） | 启用模拟 ROS 录制测试 | 行为控制项 | 默认跳过，设为 `1` 时启用 |

模拟录制需要本机 DDS 回环。在同一终端继续，确认能保存和取消回合，且 LeRobot 能读回转换后的视频和动作。[Python 测试配置](../pyproject.toml) · [模拟录制测试](../tests/ros2/test_mock_recording.py)

```bash
# 加载已安装的 ROS 工作区
source \
  "$PWD/ros2/install/setup.bash"
# 验证模拟 ROS 录制和数据读取
HANDUMI_ROS_INTEGRATION=1 \
uv run pytest \
  tests/ros2
```

## 1.3 标定与启动

### 1.3.1 填写现场配置

编辑 `ros2/src/umi_teleop/config/teleop.yaml` 中的 `umi_teleop.ros__parameters`，填写本机标定和依赖文件的绝对路径。两份桌面标定须使用相同的轴方向。改动在节点重启后生效。[遥操配置](src/umi_teleop/config/teleop.yaml) · [节点参数](src/umi_teleop/src/teleop.cpp) · [标定校验](src/umi_teleop/src/hardware.cpp)

表 8 遥操与 TCP 标定配置

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `umi_calibration` | 载入手持端 `tracker_tcp`、相机与夹爪标定 | 输入 YAML | 必填，见 [Vive Tracker 到 TCP 标定](../README.md#25-vivetracker到tcp标定) |
| `desk_frame` | 载入 Vive 三点桌面标定 | 输入 `desk.frame` | 必填，见 [桌面坐标系标定](../README.md#23-桌面坐标系标定) |
| `robot_table_calibration` | 载入 `robot_from_table` 的旋转 | 输入 YAML | 必填，使用已核验的 [RM75B 桌面标定](../README.md#28-机械臂基坐标系到桌面坐标系的标定) |
| `robot_tcp_calibration` | 载入 Dex1-1 相对 `Link7` 的 TCP 外参，也是 TCP 标定的默认输出 | 输入兼输出 YAML | 遥操必填，使用 [法兰到 TCP 标定](../README.md#27-机械臂末端法兰到-tcp-标定) 的结果或已核验的 HandUMI 标定 |
| `end_camera_device` | 选择实时 TCP 标定的腕相机 | 输入 V4L2 设备路径 | 实时标定必填，无默认值 |
| `end_camera_fps` | 设置实时 TCP 标定的采集帧率 | 输入整数 | 实时标定必填，填相机支持的正整数 FPS |
| `end_camera_intrinsics` | 提供 TCP 标定的腕相机鱼眼内参 | 输入 YAML | 实时与离线标定均必填，无默认值 |
| `end_camera_hand_eye` | 提供 TCP 标定的相机与 Link7 手眼外参 | 输入 YAML | 实时与离线标定均必填，无默认值 |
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

每拍从最近一次通过检查的 TCP 插值目标出发，沿路径尝试最多七个候选步长。候选经 RM75B SDK 逆解、法兰验回、关节限位、速度、跟随误差和 TCP 方向检查后才能下发。目标预览显示已发关节指令的 TCP 正解。映射后单拍平移超过 30 mm 或转角超过 0.10 rad 时，节点用不同设备时刻的相邻样本确认运动方向和速度是否连续。连续快动作只跟随最新一段，并先把候选截短到局部范围。疑似跳点先保持关节和夹爪，回到可信锚点附近可恢复；持续异常满 80 ms 则脱开。另有一条收敛恢复路径。最近四个可信本体样本跨 30～80 ms、各段角速度不超过 1 rad/s 时，用首尾位置估计平移速度。若初始姿态跳变为 0.10～0.40 rad，本体位置外推误差不超过 15 mm，再观察三个独立新样本。三拍都须处于局部步长内，外推误差均不超过 15 mm，相邻间隔不超过 40 ms，自跳变起跨度至少 40 ms。姿态偏差每拍须下降至少 0.005 rad，第三拍不超过 0.18 rad 且不超过初始偏差的 70%。确认拍保持七轴与开度，重置手持锚点和回程补偿，下一拍才跟随。进入保持或发生运动异常时，启动终端输出最近控制拍读取的 Tracker 序号、设备采样与主机回调间隔（重复样本为 0 ms）。法兰验回失败时输出阶段、位置和姿态残差与阈值、法兰目标及关节种子。受限时只接收本拍通过试算的位移和转角，停手后保持该指令。

`end_camera_*` 用于 TCP 标定。录制的腕相机参数由表 9 的 `camera_config` 指定。[TCP 标定入口](../src/handumi/scripts/calibrate_robot_tcp.py)

### 1.3.2 启动驱动与遥操

**启动前在控制器上配置现场电子围栏。** 按驱动文档核对网络、设备权限和现场 YAML，关闭占用夹爪串口的节点或旧服务。腕相机与手持 UMI 相机使用独立设备，腕相机设为 MJPEG、30 FPS。[机械臂和夹爪配置](3rd_ros2/robot_control/src/robot_control_bringup/README.md#2-一键启动) · [腕相机配置](3rd_ros2/robot_control/src/usb_camera/README.md#12-配置相机)

在新终端从仓库根目录执行。

```bash
# 加载已安装的 ROS 工作区
source \
  "$PWD/ros2/install/setup.bash"
```

```bash
# 启动机械臂、夹爪、腕相机与遥操节点
ros2 launch \
  umi_teleop \
  rm75b.launch.py \
  teleop_config:="$PWD/ros2/src/umi_teleop/config/teleop.yaml" \
  camera_config:="$PWD/ros2/3rd_ros2/robot_control/src/usb_camera/config/usb_camera.yaml"
```

保留启动终端查看日志。按现场配置替换示例路径，必要时在命令末尾追加 `arm_config:=绝对路径` 或 `gripper_config_file:=绝对路径`。[启动参数定义](src/umi_teleop/launch/rm75b.launch.py)

表 9 组合启动参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 包名（位置参数） | 定位遥操包 | 输入包名 | 此处为 `umi_teleop` |
| 启动文件（位置参数） | 选择启动入口 | 输入文件名 | 使用包名时必填，此处为 `rm75b.launch.py` |
| `teleop_config` | 指定表 8 的配置 | 输入 YAML 绝对路径 | 默认用已安装的 `umi_teleop/config/teleop.yaml` |
| `camera_config` | 指定腕相机驱动配置 | 输入 YAML 绝对路径 | 必填，无默认值 |
| `arm_config` | 指定机械臂驱动配置 | 输入 YAML 绝对路径 | 默认用已安装的 `rm_driver/config/rm_75_config.yaml` |
| `gripper_config_file` | 指定夹爪串口配置 | 输入 YAML 绝对路径 | 默认用已安装的 `unitree_gripper/config/gripper.yaml` |

## 1.4 录制与真机验收

### 1.4.1 启动录制终端

另开交互式 Bash 终端，从仓库根目录执行。新录制使用尚不存在的输出目录。

```bash
# 加载已安装的 ROS 工作区
source \
  "$PWD/ros2/install/setup.bash"
```

```bash
# 启动录制终端和 Rerun 预览
ros2 run \
  umi_record \
  record
```

只用终端时，运行 `ros2 run umi_record record --no-preview`。交互终端在最新日志下方原地刷新「数采状态」和[按键提示](#142-接合录制与回位)。面板显示录制阶段、已保存回合数、当前回合时长、Tracker 定位与电量、两路相机、机械臂、夹爪和遥操诊断。按 **S** 后，按键区切换为确认倒计时和可用操作。标准输出重定向到文件或管道时只打印一次按键说明，保留事件日志。

Rerun 启动后自动最大化，左上角显示机械臂末端相机，左下角显示采集状态，右侧显示两组 TCP。无需接合即可预览。暂停或拖动时间轴时，相机画面和采集状态继续更新。预览以较低的 CPU 调度优先级运行，最高 10 FPS，画面宽高各为原图的四分之一。录制按 30 FPS 保存原始 JPEG。若一直显示「末端相机 等待画面」，请[检查相机话题](3rd_ros2/robot_control/src/usb_camera/README.md#161-检查运行中的相机)。

「数采状态」分别显示手持 UMI 相机和机械臂末端相机。遥操节点在 `/umi/teleop/umi_camera_frame` 上发布手持相机成功解码的帧时间。首帧到达前显示「UMI 相机 等待画面」，收到新鲜帧后显示「正常」。帧龄或接收间隔超过 `source_timeout_ms`（默认 150 ms）时显示「画面超时」，恢复出图后自动更新。夹爪标签漏检不影响相机状态。手持相机画面不写入数据集。

自动最大化使用 X11 或 XWayland，需要 Ubuntu 的 `python3-gi`、`gir1.2-gtk-3.0` 和 `x11-utils`。桌面不支持时仍可手动最大化。

从终端确认数据集标识、输出目录、任务和录制模式。续录时追加 `--resume --output-dir 已有原始目录`，沿用原数据的 `repo-id`、任务文本和腕相机分辨率。已有 LeRobot 数据集可直接用于训练。[录制参数定义](src/umi_record/src/record.cpp) · [续录校验](src/umi_record/scripts/record_dataset.py)

表 10 录制参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 包名（位置参数） | 定位录制包 | 输入包名 | 必填，此处为 `umi_record` |
| 可执行名（位置参数） | 选择录制节点 | 输入名称 | 必填，此处为 `record` |
| `--prefix` | 在录制程序前加启动命令 | 输入命令字符串 | 默认直接运行，指定时放在包名前 |
| `--handumi-python` | 指定写入和预览进程的 Python | 输入可执行文件 | 默认取 `HANDUMI_PYTHON`，未设置时用当前目录的 `.venv/bin/python` |
| `HANDUMI_PYTHON`（环境变量） | 提供 Python 路径 | 输入可执行文件 | 默认未设置，显式命令行参数优先 |
| `--output-dir` | 保存 ROS 原始回合 | 输出目录，续录时兼作输入 | 默认按本地时间生成 `outputs/umi_teleop_record_YYYYMMDDHHMMSS`，续录时必填且须已有保存的回合 |
| `--repo-id` | 设置数据集标识 | 输入字符串 | 默认 `crystal/umi`，格式为 `OWNER/NAME` |
| `--task` | 设置样本任务文本 | 输入字符串 | 默认 `pick and place`，含空格时加引号 |
| `--resume` | 向已有兼容的数据集追加回合 | 行为控制项 | 默认创建新数据集 |
| `--no-preview` | 关闭 Rerun 预览，保留交互终端数采状态和按键提示 | 行为控制项 | 省略时开启预览 |
| `-h`、`--help` | 显示录制命令用法 | 行为控制项 | 默认运行录制 |
| `--ros-args` | 向录制节点传递 ROS 参数 | 输入参数列表 | 可省略，省略时使用节点默认值 |
| `-p`、`--param` | 在 `--ros-args` 后覆盖节点参数 | 输入 `名称:=值` | 可重复指定下列节点参数 |
| `sync_skew_ms` | 设置图像对齐容差和等待上限 | 输入整数 | 默认 40 ms，范围 1～150 ms |
| `camera_gap_ms` | 触发腕相机帧间隔检查 | 输入整数 | 默认 50 ms，范围 34～150 ms |
| `source_timeout_ms` | 限制 ROS 数据源接收超时 | 输入整数 | 默认 150 ms，范围 50～1000 ms |

### 1.4.2 接合、录制与回位

等待终端显示「【就绪】已保存 … 个回合」。**按 E 或空格接合前握稳 UMI。按空格保存或按 H 前，确认初始位姿和回位路径安全。按 H 前还须确认可以松开物体。** 驱动默认以控制器 30% 速度（由 `rm_driver` 参数 `return_home_speed` 配置，范围 1～100）执行关节回位，路径可能弯曲。逆解和第四轴余量检查仅适用于手持跟随。回位结束且机械臂停稳后再接合。[驱动回位服务](3rd_ros2/robot_control/src/robot_control_bringup/README.md)

表 11 录制终端按键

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

## 1.5 数据与训练

### 1.5.1 转换原始录制

退出 `record` 后，从仓库根目录执行。将示例路径换为实际原始目录，转换完成后再续录。[离线转换入口](src/umi_record/scripts/convert) · [转换实现](src/umi_record/scripts/convert_record.py)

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

上例默认输出到 `outputs/lerobot_umi_teleop_record_20261209162047`。终端显示已保存回合数、累计处理帧数和预计剩余时间。并行准备的回合按录制顺序写入。若默认目录已存在，可在命令末尾追加 `--output outputs/umi-ros2-lerobot` 指定新目录。`ros2 run` 的 `--prefix` 用法见表 10。

同一份原始录制可以另存为未来轨迹数据集，用于纯遥操基线训练或与 UMI 关节数据直接合并。更新脚本后，按第 1.1 节重新构建 `umi_record` 并加载工作区。

```bash
ros2 run umi_record convert \
  outputs/umi_teleop_record_20261209162047 \
  --action-source future_state \
  --output outputs/ros2-future-state
```

表 12 离线转换参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 包名（位置参数） | 定位录制包 | 输入包名 | 必填，此处为 `umi_record` |
| 可执行名（位置参数） | 选择转换程序 | 输入名称 | 必填，此处为 `convert` |
| `source`（位置参数） | 选择 ROS 原始录制或包含 `raw/` 的推理录制会话 | 输入目录 | 必填，原始录制目录须含 `meta/info.json` 和已保存的回合 |
| `--action-source` | 选择下一拍七轴动作来源 | 输入字符串 | 默认 `command`，可选 `future_state`。两种模式的夹爪都取下一拍实测开度 |
| `--output` | 写入 LeRobot v3 数据集 | 输出目录 | 可选，默认在 `source` 同级创建 `lerobot_<原始目录名>`。输出目录须位于原始目录外且尚不存在 |
| `--workers` | 控制并行准备的回合数 | 正整数 | 默认 2，实际并行数最多为已有回合数 |
| `HANDUMI_PYTHON`（环境变量） | 指定转换用 Python | 输入可执行文件 | 未设置或为空时，使用当前目录的 `.venv/bin/python` |
| `-h`、`--help` | 显示转换帮助 | 行为控制项 | 省略时执行转换 |

- 原始回合在 `episodes/000000/` 等目录，以 `right_wrist.avi` 保存原生 JPEG，以 `samples.parquet` 保存帧号、时间、实测 `state`、遥操指令 `command` 和逐帧来源 `command_source`。遥操段标为 `published`，保存同拍已发指令。从按 **H** 的采样时刻起（含等待停止阶段）标为 `return`，保留图像和实测反馈，`command` 为空。`stamp_ns` 与 `image_stamp_ns` 均为纳秒，两者不同时表示复用了上一帧。`meta/info.json` 保存配置与分辨率。
- 新录制的 `command_semantics` 为 `published_or_null_during_return`。旧回合没有来源列时，按原格式将非空指令视为已发布指令。若旧数据曾把回位反馈填入指令列，无法自动区分，请使用 `future_state`。续录首次保存新回合时更新清单，原回合文件保持不变。
- `command` 只使用按 **H** 前连续的遥操帧，少于两帧时跳过该回合。`future_state` 保留完整回位轨迹。所选片段有 N 帧时生成 N−1 条样本，末帧仅提供上一帧的动作标签。两种模式均保留 30 FPS，将原始 JPEG 字节内嵌到 `observation.images.right_wrist`，`observation.state` 取同拍实测值 `state[t]`。七轴单位为 rad，夹爪开度 0 全闭、1 全开。[数据集定义](src/umi_record/scripts/record_dataset.py) · [时间对齐](src/umi_record/src/synchronization.hpp)
- `command` 取下一拍已下发的关节目标 `command[t+1, :7]` 和实测开度 `state[t+1, 7]`。`future_state` 取完整八维实测值 `state[t+1]`。转换记录 `meta/handumi_convert.json` 从版本 2 起用 `action_source`、`arm_action` 和 `gripper_action` 标明动作来源。
- 两种模式均使用完整原始回合（包括回位段）的实测夹爪开度进行筛选。开度 `state[7]`，须至少经过一次从不小于 `0.8` 降至小于 `0.8` 再恢复至不小于 `0.8` 的完整开合过程，否则视为数据不完整并在终端提示后跳过该回合。保留回合与原始回合编号的映射及跳过记录保存在输出目录的 `meta/handumi_convert.json`；若所有回合均不完整，转换失败且不生成输出目录。

<a id="混合-umi-与-ros2-遥操数据"></a>

### 1.5.2 混合 UMI 与 ROS2 遥操数据

从仓库根目录执行。准备 `handumi convert` 输出的 RM75B 关节数据集和第 1.5.1 节转换后的 ROS2 数据集。两份 LeRobot v3.0 数据集须使用相同的八维关节字段、腕相机格式、分辨率和帧率。两路旧视频源也可沿用原有的混合方式。[混合实现](../src/handumi/dataset/act_mix.py)

| `--action-source` | UMI 动作 | ROS2 七轴动作 | ROS2 夹爪动作 | `--ros2-raw` |
| --- | --- | --- | --- | --- |
| `command`（默认） | 下一拍 IK 轨迹 | 下一拍指令 | 下一拍指令 | 必填，用于恢复完整指令 |
| `future_state` | 下一拍 IK 轨迹 | 下一拍实测关节角 | 下一拍实测开度 | 可选，用于核对含末帧的实测反馈 |

**默认指令模式**兼容旧版转换数据。混合时按转换所用的回位边界截取遥操段，从原始录制恢复完整的 `command[t+1]`，其中夹爪指令可能与单独转换时的实测开度不同。

```bash
# 从 UMI 关节数据和 ROS2 遥操数据创建 ACT 训练集
uv run --no-sync handumi dataset prepare-act-mix \
  --umi outputs/umi-joints-jpeg \
  --ros2 outputs/lerobot_umi-ros2-jpeg \
  --ros2-raw outputs/umi-ros2 \
  --output outputs/umi-act-mixed-jpeg
```

**未来轨迹模式**要求 ROS2 数据集已用 `--action-source future_state` 转换。旧版数据集需从原始录制重新转换。混合时逐回合核对两路 `action[:-1] == observation.state[1:]`，保留原有动作和最后一条标签。若需独立核对最后一条 ROS2 标签，可追加 `--ros2-raw` 指向对应录制。

```bash
uv run --no-sync handumi dataset prepare-act-mix \
  --umi outputs/umi-joints-jpeg \
  --ros2 outputs/ros2-future-state \
  --action-source future_state \
  --output outputs/umi-act-mixed-future-state
```

两种模式均保留 UMI 的 IK 观测和 ROS2 的实测观测，按回合复制 JPEG 字节，重建回合索引和归一化统计。`meta/handumi_act_mix.json` 版本 2 记录动作来源、各来源的动作语义、总帧数和回合范围（上界不包含在内）。仅在提供原始目录时记录 `raw_path`。[命令参数](../src/handumi/scripts/prepare_act_mix.py)

表 13 ACT 混合数据集参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--no-sync`（`uv run`） | 使用已有环境运行 | 行为控制项 | 省略时由 uv 检查并同步环境 |
| `--umi` | 读取 RM75B 关节数据集 | 输入目录 | 必填，使用 `handumi convert` 的输出 |
| `--ros2` | 读取 ROS2 转换数据集 | 输入目录 | 必填，使用第 1.5.1 节的输出 |
| `--action-source` | 指定与 ROS2 转换一致的动作来源 | 输入字符串 | 默认 `command`，可选 `future_state` |
| `--ros2-raw` | 读取对应 ROS2 录制的原始样本 | 输入目录 | `command` 必填，`future_state` 可选，须与 `--ros2` 对应 |
| `--output` | 保存混合训练集 | 输出目录 | 必填，须尚不存在 |
| `--repo-id` | 设置训练集标识 | 输入字符串 | 默认 `local/<输出目录名>` |
| `-h`、`--help` | 显示命令帮助 | 行为控制项 | 省略时准备混合数据集 |

<a id="152-训练-act"></a>

### 1.5.3 训练 ACT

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

表 14 ACT 训练参数

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--dataset.repo_id` | 指定数据集标识 | 输入字符串 | 必填，填写待训练数据集的标识 |
| `--dataset.root` | 指定本地数据集 | 输入目录 | 省略时按标识查找 LeRobot 缓存，此处填转换或混合后的目录 |
| `--dataset.image_transforms.enable` | 配置训练图像增强 | 行为控制项 | 使用 `false` 时按原始 JPEG 解码结果训练 |
| `--policy.type` | 选择策略类型 | 输入值 | 新训练需选择策略，本例为 `act` |
| `--policy.device` | 选择训练设备 | 输入值 | 省略或所选设备不可用时自动选择，可指定 `cuda`、`cpu` 等可用设备 |
| `--policy.push_to_hub` | 控制是否上传模型 | 行为控制项 | 默认 `true`，本例用 `false` 仅保存到本地 |
| `--output_dir` | 保存训练产物与权重 | 输出目录 | 省略时在 `outputs/train/` 下按日期、时间和运行名生成目录 |
