# HandUMI（Jetson + Vive Tracker / libsurvive + RM75B）

## 目录

- [1 安装与连接设备](#sec-1)
  - [1.1 安装系统依赖](#sec-1-1)
  - [1.2 安装项目依赖并编译原生 libsurvive 模块](#sec-1-2)
  - [1.3 配置 Watchman USB 权限](#sec-1-3)
    - [1.3.1 永久授权](#sec-1-3-1)
    - [1.3.2 临时授权](#sec-1-3-2)
  - [1.4 确认相机和 Tracker](#sec-1-4)
- [2 标定](#sec-2)
  - [2.1 mcap 采集](#sec-2-1)
    - [2.1.1 检查相机设置](#sec-2-1-1)
    - [2.1.2 录制与保存](#sec-2-1-2)
    - [2.1.3 定时录制与基站诊断](#sec-2-1-3)
  - [2.2 Lighthouse 基站标定](#sec-2-2)
  - [2.3 准备 UMI 几何配置](#sec-2-3)
  - [2.4 标定 Tracker 与相机](#sec-2-4)
    - [2.4.1 导入外部标定结果](#sec-2-4-1)
  - [2.5 标定 Vive Tracker 到 TCP](#sec-2-5)
  - [2.6 标定桌面坐标系](#sec-2-6)
    - [2.6.1 AprilGrid](#sec-2-6-1)
    - [2.6.2 Vive 三点法](#sec-2-6-2)
  - [2.7 标定 RM75B 腕相机手眼外参](#sec-2-7)
  - [2.8 标定 RM75B 法兰到 TCP](#sec-2-8)
  - [2.9 标定 RM75B 基座到桌面](#sec-2-9)
    - [2.9.1 布置标签和会话](#sec-2-9-1)
    - [2.9.2 录制手持数据](#sec-2-9-2)
    - [2.9.3 填写求解配置](#sec-2-9-3)
    - [2.9.4 采集腕部求解姿态](#sec-2-9-4)
    - [2.9.5 求解基座位姿](#sec-2-9-5)
    - [2.9.6 独立验收](#sec-2-9-6)
    - [2.9.7 发布本机部署标定](#sec-2-9-7)
- [3 录制](#sec-3)
  - [3.1 实时预览](#sec-3-1)
  - [3.2 录制](#sec-3-2)
  - [3.3 续录](#sec-3-3)
  - [3.4 离线转换原始录制](#sec-3-4)
- [4 检查数据](#sec-4)
  - [4.1 检查录制质量](#sec-4-1)
  - [4.2 回放录制数据](#sec-4-2)
  - [4.3 汇总 QA](#sec-4-3)
- [5 导出训练和回放数据](#sec-5)
  - [5.1 导出 TCP 数据](#sec-5-1)
  - [5.2 对比 TCP 导出性能](#sec-5-2)
  - [5.3 转换为机器人关节数据](#sec-5-3)
- [6 仿真回放与测试](#sec-6)
  - [6.1 回放转换后的关节数据](#sec-6-1)
  - [6.2 运行 UMI 单元测试](#sec-6-2)
- [7 模型训练](#sec-7)
  - [7.1 TCP 扩散策略](#sec-7-1)
- [附录](#appendix)
  - [表格名录](#table-index)
  - [插图名录](#figure-index)

本指南从 Jetson（如 AGX Orin，Ubuntu ARM64）安装开始，涵盖 Vive UMI 标定、30 FPS 录制、数据检查、TCP 和 RM75B 关节数据转换、仿真回放与训练。准备 Python 3.12 或更新版、管理员权限、单台已配对的 Vive Tracker 3.0 与 Watchman 接收器、Lighthouse 基站、鱼眼 USB 相机和双 ArUco 夹爪。Vive 采集使用 libsurvive，关闭 SteamVR 即可，采集无需 ROS。RM75B 腕部与基座标定另用 ROS 2 Humble。

除注明外，从 HandUMI 仓库根目录运行命令。新终端须按[第 1.2 节](#sec-1-2)激活 `.venv`，或使用 `uv run handumi`。Vive 设备映射为逻辑右侧。

<a id="sec-1"></a>

## 1 安装与连接设备

<a id="sec-1-1"></a>

### 1.1 安装系统依赖

先安装 `uv` 并加入 `PATH`。[uv 官方文档](https://docs.astral.sh/uv/)

```bash
# 刷新系统软件包索引
sudo apt-get update
```

<a id="table-1"></a>

表 1 apt-get update 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 无 | 从已配置软件源刷新本地包索引 | 不适用 | 不适用 |

```bash
# 安装编译、USB 授权和相机枚举工具
sudo apt-get install \
  -y \
  build-essential \
  cmake \
  libeigen3-dev \
  libusb-1.0-0-dev \
  zlib1g-dev \
  usbutils \
  acl \
  v4l-utils
```

`v4l-utils` 提供下文使用的 `v4l2-ctl`。只有需要用 `ffplay` 核对相机时才需安装系统 `ffmpeg`。

<a id="table-2"></a>

表 2 apt-get install 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-y` | 自动确认安装提示 | 行为控制项 | 不传入时交互确认 |
| 软件包列表（位置参数） | 待安装的系统构建库与 USB 工具 | 输入值 | 必填，无默认值 |

<a id="sec-1-2"></a>

### 1.2 安装项目依赖并编译原生 libsurvive 模块

```bash
# 安装 Vive 和仿真依赖并编译原生模块
bash install.sh \
  --device vive \
  --sim
```

从同级 `../libsurvive` 复用源码，否则克隆到 `external_dependencies/libsurvive`。确认生成 `.venv`、`libsurvive.so`、`driver_vive.so` 与 `libhandumi_survive.so`。首次安装会从模板创建 `configs/rig.yaml`。仅采集可省略 `--sim`。旧 rig 若配置了其他设备，后续显式传 `--device vive`。[安装脚本](install.sh) · [rig 模板](configs/rig.example.yaml)

<a id="table-3"></a>

表 3 安装脚本参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--device` | 选择追踪设备并配置对应原生组件 | 输入值 | 默认：`vive`；支持：`vive`、`meta`、`pico` |
| `--sim` | 同步安装仿真回放与运动学规划依赖 | 行为控制项 | 默认关闭；传入即开启 |
| `--cuda` | 启用 CUDA 相关仿真/推理加速依赖安装 | 行为控制项 | 默认关闭；传入即开启 |
| `--skip-xrt` | 跳过 Pico XRoboToolkit 安装 | 行为控制项 | Vive 和 Meta 自动跳过，Pico 默认安装 |
| `--robot` | 指定特定机器人额外依赖配置 | 输入值 | 默认：未设置；支持：`piper`、`openarmv1` |

```bash
# 在当前 Bash 终端激活环境
source \
  .venv/bin/activate
```

<a id="table-4"></a>

表 4 source 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 脚本路径（位置参数） | 激活`.venv` 环境变量脚本 | 输入文件 | 必填，无默认值 |

<a id="sec-1-3"></a>

### 1.3 配置 Watchman USB 权限

插入原装 Watchman（`28de:2101`）。优先安装 udev 规则。

<a id="sec-1-3-1"></a>

#### 1.3.1 永久授权

```bash
# 安装 Watchman udev 规则
sudo cp \
  external_dependencies/libsurvive/useful_files/81-vive.rules \
  /etc/udev/rules.d/
```

<a id="table-5"></a>

表 5 cp 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-n` / `--no-clobber` | 跳过已存在的目标文件 | 行为控制项 | 默认允许覆盖 |
| 源路径 | 要复制的文件 | 输入文件 | 必填 |
| 目标路径 | 文件名或接收目录 | 输出文件或目录 | 必填，目标已存在时可能覆盖 |

```bash
# 重新加载 udev 规则
sudo udevadm control \
  --reload-rules
```

<a id="table-6"></a>

表 6 udevadm control 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--reload-rules` | 通知 udevd 重新读取规则文件 | 行为控制项 | 必填，无默认值 |

```bash
# 触发 udev 设备事件
sudo udevadm trigger
```

重新插拔 Watchman。

<a id="table-7"></a>

表 7 udevadm trigger 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 无 | 触发内核设备 udev 事件重放 | 不适用 | 不适用 |

<a id="sec-1-3-2"></a>

#### 1.3.2 临时授权

遇到 `LIBUSB_ERROR_ACCESS` 时，可为当前接收器节点临时授权。

```bash
# 查询 Watchman 的 Bus 和 Device 编号
lsusb \
  -d 28de:2101
```

<a id="table-8"></a>

表 8 lsusb 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-d` | 按`VID:PID` 过滤显示的 USB 设备 | 输入值 | 必填，无默认值；Watchman 固定为`28de:2101` |

将 `<BUS>` 和 `<DEV>` 替换为输出中的三位编号，例如 `001` 和 `004`。

```bash
# 用 id -un 取得当前用户名并授予该设备节点读写权限
sudo setfacl \
  -m "u:$(id -un):rw" \
  '/dev/bus/usb/<BUS>/<DEV>'
```

重新插拔后须用新的节点号授权。

<a id="table-9"></a>

表 9 USB 授权参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-m` | 修改目标路径的 ACL 访问控制条目 | 输入值 | 必填，无默认值；格式`"u:<用户名>:rw"` |
| 设备路径（位置参数） | Watchman 对应的 USB 设备节点 | 输入兼输出（权限变更） | 必填，无默认值 |
| `-un`（`id`） | 输出当前有效用户的名称 | 标准输出 | 省略时输出 UID、GID 等标识信息 |

<a id="sec-1-4"></a>

### 1.4 确认相机和 Tracker

开启已配对的 Tracker 和 Lighthouse，每次只接入一个 Tracker。相机优先直连主机或接独立供电 Hub。

```bash
# 列出相机节点及稳定链接
ls \
  -l \
  /dev/video* \
  /dev/v4l/by-path/* \
  /dev/v4l/by-id/*
```

<a id="table-10"></a>

表 10 ls 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-l` | 以长格式显示设备和链接目标 | 行为控制项 | 默认使用短格式 |
| 路径 | 要列出的设备节点或链接 | 输入文件或目录 | 省略时列出当前目录，支持 Bash 通配符 |

```bash
# 按设备列出相机节点
v4l2-ctl \
  --list-devices
```

记录相机的 `...-video-index0` 稳定链接，将其写入 `configs/rig.yaml` 的 `cameras.right_wrist.index_or_path`，并在准备 [UMI 几何配置](#sec-2-3)时将同一路径填入 `camera_device`。无稳定链接时可填设备编号，如 `0` 对应 `/dev/video0`。[rig 模板](configs/rig.example.yaml)

<a id="table-11"></a>

表 11 v4l2-ctl 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--list-devices` | 列出设备和节点 | 行为控制项 | 默认不列出 |
| `-d` / `--device` | 选择要查询的相机 | 输入值 | 默认 `/dev/video0`，支持设备路径或编号 |
| `-L` / `--list-ctrls-menus` | 查看控件、范围、步长和菜单 | 行为控制项 | 默认不列出 |

<a id="table-12"></a>

表 12 相机与原生库配置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `cameras.right_wrist.index_or_path` | 选择 MCAP 采集相机设备 | 输入值 | 模板值为设备编号，支持非负整数或设备路径 |
| `HANDUMI_SURVIVE_LIB`（环境变量） | 覆盖 HandUMI 原生库路径 | 输入文件 | 未设置时按默认路径查找 |

<a id="sec-2"></a>

## 2 标定

首次使用时，先按[第 2.1 节](#sec-2-1)检查相机设置，再按[第 2.2 节](#sec-2-2)标定基站。只需 Vive 桌面坐标时，随后可直接做[三点标定](#sec-2-6-2)。完整 UMI 标定依次完成几何配置、相机外参与时间偏移、TCP 和桌面坐标系。部署 RM75B 时再完成机器人标定。

<a id="sec-2-1"></a>

### 2.1 mcap 采集

`handumi mcap` 同时采集一台相机的 MJPEG 图像、Vive Tracker 位姿和 Lighthouse 诊断数据，无需 UMI 标定文件或 ROS 环境。**首次标定基站只需待机，无需录包。** [采集实现](src/handumi/scripts/record_mcap.py) · [录包格式](src/handumi/utils/ros2_mcap.py)

<a id="sec-2-1-1"></a>

#### 2.1.1 检查相机设置

按[第 1.4 节](#sec-1-4)接入设备。将示例中的 `/dev/video0` 换成实际相机节点。

```bash
# 查询相机支持的手动控件、取值范围和步长
v4l2-ctl \
  -d /dev/video0 \
  --list-ctrls-menus
```

按查询结果编辑 `configs/rig.yaml` 中所选相机的配置，模板使用 `cameras.right_wrist`。开流前程序关闭对应自动控制，写入并回读手动值。若没有独立的自动增益开关，程序直接设置增益。写入失败或回读不符时启动中止。省略的项保持设备当前设置，退出后不会恢复原值。[rig 模板](configs/rig.example.yaml) · [控件校验](src/handumi/cameras/v4l2.py)

<a id="table-13"></a>

表 13 MCAP 相机手动设置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `exposure_us` | 曝光时间（μs） | 输入值 | 可省略，模板为 `5000`。须为 100 的正整数倍且不超过一帧周期 |
| `white_balance_k` | 白平衡色温（K） | 输入值 | 可省略，模板为 `4500`。按设备范围填写正整数 |
| `gain` | 固定增益 | 输入值 | 模板未启用。仅当设备列出该控件时填写范围内的非负整数 |

<a id="sec-2-1-2"></a>

#### 2.1.2 录制与保存

需要有效位姿时，先完成[基站标定](#sec-2-2)。下例使用 Vive 世界坐标系。若需桌面坐标，按[第 2.9.2 节](#sec-2-9-2)指定 `desk.frame`。**`--overwrite` 会删除同名录包子目录中的数据**。

```bash
# 在 Vive 世界系预览并手动录制一段标定数据
handumi mcap \
  --no-survive-frame \
  -o outputs/umi_tracker_camera_calib_data
```

`-o` 指定输出根目录。默认按本机时间创建录包子目录，例如 `outputs/umi_tracker_camera_calib_data/mcap_handumi_2026-12-22-09-34_00/`。下文的标定示例使用 `-n trial_01` 指定子目录名。

1. 在启动命令的终端等待 `[STANDBY]` 显示相机就绪、Tracker 追踪中。在 Rerun 检查亮度、颜色和运动模糊。待机期间不写录包，按 `q` 或 `Ctrl+C` 可直接退出。
2. 在终端按空格或回车开始录制。确认 `[REC …]` 下图像和位姿计数持续增加，Tracker 显示 `OK`。若用于[标定 Tracker 与相机](#sec-2-4)，按外部标定项目的要求移动 UMI。
3. 再按空格、回车、`q` 或 `Ctrl+C` 停止并保存。核对终端中的时长、图像和位姿消息数、取戳点及诊断统计。录包子目录中应有 `<子目录名>_0.mcap` 和 `metadata.yaml`。

<a id="table-14"></a>

表 14 MCAP 录制参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-o` / `--output` | 指定录包输出根目录 | 输出目录 | 默认 `./outputs` |
| `-name` / `-n` / `--name` | 指定录包子目录名和 MCAP 文件名前缀 | 输入值 | 默认 `mcap_handumi_年-月-日-时-分_秒` |
| `--overwrite` | 录包子目录已存在且非空时覆盖重建 | 行为控制项 | 默认关闭（目录非空时报错退出） |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--camera` | 选用`rig.yaml` 中的相机条目名 | 输入值 | 默认取 `recording.cameras[0]`，未指定时取首个相机条目 |
| `--camera-device` | 覆盖相机设备编号或节点路径 | 输入值 | 默认：读取`rig.yaml`（如 `0`、`/dev/video0`） |
| `--fourcc` | 覆盖相机像素格式（仅支持 V4L2 `MJPG`） | 输入值 | 默认：读取 `rig.yaml`（回退 `MJPG`） |
| `--width` | 相机宽度（px） | 输入值 | 读取 rig，回退 `1920`，支持正整数 |
| `--height` | 相机高度（px） | 输入值 | 读取 rig，回退 `1080`，支持正整数 |
| `--fps` | 采集帧率（Hz） | 输入值 | 读取 rig，回退 `30`，支持正整数 |
| `--jpeg-quality` | 仅在需要重新编码时设置 JPEG 质量，原始 MJPEG 直接写入 | 输入值 | 默认：`95`；支持：`1`–`100` 整数 |
| `--tracker-serial` | 指定 Vive Tracker 序列号 | 输入值 | 默认：自动绑定唯一接入设备 |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入兼输出文件 | 默认：读取`rig.yaml` 或 `configs/calibration/lighthouse_config.json` |
| `--survive-frame` | 指定桌面坐标变换 | 输入文件 | 自动探测 `desk.frame`，与 `--no-survive-frame` 互斥 |
| `--no-survive-frame` | 使用 Vive 世界坐标，不加载桌面变换 | 行为控制项 | 默认关闭 |
| `--no-lighthouse-diagnostics` | 关闭 Lighthouse 原始光扫、传感器可见性和定位角残差录制 | 行为控制项 | 默认录制到 `/tracker/lighthouse` |
| `--image-topic` | 压缩图像话题 | 输出标识 | 默认 `/camera/image_raw/compressed` |
| `--image-frame-id` | 图像消息坐标系名 | 输出标识 | 默认 `camera` |
| `--pose-topic` | Tracker 位姿话题 | 输出标识 | 默认 `/tracker/pose` |
| `--pose-frame-id` | 位姿消息坐标系名 | 输出标识 | 加载桌面变换时默认 `table`，否则 `vive_world` |
| `--duration` | 开始录制后自动停止时长（s） | 输入值 | 默认：不限时（手动按键停止）；支持：正数 |
| `--no-preview` | 关闭 Rerun 实时预览窗口 | 行为控制项 | 默认开启预览，视频最高 15 FPS，等比例缩小至宽度不超过 640 像素。MCAP 保留相机原始帧率和分辨率 |
| `--auto-start` | 跳过`[STANDBY]` 待机等待立即开录 | 行为控制项 | 默认等待按键（非 TTY 自动跳过） |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-2-1-3"></a>

#### 2.1.3 定时录制与基站诊断

已有工作站更新原生代码后，先重编包装库。首次安装或构建目录不存在时按[第 1.2 节](#sec-1-2)安装。[构建脚本](install.sh)

```bash
# 重编 HandUMI 的 libsurvive 包装库
cmake --build \
  external_dependencies/libsurvive/build/handumi_survive \
  --parallel
```

<a id="table-15"></a>

表 15 原生包装库构建参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--build` | 构建已配置的工程 | 输入目录 | 必填，指向包装库构建目录 |
| `--parallel` / `-j` | 并行构建 | 行为控制项 | 可指定正整数任务数，未指定数量时使用构建工具默认值 |

非交互终端会自动开录。无人值守时用 `--duration` 限制录制时间，计时从开始录制算起。

```bash
# 不打开预览，立即录制 30 秒世界系数据
handumi mcap \
  -n vive_diagnostics \
  --no-survive-frame \
  --auto-start \
  --duration 30 \
  --no-preview
```

默认话题 `/tracker/lighthouse` 使用 ROS 2 `std_msgs/msg/String` 封装 JSON。[诊断数据定义](src/handumi/tracking/lighthouse.py) 中的 `stations` 按硬件通道分组。每条消息覆盖约 50 ms。录制结束时终端显示原始命中数、有效角残差数和溢出丢弃数。光扫增加文件体积，需要只录图像和位姿时加 `--no-lighthouse-diagnostics`。旧版双话题 MCAP 仍可用于标定，无法从已保存的位姿补回光扫。

<a id="table-16"></a>

表 16 Lighthouse 诊断字段

| **字段** | **用途** |
| --- | --- |
| `start_ns`、`end_ns`、`snapshot_ns`、`frame_id` | 窗口首尾和基站快照的 Unix 纳秒时间，MCAP 消息时间取窗口末尾。首尾窗口按录制边界裁剪，快照时间保留实际读取值。坐标系与 Tracker 位姿相同 |
| `timebase_hz`、`sensor_count`、`dropped_events` | 设备计数频率、传感器总数、原生窗口溢出丢弃数。首次光扫前设备信息可能为 0。丢弃数非零时该窗口统计不完整 |
| 每站的 `id`、`channel`、`index`、`pose`、`ootx_set`、`disabled` | 基站硬件 ID、硬件通道、运行时索引、基站位姿（米和 xyzw 四元数）、光学校正参数状态和禁用状态。未定位时位姿为 `null`。跨录包优先用已知的非零 ID 对齐 |
| `sweeps`、`syncs` | 逐次光扫与同步脉冲。每条含主机回调时间 `stamp_ns`、可回绕的 32 位设备计数 `ticks`、传感器编号 `sensor` 和基站代际 `generation`。二代保留半周期位及同步标志，一代保留分站后的 `acode`、扫内计数和脉宽 |
| `visible_sensors`、`visible_count` | 窗口内原始光扫命中的传感器去重列表及数量，含未成功解码的命中。同步脉冲和仅有解码角的记录（`raw=false`）不计入。已知基站无命中时列表为空 |
| 光扫的 `plane`、`angle_rad`、`predicted_rad`、`residual_rad`、`pose_delta_ticks` | 扫描平面、实测角、预测角、实测减预测并折回 ±π 的角残差、光扫减最近位姿的设备计数差。角度单位为弧度，缺失项为 `null` |
| `residual_count`、`residual_rms_rad` | 每站有效角残差数量和均方根。没有有效残差时 RMS 为 `null` |

预测角使用本次光扫融合前最近一次 IMU 世界位姿、传感器安装位置、基站位姿和 libsurvive 对应代际的光学模型。设备时间差绝对值超过 20 ms、主机位姿超过 50 ms 未更新或缺少定位时保留光扫，跳过预测。角残差用于检查光扫与融合位姿的一致性，不能直接换算成 Tracker 绝对定位精度。排查时先看停稳片段，核对 `dropped_events` 和 `pose_delta_ticks`，再比较各站可见性和角残差是否随朝向、位置变化。

```bash
# 每秒抽查约一个基站诊断窗口
uv run python \
  - <<'PY'
import json
from pathlib import Path
from mcap.reader import make_reader

with next(Path("outputs/vive_diagnostics").glob("*.mcap")).open("rb") as stream:
    messages = make_reader(stream).iter_messages(topics=["/tracker/lighthouse"])
    for i, (_, _, msg) in enumerate(messages):
        if i % 20:
            continue
        # 本项目写入的 ROS 2 String 含 4 字节 CDR 头、4 字节长度和末尾 NUL。
        window = json.loads(msg.data[8:-1])
        for station in window["stations"]:
            rms = station["residual_rms_rad"]
            print(window["end_ns"], station["id"], station["channel"],
                  station["visible_count"], station["residual_count"],
                  None if rms is None else round(rms * 1000, 3))
PY
```

<a id="table-17"></a>

表 17 诊断抽查脚本参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-` | 从标准输入读取 Python 代码 | 标准输入 | 示例用 `<<'PY'` 传入脚本 |
| `outputs/vive_diagnostics` | 查找首个 MCAP 文件 | 输入目录 | 脚本内指定，按实际录包路径修改 |
| `print` | 输出时间、基站 ID、通道、可见数、残差数及 RMS（mrad） | 标准输出 | 无有效残差时 RMS 为 `None` |

<a id="sec-2-2"></a>

### 2.2 Lighthouse 基站标定

首次安装、移动或增减基站、配置丢失或定位异常时，均按以下步骤标定。是否已有 UMI 几何配置不影响操作。

1. 重标定前，备份并移走旧的 `lighthouse_config.json`、`desk.frame` 和 `session.yaml`，避免沿用旧场景。若在 rig 中指定了路径，按实际路径操作。
2. 接好相机，将 Tracker 静置在所有基站的共同视野内。**在交互终端运行，不加 `--auto-start`，也不要按空格或回车。**

```bash
# 忽略桌面变换，在 Vive 世界系待机求解基站
handumi mcap \
  --no-survive-frame \
  --no-preview
```

进入 `[STANDBY]` 后保持静止 10–15 秒。确认 Tracker 显示“追踪中”，并检查基站配置已写入 `configs/calibration/lighthouse_config.json` 或指定路径。按 `q` 或 `Ctrl+C` 退出待机。

```bash
# 在 Rerun 中检查世界系追踪方向
handumi mcap \
  --no-survive-frame
```

抬高 Tracker，确认其沿世界系 `+Z` 方向移动，放稳后位姿稳定，再按 `q` 退出。若未生成配置或追踪不稳定，检查基站视野和 [Watchman 权限](#sec-1-3)后重试。[追踪实现](src/handumi/tracking/vive.py) · [预览实现](src/handumi/scripts/_mcap_preview.py)

更新基站后，使用三点法时须[重新采集三点](#sec-2-6-2)。使用 AprilGrid 时，将备份的 `session.yaml` 放回原路径并[重新验收](#sec-2-6-1)，失败则重新标定。

<a id="sec-2-3"></a>

### 2.3 准备 UMI 几何配置

首次创建以下文件。已有标定时直接编辑现有文件，避免覆盖实测数据。

```bash
# 创建本机标定目录
mkdir \
  -p \
  configs/calibration/umi/local
```

<a id="table-18"></a>

表 18 mkdir 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-p` / `--parents` | 创建缺少的父目录 | 行为控制项 | 默认关闭，父目录不存在或目标已存在时报错 |
| 目录路径 | 要创建的目录 | 输出目录 | 必填 |

```bash
# 从模板创建 UMI 标定文件
cp \
  configs/calibration/umi/example.yaml \
  configs/calibration/umi/local/calibration.yaml
```

复制命令的参数见[表 5 cp 参数](#table-5)。编辑本机标定文件中的硬件和几何参数，填入实测的夹爪最小和最大距离。[UMI 配置说明](configs/calibration/umi/README.md)

<a id="table-19"></a>

表 19 UMI 标定配置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `schema` | 标定配置格式版本号 | 输入值 | 必填，固定字符串`"umi_calibration_v1"` |
| `camera_device` | USB 相机视频设备 ID 或稳定设备路径 | 输入值 | 必填，非负整数（如`0` 对应 `/dev/video0`）或非空路径字符串（推荐 `/dev/v4l/by-path/...` 或 `/dev/v4l/by-id/...`） |
| `resolution` | 相机采集宽高`[width, height]`（px） | 输入值 | 必填，2 个正整数列表 |
| `fps` | 相机采集帧率（Hz） | 输入值 | 默认：`30`；支持：正数 |
| `fourcc` | V4L2 四字符像素编码格式 | 输入值 | 默认：`"MJPG"`；支持：4 字符编码串 |
| `intrinsics` | 鱼眼相机内参`[fx, fy, cx, cy]`（px） | 输入值 | 必填，4 元列表且`fx, fy > 0` |
| `distortion` | `equidistant` 鱼眼 4 畸变系数 `[k1, k2, k3, k4]` | 输入值 | 必填，4 元浮点数列表 |
| `tracker_camera` | 相机系到 Tracker 系 4×4 米制变换矩阵$T_{\text{tracker}}^{\text{cam}}$ | 输入值 | 必填，4×4 合法 SE(3) 矩阵 |
| `tracker_tcp` | 示教 TCP 系到 Tracker 系 4×4 米制变换矩阵$T_{\text{tracker}}^{\text{tcp}}$ | 输入值 | 必填，4×4 合法 SE(3) 矩阵 |
| `gripper.min_marker_dist_mm` | 夹爪全闭时双标记中心 3D 距离（mm） | 输入值 | 必填，非负数且`< max_marker_dist_mm` |
| `gripper.max_marker_dist_mm` | 夹爪全开时双标记中心 3D 距离（mm） | 输入值 | 必填，大于`min_marker_dist_mm` |
| `gripper.marker_size_mm` | ArUco 黑色外框边长（mm） | 输入值 | 必填，正浮点数 |
| `gripper.dictionary_name` | OpenCV ArUco 字典名称 | 输入值 | 必填，如`"DICT_4X4_50"` |
| `gripper.left_finger_tag_id` | 左指 ArUco 标记 ID | 输入值 | 必填，整数且与右指不同 |
| `gripper.right_finger_tag_id` | 右指 ArUco 标记 ID | 输入值 | 必填，整数且与左指不同 |
| `gripper.crop_reference` | 可选像素裁剪框`{left_x, top_y, right_x, bottom_y}` | 输入值 | 默认：未设置（使用全图）；设置时运行时四周外扩 50 px |
| `time` | 时间偏移标定结果 | 输出字段 | 初始填 `null`，[导入含时间偏移的外部标定结果](#sec-2-4-1)后写入 |

已有外部鱼眼标定时，用导入命令填充 `intrinsics`、`distortion` 和 `resolution`。输入包含 `cam0.intrinsics`、`cam0.distortion_coeffs`、`cam0.resolution`，畸变模型为 `fisheye` 或 `equidistant`。

```bash
# 导入鱼眼相机标定
handumi calibrate import \
  --input configs/calibration/umi/local/calib.yaml
```

导入会保留已有时间偏移。相机安装或采集模式改变后，应重新检查几何和时间标定。[导入实现](src/handumi/scripts/calibrate_import.py)

<a id="table-20"></a>

表 20 相机内参导入参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `source`（位置参数） | 外部鱼眼标定（YAML 或 JSON） | 输入文件 | 默认：`configs/calibration/umi/local/calib.yaml`，与 `--input` 互斥 |
| `--input` | 指定同一外部鱼眼标定 | 输入文件 | 默认：`configs/calibration/umi/local/calib.yaml`，与 `source` 互斥 |
| `--camera-key` | 指定标定文件中的相机节点键名 | 输入值 | 默认：优先读取`cam0`，无 `cam0` 时兼容顶层扁平结构 |
| `--calibration` | 指定待填充的 UMI 标定配置文件路径 | 输入兼输出 | 默认：读取`rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-2-4"></a>

### 2.4 标定 Tracker 与相机

先完成[基站标定](#sec-2-2)和[相机内参配置](#sec-2-3)，再按[第 2.1.2 节](#sec-2-1-2)在 Vive 世界系下录制相机图像和 Tracker 位姿。

```bash
handumi mcap --no-survive-frame \
  -o outputs/umi_tracker_camera_calib_data -n trial_01
```

按 [fr5-zedx-handeye-calibration](https://github.com/karmueo/fr5-zedx-handeye-calibration.git) 的采集要求移动 UMI。录制完成后，使用该项目对 `outputs/umi_tracker_camera_calib_data/trial_01/trial_01_0.mcap` 进行标定，求得 Tracker 与相机之间的空间外参和时间偏移，再将结果导入 HandUMI。

<a id="sec-2-4-1"></a>

#### 2.4.1 导入外部标定结果

`import-tracker-camera` 支持两类文件。

- 静态标定结果带有 `schema: umi_tracker_camera_static_v1` 和 `passed: true`，仅包含空间标定结果。导入会清空旧时差，请勿附加 `--no-invert` 或 `--timestamp-source`。
- 已有的联合标定结果或其他外部文件须符合[表 28](#table-28)，导入时一并更新外参和时差。默认将 Tracker 到相机的矩阵求逆，转为项目使用的相机到 Tracker 矩阵。若外部文件已采用项目方向，加 `--no-invert`。时间偏移以秒计，遵循 `t_tracker = t_cam + time`。

<a id="table-28"></a>

表 28 含时间偏移的外部 Tracker 到相机标定文件

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `tracker_camera` | Tracker 到相机光学系变换 | 输入矩阵 | 必填，米制 4×4 SE(3)。若使用逆方向，导入时加 `--no-invert` |
| `time` | 相机时间加此值为 Tracker 时间 | 输入值（秒） | 必填，有限数值 |
| `timestamp_source` | 对应录包的驱动取戳点 | 输入值 | `eof` 或 `soe`，也可通过命令行传入 |

```bash
# 导入含 V4L2 时间偏移的外部标定文件
handumi calibrate umi import-tracker-camera \
  --input outputs/external/tracker_camera.yaml \
  --timestamp-source soe
```

导入含时差文件时，在输入 YAML 或用 `--timestamp-source` 填写录包实际的 V4L2 取戳点 `eof` 或 `soe`。录制结束会显示该值，MCAP 图像话题也保存该值。导入会更新 `calibration.yaml` 的 `tracker_camera` 和 `time`，覆盖已有时间偏移。外参改变后重做[第 2.5 节](#sec-2-5)。[参数定义](src/handumi/scripts/calibrate_umi.py)

<a id="table-24"></a>

表 24 Tracker 外参导入参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--input` | 指定静态外参或含时差的外部标定 YAML 文件路径 | 输入文件 | 默认：`configs/calibration/umi/local/tracker_camera.yaml` |
| `--no-invert` | 若外部`tracker_camera.yaml` 已是 $T_{\text{tracker}}^{\text{cam}}$，跳过默认的矩阵求逆 | 行为控制项 | 默认关闭（自动将$T_{\text{cam}}^{\text{tracker}}$ 求逆为 $T_{\text{tracker}}^{\text{cam}}$） |
| `--timestamp-source` | 声明外部时间偏移对应的 V4L2 驱动取戳点（`eof` 或 `soe`） | 行为控制项 | 仅导入含时差文件且 YAML 未声明时必填 |
| `--calibration` | 指定待写入的 UMI 标定配置文件路径 | 输入兼输出 | 默认：读取`rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="25-vivetracker到tcp标定"></a>

<a id="sec-2-5"></a>

### 2.5 标定 Vive Tracker 到 TCP

先完成相机内参与 Tracker 外参。保持夹爪两标签清晰可见，实时标定只需 USB 相机。默认 `DICT_4X4_50`、16 mm、左 48、右 47。更换夹爪时核对标签定义和 `T_u_tag_tcp`。[标签定义](configs/calibration/gripper_aruco.yaml) · [抓取中心几何](configs/calibration/T_u_tag_tcp.yaml)

```bash
# 实时求解 Vive Tracker 到 TCP 的外参
handumi calibrate umi vive-tcp \
  --output configs/calibration/umi/local/tracker_tcp.yaml \
  --apply-calibration
```

**导入新的 `tracker_camera` 后，请重新运行上述命令。** 导入相机外参不会自动更新 `tracker_tcp`。上述命令使用 `configs/calibration/umi/local/calibration.yaml` 中的 `tracker_camera` 求解 TCP 外参。标定成功后，`--apply-calibration` 会将新的 `tracker_tcp` 写回该文件，保留原有的 `tracker_camera` 和 `time`。省略该选项时，结果仅保存到 `--output` 指定的文件。

核对有效帧数、内点数、重投影 P95、平移与旋转 RMS，以及 Rerun 中 Tracker、相机、`u_tag` 和 TCP 的相对位姿。输出包含 `tracker_tcp`、中间变换及 `metrics`。保存后关闭窗口或按 `Ctrl+C` 退出。

<a id="table-29"></a>

表 29 Vive Tracker 到 TCP 标定参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--output` | 指定输出的 Vive Tracker 到 TCP 外参 YAML 文件路径 | 输出文件 | 默认：`configs/calibration/umi/local/tracker_tcp.yaml` |
| `--input` | 可选离线视频文件、`.mcap` 文件或 rosbag2 目录路径；省略时打开相机实时采集 | 输入文件/目录 | 默认：未设置（实时采集相机画面） |
| `--u-tag-tcp` | 指定双 tag 坐标系`u_tag` 到 TCP 的外参 YAML 文件路径 | 输入文件 | 默认：`configs/calibration/T_u_tag_tcp.yaml` |
| `--aruco-config` | 指定夹爪双 ArUco 标签定义 YAML 文件路径（字典、标签尺寸与左右指 ID） | 输入文件 | 默认：`configs/calibration/gripper_aruco.yaml` |
| `--tracker-camera` | 可选外部`tracker_camera.yaml` 路径（默认按 $T_{\text{cam}}^{\text{tracker}}$ 自动求逆转换为 $T_{\text{tracker}}^{\text{cam}}$）；省略时使用 `calibration.yaml` 中的 `tracker_camera` | 输入文件 | 默认：未设置（读取`calibration.yaml`） |
| `--no-invert` | 配合`--tracker-camera` 使用：若外部文件已是 $T_{\text{tracker}}^{\text{cam}}$，跳过默认求逆 | 行为控制项 | 默认关闭 |
| `--calibration` | 指定读取相机内参/ArUco 参数（及`--apply-calibration` 写回目标）的 UMI 标定文件 | 输入（加开关时兼输出） | 默认：读取`rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--duration` | 实时相机采集持续时长（s，仅未传`--input` 时生效） | 输入值 | 默认：`5`；支持：正有限浮点数 |
| `--min-frames` | 求解所需的最少有效内点双 tag 观测帧数 | 输入值 | 默认：`10`；支持：正整数 |
| `--max-frames` | 有效观测帧数上限（达到后提前结束采集或离线遍历） | 输入值 | 默认：不限；支持：`>= --min-frames` 的正整数 |
| `--frame-stride` | 离线视频或 MCAP 输入的抽帧步长 | 输入值 | 默认：`1`（逐帧处理）；支持：正整数 |
| `--image-topic` | 离线 MCAP 输入读取的压缩图像 topic 名称 | 输入标识 | 默认：`/camera/image_raw/compressed` |
| `--no-preview` | 实时采集时关闭 Rerun 双标签与`u_tag` 坐标轴预览窗口 | 行为控制项 | 默认开启预览 |
| `--apply-calibration` | 将求解得到的 `tracker_tcp` 同步写回 `calibration.yaml` | 行为控制项 | 默认关闭（仅写 `--output`） |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

已有原始视频或 MCAP 时可离线求解。若用不同的 `--tracker-camera` 并同步回写，旧时间偏移会被清空，需要重新导入。

```bash
# 离线求解并同步写回 calibration.yaml
handumi calibrate umi vive-tcp \
  --input outputs/calib-mcap \
  --output configs/calibration/umi/local/tracker_tcp.yaml \
  --apply-calibration
```

参数见[表 29 Vive Tracker 到 TCP 标定参数](#table-29)。

<a id="23-桌面坐标系标定"></a>

<a id="sec-2-6"></a>

### 2.6 标定桌面坐标系

桌面系 `+X` 向右、`+Y` 朝桌内、`+Z` 向上。选一种方法。默认目录应只有 `desk.frame` 或 `session.yaml` 其中一份。两份都存在时，录制须用 `--survive-frame` 或 `--session-calibration` 明确选择。

<a id="sec-2-6-1"></a>

#### 2.6.1 AprilGrid

完成 UMI 几何、外参与时间标定。固定 6×6 `tag36h11` 板，标签边长 55 mm，间距与边长之比为 0.3。靠操作者一行从左到右为 0–5，远端一行为 30–35。原点是标签区域中心到桌面的投影。将 `0.0082` 换成标签印刷面距桌面的实测高度（米），直接贴桌面填 `0`。

```bash
# 采集停稳观测并求解桌面会话
handumi calibrate umi table \
  --board-height-m 0.0082
```

预热 5 秒后采集 15 个视角，每个停稳收满 15 帧。新视角相对已采视角需平移至少 5 cm 或旋转至少 10°。采集要求每帧至少 6 个标签，稳定容差为 5 mm 和 1.5°，重投影中位数不超过 1 px、P95 不超过 2 px。观察 `Completed views: N/15`。通过求解后写入 `session.yaml`，失败保留旧文件。诊断保存在 `configs/calibration/umi/local/table-diagnostics/`。

<a id="table-30"></a>

表 30 AprilGrid 桌面求解参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--board-height-m` | 标签印刷平面高出真实桌面的垂直高度（m） | 输入值 | `table` 必填（无默认）；非负有限浮点数（如 `0`、`0.0082`） |
| `--duration` | 共用的采集时长选项 | 输入值（秒） | `table` 忽略，按视角采满结束 |
| `--calibration` | 指定 UMI 几何与时间标定文件路径 | 输入文件 | 默认：`rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--session-calibration` | 指定输出桌面会话文件路径 | 输出文件 | 默认：`rig.yaml` 的 `umi.session_calibration` 或 `configs/calibration/umi/local/session.yaml` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：`configs/calibration/lighthouse_config.json` |
| `--capture-output` | 额外导出桌面观测 JSON 路径 | 输出文件 | 默认：未设置（仅保留于诊断目录） |
| `--no-preview` | 关闭采集期间 Rerun 实时预览窗口 | 行为控制项 | 默认开启预览 |
| `--stationary` | 兼容旧版停稳参数标志 | 行为控制项 | `table` 默认已启用停稳采集，无需传入；且忽略 `--duration` |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

保持标定板原位，独立采集至少四个不同视角。验收成功后方可录制。中断或失败后须重新通过验证。

```bash
# 独立验收已保存的桌面会话
handumi calibrate umi verify-table \
  --stationary \
  --duration 60
```

每个视角停稳收满 15 帧。求解和验收阈值为平移 RMS ≤ 8 mm、旋转 RMS ≤ 1°、原图重投影中位数 ≤ 3 px、P95 ≤ 10 px。基站变化后将板放回原位验证，失败则重新求解、验收并更换录制目录。

<a id="table-31"></a>

表 31 AprilGrid 桌面验收参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--duration` | 验证阶段采集持续时长（s） | 输入值 | 默认：`30`；支持：正浮点数（示例为 `60`） |
| `--stationary` | 启用每视角 15 帧的停稳采集约束 | 行为控制项 | `verify-table` 默认关闭（连续采集） |
| `--calibration` | 指定 UMI 标定文件路径 | 输入文件 | 同`table` |
| `--session-calibration` | 指定待验证的桌面会话文件路径 | 输入兼输出（更新验证状态） | 同`table` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：`configs/calibration/lighthouse_config.json` |
| `--capture-output` | 额外导出验证观测 JSON 路径 | 输出文件 | 默认：未设置 |
| `--no-preview` | 关闭 Rerun 实时预览窗口 | 行为控制项 | 默认开启预览 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-2-6-2"></a>

#### 2.6.2 Vive 三点法

完成基站标定即可开始，无需相机和标定板。贴出不共线的 `O`、`X`、`Y`。从左前方原点向右取 `X`、朝桌内取 `Y`，例如各 40 cm。量取 Tracker 底部在 UMI 放平时距桌面的高度。当前治具示例是 178 mm，换治具后更新 rig 或传 `--frame-height`。

<a id="figure-1"></a>

![桌面标定俯视图和侧视图。O 在左前侧，X 向右，Y 朝桌内，Z 向上。h 为 Tracker 离桌高度。](docs/images/desk_frame_calibration.svg)

**图 1 桌面三点和 Tracker 离桌高度**

<a id="table-32"></a>

表 32 三点法 rig 配置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `umi.vive_table_height_m` | UMI 放平时 Tracker 底部距桌面的垂直高度（m） | 输入值 | 本机配置：`0.178`；未配置时回退 `0`；支持：有限浮点数 |
| `umi.survive_frame` | 默认读取或保存的三点法`desk.frame` 路径 | 输入/输出文件 | 默认：未设置（使用`configs/calibration/umi/local/desk.frame`） |
| `umi.survive_configfile` | 默认 libsurvive 基站配置路径 | 输入文件 | 默认：未设置（使用`configs/calibration/lighthouse_config.json`） |

```bash
# 交互采集三点并保存 desk.frame
handumi calibrate umi vive-table
```

保持三次摆放朝向一致，将 Tracker 垂直投影依次对准 `O → X → Y`。每次放稳按回车，采集约 1 秒均值。输出一行 `x y z qw qx qy qz`。用裸 Tracker 或自定义治具时按[表 33](#table-33)覆盖高度和路径。

<a id="table-33"></a>

表 33 三点法标定参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--frame-height` | 覆盖采样时 Tracker 原点高出桌面的高度（m） | 输入值 | 默认：读取`rig.yaml`（`0.178`），未配置为 `0`；支持：浮点数 |
| `--output` | 指定生成的`desk.frame` 保存路径 | 输出文件 | 默认：读取`umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：`configs/calibration/lighthouse_config.json` |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

```bash
# 核对 desk.frame 中的三点坐标
handumi calibrate umi verify-vive-table
```

放回原标记。若两轴各 40 cm、离桌 178 mm，`x_m,y_m,z_m` 应接近 `(0,0,0.178)`、`(0.40,0,0.178)`、`(0,0.40,0.178)`。抬高时 `z_m` 增大。按 `Ctrl+C` 退出。桌子移动须重采三点。

<a id="table-34"></a>

表 34 三点法验证参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--survive-frame` | 指定待核对的`desk.frame` 文件路径 | 输入文件 | 默认：读取`umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--frame-height` | 仅用于终端提示参考放平高度`h`（m） | 输入值 | 默认：读取`rig.yaml`（`0.178`），未配置为 `0` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：`configs/calibration/lighthouse_config.json` |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-2-7"></a>

### 2.7 标定 RM75B 腕相机手眼外参

本机使用同级 `hand_eye_calibration_mcap` 与其 ROS 2 Humble 环境。按该工作区的构建说明准备驱动和 Python 环境，分别启动 RM75B 控制端和腕相机，保持两端运行。[构建和设备启动](../hand_eye_calibration_mcap/README.md#构建工作区)

采集前固定 AprilGrid，按实物板型和本机鱼眼内参选择配置，并在现场核验 `keepout.local.yaml` 的允许运动范围。另开已加载该工作区环境的终端，按固定板流程在看清标定板且机械臂静止时按 `r`，再按 `a` 采集。空格暂停，`q` 保存。[固定板采集与围栏验收](../hand_eye_calibration_mcap/README.md#采集固定板并求解)

在标定工作区中将示例路径换成本次会话。

```bash
# 用固定板会话求解腕相机手眼外参
ros2 run hand_eye_calibration_solver solve_hand_eye \
  --input 'dataset/hand_eye/session_<时间戳>'
```

默认在该会话的 `hand_eye_result/` 生成 `T_cam_end.yaml` 和 `hand_eye_result.yaml`。复算时用 `--output` 指定新目录。后续使用同一份腕相机内参与实测外参。文件中的 `cam0.T_cam_hand` 将 Link7 坐标变换到腕相机光学坐标，平移单位为米。[离线求解参数](../hand_eye_calibration_mcap/README.md#15-离线求解手眼标定mcap--外参)

<a id="table-35"></a>

表 35 手眼外参求解参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--input` | 固定板采集的会话或 bag | 输入目录 | 必填 |
| `--output` | 矫正数据与求解结果 | 输出目录 | 默认会话中的 `hand_eye_result/` |
| `--prior` | 用先验作对照 | 输入文件 | 未设置时不比较，支持外参 YAML |
| `--solve` | 导出并求解手眼外参 | 行为控制项 | 默认执行，与 `--no-solve` 互斥 |
| `--no-solve` | 仅导出矫正数据 | 行为控制项 | 默认执行求解 |
| `--balance` | 鱼眼矫正视场取舍 | 输入值 | 默认 `0.0`，浮点数 |
| `--fov-scale` | 缩放矫正视场 | 输入值 | 默认 `1.0`，浮点数 |
| `--drop-outside` | 丢弃矫正后标定板未完整入画的样本 | 行为控制项 | 默认保留并警告 |
| `--overwrite` | 递归删除现有目标目录后重建 | 行为控制项 | 默认关闭 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="27-机械臂末端法兰到-tcp-标定"></a>

<a id="sec-2-8"></a>

### 2.8 标定 RM75B 法兰到 TCP

首次使用时，从[腕相机标定模板](configs/calibration/robot_tcp/wrist.example.yaml)创建 `configs/calibration/robot_tcp/local/wrist.yaml`。将[第 2.7 节](#sec-2-7)的腕相机鱼眼内参和手眼外参路径分别填入 `end_camera_intrinsics`、`end_camera_hand_eye`。相对路径以 `wrist.yaml` 所在目录为准。已有本机配置时直接核对即可。

```bash
# 创建机器人 TCP 标定目录
mkdir \
  -p \
  configs/calibration/robot_tcp/local
# 复制腕相机模板，保留已有配置
cp \
  -n \
  configs/calibration/robot_tcp/wrist.example.yaml \
  configs/calibration/robot_tcp/local/wrist.yaml
```

实时采集读取 [USB 相机清单](ros2/README.md#31-填写现场配置)中的 `cameras.wrist`，宽高须与内参一致。标定输出由 `teleop.yaml` 的 `robot_tcp_calibration` 指定。

保持 Dex1-1 开度固定，两枚标签完整可见。默认 `DICT_4X4_50`、16 mm、左 43、右 44。实时采集前释放腕相机。[遥操配置](ros2/src/umi_teleop/config/teleop.yaml) · [标签定义](ros2/src/umi_teleop/config/end_gripper_aruco.yaml) · [抓取中心几何](ros2/src/umi_teleop/config/T_d_tag_tcp.yaml)

```bash
# 实时求解 Link7 到抓取中心的外参
uv run handumi calibrate robot-tcp
```

Rerun 的 `TCP (Final)` 为写入的位姿。核对抓取中心、轴向和终端的重投影 P95、位姿 RMS。默认输出 `ros2/src/umi_teleop/config/T_end_tcp.local.yaml`，其中 `T_end_tcp` 将 TCP 坐标变换到 Link7。失败时保留旧标定，成功后关闭窗口或按 `Ctrl+C` 退出。[ROS 2 遥操说明](ros2/README.md#13-标定与启动)

<a id="table-36"></a>

表 36 RM75B TCP 标定参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--teleop-config` | 指定标定输出路径及默认标签文件所在的遥操配置 | 输入 YAML 文件 | 默认 `ros2/src/umi_teleop/config/teleop.yaml` |
| `--wrist-calibration` | 指定内参、手眼外参路径配置 | 输入 YAML 文件 | 默认 `configs/calibration/robot_tcp/local/wrist.yaml` |
| `--cameras-config` | 指定实时采集使用的相机清单 | 输入 YAML 文件 | 优先使用本工作区安装的 `robot_control_bringup/config/usb_cameras.yaml`，未构建时使用驱动源码清单 |
| `--input` | 使用腕相机录制文件离线求解 | 输入文件或目录 | 省略时实时采集。支持 OpenCV 可读取的视频、`.mcap` 文件或直接包含 `.mcap` 文件的 rosbag2 目录 |
| `--image-topic` | 选择 MCAP 中的压缩图像话题 | 输入话题名 | 默认 `/usb_camera/wrist/image_raw/compressed`，旧版录包可指定 `/usb_camera/image_raw/compressed`，仅用于 MCAP 输入，消息类型为 `sensor_msgs/msg/CompressedImage` |
| `--duration` | 设置实时采集时长 | 输入值（秒） | 默认 `5.0`，支持有限正数 |
| `--min-frames` | 设置求解所需的最少双标签内点帧数 | 输入值（帧） | 默认 `10`，支持正整数 |
| `--no-preview` | 关闭实时 Rerun 预览 | 行为控制项 | 省略时实时采集开启预览。无图形环境时加此开关 |
| `--aruco-config` | 指定标签字典、边长和左右指 ID | 输入 YAML 文件 | 默认读取所选遥操配置同目录的 `end_gripper_aruco.yaml` |
| `--d-tag-tcp` | 指定双标签坐标系到 TCP 的米制齐次变换 | 输入 YAML 文件 | 默认读取所选遥操配置同目录的 `T_d_tag_tcp.yaml`，文件须包含 `T_d_tag_tcp` |
| `--output` | 指定法兰到 TCP 外参的输出路径 | 输出 YAML 文件 | 默认取所选遥操配置的 `robot_tcp_calibration` |
| `-h`、`--help` | 显示命令帮助并退出 | 行为控制项 | 省略时执行标定 |

离线输入的分辨率须与腕相机内参一致。离线求解只需标定输入和视频或录包，无需连接相机或安装驱动。

```bash
# 从腕相机录包离线求解
uv run handumi calibrate robot-tcp \
  --input /path/to/wrist.mcap
```

参数见[表 36 RM75B TCP 标定参数](#table-36)。

<a id="28-机械臂基坐标系到桌面坐标系的标定"></a>

<a id="sec-2-9"></a>

### 2.9 标定 RM75B 基座到桌面

准备本次示教使用的 `desk.frame`、手持相机与 Tracker 标定、腕相机的鱼眼内参与手眼外参。采集期间保持底座、桌面与标签固定。[摆位示意和求解说明](docs/source/physical_robots/rm75b_table_base_calibration.md)

<a id="sec-2-9-1"></a>

#### 2.9.1 布置标签和会话

在 `configs/rig.yaml` 的 `deployment.lab` 填写非空实验室标识。沿桌面两个方向分散布置标签，选一枚作地图锚点。相邻手持视角须通过共同标签连到锚点，单锚点也可用多视角求解。

```bash
# 设置会话路径
session="$PWD/outputs/rm75b-table-01"
# 创建会话目录
mkdir \
  -p \
  "$session"
```

参数见[表 18 mkdir 参数](#table-18)。

<a id="table-37"></a>

表 37 桌面标定会话配置

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `session`（Shell 变量） | 指向本次求解和验收目录 | 输入兼输出目录 | 示例 `$PWD/outputs/rm75b-table-01` |
| `deployment.lab`（rig） | 标识部署实验室 | 输入值 | 必填，非空字符串 |

<a id="sec-2-9-2"></a>

#### 2.9.2 录制手持数据

```bash
# 用示教桌面系录制手持相机和 Tracker
handumi mcap \
  --survive-frame configs/calibration/umi/local/desk.frame \
  -o "$session/umi"
```

按空格或回车开始，在正上方及不同方向和高度的斜上方停稳采集。锚点建议覆盖约六个视角，其余标签也需从多个位置拍清。按空格或回车保存。每个含手持图像的分片须有与 `time.timestamp_source` 一致的取戳点，缺失时重录。参数见[表 14 MCAP 录制参数](#table-14)。

<a id="sec-2-9-3"></a>

#### 2.9.3 填写求解配置

```bash
# 创建本次会话的求解配置
cp \
  configs/rm75b-table-session.example.yaml \
  "$session/config.yaml"
```

参数见[表 5 cp 参数](#table-5)。

编辑输入路径和标签配置。相对路径以会话目录为准。迁移旧会话时，将验收配置移到 `val_config.yaml` 并重新求解。旧 `wrist/R*` 和 `wrist/V*` 目录模式分别省略 `wrist_solve_mcap`、`wrist_verify_mcap`。[求解配置模板](configs/rm75b-table-session.example.yaml)

<a id="table-38"></a>

表 38 桌面求解配置项

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `umi_mcap` | 示教桌面系下的手持录包 | 输入文件或目录 | 必填，MCAP 文件或含 MCAP 的目录 |
| `desk_frame` | 示教桌面定义 | 输入文件 | 必填，同一份 `desk.frame` |
| `umi_calibration` | 手持相机内参、Tracker 外参与时间偏移 | 输入文件 | 必填，UMI 标定 YAML |
| `wrist_intrinsics` | 腕相机内参与畸变 | 输入文件 | 必填，YAML |
| `hand_eye` | 腕相机与 Link7 外参 | 输入文件 | 必填，手眼标定 YAML |
| `wrist_solve_mcap` | 腕部求解录包 | 输入文件或目录 | 新录包模式必填。会话、`bag/` 或 `.mcap` |
| `tag_family` | 标签族 | 输入值 | 必填，须与实物一致，如 `tag36h11` |
| `tags.<ID>.size_m` | 黑白边框检测角点间的边长（米） | 输入值 | 必填，标签 ID 为整数，边长为有限正数 |
| `anchor_tag_id` | 选定地图锚点 | 输入值 | 必填，须是已登记的标签 ID |
| `image_topic` | 选择手持图像话题 | 输入标识 | 默认 `/camera/image_raw/compressed` |
| `pose_topic` | 选择桌面系 Tracker 位姿话题 | 输入标识 | 默认 `/tracker/pose` |

<a id="sec-2-9-4"></a>

#### 2.9.4 采集腕部求解姿态

按[第 2.7 节](#sec-2-7)启动设备，使用独立工作区的桌面离散 AprilTag 流程。配置 `target_type: discrete_apriltags`，同步标签族、尺寸与 ID，选择主标签。启动时使用相同的腕相机内参、已标定的 `prior_path` 和实测围栏。示教使主标签清晰可见，停稳按 `r`、按 `a` 自动采集，使从不同方向拍清所有登记标签。空格暂停，`q` 保存。把 `dataset/table_tag/session_<时间>/` 填入 `wrist_solve_mcap`。[桌面离散 AprilTag 采集说明](../hand_eye_calibration_mcap/README.md#采集桌面离散-apriltag)

<a id="sec-2-9-5"></a>

#### 2.9.5 求解基座位姿

回到 HandUMI 的 Python 3.12 环境。若另开终端，重新选择会话目录。

```bash
# 选择本次会话
session="$PWD/outputs/rm75b-table-01"
# 求解桌面系下的基座位姿
uv run handumi calibrate robot-table solve \
  --session "$session"
```

在 `solution.json` 核对 `geometry.T_table_base`、标签地图和 `geometry.wrist_fit_tag_ids`。候选 `candidate.yaml` 此时为 `verified: false`。

<a id="table-39"></a>

表 39 RM75B 基座求解、验收与发布参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--session` | 选择会话目录，验收和发布还读取 val_config.yaml | 输入兼输出目录 | 必填 |
| `--rig-config` | 选取本机 rig 及部署路径 | 输入文件 | 默认 `configs/rig.yaml` |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-2-9-6"></a>

#### 2.9.6 独立验收

另录至少四个未用于求解的独立停稳机位，采集时用已登记标签作主标签，验收时各机位可使用任意已建图标签。沿用同一会话路径。

```bash
# 创建本次会话的验收配置
cp \
  configs/rm75b-table-validation.example.yaml \
  "$session/val_config.yaml"
```

参数见[表 5 cp 参数](#table-5)。

填写独立录包路径，标签尺寸应与求解配置一致。迁移旧配置时删除 `limits_mm`。[验收配置模板](configs/rm75b-table-validation.example.yaml)

<a id="table-40"></a>

表 40 桌面验收配置项

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `wrist_verify_mcap` | 独立腕部验收录包 | 输入文件或目录 | 求解使用 MCAP 时必填。会话、`bag/` 或 `.mcap` |
| `tags.<ID>.size_m` | 统计标签及边长（米） | 输入值 | 省略时用求解配置全部标签。指定时尺寸须与求解配置一致 |
| `center_distance_m.tag_ids` | 核对中心距的标签对 | 输入值 | 默认不复核尺度，填写两个不同的已建图 ID |
| `center_distance_m.measured_m` | 标签实测中心距（米） | 输入值 | 启用尺度复核时必填，有限正数 |

```bash
# 用独立腕部录包验收基座标定
uv run handumi calibrate robot-table verify \
  --session "$session"
```

在终端和 `verification.json` 核对各标签的有效观测数、平均水平和垂直偏差、平面倾角及可选实测中心距。机位不足或重复时按提示补采。仅改验收配置时重跑 `verify`，改动求解数据或配置时重新求解再验收。

参数见[表 39 RM75B 基座求解、验收与发布参数](#table-39)。

<a id="sec-2-9-7"></a>

#### 2.9.7 发布本机部署标定

发布前核对验收报告与当前会话匹配，且至少有四个有效独立机位。

```bash
# 发布已验收的本机部署标定
uv run handumi calibrate robot-table publish \
  --session "$session"
```

默认写入 `configs/calibration/table/local/rm75b.yaml`，保存 `robot_from_table = inv(T_table_base)` 并标记 `verified: true`。失败保留现有部署。

参数见[表 39 RM75B 基座求解、验收与发布参数](#table-39)。

<a id="sec-3"></a>

## 3 录制

Rerun 中文显示需要系统中文字体。若提示 SDK 版本不匹配，按项目锁文件重新同步依赖。诊断、预览和录制在电量低于阈值且未充电时告警，连续运行时每 30 秒或电量下降时再次提示。

完成几何与时间标定后即可诊断，桌面标定可稍后完成。

```bash
# 检查 Tracker、ArUco、同步和电量
handumi doctor \
  --device vive \
  --no-preview
```

确认 `synchronized=True`。采集就绪且收到电量后自动退出。采集超过 10 秒未就绪，或 20 秒内两项条件未同时满足时会报错。

<a id="table-41"></a>

表 41 Vive 预览与诊断参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--device` | 选择使用的追踪设备后端 | 输入值 | 默认：`vive`；支持：`vive`（亦可在 `rig.yaml` 配置） |
| `--calibration` | 指定 UMI 标定配置文件 | 输入文件 | 默认：读取`rig.yaml` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--session-calibration` | 显式指定 AprilGrid`session.yaml`（与 `--survive-frame` 互斥） | 输入文件 | 默认：自动探测或读`rig.yaml` |
| `--survive-frame` | 显式指定三点法`desk.frame`（与 `--session-calibration` 互斥） | 输入文件 | 默认：自动探测 `umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--survive-configfile` | 指定 libsurvive 基站配置路径 | 输入文件 | 默认：读取`rig.yaml` 或 `configs/calibration/lighthouse_config.json` |
| `--low-battery-percent` | Tracker 未充电低电量报警百分比阈值 | 输入值 | 默认：读取`rig.yaml` 或 `15`；支持：`0`–`100` 整数（`0` 关闭） |
| `--tcp-axis-length-m` | Rerun 三维视图 TCP 坐标轴显示长度（m） | 输入值 | 默认：`0.08`；支持：正有限浮点数 |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--side` | 逻辑操作臂侧别 | 输入值 | 默认：`right`；支持：`right` |
| `--fps` | 同步采样帧率（Hz） | 输入值 | 默认：`30`；支持：`30` |
| `--gripper-hold-ms` | ArUco 短暂漏检沿用上帧开度的保持期限（ms） | 输入值 | 默认：`500`；支持：非负整数（`0` 关闭保持） |
| `--no-preview` | 关闭 Rerun 窗口（与`--spatial-view` 互斥） | 行为控制项 | 默认开启预览 |
| `--spatial-view` | 在三维视图中于相机原点绘制视锥与 12 cm 示意去畸变画面（与`--no-preview` 互斥） | 行为控制项 | 默认关闭 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-3-1"></a>

### 3.1 实时预览

```bash
# 查看实时画面并把低电量阈值临时调至 99%
handumi visualize \
  --device vive \
  --low-battery-percent 99
```

检查相机和 Tracker 的安装关系时可加 `--spatial-view`。空间轴红、绿、蓝分别对应 X、Y、Z。参数见[表 41 Vive 预览与诊断参数](#table-41)。

<a id="sec-3-2"></a>

### 3.2 录制

正式录制前，确认[时间偏移](#sec-2-4-1)有效且[桌面标定](#sec-2-6)已通过验收。若多个相机节点难以区分，按[第 1.4 节](#sec-1-4)列出稳定链接，按链接指向的节点逐个核对画面。将下例 `/dev/video0` 替换为候选节点，按 `q` 退出。

```bash
# 预览指定 V4L2 节点的 MJPEG 画面
ffplay \
  -f v4l2 \
  -input_format mjpeg \
  /dev/video0
```

<a id="table-42"></a>

表 42 相机核对参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `-f` | 强制输入设备格式 | 输入值 | 默认自动探测，此处用 `v4l2` |
| `-input_format` | 指定 V4L2 采集格式 | 输入值 | 未设置时由驱动选择，此处用 `mjpeg` |
| 设备路径 | 待预览节点 | 输入设备 | 必填，如 `/dev/video0` |

把确认的稳定链接填入 UMI 标定的 `camera_device`。若 rig 的 `umi.calibration` 指定了其他文件，修改该文件。先试录静止、平移旋转和夹爪开合，确认 TCP 靠近桌面时高度接近 0。

```bash
# 录制原始 Vive UMI 数据
handumi record \
  --device vive \
  --output-dir outputs/umi-demo-raw \
  --task 'Pick and place'
```

空格或回车开始和保存，`Esc` 取消该段或退出待录状态。原始目录保留 MJPEG AVI、时间戳、相机序号、Vive 位姿及标定快照。写盘异常或缺帧的片段会标记。[录制参数定义](src/handumi/scripts/record_umi_raw.py)

<a id="table-43"></a>

表 43 原始录制参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--device` | 选择使用的追踪设备后端 | 输入值 | 默认：`vive`；支持：`vive` |
| `--side` | 逻辑操作臂侧别 | 输入值 | 默认：`right`；支持：`right` |
| `--fps` | 同步采样帧率（Hz） | 输入值 | 默认：`30`；支持：`30` |
| `--calibration` | 指定 UMI 标定配置文件 | 输入文件 | 默认：读取 `rig.yaml` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--session-calibration` | 显式指定 AprilGrid `session.yaml`（与 `--survive-frame` 互斥） | 输入文件 | 默认：自动探测或读 `rig.yaml`（`configs/calibration/umi/local/session.yaml`） |
| `--survive-frame` | 显式指定三点法 `desk.frame`（与 `--session-calibration` 互斥） | 输入文件 | 默认：自动探测 `umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--survive-configfile` | 指定 libsurvive 基站配置路径 | 输入文件 | 默认：读取 `rig.yaml` 或 `None` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--output-dir` | 指定原始录制输出目录 | 输出目录 | 默认：`outputs/umi_record_<年月日时分秒>` |
| `--repo-id` | 设置写入元数据与后续转换使用的仓库标识 | 输入值 | 默认：`"crystal/umi"` |
| `--task` | 设置录制的任务描述文本 | 输入值 | 默认：`"pick and place"` |
| `--num-episodes` | 本次最多保存的片段数（`0` 表示不限制，手动退出） | 输入值 | 默认：`0`；支持：非负整数 |
| `--low-battery-percent` | Tracker 未充电低电量报警百分比阈值 | 输入值 | 默认：读取 `rig.yaml` 或 `15`；支持：`0`–`100` 整数（`0` 关闭） |
| `--resume` | 在已有的 `--output-dir` 上续录（需与 `--output-dir` 同用，且任务、仓库标识与标定快照一致） | 行为控制项 | 默认关闭 |
| `--dry-run` | 仅校验参数、标定与输出目录后退出，不启动采集 | 行为控制项 | 默认关闭 |
| `--no-preview` | 关闭 Rerun 实时预览窗口 | 行为控制项 | 默认开启预览 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-3-3"></a>

### 3.3 续录

在[首次录制](#sec-3-2)的命令中加上 `--resume`，保持任务、仓库标识、标定和输出目录不变。可先加 `--dry-run` 检查，确认无误后去掉该选项再续录。

```bash
# 续录第 3.2 节的原始数据
handumi record \
  --device vive \
  --output-dir outputs/umi-demo-raw \
  --task 'Pick and place' \
  --resume
```

参数见[表 43 原始录制参数](#table-43)。

<a id="sec-3-4"></a>

### 3.4 离线转换原始录制

退出录制后执行，使用独立且尚不存在的输出目录。

```bash
# 计算夹爪开度并转换成 LeRobot v3
handumi dataset convert-umi \
  outputs/umi-demo-raw \
  --output outputs/umi-demo \
  --gripper-max-gap-ms 500
```

输出为 30 FPS 的 LeRobot v3 数据集。右腕原始 JPEG 字节写入 `observation.images.right_wrist` 图像列，关节转换和 ACT 混合训练可沿用这些帧。报告写入 `outputs/umi-demo.report.json`。有前后实测值且间隔在上限内的漏检按时间插值，无法补全的回合跳过。进度达到 100% 后须等待数据集校验和发布。资源紧张时用 `--workers 1`。[Vive UMI 工作流](docs/source/workflows/vive_umi_rm75b.md#5-原始录制与离线转换) · [转换参数定义](src/handumi/scripts/convert_umi.py)

<a id="table-44"></a>

表 44 Vive UMI 离线转换参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `source`（位置参数） | 原始录制目录路径 | 输入目录 | 必填，无默认值 |
| `--output` | 指定转换后生成的 LeRobot v3 数据集目录路径 | 输出目录 | 必填，无默认值 |
| `--gripper-max-gap-ms` | ArUco 漏检时允许按时间插值补全的最大间隔上限（ms） | 输入值 | 默认：`500`；支持：非负整数 |
| `--workers` | 并行准备的回合数，实际不超过完整回合数 | 输入值 | 默认 `2`，正整数 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-4"></a>

## 4 检查数据

<a id="sec-4-1"></a>

### 4.1 检查录制质量

```bash
# 检查跟踪、同步和设备健康
handumi validate \
  outputs/umi-demo
```

查看 `meta/handumi_quality.json`。异常应排查后重检。TCP 导出会跳过被标记为 `rejected` 的回合。[参数定义](src/handumi/scripts/validate.py)

<a id="table-45"></a>

表 45 数据质量检查参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地数据集目录路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--episodes` | 逗号分隔的指定检查回合索引 | 输入值 | 默认：`None`（检查全部回合） |
| `--jobs` | 并行评分工作进程数 | 输入值 | 默认：`None`（自动）；`1` 按顺序处理 |
| `--strict` | 任意回合被拒绝时以状态码`2` 退出 | 行为控制项 | 默认关闭 |
| `--quality-config` | 质量检查阈值配置文件 | 输入文件 | 默认：`configs/quality.yaml` |
| `--report` | 自定义输出质量报告 JSON 路径 | 输出文件 | 默认：`DATASET/meta/handumi_quality.json` |
| `--source` | 待验证的特征列名 | 输入值 | 默认：`"observation.state"` |
| `--revision` | Hub 数据集修订分支或版本 | 输入值 | 默认：`"main"` |
| `--dry-run` | 仅打印校验计划，不加载数据 | 行为控制项 | 默认关闭 |
| `--help-advanced` | 显示高级选项帮助并退出 | 行为控制项 | 默认关闭 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-4-2"></a>

### 4.2 回放录制数据

```bash
# 在 Rerun 回放全部回合
handumi dataset viz \
  outputs/umi-demo \
  --repo-id crystal/umi
```

在 Recordings 切换回合。通过 `--start-episode 0` 和 `--end-episode 10` 可加载包含端点的子区间。Rerun 默认加载完成后暂停，退出清理临时缓存。FFmpeg ≥ 5.1 可直接引用本地 MP4，较旧版本自动回退至 JPEG。无桌面环境可用 `--mode distant`，或用 `--save --output-dir outputs/viz` 导出，再在本地打开。

<a id="table-46"></a>

表 46 录制数据回放参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地 LeRobot 数据集目录路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--start-episode` | 回放起始回合索引（0-based，含该回合） | 输入值 | 默认：`None`（不指定则从第 `0` 回合开始）；支持：非负整数 |
| `--end-episode` | 回放结束回合索引（0-based，含该回合） | 输入值 | 默认：`None`（不指定则加载至最后回合，超出总回合数时自动截断）；二者均不指定时加载全部回合 |
| `--repo-id` | 覆盖 Rerun 会话名与导出`.rrd` 文件名使用的仓库标识 | 输入标识 | 默认：自动从本地目录推导（如`local/<目录名>`），可显式传入 `crystal/umi` |
| `--revision` | Hub 数据集修订分支 | 输入值 | 默认：`"main"` |
| `--mode` | Rerun 查看模式（`local` 写完临时 `.rrd` 后前台打开窗口并清理缓存，`distant` 通过 Web/gRPC 托管临时 `.rrd`） | 行为控制项 | 默认：`local`；支持：`local`、`distant` |
| `--save` | 按回合导出`.rrd` 文件至 `--output-dir` 而不启动本地窗口 | 行为控制项 | 默认关闭 |
| `--output-dir` | 启用`--save` 时的 `.rrd` 保存目录 | 输出目录 | 默认：未设置 |
| `--display-mode` | 可视化后端选择（`foxglove` 仅支持单个回合回放） | 行为控制项 | 默认：`rerun`；支持：`rerun`、`foxglove` |
| `--web-port` | 远程 Web 或 Foxglove 服务端口 | 输入值 | Rerun 默认 `9090`，Foxglove 默认 `8765` |
| `--grpc-port` | Rerun 远程 gRPC 端口 | 输入值 | 默认 `9876` |
| `--host` | Foxglove 服务绑定地址 | 输入值 | 默认 `127.0.0.1` |
| `--display-compressed-images` | 回退逐帧解码并以 JPEG 压缩图像写入（本地 MP4 默认走无损视频直引，无需开启） | 行为控制项 | 默认关闭 |
| `--batch-size` | DataLoader 回退路径每批帧数 | 输入值 | 默认 `32` |
| `--num-workers` | DataLoader 回退路径的进程数 | 输入值 | 默认 `4` |
| `--tolerance-s` | 时间戳对齐容差（s） | 输入值 | 默认：`1e-4` |
| `--video-backend` | 视频解码后端 | 输入值 | 默认：`pyav`；支持：`pyav`、`torchcodec` |
| `--autoplay` / `--no-autoplay` | 控制加载完成后是否自动播放，对 Rerun 与 Foxglove 均生效 | 行为控制项 | 默认：Rerun 暂停、Foxglove 自动播放；支持显式覆盖 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

```bash
# 在本地查看导出的回合
rerun \
  outputs/viz/*.rrd
```

远程模式在 Rerun 客户端使用 `rerun+http://<IP>:9876/proxy`，或在浏览器访问远程查看器的 9090 端口。将 `<IP>` 换成可访问的主机地址。

<a id="table-47"></a>

表 47 Rerun 查看输入

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 路径或连接地址 | 打开回放记录或连接远程会话 | 输入文件或 URL | 可选，支持一个或多个 `.rrd` 路径或 Rerun 连接地址 |

<a id="sec-4-3"></a>

### 4.3 汇总 QA

```bash
# 复用质量报告并跳过方向检查
handumi dataset qa \
  outputs/umi-demo \
  --skip-direction \
  --skip-validate
```

查看 `meta/handumi_analysis.md`，排除或修复 `rejected` 回合，人工复核 `review` 或 `flagged` 回合。数据变更后去掉 `--skip-validate`。有固定工作台相机且至少三段数据时可去掉 `--skip-direction`。[参数定义](src/handumi/scripts/qa_dataset.py)

<a id="table-48"></a>

表 48 汇总 QA 参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地数据集路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--skip-validate` | 复用既有`handumi_quality.json` 跳过重算 | 行为控制项 | 默认关闭 |
| `--skip-direction` | 跳过示教方向反向检查 | 行为控制项 | 默认关闭 |
| `--jobs` | 传给录制质量检查的并发进程数 | 输入值 | 默认：`None` |
| `--revision` | Hub 数据集版本 | 输入值 | 默认 `main` |
| `--dry-run` | 仅打印审查步骤而不执行 | 行为控制项 | 默认关闭 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-5"></a>

## 5 导出训练和回放数据

<a id="sec-5-1"></a>

### 5.1 导出 TCP 数据

位置、轴角和夹爪开度组成 `[x,y,z,rx,ry,rz,gripper]`，分别用米、弧度和 0–1 开度。每段以该段首帧 TCP 为参考，保留末帧并跳过 `rejected` 回合。输出目录须不存在。使用[第 2.8 节](#sec-2-8)的新外参时，为导出和关节转换显式传入 `--robot-tcp-calibration` 指向生成的 YAML。

```bash
# 导出首帧相对 TCP 并附加 RM75B 元数据
handumi dataset export-tcp \
  outputs/umi-demo \
  --output outputs/umi-demo-tcp-dp \
  --repo-id local/umi-demo-tcp-dp \
  --robot rm75b
```

<a id="table-49"></a>

表 49 TCP 导出参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 原始 HandUMI 录制数据集目录 | 输入目录 | 必填，无默认值 |
| `--output` | 导出的 TCP 数据集根目录（不可已存在） | 输出目录 | 必填，无默认值 |
| `--repo-id` | 写入导出数据集的`repo_id` | 输出标识 | 必填，无默认值 |
| `--robot` | 写入`deployment_robot`、`urdf_sha256`、`deployment_tool_offset` 等元数据（不改示教数值） | 输入值 | 默认：`None`（工具偏移与摘要写 `null`）；支持：配置机器人名（如 `rm75b`） |
| `--robot-tcp-calibration` | 指定机器人末端到 TCP 标定 YAML（须同时指定`--robot`） | 输入文件 | RM75B 默认`configs/calibration/T_end_tcp.yaml`，其他机器人默认 `configs/calibration/robot_tcp/local/<robot>.yaml` |
| `--resize-mode` | 图像尺寸调整模式（均使用`INTER_AREA`） | 行为控制项 | 默认：`letterbox`（等比补黑）；支持：`letterbox`、`center-crop`、`stretch` |
| `--image-size` | 输出图像宽高`WIDTH HEIGHT`（px） | 输入值 | 默认：`224 224`；支持：2 个正偶数 |
| `--encoder` | H.264 视频编码策略 | 行为控制项 | 默认：`cpu`；支持：`auto`、`cpu`、`gpu` |
| `--workers` | 并行处理回合的工作进程数 | 输入值 | 默认：`min(CPU 核心数, 保留回合数, 8)`；支持：正整数 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

另导出 240×134 裁剪版本时使用新目录。要拉伸并省略部署元数据，可将模式改为 `stretch` 并省略 `--robot`。

```bash
# 裁剪并导出 240×134 版本
handumi dataset export-tcp \
  outputs/umi-demo \
  --output outputs/umi-demo-tcp-dp-240_134 \
  --repo-id local/umi-demo-tcp-dp-240_134 \
  --robot rm75b \
  --resize-mode center-crop \
  --image-size 240 134
```

参数见[表 49 TCP 导出参数](#table-49)。

核对 `meta/info.json` 的回合、帧数和图像尺寸，以及 `meta/handumi_tcp.json` 的回合映射、拒收原因与外参。元数据中图像尺寸按 `[高, 宽]` 记录，缩放时更新内参，刚体外参保持米制。[导出参数定义](src/handumi/scripts/export_tcp.py)

<a id="sec-5-2"></a>

### 5.2 对比 TCP 导出性能

使用已通过质量检查的本地数据。将示例 Git 引用替换成待比较的历史基准。

```bash
# 对比历史与当前 CPU、GPU 导出性能
.venv/bin/python -m handumi.scripts.benchmark_export_tcp \
  outputs/umi-demo \
  --output-dir outputs/tcp-export-benchmark \
  --baseline-ref b0f93a3
```

查看输出目录中的 `report.json` 和 `report.txt`。未安装 `psutil` 时无内存峰值统计。[参数定义](src/handumi/scripts/benchmark_export_tcp.py)

<a id="table-50"></a>

表 50 TCP 导出基准测试参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `source`（位置参数） | 已完成质量检查的本地源数据集 | 输入目录 | 必填，无默认值 |
| `--output-dir` | 基准测试结果目录 | 输出目录 | 必填，无默认值 |
| `--baseline-ref` | 对比`legacy` 方案时对应的旧版 Git 提交或引用 | 输入值 | 默认：`None`；测 `legacy` 时必填 |
| `--modes` | 需要测量的方案列表 | 输入值 | 默认：`legacy cpu1 cpu4 gpu1 gpu4`；支持多选 |
| `--episodes` | 采样已通过质量检查的回合数 | 输入值 | 默认：`20`；支持：正整数 |
| `--runs` | 每种方案测量次数 | 输入值 | 默认：`3`；支持：正整数 |
| `--warmup` | 每种方案预热次数 | 输入值 | 默认：`1`；支持：非负整数 |
| `--image-size` | 测试导出图像宽高`WIDTH HEIGHT` | 输入值 | 默认：`240 134`；支持：2 个正整数 |
| `--resize-mode` | 测试图像缩放方式 | 行为控制项 | 默认：`stretch`；支持：`letterbox`、`center-crop`、`stretch` |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-5-3"></a>

### 5.3 转换为机器人关节数据

准备目标机器人的桌面与 TCP 标定。转换逐帧检查 TCP 误差，失败的回合记入报告并跳过。输出关节角用弧度，夹爪开度归一化到 0–1。

```bash
# 将已检查的录制转换为 RM75B 关节数据
handumi convert \
  outputs/umi-demo \
  --robot rm75b \
  --output outputs/umi-joints-passed
```

核对 `meta/conversion_report.json` 中的失败阶段、原因及新旧回合映射。部分成功返回 0，全部失败只写报告并返回 1。预检模式不写报告。[参数定义](src/handumi/scripts/conversion.py)

<a id="table-51"></a>

表 51 机器人关节转换参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 原始 HandUMI 数据集目录或 Hugging Face Hub repo ID | 输入目录或标识 | 必填 |
| `--robot` | 目标机器人 | 输入值 | 默认 `rm75b`，也支持 `franka_emika_panda` |
| `--output` | 输出目录或 Hub repo ID | 输出目录或标识 | 默认在 `outputs/datasets/` 下生成带 `-<robot>-joints` 后缀的数据集 |
| `--episodes` | 用逗号分隔的源回合编号，例如 `0,2,5` | 输入值 | 默认处理全部回合，编号从 0 开始 |
| `--task` | 覆盖所有回合的任务描述 | 输入值 | 默认使用源数据集的任务描述 |
| `--jobs` | 回合求解与 RM75B 起点候选共享的并发上限 | 输入值 | 默认 `12`，受 CPU 数限制；每个回合最多同时尝试 4 个起点，`1` 为顺序求解 |
| `--cache-dir` | 完整回放求解缓存目录 | 输入兼输出目录 | 默认 `<dataset>/.handumi/solve_cache` |
| `--no-solve-cache` | 直接求解，禁用缓存读写 | 行为控制项 | 默认关闭，与 `--refresh-cache` 互斥 |
| `--refresh-cache` | 重新求解并更新缓存 | 行为控制项 | 默认关闭，与 `--no-solve-cache` 互斥 |
| `--debug` | 保留 TCP 位置或朝向误差超限、但仍有有限数值解的 IK 轨迹，并保存逐帧误差诊断，供本地仿真回放 | 行为控制项 | 默认关闭。启用后默认输出到带 `-<robot>-joints-debug` 后缀的目录，与 `--push-to-hub` 互斥 |
| `--dry-run` | 校验输入元数据和标定，打印转换计划 | 行为控制项 | 默认关闭 |
| `--help-advanced` | 查看全部选项 | 行为控制项 | 默认关闭 |
| `--rig-config` | 选择本机 rig 配置中的桌面标定 | 输入文件 | `configs/rig.yaml` |
| `--controller-tcp-calibration` | 覆盖录制端的控制器到 TCP 标定 | 输入文件 | 优先使用录制快照 |
| `--robot-tcp-calibration` | 覆盖机器人末端链接到 TCP 的标定 | 输入文件 | 使用目标机器人的本机标定 |
| `--max-ik-position-error-m` | 单帧 TCP 位置误差上限（米） | 输入值 | `0.02`（20 mm） |
| `--max-ik-rotation-error-deg` | 单帧 TCP 朝向误差上限（度） | 输入值 | `5` |
| `--table-clearance-warning-m` | 示教 TCP 全程高于此桌面高度时发出警告（米） | 输入值 | `0.10` |
| `--quality-config` | 录制质量阈值配置 | 输入文件 | `configs/quality.yaml` |
| `--skip-quality-filter` | 跳过录制质量检查，用于调试 | 行为控制项 | 默认关闭 |
| `--revision` | 输入 Hub 数据集版本 | 输入值 | `main` |
| `--source` | 原始 16 维录制状态列 | 输入值 | `observation.state` |
| `--controller-device` | 覆盖源追踪设备 | 输入值 | 默认读取录制元数据，支持 `pico`、`meta`、`vive` |
| `--gripper-max-width-m` | 覆盖与机器人全开对应的 HandUMI 开度（米） | 输入值 | 使用机器人配置 |
| `--push-to-hub` | 写入后上传至 Hugging Face Hub | 行为控制项 | 默认关闭 |
| `--hub-token` | 上传时使用的 Hugging Face Token | 输入值 | 默认读取 `HF_TOKEN` |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-6"></a>

## 6 仿真回放与测试

<a id="sec-6-1"></a>

### 6.1 回放转换后的关节数据

使用[第 5.3 节](#sec-5-3)的输出。数据变更后重新转换。`--approach-seconds 0` 从首帧开始，首帧仍须满足碰撞与可达检查。仿真驱动 Link7 与归一化开度，支持检查轨迹和夹爪开合。[参数定义](src/handumi/scripts/replay/replay_in_sim_joints.py)

```bash
# 在 Viser 从首帧回放 RM75B 关节数据
handumi replay-joints \
  outputs/umi-joints-passed \
  --robot rm75b \
  --approach-seconds 0
```

<a id="table-52"></a>

表 52 机器人关节回放参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 转换后的关节数据集路径或 Hub id | 输入目录 | 必填，无默认值 |
| `--robot` | 渲染使用的机器人 URDF 模型 | 输入值 | 默认：自动读取数据集记录的机器人；支持：`EMBODIMENT_NAMES` |
| `--episode` | 初始显示的回合索引（可在 Viser 切换） | 输入值 | 默认：`0` |
| `--approach-seconds` | 从 HOME 平滑移动到首帧的动画时长（s） | 输入值 | 默认：`1.0`；`0` 直接从首帧开始 |
| `--revision` | Hub 数据集版本 | 输入值 | 默认 `main` |
| `--source` | 选择回放关节列 | 输入值 | 默认 `observation.state`，也支持 `action` |
| `--state-layout` | 关节向量布局 | 输入值 | 默认 `auto` 从元数据读取，也支持 `handumi` 和外部布局 |
| `--use-degrees` | 将关节角按角度解析 | 行为控制项 | 默认关闭，须显式指定布局 |
| `--start-frame` | 回放的首帧编号 | 输入值 | 默认 `0` |
| `--max-frames` | 回放帧数上限 | 输入值 | 默认不限制 |
| `--stride` | 回放抽帧步长 | 输入值 | 默认 `1` |
| `--rig-config` | 用于绘制场景的本机配置 | 输入文件 | 默认 `configs/rig.yaml` |
| `--scene` | 选择桌面场景 | 输入值 | 默认无，使用 `assets/scenes/<name>/scene.xml` 中的名称 |
| `--hide-trajectories` | 隐藏 TCP 轨迹 | 行为控制项 | 默认关闭 |
| `--clean-view` | 用白底并隐藏网格、坐标轴和标注 | 行为控制项 | 默认关闭 |
| `--verify` | 核对转换哈希并在源数据可用时重新求解 | 行为控制项 | 默认关闭 |
| `--source-dataset` | 指定验收时读取的录制目录 | 输入目录 | 默认尝试推算同级的源目录 |
| `--verify-position-tolerance-mm` | 重求解 TCP 位置容差（毫米） | 输入值 | 默认 `1.0` |
| `--verify-rotation-tolerance-deg` | 重求解 TCP 朝向容差（度） | 输入值 | 默认 `0.5` |
| `--strict-verify` | 验收失败时返回非零退出码 | 行为控制项 | 默认关闭，配合 `--verify` |
| `--headless` | 禁用 Viser 界面 | 行为控制项 | 默认关闭 |
| `--port` | Viser 监听端口 | 输入值 | 默认 `8080` |
| `--output` | 保存回放结果 | 输出文件 | 默认 `outputs/replay_in_sim/episode_<编号>_<robot>_from_joints.npz` |
| `--dry-run` | 仅打印回放计划 | 行为控制项 | 默认关闭 |
| `--help-advanced` | 显示高级选项 | 行为控制项 | 默认关闭 |
| `-h` / `--help` | 显示帮助并退出 | 行为控制项 | 默认关闭 |

<a id="sec-6-2"></a>

### 6.2 运行 UMI 单元测试

同时安装 ROS 2 时可关闭第三方 pytest 插件自动加载，避免系统插件与项目 Python 环境冲突。

```bash
# 从仓库根目录运行 UMI 测试
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
uv run pytest \
  tests/umi/
```

<a id="table-53"></a>

表 53 UMI 测试参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `PYTEST_DISABLE_PLUGIN_AUTOLOAD`（环境变量） | 禁止自动加载系统全局安装的第三方 pytest 插件 | 行为控制项 | 未设置时加载全部全局插件；设为`1` 关闭 |
| 测试路径（位置参数） | 待运行的 pytest 测试目录或文件 | 输入目录/文件 | 默认：全仓测试；此处指定`tests/umi/` |

<a id="sec-7"></a>

## 7 模型训练

<a id="sec-7-1"></a>

### 7.1 TCP 扩散策略

使用支持相对回合起始 TCP 训练的外部 LeRobot 工作区。本机对照版本为该工作区的 0.6.2。准备可用的 CUDA/PyTorch、FFmpeg 和 torchcodec，以及[第 5.1 节](#sec-5-1)导出的 TCP 数据集。以下是手动单卡示例。将路径占位符换成实际路径。[外部工作区的训练说明](../lerobot/docs/umi/DP_TCP相对位姿训练.md)

```bash
# 进入外部 LeRobot 工作区
cd \
  '<path-to-lerobot>'
```

<a id="table-54"></a>

表 54 工作目录参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| 目录路径 | 外部 LeRobot 工作区 | 输入目录 | 用本机实际路径，省略时切到用户主目录 |

```bash
# 将训练环境放在独立目录
export \
  UV_PROJECT_ENVIRONMENT="$PWD/.venv-tcp-dp"
```

<a id="table-55"></a>

表 55 训练环境变量

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `UV_PROJECT_ENVIRONMENT` | 指定同步和运行使用的虚拟环境 | 输入兼输出目录 | 未设置时用项目的 `.venv`，此处用 `$PWD/.venv-tcp-dp` |

```bash
# 按锁文件安装训练依赖
uv sync \
  --python 3.12 \
  --locked \
  --extra training \
  --extra diffusion
```

<a id="table-56"></a>

表 56 训练环境同步参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--python` | 选择 Python 版本 | 输入值 | 省略时按项目版本要求解析，示例 `3.12` |
| `--locked` | 要求锁文件符合当前项目 | 行为控制项 | 默认可更新锁文件 |
| `--extra` | 安装指定扩展依赖 | 输入值 | 默认不装扩展，可重复使用，示例 `training`、`diffusion` |

在同一环境中运行，将训练输出设为尚不存在的目录。调整图像尺寸时同步核对 `policy.resize_shape`。示例的 `46233` 步对应约 120 epoch、49,315 训练帧和总 batch 128，换数据后按目标 epoch × 训练帧数 ÷ 总 batch 重算。

```bash
# 使用已转换的 TCP 数据集启动 Diffusion Policy 训练
uv run \
  --no-sync \
  lerobot-train \
  --dataset.repo_id=local/umi-demo-tcp-dp \
  --dataset.root='<path-to-handumi-sw>/outputs/umi-demo-tcp-dp' \
  --dataset.eval_split=0.1 \
  --dataset.video_backend=torchcodec \
  --dataset.image_transforms.enable=false \
  --policy.type=diffusion \
  --policy.use_relative_pose=false \
  --policy.n_obs_steps=2 \
  --policy.horizon=16 \
  --policy.n_action_steps=8 \
  --policy.drop_n_last_frames=7 \
  --policy.down_dims='[512,1024,2048]' \
  --policy.noise_scheduler_type=DDPM \
  --policy.num_train_timesteps=100 \
  --policy.resize_shape='[224,224]' \
  --policy.crop_ratio=0.95 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/dp_umi_tcp \
  --job_name=dp_umi_tcp \
  --seed=1000 \
  --batch_size=128 \
  --num_workers=4 \
  --steps=46233 \
  --eval_steps=1000 \
  --save_freq=2000 \
  --log_freq=200 \
  --env_eval_freq=0 \
  --trackio.enable=false
```

权重写入 `--output_dir`。策略直接使用 7 维首帧相对位姿，真机部署时记录每段起始 TCP，并把策略输出从起始 TCP 系转换到机器人参考系。[相对位姿数据转换](../lerobot/docs/umi/DP_TCP相对位姿训练.md#sec-2-3)

<a id="table-57"></a>

表 57 TCP 扩散策略训练参数

| **支持的参数／配置项** | **参数作用** | **输入/输出** | **默认值/支持的值** |
| --- | --- | --- | --- |
| `--no-sync`（uv run） | 直接用已同步的环境运行 | 行为控制项 | 默认可同步环境 |
| `--dataset.repo_id` | 选择数据集标识 | 输入值 | 必填字符串 |
| `--dataset.root` | 选择本地数据集根目录 | 输入目录 | 默认按仓库标识查找缓存或 Hub |
| `--dataset.eval_split` | 每个任务留出的验证回合比例 | 输入值 | 默认 `0.0`，大于 0 且小于 1 时留出验证集 |
| `--dataset.eval_split_strategy` | 选择验证回合的划分方式 | 输入值 | 默认 `tail`，也支持 `random` |
| `--dataset.eval_split_seed` | 随机划分的独立种子 | 输入值 | 默认 `1000` |
| `--dataset.video_backend` | 选择视频解码后端 | 输入值 | 默认按环境选择，示例 `torchcodec` |
| `--dataset.image_transforms.enable` | 启用在线图像增强 | 行为控制项 | 默认 `false` |
| `--policy.type` | 选择策略 | 输入值 | 本流程使用 `diffusion` |
| `--policy.use_relative_pose` | 启用策略内的相对当前帧转换 | 行为控制项 | 默认 `false`，首帧相对数据使用 `false` |
| `--policy.n_obs_steps` | 观测窗口 | 输入值 | 默认 `2` 帧 |
| `--policy.horizon` | 预测窗口 | 输入值 | 默认 `64` 帧 |
| `--policy.n_action_steps` | 每次预测后执行的动作步数 | 输入值 | 默认 `32` |
| `--policy.drop_n_last_frames` | 尾部跳过的采样帧数 | 输入值 | 默认 `7` |
| `--policy.down_dims` | U-Net 各层通道数 | 输入值 | 默认 `[512,1024,2048]`，整数序列 |
| `--policy.noise_scheduler_type` | 选择扩散噪声调度器 | 输入值 | 默认 `DDPM`，也支持 `DDIM` |
| `--policy.num_train_timesteps` | 扩散训练时间步数 | 输入值 | 默认 `100` |
| `--policy.resize_shape` | 预处理缩放尺寸 | 输入值 | 默认未设置，格式 `[高,宽]` |
| `--policy.crop_ratio` | 图像裁剪比例 | 输入值 | 默认 `1.0`，范围 `(0,1]` |
| `--policy.device` | 策略计算设备 | 输入值 | 默认自动选择，如 `cuda`、`cuda:0`、`cpu` |
| `--policy.push_to_hub` | 上传策略到 Hub | 行为控制项 | 上游配置默认 `true`，示例显式关闭 |
| `--output_dir` | 保存日志和检查点 | 输出目录 | 默认按任务名与时间生成 |
| `--job_name` | 命名训练任务 | 输入标识 | 默认从策略或环境推导 |
| `--seed` | 训练随机种子 | 输入值 | 默认 `1000` |
| `--batch_size` | 每个训练进程的 batch | 输入值 | 默认 `8` |
| `--num_workers` | 每个进程的数据加载 worker 数 | 输入值 | 默认 `4` |
| `--steps` | 总训练步数 | 输入值 | 默认 `100000` |
| `--eval_steps` | 留出集验证间隔 | 输入值 | 默认 `0`，关闭离线验证 |
| `--save_freq` | 检查点保存间隔 | 输入值 | 默认 `20000`，非正值时仅保存末次 |
| `--log_freq` | 训练日志间隔 | 输入值 | 默认 `200`，非正值关闭周期日志 |
| `--env_eval_freq` | 环境评估间隔 | 输入值 | 默认 `20000`，`0` 关闭 |
| `--trackio.enable` | 启用实验追踪 | 行为控制项 | 默认 `false` |

训练配置定义随外部工作区版本变动。[数据参数](../lerobot/src/lerobot/configs/default.py) · [训练参数](../lerobot/src/lerobot/configs/train.py) · [扩散策略参数](../lerobot/src/lerobot/policies/diffusion/configuration_diffusion.py)。

<a id="appendix"></a>

## 附录

<a id="table-index"></a>

### 表格名录

- [表 1 apt-get update 参数](#table-1)
- [表 2 apt-get install 参数](#table-2)
- [表 3 安装脚本参数](#table-3)
- [表 4 source 参数](#table-4)
- [表 5 cp 参数](#table-5)
- [表 6 udevadm control 参数](#table-6)
- [表 7 udevadm trigger 参数](#table-7)
- [表 8 lsusb 参数](#table-8)
- [表 9 USB 授权参数](#table-9)
- [表 10 ls 参数](#table-10)
- [表 11 v4l2-ctl 参数](#table-11)
- [表 12 相机与原生库配置](#table-12)
- [表 13 MCAP 相机手动设置](#table-13)
- [表 14 MCAP 录制参数](#table-14)
- [表 15 原生包装库构建参数](#table-15)
- [表 16 Lighthouse 诊断字段](#table-16)
- [表 17 诊断抽查脚本参数](#table-17)
- [表 18 mkdir 参数](#table-18)
- [表 19 UMI 标定配置](#table-19)
- [表 20 相机内参导入参数](#table-20)
- [表 24 Tracker 外参导入参数](#table-24)
- [表 28 含时间偏移的外部 Tracker 到相机标定文件](#table-28)
- [表 29 Vive Tracker 到 TCP 标定参数](#table-29)
- [表 30 AprilGrid 桌面求解参数](#table-30)
- [表 31 AprilGrid 桌面验收参数](#table-31)
- [表 32 三点法 rig 配置](#table-32)
- [表 33 三点法标定参数](#table-33)
- [表 34 三点法验证参数](#table-34)
- [表 35 手眼外参求解参数](#table-35)
- [表 36 RM75B TCP 标定参数](#table-36)
- [表 37 桌面标定会话配置](#table-37)
- [表 38 桌面求解配置项](#table-38)
- [表 39 RM75B 基座求解、验收与发布参数](#table-39)
- [表 40 桌面验收配置项](#table-40)
- [表 41 Vive 预览与诊断参数](#table-41)
- [表 42 相机核对参数](#table-42)
- [表 43 原始录制参数](#table-43)
- [表 44 Vive UMI 离线转换参数](#table-44)
- [表 45 数据质量检查参数](#table-45)
- [表 46 录制数据回放参数](#table-46)
- [表 47 Rerun 查看输入](#table-47)
- [表 48 汇总 QA 参数](#table-48)
- [表 49 TCP 导出参数](#table-49)
- [表 50 TCP 导出基准测试参数](#table-50)
- [表 51 机器人关节转换参数](#table-51)
- [表 52 机器人关节回放参数](#table-52)
- [表 53 UMI 测试参数](#table-53)
- [表 54 工作目录参数](#table-54)
- [表 55 训练环境变量](#table-55)
- [表 56 训练环境同步参数](#table-56)
- [表 57 TCP 扩散策略训练参数](#table-57)

<a id="figure-index"></a>

### 插图名录

- [图 1 桌面三点和 Tracker 离桌高度](#figure-1)
