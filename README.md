# HandUMI（Jetson + Vive Tracker / libsurvive + RM75B）

本文档说明在 Jetson（如 Jetson AGX Orin，Ubuntu ARM64）环境下部署 HandUMI，并完成单台 Vive Tracker 3.0、单台鱼眼 USB 相机与双 ArUco 夹爪的标定、诊断录制、数据检查、数据转换、RM75B 仿真回放及模型训练的操作流程。

- **运行前提**：
  - 所有操作命令默认在仓库根目录执行；`handumi` 命令需在已激活 `.venv`（`source .venv/bin/activate`）下运行，或前缀 `uv run`。
  - Tracker 通过原生 `libsurvive`（`libusb` 后端）直接读取原装 Watchman USB 接收器（`28de:2101`），**无需运行 SteamVR / OpenVR 或 ROS**。
  - 设备默认映射为逻辑右侧，录制帧率为 30 FPS；RM75B 仿真回放驱动 Link7 法兰及归一化双指夹爪（0 闭合、1 全开），不模拟接触动力学。

## 1 Jetson 环境安装与准备

### 1.1 安装系统构建依赖与 uv

环境需满足 Python ≥ 3.12 并预先按 [uv 官方文档](https://docs.astral.sh/uv/) 安装 `uv` 且加入 `PATH`。

```bash
# 更新 apt 软件包索引
sudo apt-get update
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 无 | 从已配置软件源刷新本地包索引 | 不适用 | 不适用 |

```bash
# 安装编译原生 libsurvive 与 USB 权限所需的系统依赖包
sudo apt-get install \
  -y \
  build-essential \
  cmake \
  libeigen3-dev \
  libusb-1.0-0-dev \
  zlib1g-dev \
  usbutils \
  acl
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `-y` | 自动确认安装提示 | 行为控制项 | 不传入时交互确认 |
| 软件包列表（位置参数） | 待安装的系统构建库与 USB 工具 | 输入值 | 必填，无默认值 |

### 1.2 安装项目依赖并编译原生 libsurvive 模块

本步从同级目录 `../libsurvive` 复用或自动克隆 `libsurvive` 至 `external_dependencies/libsurvive`，编译 `libsurvive.so`、`driver_vive.so` 与 `libhandumi_survive.so`，并创建 `.venv`；若 `configs/rig.yaml` 不存在，则从 [configs/rig.example.yaml](configs/rig.example.yaml) 生成默认配置（默认 `vive` 与 `rm75b`）。详情见 [install.sh](install.sh)。

```bash
# 安装 Vive 模式依赖与仿真回放组件，并编译原生模块
bash install.sh \
  --device vive \
  --sim
```

若仅在 Jetson 上做数据采集而无需仿真回放，可省略 `--sim`。若已有旧版 `configs/rig.yaml` 未将设备设为 `vive`，后续命令须显式传入 `--device vive`。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--device` | 选择追踪设备并配置对应原生组件 | 输入值 | 默认：`vive`；支持：`vive`、`meta`、`pico` |
| `--sim` | 同步安装仿真回放与运动学规划依赖 | 行为控制项 | 默认关闭；传入即开启 |
| `--cuda` | 启用 CUDA 相关仿真/推理加速依赖安装 | 行为控制项 | 默认关闭；传入即开启 |
| `--skip-xrt` | 跳过 PICO XRoboToolkit PC Service 安装 | 行为控制项 | 选择 `vive` 或 `meta` 时自动启用 |
| `--robot` | 指定特定机器人额外依赖配置 | 输入值 | 默认：未设置；支持：`piper`、`openarmv1` |

```bash
# 激活当前项目 Python 虚拟环境
source \
  .venv/bin/activate
```

之后在同一终端可直接运行 `handumi` 命令；切换新终端需重新激活，或改用 `uv run handumi`。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 脚本路径（位置参数） | 激活 `.venv` 环境变量脚本 | 输入文件 | 必填，无默认值 |

### 1.3 配置 Watchman USB 权限

先插入原装 Watchman USB 接收器（VID/PID 为 `28de:2101`）。推荐使用 udev 规则永久授权；若仅临时授权，可使用 `lsusb` + `setfacl`。

#### 1.3.1 安装 udev 永久授权规则（推荐）

```bash
# 复制 libsurvive 官方 udev 规则至系统规则目录
sudo cp \
  external_dependencies/libsurvive/useful_files/81-vive.rules \
  /etc/udev/rules.d/
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 源路径（位置参数 1） | 待安装的 udev 规则文件 | 输入文件 | 必填，无默认值 |
| 目标目录（位置参数 2） | 系统 udev 规则存放目录 | 输出目录 | 必填，无默认值 |

```bash
# 重新加载全部 udev 规则配置
sudo udevadm control \
  --reload-rules
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--reload-rules` | 通知 udevd 重新读取规则文件 | 行为控制项 | 必填，无默认值 |

```bash
# 触发系统设备事件以应用新规则
sudo udevadm trigger
```

安装完成后需重新插拔一次 Watchman 接收器方可生效。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 无 | 触发内核设备 udev 事件重放 | 不适用 | 不适用 |

#### 1.3.2 临时 USB 节点授权（可选，遇 `LIBUSB_ERROR_ACCESS` 时使用）

```bash
# 查询 Watchman USB 接收器所在的 Bus 与 Device 编号
lsusb \
  -d 28de:2101
```

输出中的 `Bus <BUS> Device <DEV>` 用于下一步授权。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `-d` | 按 `VID:PID` 过滤显示的 USB 设备 | 输入值 | 必填，无默认值；Watchman 固定为 `28de:2101` |

```bash
# 为当前用户临时授予指定 USB 设备节点的读写权限
sudo setfacl \
  -m "u:$(id -un):rw" \
  /dev/bus/usb/<BUS>/<DEV>
```

请将 `<BUS>` 与 `<DEV>` 替换为 `lsusb` 查得的三位编号（如 `001/004`）；每次重插接收器后设备节点号变化，需重新授权。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `-m` | 修改目标路径的 ACL 访问控制条目 | 输入值 | 必填，无默认值；格式 `"u:<用户名>:rw"` |
| 设备路径（位置参数） | Watchman 对应的 USB 设备节点 | 输入兼输出（权限变更） | 必填，无默认值 |

### 1.4 硬件启动与设备确认

操作前确认机器未运行 SteamVR，插入 Watchman USB 接收器并开启已配对的 Vive Tracker 3.0 与 Lighthouse 基站（每次仅接入单个 Tracker，系统自动绑定）；随后确认相机设备节点并完成第 2.1 节基站标定。

```bash
# 列出当前系统中的 V4L2 视频设备节点
ls \
  -l \
  /dev/video*
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `-l` | 长格式显示设备文件属性 | 行为控制项 | 不适用 |
| 设备通配路径（位置参数） | 匹配本机视频捕获设备节点 | 输入目录/文件 | `/dev/video*` |

```bash
# 列出各视频设备名称与对应 /dev/video 路径
v4l2-ctl \
  --list-devices
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--list-devices` | 打印所有 V4L2 设备及关联节点路径 | 行为控制项 | 必填，无默认值 |

```bash
# 查看相机对应的稳定 V4L2 符号链接路径（by-path 按物理 USB 接口绑定，by-id 按设备标识绑定）
ls \
  -l \
  /dev/v4l/by-path/* \
  /dev/v4l/by-id/*
```

记录鱼眼相机的稳定路径（推荐优先选用 `/dev/v4l/by-path/...-video-index0` 或唯一的 `/dev/v4l/by-id/...-video-index0`），供后续填入 `configs/rig.yaml`（`cameras.right_wrist.index_or_path`）与 `configs/calibration/umi/local/calibration.yaml`（`camera_device`），避免 USB 断线重连后 `/dev/videoN` 编号漂移导致自动重连失败；亦可回退填写数字 ID（如 `0` 对应 `/dev/video0`）。同时建议将相机尽量直连主机 USB 口或使用独立供电 Hub，减少多级无源 Hub 供电不足引发的掉线。若需自定义原生库或基站配置路径，可通过环境变量 `HANDUMI_SURVIVE_LIB` 或在命令行传入 `--survive-configfile <PATH>`（或在 [configs/rig.example.yaml](configs/rig.example.yaml) 对应的 `configs/rig.yaml` 中设置 `umi.survive_configfile`）。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 设备通配路径（位置参数） | 匹配本机 V4L2 按物理接口与设备 ID 生成的稳定软链接 | 输入目录/文件 | `/dev/v4l/by-path/*`、`/dev/v4l/by-id/*` |

## 2 标定

推荐顺序：先完成 **2.1 Lighthouse 基站标定**。若仅需 Vive 三点法桌面坐标，可直接在 2.1 后跳至 **2.3.2**；若需完整相机、TCP 与时间标定（或 AprilGrid 桌面标定），则按 **2.1 → 2.2 → 2.4 → 2.5 → 2.3.1** 顺序执行。

### 2.1 Lighthouse 基站标定

- **标定目的**：由原生 `libsurvive` 求解全部基站 6-DoF 位姿、对齐世界 `+Z` 轴至重力反方向（竖直向上）并统一多基站世界参考系，结果自动保存为 `configs/calibration/lighthouse_config.json`。
- **何时需要标定／重标定**：
  1. 首次部署或当前项目尚无 `configs/calibration/lighthouse_config.json`（或指定 `--survive-configfile`）；
  2. 任一基站位置/朝向变化（含三脚架或支架被碰歪）、增减基站或更换使用场地；
  3. 配置文件损坏、丢失，或静止位姿出现明显倾斜与漂移。

> **重标定必读**：
> - 重新标定基站前，必须先**备份或删除旧的 `configs/calibration/lighthouse_config.json`**。
> - 当 `configs/calibration/umi/local/` 下存在 `desk.frame` 或 `session.yaml` 时，`handumi visualize` 与 `handumi doctor` 会自动将 `globalscenesolver` 设为 `0`（锁死场景）从而**无法重求解基站**（参见 [umi_capture.py](src/handumi/scripts/umi_capture.py) 与 [vive.py](src/handumi/tracking/vive.py)）。重标定基站前请先移走或删除旧的桌面标定文件。
> - 基站标定更新 `lighthouse_config.json` 后，原有桌面坐标系全部失效，**必须重新执行第 2.3.2 节 `vive-table` 或第 2.3.1 节 `verify-table` / `table`**。

#### 2.1.1 方式 A：未准备 `calibration.yaml` 时标定基站（适合首次装机）

将 Tracker 静止放置在所有待标定基站的共同无遮挡视野内，且鱼眼相机已接入、`configs/rig.yaml` 可用。

```bash
# 启动无桌面帧转换与无预览的 MCAP 待机模式以触发 libsurvive 基站求解
handumi mcap \
  --no-survive-frame \
  --no-preview
```

待终端不再输出 `等待有效 Vive Tracker 位姿...` 并进入 `[STANDBY]` 后，保持 Tracker 静止 **10–15 秒**，确认 `configs/calibration/lighthouse_config.json` 已生成或更新时间变化，且垂直抬起 Tracker 时世界坐标近似沿 `+Z` 增大后，按 `q` 或 `Ctrl+C` 取消退出（不会生成数据文件）。`handumi mcap` 参数定义见 [record_mcap.py](src/handumi/scripts/record_mcap.py)：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `-o` / `--output` | 指定输出 rosbag2 目录路径 | 输出目录 | 默认：`./outputs/camera_vivetracker_<年月日_时分秒>` |
| `--overwrite` | 输出目录已存在且非空时覆盖重建 | 行为控制项 | 默认关闭（目录非空时报错退出） |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--camera` | 选用 `rig.yaml` 中的相机条目名 | 输入值 | 默认：`recording.cameras[0]` |
| `--camera-device` | 覆盖相机设备编号或节点路径 | 输入值 | 默认：读取 `rig.yaml`（如 `0`、`/dev/video0`） |
| `--width` / `--height` / `--fps` / `--fourcc` | 覆盖相机宽、高、帧率与像素格式 | 输入值 | 默认：读取 `rig.yaml`（回退 `1920`、`1080`、`30`、`MJPG`） |
| `--jpeg-quality` | 设置图像 JPEG 压缩质量 | 输入值 | 默认：`95`；支持：`1`–`100` 整数 |
| `--tracker-serial` | 指定 Vive Tracker 序列号 | 输入值 | 默认：自动绑定唯一接入设备 |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：读取 `rig.yaml` 或 `configs/calibration/lighthouse_config.json` |
| `--survive-frame` / `--no-survive-frame` | 显式指定或禁用 `desk.frame` 桌面坐标系转换（二者互斥） | 输入文件 / 行为控制项 | 存在默认 `desk.frame` 时自动加载；传 `--no-survive-frame` 禁用（用于保持 `globalscenesolver` 开启） |
| `--image-topic` / `--image-frame-id` | 压缩图像 topic 名称与 `header.frame_id` | 输出标识 | 默认：`/camera/image_raw/compressed`、`camera` |
| `--pose-topic` / `--pose-frame-id` | 位姿 topic 名称与 `header.frame_id` | 输出标识 | 默认：`/tracker/pose`；加载 `desk.frame` 为 `table`，否则为 `vive_world` |
| `--duration` | 开始录制后自动停止时长（s） | 输入值 | 默认：不限时（手动按键停止）；支持：正数 |
| `--no-preview` | 关闭 Rerun 实时预览窗口 | 行为控制项 | 默认开启预览 |
| `--auto-start` | 跳过 `[STANDBY]` 待机等待立即开录 | 行为控制项 | 默认等待按键（非 TTY 自动跳过） |

#### 2.1.2 方式 B：已准备 `calibration.yaml` 时标定基站

须确认 `configs/calibration/umi/local/` 目录下无 `desk.frame` 与 `session.yaml`，且 Tracker 静止在基站共同视野内。若尚未完成第 2.4.2 节外参与时间偏移导入，使用 `visualize`（不要求 `time` 字段）；若已完成导入，可使用 `doctor`（参见 [umi_capture.py](src/handumi/scripts/umi_capture.py)）。

```bash
# 打开 Vive 实时预览以触发基站标定（仅校验几何配置，不要求已标定时间偏移）
handumi visualize \
  --device vive
```

等待 10–15 秒直到 `configs/calibration/lighthouse_config.json` 写入且三维位姿稳定后退出。`handumi visualize` 与 `handumi doctor` 共用以下运行时参数（参见 [umi_capture.py](src/handumi/scripts/umi_capture.py)）：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--device` | 选择使用的追踪设备后端 | 输入值 | 默认：`vive`；支持：`vive`（亦可在 `rig.yaml` 配置） |
| `--calibration` | 指定 UMI 标定配置文件 | 输入文件 | 默认：读取 `rig.yaml` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--session-calibration` | 显式指定 AprilGrid `session.yaml`（与 `--survive-frame` 互斥） | 输入文件 | 默认：自动探测或读 `rig.yaml` |
| `--survive-frame` | 显式指定三点法 `desk.frame`（与 `--session-calibration` 互斥） | 输入文件 | 默认：存在 `configs/calibration/umi/local/desk.frame` 时自动加载 |
| `--survive-configfile` | 指定 libsurvive 基站配置路径 | 输入文件 | 默认：读取 `rig.yaml` 或 `configs/calibration/lighthouse_config.json` |
| `--low-battery-percent` | Tracker 未充电低电量报警百分比阈值 | 输入值 | 默认：读取 `rig.yaml` 或 `15`；支持：`0`–`100` 整数（`0` 关闭） |
| `--tcp-axis-length-m` | Rerun 三维视图 TCP 坐标轴显示长度（m） | 输入值 | 默认：`0.08`；支持：正有限浮点数 |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--side` | 逻辑操作臂侧别 | 输入值 | 默认：`right`；支持：`right` |
| `--fps` | 同步采样帧率（Hz） | 输入值 | 默认：`30`；支持：`30` |
| `--gripper-hold-ms` | ArUco 短暂漏检沿用上帧开度的保持期限（ms） | 输入值 | 默认：`500`；支持：非负整数（`0` 关闭保持） |
| `--no-preview` | 关闭 Rerun 窗口（与 `--spatial-view` 互斥） | 行为控制项 | 默认开启预览 |
| `--spatial-view` | 在三维视图中于相机原点绘制视锥与 12 cm 示意去畸变画面（与 `--no-preview` 互斥） | 行为控制项 | 默认关闭 |

```bash
# 无界面运行 Vive 诊断以触发基站标定（要求已完成第 2.4.2 节外参与时间偏移导入）
handumi doctor \
  --device vive \
  --no-preview
```

等待 10–15 秒确认 `configs/calibration/lighthouse_config.json` 写入且输出 `synchronized=True` 后按 `Ctrl+C` 退出（支持参数与上方 `handumi visualize` 一致）。

### 2.2 准备几何与硬件标定配置（`calibration.yaml`）

HandUMI 使用单个 `calibration.yaml` 保存当前 Tracker、USB 相机与双 ArUco 夹爪参数，默认路径 `configs/calibration/umi/local/calibration.yaml`（`local/` 不纳入版本控制）。

```bash
# 创建本地标定目录
mkdir \
  -p \
  configs/calibration/umi/local
```

```bash
# 复制独立标定配置模板至本地配置路径
cp \
  configs/calibration/umi/example.yaml \
  configs/calibration/umi/local/calibration.yaml
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 源模板路径（位置参数 1） | 标定模板文件路径 | 输入文件 | 必填，无默认值 |
| 目标文件路径（位置参数 2） | 本地标定配置生成路径 | 输出文件 | 必填，无默认值 |

编辑 `configs/calibration/umi/local/calibration.yaml`，将示例值替换为实测硬件与标定结果（矩阵约定及推导见 [configs/calibration/umi/README.md](configs/calibration/umi/README.md)）：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `schema` | 标定配置格式版本号 | 输入值 | 必填，固定字符串 `"umi_calibration_v1"` |
| `camera_device` | USB 相机视频设备 ID 或稳定设备路径 | 输入值 | 必填，非负整数（如 `0` 对应 `/dev/video0`）或非空路径字符串（推荐 `/dev/v4l/by-path/...` 或 `/dev/v4l/by-id/...`） |
| `resolution` | 相机采集宽高 `[width, height]`（px） | 输入值 | 必填，2 个正整数列表 |
| `fps` | 相机采集帧率（Hz） | 输入值 | 默认：`30`；支持：正数 |
| `fourcc` | V4L2 四字符像素编码格式 | 输入值 | 默认：`"MJPG"`；支持：4 字符编码串 |
| `intrinsics` | 鱼眼相机内参 `[fx, fy, cx, cy]`（px） | 输入值 | 必填，4 元列表且 `fx, fy > 0` |
| `distortion` | `equidistant` 鱼眼 4 畸变系数 `[k1, k2, k3, k4]` | 输入值 | 必填，4 元浮点数列表 |
| `tracker_camera` | 相机系到 Tracker 系 4×4 米制变换矩阵 $T_{\text{tracker}}^{\text{cam}}$ | 输入值 | 必填，4×4 合法 SE(3) 矩阵 |
| `tracker_tcp` | 示教 TCP 系到 Tracker 系 4×4 米制变换矩阵 $T_{\text{tracker}}^{\text{tcp}}$ | 输入值 | 必填，4×4 合法 SE(3) 矩阵 |
| `gripper.min_marker_dist_mm` | 夹爪全闭时双标记中心 3D 距离（mm） | 输入值 | 必填，非负数且 `< max_marker_dist_mm` |
| `gripper.max_marker_dist_mm` | 夹爪全开时双标记中心 3D 距离（mm） | 输入值 | 必填，大于 `min_marker_dist_mm` |
| `gripper.marker_size_mm` | ArUco 黑色外框边长（mm） | 输入值 | 必填，正浮点数 |
| `gripper.dictionary_name` | OpenCV ArUco 字典名称 | 输入值 | 必填，如 `"DICT_4X4_50"` |
| `gripper.left_finger_tag_id` | 左指 ArUco 标记 ID | 输入值 | 必填，整数且与右指不同 |
| `gripper.right_finger_tag_id` | 右指 ArUco 标记 ID | 输入值 | 必填，整数且与左指不同 |
| `gripper.crop_reference` | 可选像素裁剪框 `{left_x, top_y, right_x, bottom_y}` | 输入值 | 默认：未设置（使用全图）；设置时运行时四周外扩 50 px |
| `time` | 时间偏移标定绑定结果 | 输出字段 | 初始填 `null`；由第 2.4.2 节导入自动写入 |

若已通过外部鱼眼相机标定工具生成 `calib.yaml`（如放置在 `configs/calibration/umi/local/calib.yaml`，包含 `cam0.intrinsics`、`cam0.distortion_coeffs`、`cam0.resolution` 且 `cam0.distortion_model` 为 `fisheye` 或 `equidistant`），可直接使用导入命令自动填充 `calibration.yaml` 中的 `intrinsics`、`distortion` 与 `resolution` 并刷新 `geometry_digest`，避免手工抄录出错（命令实现见 [calibrate_import.py](src/handumi/scripts/calibrate_import.py)）：

```bash
# 从默认 configs/calibration/umi/local/calib.yaml 导入相机鱼眼内参、畸变系数与分辨率至 calibration.yaml
handumi calibrate import
```

```bash
# 从指定路径的 calib.yaml 导入相机标定内参至 calibration.yaml
handumi calibrate import \
  --input configs/calibration/umi/local/calib.yaml
```

导入成功会原子写回 `calibration.yaml` 并自动校验几何配置完整性；若导入导致内参或分辨率变化，旧的 `time` 绑定会被清空，随后需按第 2.4.2 节重新执行 `handumi calibrate umi import-tracker-camera`。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--input` / 位置参数 | 指定外部鱼眼相机标定文件（YAML/JSON）路径（二者互斥） | 输入文件 | 默认：`configs/calibration/umi/local/calib.yaml` |
| `--camera-key` | 指定标定文件中的相机节点键名 | 输入值 | 默认：优先读取 `cam0`，无 `cam0` 时兼容顶层扁平结构 |
| `--calibration` | 指定待填充的 UMI 标定配置文件路径 | 输入兼输出 | 默认：读取 `rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |

完成填写或日后变更分辨率、帧率、外参等任意硬件参数后，执行校验命令；校验逻辑见 [calibrate_umi.py](src/handumi/scripts/calibrate_umi.py)：

```bash
# 仅校验 calibration.yaml 几何、相机与夹爪配置完整性（时间偏移导入前使用）
handumi calibrate umi verify \
  --geometry-only
```

校验通过后会打印实时计算的 `geometry_digest`；若日后修改几何项，旧时间偏移绑定和旧 AprilGrid 会话将自动失效，须重跑第 2.4.2 节。校验后可按第 3.2 节运行 `handumi visualize --device vive` 检查画面与双标签开度（0–1 归一化显示）。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--calibration` | 指定待校验的 UMI 标定文件路径 | 输入文件 | 默认：读取 `rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--session-calibration` | 关联的桌面会话文件路径 | 输入文件 | 默认：读取 `rig.yaml` 的 `umi.session_calibration` 或 `configs/calibration/umi/local/session.yaml` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：读取 `rig.yaml` 的 `umi.survive_configfile` 或 `configs/calibration/lighthouse_config.json` |
| `--geometry-only` | 仅校验几何与硬件项，不要求存在 `time` 字段 | 行为控制项 | 默认关闭（检查完整标定）；时间偏移导入前必传 |

### 2.3 桌面坐标系标定

以下两种桌面标定方式均定义统一的右手桌面坐标系（`+X` 向右、`+Y` 朝桌内远离操作者、`+Z` 向上），但**互斥（二选一）**：

- **2.3.1 AprilGrid 标定板标定**：依赖已完成第 2.4.2 节外参与时间偏移导入的鱼眼相机与 `calibration.yaml`，生成 `configs/calibration/umi/local/session.yaml`；
- **2.3.2 Vive Tracker 三点法标定**：不依赖相机与标定板，仅需完成第 2.1 节基站标定，生成 `configs/calibration/umi/local/desk.frame` 并在 `libhandumi_survive.so` 底层直接转换坐标。

> **互斥警告**：默认路径下的 `configs/calibration/umi/local/desk.frame` 与 `configs/calibration/umi/local/session.yaml` 仅保留其中之一；若两者同时存在且命令未显式传入 `--survive-frame` 或 `--session-calibration`，运行将直接报错。

#### 2.3.1 AprilGrid 标定板标定

本节需先完成第 2.2 节与第 2.4.2 节外参与时间偏移导入。使用固定规格 6×6 AprilGrid（`tag36h11`、边长 55 mm、间距/边长比 0.3）平放固定于桌面：IDs `0–5` 位于靠操作者一侧从左到右，ID `6` 在 ID `0` 远侧，IDs `30–35` 在最远一行；原点为标签区域中心（不含白边）在桌面上的垂直投影。

实测标签印刷平面距真实桌面的高度（含垫片与底板；直接贴桌面填 `0`），并替换命令中的示例高度 `0.0082`。

```bash
# 采集 15 个停稳视角并求解桌面坐标系，写入 session.yaml
handumi calibrate umi table \
  --board-height-m 0.0082
```

- **采集要求**：预热 5 秒后开始采集，依次停稳于 **15 个独立视角**（相对已完成视角平移 ≥ 5 cm 或旋转 ≥ 10°，每视角稳定约 0.3 秒收满 15 帧、允许抖动 ≤ 5 mm / 1.5°、单帧至少识别 6 个标签且重投影中位数 ≤ 1 px / P95 ≤ 2 px）；无须夹爪标签同时可见。
- **验收标准与产物**：收满 15 个视角（≥ 225 帧）后自动求解，要求平移闭环 RMS ≤ 8 mm、旋转 RMS ≤ 1°、原图重投影中位数 ≤ 3 px / P95 ≤ 10 px；成功写入 `session.yaml`（失败保留旧文件），并在 `configs/calibration/umi/local/table-diagnostics/` 下保存 `report.json`、`frames.jsonl`、`observations.json`、`tracker.jsonl` 及低标签帧 `images/`。Rerun 状态显示 `CAPTURING` 或 `CURRENT VIEW COMPLETE` 及 `Completed views: N/15`。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--board-height-m` | 标签印刷平面高出真实桌面的垂直高度（m） | 输入值 | `table` 必填（无默认）；非负有限浮点数（如 `0`、`0.0082`） |
| `--calibration` | 指定 UMI 几何与时间标定文件路径 | 输入文件 | 默认：`rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--session-calibration` | 指定输出桌面会话文件路径 | 输出文件 | 默认：`rig.yaml` 的 `umi.session_calibration` 或 `configs/calibration/umi/local/session.yaml` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：`configs/calibration/lighthouse_config.json` |
| `--capture-output` | 额外导出桌面观测 JSON 路径 | 输出文件 | 默认：未设置（仅保留于诊断目录） |
| `--no-preview` | 关闭采集期间 Rerun 实时预览窗口 | 行为控制项 | 默认开启预览 |
| `--stationary` | 兼容旧版停稳参数标志 | 行为控制项 | `table` 默认已启用停稳采集，无需传入；且忽略 `--duration` |

求解成功后，必须执行独立验证且通过后方可用于正式录制；验证失败或中断会阻止使用该会话，重新验证通过可恢复。

```bash
# 对已保存的 session.yaml 进行独立多视角验证
handumi calibrate umi verify-table \
  --stationary \
  --duration 60
```

保持标定板原位不动，缓慢移动覆盖至少 4 个不同视角（总计 ≥ 30 帧），通过阈值（RMS ≤ 8 mm / 1°、重投影中位数 ≤ 3 px / P95 ≤ 10 px）后即可移走标定板。若日后基站移动或 `lighthouse_config.json` 变化，须将板放回原位重跑 `verify-table`，失败时需重跑 `table` 与 `verify-table` 并更换录制目录。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--duration` | 验证阶段采集持续时长（s） | 输入值 | 默认：`30`；支持：正浮点数（示例为 `60`） |
| `--stationary` | 启用每视角 15 帧的停稳采集约束 | 行为控制项 | `verify-table` 默认关闭（连续采集） |
| `--calibration` | 指定 UMI 标定文件路径 | 输入文件 | 同 `table` |
| `--session-calibration` | 指定待验证的桌面会话文件路径 | 输入兼输出（更新验证状态） | 同 `table` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：`configs/calibration/lighthouse_config.json` |
| `--capture-output` | 额外导出验证观测 JSON 路径 | 输出文件 | 默认：未设置 |
| `--no-preview` | 关闭 Rerun 实时预览窗口 | 行为控制项 | 默认开启预览 |

#### 2.3.2 Vive Tracker 三点法标定

本方式仅需已完成第 2.1 节 Lighthouse 基站标定，无需相机、`calibration.yaml` 与标定板；若此前曾生成 `session.yaml`，切换前须删除旧 `session.yaml` 或在运行时显式传入 `--survive-frame`。

![桌面标定俯视图和侧视图。O 在左前侧，从 O 向右取 X，朝桌内取 Y，正 Z 朝上。h 为 Tracker 到桌面的垂直距离。](docs/images/desk_frame_calibration.svg)

1. **桌面贴点**：在平整桌面贴出 `O`（左前原点）、`X`（平行桌前边向右，例如 40 cm，定 `+X`）与 `Y`（朝桌内，例如用直角尺垂直 `O→X` 量出 40 cm，定 `+Y` 一侧），三点须不共线且处于基站视野内。
2. **高度配置**：UMI 放平至桌面时，Tracker 底部距桌面固定高度为 `h = 178 mm`（`0.178 m`），已在 `configs/rig.yaml`（模板见 [configs/rig.example.yaml](configs/rig.example.yaml)）的 `umi` 段配置。`rig.yaml` 相关配置项如下：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `umi.vive_table_height_m` | UMI 放平时 Tracker 底部距桌面的垂直高度（m） | 输入值 | 本机配置：`0.178`；未配置时回退 `0`；支持：有限浮点数 |
| `umi.survive_frame` | 默认读取或保存的三点法 `desk.frame` 路径 | 输入/输出文件 | 默认：未设置（使用 `configs/calibration/umi/local/desk.frame`） |
| `umi.survive_configfile` | 默认 libsurvive 基站配置路径 | 输入文件 | 默认：未设置（使用 `configs/calibration/lighthouse_config.json`） |

```bash
# 按 O -> X -> Y 顺序交互采集三点并保存 desk.frame
handumi calibrate umi vive-table
```

若使用裸机 Tracker、更换治具或需指定输出路径，可通过命令行覆盖（优先级：`--frame-height` > `rig.yaml` 中的 `umi.vive_table_height_m` > `0`，详见 [\_umi_session.py](src/handumi/scripts/_umi_session.py)）：

```bash
# 使用自定义离桌高度与输出路径采集桌面三点
handumi calibrate umi vive-table \
  --frame-height 0.012 \
  --output configs/calibration/umi/local/desk.frame
```

执行后按提示依次将 UMI 放平并使 Tracker 垂直投影对准 `O → X → Y`（三次摆放朝向保持一致），放稳按回车采集约 1 秒均值；三点完成后原子写入 `desk.frame`（一行 7 个数值 `x y z qw qx qy qz`，兼容 `libsurvive` `vive-tracker-demo`）。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--frame-height` | 覆盖采样时 Tracker 原点高出桌面的高度（m） | 输入值 | 默认：读取 `rig.yaml`（`0.178`），未配置为 `0`；支持：浮点数 |
| `--output` | 指定生成的 `desk.frame` 保存路径 | 输出文件 | 默认：读取 `umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：`configs/calibration/lighthouse_config.json` |

```bash
# 加载 desk.frame 并实时打印桌面坐标系位姿以供人工放回三点核对
handumi calibrate umi verify-vive-table
```

将 UMI 放平放回 `O`、`X`、`Y` 标记处：若取 40 cm 正交标记且 `h = 0.178 m`，终端输出的 `x_m,y_m,z_m` 应分别接近 `(0, 0, 0.178)`、`(0.40, 0, 0.178)`、`(0, 0.40, 0.178)`，垂直抬起时 `z_m` 增大；核对无误后按 `Ctrl+C` 退出。桌子移动需重跑 `vive-table`；基站移动或 `lighthouse_config.json` 变化需先按第 2.1 节重标定基站再重采三点。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--survive-frame` | 指定待核对的 `desk.frame` 文件路径 | 输入文件 | 默认：读取 `umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--frame-height` | 仅用于终端提示参考放平高度 `h`（m） | 输入值 | 默认：读取 `rig.yaml`（`0.178`），未配置为 `0` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径 | 输入文件 | 默认：`configs/calibration/lighthouse_config.json` |

### 2.4 Vive Tracker 和相机标定

#### 2.4.1 mcap 数据采集

完成第 1.2 节与第 2.1 节后可执行 `handumi mcap` 同步采集单相机 JPEG 压缩图像与高频原生 Vive Tracker 位姿为 ROS2 MCAP rosbag2 目录。存在 `desk.frame` 时默认加载并输出桌面位姿（`pose_frame_id` 默认 `table`），否则输出世界坐标（默认 `vive_world`）；采集相机–Tracker 标定数据时需保持标定板在视野内并做充分变速平移与多轴旋转。

```bash
# 交互模式启动预览与待机，按 Space/Enter 启停录制至默认输出目录
handumi mcap
```

```bash
# 非交互无图形界面录制 30 秒 MCAP 并跳过桌面帧转换
handumi mcap \
  -o outputs/calib-mcap \
  --overwrite \
  --no-survive-frame \
  --no-preview \
  --auto-start \
  --duration 30
```

- **终端与预览操作**：默认打开 Rerun 窗口（`Camera`、`Vive Tracker`、`MCAP 采集状态`），终端先进入 `[STANDBY]`；按 `Space`/`Enter` 开始录制，`q`/`Esc`/`Ctrl+C` 取消退出（不写入文件）；录制中按 `Space`/`Enter`/`q`/`Ctrl+C` 停止写盘。传入 `--auto-start` 或非 TTY 环境下跳过待机立即开始录制。
- **输出格式**：生成标准 `rosbag2`（`storage_identifier: mcap`）目录，含 `<目录名>_0.mcap` 与 `metadata.yaml`，写入 `/camera/image_raw/compressed`（`sensor_msgs/msg/CompressedImage`）与 `/tracker/pose`（`geometry_msgs/msg/PoseStamped`）。完整参数表见第 2.1.1 节。

#### 2.4.2 Vive Tracker 和相机外参标定

完成外部标定后，将标定结果文件放置于 `configs/calibration/umi/local/tracker_camera.yaml`（`local/` 不纳入版本控制），文件包含以下两个字段：

- `tracker_camera`：外部手眼标定输出的 Tracker 到相机的 4×4 米制 SE(3) 变换矩阵 $T_{\text{cam}}^{\text{tracker}}$（即 Tracker 在相机坐标系下的位姿，$p_{\text{cam}} = T_{\text{cam}}^{\text{tracker}} \, p_{\text{tracker}}$）。导入命令 `import-tracker-camera` 默认自动求逆转换为 `calibration.yaml` 约定的 $T_{\text{tracker}}^{\text{cam}}$（$p_{\text{tracker}} = T_{\text{tracker}}^{\text{cam}} \, p_{\text{cam}}$）；若外部文件本身已是 $T_{\text{tracker}}^{\text{cam}}$，请附加 `--no-invert`；
- `time`：Vive Tracker 到相机的时间偏移（单位：秒），负数表示 Vive Tracker 时间戳早于相机同位姿时间戳（$t_{\text{tracker}} = t_{\text{cam}} + \text{time}$），与项目运行时的 `time.offset_s` 符号一致，直接导入无需取反。

完成第 2.2 节基础硬件配置后，执行导入命令将外参与时间偏移合并写入 `configs/calibration/umi/local/calibration.yaml`，并自动计算绑定 `geometry_digest`（无需额外执行原生时间标定；命令定义见 [calibrate_umi.py](src/handumi/scripts/calibrate_umi.py)）：

```bash
# 将外部 tracker_camera.yaml 中的外参（默认 T_cam_tracker 自动求逆为 T_tracker_cam）与时间偏移导入 calibration.yaml
handumi calibrate umi import-tracker-camera
```

导入成功会自动写入 `tracker_camera` 以及 `time`（含 `accepted: true`、`acceptance: external`、`offset_s` 与最新 `geometry_digest`）并完成完整性校验。若 `tracker_tcp` 由 `tracker_camera @ T_cam_tcp` 推算，或在导入后修改了 `calibration.yaml` 中任一硬件/几何字段，须同步更新后重新运行本导入命令以刷新摘要绑定。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--input` | 指定外部外参与时间标定 YAML 文件路径 | 输入文件 | 默认：`configs/calibration/umi/local/tracker_camera.yaml` |
| `--no-invert` | 若外部 `tracker_camera.yaml` 已是 $T_{\text{tracker}}^{\text{cam}}$，跳过默认的矩阵求逆 | 行为控制项 | 默认关闭（自动将 $T_{\text{cam}}^{\text{tracker}}$ 求逆为 $T_{\text{tracker}}^{\text{cam}}$） |
| `--calibration` | 指定待写入的 UMI 标定配置文件路径 | 输入兼输出 | 默认：读取 `rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |

导入完成后，可执行完整校验（不加 `--geometry-only`）确认外参、时间偏移与摘要绑定全部通过：

```bash
# 校验包含外参与时间偏移在内的完整 UMI 标定配置
handumi calibrate umi verify
```

`verify` 首次参数定义见第 2.2 节（此处省略 `--geometry-only` 以同时校验 `time` 字段与 `geometry_digest`）。

### 2.5 vivetracker到TCP标定

与相机固连的 UMI 夹爪左右指上贴有两枚 ArUco 标签（默认配置见 [gripper_aruco.yaml](configs/calibration/gripper_aruco.yaml)：`DICT_4X4_50`、边长 `16 mm`、左指 ID `48`、右指 ID `47`），标定流程按以下刚体链计算 Vive Tracker 到夹爪抓取中心（TCP）的外参（统一采用列向量右乘、米制 SE(3) 约定）：

1. 通过实时采集视频或离线视频 / ROS2 MCAP 观测两枚 ArUco 标签，估计双标签中心坐标系 `u_tag` 到相机坐标系的变换 $T_{\text{cam}}^{\text{u\_tag}}$（原点为两标签中心中点，`+X` 由左指指向右指，`+Z` 指出标签正面朝向相机，`+Y = Z × X` 指向 TCP）；
2. 结合 [T_u_tag_tcp.yaml](configs/calibration/T_u_tag_tcp.yaml) 中 TCP 在双 tag 坐标系 `u_tag` 中的位姿 $T_{\text{u\_tag}}^{\text{tcp}}$，计算相机到 TCP 的外参：$T_{\text{cam}}^{\text{tcp}} = T_{\text{cam}}^{\text{u\_tag}} \, T_{\text{u\_tag}}^{\text{tcp}}$；
3. 结合第 2.4 节得到的 Vive Tracker 到相机外参 $T_{\text{tracker}}^{\text{cam}}$（默认取自 `calibration.yaml`，亦可通过 `--tracker-camera` 显式指定），计算 Vive Tracker 到 TCP 的外参：$T_{\text{tracker}}^{\text{tcp}} = T_{\text{tracker}}^{\text{cam}} \, T_{\text{cam}}^{\text{tcp}}$。

标定前请完成第 2.2 节相机内参/夹爪 ArUco 配置与第 2.4.2 节外参导入，保持左右指 ArUco 标签清晰无遮挡（实时采集仅使用 USB 相机，无需连接 Vive Tracker）。命令实现见 [calibrate_umi.py](src/handumi/scripts/calibrate_umi.py) 与 [umi_vive_tcp.py](src/handumi/calibration/umi_vive_tcp.py)：

```bash
# 打开相机实时采集双 ArUco 画面并输出 Vive Tracker 到 TCP 外参 YAML
handumi calibrate umi vive-tcp \
  --output configs/calibration/umi/local/tracker_tcp.yaml
```

若已录制离线视频文件（如 `.mp4` / `.avi`）或第 2.4.1 节采集的 ROS2 MCAP 目录 / `.mcap` 文件，可通过 `--input` 直接离线求解；如需同时将标定结果写入 `configs/calibration/umi/local/calibration.yaml` 并自动刷新 `geometry_digest` 与时间偏移摘要绑定，可附加 `--apply-calibration`：

```bash
# 从已有 MCAP 录包离线标定并同步更新 calibration.yaml 中的 tracker_tcp
handumi calibrate umi vive-tcp \
  --input outputs/calib-mcap \
  --output configs/calibration/umi/local/tracker_tcp.yaml \
  --apply-calibration
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--output` | 指定输出的 Vive Tracker 到 TCP 外参 YAML 文件路径 | 输出文件 | 默认：`configs/calibration/umi/local/tracker_tcp.yaml` |
| `--input` | 可选离线视频文件、`.mcap` 文件或 rosbag2 目录路径；省略时打开相机实时采集 | 输入文件/目录 | 默认：未设置（实时采集相机画面） |
| `--u-tag-tcp` | 指定双 tag 坐标系 `u_tag` 到 TCP 的外参 YAML 文件路径 | 输入文件 | 默认：`configs/calibration/T_u_tag_tcp.yaml` |
| `--aruco-config` | 指定夹爪双 ArUco 标签定义 YAML 文件路径（字典、标签尺寸与左右指 ID） | 输入文件 | 默认：`configs/calibration/gripper_aruco.yaml` |
| `--tracker-camera` | 可选外部 `tracker_camera.yaml` 路径（默认按 $T_{\text{cam}}^{\text{tracker}}$ 自动求逆转换为 $T_{\text{tracker}}^{\text{cam}}$）；省略时使用 `calibration.yaml` 中的 `tracker_camera` | 输入文件 | 默认：未设置（读取 `calibration.yaml`） |
| `--no-invert` | 配合 `--tracker-camera` 使用：若外部文件已是 $T_{\text{tracker}}^{\text{cam}}$，跳过默认求逆 | 行为控制项 | 默认关闭 |
| `--calibration` | 指定读取相机内参/ArUco 参数（及 `--apply-calibration` 写回目标）的 UMI 标定文件 | 输入（加开关时兼输出） | 默认：读取 `rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--rig-config` | 指定 rig 配置文件路径 | 输入文件 | 默认：`configs/rig.yaml` |
| `--duration` | 实时相机采集持续时长（s，仅未传 `--input` 时生效） | 输入值 | 默认：`5`；支持：正有限浮点数 |
| `--min-frames` | 求解所需的最少有效内点双 tag 观测帧数 | 输入值 | 默认：`10`；支持：正整数 |
| `--max-frames` | 有效观测帧数上限（达到后提前结束采集或离线遍历） | 输入值 | 默认：不限；支持：`>= --min-frames` 的正整数 |
| `--frame-stride` | 离线视频或 MCAP 输入的抽帧步长 | 输入值 | 默认：`1`（逐帧处理）；支持：正整数 |
| `--image-topic` | 离线 MCAP 输入读取的压缩图像 topic 名称 | 输入标识 | 默认：`/camera/image_raw/compressed` |
| `--no-preview` | 实时采集时关闭 Rerun 双标签与 `u_tag` 坐标轴预览窗口 | 行为控制项 | 默认开启预览 |
| `--apply-calibration` | 将求解得到的 `tracker_tcp` 同步写回 `calibration.yaml` 并自动刷新摘要绑定 | 行为控制项 | 默认关闭（仅写 `--output`） |

- **输出内容与质量核对**：输出 YAML（`schema: umi_vive_tcp_v1`）包含最终 `tracker_tcp` 以及中间变换 `camera_tcp`、`camera_u_tag`、`u_tag_tcp`、`tracker_camera` 与质量指标 `metrics`（总帧数、有效帧数、内点帧数、平移/旋转 RMS、双标签中心间距均值与标准差、两标签法向夹角中位数、鱼眼重投影中位数/P95）。实时预览采用左右双栏布局：左栏在 2D 相机画面上同步叠加 `u_tag` 与标定 `TCP` 三轴（红=`+X`、绿=`+Y`、蓝=`+Z`）及青色 `u_tag → TCP` 连线；右栏在 3D 视图中以 Tracker 为原点显示 `Tracker`、`Camera`、`u_tag` 与最终标定 `TCP` 坐标系，便于现场核对位置与朝向。
- **应用与核验**：使用 `--apply-calibration` 写回 `calibration.yaml`（或在未更改 `tracker_camera` 且原时间已绑定时自动刷新 `time.geometry_digest`）后，可执行第 2.4.2 节的 `handumi calibrate umi verify` 与第 3.2 节的 `handumi visualize --device vive --spatial-view` 检查三维视图中 Tracker、Camera 与 TCP 的相对位姿。

### 2.6 手眼标定

使用独立 ROS 2 工作区 `hand_eye_calibration_mcap` 标定 RM75 腕部相机与末端法兰（Link7）之间的外参。将 AprilGrid 固定在工作台上，采集不同机械臂姿态下的腕部图像和法兰位姿。标定包默认使用 6×6 AprilGrid，标签边长 55 mm。

**实机采集。** 首次使用时按标定项目 README 第 1.2 节构建工作区。以下假设两个仓库位于同一父目录。在两个 Bash 终端分别从 HandUMI 根目录执行：

```bash
cd ../hand_eye_calibration_mcap
source /opt/ros/humble/setup.bash
source .venv-numpy1/bin/activate
source install/setup.bash
```

在终端一启动设备并保持运行。将机械臂驱动配置和腕部相机路径替换为本机值：

```bash
ros2 launch hand_eye_calibration_macpdata hardware.launch.py \
  arm_config:=/path/to/rm_75_config.yaml \
  wrist_video_device:=/dev/v4l/by-path/实际端口-video-index0
```

在终端二确认板型、相机内参和实测运动围栏 `keepout.local.yaml`，再启动采集。将 `camera_config` 替换为这台腕部相机的鱼眼内参文件：

```bash
export DATASET_ROOT="$PWD/dataset"
ros2 run hand_eye_calibration_macpdata keyboard_hand_eye_capture --ros-args \
  -p camera_config:=/path/to/EndEffectorCalib.yaml \
  -p keepout_config:="$PWD/keepout.local.yaml"
```

示教到能看清标定板的位置，待机械臂静止后按 `r` 保存参考位并将夹爪调至设定开度。按 `a` 开始自动采集，空格可暂停。采满后等待 MCAP 写入和求解完成，新会话的外参保存在 `dataset/hand_eye/session_<时间戳>/hand_eye_result/T_cam_end.yaml`。

**查看或复算已有会话。** 在已加载上述环境的标定工作区中，将 `<时间戳>` 换成本次采集的会话时间戳。以下命令读取本机外参，并从同一 MCAP 离线求解到新目录。

```bash
session="dataset/hand_eye/session_<时间戳>"
cat "$session/hand_eye_result/T_cam_end.yaml"

ros2 run hand_eye_calibration_macpdata export_hand_eye_dataset \
  --input "$session" \
  --output "$session/hand_eye_recomputed"
```

下方是合成示例。`T_cam_hand` 将 Link7 坐标系中的点变换到相机光学坐标系，平移单位为米。示例中，法兰原点在相机系的位置为 `[0.02, 0, 0.05]`，法兰的 +X 指向相机的 +Y。实机使用本次会话生成的外参，同目录的 `hand_eye_result.yaml` 提供逆变换 `T_flange_cam` 和逐样本重投影误差。

```yaml
# 合成示例，Link7 → 腕相机光学系，平移单位为米。
cam0:
  T_cam_hand:
    - [0, -1, 0, 0.02]
    - [1,  0, 0, 0]
    - [0,  0, 1, 0.05]
    - [0, 0, 0, 1]
```

### 2.7 机械臂基坐标系到桌面坐标系的标定

本节测量 `T_table_base`，将 RM75B 控制器基坐标系中的点转换到录制示教时的桌面坐标系，保留底座的实际高度和倾斜。准备原示教的 `desk.frame`、第 2.4 节的手持相机与 Tracker 标定、第 2.6 节的腕相机内外参。从 HandUMI 仓库根目录操作。手持端和腕部可先后采集，期间保持底座、桌面基准和标签固定。[摆位示意与计算公式](docs/source/physical_robots/rm75b_table_base_calibration.md)

#### 2.7.1 布置标签并创建会话目录

在 `configs/rig.yaml` 的 `deployment.lab` 填写本实验室标识。用 ID 0 定义地图，将求解标签沿桌面两个方向分散布置，使相邻手持视角能通过共同标签连到 ID 0。留出 ID 1 作独立验收。若 ID 1 靠近 ID 0，再留出一枚远端标签。

```bash
# 设置本次标定的会话路径
session="$PWD/outputs/rm75b-table-01"
# 创建会话目录
mkdir \
  -p \
  "$session"
```

#### 2.7.2 录制手持相机图像和 Tracker 位姿

```bash
# 用原示教的桌面坐标系录制手持端 MCAP
handumi mcap \
  --survive-frame configs/calibration/umi/local/desk.frame \
  -o "$session/umi"
```

在终端按空格或回车开始录制。移动手持相机，在正上方、左、右、前、后及不同高度的斜上方分别停稳，尽量让多枚标签的四角同时清晰入镜。ID 0（地图锚点）和 ID 1（独立验收）建议各覆盖约六个视角，其余登记的求解和验收标签也应从多个不同位置拍清。同一次停稳可为画面中的多枚标签各提供一个视角。全部采完后再按空格或回车保存。离线求解时，程序按已标定的时间偏移插值 Tracker 位姿并自动选帧。录制参数见第 2.1.1 节。

#### 2.7.3 填写会话配置和验收容差

将下例保存为 `$session/config.yaml`。将路径替换为实际路径，可用绝对路径或相对于会话目录的路径。逐枚测量标签边长，并测量 ID 0 与 ID 1 的中心距。在查看验收数据前，根据夹持余量、碗口净空和悬停高度确定两区容差。示例中的尺寸和容差均须替换。[配置读取与校验](src/handumi/scripts/calibrate_robot_table.py)

```yaml
umi_mcap: umi
desk_frame: ../../configs/calibration/umi/local/desk.frame
umi_calibration: ../../configs/calibration/umi/local/calibration.yaml
wrist_intrinsics: /path/to/EndEffectorCalib.yaml
hand_eye: /path/to/hand_eye_result/T_cam_end.yaml
tag_family: tag36h11
tags:
  0: {size_m: 0.055, role: fit}
  2: {size_m: 0.055, role: fit}
  3: {size_m: 0.055, role: fit}
  1: {size_m: 0.055, role: holdout}
center_distance_m: 0.280
limits_mm:
  grasp: {horizontal: 5, height: 3}
  place: {horizontal: 4, height: 2}
robot_world_from_base:
  - [1, 0, 0, 0]
  - [0, 1, 0, 0]
  - [0, 0, 1, 0]
  - [0, 0, 0, 1]
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `umi_mcap` | 手持端录制数据 | 输入路径 | 必填，本例为会话内的 `umi` 目录 |
| `desk_frame` | 原示教的桌面坐标系 | 输入文件 | 必填，使用录制时的 `desk.frame` |
| `umi_calibration` | 手持相机与 Tracker 标定 | 输入文件 | 必填，第 2.4 节的标定 YAML |
| `wrist_intrinsics` | 腕相机内参 | 输入文件 | 必填，须匹配原始 JPEG 流及其分辨率 |
| `hand_eye` | 腕相机手眼外参，按字段识别方向 | 输入文件 | 必填，第 2.6 节的 `T_cam_end.yaml` 或 `hand_eye_result.yaml` |
| `tag_family` | 选择与实物一致的标签族 | 输入值 | 必填，支持 `tag16h5`、`tag25h9`、`tag36h10`、`tag36h11` |
| `tags` | 按非负整数 ID 登记实测边长和用途 | 输入值 | 必填，`size_m` 为正数（米），`role` 为 `fit` 或 `holdout`。ID 0 须为 `fit`，ID 1 须为 `holdout` |
| `center_distance_m` | ID 0 与 ID 1 的实测中心距 | 输入值 | 必填，正数（米） |
| `limits_mm` | 分别设置抓取区（`grasp`）与放置区（`place`）的容差 | 输入值 | 两区均须填写 `horizontal` 和 `height`，均为正数（毫米） |
| `robot_world_from_base` | 从 SDK 基坐标系到模型根坐标系的变换 | 输入值 | 必填，4×4 刚体变换矩阵。确认两系重合时填单位阵，有安装偏移时填已知的 `T_robotWorld_base` |

#### 2.7.4 采集腕部求解姿态和独立验收姿态

按第 2.6 节启动 `hardware.launch.py`。另开终端，加载该节的 ROS 2 Humble、Python 3.10 虚拟环境和工作区，从 HandUMI 根目录运行采集脚本。[腕部采集脚本](tools/capture_rm75b_table.py)

```bash
# 启动腕相机与 RM75B 法兰位姿采集
python tools/capture_rm75b_table.py \
  --session "$PWD/outputs/rm75b-table-01"
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--session` | 指定本次会话，保存腕图、法兰回读及失败记录 | 输出目录 | 必填，使用第 2.7.1 节创建的目录 |

每次手动摆到新姿态，停稳约一秒后输入组号并回车，直到该次取图结束都保持静止。

- **求解组**用 `R01` 至 `R06` 采集俯视、四向斜视及不同高度的样本。
- **验收组**用新姿态拍到留出标签。在抓取区分别输入 `V01 grasp`、`V02 grasp`，在放置区分别输入 `V03 place`、`V04 place`。全部采完后输入 `q`。

程序核对 `Base` 和 `Arm_Tip`，在两次法兰回读之间采集新图，以同一主机收到完整 JPEG 的时刻为图像时标。静止检查从首次查询前至少 0.5 秒持续到取图结束，各关节行程上限为 0.0001 rad，两次法兰回读的位置差和角度差上限分别为 1 mm 和 0.5°。原图和回读记录见 `wrist/<组号>/`，失败原因见 `wrist_failures.jsonl`。

#### 2.7.5 离线求解基座位姿

回到 HandUMI 的 Python 3.12 终端。后续命令在同一终端执行。

```bash
# 选择本次采集的会话目录
session="$PWD/outputs/rm75b-table-01"
# 求解基座在桌面系中的位姿
uv run handumi calibrate robot-table solve \
  --session "$session"
```

在会话目录的 `solution.json` 查看基座原点、轴向和标签地图。候选部署保存为 `candidate.yaml`，标记为 `verified: false`。配对、角点和剔除原因见会话中的观测报告。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--session` | 指定含 `config.yaml` 的会话目录 | 输入兼输出目录 | 必填 |
| `--rig-config` | 读取实验室标识 | 输入文件 | 默认 `configs/rig.yaml` |

#### 2.7.6 用留出标签验收求解结果

```bash
# 用独立腕部姿态核验抓取区和放置区误差
uv run handumi calibrate robot-table verify \
  --session "$session"
```

在 `verification.json` 中对照多标签解与 ID 0 基线的逐组误差，查看两区最大偏差及中心距与尺量值的差。腕侧 ID 0 有效观测不足时，基线为空。若根据留出结果调整了拟合，须重新采集独立验收姿态。验收通过后，使用本次生成的 `physical-template.yaml` 做实物复核。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--session` | 指定含 `config.yaml` 的会话目录 | 输入兼输出目录 | 必填 |
| `--rig-config` | 共用的 rig 配置选项，验收使用会话中的求解结果 | 输入文件 | 默认 `configs/rig.yaml` |

#### 2.7.7 实测抓取区和放置区偏差

```bash
# 复制本次验收的实测记录模板
cp \
  "$session/physical-template.yaml" \
  "$session/physical.yaml"
```

在两区分别用实际夹持中心对准标记，用量规复核高度。在 `physical.yaml` 的 `measurements_mm` 下分别填写 `grasp` 与 `place` 的实测值，保留模板中的 `verification_id`。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `horizontal` | 夹持中心到标记的水平距离 | 输入值 | 模板留空，填写非负数（毫米） |
| `height` | 实测高度减去目标高度 | 输入值 | 模板留空，填写有符号数值（毫米） |

#### 2.7.8 发布本机部署标定

```bash
# 核验实测偏差并写入本机部署文件
uv run handumi calibrate robot-table publish \
  --session "$session" \
  --physical "$session/physical.yaml"
```

发布通过后，部署文件中的反向变换为 `robot_from_table = T_robotWorld_base @ inv(T_table_base)`，并标记为 `verified: true`。默认写入 `configs/calibration/table/local/rm75b.yaml`，也可由 rig 指定路径。验收失败会保留上一份部署。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--session` | 读取候选标定和本次验收报告 | 输入目录 | 必填 |
| `--physical` | 读取填写后的实物复核记录 | 输入文件 | 必填，使用本次验收的 YAML |
| `--rig-config` | 读取实验室标识和本机部署路径 | 输入文件 | 默认 `configs/rig.yaml` |

#### 2.7.9 用示教数据回放检查部署

```bash
# 按已发布的本机固定底座标定回放示教数据
uv run handumi replay \
  outputs/umi-demo \
  --robot rm75b \
  --deployment-profile local \
  --retarget-mode absolute-tcp \
  --base-placement fixed
```

将 `outputs/umi-demo` 替换为实际示教数据集路径。其余回放参数见第 4.3 节。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地原始数据集路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--robot` | 目标机器人模型名 | 输入值 | 默认：`"piper"`；支持：`EMBODIMENT_NAMES`（本流程用 `rm75b`） |
| `--deployment-profile` | 桌面摆放配置来源 | 输入值 | 默认：`"auto"`；支持：`auto`、`local`、`sim` |
| `--retarget-mode` | 重定向求解模式 | 输入值 | 默认：`"auto"`；支持：`auto`、`local-relative`、`anchored`、`absolute-table`、`absolute-tcp` |
| `--base-placement` | 机器人底座摆放策略（`dataset-xy-yaw` 仅限 `absolute-tcp` + `rm75b`） | 输入值 | 默认：`"auto"`；支持：`auto`、`fixed`、`episode-xy`、`dataset-xy-yaw` |

## 3 诊断、电量报警与录制

本节命令共用共享运行时（[umi_capture.py](src/handumi/scripts/umi_capture.py)）。Rerun 面板需系统已安装中文字体（如 Noto Sans CJK）以免显示方框，若提示 SDK 版本问题可执行 `uv sync --inexact --locked`。三维视图按红=X、绿=Y、蓝=Z 绘制坐标系（`Table`/`libsurvive`、黄色 `Tracker`、浅蓝 `Camera` 轴长 6 cm、青色 `TCP` 默认 8 cm）。

### 3.1 设备诊断

诊断命令要求 `calibration.yaml` 已完成几何配置与第 2.4.2 节外参与时间偏移导入；无桌面标定时仍可运行（显示 `libsurvive` 世界坐标）。

```bash
# 无预览运行 Vive 设备连通性、Tracker 电量、ArUco 检测与同步诊断
handumi doctor \
  --device vive \
  --no-preview
```

终端输出 `Tracker=...; Battery=XX%; ArUco=...; synchronized=...`。若 Tracker 未充电且电量严格低于报警阈值（默认 `15%`），终端输出高亮警告并响铃 `\a`，持续低电每 30 秒或电量下降时再次提醒（仅告警不阻断）。支持的参数与第 2.1.2 节一致。

### 3.2 实时预览与低电量报警

预览模式可在时间标定前使用，无桌面标定时在 `libsurvive` 世界坐标下显示；可通过临时调高阈值现场验证低电量报警：

```bash
# 打开 Vive 实时 Rerun 预览并临时将低电量报警阈值设为 99% 验证报警
handumi visualize \
  --device vive \
  --low-battery-percent 99
```

如需检查相机与 Tracker 的空间安装关系，可改传 `--spatial-view`；支持参数见第 2.1.2 节。

### 3.3 数据集录制与续录

正式录制在打开设备前严格检查已完成且有效的桌面标定（`desk.frame` 或已通过 `verify-table` 的 `session.yaml`；二者默认路径同时存在时报错）。请先在测试采集时分别录制静止、平移旋转和夹爪开合片段并确认 TCP 贴近桌面时高度接近 `0` 后再批量采集。

```bash
# 打开 Rerun 预览并录制 Vive UMI 数据集
handumi record \
  --device vive \
  --output-dir outputs/umi-demo \
  --repo-id local/umi-demo \
  --task 'Pick and place'
```

- **终端按键**：`Space` 开始录制 / 再次按下保存当前段；`Esc` 录制中取消当前段 / 待录时退出；`Ctrl+C` 取消当前段并退出。保存显示“已保存 N 段”前不可开录下一段。
- **质量与写入规则**：任一帧遇定位失效（Tracker/Camera/TCP 隐藏）、重复帧、同步超限或丢标超过 `--gripper-hold-ms` 时立即丢弃当前段并回到待录。成功保存后终端输出 `录制性能：` JSON（含 `capture_fps`、`save_total_s`、`codec` 等），数据集同步写入 30 Hz 图像、归一化夹爪开度、`observation.tracking.right_device_controller_pose`（`desk.frame` 下为桌面系，`session.yaml` 下为原始世界系）、`observation.state[7:14]` 与 `observation.tracking.right_tcp_pose`（均为桌面系 `[x,y,z,qx,qy,qz,qw]`）。
- **续录要求**：追加 `--resume` 时设备、几何/时间标定、桌面会话身份与数据列契约必须与原数据集一致；旧版缺少 TCP 列的或未标定数据集不可续录；重跑 `verify-table` 不改身份，重跑 `table` 会生成新身份须换新 `--output-dir`。

除第 2.1.2 节共用参数外，`handumi record` 还支持以下录制专属参数（参见 [umi_capture.py](src/handumi/scripts/umi_capture.py)）：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--output-dir` | 输出 LeRobot 数据集目录（`--resume` 时必填） | 输出目录（`--resume` 时输入兼输出） | 默认：`outputs/umi_record_<年月日时分秒>` |
| `--repo-id` | 写入数据集元数据的仓库标识 | 输出标识 | 默认：`"crystal/umi"` |
| `--task` | 写入每帧的任务描述文本 | 输入值 | 默认：`"pick and place"` |
| `--resume` | 在既有输出目录末尾追加录制新回合 | 行为控制项 | 默认关闭 |
| `--num-episodes` | 计划录制回合上限（达到后自动退出） | 输入值 | 默认：`0`（不限回合数，手动退出）；支持：非负整数 |
| `--encoder` | 独立进程视频编码策略；`gpu` 无硬编时直接报错，`auto` 回退软件编码 | 行为控制项 | 默认：`auto`；支持：`auto`、`cpu`、`gpu` |
| `--overwrite` | 非 `--resume` 时遇到已有目录是否删除重建 | 行为控制项 | 默认：`true`；支持：`true`、`false`（`false` 时目录存在报错） |
| `--dry-run` | 仅打印录制计划，不启动 Rerun、连接硬件或修改目录 | 行为控制项 | 默认关闭 |

### 3.4 视频编码基准测试

在无硬件占用下使用合成 1080p@30 画面评估软/硬流式编码耗时（不可替代实机验收）：

```bash
# 运行独立进程视频编码性能基准测试并输出报告
.venv/bin/python -m handumi.scripts.benchmark_vive_encoding \
  --output-dir outputs/vive-encoding-benchmark
```

要求 `--output-dir` 事先不存在，完成后在其中输出 `report.json` 与 `report.txt`。参数定义见 [benchmark_vive_encoding.py](src/handumi/scripts/benchmark_vive_encoding.py)。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--output-dir` | 基准测试结果输出目录（须不存在） | 输出目录 | 必填，无默认值 |
| `--modes` | 测量的编码方案列表 | 输入值 | 默认：`legacy cpu auto`；支持多选：`legacy`、`cpu`、`auto` |
| `--width` / `--height` | 合成测试图像宽高（px） | 输入值 | 默认：`1920` / `1080`；支持：正整数 |
| `--fps` | 合成视频帧率（Hz） | 输入值 | 默认：`30`；支持：正整数 |
| `--frames` | 每轮正式测量帧数 | 输入值 | 默认：`900`；支持：正整数 |
| `--warmup-frames` | 预热阶段帧数 | 输入值 | 默认：`60`；支持：正整数 |
| `--runs` | 每种方案重复测量次数 | 输入值 | 默认：`3`；支持：正整数 |

## 4 数据检查

### 4.1 录制质量检查

```bash
# 对录制原始数据集执行离线跟踪、同步与健康检查
handumi validate \
  outputs/umi-demo
```

结果写入 `outputs/umi-demo/meta/handumi_quality.json`；若存在异常请先排查后重检，第 5.1 节 TCP 导出将自动跳过 `rejected` 段。参数定义见 [validate.py](src/handumi/scripts/validate.py)。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地数据集目录路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--episodes` | 逗号分隔的指定检查回合索引 | 输入值 | 默认：`None`（检查全部回合） |
| `--jobs` | 并行评分工作进程数 | 输入值 | 默认：`None`（自动）；`1` 按顺序处理 |
| `--strict` | 任意回合被拒绝时以状态码 `2` 退出 | 行为控制项 | 默认关闭 |
| `--quality-config` | 质量检查阈值配置文件 | 输入文件 | 默认：`configs/quality.yaml` |
| `--report` | 自定义输出质量报告 JSON 路径 | 输出文件 | 默认：`DATASET/meta/handumi_quality.json` |
| `--source` | 待验证的特征列名 | 输入值 | 默认：`"observation.state"` |
| `--revision` | Hub 数据集修订分支或版本 | 输入值 | 默认：`"main"` |
| `--dry-run` | 仅打印校验计划，不加载数据 | 行为控制项 | 默认关闭 |
| `--help-advanced` | 显示高级选项帮助并退出 | 行为控制项 | 默认关闭 |

### 4.2 录制数据回放

录制生成的原始 LeRobot 数据集可通过 `handumi dataset viz` 在 Rerun 中同步回放相机画面、**独立的夹爪开合度面板**（`Gripper openness`，0–1 归一化曲线）以及 `state`、`action` 曲线（命令实现见 [visualize_dataset.py](src/handumi/scripts/visualize_dataset.py)）。不指定区间参数时默认加载整个数据集的所有回合，可通过 Rerun 左侧 Recordings 列表按回合切换查看；也可使用 `--start-episode` / `--end-episode` 指定闭区间 `[start, end]`：

```bash
# 默认加载数据集下全部回合，在 Rerun 中按回合切换回放
handumi dataset viz \
  outputs/umi-demo \
  --repo-id crystal/umi

# 仅加载闭区间 [0, 10] 内的回合（共 11 个回合）
handumi dataset viz \
  outputs/umi-demo \
  --start-episode 0 \
  --end-episode 10 \
  --repo-id crystal/umi
```

Rerun 模式会先按回合生成完整的 `.rrd` 数据（本地 MP4 数据集在系统具备 `FFmpeg >= 5.1` 时使用无损视频直引实现秒级加载；在较旧 FFmpeg 如 Ubuntu 22.04 / Jetson 默认 FFmpeg 4.4 下会自动切换为多线程 JPEG 帧写入，确保 Rerun 正常解码显示），全部准备就绪后再一次性打开 Rerun 窗口或远程服务，且默认处于暂停状态，避免加载过程中因新回合到达而抢焦点或覆盖暂停状态。本地窗口会在前台等待关闭（或按 `Ctrl-C` 主动退出），退出后自动清理 `~/.cache/handumi/viz/` 下的临时会话缓存。

若在无桌面环境的远程机器（如 Jetson 无显示器）上查看，可追加 `--mode distant` 并在本地执行 `rerun rerun+http://<IP>:9876/proxy`（或浏览器访问 `http://<IP>:9090`），或追加 `--save --output-dir outputs/viz` 按回合导出 `.rrd` 文件后在本地用 `rerun outputs/viz/*.rrd` 打开；如需在 Viser 中以 3D 方式查看 TCP 轨迹与 RM75B 仿真运动，可去掉第 4.3 节 `handumi replay` 命令中的 `--headless`。

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地 LeRobot 数据集目录路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--start-episode` | 回放起始回合索引（0-based，含该回合） | 输入值 | 默认：`None`（不指定则从第 `0` 回合开始）；支持：非负整数 |
| `--end-episode` | 回放结束回合索引（0-based，含该回合） | 输入值 | 默认：`None`（不指定则加载至最后回合，超出总回合数时自动截断）；二者均不指定时加载全部回合 |
| `--repo-id` | 覆盖 Rerun 会话名与导出 `.rrd` 文件名使用的仓库标识 | 输入标识 | 默认：自动从本地目录推导（如 `local/<目录名>`），可显式传入 `crystal/umi` |
| `--revision` | Hub 数据集修订分支 | 输入值 | 默认：`"main"` |
| `--mode` | Rerun 查看模式（`local` 写完临时 `.rrd` 后前台打开窗口并清理缓存，`distant` 通过 Web/gRPC 托管临时 `.rrd`） | 行为控制项 | 默认：`local`；支持：`local`、`distant` |
| `--save` | 按回合导出 `.rrd` 文件至 `--output-dir` 而不启动本地窗口 | 行为控制项 | 默认关闭 |
| `--output-dir` | 启用 `--save` 时的 `.rrd` 保存目录 | 输出目录 | 默认：未设置 |
| `--display-mode` | 可视化后端选择（`foxglove` 仅支持单个回合回放） | 行为控制项 | 默认：`rerun`；支持：`rerun`、`foxglove` |
| `--web-port` / `--grpc-port` / `--host` | 远程 Rerun 或 Foxglove 服务端口与绑定地址 | 输入值 | 默认：`9090`（Foxglove 为 `8765`） / `9876` / `127.0.0.1` |
| `--display-compressed-images` | 回退逐帧解码并以 JPEG 压缩图像写入（本地 MP4 默认走无损视频直引，无需开启） | 行为控制项 | 默认关闭 |
| `--batch-size` / `--num-workers` | DataLoader 读取批大小与工作进程数 | 输入值 | 默认：`32` / `4` |
| `--tolerance-s` | 时间戳对齐容差（s） | 输入值 | 默认：`1e-4` |
| `--video-backend` | 视频解码后端 | 输入值 | 默认：`pyav`；支持：`pyav`、`torchcodec` |
| `--autoplay` / `--no-autoplay` | 控制加载完成后是否自动播放，对 Rerun 与 Foxglove 均生效 | 行为控制项 | 默认：Rerun 暂停、Foxglove 自动播放；支持显式覆盖 |

### 4.3 关节可达性与共享摆放检查

先完成第 4.1 节检查。下列命令为整个数据集搜索仿真用共享机器人底座摆放并验证每回合逐帧位置误差 ≤ 5 mm、旋转误差 ≤ 5° 与夹爪-连杆安全间距 ≥ 1 mm（不检查桌面/环境/连杆间碰撞及接触动力学）。

```bash
# 为全部回合无界面搜索仿真共享摆放并严格校验 IK 与碰撞
handumi replay \
  outputs/umi-demo \
  --robot rm75b \
  --deployment-profile sim \
  --retarget-mode absolute-tcp \
  --base-placement dataset-xy-yaw \
  --strict-ik \
  --headless \
  --prepare-mode all \
  --approach-seconds 0
```

至少一段通过后，共享摆放写入 `outputs/umi-demo/.handumi/base_placement/rm75b.yaml`（仅用于仿真，不可直接用于实体安装）。部分失败时命令仍返回非零退出码，但已保存摆放与通过段可用；若全部失败，先检查标定与动作范围；若需强行重搜共享摆放可加 `--refresh-base-placement`，仅重算轨迹缓存加 `--refresh-cache`；若单一摆放无法适配全部动作，改用第 5.3.3 节按回合搜索流程。常用与相关参数见 [replay_in_sim.py](src/handumi/scripts/replay/replay_in_sim.py)（完整专家项见 `--help-advanced`）：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地原始数据集路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--robot` | 目标机器人模型名 | 输入值 | 默认：`"piper"`；支持：`EMBODIMENT_NAMES`（本流程用 `rm75b`） |
| `--deployment-profile` | 桌面摆放配置来源 | 输入值 | 默认：`"auto"`；支持：`auto`、`local`、`sim` |
| `--retarget-mode` | 重定向求解模式 | 输入值 | 默认：`"auto"`；支持：`auto`、`local-relative`、`anchored`、`absolute-table`、`absolute-tcp` |
| `--base-placement` | 机器人底座摆放策略（`dataset-xy-yaw` 仅限 `absolute-tcp` + `rm75b`） | 输入值 | 默认：`"auto"`；支持：`auto`、`fixed`、`episode-xy`、`dataset-xy-yaw` |
| `--deployment-calibration` | 显式加载底座摆放 YAML（禁止与 `dataset-xy-yaw` 同用） | 输入文件 | 默认：`None` |
| `--refresh-base-placement` | 强制重新搜索并覆盖已保存的共享摆放 | 行为控制项 | 默认关闭；需搭配 `dataset-xy-yaw` |
| `--strict-ik` | IK 误差超限时直接判为失败而非仅告警 | 行为控制项 | 默认关闭 |
| `--headless` | 无 GUI 界面批量计算（不启动 Viser） | 行为控制项 | 默认开启 Viser 界面 |
| `--prepare-mode` | 回合缓存准备策略 | 输入值 | 默认：`"background"`；支持：`background`、`all`、`off` |
| `--prepare-workers` | 并发准备回合的工作进程数 | 输入值 | 默认：`8` |
| `--placement-workers` | 并发搜索摆放的工作进程数 | 输入值 | 默认：复用 `--prepare-workers`（`1` 禁用并行） |
| `--approach-seconds` | HOME 到首帧的平滑引导时长（s）；`0` 直接从首帧开始 | 输入值 | `absolute-tcp` + `rm75b` 默认 `0.0`，其余 `1.0` |
| `--cache-dir` / `--no-cache` / `--refresh-cache` | 回放轨迹缓存目录及读写模式 | 输入兼输出 / 行为控制项 | 默认开启缓存；`--no-cache` 与 `--refresh-cache` 互斥 |
| `--episode` | 初始预览回合索引（0-based） | 输入值 | 默认：`0` |
| `--scene` / `--clean-view` / `--hide-trajectories` | 渲染场景 XML、隐藏网格标签及隐藏 TCP 轨迹 | 输入值 / 行为控制项 | 默认：`None` / 关闭 / 关闭 |
| `--dry-run` | 仅打印回放与摆放计划，不加载数据 | 行为控制项 | 默认关闭 |

### 4.4 汇总 QA 结果

存在上述共享摆放文件后执行汇总分析：

```bash
# 复用录制质量报告并跳过方向检查，生成整合 QA 报告
handumi dataset qa \
  outputs/umi-demo \
  --robot rm75b \
  --deployment-profile sim \
  --skip-direction \
  --skip-validate
```

查看生成的 `outputs/umi-demo/meta/handumi_analysis.md`：
- `rejected`：不满足质量或回放要求，转换前须排除或修复重检；
- `review` / `flagged`：人工复核（动作正常可保留）；
- 全部可用执行第 **5.3.1 节（方案 A）**，需剔除部分回合执行第 **5.3.2 节（方案 B）**。

数据变更后须去掉 `--skip-validate` 重检；若接入了固定工作台摄像头且至少 3 段数据，可去掉 `--skip-direction` 启用方向检查。参数定义见 [qa_dataset.py](src/handumi/scripts/qa_dataset.py)：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地数据集路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--robot` | 纳入筛选检查的目标机器人（可重复传入） | 输入值 | 默认：`None`（跳过机器人筛选）；支持：`EMBODIMENT_NAMES` |
| `--deployment-profile` | 透传至筛选的摆放配置来源 | 输入值 | 默认：`"auto"`；支持：`auto`、`local`、`sim` |
| `--retarget-mode` | 透传至筛选的重定向模式 | 输入值 | 默认：`"auto"`；支持：`auto`、`local-relative`、`anchored`、`absolute-table`、`absolute-tcp` |
| `--base-placement` | 透传至筛选的底座摆放策略 | 输入值 | 默认：`"auto"`；支持：`auto`、`fixed`、`episode-xy`、`dataset-xy-yaw` |
| `--skip-validate` | 复用既有 `handumi_quality.json` 跳过重算 | 行为控制项 | 默认关闭 |
| `--skip-direction` | 跳过示教方向反向检查 | 行为控制项 | 默认关闭 |
| `--jobs` | 透传给质量检查与筛选的并发进程数 | 输入值 | 默认：`None` |
| `--deployment-calibration` / `--controller-tcp-calibration` / `--robot-tcp-calibration` | 覆盖摆放或 TCP 标定 YAML 路径 | 输入文件 | 默认：`None` |
| `--initial-position-tolerance-m` / `--max-position-error-m` / `--max-rotation-error-deg` / `--max-base-rotation-deg` | 覆盖筛选误差与基座旋转阈值 | 输入值 | 默认：`None` |
| `--rig-config` / `--revision` | rig 配置文件与 Hub 分支 | 输入文件 / 输入值 | 默认：`configs/rig.yaml` / `"main"` |
| `--dry-run` | 仅打印审查步骤而不执行 | 行为控制项 | 默认关闭 |

## 5 数据转换

### 5.1 TCP 数据导出

读取桌面系右侧 TCP 与归一化夹爪，每段表示在该段首帧 TCP 坐标系下（`observation.state` 与 `action` 均为 `[x,y,z,rx,ry,rz,gripper]`，单位米、弧度、0–1 开度），保留完整抓放及末帧并跳过第 4.1 节标记为 `rejected` 的回合；图像缩放使用 OpenCV `INTER_AREA`，默认使用 CPU H.264 编码且最多 8 进程并行，每段输出均执行视频解码核对。

```bash
# 导出基于首帧相对 TCP 的 LeRobot 数据集并附加 RM75B 部署元数据
handumi dataset export-tcp \
  outputs/umi-demo \
  --output outputs/umi-demo-tcp-dp \
  --repo-id local/umi-demo-tcp-dp \
  --robot rm75b
```

```bash
# 使用 center-crop 裁剪导出 240x134 分辨率 TCP 数据集
handumi dataset export-tcp \
  outputs/umi-demo \
  --output outputs/umi-demo-tcp-dp-240_134 \
  --repo-id local/umi-demo-tcp-dp-240_134 \
  --robot rm75b \
  --resize-mode center-crop \
  --image-size 240 134
```

```bash
# 使用 stretch 拉伸导出 240x134 分辨率 TCP 数据集（不附加机器人部署元数据）
handumi dataset export-tcp \
  outputs/umi-demo \
  --output outputs/umi-tcp-dp-240_134 \
  --repo-id umi/tcp-dp \
  --resize-mode stretch \
  --image-size 240 134
```

`--output` 目录必须事先不存在。导出元数据中的 `umi_camera_from_tcp`（由 `inv(tracker_camera) @ tracker_tcp` 计算）与 `deployment_tool_offset`（对应 `ee_to_tcp`）均为米制 4×4 矩阵；图像缩放只改像素与内参，刚体变换不变。参数定义见 [export_tcp.py](src/handumi/scripts/export_tcp.py)：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 原始 HandUMI 录制数据集目录 | 输入目录 | 必填，无默认值 |
| `--output` | 导出的 TCP 数据集根目录（不可已存在） | 输出目录 | 必填，无默认值 |
| `--repo-id` | 写入导出数据集的 `repo_id` | 输出标识 | 必填，无默认值 |
| `--robot` | 写入 `deployment_robot`、`urdf_sha256`、`deployment_tool_offset` 等元数据（不改示教数值） | 输入值 | 默认：`None`（工具偏移与摘要写 `null`）；支持：配置机器人名（如 `rm75b`） |
| `--robot-tcp-calibration` | 指定机器人末端到 TCP 标定 YAML（须同时指定 `--robot`） | 输入文件 | 默认：`configs/calibration/robot_tcp/local/<robot>.yaml` |
| `--resize-mode` | 图像尺寸调整模式（均使用 `INTER_AREA`） | 行为控制项 | 默认：`letterbox`（等比补黑）；支持：`letterbox`、`center-crop`、`stretch` |
| `--image-size` | 输出图像宽高 `WIDTH HEIGHT`（px） | 输入值 | 默认：`224 224`；支持：2 个正偶数 |
| `--encoder` | H.264 视频编码策略 | 行为控制项 | 默认：`cpu`；支持：`auto`、`cpu`、`gpu` |
| `--workers` | 并行处理回合的工作进程数 | 输入值 | 默认：`min(CPU 核心数, 保留回合数, 8)`；支持：正整数 |

导出后核对回合数、帧数、`image_size`（按 `[高, 宽]` 记录）、`rejected` 原因与新旧回合映射 `episodes`：

```bash
# 查看导出数据集的元信息摘要
cat \
  outputs/umi-demo-tcp-dp/meta/info.json
```

```bash
# 查看 TCP 导出参数、外参矩阵与回合映射详情
cat \
  outputs/umi-demo-tcp-dp/meta/handumi_tcp.json
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| 文件路径（位置参数） | 待查看的元数据 JSON 文件 | 输入文件 | 必填，无默认值 |

### 5.2 TCP 导出基准测试

在已通过质量检查的前 20 个回合上对比历史基准（须通过 `--baseline-ref` 指定优化前 Git 版本）与当前 CPU/GPU 并行编码性能：

```bash
# 对比旧版本与当前软/硬并行编码方案的 TCP 导出性能
.venv/bin/python -m handumi.scripts.benchmark_export_tcp \
  outputs/umi-demo \
  --output-dir outputs/tcp-export-benchmark \
  --baseline-ref b0f93a3
```

报告生成于 `--output-dir` 下的 `report.json` 与 `report.txt`（缺少 `psutil` 时不统计内存峰值）。参数定义见 [benchmark_export_tcp.py](src/handumi/scripts/benchmark_export_tcp.py)：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `source`（位置参数） | 已完成质量检查的本地源数据集 | 输入目录 | 必填，无默认值 |
| `--output-dir` | 基准测试结果目录 | 输出目录 | 必填，无默认值 |
| `--baseline-ref` | 对比 `legacy` 方案时对应的旧版 Git 提交或引用 | 输入值 | 默认：`None`；测 `legacy` 时必填 |
| `--modes` | 需要测量的方案列表 | 输入值 | 默认：`legacy cpu1 cpu4 gpu1 gpu4`；支持多选 |
| `--episodes` | 采样已通过质量检查的回合数 | 输入值 | 默认：`20`；支持：正整数 |
| `--runs` | 每种方案测量次数 | 输入值 | 默认：`3`；支持：正整数 |
| `--warmup` | 每种方案预热次数 | 输入值 | 默认：`1`；支持：非负整数 |
| `--image-size` | 测试导出图像宽高 `WIDTH HEIGHT` | 输入值 | 默认：`240 134`；支持：2 个正整数 |
| `--resize-mode` | 测试图像缩放方式 | 行为控制项 | 默认：`stretch`；支持：`letterbox`、`center-crop`、`stretch` |

### 5.3 关节数据筛选与转换

所有方案统一使用 `absolute-tcp`，`--deployment-calibration` 必须搭配 `--base-placement fixed`（不可与 `dataset-xy-yaw` 同用）。转换前必须确保对应目标目录的 `screen` 报告无 `rejected`；**禁止**使用 `--allow-flagged-episodes` 绕过碰撞或误差问题。

#### 5.3.1 方案 A：全部回合按固定共享摆放转换

```bash
# 按第 4.3 节生成的共享摆放对全部回合执行固定摆放筛选
handumi dataset screen \
  outputs/umi-demo \
  --robot rm75b \
  --deployment-profile sim \
  --retarget-mode absolute-tcp \
  --base-placement fixed \
  --deployment-calibration outputs/umi-demo/.handumi/base_placement/rm75b.yaml
```

确认报告无 `rejected` 后再执行 `convert`；若出现 `rejected`，回到第 4.4 节更新 QA 报告并改用方案 B。参数定义见 [screen_dataset.py](src/handumi/scripts/screen_dataset.py)：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地源数据集路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--robot` | 目标机器人模型名 | 输入值 | 必填，无默认值；支持：`EMBODIMENT_NAMES` |
| `--deployment-profile` | 摆放来源配置（需与 `convert`/`replay` 一致） | 输入值 | 默认：`"auto"`；支持：`auto`、`local`、`sim` |
| `--retarget-mode` | 重定向求解模式 | 输入值 | 默认：`"auto"`；支持：`auto`、`local-relative`、`anchored`、`absolute-table`、`absolute-tcp` |
| `--base-placement` | 底座摆放策略 | 输入值 | 默认：`"auto"`；支持：`auto`、`fixed`、`episode-xy`、`dataset-xy-yaw` |
| `--deployment-calibration` | 指定 `robot_from_table` 摆放 YAML | 输入文件 | 默认：`None` |
| `--controller-tcp-calibration` / `--robot-tcp-calibration` | 覆盖控制器或末端 TCP 标定 YAML | 输入文件 | 默认：`None` |
| `--episodes` | 逗号分隔的待筛选回合索引 | 输入值 | 默认：`None`（全部回合） |
| `--jobs` | 并行求解进程数 | 输入值 | 默认：`None`（自动留出线程）；`1` 顺序执行 |
| `--cache-dir` / `--no-cache` / `--refresh-cache` | 求解缓存目录与缓存策略 | 输入兼输出 / 行为控制项 | 默认启用；`--no-cache` 与 `--refresh-cache` 互斥 |
| `--report` / `--markdown` | 自定义 JSON 与 Markdown 报告输出路径 | 输出文件 | 默认：`DATASET/meta/handumi_screening_<robot>.json` 及同目录 `.md` |
| `--progress` | 终端筛选进度显示模式 | 行为控制项 | 默认：`"auto"`；支持：`auto`、`on`、`off` |
| `--max-position-error-m` / `--initial-position-tolerance-m` / `--max-rotation-error-deg` / `--max-base-rotation-deg` | 覆盖位置、旋转及首关节摆动容差 | 输入值 | 默认：`None` |
| `--rig-config` / `--revision` | rig 配置文件与 Hub 版本 | 输入文件 / 输入值 | 默认：`configs/rig.yaml` / `"main"` |
| `--dry-run` | 仅打印筛选计划而不求解 | 行为控制项 | 默认关闭 |

```bash
# 按固定共享摆放将全部通过回合转换为 RM75B 关节数据集
handumi convert \
  outputs/umi-demo \
  --robot rm75b \
  --deployment-profile sim \
  --retarget-mode absolute-tcp \
  --base-placement fixed \
  --deployment-calibration outputs/umi-demo/.handumi/base_placement/rm75b.yaml \
  --output outputs/umi-joints-passed
```

参数保持与 `screen` 完全一致以便复用筛选缓存；常用参数定义见 [conversion.py](src/handumi/scripts/conversion.py)（完整专家项见 `--help-advanced`）：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 本地源数据集路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--output` | 输出关节数据集路径或 Hub id | 输出目录 | 默认：`outputs/datasets/` 下带机器人后缀目录 |
| `--robot` | 目标机器人模型名 | 输入值 | 默认：`"axol"`；支持：`EMBODIMENT_NAMES` |
| `--deployment-profile` | 桌面摆放配置来源 | 输入值 | 默认：`"auto"`；支持：`auto`、`local`、`sim` |
| `--retarget-mode` | 重定向求解模式 | 输入值 | 默认：`"auto"`；支持：`auto`、`local-relative`、`anchored`、`absolute-table`、`absolute-tcp` |
| `--base-placement` | 底座摆放策略 | 输入值 | 默认：`"auto"`；支持：`auto`、`fixed`、`episode-xy`、`dataset-xy-yaw` |
| `--deployment-calibration` | 指定共享摆放 YAML 路径 | 输入文件 | 默认：`None` |
| `--output-layout` | 输出关节向量布局 | 输入值 | 默认：`"canonical"`（弧度+米）；支持外部插件名（如 `bi_piper_follower`） |
| `--use-degrees` | 搭配外部 `--output-layout` 以角度制写关节 | 行为控制项 | 默认关闭（弧度制） |
| `--episodes` / `--task` | 筛选处理的回合索引及统一覆写任务描述 | 输入值 | 默认：`None`（全部回合 / 沿用原 `tasks.parquet`） |
| `--jobs` | 并行求解工作进程数 | 输入值 | 默认：`8`；支持：正整数 |
| `--no-solve-cache` / `--cache-dir` / `--refresh-cache` | 跳过复用筛选轨迹、指定缓存目录或重算缓存 | 行为控制项 / 目录 | 默认复用相同设置的筛选缓存 |
| `--allow-flagged-episodes` | 强制忽略缺失、过期或失败的筛选报告进行转换 | 行为控制项 | 默认关闭（**禁止用于绕过实际碰撞/精度问题**） |
| `--dry-run` | 仅打印转换计划，不加载数据 | 行为控制项 | 默认关闭 |
| `--help-advanced` | 显示完整高级 IK 与转换选项帮助 | 行为控制项 | 默认关闭 |

#### 5.3.2 方案 B：剔除失败回合后按固定摆放转换

先将 QA 报告中的 `rejected` 回合剔除至新目录（新目录会重新编号，原报告不能直接复用）：

```bash
# 从原始目录剔除全部 rejected 回合生成新整理目录（原始目录保持不变）
handumi dataset curate \
  outputs/umi-demo \
  --output outputs/umi-demo-curated \
  --exclude-rejected
```

若还需排除人工标记需丢弃的原始回合编号，可追加 `--exclude 54,56`。参数定义见 [curate_dataset.py](src/handumi/scripts/curate_dataset.py)：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 原始数据集路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--output` | 整理后的新本地数据集根目录 | 输出目录 | 必填，无默认值 |
| `--exclude-rejected` | 自动排除分析报告中全部 `rejected` 回合 | 行为控制项 | 默认关闭 |
| `--exclude` | 额外排除的逗号分隔原始回合编号（用于处理 `review`/`flagged`） | 输入值 | 默认：`""` |
| `--analysis` | 指定读取的分析汇总 JSON 路径 | 输入文件 | 默认：`DATASET/meta/handumi_analysis.json` |
| `--output-repo-id` | 新生成数据集写入的 `repo_id` | 输出标识 | 默认：`None`（自动继承/生成） |
| `--revision` | Hub 数据集版本 | 输入值 | 默认：`"main"` |
| `--dry-run` | 仅打印整理计划，不写入输出 | 行为控制项 | 默认关闭 |

随后对新目录 `outputs/umi-demo-curated` 运行与第 5.3.1 节相同的 `handumi dataset screen`（仍显式传入原共享摆放 `outputs/umi-demo/.handumi/base_placement/rm75b.yaml` 以防自动重估布局），确认无 `rejected` 后对 `outputs/umi-demo-curated` 执行 `handumi convert` 生成 `outputs/umi-joints-passed`。

#### 5.3.3 方案 C：按回合独立搜索 XY 摆放转换

适用于各回合动作需要不同仿真底座位置的场景。`episode-xy` 仅在平面 XY 为各段独立搜索仿真摆放（不搜 yaw、不随帧移动、不可作实体共用底座），不依赖第 4.3 节共享摆放（勿传入 `--deployment-calibration` 或 `--refresh-base-placement`）；执行前应先运行第 4.1 节 `handumi validate`。

```bash
# 为每个回合独立搜索仿真 XY 摆放并执行筛选
handumi dataset screen \
  outputs/umi-demo \
  --robot rm75b \
  --deployment-profile sim \
  --retarget-mode absolute-tcp \
  --base-placement episode-xy
```

若出现失败回合，需先将本次 `episode-xy` 筛选报告合并至 `handumi_analysis.json`，再运行 `curate` 排除失败回合并对新整理目录重新运行上述 `screen`：

```bash
# 用 episode-xy 筛选报告更新综合分析结果供 curate 读取
handumi dataset analyze \
  outputs/umi-demo \
  --quality-report outputs/umi-demo/meta/handumi_screening_rm75b.json
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 目标数据集路径或 Hub repo id | 输入目录 | 必填，无默认值 |
| `--quality-report` | 指定合并的分析输入报告路径（可重复传入） | 输入文件 | 默认：读取目录内全部 `meta/handumi_quality.json` 与 `meta/handumi_screening_*.json` |
| `--report` / `--markdown` | 自定义分析 JSON 与 Markdown 输出路径 | 输出文件 | 默认：`DATASET/meta/handumi_analysis.json` 及 `.md` |
| `--revision` | Hub 数据集修订分支 | 输入值 | 默认：`"main"` |
| `--dry-run` | 仅计算并打印分析摘要，不落盘 | 行为控制项 | 默认关闭 |

确认对应输入目录筛选报告无 `rejected` 后，执行转换（若经 `curate` 剔除，请将输入路径改为 `outputs/umi-demo-episode-xy-curated`；`screen` 与 `convert` 详细参数见第 5.3.1 节）：

```bash
# 按回合独立 XY 摆放将数据集转换为 RM75B 关节数据
handumi convert \
  outputs/umi-demo \
  --robot rm75b \
  --deployment-profile sim \
  --retarget-mode absolute-tcp \
  --base-placement episode-xy \
  --output outputs/umi-joints-episode-xy
```

## 6 仿真回放与单元测试

### 6.1 回放转换后的关节数据集

`replay-joints` 仅读取第 5.3 节转换后的关节角数据集（不可直接输入原始位姿目录，源数据变动须重新转换）；`--approach-seconds 0` 只跳过 HOME 引导动画，首帧自身仍须满足碰撞与可达检查。

```bash
# 直接从每段首帧回放方案 C 转换的 RM75B 关节数据集
handumi replay-joints \
  outputs/umi-joints-episode-xy \
  --robot rm75b \
  --approach-seconds 0
```

若回放方案 A 或方案 B 产物，将输入路径改为 `outputs/umi-joints-passed`。常用参数见 [replay_in_sim_joints.py](src/handumi/scripts/replay/replay_in_sim_joints.py)（完整专家项见 `--help-advanced`）：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `dataset`（位置参数） | 转换后的关节数据集路径或 Hub id | 输入目录 | 必填，无默认值 |
| `--robot` | 渲染使用的机器人 URDF 模型 | 输入值 | 默认：自动读取数据集记录的机器人；支持：`EMBODIMENT_NAMES` |
| `--episode` | 初始显示的回合索引（可在 Viser 切换） | 输入值 | 默认：`0` |
| `--approach-seconds` | 从 HOME 平滑移动到首帧的动画时长（s） | 输入值 | 默认：`1.0`；`0` 直接从首帧开始 |
| `--state-layout` / `--use-degrees` | 关节向量编码格式与角度制开关 | 输入值 / 行为控制项 | 默认：`"auto"` / 关闭（弧度） |
| `--scene` / `--hide-trajectories` / `--clean-view` | 渲染场景 XML、隐藏 TCP 轨迹及干净白底视图 | 输入值 / 行为控制项 | 默认：`None` / 关闭 / 关闭 |
| `--verify` / `--source-dataset` / `--strict-verify` | 核对转换哈希并与源数据重求解误差对比（默认 1 mm / 0.5°） | 行为控制项 / 输入目录 | 默认关闭 / 自动推算同级无 `-<robot>-joints` 目录 / 关闭 |
| `--headless` / `--port` / `--output` | 无 Viser 界面模式、端口及截图/输出路径 | 行为控制项 / 输入值 / 输出目录 | 默认：开启 Viser / `8080` / `None` |
| `--dry-run` / `--help-advanced` | 打印回放计划或显示全部高级选项 | 行为控制项 | 默认关闭 |

### 6.2 运行 UMI 单元测试

在同时安装 ROS 2 的 Jetson 环境中运行测试时，设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 可屏蔽系统 `PYTHONPATH` 注入旧版 pytest 插件导致的冲突：

```bash
# 禁用全局插件自动加载并运行 UMI 模块单元测试
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
uv run pytest \
  tests/umi/
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `PYTEST_DISABLE_PLUGIN_AUTOLOAD`（环境变量） | 禁止自动加载系统全局安装的第三方 pytest 插件 | 行为控制项 | 未设置时加载全部全局插件；设为 `1` 关闭 |
| 测试路径（位置参数） | 待运行的 pytest 测试目录或文件 | 输入目录/文件 | 默认：全仓测试；此处指定 `tests/umi/` |

## 7 模型训练

### 7.1 TCP 扩散策略训练

训练示例使用外部 `lerobot` 仓库中的相对回合起点 TCP 配置（完整训练、恢复和部署约定见该仓库 `docs/umi/umi_dp_相对回合起始位_训练.md`；下例按 180 个训练回合、49,315 帧与单卡 batch 128 约 120 epoch 估算总步数，更换数据规模或 batch 时按 `steps ≈ 目标 epoch × 训练帧数 / 总有效 batch` 重算；调整导出图像尺寸时须同步修改 `policy.resize_shape`）。

```bash
# 进入外部 LeRobot 仓库、设置独立虚拟环境路径并同步训练依赖
cd \
  <path-to-lerobot>
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-tcp-dp"
uv sync \
  --python 3.12 \
  --locked \
  --extra training \
  --extra diffusion
```

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `cd` 目标路径 | 切换至外部 `lerobot` 仓库工作目录 | 输入目录 | 示例路径 `<path-to-lerobot>`（替换为本机实际路径） |
| `UV_PROJECT_ENVIRONMENT`（环境变量） | 指定 `uv` 同步隔离虚拟环境目录 | 输出目录 | 示例：`$PWD/.venv-tcp-dp` |
| `uv sync` 参数 `--python` / `--locked` / `--extra` | 锁定 Python 3.12 并按 `uv.lock` 安装训练与扩散策略额外依赖 | 输入值 / 行为控制项 | `3.12` / 锁定同步 / `training`、`diffusion` |

```bash
# 使用已转换的 TCP 数据集启动 Diffusion Policy 训练
uv run \
  --no-sync \
  lerobot-train \
  --dataset.repo_id=local/umi-demo-tcp-dp \
  --dataset.root=<path-to-handumi-sw>/outputs/umi-demo-tcp-dp \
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

训练完成后权重保存于 `--output_dir`；由于设置 `--policy.use_relative_pose=false` 保留回合起点坐标与轴角表示，真机部署时需记录每回合起始 TCP 并将模型输出转换回机器人参考系。以下参数默认值与完整范围属于外部 `lerobot` 仓库，暂标为待确认：

| 支持的参数／配置项 | 参数作用 | 输入/输出 | 默认值/支持的值 |
| --- | --- | --- | --- |
| `--no-sync`（`uv run`） | 跳过依赖再同步直接运行命令 | 行为控制项 | 默认自动校验同步；显式指定时跳过 |
| `--dataset.repo_id` / `--dataset.root` | 训练数据集标识及本地根目录 | 输入标识 / 输入目录 | 必填/示例：`<path-to-handumi-sw>/outputs/umi-demo-tcp-dp`；默认值待确认 |
| `--dataset.eval_split` | 留出验证集比例（本批末尾 10%） | 输入值 | 示例：`0.1`；默认值与范围待确认（见 lerobot 仓库） |
| `--dataset.video_backend` / `--dataset.image_transforms.enable` | 视频解码后端与在线图像增强开关 | 输入值 / 行为控制项 | 示例：`torchcodec`、`false`；默认值待确认 |
| `--policy.type` / `--policy.use_relative_pose` | 策略类型与相对位姿开关 | 输入值 / 行为控制项 | 示例：`diffusion`、`false`；默认值待确认 |
| `--policy.n_obs_steps` / `--policy.horizon` / `--policy.n_action_steps` / `--policy.drop_n_last_frames` | 观测步长、预测时域、执行步数与末尾丢弃帧数 | 输入值 | 示例：`2`、`16`、`8`、`7`；默认值待确认 |
| `--policy.down_dims` / `--policy.noise_scheduler_type` / `--policy.num_train_timesteps` | U-Net 通道维度、噪声调度器与时间步数 | 输入值 | 示例：`[512,1024,2048]`、`DDPM`、`100`；默认值待确认 |
| `--policy.resize_shape` / `--policy.crop_ratio` | 模型输入缩放尺寸与中心裁剪比例 | 输入值 | 示例：`[224,224]`、`0.95`；默认值待确认 |
| `--policy.device` / `--policy.push_to_hub` | 训练计算设备与是否上传 Hub | 输入值 / 行为控制项 | 示例：`cuda`、`false`；默认值待确认 |
| `--output_dir` / `--job_name` | 训练日志与模型输出目录及任务名（须不与已有目录冲突） | 输出目录 / 输出标识 | 示例：`outputs/train/dp_umi_tcp`、`dp_umi_tcp`；默认值待确认 |
| `--seed` / `--batch_size` / `--num_workers` | 随机种子、批大小与数据加载进程数 | 输入值 | 示例：`1000`、`128`、`4`；默认值待确认 |
| `--steps` / `--eval_steps` / `--save_freq` / `--log_freq` / `--env_eval_freq` | 总训练步数、评估间隔、保存间隔、日志间隔与环境评估频率 | 输入值 | 示例：`46233`、`1000`、`2000`、`200`、`0`；默认值待确认 |
| `--trackio.enable` | 实验追踪日志开关 | 行为控制项 | 示例：`false`；默认值待确认 |

### 7.2 关节训练

待补充。
