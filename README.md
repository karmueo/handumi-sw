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


| 支持的参数／配置项 | 参数作用                     | 输入/输出 | 默认值/支持的值 |
| ------------------ | ---------------------------- | --------- | --------------- |
| 无                 | 从已配置软件源刷新本地包索引 | 不适用    | 不适用          |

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


| 支持的参数／配置项     | 参数作用                      | 输入/输出  | 默认值/支持的值  |
| ---------------------- | ----------------------------- | ---------- | ---------------- |
| `-y`                   | 自动确认安装提示              | 行为控制项 | 不传入时交互确认 |
| 软件包列表（位置参数） | 待安装的系统构建库与 USB 工具 | 输入值     | 必填，无默认值   |

### 1.2 安装项目依赖并编译原生 libsurvive 模块

本步从同级目录 `../libsurvive` 复用或自动克隆 `libsurvive` 至 `external_dependencies/libsurvive`，编译 `libsurvive.so`、`driver_vive.so` 与 `libhandumi_survive.so`，并创建 `.venv`；若 `configs/rig.yaml` 不存在，则从 [configs/rig.example.yaml](configs/rig.example.yaml) 生成默认配置（默认 `vive` 与 `rm75b`）。详情见 [install.sh](install.sh)。

```bash
# 安装 Vive 模式依赖与仿真回放组件，并编译原生模块
bash install.sh \
  --device vive \
  --sim
```

若仅在 Jetson 上做数据采集而无需仿真回放，可省略 `--sim`。若已有旧版 `configs/rig.yaml` 未将设备设为 `vive`，后续命令须显式传入 `--device vive`。


| 支持的参数／配置项 | 参数作用                               | 输入/输出  | 默认值/支持的值                            |
| ------------------ | -------------------------------------- | ---------- | ------------------------------------------ |
| `--device`         | 选择追踪设备并配置对应原生组件         | 输入值     | 默认：`vive`；支持：`vive`、`meta`、`pico` |
| `--sim`            | 同步安装仿真回放与运动学规划依赖       | 行为控制项 | 默认关闭；传入即开启                       |
| `--cuda`           | 启用 CUDA 相关仿真/推理加速依赖安装    | 行为控制项 | 默认关闭；传入即开启                       |
| `--skip-xrt`       | 跳过 PICO XRoboToolkit PC Service 安装 | 行为控制项 | 选择`vive` 或 `meta` 时自动启用            |
| `--robot`          | 指定特定机器人额外依赖配置             | 输入值     | 默认：未设置；支持：`piper`、`openarmv1`   |

```bash
# 激活当前项目 Python 虚拟环境
source \
  .venv/bin/activate
```

之后在同一终端可直接运行 `handumi` 命令；切换新终端需重新激活，或改用 `uv run handumi`。


| 支持的参数／配置项   | 参数作用                 | 输入/输出 | 默认值/支持的值 |
| -------------------- | ------------------------ | --------- | --------------- |
| 脚本路径（位置参数） | 激活`.venv` 环境变量脚本 | 输入文件  | 必填，无默认值  |

### 1.3 配置 Watchman USB 权限

先插入原装 Watchman USB 接收器（VID/PID 为 `28de:2101`）。推荐使用 udev 规则永久授权；若仅临时授权，可使用 `lsusb` + `setfacl`。

#### 1.3.1 安装 udev 永久授权规则（推荐）

```bash
# 复制 libsurvive 官方 udev 规则至系统规则目录
sudo cp \
  external_dependencies/libsurvive/useful_files/81-vive.rules \
  /etc/udev/rules.d/
```


| 支持的参数／配置项     | 参数作用               | 输入/输出 | 默认值/支持的值 |
| ---------------------- | ---------------------- | --------- | --------------- |
| 源路径（位置参数 1）   | 待安装的 udev 规则文件 | 输入文件  | 必填，无默认值  |
| 目标目录（位置参数 2） | 系统 udev 规则存放目录 | 输出目录  | 必填，无默认值  |

```bash
# 重新加载全部 udev 规则配置
sudo udevadm control \
  --reload-rules
```


| 支持的参数／配置项 | 参数作用                    | 输入/输出  | 默认值/支持的值 |
| ------------------ | --------------------------- | ---------- | --------------- |
| `--reload-rules`   | 通知 udevd 重新读取规则文件 | 行为控制项 | 必填，无默认值  |

```bash
# 触发系统设备事件以应用新规则
sudo udevadm trigger
```

安装完成后需重新插拔一次 Watchman 接收器方可生效。


| 支持的参数／配置项 | 参数作用                   | 输入/输出 | 默认值/支持的值 |
| ------------------ | -------------------------- | --------- | --------------- |
| 无                 | 触发内核设备 udev 事件重放 | 不适用    | 不适用          |

#### 1.3.2 临时 USB 节点授权（可选，遇 `LIBUSB_ERROR_ACCESS` 时使用）

```bash
# 查询 Watchman USB 接收器所在的 Bus 与 Device 编号
lsusb \
  -d 28de:2101
```

输出中的 `Bus <BUS> Device <DEV>` 用于下一步授权。


| 支持的参数／配置项 | 参数作用                        | 输入/输出 | 默认值/支持的值                            |
| ------------------ | ------------------------------- | --------- | ------------------------------------------ |
| `-d`               | 按`VID:PID` 过滤显示的 USB 设备 | 输入值    | 必填，无默认值；Watchman 固定为`28de:2101` |

```bash
# 为当前用户临时授予指定 USB 设备节点的读写权限
sudo setfacl \
  -m "u:$(id -un):rw" \
  '/dev/bus/usb/<BUS>/<DEV>'
```

请将 `<BUS>` 与 `<DEV>` 替换为 `lsusb` 查得的三位编号（如 `001/004`）；每次重插接收器后设备节点号变化，需重新授权。


| 支持的参数／配置项   | 参数作用                        | 输入/输出              | 默认值/支持的值                       |
| -------------------- | ------------------------------- | ---------------------- | ------------------------------------- |
| `-m`                 | 修改目标路径的 ACL 访问控制条目 | 输入值                 | 必填，无默认值；格式`"u:<用户名>:rw"` |
| 设备路径（位置参数） | Watchman 对应的 USB 设备节点    | 输入兼输出（权限变更） | 必填，无默认值                        |

### 1.4 硬件启动与设备确认

操作前确认机器未运行 SteamVR，插入 Watchman USB 接收器并开启已配对的 Vive Tracker 3.0 与 Lighthouse 基站（每次仅接入单个 Tracker，系统自动绑定）；随后确认相机设备节点并完成第 2.1 节基站标定。

```bash
# 列出当前系统中的 V4L2 视频设备节点
ls \
  -l \
  /dev/video*
```


| 支持的参数／配置项       | 参数作用                 | 输入/输出     | 默认值/支持的值 |
| ------------------------ | ------------------------ | ------------- | --------------- |
| `-l`                     | 长格式显示设备文件属性   | 行为控制项    | 不适用          |
| 设备通配路径（位置参数） | 匹配本机视频捕获设备节点 | 输入目录/文件 | `/dev/video*`   |

```bash
# 列出各视频设备名称与对应 /dev/video 路径
v4l2-ctl \
  --list-devices
```


| 支持的参数／配置项 | 参数作用                         | 输入/输出  | 默认值/支持的值 |
| ------------------ | -------------------------------- | ---------- | --------------- |
| `--list-devices`   | 打印所有 V4L2 设备及关联节点路径 | 行为控制项 | 必填，无默认值  |

```bash
# 查看相机对应的稳定 V4L2 符号链接路径（by-path 按物理 USB 接口绑定，by-id 按设备标识绑定）
ls \
  -l \
  /dev/v4l/by-path/* \
  /dev/v4l/by-id/*
```

记录鱼眼相机的稳定路径（推荐优先选用 `/dev/v4l/by-path/...-video-index0` 或唯一的 `/dev/v4l/by-id/...-video-index0`），供后续填入 `configs/rig.yaml`（`cameras.right_wrist.index_or_path`）与 `configs/calibration/umi/local/calibration.yaml`（`camera_device`），避免 USB 断线重连后 `/dev/videoN` 编号漂移导致自动重连失败；亦可回退填写数字 ID（如 `0` 对应 `/dev/video0`）。同时建议将相机尽量直连主机 USB 口或使用独立供电 Hub，减少多级无源 Hub 供电不足引发的掉线。若需自定义原生库或基站配置路径，可通过环境变量 `HANDUMI_SURVIVE_LIB` 或在命令行传入 `--survive-configfile <PATH>`（或在 [configs/rig.example.yaml](configs/rig.example.yaml) 对应的 `configs/rig.yaml` 中设置 `umi.survive_configfile`）。


| 支持的参数／配置项       | 参数作用                                           | 输入/输出     | 默认值/支持的值                          |
| ------------------------ | -------------------------------------------------- | ------------- | ---------------------------------------- |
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
>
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


| 支持的参数／配置项                            | 参数作用                                              | 输入/输出             | 默认值/支持的值                                                                                    |
| --------------------------------------------- | ----------------------------------------------------- | --------------------- | -------------------------------------------------------------------------------------------------- |
| `-o` / `--output`                             | 指定输出 rosbag2 目录路径                             | 输出目录              | 默认：`./outputs/camera_vivetracker_<年月日_时分秒>`                                               |
| `--overwrite`                                 | 输出目录已存在且非空时覆盖重建                        | 行为控制项            | 默认关闭（目录非空时报错退出）                                                                     |
| `--rig-config`                                | 指定 rig 配置文件路径                                 | 输入文件              | 默认：`configs/rig.yaml`                                                                           |
| `--camera`                                    | 选用`rig.yaml` 中的相机条目名                         | 输入值                | 默认：`recording.cameras[0]`                                                                       |
| `--camera-device`                             | 覆盖相机设备编号或节点路径                            | 输入值                | 默认：读取`rig.yaml`（如 `0`、`/dev/video0`）                                                      |
| `--fourcc`                                    | 覆盖相机像素格式（仅支持 V4L2 `MJPG`）                | 输入值                | 默认：读取 `rig.yaml`（回退 `MJPG`）                                                               |
| `--width` / `--height` / `--fps`              | 覆盖相机宽、高与帧率                                  | 输入值                | 默认：读取`rig.yaml`（回退 `1920`、`1080`、`30`）                                                  |
| `--jpeg-quality`                              | 设置图像 JPEG 压缩质量                                | 输入值                | 默认：`95`；支持：`1`–`100` 整数                                                                  |
| `--tracker-serial`                            | 指定 Vive Tracker 序列号                              | 输入值                | 默认：自动绑定唯一接入设备                                                                         |
| `--survive-configfile`                        | 指定 libsurvive 基站配置文件路径                      | 输入文件              | 默认：读取`rig.yaml` 或 `configs/calibration/lighthouse_config.json`                               |
| `--survive-frame` / `--no-survive-frame`      | 显式指定或禁用`desk.frame` 桌面坐标系转换（二者互斥） | 输入文件 / 行为控制项 | 存在默认`desk.frame` 时自动加载；传 `--no-survive-frame` 禁用（用于保持 `globalscenesolver` 开启） |
| `--image-topic` / `--image-frame-id`          | 压缩图像 topic 名称与`header.frame_id`                | 输出标识              | 默认：`/camera/image_raw/compressed`、`camera`                                                     |
| `--pose-topic` / `--pose-frame-id`            | 位姿 topic 名称与`header.frame_id`                    | 输出标识              | 默认：`/tracker/pose`；加载 `desk.frame` 为 `table`，否则为 `vive_world`                           |
| `--duration`                                  | 开始录制后自动停止时长（s）                           | 输入值                | 默认：不限时（手动按键停止）；支持：正数                                                           |
| `--no-preview`                                | 关闭 Rerun 实时预览窗口                               | 行为控制项            | 默认开启预览                                                                                       |
| `--auto-start`                                | 跳过`[STANDBY]` 待机等待立即开录                      | 行为控制项            | 默认等待按键（非 TTY 自动跳过）                                                                    |

#### 2.1.2 方式 B：已准备 `calibration.yaml` 时标定基站

须确认 `configs/calibration/umi/local/` 目录下无 `desk.frame` 与 `session.yaml`，且 Tracker 静止在基站共同视野内。若尚未完成第 2.4.2 节外参与时间偏移导入，使用 `visualize`（不要求 `time` 字段）；若已完成导入，可使用 `doctor`（参见 [umi_capture.py](src/handumi/scripts/umi_capture.py)）。

```bash
# 打开 Vive 实时预览以触发基站标定（仅校验几何配置，不要求已标定时间偏移）
handumi visualize \
  --device vive
```

等待 10–15 秒直到 `configs/calibration/lighthouse_config.json` 写入且三维位姿稳定后退出。`handumi visualize` 与 `handumi doctor` 共用以下运行时参数（参见 [umi_capture.py](src/handumi/scripts/umi_capture.py)）：


| 支持的参数／配置项      | 参数作用                                                                       | 输入/输出  | 默认值/支持的值                                                          |
| ----------------------- | ------------------------------------------------------------------------------ | ---------- | ------------------------------------------------------------------------ |
| `--device`              | 选择使用的追踪设备后端                                                         | 输入值     | 默认：`vive`；支持：`vive`（亦可在 `rig.yaml` 配置）                     |
| `--calibration`         | 指定 UMI 标定配置文件                                                          | 输入文件   | 默认：读取`rig.yaml` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--session-calibration` | 显式指定 AprilGrid`session.yaml`（与 `--survive-frame` 互斥）                  | 输入文件   | 默认：自动探测或读`rig.yaml`                                             |
| `--survive-frame`       | 显式指定三点法`desk.frame`（与 `--session-calibration` 互斥）                  | 输入文件   | 默认：自动探测 `umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--survive-configfile`  | 指定 libsurvive 基站配置路径                                                   | 输入文件   | 默认：读取`rig.yaml` 或 `configs/calibration/lighthouse_config.json`     |
| `--low-battery-percent` | Tracker 未充电低电量报警百分比阈值                                             | 输入值     | 默认：读取`rig.yaml` 或 `15`；支持：`0`–`100` 整数（`0` 关闭）          |
| `--tcp-axis-length-m`   | Rerun 三维视图 TCP 坐标轴显示长度（m）                                         | 输入值     | 默认：`0.08`；支持：正有限浮点数                                         |
| `--rig-config`          | 指定 rig 配置文件路径                                                          | 输入文件   | 默认：`configs/rig.yaml`                                                 |
| `--side`                | 逻辑操作臂侧别                                                                 | 输入值     | 默认：`right`；支持：`right`                                             |
| `--fps`                 | 同步采样帧率（Hz）                                                             | 输入值     | 默认：`30`；支持：`30`                                                   |
| `--gripper-hold-ms`     | ArUco 短暂漏检沿用上帧开度的保持期限（ms）                                     | 输入值     | 默认：`500`；支持：非负整数（`0` 关闭保持）                              |
| `--no-preview`          | 关闭 Rerun 窗口（与`--spatial-view` 互斥）                                     | 行为控制项 | 默认开启预览                                                             |
| `--spatial-view`        | 在三维视图中于相机原点绘制视锥与 12 cm 示意去畸变画面（与`--no-preview` 互斥） | 行为控制项 | 默认关闭                                                                 |

```bash
# 无界面运行 Vive 诊断以触发基站标定（要求已完成第 2.4.2 节外参与时间偏移导入）
handumi doctor \
  --device vive \
  --no-preview
```

诊断就绪后会自动退出。确认终端输出 `synchronized=True`，并检查 `configs/calibration/lighthouse_config.json` 是否已写入。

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


| 支持的参数／配置项         | 参数作用             | 输入/输出 | 默认值/支持的值 |
| -------------------------- | -------------------- | --------- | --------------- |
| 源模板路径（位置参数 1）   | 标定模板文件路径     | 输入文件  | 必填，无默认值  |
| 目标文件路径（位置参数 2） | 本地标定配置生成路径 | 输出文件  | 必填，无默认值  |

编辑 `configs/calibration/umi/local/calibration.yaml`，将示例值替换为实测硬件与标定结果（矩阵约定及推导见 [configs/calibration/umi/README.md](configs/calibration/umi/README.md)）：


| 支持的参数／配置项            | 参数作用                                                                    | 输入/输出 | 默认值/支持的值                                                                                                   |
| ----------------------------- | --------------------------------------------------------------------------- | --------- | ----------------------------------------------------------------------------------------------------------------- |
| `schema`                      | 标定配置格式版本号                                                          | 输入值    | 必填，固定字符串`"umi_calibration_v1"`                                                                            |
| `camera_device`               | USB 相机视频设备 ID 或稳定设备路径                                          | 输入值    | 必填，非负整数（如`0` 对应 `/dev/video0`）或非空路径字符串（推荐 `/dev/v4l/by-path/...` 或 `/dev/v4l/by-id/...`） |
| `resolution`                  | 相机采集宽高`[width, height]`（px）                                         | 输入值    | 必填，2 个正整数列表                                                                                              |
| `fps`                         | 相机采集帧率（Hz）                                                          | 输入值    | 默认：`30`；支持：正数                                                                                            |
| `fourcc`                      | V4L2 四字符像素编码格式                                                     | 输入值    | 默认：`"MJPG"`；支持：4 字符编码串                                                                                |
| `intrinsics`                  | 鱼眼相机内参`[fx, fy, cx, cy]`（px）                                        | 输入值    | 必填，4 元列表且`fx, fy > 0`                                                                                      |
| `distortion`                  | `equidistant` 鱼眼 4 畸变系数 `[k1, k2, k3, k4]`                            | 输入值    | 必填，4 元浮点数列表                                                                                              |
| `tracker_camera`              | 相机系到 Tracker 系 4×4 米制变换矩阵$T_{\text{tracker}}^{\text{cam}}$      | 输入值    | 必填，4×4 合法 SE(3) 矩阵                                                                                        |
| `tracker_tcp`                 | 示教 TCP 系到 Tracker 系 4×4 米制变换矩阵$T_{\text{tracker}}^{\text{tcp}}$ | 输入值    | 必填，4×4 合法 SE(3) 矩阵                                                                                        |
| `gripper.min_marker_dist_mm`  | 夹爪全闭时双标记中心 3D 距离（mm）                                          | 输入值    | 必填，非负数且`< max_marker_dist_mm`                                                                              |
| `gripper.max_marker_dist_mm`  | 夹爪全开时双标记中心 3D 距离（mm）                                          | 输入值    | 必填，大于`min_marker_dist_mm`                                                                                    |
| `gripper.marker_size_mm`      | ArUco 黑色外框边长（mm）                                                    | 输入值    | 必填，正浮点数                                                                                                    |
| `gripper.dictionary_name`     | OpenCV ArUco 字典名称                                                       | 输入值    | 必填，如`"DICT_4X4_50"`                                                                                           |
| `gripper.left_finger_tag_id`  | 左指 ArUco 标记 ID                                                          | 输入值    | 必填，整数且与右指不同                                                                                            |
| `gripper.right_finger_tag_id` | 右指 ArUco 标记 ID                                                          | 输入值    | 必填，整数且与左指不同                                                                                            |
| `gripper.crop_reference`      | 可选像素裁剪框`{left_x, top_y, right_x, bottom_y}`                          | 输入值    | 默认：未设置（使用全图）；设置时运行时四周外扩 50 px                                                              |
| `time`                        | 时间偏移标定结果                                                            | 输出字段  | 初始填`null`；由第 2.4.2 节导入自动写入                                                                           |

若已通过外部鱼眼相机标定工具生成 `calib.yaml`（如放置在 `configs/calibration/umi/local/calib.yaml`，包含 `cam0.intrinsics`、`cam0.distortion_coeffs`、`cam0.resolution` 且 `cam0.distortion_model` 为 `fisheye` 或 `equidistant`），可直接使用导入命令自动填充 `calibration.yaml` 中的 `intrinsics`、`distortion` 与 `resolution`（命令实现见 [calibrate_import.py](src/handumi/scripts/calibrate_import.py)）：

```bash
# 从默认 configs/calibration/umi/local/calib.yaml 导入相机鱼眼内参、畸变系数与分辨率至 calibration.yaml
handumi calibrate import
```

```bash
# 从指定路径的 calib.yaml 导入相机标定内参至 calibration.yaml
handumi calibrate import \
  --input configs/calibration/umi/local/calib.yaml
```

导入命令校验几何配置后原子写回 `calibration.yaml`，保留已有的时间偏移。相机安装或采集模式变更后，按第 2.4 节重新标定并导入。


| 支持的参数／配置项   | 参数作用                                              | 输入/输出  | 默认值/支持的值                                                                               |
| -------------------- | ----------------------------------------------------- | ---------- | --------------------------------------------------------------------------------------------- |
| `--input` / 位置参数 | 指定外部鱼眼相机标定文件（YAML/JSON）路径（二者互斥） | 输入文件   | 默认：`configs/calibration/umi/local/calib.yaml`                                              |
| `--camera-key`       | 指定标定文件中的相机节点键名                          | 输入值     | 默认：优先读取`cam0`，无 `cam0` 时兼容顶层扁平结构                                            |
| `--calibration`      | 指定待填充的 UMI 标定配置文件路径                     | 输入兼输出 | 默认：读取`rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--rig-config`       | 指定 rig 配置文件路径                                 | 输入文件   | 默认：`configs/rig.yaml`                                                                      |

完成填写或日后变更分辨率、帧率、外参等任意硬件参数后，可按第 3.2 节运行 `handumi visualize --device vive` 检查画面与双标签开度（0–1 归一化显示）。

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


| 支持的参数／配置项      | 参数作用                                | 输入/输出  | 默认值/支持的值                                                                               |
| ----------------------- | --------------------------------------- | ---------- | --------------------------------------------------------------------------------------------- |
| `--board-height-m`      | 标签印刷平面高出真实桌面的垂直高度（m） | 输入值     | `table` 必填（无默认）；非负有限浮点数（如 `0`、`0.0082`）                                    |
| `--calibration`         | 指定 UMI 几何与时间标定文件路径         | 输入文件   | 默认：`rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml`     |
| `--session-calibration` | 指定输出桌面会话文件路径                | 输出文件   | 默认：`rig.yaml` 的 `umi.session_calibration` 或 `configs/calibration/umi/local/session.yaml` |
| `--rig-config`          | 指定 rig 配置文件路径                   | 输入文件   | 默认：`configs/rig.yaml`                                                                      |
| `--survive-configfile`  | 指定 libsurvive 基站配置文件路径        | 输入文件   | 默认：`configs/calibration/lighthouse_config.json`                                            |
| `--capture-output`      | 额外导出桌面观测 JSON 路径              | 输出文件   | 默认：未设置（仅保留于诊断目录）                                                              |
| `--no-preview`          | 关闭采集期间 Rerun 实时预览窗口         | 行为控制项 | 默认开启预览                                                                                  |
| `--stationary`          | 兼容旧版停稳参数标志                    | 行为控制项 | `table` 默认已启用停稳采集，无需传入；且忽略 `--duration`                                     |

求解成功后，必须执行独立验证且通过后方可用于正式录制；验证失败或中断会阻止使用该会话，重新验证通过可恢复。

```bash
# 对已保存的 session.yaml 进行独立多视角验证
handumi calibrate umi verify-table \
  --stationary \
  --duration 60
```

保持标定板原位不动，依次覆盖至少 4 个不同视角。使用示例中的 `--stationary` 时，每个视角停稳收满 15 帧。通过阈值（RMS ≤ 8 mm / 1°、重投影中位数 ≤ 3 px / P95 ≤ 10 px）后即可移走标定板。若日后基站移动或 `lighthouse_config.json` 变化，须将板放回原位重跑 `verify-table`，失败时需重跑 `table` 与 `verify-table` 并更换录制目录。


| 支持的参数／配置项      | 参数作用                         | 输入/输出                  | 默认值/支持的值                                    |
| ----------------------- | -------------------------------- | -------------------------- | -------------------------------------------------- |
| `--duration`            | 验证阶段采集持续时长（s）        | 输入值                     | 默认：`30`；支持：正浮点数（示例为 `60`）          |
| `--stationary`          | 启用每视角 15 帧的停稳采集约束   | 行为控制项                 | `verify-table` 默认关闭（连续采集）                |
| `--calibration`         | 指定 UMI 标定文件路径            | 输入文件                   | 同`table`                                          |
| `--session-calibration` | 指定待验证的桌面会话文件路径     | 输入兼输出（更新验证状态） | 同`table`                                          |
| `--rig-config`          | 指定 rig 配置文件路径            | 输入文件                   | 默认：`configs/rig.yaml`                           |
| `--survive-configfile`  | 指定 libsurvive 基站配置文件路径 | 输入文件                   | 默认：`configs/calibration/lighthouse_config.json` |
| `--capture-output`      | 额外导出验证观测 JSON 路径       | 输出文件                   | 默认：未设置                                       |
| `--no-preview`          | 关闭 Rerun 实时预览窗口          | 行为控制项                 | 默认开启预览                                       |

#### 2.3.2 Vive Tracker 三点法标定

本方式仅需已完成第 2.1 节 Lighthouse 基站标定，无需相机、`calibration.yaml` 与标定板；若此前曾生成 `session.yaml`，切换前须删除旧 `session.yaml` 或在运行时显式传入 `--survive-frame`。

![桌面标定俯视图和侧视图。O 在左前侧，从 O 向右取 X，朝桌内取 Y，正 Z 朝上。h 为 Tracker 到桌面的垂直距离。](docs/images/desk_frame_calibration.svg)

1. **桌面贴点**：在平整桌面贴出 `O`（左前原点）、`X`（平行桌前边向右，例如 40 cm，定 `+X`）与 `Y`（朝桌内，例如用直角尺垂直 `O→X` 量出 40 cm，定 `+Y` 一侧），三点须不共线且处于基站视野内。
2. **高度配置**：UMI 放平至桌面时，Tracker 底部距桌面固定高度为 `h = 178 mm`（`0.178 m`），已在 `configs/rig.yaml`（模板见 [configs/rig.example.yaml](configs/rig.example.yaml)）的 `umi` 段配置。`rig.yaml` 相关配置项如下：


| 支持的参数／配置项        | 参数作用                                     | 输入/输出     | 默认值/支持的值                                                  |
| ------------------------- | -------------------------------------------- | ------------- | ---------------------------------------------------------------- |
| `umi.vive_table_height_m` | UMI 放平时 Tracker 底部距桌面的垂直高度（m） | 输入值        | 本机配置：`0.178`；未配置时回退 `0`；支持：有限浮点数            |
| `umi.survive_frame`       | 默认读取或保存的三点法`desk.frame` 路径      | 输入/输出文件 | 默认：未设置（使用`configs/calibration/umi/local/desk.frame`）   |
| `umi.survive_configfile`  | 默认 libsurvive 基站配置路径                 | 输入文件      | 默认：未设置（使用`configs/calibration/lighthouse_config.json`） |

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


| 支持的参数／配置项     | 参数作用                                   | 输入/输出 | 默认值/支持的值                                                             |
| ---------------------- | ------------------------------------------ | --------- | --------------------------------------------------------------------------- |
| `--frame-height`       | 覆盖采样时 Tracker 原点高出桌面的高度（m） | 输入值    | 默认：读取`rig.yaml`（`0.178`），未配置为 `0`；支持：浮点数                 |
| `--output`             | 指定生成的`desk.frame` 保存路径            | 输出文件  | 默认：读取`umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--rig-config`         | 指定 rig 配置文件路径                      | 输入文件  | 默认：`configs/rig.yaml`                                                    |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径           | 输入文件  | 默认：`configs/calibration/lighthouse_config.json`                          |

```bash
# 加载 desk.frame 并实时打印桌面坐标系位姿以供人工放回三点核对
handumi calibrate umi verify-vive-table
```

将 UMI 放平放回 `O`、`X`、`Y` 标记处：若取 40 cm 正交标记且 `h = 0.178 m`，终端输出的 `x_m,y_m,z_m` 应分别接近 `(0, 0, 0.178)`、`(0.40, 0, 0.178)`、`(0, 0.40, 0.178)`，垂直抬起时 `z_m` 增大；核对无误后按 `Ctrl+C` 退出。桌子移动需重跑 `vive-table`；基站移动或 `lighthouse_config.json` 变化需先按第 2.1 节重标定基站再重采三点。


| 支持的参数／配置项     | 参数作用                           | 输入/输出 | 默认值/支持的值                                                             |
| ---------------------- | ---------------------------------- | --------- | --------------------------------------------------------------------------- |
| `--survive-frame`      | 指定待核对的`desk.frame` 文件路径  | 输入文件  | 默认：读取`umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--frame-height`       | 仅用于终端提示参考放平高度`h`（m） | 输入值    | 默认：读取`rig.yaml`（`0.178`），未配置为 `0`                               |
| `--rig-config`         | 指定 rig 配置文件路径              | 输入文件  | 默认：`configs/rig.yaml`                                                    |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径   | 输入文件  | 默认：`configs/calibration/lighthouse_config.json`                          |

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

完成第 2.2 节基础硬件配置后，执行导入命令将外参与时间偏移合并写入 `calibration.yaml`（命令定义见 [calibrate_umi.py](src/handumi/scripts/calibrate_umi.py)）：

```bash
# 将外部 tracker_camera.yaml 中的外参（默认 T_cam_tracker 自动求逆为 T_tracker_cam）与时间偏移导入 calibration.yaml
handumi calibrate umi import-tracker-camera
```

导入命令写入 `tracker_camera` 及 `time`（含 `acceptance: external`、`capture_backend: v4l2`、`timestamp_source`、`offset_s`）并完成完整性校验。全链路已统一采用 V4L2 驱动单调时间戳，因此导入时**必须**在 `tracker_camera.yaml` 中或通过 `--timestamp-source <eof|soe>` 声明采集时的驱动取戳点（`handumi mcap` 会将驱动实际返回的取戳点随图像话题写入 MCAP，并在录制结束时显示该值）。若 `tracker_camera` 有变化，按第 2.5 节更新依赖该外参的 `tracker_tcp`。


| 支持的参数／配置项   | 参数作用                                                                               | 输入/输出  | 默认值/支持的值                                                                               |
| -------------------- | -------------------------------------------------------------------------------------- | ---------- | --------------------------------------------------------------------------------------------- |
| `--input`            | 指定外部外参与时间标定 YAML 文件路径                                                   | 输入文件   | 默认：`configs/calibration/umi/local/tracker_camera.yaml`                                     |
| `--no-invert`        | 若外部`tracker_camera.yaml` 已是 $T_{\text{tracker}}^{\text{cam}}$，跳过默认的矩阵求逆 | 行为控制项 | 默认关闭（自动将$T_{\text{cam}}^{\text{tracker}}$ 求逆为 $T_{\text{tracker}}^{\text{cam}}$）  |
| `--timestamp-source` | 声明外部时间偏移对应的 V4L2 驱动取戳点（`eof` 或 `soe`）                               | 行为控制项 | 未在外部 YAML 声明时必填                                                                      |
| `--calibration`      | 指定待写入的 UMI 标定配置文件路径                                                      | 输入兼输出 | 默认：读取`rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--rig-config`       | 指定 rig 配置文件路径                                                                  | 输入文件   | 默认：`configs/rig.yaml`                                                                      |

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

若已有视频（如 `.mp4` / `.avi`）或第 2.4.1 节采集的 ROS2 MCAP 目录 / `.mcap` 文件，可通过 `--input` 离线求解。附加 `--apply-calibration` 可同时将结果写回 `calibration.yaml`：

```bash
# 从已有 MCAP 录包离线标定并同步更新 calibration.yaml 中的 tracker_tcp
handumi calibrate umi vive-tcp \
  --input outputs/calib-mcap \
  --output configs/calibration/umi/local/tracker_tcp.yaml \
  --apply-calibration
```


| 支持的参数／配置项    | 参数作用                                                                                                                                                                             | 输入/输出              | 默认值/支持的值                                                                               |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------- | --------------------------------------------------------------------------------------------- |
| `--output`            | 指定输出的 Vive Tracker 到 TCP 外参 YAML 文件路径                                                                                                                                    | 输出文件               | 默认：`configs/calibration/umi/local/tracker_tcp.yaml`                                        |
| `--input`             | 可选离线视频文件、`.mcap` 文件或 rosbag2 目录路径；省略时打开相机实时采集                                                                                                            | 输入文件/目录          | 默认：未设置（实时采集相机画面）                                                              |
| `--u-tag-tcp`         | 指定双 tag 坐标系`u_tag` 到 TCP 的外参 YAML 文件路径                                                                                                                                 | 输入文件               | 默认：`configs/calibration/T_u_tag_tcp.yaml`                                                  |
| `--aruco-config`      | 指定夹爪双 ArUco 标签定义 YAML 文件路径（字典、标签尺寸与左右指 ID）                                                                                                                 | 输入文件               | 默认：`configs/calibration/gripper_aruco.yaml`                                                |
| `--tracker-camera`    | 可选外部`tracker_camera.yaml` 路径（默认按 $T_{\text{cam}}^{\text{tracker}}$ 自动求逆转换为 $T_{\text{tracker}}^{\text{cam}}$）；省略时使用 `calibration.yaml` 中的 `tracker_camera` | 输入文件               | 默认：未设置（读取`calibration.yaml`）                                                        |
| `--no-invert`         | 配合`--tracker-camera` 使用：若外部文件已是 $T_{\text{tracker}}^{\text{cam}}$，跳过默认求逆                                                                                          | 行为控制项             | 默认关闭                                                                                      |
| `--calibration`       | 指定读取相机内参/ArUco 参数（及`--apply-calibration` 写回目标）的 UMI 标定文件                                                                                                       | 输入（加开关时兼输出） | 默认：读取`rig.yaml` 的 `umi.calibration` 或 `configs/calibration/umi/local/calibration.yaml` |
| `--rig-config`        | 指定 rig 配置文件路径                                                                                                                                                                | 输入文件               | 默认：`configs/rig.yaml`                                                                      |
| `--duration`          | 实时相机采集持续时长（s，仅未传`--input` 时生效）                                                                                                                                    | 输入值                 | 默认：`5`；支持：正有限浮点数                                                                 |
| `--min-frames`        | 求解所需的最少有效内点双 tag 观测帧数                                                                                                                                                | 输入值                 | 默认：`10`；支持：正整数                                                                      |
| `--max-frames`        | 有效观测帧数上限（达到后提前结束采集或离线遍历）                                                                                                                                     | 输入值                 | 默认：不限；支持：`>= --min-frames` 的正整数                                                  |
| `--frame-stride`      | 离线视频或 MCAP 输入的抽帧步长                                                                                                                                                       | 输入值                 | 默认：`1`（逐帧处理）；支持：正整数                                                           |
| `--image-topic`       | 离线 MCAP 输入读取的压缩图像 topic 名称                                                                                                                                              | 输入标识               | 默认：`/camera/image_raw/compressed`                                                          |
| `--no-preview`        | 实时采集时关闭 Rerun 双标签与`u_tag` 坐标轴预览窗口                                                                                                                                  | 行为控制项             | 默认开启预览                                                                                  |
| `--apply-calibration` | 将求解得到的 `tracker_tcp` 同步写回 `calibration.yaml` | 行为控制项 | 默认关闭（仅写 `--output`） |

- **输出内容与质量核对**：输出 YAML（`schema: umi_vive_tcp_v1`）包含最终 `tracker_tcp` 以及中间变换 `camera_tcp`、`camera_u_tag`、`u_tag_tcp`、`tracker_camera` 与质量指标 `metrics`（总帧数、有效帧数、内点帧数、平移/旋转 RMS、双标签中心间距均值与标准差、两标签法向夹角中位数、鱼眼重投影中位数/P95）。实时预览采用左右双栏布局：左栏在 2D 相机画面上同步叠加 `u_tag` 与标定 `TCP` 三轴（红=`+X`、绿=`+Y`、蓝=`+Z`）及青色 `u_tag → TCP` 连线；右栏在 3D 视图中以 Tracker 为原点显示 `Tracker`、`Camera`、`u_tag` 与最终标定 `TCP` 坐标系，便于现场核对位置与朝向。
- **应用与核验**　若使用 `--tracker-camera` 提供了不同的相机外参，`--apply-calibration` 会同时写入新外参并清空旧时间偏移。完成时间偏移导入后，按第 3.2 节检查 Tracker、Camera 与 TCP 的相对位姿。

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
ros2 launch hand_eye_mcap_capture hardware.launch.py \
  arm_config:=/path/to/rm_75_config.yaml \
  wrist_video_device:=/dev/v4l/by-path/实际端口-video-index0
```

在终端二确认板型、相机内参和实测运动围栏 `keepout.local.yaml`，再启动采集。将 `camera_config` 替换为这台腕部相机的鱼眼内参文件：

```bash
export DATASET_ROOT="$PWD/dataset"
ros2 run hand_eye_mcap_capture keyboard_hand_eye_capture --ros-args \
  -p camera_config:=/path/to/EndEffectorCalib.yaml \
  -p keepout_config:="$PWD/keepout.local.yaml"
```

示教到能看清标定板的位置，待机械臂静止后按 `r` 保存参考位。按 `a` 开始自动采集，空格可暂停，采满后按 `q` 保存 MCAP。用下节的 `solve_hand_eye` 生成腕部外参。

**离线求解外参。** 在已加载上述环境的标定工作区中，将 `<时间戳>` 换成本次采集的会话时间戳。复算已有会话时，用 `--output` 指定新目录。

```bash
session="dataset/hand_eye/session_<时间戳>"
ros2 run hand_eye_calibration_solver solve_hand_eye --input "$session"
cat "$session/hand_eye_result/T_cam_end.yaml"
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

本节测量 `T_table_base`，将 RM75B 控制器基坐标系中的点转换到录制示教时的桌面坐标系，保留底座的实际高度和倾斜。准备第 2.3.2 节生成的 `desk.frame`、第 2.4 节的手持相机与 Tracker 标定、第 2.6 节的腕相机内外参。第 3.4 节录制时使用同一份 `desk.frame`。从 HandUMI 仓库根目录操作。手持端和腕部可先后采集，期间保持底座、桌面基准和标签固定。[摆位示意与计算公式](docs/source/physical_robots/rm75b_table_base_calibration.md)

#### 2.7.1 布置标签并创建会话目录

在 `configs/rig.yaml` 的 `deployment.lab` 填写本实验室标识。选一枚标签定义地图坐标系，将标签沿桌面两个方向分散布置，使相邻手持视角能通过共同标签连到地图锚点。单锚点也可用多视角求解。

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

机器人桌面求解会逐个核对含手持图像的 MCAP 分片。录包取戳点须与 UMI 标定中的 `time.timestamp_source` 一致；缺少取戳点的旧录包须重新录制。

在终端按空格或回车开始录制。移动手持相机，在正上方、左、右、前、后及不同高度的斜上方分别停稳，尽量让多枚标签的四角同时清晰入镜。地图锚点建议覆盖约六个视角，其余登记的标签也应从多个位置拍清。同一次停稳可为画面中的多枚标签各提供一个视角。全部采完后再按空格或回车保存。离线求解时，程序按已标定的时间偏移插值 Tracker 位姿并自动选帧。录制参数见第 2.1.1 节。

#### 2.7.3 填写求解配置

```bash
# 将示例配置复制到本次标定会话
cp \
  configs/rm75b-table-session.example.yaml \
  "$session/config.yaml"
```

编辑 `$session/config.yaml`，填写文件路径、标签族、`tags` 中各标签的实测检测边长 `size_m`（米），以及定义地图坐标系的 `anchor_tag_id`。所有登记标签的有效观测均可参与拟合。迁移旧会话时，按样例更新求解配置，把验收参数迁到第 2.7.6 节的 `val_config.yaml`，然后用已有手持和腕部求解数据重新运行 `solve`。[求解配置示例](configs/rm75b-table-session.example.yaml)

旧会话若使用 `wrist/R*` 和 `wrist/V*` 采样目录，在两份配置中分别省略 `wrist_solve_mcap` 和 `wrist_verify_mcap`。

#### 2.7.4 自动采集腕部求解姿态

使用独立 ROS 2 工作区 `hand_eye_calibration_mcap` 采集腕部姿态。以下路径假设两个仓库位于同一父目录。[桌面离散 AprilTag 采集说明](../hand_eye_calibration_mcap/README.md#采集桌面离散-apriltag)

按第 2.6 节启动 `hardware.launch.py` 并加载同一工作区环境后，按该文档第 7.1–7.3 节执行采集：

1. 在 `table_apriltags.local.yaml` 中设置 `target_type: discrete_apriltags`，将 `tagFamily`、`tagSize`（或 `tagSizes`）及可选 `tagIds` 与第 2.7.3 节登记的桌面标签保持一致。从已登记标签中选择一枚作为采集主标签 `primaryTagId`（也可用启动参数 `-p primary_tag_id:=<ID>` 设置）。
2. 启动 `ros2 run hand_eye_mcap_capture keyboard_hand_eye_capture` 时，传入 `-p board_config:="$PWD/table_apriltags.local.yaml"`、`-p camera_config:=/绝对路径/腕相机内参.yaml`、第 2.6 节已标定的 `-p prior_path:=/绝对路径/T_cam_end.yaml` 与实测围栏 `-p keepout_config:="$PWD/keepout.local.yaml"`。相机内参和手眼外参在 HandUMI 会话中使用同一份标定。
3. 示教使腕相机看清采集主标签，待机械臂静止后按 `r` 设参考位，再按 `a` 自动采集多个视角。尽量让腕相机从多个方向覆盖已登记标签。空格暂停，`a` 继续，`q` 保存退出。将生成的 `dataset/table_tag/session_<时间>/` 路径填入 HandUMI 会话的 `wrist_solve_mcap`。也可填写该会话下的 `bag/` 或单文件录包的 `.mcap` 路径。相对路径以 HandUMI 会话目录为准。

录包含原始腕图和法兰位姿。采集节点用停稳后的关节反馈和 URDF 正运动学得到 `base_link` 下的 Link7 法兰位姿。

#### 2.7.5 离线求解基座位姿

回到 HandUMI 的 Python 3.12 终端执行离线求解。

```bash
# 选择本次采集的会话目录
session="$PWD/outputs/rm75b-table-01"
# 求解基座在桌面系中的位姿
uv run handumi calibrate robot-table solve \
  --session "$session"
```

在会话目录的 `solution.json` 查看 `geometry.T_table_base` 和标签地图。`geometry.wrist_fit_tag_ids` 列出实际参与腕部拟合的标签。候选部署保存为 `candidate.yaml`，标记为 `verified: false`。配对、角点和剔除原因见会话中的观测报告。


| 支持的参数／配置项 | 参数作用                       | 输入/输出      | 默认值/支持的值        |
| ------------------ | ------------------------------ | -------------- | ---------------------- |
| `--session`        | 指定含`config.yaml` 的会话目录 | 输入兼输出目录 | 必填                   |
| `--rig-config`     | 部署配置                       | 输入文件       | 默认`configs/rig.yaml` |

#### 2.7.6 用新腕部机位独立验收

发布实机标定前必须完成独立验收。按第 2.7.4 节另录腕部 MCAP，采集可在求解前或求解后进行。选择一枚可用于建图的标签作为采集主标签，从至少四个彼此不同且未用于求解的停稳机位采集。验收时，每个机位可用任意已建图标签。

复制验收配置示例并填写独立录包路径 `wrist_verify_mcap`。在 `tags` 中选出要统计的标签，`size_m` 使用求解配置中同 ID 的检测边长（米）。省略 `tags` 时使用求解配置中的全部标签。迁移旧配置时删除 `limits_mm`。如需复核尺度，在 `center_distance_m.tag_ids` 填写两枚已建图标签的 ID，在 `center_distance_m.measured_m` 填写两枚标签的实测中心距（米）。[验收配置示例](configs/rm75b-table-validation.example.yaml)

```bash
cp \
  configs/rm75b-table-validation.example.yaml \
  "$session/val_config.yaml"
```

填写 `val_config.yaml` 后，在 HandUMI 的 Python 3.12 终端运行验收。

```bash
uv run handumi calibrate robot-table verify \
  --session "$session"
```

终端打印各标签的有效观测数、相对地图同 ID 中心的平均水平偏差和平均垂直偏差，缺测标签显示“无有效观测”。垂直偏差取 Z 差绝对值再求平均。程序还打印标签平面相对桌面的倾角，先对每枚标签的有效观测平均，再对有观测的标签等权平均。偏差由操作者复核。

`verification.json` 保存汇总、逐组误差及可用的锚点基线。机位不足或重复时，终端和报告会给出提示。填写实测中心距后，报告会列出标签对、地图三维中心距和尺量偏差。修改验收标签或实测中心距后，用原解和独立录包重新运行 `verify`。改动求解数据或配置后，重新求解并用独立录包验收新解。


| 支持的参数／配置项 | 参数作用                                            | 输入/输出      | 默认值/支持的值        |
| ------------------ | --------------------------------------------------- | -------------- | ---------------------- |
| `--session`        | 指定含`config.yaml` 和 `val_config.yaml` 的会话目录 | 输入兼输出目录 | 必填                   |
| `--rig-config`     | 共用的 rig 配置选项，验收使用会话中的求解结果       | 输入文件       | 默认`configs/rig.yaml` |

#### 2.7.7 发布本机部署标定

核对第 2.7.6 节生成的 `verification.json` 后运行发布命令。

```bash
uv run handumi calibrate robot-table publish \
  --session "$session"
```

发布要求至少四个有效独立机位，且验收报告与当前会话匹配。RM75B 模型根 `base_link` 与 SDK base 重合。发布通过后，部署文件保存 `robot_from_table = inv(T_table_base)` 并标记为 `verified: true`。默认写入 `configs/calibration/table/local/rm75b.yaml`，也可由 rig 指定路径。发布失败会保留上一份部署。


| 支持的参数／配置项 | 参数作用                     | 输入/输出 | 默认值/支持的值        |
| ------------------ | ---------------------------- | --------- | ---------------------- |
| `--session`        | 读取候选标定和本次验收报告   | 输入目录  | 必填                   |
| `--rig-config`     | 读取实验室标识和本机部署路径 | 输入文件  | 默认`configs/rig.yaml` |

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

终端输出 `Tracker=...; Battery=XX%; ArUco=...; synchronized=...`。诊断在采集就绪并收到 Tracker 电量后自动退出。若 10 秒内采集仍未就绪，或 20 秒内仍未同时满足采集与电量条件，命令报错退出。支持的参数见第 2.1.2 节。

### 3.2 实时预览与低电量报警

预览模式可在时间标定前使用，无桌面标定时在 `libsurvive` 世界坐标下显示；可通过临时调高阈值现场验证低电量报警：

```bash
# 打开 Vive 实时 Rerun 预览并临时将低电量报警阈值设为 99% 验证报警
handumi visualize \
  --device vive \
  --low-battery-percent 99
```

如需检查相机与 Tracker 的空间安装关系，可改传 `--spatial-view`；支持参数见第 2.1.2 节。

诊断、预览和录制均会在 Tracker 未充电且电量低于阈值（默认 `15%`）时在终端高亮告警并响铃。持续预览或录制期间，每 30 秒或电量下降时会再次告警。

### 3.3 （可选）时间漂移独立标定

整条 Vive UMI 链路（`mcap`、`calibrate umi`、`visualize/doctor --device vive`、`record --device vive`、`convert-umi`）在 64 位 Linux 下统一使用 V4L2 驱动 `CLOCK_MONOTONIC` 时间戳（MJPG），`calibration.yaml` 中的 `time` 须包含驱动取戳点 `timestamp_source`（`eof` 或 `soe`）。若已通过外部导入声明或先前时间标定写入了有效 V4L2 `time` 且硬件链路未变化，可跳过本节；若尚未标定或更换了相机／USB 链路，可按 [Vive UMI 时间标定](docs/source/workflows/vive_umi_rm75b.md#3-标定原生时间偏移) 采集 AprilGrid 观测并直接更新 `time`：

```bash
handumi calibrate umi time --duration 30
```

`handumi calibrate umi time` 参数定义见 [calibrate_umi.py](src/handumi/scripts/calibrate_umi.py)：

| 支持的参数／配置项     | 参数作用                                                                  | 输入/输出     | 默认值/支持的值                                                            |
| ---------------------- | ------------------------------------------------------------------------- | ------------- | -------------------------------------------------------------------------- |
| `--v4l2`               | 兼容参数（`time` 始终使用 V4L2 驱动时间戳并记录 `timestamp_source`）      | 行为控制项    | 默认行为，可选传入                                                         |
| `--duration`           | 实时采集时长（秒），至少 `4` 秒                                           | 输入值        | 默认：`30.0`                                                               |
| `--calibration`        | 指定读取与回写的 UMI 标定配置文件                                         | 输入/输出文件 | 默认：读取 `rig.yaml` 或 `configs/calibration/umi/local/calibration.yaml`  |
| `--rig-config`         | 指定 rig 配置文件路径                                                     | 输入文件      | 默认：`configs/rig.yaml`                                                   |
| `--survive-configfile` | 指定 libsurvive 基站配置文件路径                                          | 输入文件      | 默认：读取 `rig.yaml` 或 `None`                                            |
| `--input`              | 从已保存的离线观测 JSON 求解，不实时打开相机与 Tracker                    | 输入文件      | 可选；省略时实时采集                                                       |
| `--capture-output`     | 将本次采集到的原始观测另存为 JSON（便于离线复用或排查）                   | 输出文件      | 可选；省略时不保存                                                         |
| `--no-preview`         | 采集时关闭实时预览窗口                                                    | 行为控制项    | 默认开启预览                                                               |

### 3.4 数据集录制与续录

正式录制要求 `calibration.yaml` 中已配置有效时间偏移 `time`（见第 2.4.2 节或第 3.3 节）和桌面标定（`desk.frame` 或已通过 `verify-table` 的 `session.yaml`）。两份桌面文件同时存在时，用 `--survive-frame` 或 `--session-calibration` 指定其一。请先试录静止、平移旋转和夹爪开合片段，确认 TCP 贴近桌面时高度接近 `0`，再批量采集。

录制前，插入鱼眼相机，列出相机的稳定路径及其指向的设备节点。

```bash
ls -l \
  /dev/v4l/by-path/*-video-index0
```

如果链接指向 `../../video0`，用 `ffplay`（由系统的 `ffmpeg` 软件包提供）预览 `/dev/video0`。有多台相机时，将命令中的 `/dev/video0` 换成其他候选节点，逐个预览并确认哪一路是要录制的鱼眼画面。确认后按 `q` 退出预览。

```bash
ffplay -f v4l2 -input_format mjpeg /dev/video0
```

将确认的相机对应的 `/dev/v4l/by-path/...-video-index0` 完整路径填入 `configs/calibration/umi/local/calibration.yaml` 的 `camera_device` 字段。如果 `configs/rig.yaml` 中的 `umi.calibration` 指向其他标定文件，就修改那份文件的 `camera_device`。`handumi record --device vive` 从这份 UMI 标定文件读取相机设备。

```bash
handumi record --device vive --output-dir outputs/umi-demo-raw --task 'Pick and place'
# 退出录制后计算夹爪开度并离线编码
handumi dataset convert-umi outputs/umi-demo-raw --output outputs/umi-demo \
  --gripper-max-gap-ms 500
```

- 空格或回车开始和保存，Esc 取消当前段或退出待录状态。Rerun 预览繁忙时会跳过预览帧，
  `--no-preview` 可关闭窗口。
- 原始目录保存未重新编码的 MJPEG AVI、相机时间与序号、Vive 追踪和标定快照。
  正常保存后终端显示该段的帧数和实测 FPS。缺帧、停流或写盘异常的片段会保留并标记。
- 使用相同录制配置加 `--resume` 追加原始数据。用 `--dry-run` 提前检查参数与标定。
- 转换在独立目录生成带 30 FPS H.264 视频的 LeRobot 数据集。ArUco 漏检有前后实测值且
  间隔在上限内时按时间插值，无法补全的片段跳过并写入转换报告。

`handumi record` 参数定义见 [record_umi_raw.py](src/handumi/scripts/record_umi_raw.py)：

| 支持的参数／配置项      | 参数作用                                                                                   | 输入/输出  | 默认值/支持的值                                                               |
| ----------------------- | ------------------------------------------------------------------------------------------ | ---------- | ----------------------------------------------------------------------------- |
| `--device`              | 选择使用的追踪设备后端                                                                     | 输入值     | 默认：`vive`；支持：`vive`                                                   |
| `--side`                | 逻辑操作臂侧别                                                                             | 输入值     | 默认：`right`；支持：`right`                                                  |
| `--fps`                 | 同步采样帧率（Hz）                                                                         | 输入值     | 默认：`30`；支持：`30`                                                        |
| `--calibration`         | 指定 UMI 标定配置文件                                                                      | 输入文件   | 默认：读取 `rig.yaml` 或 `configs/calibration/umi/local/calibration.yaml`     |
| `--session-calibration` | 显式指定 AprilGrid `session.yaml`（与 `--survive-frame` 互斥）                             | 输入文件   | 默认：自动探测或读 `rig.yaml`（`configs/calibration/umi/local/session.yaml`） |
| `--survive-frame`       | 显式指定三点法 `desk.frame`（与 `--session-calibration` 互斥）                             | 输入文件   | 默认：自动探测 `umi.survive_frame` 或 `configs/calibration/umi/local/desk.frame` |
| `--survive-configfile`  | 指定 libsurvive 基站配置路径                                                               | 输入文件   | 默认：读取 `rig.yaml` 或 `None`                                               |
| `--rig-config`          | 指定 rig 配置文件路径                                                                      | 输入文件   | 默认：`configs/rig.yaml`                                                      |
| `--output-dir`          | 指定原始录制输出目录                                                                       | 输出目录   | 默认：`outputs/umi_record_<年月日时分秒>`                                     |
| `--repo-id`             | 设置写入元数据与后续转换使用的仓库标识                                                     | 输入值     | 默认：`"crystal/umi"`                                                         |
| `--task`                | 设置录制的任务描述文本                                                                     | 输入值     | 默认：`"pick and place"`                                                      |
| `--num-episodes`        | 本次最多保存的片段数（`0` 表示不限制，手动退出）                                           | 输入值     | 默认：`0`；支持：非负整数                                                     |
| `--low-battery-percent` | Tracker 未充电低电量报警百分比阈值                                                         | 输入值     | 默认：读取 `rig.yaml` 或 `15`；支持：`0`–`100` 整数（`0` 关闭）               |
| `--resume`              | 在已有的 `--output-dir` 上续录（需与 `--output-dir` 同用，且任务、仓库标识与标定快照一致） | 行为控制项 | 默认关闭                                                                      |
| `--dry-run`             | 仅校验参数、标定与输出目录后退出，不启动采集                                               | 行为控制项 | 默认关闭                                                                      |
| `--no-preview`          | 关闭 Rerun 实时预览窗口                                                                    | 行为控制项 | 默认开启预览                                                                  |

`handumi dataset convert-umi` 参数定义见 [convert_umi.py](src/handumi/scripts/convert_umi.py)：

| 支持的参数／配置项     | 参数作用                                                      | 输入/输出 | 默认值/支持的值                           |
| ---------------------- | ------------------------------------------------------------- | --------- | ----------------------------------------- |
| `source`（位置参数）   | 原始录制目录路径                                              | 输入目录  | 必填，无默认值                            |
| `--output`             | 指定转换后生成的 LeRobot v3 数据集目录路径                    | 输出目录  | 必填，无默认值                            |
| `--gripper-max-gap-ms` | ArUco 漏检时允许按时间插值补全的最大间隔上限（ms）            | 输入值    | 默认：`500`；支持：非负整数               |
| `--encoder`            | 指定离线视频 H.264 编码后端                                   | 输入值    | 默认：`auto`；支持：`auto`、`cpu`、`gpu` |

在 Jetson Orin 上，`auto` 先探测 NVIDIA GStreamer 硬解和 NVENC，探测通过后用同一次解码供 ArUco 检测和视频编码。探测失败时沿用 PyAV 编码器选择，`--encoder cpu` 可运行全软件对照，`--encoder gpu` 要求硬件后端可用。

详细操作和实机验收见 [Vive UMI 工作流](docs/source/workflows/vive_umi_rm75b.md#5-原始录制与离线转换)。

## 4 数据检查

### 4.1 录制质量检查

```bash
# 对转换完成的数据集执行离线跟踪、同步与健康检查
handumi validate \
  outputs/umi-demo
```

结果写入 `outputs/umi-demo/meta/handumi_quality.json`；若存在异常请先排查后重检，第 5.1 节 TCP 导出将自动跳过 `rejected` 段。参数定义见 [validate.py](src/handumi/scripts/validate.py)。


| 支持的参数／配置项    | 参数作用                         | 输入/输出  | 默认值/支持的值                           |
| --------------------- | -------------------------------- | ---------- | ----------------------------------------- |
| `dataset`（位置参数） | 本地数据集目录路径或 Hub repo id | 输入目录   | 必填，无默认值                            |
| `--episodes`          | 逗号分隔的指定检查回合索引       | 输入值     | 默认：`None`（检查全部回合）              |
| `--jobs`              | 并行评分工作进程数               | 输入值     | 默认：`None`（自动）；`1` 按顺序处理      |
| `--strict`            | 任意回合被拒绝时以状态码`2` 退出 | 行为控制项 | 默认关闭                                  |
| `--quality-config`    | 质量检查阈值配置文件             | 输入文件   | 默认：`configs/quality.yaml`              |
| `--report`            | 自定义输出质量报告 JSON 路径     | 输出文件   | 默认：`DATASET/meta/handumi_quality.json` |
| `--source`            | 待验证的特征列名                 | 输入值     | 默认：`"observation.state"`               |
| `--revision`          | Hub 数据集修订分支或版本         | 输入值     | 默认：`"main"`                            |
| `--dry-run`           | 仅打印校验计划，不加载数据       | 行为控制项 | 默认关闭                                  |
| `--help-advanced`     | 显示高级选项帮助并退出           | 行为控制项 | 默认关闭                                  |

### 4.2 录制数据回放

录制生成的原始 LeRobot 数据集可通过 `handumi dataset viz` 在 Rerun 中同步回放相机画面、三维跟踪位姿（`Tracking poses`）、夹爪开合度（`Gripper openness`）以及 `state`、`action` 曲线。三维面板显示录制参考系（例如标定后的 `Table`）的原点与 XYZ 三轴，以及启用侧的 Tracker 和 TCP 位姿。旧录制可用数据集内嵌的标定计算 TCP。没有可用 TCP 数据或标定时，只显示 Tracker。

默认加载全部回合，可通过 Rerun 左侧 Recordings 列表切换，也可用 `--start-episode` 和 `--end-episode` 指定包含端点的区间。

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

若在无桌面环境的远程机器（如 Jetson 无显示器）上查看，可追加 `--mode distant` 并在本地执行 `rerun rerun+http://<IP>:9876/proxy`（或浏览器访问 `http://<IP>:9090`），或追加 `--save --output-dir outputs/viz` 按回合导出 `.rrd` 文件后在本地用 `rerun outputs/viz/*.rrd` 打开。


| 支持的参数／配置项                      | 参数作用                                                                                                    | 输入/输出  | 默认值/支持的值                                                                            |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------- | ---------- | ------------------------------------------------------------------------------------------ |
| `dataset`（位置参数）                   | 本地 LeRobot 数据集目录路径或 Hub repo id                                                                   | 输入目录   | 必填，无默认值                                                                             |
| `--start-episode`                       | 回放起始回合索引（0-based，含该回合）                                                                       | 输入值     | 默认：`None`（不指定则从第 `0` 回合开始）；支持：非负整数                                  |
| `--end-episode`                         | 回放结束回合索引（0-based，含该回合）                                                                       | 输入值     | 默认：`None`（不指定则加载至最后回合，超出总回合数时自动截断）；二者均不指定时加载全部回合 |
| `--repo-id`                             | 覆盖 Rerun 会话名与导出`.rrd` 文件名使用的仓库标识                                                          | 输入标识   | 默认：自动从本地目录推导（如`local/<目录名>`），可显式传入 `crystal/umi`                   |
| `--revision`                            | Hub 数据集修订分支                                                                                          | 输入值     | 默认：`"main"`                                                                             |
| `--mode`                                | Rerun 查看模式（`local` 写完临时 `.rrd` 后前台打开窗口并清理缓存，`distant` 通过 Web/gRPC 托管临时 `.rrd`） | 行为控制项 | 默认：`local`；支持：`local`、`distant`                                                    |
| `--save`                                | 按回合导出`.rrd` 文件至 `--output-dir` 而不启动本地窗口                                                     | 行为控制项 | 默认关闭                                                                                   |
| `--output-dir`                          | 启用`--save` 时的 `.rrd` 保存目录                                                                           | 输出目录   | 默认：未设置                                                                               |
| `--display-mode`                        | 可视化后端选择（`foxglove` 仅支持单个回合回放）                                                             | 行为控制项 | 默认：`rerun`；支持：`rerun`、`foxglove`                                                   |
| `--web-port` / `--grpc-port` / `--host` | 远程 Rerun 或 Foxglove 服务端口与绑定地址                                                                   | 输入值     | 默认：`9090`（Foxglove 为 `8765`） / `9876` / `127.0.0.1`                                  |
| `--display-compressed-images`           | 回退逐帧解码并以 JPEG 压缩图像写入（本地 MP4 默认走无损视频直引，无需开启）                                 | 行为控制项 | 默认关闭                                                                                   |
| `--batch-size` / `--num-workers`        | DataLoader 读取批大小与工作进程数                                                                           | 输入值     | 默认：`32` / `4`                                                                           |
| `--tolerance-s`                         | 时间戳对齐容差（s）                                                                                         | 输入值     | 默认：`1e-4`                                                                               |
| `--video-backend`                       | 视频解码后端                                                                                                | 输入值     | 默认：`pyav`；支持：`pyav`、`torchcodec`                                                   |
| `--autoplay` / `--no-autoplay`          | 控制加载完成后是否自动播放，对 Rerun 与 Foxglove 均生效                                                     | 行为控制项 | 默认：Rerun 暂停、Foxglove 自动播放；支持显式覆盖                                          |

### 4.3 汇总 QA 结果

汇总录制质量与示教方向的检查结果。

```bash
# 复用录制质量报告并跳过方向检查，生成整合 QA 报告
handumi dataset qa \
  outputs/umi-demo \
  --skip-direction \
  --skip-validate
```

查看生成的 `outputs/umi-demo/meta/handumi_analysis.md`：

- `rejected`：不满足录制质量要求，转换前须排除或修复重检；
- `review` / `flagged`：人工复核（动作正常可保留）；
- 全部可用执行第 **5.3 节**，需剔除部分回合时先整理数据。

数据变更后须去掉 `--skip-validate` 重检；若接入了固定工作台摄像头且至少 3 段数据，可去掉 `--skip-direction` 启用方向检查。参数定义见 [qa_dataset.py](src/handumi/scripts/qa_dataset.py)：


| 支持的参数／配置项                                                                                                   | 参数作用                                | 输入/输出         | 默认值/支持的值                                                                              |
| -------------------------------------------------------------------------------------------------------------------- | --------------------------------------- | ----------------- | -------------------------------------------------------------------------------------------- |
| `dataset`（位置参数）                                                                                                | 本地数据集路径或 Hub repo id            | 输入目录          | 必填，无默认值                                                                               |
| `--skip-validate`                                                                                                    | 复用既有`handumi_quality.json` 跳过重算 | 行为控制项        | 默认关闭                                                                                     |
| `--skip-direction`                                                                                                   | 跳过示教方向反向检查                    | 行为控制项        | 默认关闭                                                                                     |
| `--jobs`                                                                                                             | 传给录制质量检查的并发进程数        | 输入值            | 默认：`None`                                                                                 |
| `--revision` | Hub 数据集版本 | 输入值 | 默认 `main` |
| `--dry-run`                                                                                                          | 仅打印审查步骤而不执行                  | 行为控制项        | 默认关闭                                                                                     |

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


| 支持的参数／配置项        | 参数作用                                                                                 | 输入/输出  | 默认值/支持的值                                                                                                   |
| ------------------------- | ---------------------------------------------------------------------------------------- | ---------- | ----------------------------------------------------------------------------------------------------------------- |
| `dataset`（位置参数）     | 原始 HandUMI 录制数据集目录                                                              | 输入目录   | 必填，无默认值                                                                                                    |
| `--output`                | 导出的 TCP 数据集根目录（不可已存在）                                                    | 输出目录   | 必填，无默认值                                                                                                    |
| `--repo-id`               | 写入导出数据集的`repo_id`                                                                | 输出标识   | 必填，无默认值                                                                                                    |
| `--robot`                 | 写入`deployment_robot`、`urdf_sha256`、`deployment_tool_offset` 等元数据（不改示教数值） | 输入值     | 默认：`None`（工具偏移与摘要写 `null`）；支持：配置机器人名（如 `rm75b`）                                         |
| `--robot-tcp-calibration` | 指定机器人末端到 TCP 标定 YAML（须同时指定`--robot`）                                    | 输入文件   | RM75B 默认`configs/calibration/T_end_tcp.yaml`，其他机器人默认 `configs/calibration/robot_tcp/local/<robot>.yaml` |
| `--resize-mode`           | 图像尺寸调整模式（均使用`INTER_AREA`）                                                   | 行为控制项 | 默认：`letterbox`（等比补黑）；支持：`letterbox`、`center-crop`、`stretch`                                        |
| `--image-size`            | 输出图像宽高`WIDTH HEIGHT`（px）                                                         | 输入值     | 默认：`224 224`；支持：2 个正偶数                                                                                 |
| `--encoder`               | H.264 视频编码策略                                                                       | 行为控制项 | 默认：`cpu`；支持：`auto`、`cpu`、`gpu`                                                                           |
| `--workers`               | 并行处理回合的工作进程数                                                                 | 输入值     | 默认：`min(CPU 核心数, 保留回合数, 8)`；支持：正整数                                                              |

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


| 支持的参数／配置项   | 参数作用                 | 输入/输出 | 默认值/支持的值 |
| -------------------- | ------------------------ | --------- | --------------- |
| 文件路径（位置参数） | 待查看的元数据 JSON 文件 | 输入文件  | 必填，无默认值  |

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


| 支持的参数／配置项   | 参数作用                                     | 输入/输出  | 默认值/支持的值                                              |
| -------------------- | -------------------------------------------- | ---------- | ------------------------------------------------------------ |
| `source`（位置参数） | 已完成质量检查的本地源数据集                 | 输入目录   | 必填，无默认值                                               |
| `--output-dir`       | 基准测试结果目录                             | 输出目录   | 必填，无默认值                                               |
| `--baseline-ref`     | 对比`legacy` 方案时对应的旧版 Git 提交或引用 | 输入值     | 默认：`None`；测 `legacy` 时必填                             |
| `--modes`            | 需要测量的方案列表                           | 输入值     | 默认：`legacy cpu1 cpu4 gpu1 gpu4`；支持多选                 |
| `--episodes`         | 采样已通过质量检查的回合数                   | 输入值     | 默认：`20`；支持：正整数                                     |
| `--runs`             | 每种方案测量次数                             | 输入值     | 默认：`3`；支持：正整数                                      |
| `--warmup`           | 每种方案预热次数                             | 输入值     | 默认：`1`；支持：非负整数                                    |
| `--image-size`       | 测试导出图像宽高`WIDTH HEIGHT`               | 输入值     | 默认：`240 134`；支持：2 个正整数                            |
| `--resize-mode`      | 测试图像缩放方式                             | 行为控制项 | 默认：`stretch`；支持：`letterbox`、`center-crop`、`stretch` |

### 5.3 关节数据转换

```bash
handumi convert outputs/umi-demo --robot rm75b --output outputs/umi-joints-passed
```

转换使用本机桌面和 TCP 标定，将每一帧录制的 TCP 位置和朝向换算为机械臂的法兰目标。每段从录制首帧开始求解并逐帧检查 TCP 误差。读取、录制质量检查或 IK 转换失败的回合会记录原因并跳过，继续处理其余回合。输出为关节角（弧度）和夹爪开度（米）。

结束时终端汇总成功、失败数量，并逐条列出失败的源 episode 编号（从 0 开始）、阶段和原因。完整报告保存到输出目录的 `meta/conversion_report.json`，包含成功回合的新旧编号映射和质量拒绝指标。部分成功返回退出码 `0`；全部失败仅保存报告并返回 `1`。`--dry-run` 不生成报告。

| 参数 | 用途 | 默认值或可选值 |
| --- | --- | --- |
| `dataset`（位置参数） | 原始 HandUMI 数据集目录或 Hugging Face Hub repo ID | 必填 |
| `--robot` | 目标机器人 | 默认 `rm75b`，也支持 `franka_emika_panda` |
| `--output` | 输出目录或 Hub repo ID | 默认在 `outputs/datasets/` 下生成带 `-<robot>-joints` 后缀的数据集 |
| `--episodes` | 用逗号分隔的源回合编号，例如 `0,2,5` | 默认处理全部回合，编号从 0 开始 |
| `--task` | 覆盖所有回合的任务描述 | 默认使用源数据集的任务描述 |
| `--jobs` | 并行求解的最多进程数 | 默认 `8`，受 CPU 和待求解回合数限制，`1` 为顺序求解 |
| `--cache-dir` | 完整回放求解缓存目录 | 默认 `<dataset>/.handumi/solve_cache` |
| `--no-solve-cache` | 直接求解，禁用缓存读写 | 默认关闭，与 `--refresh-cache` 互斥 |
| `--refresh-cache` | 重新求解并更新缓存 | 默认关闭，与 `--no-solve-cache` 互斥 |
| `--debug` | 保留 TCP 位置或朝向误差超限、但仍有有限数值解的 IK 轨迹，并保存逐帧误差诊断，供本地仿真回放 | 默认关闭。启用后默认输出到带 `-<robot>-joints-debug` 后缀的目录，与 `--push-to-hub` 互斥 |
| `--dry-run` | 校验输入元数据和标定，打印转换计划 | 默认关闭 |
| `--help-advanced` | 查看全部选项 | 默认关闭 |

常用高级参数如下。

| 参数 | 用途 | 默认值或可选值 |
| --- | --- | --- |
| `--rig-config` | 选择本机 rig 配置中的桌面标定 | `configs/rig.yaml` |
| `--controller-tcp-calibration` | 覆盖录制端的控制器到 TCP 标定 | 优先使用录制快照 |
| `--robot-tcp-calibration` | 覆盖机器人末端链接到 TCP 的标定 | 使用目标机器人的本机标定 |
| `--max-ik-position-error-m` | 单帧 TCP 位置误差上限（米） | `0.02`（20 mm） |
| `--max-ik-rotation-error-deg` | 单帧 TCP 朝向误差上限（度） | `5` |
| `--table-clearance-warning-m` | 示教 TCP 全程高于此桌面高度时发出警告（米） | `0.10` |
| `--quality-config` | 录制质量阈值配置 | `configs/quality.yaml` |
| `--skip-quality-filter` | 跳过录制质量检查，用于调试 | 默认关闭 |
| `--revision` | 输入 Hub 数据集版本 | `main` |
| `--source` | 原始 16 维录制状态列 | `observation.state` |
| `--controller-device` | 覆盖源追踪设备 | 默认读取录制元数据，支持 `pico`、`meta`、`vive` |
| `--gripper-max-width-m` | 覆盖与机器人全开对应的 HandUMI 开度（米） | 使用机器人配置 |
| `--push-to-hub` | 写入后上传至 Hugging Face Hub | 默认关闭 |
| `--hub-token` | 上传时使用的 Hugging Face Token | 默认读取 `HF_TOKEN` |

## 6 仿真回放与单元测试

### 6.1 回放转换后的关节数据集

`replay-joints` 仅读取第 5.3 节转换后的关节角数据集（不可直接输入原始位姿目录，源数据变动须重新转换）；`--approach-seconds 0` 只跳过 HOME 引导动画，首帧自身仍须满足碰撞与可达检查。

```bash
# 直接从每段首帧回放转换后的 RM75B 关节数据集
handumi replay-joints \
  outputs/umi-joints-passed \
  --robot rm75b \
  --approach-seconds 0
```

常用参数见 [replay_in_sim_joints.py](src/handumi/scripts/replay/replay_in_sim_joints.py)（完整专家项见 `--help-advanced`）：


| 支持的参数／配置项                                  | 参数作用                                                  | 输入/输出                      | 默认值/支持的值                                            |
| --------------------------------------------------- | --------------------------------------------------------- | ------------------------------ | ---------------------------------------------------------- |
| `dataset`（位置参数）                               | 转换后的关节数据集路径或 Hub id                           | 输入目录                       | 必填，无默认值                                             |
| `--robot`                                           | 渲染使用的机器人 URDF 模型                                | 输入值                         | 默认：自动读取数据集记录的机器人；支持：`EMBODIMENT_NAMES` |
| `--episode`                                         | 初始显示的回合索引（可在 Viser 切换）                     | 输入值                         | 默认：`0`                                                  |
| `--approach-seconds`                                | 从 HOME 平滑移动到首帧的动画时长（s）                     | 输入值                         | 默认：`1.0`；`0` 直接从首帧开始                            |
| `--state-layout` / `--use-degrees`                  | 关节向量编码格式与角度制开关                              | 输入值 / 行为控制项            | 默认：`"auto"` / 关闭（弧度）                              |
| `--scene` / `--hide-trajectories` / `--clean-view`  | 渲染场景 XML、隐藏 TCP 轨迹及干净白底视图                 | 输入值 / 行为控制项            | 默认：`None` / 关闭 / 关闭                                 |
| `--verify` / `--source-dataset` / `--strict-verify` | 核对转换哈希并与源数据重求解误差对比（默认 1 mm / 0.5°） | 行为控制项 / 输入目录          | 默认关闭 / 自动推算同级无`-<robot>-joints` 目录 / 关闭     |
| `--headless` / `--port` / `--output`                | 无 Viser 界面模式、端口及截图/输出路径                    | 行为控制项 / 输入值 / 输出目录 | 默认：开启 Viser /`8080` / `None`                          |
| `--dry-run` / `--help-advanced`                     | 打印回放计划或显示全部高级选项                            | 行为控制项                     | 默认关闭                                                   |

### 6.2 运行 UMI 单元测试

在同时安装 ROS 2 的 Jetson 环境中运行测试时，设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 可屏蔽系统 `PYTHONPATH` 注入旧版 pytest 插件导致的冲突：

```bash
# 禁用全局插件自动加载并运行 UMI 模块单元测试
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
uv run pytest \
  tests/umi/
```


| 支持的参数／配置项                           | 参数作用                                     | 输入/输出     | 默认值/支持的值                        |
| -------------------------------------------- | -------------------------------------------- | ------------- | -------------------------------------- |
| `PYTEST_DISABLE_PLUGIN_AUTOLOAD`（环境变量） | 禁止自动加载系统全局安装的第三方 pytest 插件 | 行为控制项    | 未设置时加载全部全局插件；设为`1` 关闭 |
| 测试路径（位置参数）                         | 待运行的 pytest 测试目录或文件               | 输入目录/文件 | 默认：全仓测试；此处指定`tests/umi/`   |

## 7 模型训练

### 7.1 TCP 扩散策略训练

训练示例使用外部 `lerobot` 仓库中的相对回合起点 TCP 配置（完整训练、恢复和部署约定见该仓库 `docs/umi/umi_dp_相对回合起始位_训练.md`；下例按 180 个训练回合、49,315 帧与单卡 batch 128 约 120 epoch 估算总步数，更换数据规模或 batch 时按 `steps ≈ 目标 epoch × 训练帧数 / 总有效 batch` 重算；调整导出图像尺寸时须同步修改 `policy.resize_shape`）。

```bash
# 进入外部 LeRobot 仓库、设置独立虚拟环境路径并同步训练依赖
cd \
  '<path-to-lerobot>'
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-tcp-dp"
uv sync \
  --python 3.12 \
  --locked \
  --extra training \
  --extra diffusion
```


| 支持的参数／配置项                                 | 参数作用                                                  | 输入/输出           | 默认值/支持的值                                   |
| -------------------------------------------------- | --------------------------------------------------------- | ------------------- | ------------------------------------------------- |
| `cd` 目标路径                                      | 切换至外部`lerobot` 仓库工作目录                          | 输入目录            | 示例路径`<path-to-lerobot>`（替换为本机实际路径） |
| `UV_PROJECT_ENVIRONMENT`（环境变量）               | 指定`uv` 同步隔离虚拟环境目录                             | 输出目录            | 示例：`$PWD/.venv-tcp-dp`                         |
| `uv sync` 参数 `--python` / `--locked` / `--extra` | 锁定 Python 3.12 并按`uv.lock` 安装训练与扩散策略额外依赖 | 输入值 / 行为控制项 | `3.12` / 锁定同步 / `training`、`diffusion`       |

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

训练完成后权重保存于 `--output_dir`；由于设置 `--policy.use_relative_pose=false` 保留回合起点坐标与轴角表示，真机部署时需记录每回合起始 TCP 并将模型输出转换回机器人参考系。以下参数默认值与完整范围属于外部 `lerobot` 仓库，暂标为待确认：


| 支持的参数／配置项                                                                                      | 参数作用                                               | 输入/输出           | 默认值/支持的值                                                         |
| ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ | ------------------- | ----------------------------------------------------------------------- |
| `--no-sync`（`uv run`）                                                                                 | 跳过依赖再同步直接运行命令                             | 行为控制项          | 默认自动校验同步；显式指定时跳过                                        |
| `--dataset.repo_id` / `--dataset.root`                                                                  | 训练数据集标识及本地根目录                             | 输入标识 / 输入目录 | 必填/示例：`<path-to-handumi-sw>/outputs/umi-demo-tcp-dp`；默认值待确认 |
| `--dataset.eval_split`                                                                                  | 留出验证集比例（本批末尾 10%）                         | 输入值              | 示例：`0.1`；默认值与范围待确认（见 lerobot 仓库）                      |
| `--dataset.video_backend` / `--dataset.image_transforms.enable`                                         | 视频解码后端与在线图像增强开关                         | 输入值 / 行为控制项 | 示例：`torchcodec`、`false`；默认值待确认                               |
| `--policy.type` / `--policy.use_relative_pose`                                                          | 策略类型与相对位姿开关                                 | 输入值 / 行为控制项 | 示例：`diffusion`、`false`；默认值待确认                                |
| `--policy.n_obs_steps` / `--policy.horizon` / `--policy.n_action_steps` / `--policy.drop_n_last_frames` | 观测步长、预测时域、执行步数与末尾丢弃帧数             | 输入值              | 示例：`2`、`16`、`8`、`7`；默认值待确认                                 |
| `--policy.down_dims` / `--policy.noise_scheduler_type` / `--policy.num_train_timesteps`                 | U-Net 通道维度、噪声调度器与时间步数                   | 输入值              | 示例：`[512,1024,2048]`、`DDPM`、`100`；默认值待确认                    |
| `--policy.resize_shape` / `--policy.crop_ratio`                                                         | 模型输入缩放尺寸与中心裁剪比例                         | 输入值              | 示例：`[224,224]`、`0.95`；默认值待确认                                 |
| `--policy.device` / `--policy.push_to_hub`                                                              | 训练计算设备与是否上传 Hub                             | 输入值 / 行为控制项 | 示例：`cuda`、`false`；默认值待确认                                     |
| `--output_dir` / `--job_name`                                                                           | 训练日志与模型输出目录及任务名（须不与已有目录冲突）   | 输出目录 / 输出标识 | 示例：`outputs/train/dp_umi_tcp`、`dp_umi_tcp`；默认值待确认            |
| `--seed` / `--batch_size` / `--num_workers`                                                             | 随机种子、批大小与数据加载进程数                       | 输入值              | 示例：`1000`、`128`、`4`；默认值待确认                                  |
| `--steps` / `--eval_steps` / `--save_freq` / `--log_freq` / `--env_eval_freq`                           | 总训练步数、评估间隔、保存间隔、日志间隔与环境评估频率 | 输入值              | 示例：`46233`、`1000`、`2000`、`200`、`0`；默认值待确认                 |
| `--trackio.enable`                                                                                      | 实验追踪日志开关                                       | 行为控制项          | 示例：`false`；默认值待确认                                             |

### 7.2 关节训练

待补充。
