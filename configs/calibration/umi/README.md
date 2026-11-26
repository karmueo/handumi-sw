# UMI 独立标定配置说明（`calibration.yaml`）

HandUMI 使用单个独立的 `calibration.yaml` 快照文件保存单套手持装置的硬件绑定、相机鱼眼模型、Tracker 刚体安装外参、双 ArUco 夹爪标定参数以及原生时间偏移。该文件不依赖任何外部项目或中间导入格式。

默认路径为 `configs/calibration/umi/local/calibration.yaml`（可在 `configs/rig.yaml` 的 `umi.calibration` 中覆盖，或在命令行通过 `--calibration <PATH>` 指定）。`local/` 目录不会提交到 Git。

---

## 1. 如何得到 `calibration.yaml`

1. **复制模板创建本地配置文件**：

   ```bash
   mkdir -p configs/calibration/umi/local
   cp configs/calibration/umi/example.yaml configs/calibration/umi/local/calibration.yaml
   ```

2. **获取并填入本机硬件与标定参数**：
   - **Vive Tracker 绑定**：实际使用时一台设备仅接入单个 Vive Tracker，系统会自动绑定，无需填写序列号。
   - **相机 ID（`camera_device`）**：填写非负整数相机 ID（例如 `0` 对应 `/dev/video0`），可通过 `ls -l /dev/video*` 或 `v4l2-ctl --list-devices` 确认目标相机的视频编号。
   - **相机分辨率与内参（`resolution`、`fps`、`fourcc`、`intrinsics`、`distortion`）**：使用标准鱼眼相机标定工具（如 Kalibr / OpenCV fisheye）按 `equidistant`（Kannala-Brandt）模型标定当前分辨率下的 `[fx, fy, cx, cy]` 与 4 个畸变系数 `[k1, k2, k3, k4]`。
   - **刚体安装外参（`tracker_camera`、`tracker_tcp`）**：
     - 通过手眼标定或外部标定导入 `tracker_camera`（`handumi calibrate umi import-tracker-camera`），并通过双 ArUco 夹爪观测标定 `tracker_tcp`（`handumi calibrate umi vive-tcp --output configs/calibration/umi/local/tracker_tcp.yaml --apply-calibration`，详见第 3 节）。
   - **夹爪 ArUco 参数（`gripper`）**：
     - 实测打印 ArUco 标记黑色外框边长（`marker_size_mm`），确认字典与左右指 ID（`dictionary_name`、`left_finger_tag_id`、`right_finger_tag_id`）；
     - 将夹爪分别完全闭合与完全张开，测量（或由视觉 PnP 统计）两枚标记中心的三维距离（mm）作为 `min_marker_dist_mm` 与 `max_marker_dist_mm`。

3. **校验几何与硬件配置（时间标定前）**：

   ```bash
   handumi calibrate umi verify --geometry-only
   ```

   该命令会校验所有字段类型、鱼眼内参、SO(3) 刚体外参矩阵与 ArUco 估计器构造，并打印实时计算的 `geometry_digest`。

4. **导入外部外参与时间偏移并验收**：

   若已有外部标定文件 `configs/calibration/umi/local/tracker_camera.yaml`（含 `tracker_camera` 与秒级 `time` 偏移），直接导入并校验：

   ```bash
   handumi calibrate umi import-tracker-camera
   handumi calibrate umi verify
   ```

   导入通过后会自动更新 `tracker_camera`、写入 `time` 结果（`acceptance: external`）并绑定最新的 `geometry_digest`。此后的桌面标定（`table` / `verify-table`）和采集（`record`）均直接读取该文件。

---

## 2. 配置项完整说明

| 配置项 | 类型 / 格式 | 单位 / 约束 | 必填 | 说明 |
| --- | --- | --- | --- | --- |
| `schema` | `string` | 固定为 `"umi_calibration_v1"` | 是 | 配置文件格式版本号。 |
| `camera_device` | `int` | 非负整数，如 `0`（对应 `/dev/video0`） | 是 | USB 相机视频设备 ID。 |
| `resolution` | `list[int]` | `[width, height]`，正整数（像素） | 是 | 相机采集图像宽高；须与内参标定及可选 `crop_reference` 一致。 |
| `fps` | `number` | 正数（Hz），默认 `30` | 否 | 相机采集帧率。 |
| `fourcc` | `string` | 4 字符编码，默认 `"MJPG"` | 否 | OpenCV V4L2 图像采集格式编码。 |
| `intrinsics` | `list[float]` | `[fx, fy, cx, cy]`（像素），`fx, fy > 0` | 是 | 鱼眼相机内参焦距与主点坐标。 |
| `distortion` | `list[float]` | `[k1, k2, k3, k4]` | 是 | OpenCV `fisheye` / Kalibr `equidistant` 4 参数畸变系数。 |
| `tracker_camera` | `float[4][4]` | 米制 SE(3) 齐次矩阵 | 是 | 从相机坐标系到 Tracker 坐标系的变换 $T_{\text{tracker}}^{\text{cam}}$。 |
| `tracker_tcp` | `float[4][4]` | 米制 SE(3) 齐次矩阵 | 是 | 从示教 TCP 坐标系到 Tracker 坐标系的变换 $T_{\text{tracker}}^{\text{tcp}}$。 |
| `gripper.min_marker_dist_mm` | `float` | 毫米（`>= 0` 且 `< max_marker_dist_mm`） | 是 | 夹爪完全闭合时左右 ArUco 标记中心的三维距离。 |
| `gripper.max_marker_dist_mm` | `float` | 毫米（`> min_marker_dist_mm`） | 是 | 夹爪完全张开时左右 ArUco 标记中心的三维距离。 |
| `gripper.marker_size_mm` | `float` | 毫米（`> 0`） | 是 | ArUco 标记黑色外框边长。 |
| `gripper.dictionary_name` | `string` | OpenCV ArUco 字典名，如 `"DICT_4X4_50"` | 是 | 必须对应 `cv2.aruco` 支持的预定义字典。 |
| `gripper.left_finger_tag_id` | `int` | 与右指不同 | 是 | 左指 ArUco 标记 ID。 |
| `gripper.right_finger_tag_id` | `int` | 与左指不同 | 是 | 右指 ArUco 标记 ID。 |
| `gripper.crop_reference` | `dict` | `{left_x, top_y, right_x, bottom_y}` | 否 | 可选像素检测框；设置时运行期自动向四周外扩 50 像素并裁剪到图像边界。 |
| `geometry_digest` | `string \| null` | 64 位 SHA-256 十六进制串 | 自动 | 由程序根据当前几何与硬件配置实时计算，无需手工维护。 |
| `time` | `dict \| null` | 时间偏移对象或 `null` | 自动 | 由 `handumi calibrate umi import-tracker-camera`（或 `time`）写入；含 `accepted`、`offset_s`（秒）与绑定的 `geometry_digest`。 |

---

## 3. 坐标系与外参矩阵约定

所有 4×4 齐次矩阵均采用**列向量右乘**、**米**为单位：

$$
p_{\text{A}} = T_{\text{A}}^{\text{B}} \, p_{\text{B}}
$$

- **`tracker_camera`**（$T_{\text{tracker}}^{\text{cam}}$）：将光学相机坐标系（OpenCV 约定：`+X` 右、`+Y` 下、`+Z` 前）下的点变换到 Vive Tracker 坐标系。
  - 若手眼标定输出的是**从 Tracker 到相机**的矩阵 $T_{\text{cam}}^{\text{tracker}}$（即 Tracker 在相机坐标系下的位姿），须先求逆：
    ```python
    tracker_camera = np.linalg.inv(T_cam_tracker)
    ```
- **`tracker_tcp`**（$T_{\text{tracker}}^{\text{tcp}}$）：将夹爪抓握中心（TCP）坐标系下的点变换到 Vive Tracker 坐标系。
  - 若已知相机到 TCP 的外参 $T_{\text{cam}}^{\text{tcp}}$（即 TCP 在相机坐标系下的位姿），按刚体链乘法计算：
    ```python
    tracker_tcp = tracker_camera @ T_cam_tcp
    ```
  - 可直接运行 `handumi calibrate umi vive-tcp --output configs/calibration/umi/local/tracker_tcp.yaml`（附带 `--apply-calibration` 同步写回 `calibration.yaml`），基于双 ArUco 标签观测与 `configs/calibration/T_u_tag_tcp.yaml` 自动计算 $T_{\text{cam}}^{\text{tcp}}$ 与 $T_{\text{tracker}}^{\text{tcp}}$。

---

## 4. 摘要校验与时间标定自动失效规则

程序在每次读取 `calibration.yaml` 时都会按当前硬件、相机、外参与夹爪字段**实时计算**内容摘要 `geometry_digest`：

- 若在完成时间标定后修改了任一几何或硬件字段（例如修改 `camera_device` 相机 ID、修改 `fps`、`resolution` 或外参矩阵）：
  - `handumi calibrate umi verify`、`table`、`verify-table` 和 `record` 会拒绝执行并提示几何配置已变更；
  - 此时重新运行 `handumi calibrate umi import-tracker-camera`（及之后的 `verify`）即可绑定新的 `geometry_digest` 与时间偏移，桌面标定（`table` / `verify-table`）也会按新摘要重新建立会话。
