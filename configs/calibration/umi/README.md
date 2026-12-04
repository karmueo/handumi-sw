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
   - **相机设备（`camera_device`）**：支持非负整数相机 ID（例如 `0` 对应 `/dev/video0`）或显式 Linux 设备路径字符串；**推荐优先填写稳定路径**（如 `/dev/v4l/by-path/...-video-index0` 或唯一的 `/dev/v4l/by-id/...-video-index0`），避免 USB 重连后 `/dev/videoN` 编号漂移导致自动重连失败。可通过 `ls -l /dev/v4l/by-path/* /dev/v4l/by-id/*`、`ls -l /dev/video*` 或 `v4l2-ctl --list-devices` 确认目标相机路径。
   - **相机分辨率与内参（`resolution`、`fps`、`fourcc`、`intrinsics`、`distortion`）**：使用标准鱼眼相机标定工具（如 Kalibr / OpenCV fisheye）按 `equidistant`（Kannala-Brandt）模型标定当前分辨率下的 `[fx, fy, cx, cy]` 与 4 个畸变系数 `[k1, k2, k3, k4]`。
   - **刚体安装外参（`tracker_camera`、`tracker_tcp`）**：
     - 通过手眼标定或外部标定导入 `tracker_camera`（`handumi calibrate umi import-tracker-camera`），并通过双 ArUco 夹爪观测标定 `tracker_tcp`（`handumi calibrate umi vive-tcp --output configs/calibration/umi/local/tracker_tcp.yaml --apply-calibration`，详见第 3 节）。
   - **夹爪 ArUco 参数（`gripper`）**：
     - 实测打印 ArUco 标记黑色外框边长（`marker_size_mm`），确认字典与左右指 ID（`dictionary_name`、`left_finger_tag_id`、`right_finger_tag_id`）；
     - 将夹爪分别完全闭合与完全张开，测量（或由视觉 PnP 统计）两枚标记中心的三维距离（mm）作为 `min_marker_dist_mm` 与 `max_marker_dist_mm`。

3. **导入外部外参与时间偏移**：

   若已有外部标定文件 `configs/calibration/umi/local/tracker_camera.yaml`（含外部手眼标定矩阵 $T_{\text{cam}}^{\text{tracker}}$ 与秒级 `time` 偏移），直接导入；命令默认会对 `tracker_camera` 自动求逆转换为 `calibration.yaml` 约定的 $T_{\text{tracker}}^{\text{cam}}$（若外部文件本身已是 $T_{\text{tracker}}^{\text{cam}}$，可附加 `--no-invert`）。外部时间偏移**必须**通过 `--timestamp-source <eof|soe>`（或在文件内提供 `timestamp_source`）声明采集时的 V4L2 驱动取戳点：

   ```bash
   handumi calibrate umi import-tracker-camera --timestamp-source soe
   ```

   导入通过后会自动更新 `tracker_camera` 并写入 `time`（`acceptance: external`、`capture_backend: v4l2` 与 `timestamp_source`）。

4. **（可选）标定原生 V4L2 时间偏移**

   若尚未配置 `time`，或需要基于 V4L2 驱动时间戳重新标定时间漂移，可执行：

   ```bash
   handumi calibrate umi time
   ```

   按 [Vive UMI 时间标定](../../../docs/source/workflows/vive_umi_rm75b.md#3-标定原生时间偏移) 采集 AprilGrid 观测，结果直接更新 `calibration.yaml` 中的 `time`（含 `offset_s`、`capture_backend: v4l2` 与 `timestamp_source`）。

---

## 2. 配置项完整说明

| 配置项 | 类型 / 格式 | 单位 / 约束 | 必填 | 说明 |
| --- | --- | --- | --- | --- |
| `schema` | `string` | 固定为 `"umi_calibration_v1"` | 是 | 配置文件格式版本号。 |
| `camera_device` | `int \| string` | 非负整数（如 `0`）或非空设备路径（推荐 `/dev/v4l/by-path/...` 或 `/dev/v4l/by-id/...`） | 是 | USB 相机视频设备 ID 或稳定路径。 |
| `resolution` | `list[int]` | `[width, height]`，正整数（像素） | 是 | 相机采集图像宽高；须与内参标定及可选 `crop_reference` 一致。 |
| `fps` | `number` | 正数（Hz），默认 `30` | 否 | 相机采集帧率。 |
| `fourcc` | `string` | 固定 4 字符 `"MJPG"`，默认 `"MJPG"` | 否 | Vive UMI 统一使用 V4L2 MJPEG 驱动取戳采集。 |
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
| `time` | `dict \| null` | 时间偏移对象或 `null` | 自动 | 由外部标定导入（`import-tracker-camera`）或 `handumi calibrate umi time` 写入；含 `offset_s`（秒）、`capture_backend`（`v4l2`）与 `timestamp_source`（`eof` 或 `soe`），外部导入可选 `acceptance: external`。 |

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

## 4. 手动编辑配置文件说明

`calibration.yaml` 不再使用或校验 `geometry_digest` 字段，可直接手动编辑其中的硬件、相机、外参与夹爪参数：

- 采集设备、采集模式或相机与 Tracker 的安装关系改变时，重新运行相应的时间标定。
- 修改夹爪参数后，可在 `handumi visualize --device vive` 中确认双标签检测与估计效果。
