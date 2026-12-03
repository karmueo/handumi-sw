# RM75B 基座到桌面坐标系的实物标定

本方案用于把固定在桌上的 RM75B 与 HandUMI 录制示教轨迹时的桌面系对齐。下文用 ID 0 作地图锚点，实际编号由 `config.yaml` 的 `anchor_tag_id` 指定。`tags` 登记每枚标签的 ID 和检测边长，所有登记标签的有效观测均可参与拟合。两台相机可以先后采集，期间保持标签、桌面基准和机器人底座固定。

约定 `T_A_B` 把 B 系的齐次列向量转换到 A 系，平移统一用米，`@` 表示矩阵乘法。要求的结果是

```text
T_table_base = T_table_tag0 @ inv(T_base_tag0)
p_table = T_table_base @ p_base
```

`T_table_base` 的平移就是基座原点在桌面系中的 `(x, y, z)`，旋转矩阵的三列依次是 base 的三个正轴在桌面系中的方向。基座的安装高度和倾斜都由观测确定。

## 1. 准备已有标定和现场参照

| 项目 | 现场确认 |
| --- | --- |
| 桌面系 | 加载录制时的 `desk.frame`，用原来的 O、X、Y 标记复核。桌面 +X 向右，+Y 向桌内，+Z 向上。 |
| 手持 UMI | 使用当前手持相机图像流的内参、鱼眼畸变、`calibration.yaml` 中的 `tracker_camera` 和已标定的时间偏移。下文记相机到 Tracker 的变换为 `T_tracker_umi_cam`。 |
| 腕相机 | 使用当前腕相机图像流、实际分辨率及对应的内参和畸变。已有的 `T_flange_wrist_cam` 应把**该图像流的光学系**转换到 RM75B 法兰系。 |
| RM75B | ROS 2 采集节点用实际关节反馈和 URDF 正运动学得到 `base_link` 下的 Link7 法兰位姿 `T_base_flange`。平移单位为米，旋转保存为 xyzw 四元数。 |
| 桌面标签 | ID 0 定义标签地图坐标系 M。将标签沿桌面两个方向分散布置，并让相邻手持视角拍到共同标签。单锚点也可用多视角求解。 |

记录标签族并实测每枚标签的边长。边长沿黑白边框交界处，从一个检测角点量到相邻检测角点。需要复核尺度时，实测任意两枚待建图标签的中心距。标签相对桌面原点的位置和朝向由手持 UMI 测量。所有散贴标签按各自 ID 处理，README 中固定 6×6 AprilGrid 的格点位置只适用于那块标准板。[AprilTag 尺寸定义](https://github.com/AprilRobotics/apriltag#pose-estimation) · [Vive UMI 与 RM75B 配置](../workflows/vive_umi_rm75b.md)

## 2. 用手持 UMI 测标签在原桌面系中的位姿

1. 在已加载 `desk.frame` 的环境运行 `handumi mcap`，确认 `/tracker/pose` 的 `header.frame_id` 为 `table`。保存原始图像和 Tracker 位姿。采集方法见仓库根目录 `README.md` 第 2.4.1 节。
2. 对地图锚点取约 6 个停稳视角，例如正上方、左、右、前、后及一个不同高度的斜视角。每枚标签都应有数个四角清晰、带倾角的视图。每个视角尽量同时拍清多枚标签，相邻视角保留重叠标签，使标签通过共视关系连到锚点。
3. 按现有时间偏移取图像曝光时刻对应的 Tracker 位姿。每台相机按自身的模型处理畸变，用实测方形的四角和检测到的像素角点估计 `T_umi_cam_tag`。两台相机都按标签编码方向排列角点，腕部转动后仍对应同一组物理角点。手持鱼眼可先按 `equidistant` 模型校正角点，再用与校正坐标匹配的内参求 PnP。[OpenCV PnP 位姿定义](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

每个手持视角的矩阵链为

```text
T_table_umi_cam = T_table_tracker @ T_tracker_umi_cam
T_table_tag     = T_table_umi_cam @ T_umi_cam_tag
```

按第 4 节的方法汇总得到各标签在原桌面系中的位姿。各标签的中心高度保留实物贴纸或底板带来的高度差。

## 3. 用 RM75B 测同一标签在 base 系中的位姿

腕相机到法兰的外参取仓库根目录 README 第 2.6 节实测结果。按第 2.7.4 节在 `hand_eye_calibration_mcap` 工作区启动离散 AprilTag 采集。从已登记标签中选一枚作为采集主标签，录制腕部求解包，将路径填入 `config.yaml` 的 `wrist_solve_mcap`。采集主标签用于录包节点设置参考位，地图坐标系由 `anchor_tag_id` 决定。

| 记录频率 | 保存内容 |
| --- | --- |
| 每批一次 | 两台相机的图像流、分辨率、内参和畸变模型，使用的 `desk.frame`、Tracker 外参、时间偏移和腕相机到法兰外参，以及标签族和实测尺寸。 |
| 每个腕部姿态 | MCAP 保存样本号、腕相机原图、接收时间、关节反馈和 `T_base_flange`。离线按录包时间配对图像和法兰位姿。 |
| 图像处理后 | 每帧的标签 ID、按编码方向排列的四个像素角点、`T_wrist_cam_tag` 和像素重投影误差。保留原图以便重新检测。 |

用腕相机自己的内参和畸变，从原图中 ID 0 的四角求出 `T_wrist_cam_tag0`。将配对的法兰位姿与当前腕相机外参相乘，再乘以标签在腕相机中的位姿。

```text
T_base_wrist_cam = T_base_flange @ T_flange_wrist_cam
T_base_tag0      = T_base_wrist_cam @ T_wrist_cam_tag0
```

## 4. 合并多视角并求出基座位姿

取地图系 M 的原点和轴向为 ID 0 的中心和编码轴向，固定 `T_M_tag0 = I`。标签轴向沿用检测器的约定，M 与示教桌面系的关系由数据估计。如有其他求解标签，优先选择沿桌面两个方向分布且能与 ID 0 建立共视关系的标签。

1. **用手持 UMI 建图。** 固定各曝光时刻的 `T_table_umi_cam`，用各标签实测边长生成的四个局部角点，分别最小化该标签在各原图中的重投影误差，求出 `T_table_tagk`。以锚点的拟合结果作为 `T_table_M = T_table_tag0`，将通过共视连到锚点的标签转入地图系，得到 `T_M_tagk = inv(T_table_M) @ T_table_tagk`。每枚标签保留各自的安装高度与朝向。正深度与多角度重投影一致性可用于筛选平面位姿候选。
2. **固定地图，求机械臂的位置。** 对每个腕部视角使用已知的 `T_base_wrist_cam`。用单标签矩阵链初始化 `T_base_M`，然后对全部腕部求解图像中的已建图标签角点，优化同一个 `T_base_M`。两次拟合均使用 Huber 损失，报告每个标签、每个视角的残差和实际参与腕部拟合的标签 ID。
3. **接回示教桌面。** 同一张地图分别在 table 和 base 下定位后，计算第三行。基座原点和三根轴的方向可与实物布局粗核。

```text
p_umi_cam   = inv(T_table_umi_cam) @ T_table_M @ T_M_tagk @ p_tagk
p_wrist_cam = inv(T_base_wrist_cam) @ T_base_M @ T_M_tagk @ p_tagk
T_table_base = T_table_M @ inv(T_base_M)
```

地图中 ID 0 的位姿为单位矩阵，因此开头的单标签公式可作为基线。对同一批独立腕部观测比较两种解法的误差，可检查多标签求解的效果。

## 5. 用独立腕部机位验收

独立录制腕部 MCAP，采集可在求解前或求解后进行。选择一枚可用于建图的标签作为采集主标签，采集至少四个彼此不同且未用于求解的停稳机位。在会话的 `val_config.yaml` 中填写 `wrist_verify_mcap`，并在 `tags` 中选择要统计的标签，沿用求解时的检测边长 `size_m`（米）。

对每个有效机位和已建图标签 `tagk`，由腕部观测预测该标签在桌面系中的位姿。

```text
T_table_tagk_pred = T_table_base @ T_base_flange @ T_flange_wrist_cam @ T_wrist_cam_tagk
T_table_tagk_ref  = T_table_M @ T_M_tagk
```

针对每枚标签，计算其预测中心相对地图中心的水平偏差 `sqrt(dx² + dy²)` 和垂直偏差 `abs(dz)`，对有效观测分别求平均，单位为毫米。倾角取预测标签平面法线与桌面 Z 轴的锐角，单位为度。先对每枚标签求平均，再对有观测的标签等权平均。报告保留逐组的三维距离、带符号高度差和相对地图的姿态误差，供人工复核。

复核尺度时，在 `val_config.yaml` 的 `center_distance_m.tag_ids` 填写任意两枚已建图标签的 ID，在 `center_distance_m.measured_m` 填写实测中心距（米）。报告对照该值与两枚地图中心的三维距离。修改验收标签或中心距后，用原解和独立录包重新运行 `verify`。

若近处误差小、远端误差大，先核对标签实测尺寸、相机模型和跨视角的标签朝向。也应检查拟合视角的覆盖范围，以及某枚贴纸是否移动。

## 6. 保存结果并用于回放

- 实验记录保留 `T_table_base`、原始采集数据、使用的外参和验证误差。将桌面下的示教目标换到控制器 base 时，使用 `T_base_tcp = inv(T_table_base) @ T_table_tcp`，其中 TCP 位姿按项目的示教与部署工具约定解释。
- RM75B 模型根 `base_link` 与 SDK 原生 base 重合，部署字段 `calibration.robot_from_table` 直接保存 `inv(T_table_base)`。RM75B 模型的末端链接是 `Link7` 法兰。
- `solve` 生成 `candidate.yaml`，记录实验室标识、米制位置和 xyzw 四元数，标记为 `verified: false`。核对独立腕部验收报告后，按仓库根目录 README 第 2.7.7 节运行 `publish`。通过后部署文件标记为 `verified: true`，默认保存在 `configs/calibration/table/local/rm75b.yaml`，由回放通过本机 rig 查找。
