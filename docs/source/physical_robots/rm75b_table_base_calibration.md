# RM75B 基座到桌面坐标系的实物标定

本方案用于把固定在桌上的 RM75B 与 HandUMI 录制示教轨迹时的桌面系对齐。手持 UMI 测出桌面标签 ID 0 在桌面系中的位姿，腕相机和 RM75B 测出同一枚标签在 base 系中的位姿。两台相机可以先后采集，期间保持标签、桌面基准和机器人底座固定。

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
| RM75B | SDK 读取控制器原生 base 下的**实际法兰位姿** `T_base_flange`。确认反馈选用默认法兰，记录工作系、工具系和位姿单位。 |
| 桌面标签 | ID 0 定义标签地图坐标系 M，分布在工作区四周的散贴标签参与联合求解，ID 1 留作独立验收。如果两枚标签集中在一处，另选一枚靠近另一操作区的散贴标签作为第二个验收点。 |

记录标签族，实测每枚使用标签的边长以及 ID 0 到 ID 1 的中心距。边长沿黑白边框交界处，从一个检测角点量到相邻检测角点。固定中心距用于复核尺度，标签相对原桌面 O 的位置和朝向由手持 UMI 测量。所有散贴标签按各自 ID 处理，README 中固定 6×6 AprilGrid 的格点位置只适用于那块标准板。[AprilTag 尺寸定义](https://github.com/AprilRobotics/apriltag#pose-estimation) · [Vive UMI 与 RM75B 配置](../workflows/vive_umi_rm75b.md)

## 2. 用手持 UMI 测标签在原桌面系中的位姿

1. 在已加载 `desk.frame` 的环境运行 `handumi mcap`，确认 `/tracker/pose` 的 `header.frame_id` 为 `table`。保存原始图像和 Tracker 位姿。采集方法见仓库根目录 `README.md` 第 2.4.1 节。
2. 对 ID 0 和 ID 1 各取约 6 个停稳视角，例如正上方、左、右、前、后及一个不同高度的斜视角。两枚标签可以出现在同一张图中。每枚标签都应有数个四角清晰、带倾角的视图。求解和验收用的散贴标签同样登记。每个求解视角尽量同时拍清多枚标签，相邻视角保留重叠标签，使所有求解标签通过共视关系连到 ID 0。
3. 按现有时间偏移取图像曝光时刻对应的 Tracker 位姿。每台相机按自身的模型处理畸变，用实测方形的四角和检测到的像素角点估计 `T_umi_cam_tag`。两台相机都按标签编码方向排列角点，腕部转动后仍对应同一组物理角点。手持鱼眼可先按 `equidistant` 模型校正角点，再用与校正坐标匹配的内参求 PnP。[OpenCV PnP 位姿定义](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

每个手持视角的矩阵链为

```text
T_table_umi_cam = T_table_tracker @ T_tracker_umi_cam
T_table_tag     = T_table_umi_cam @ T_umi_cam_tag
```

按第 4 节的方法分别汇总得到 `T_table_tag0`、`T_table_tag1` 及其他验收标签的位姿。记录标签中心高度，保留实测的贴纸或底板高度。用两个中心的三维距离与尺量的中心距交叉检查。

## 3. 用 RM75B 测同一标签在 base 系中的位姿

腕相机到法兰的外参直接取已有结果。下面的 **6 组求解 + 4 组验收** 是建议的现场起点。各求解视角尽量拍到分布较开的多枚已建图标签，ID 0 可以只在部分视角出现。表中以 ID 0 为摆位参照。按镜头光心摆位，倾角相对于竖直向下。选择高度时保证标签四角清晰、夹爪有离桌间隙。

| 组号 | 腕部姿态 | 观测用途 |
| --- | --- | --- |
| R01 | 在 ID 0 上方近似垂直俯视，标签在画面中央。 | 求解 |
| R02–R05 | 从左、右、前、后各斜看 ID 0 一次，倾斜约 20–30°，镜头对准标签。 | 求解 |
| R06 | 从一个对角方向斜看 ID 0，改变镜头高度，例如与 R01 相差约 10 cm。 | 求解 |
| V01–V04 | 靠近玩具抓取区和盘／碗放置区，各选两个新姿态，改变高度或观察方向，拍清 ID 1 或该区域已登记的验收标签。 | 独立验收 |

例如镜头高于标签 30 cm 时，向一侧平移约 14 cm 再转腕对准标签，倾角约为 25°。每处停稳约 0.5–1 秒，先读 SDK 位姿，取一张新曝光的图，再读一次位姿。确认整个曝光窗口内法兰的位置和朝向稳定。可以连拍数帧选出最清晰的一帧，每个停稳位置计一组。

| 记录频率 | 保存内容 |
| --- | --- |
| 每批一次 | 两台相机的图像流、分辨率、内参和畸变模型，使用的 `desk.frame`、Tracker 外参、时间偏移和腕相机到法兰外参，工作系、工具系，标签族、实测尺寸和中心距。 |
| 每个腕部姿态 | 样本号、求解或验收标记、腕相机原图、曝光时间、曝光前后的 SDK 时间和原始位姿、换算后的 `T_base_flange`。使用可互相对齐的时基。七个实测关节角可随样本保留。 |
| 图像处理后 | 每帧的标签 ID、按编码方向排列的四个像素角点、`T_wrist_cam_tag` 和像素重投影误差。保留原图以便重新检测。 |

若使用睿尔曼 Python API2 的六元 `pose`，将 `[x, y, z, rx, ry, rz]` 原样保留，位置单位为米，欧拉角单位为弧度。按 SDK 的欧拉角约定转换为矩阵。[睿尔曼位姿定义](https://develop.realman-robotics.com/robot/apipython/struct/pose/)

用腕相机自己的内参和畸变，从图像中 ID 0 的四角求出 `T_wrist_cam_tag0`。将时间配对的法兰位姿与当前腕相机外参相乘，再乘以标签在腕相机中的位姿。[睿尔曼坐标变换说明](https://develop.realman-robotics.com/AI/developerGuide/hand/)

```text
T_base_wrist_cam = T_base_flange @ T_flange_wrist_cam
T_base_tag0      = T_base_wrist_cam @ T_wrist_cam_tag0
```

## 4. 合并多视角并求出基座位姿

取地图系 M 的原点和轴向为 ID 0 的中心和编码轴向，固定 `T_M_tag0 = I`。标签轴向沿用检测器的约定，M 与示教桌面系的关系由数据估计。优先选覆盖抓取区、放置区且沿两个桌面方向都有跨度的求解标签。

1. **用手持 UMI 建图。** 由第 2 节的各标签初始位姿得到 `T_M_tagk = inv(T_table_tag0) @ T_table_tagk`。固定各曝光时刻的 `T_table_umi_cam` 和 ID 0 的地图位姿，联合优化 `T_table_M` 与各散贴求解标签的 `T_M_tagk`。每个标签用实测边长生成四个局部角点。将角点按下式变到相机系，再用该相机模型投影，最小化所有求解视图的像素残差。每枚标签保持刚性，保留各自的安装高度与朝向。正深度与多角度重投影一致性可用于筛选平面位姿候选。
2. **固定地图，求机械臂的位置。** 对每个腕部视角使用已知的 `T_base_wrist_cam`。用单标签矩阵链初始化 `T_base_M`，然后对全部腕部求解图像中的已建图标签角点，优化同一个 `T_base_M`。两次拟合均可用 Huber 损失抑制误检，按标签、按视角检查残差。ID 1 的观测仅用于第 5 节。
3. **接回示教桌面。** 同一张地图分别在 table 和 base 下定位后，计算第三行。基座原点和三根轴的方向可与实物布局粗核。

```text
p_umi_cam   = inv(T_table_umi_cam) @ T_table_M @ T_M_tagk @ p_tagk
p_wrist_cam = inv(T_base_wrist_cam) @ T_base_M @ T_M_tagk @ p_tagk
T_table_base = T_table_M @ inv(T_base_M)
```

地图中 ID 0 的位姿为单位矩阵，因此开头的单标签公式仍可作为基线。用同一批留出数据比较两种解法，可量化多标签带来的实际改善。

## 5. 用留出标签和实际抓取高度验收

对 V01–V04 中的每个验收标签，用最终结果预测它在桌面系中的位姿。ID 1 对应的计算式为

```text
T_table_tag1_pred = T_table_base @ T_base_flange @ T_flange_wrist_cam @ T_wrist_cam_tag1
```

将预测值与第 2 步手持 UMI 独立测得的 `T_table_tag1` 比较。用桌面系中的两组平移相减，记录水平偏差 `sqrt(dx² + dy²)`、高度偏差 `dz` 和三维距离，单位为毫米。姿态误差取 `R_measured.T @ R_predicted` 的旋转角，单位为度。逐样本报告结果和最大值，保留新姿态和新标签的验收记录。

若近处误差小、远端误差大，先核对标签实测尺寸、相机模型和跨视角的标签朝向。也应检查参与求解的标签是否覆盖两个操作区，以及某枚贴纸是否移动。

再用实机已标定的夹持中心，在玩具区和放置区各对准一个有标记的参考位置。用已知高度的垫块或量规复核悬停高度，同时检查两指中心的水平偏差。验收阈值由现场物体决定。例如玩具可夹持余量和入碗净空中较小的**单侧余量**为 10 mm，若分一半给标定误差，可将独立测点的最大水平偏差定为 5 mm。高度另按抓取深度和越过碗沿的余量定限。

## 6. 保存结果并用于回放

- 实验记录保留 `T_table_base`、原始采集数据、使用的外参和验证误差。将桌面下的示教目标换到控制器 base 时，使用 `T_base_tcp = inv(T_table_base) @ T_table_tcp`，其中 TCP 位姿按项目的示教与部署工具约定解释。
- 项目部署字段 `calibration.robot_from_table` 保存**桌面到机器人世界**的变换。确认模型根 `base_link` 与 SDK 原生 base 重合后，填入 `inv(T_table_base)`。若两者之间有已知固定变换 `T_robotWorld_base`，填入 `T_robotWorld_base @ inv(T_table_base)`。RM75B 模型的末端链接是 `Link7` 法兰。
- 以 `configs/calibration/table/local/example.yaml` 为模板准备本地 `rm75b.yaml`。填写 `robot: rm75b`、`scope: physical`、与 `configs/rig.yaml` 的 `deployment.lab` 一致的 `lab`，以及米制 `position` 和单位四元数 `quaternion`，顺序为 `[qx, qy, qz, qw]`。候选结果标为 `verified: false`。验收通过后设为 `true`，保存到 `configs/calibration/table/local/rm75b.yaml`，在回放时选用 `--deployment-profile local`。实测文件保存在本地实验室配置中。
