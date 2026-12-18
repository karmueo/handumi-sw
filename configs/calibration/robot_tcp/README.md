# 机器人 TCP 标定

`absolute-tcp` 使用示教 TCP 的桌面绝对位姿求机器人 TCP 目标，再通过本标定求 URDF 末端链接目标。快照的 `ee_to_tcp` 为末端链接到 TCP 的米制齐次矩阵，使用列向量。

RM75B 默认读取 `configs/calibration/T_end_tcp.yaml`。该文件的顶层 `T_end_tcp` 是将工具 TCP 坐标变换到 `Link7` 坐标的 4×4 刚体矩阵，平移单位为米。

对于本仓库的 RM75B 夹爪模型和双 ArUco 示教 TCP，三个 TCP 轴在 `Link7` 下分别为 `-X`、`+Z`、`+Y`。按列写入旋转矩阵。TCP 的 `+Y` 沿夹指伸出方向，`+Z` 指向腕相机所在的一侧。平移使用当前装配的抓取点在 `Link7` 下的位置。

其他机器人可将 `example.yaml` 复制为 `local/<robot>.yaml` 并填入实际外参。所有机器人均可用 `--robot-tcp-calibration PATH` 指定带版本的标定快照。`T_end_tcp.yaml` 和 `local/` 中的机器专用文件不进入 Git 和发布包。带版本的快照可记录标定来源和 `verified` 状态。

使用 `handumi calibrate robot-tcp` 时，从 [wrist.example.yaml](wrist.example.yaml) 创建 `local/wrist.yaml`，填写鱼眼内参和手眼外参路径。设备和采集模式由 `robot_control_bringup/config/usb_cameras.yaml` 中的 `cameras.wrist` 统一管理，离线标定无需该清单。

对同一腕相机，`T_cam_hand` 将法兰坐标变换到相机系，`T_cam_tcp` 将 TCP 坐标变换到相机系。RM75B 的工具变换为 `inverse(T_cam_hand) @ T_cam_tcp`。

公开回放和转换从本机 rig 读取 `robot_from_table`，固定实体底座。每段使用录制 TCP 的桌面绝对位姿作为目标，从 HOME 关节角开始求解首帧。Franka 使用名义 `right_tcp` 链接，应先用已知固定外参将实测法兰标定换算到该链接。

示教和机器人 TCP 使用相同轴约定；两端相机的安装外参差异仍会产生视差。默认 IK 门槛为位置 5 mm、朝向 5°，不包含标定本身的物理误差。每帧超差都会报告帧号和误差，并拒绝该回合。

输入沿用当前 `controller_raw_compact` 数据布局：记录的控制器位姿须有明确的 controller→TCP 标定，回放时先换算为桌面 TCP。该布局声明与 `applied_to_state: true` 相互矛盾，程序会拒绝这类数据；未知布局不自动猜测其位姿含义。

```bash
handumi replay outputs/umi-demo --robot rm75b

handumi convert outputs/umi-demo --robot rm75b --episodes 0 --output outputs/umi-demo-rm75b
```

回放窗口侧栏的 `Episode` 下拉框可直接切换采集片段，编号从 0 开始；`--episode` 指定初始片段。切换会沿用当前机器人、标定、帧筛选及 IK 参数，加载期间暂停播放，成功后同步更新轨迹、误差、帧范围和夹爪曲线。加载或严格 IK 检查失败时保留当前回放，并在侧栏显示原因；切换操作不会额外保存求解文件。

回放和转换使用相同的桌面标定、工具标定和首帧求解种子。可用 `--rig-config` 或 TCP 标定参数覆盖本机配置，用 `--max-ik-position-error-m` 和 `--max-ik-rotation-error-deg` 调整逐帧误差上限。
