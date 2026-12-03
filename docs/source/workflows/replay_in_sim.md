# 在仿真中回放本地录制数据

`handumi replay` 将桌面坐标系中的原始 HandUMI 录制重定向到 RM75B 或 Franka Panda，在 Viser 显示目标和实际 TCP 轨迹。

## 安装回放依赖

首次回放前，安装 Python 仿真扩展依赖：

```bash
uv sync --extra sim
```

在 PICO 工作站上，使用 `bash install.sh --sim` 替代最后的 `uv sync` 命令。该脚本会在同步依赖后重新安装本地构建的 XRoboToolkit 包，避免它被覆盖。如果工作站只回放已有数据集，则不需要 XRoboToolkit。

轨迹回放直接读取 Parquet 状态列，不解码数据集中的 MP4 相机数据，因此 IK 回放不需要 FFmpeg。检查或整理相机视频时，请安装并验证 FFmpeg：

```bash
sudo apt update
sudo apt install -y ffmpeg
ffmpeg -version
ffprobe -version
uv run python -c "from torchcodec.decoders import VideoDecoder; print('TorchCodec OK')"
```

如果出现 `Could not load libtorchcodec`，请参阅 [TorchCodec 加载数据集视频失败](../troubleshooting.md#dataset-video-loading-fails-in-torchcodec)。

## 使用本地数据集

在 `configs/rig.yaml` 中设置 `deployment.lab`，并将桌面标定保存到
`configs/calibration/table/local/<robot>.yaml`，或在 `deployment.table_calibrations.<robot>`
中指定本机文件。RM75B 默认读取 `configs/calibration/T_end_tcp.yaml`，
Franka 默认读取 `configs/calibration/robot_tcp/local/franka_emika_panda.yaml`。
也可以通过 `--robot-tcp-calibration` 指定工具快照。

```bash
handumi replay outputs/umi-demo --robot rm75b
handumi replay outputs/umi-demo --robot rm75b --headless --prepare-mode all
```

RM75B 是默认机器人。每段使用桌面标定确定机器人底座，从首个选中帧的录制 TCP 位置和朝向开始求 IK。
用 `--start-frame` 截取时，直接求解所选帧的桌面位姿。每帧验证 TCP 误差，默认位置 5 mm、朝向 5°。
遇到首帧求解失败时，根据错误中的原始帧号和误差检查桌面标定、工具 TCP 标定和目标可达性。
回放和转换在输入、标定和求解设置一致时复用缓存。

### 逐段缓存与后台准备

默认显示所选回合并后台准备其他回合。用 `--episode` 选择初始回合，或在查看器切换。
`--prepare-mode off` 按需准备，`--prepare-mode all` 准备全部回合。
`--headless` 无界面运行，使用 `all` 时，任何回合失败都会返回非零退出码。
`--prepare-workers` 调整并发，`--no-cache` 关闭读写缓存，`--refresh-cache` 重新求解。
切换失败时保留当前回放。

### 独立摆放诊断

```bash
uv run python -m handumi.scripts.replay.diagnose_placement outputs/umi-demo   --episode 0 --output /tmp/handumi-placement-diagnosis.json
```

该工具用于分析仿真候选和几何可达性。

### 小样本速度对比

仓库中的基准工具按 episode 长度分位提取四条完整轨迹，只读取状态、夹爪开度和必要元数据，不解码视频。快照、冻结候选和结果必须放在原数据集之外，机器人 TCP 标定需显式指定：

```bash
export JAX_PLATFORMS=cpu PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
python tools/benchmark_replay_placement.py snapshot outputs/umi-demo \
  /tmp/handumi-replay-sample \
  --robot-tcp-calibration configs/calibration/T_end_tcp.yaml
python tools/benchmark_replay_placement.py run /tmp/handumi-replay-sample \
  /tmp/handumi-replay-candidates.json /tmp/handumi-replay-serial.json \
  --workers 1 --warm-runs 3
python tools/benchmark_replay_placement.py run /tmp/handumi-replay-sample \
  /tmp/handumi-replay-candidates.json /tmp/handumi-replay-parallel.json \
  --workers 4 --warm-runs 3
python tools/benchmark_replay_placement.py compare \
  /tmp/handumi-replay-serial.json /tmp/handumi-replay-parallel.json
```

各版本复用同一快照和冻结候选，性能测试按顺序运行。上述线程与 XLA 设置需在新 Python 进程启动前生效，使串行路径和工作进程采用相同数值环境；仅固定哈希种子不足以保证数值可重复。基准只验证八个朝向的代表候选和两个完整轨迹候选，不能替代全数据集验收。`--shortest` 统一缩为快照中最短的两段，仍保留全部帧。`--capture-dir` 用于单独保存轨迹并以 `compare-captures` 验证数值，捕获产生的 I/O 不应混入纯性能结论；`--reuse-dir` 必须指定空目录，用于分别测量轨迹缓存提升和后续命中。

JSON 分别记录输入准备、候选生成、代表帧评分、完整验证和预热重复结果。冷轮总耗时包含生产模块导入和工作进程启动，不包含 Python 解释器启动；进程树内存为低频 RSS 采样，可能漏掉短暂峰值。IK 的工厂残差名称采用稳定顺序，避免本地 JAXLS 按函数内存地址排列代价组造成跨进程浮点差异，残差、权重和约束保持不变。

## 回放关节级数据集

`handumi replay` 从不绑定机器人的采集数据求解 IK。`handumi replay-joints` 则使用已经包含关节数据的数据集，无需运行 IK：查看器准确显示数据集中存储的数值，正向运动学仅用于报告这些关节对应的 TCP 位置。通过它可以查看策略实际使用的训练数据。

```bash
JAX_PLATFORMS=cpu handumi replay-joints \
  outputs/datasets/handumi-demo-clean-piper-joints \
  --episode 0
```

查看器默认先播放 `--episode` 指定的段（默认 0），并在后台准备其他 episode；使用侧栏的 **Episode** 下拉框切换，当前段会循环播放。切换失败时保留当前画面。`--headless`、输出文件和 `--verify` 仅处理初始指定的段。

该命令读取数据集自身的编码。标准转换结果（`handumi.state_layout` 使用弧度和米）会直接展开为 URDF 关节；采用 LeRobot 从臂布局的数据集，无论由 HandUMI 导出还是由插件录制（`robot_type: bi_piper_follower`、`bi_openarm_follower`），都通过导出器使用的相同布局定义解码，因此参考采集数据和 HandUMI 导出数据可以在同一查看器中回放。如果元数据未指定布局，请传入 `--state-layout`；如果插件录制时使用了角度选项，请传入 `--use-degrees`。缺少此检测时，插件向量与标准向量同为 14 列，`-99.8` 会被直接当作弧度渲染，且不会报错。

`--verify` 通过两种不同方式，将标准转换结果与源采集数据进行比较：

- **完整性**要求精确一致。从相互重叠的 `observation.state` 和 `action` 视图重建求解轨迹后，其结果必须与转换时记录的 `ik_fidelity.output_state_sha256` 逐字节匹配。
- **求解器一致性**会重新求解采集数据并在任务空间比较（默认容差为 `1 mm`、`0.5 deg`）。这不是逐位精确检查，因为 IK 求解器的结果在不同运行之间无法完全复现：在同一台机器上，使用相同参数连续求解同一个 episode，两次结果相差约 `2e-3 rad`。因此转换会复用轨迹回放已经求解的结果，`qpos_sha256` 也只与存储的轨迹匹配。

```bash
JAX_PLATFORMS=cpu handumi replay-joints \
  outputs/datasets/handumi-demo-clean-piper-joints \
  --episode 0 --headless --verify --strict-verify
```

如需在实体机器人上回放同一数据集，请使用 `handumi replay-real`；参阅[实体机器人遥操作](../physical_robots/real_teleoperation.md)。

## 阅读诊断信息

- `deployment calibration` 记录本机桌面标定、验证状态和源文件。
- `source TCP workspace bounds` 显示示教 TCP 在桌面系的范围。
- 新保存的 NPZ 以 `start_reference=absolute` 记录录制首帧起点。
- `IK EE error` 为录制目标与实际求得的 TCP 位置、朝向误差。
- `qpos` 对应原始选中帧。NPZ 也保存目标和实际达到的 TCP 位姿。
