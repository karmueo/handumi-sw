/**
 * @file handumi_survive.h
 * @brief HandUMI 对 libsurvive 的轻量 C 包装接口，用于按序列号读取 Vive Tracker 位姿与电量。
 */

#ifndef HANDUMI_SURVIVE_H
#define HANDUMI_SURVIVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief libsurvive 追踪会话的不透明句柄。
 */
typedef struct HandumiSurviveHandle HandumiSurviveHandle;

/**
 * @brief 单次轮询返回的 Tracker 位姿与电量快照。
 *
 * 未加载桌面坐标系帧文件时，位姿位于 libsurvive 默认右手世界坐标系（+Z 约朝上）；
 * 通过 handumi_survive_open_with_frame 加载桌面帧文件后，位姿直接位于该桌面坐标系。
 * 位置单位为米，四元数按 (qw, qx, qy, qz) 存储并已归一化。
 */
typedef struct HandumiSurviveSample {
    double pos[3];             /**< 世界坐标系下的三维位置 (x, y, z)，单位米。 */
    double quat_wxyz[4];       /**< Tracker 本体到世界系的单位四元数 (qw, qx, qy, qz)。 */
    double device_time_s;      /**< 设备时钟秒数（timecode / timebase_hz）。 */
    int64_t pose_monotonic_ns; /**< 位姿回调触发瞬间的主机 CLOCK_MONOTONIC 时间戳（纳秒）。 */
    uint64_t pose_sequence;    /**< 递增的有效位姿回调序号，0 表示尚未收到有效位姿。 */
    int32_t connected;         /**< 目标 Tracker 当前是否在线且未断开（0/1）。 */
    int32_t pose_valid;        /**< 最近一次位姿是否有效且未断连（0/1）。 */
    int32_t battery_valid;     /**< 是否已收到有效电量上报，排除初始 (0, false) 占位态（0/1）。 */
    int32_t battery_percent;   /**< 电池剩余电量百分比（0..100）。 */
    int32_t battery_charging;  /**< 是否处于充电状态（0/1）。 */
    char serial[32];           /**< 实际匹配到的 Tracker 序列号（以 NUL 结尾）。 */
    char codename[16];         /**< 实际匹配到的 libsurvive 设备代号（以 NUL 结尾）。 */
} HandumiSurviveSample;

/**
 * @brief 创建并启动一个 libsurvive Tracker 追踪会话。
 *
 * 初始化 libsurvive 上下文，注册位姿与断连回调，并启动驱动。调用方应在同一个
 * 线程中串行调用 handumi_survive_open / handumi_survive_step / handumi_survive_close。
 *
 * @param serial 目标 Tracker 序列号；为空字符串或 NULL 时自动绑定首个输出位姿的 Tracker。
 * @param configfile 可选的 libsurvive 配置文件路径；为空字符串或 NULL 时使用默认路径。
 * @param lock_scene 非零时禁用 globalscenesolver，避免已标定桌面会话期间世界坐标系漂移。
 * @param verbosity libsurvive 日志详细等级（例如 0 或 10）。
 * @param err_buf 失败时写入人类可读的 UTF-8 错误信息缓冲区，可为 NULL。
 * @param err_buf_size 错误信息缓冲区字节长度。
 * @return 成功返回会话句柄，失败返回 NULL（并向 err_buf 写入原因）。
 */
HandumiSurviveHandle *handumi_survive_open(
    const char *serial,
    const char *configfile,
    int lock_scene,
    int verbosity,
    char *err_buf,
    size_t err_buf_size
);

/**
 * @brief 创建并启动一个支持可选桌面坐标系帧文件的 libsurvive Tracker 追踪会话。
 *
 * 当 frame_file 非空时，加载桌面帧文件（一行 7 个空白分隔数值：x y z qw qx qy qz，
 * 表示桌面系到世界系的变换），自动锁定 globalscenesolver=0 防止世界坐标漂移，
 * 并在每次位姿回调中实时将 Tracker 位姿转换到桌面坐标系输出。
 *
 * @param serial 目标 Tracker 序列号；为空字符串或 NULL 时自动绑定首个输出位姿的 Tracker。
 * @param configfile 可选的 libsurvive 配置文件路径；为空字符串或 NULL 时使用默认路径。
 * @param frame_file 可选的桌面坐标系帧文件路径（desk.frame）；为空字符串或 NULL 时输出原始世界坐标。
 * @param lock_scene 非零时禁用 globalscenesolver；当 frame_file 非空时始终强制禁用。
 * @param verbosity libsurvive 日志详细等级（例如 0 或 10）。
 * @param err_buf 失败时写入人类可读的 UTF-8 错误信息缓冲区，可为 NULL。
 * @param err_buf_size 错误信息缓冲区字节长度。
 * @return 成功返回会话句柄，失败返回 NULL（并向 err_buf 写入原因）。
 */
HandumiSurviveHandle *handumi_survive_open_with_frame(
    const char *serial,
    const char *configfile,
    const char *frame_file,
    int lock_scene,
    int verbosity,
    char *err_buf,
    size_t err_buf_size
);

/**
 * @brief 解析并校验 desk.frame 桌面坐标系帧文件，输出桌面到世界及其逆变换。
 *
 * 纯离线辅助接口，不初始化硬件或 libsurvive 上下文，便于外部校验与单元测试。
 *
 * @param frame_file desk.frame 文件路径，不可为 NULL 或空字符串。
 * @param out_frame_to_world_pos 可选输出：桌面原点在世界系下的坐标 [3]，可为 NULL。
 * @param out_frame_to_world_wxyz 可选输出：归一化后的桌面到世界四元数 (qw, qx, qy, qz) [4]，可为 NULL。
 * @param out_world_to_frame_pos 可选输出：世界原点在桌面系下的坐标 [3]，可为 NULL。
 * @param out_world_to_frame_wxyz 可选输出：世界到桌面四元数 (qw, qx, qy, qz) [4]，可为 NULL。
 * @param err_buf 失败时写入人类可读的 UTF-8 错误信息缓冲区，可为 NULL。
 * @param err_buf_size 错误信息缓冲区字节长度。
 * @return 成功返回 0，失败返回非零。
 */
int handumi_survive_load_frame_file(
    const char *frame_file,
    double out_frame_to_world_pos[3],
    double out_frame_to_world_wxyz[4],
    double out_world_to_frame_pos[3],
    double out_world_to_frame_wxyz[4],
    char *err_buf,
    size_t err_buf_size
);

/**
 * @brief 使用给定的 world_to_frame 变换将单个原始世界位姿转换为桌面坐标系位姿。
 *
 * 与底层回调完全一致地调用 ApplyPoseToPose 并归一化四元数，便于离线测试验证。
 *
 * @param world_to_frame_pos 世界到桌面平移向量 [3]。
 * @param world_to_frame_wxyz 世界到桌面四元数 (qw, qx, qy, qz) [4]。
 * @param in_pos 原始世界系位置 [3]。
 * @param in_wxyz 原始世界系四元数 (qw, qx, qy, qz) [4]。
 * @param out_pos 输出桌面系位置 [3]。
 * @param out_wxyz 输出归一化桌面系四元数 (qw, qx, qy, qz) [4]。
 * @param err_buf 失败时写入的错误信息缓冲区，可为 NULL。
 * @param err_buf_size 错误信息缓冲区字节长度。
 * @return 成功返回 0，失败返回非零。
 */
int handumi_survive_transform_pose(
    const double world_to_frame_pos[3],
    const double world_to_frame_wxyz[4],
    const double in_pos[3],
    const double in_wxyz[4],
    double out_pos[3],
    double out_wxyz[4],
    char *err_buf,
    size_t err_buf_size
);

/**
 * @brief 执行一次 libsurvive 轮询并读取当前位姿与电量快照。
 *
 * 内部调用 survive_poll，并在上下文锁保护下同步读取目标 Tracker 的连接、位姿及电量状态。
 *
 * @param handle 由 handumi_survive_open 返回的会话句柄。
 * @param out_sample 输出参数，用于接收本轮快照，不可为 NULL。
 * @param err_buf 轮询异常时写入的错误信息缓冲区，可为 NULL。
 * @param err_buf_size 错误信息缓冲区字节长度。
 * @return 返回 0 表示轮询正常；返回非零表示发生错误或驱动停止。
 */
int handumi_survive_step(
    HandumiSurviveHandle *handle,
    HandumiSurviveSample *out_sample,
    char *err_buf,
    size_t err_buf_size
);

/**
 * @brief 关闭 libsurvive 会话并释放所有关联内存与 USB 资源。
 *
 * @param handle 会话句柄；允许传入 NULL（无操作）。
 */
void handumi_survive_close(HandumiSurviveHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* HANDUMI_SURVIVE_H */
