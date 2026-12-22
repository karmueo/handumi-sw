/**
 * @file lighthouse_fixture.c
 * @brief 模拟驱动的二代光扫解码回调，验证原生采集、实际投影模型与 Python 结构对齐。
 */

#include "handumi_survive.c"

/**
 * @brief 模拟场景求解器已安装的同步回调。
 * @param so 设备对象。
 * @param channel 硬件通道。
 * @param ticks 设备时钟计数。
 * @param ootx 同步数据位。
 * @param gen 同步标志。
 */
static void count_sync(SurviveObject *so, survive_channel channel, uint32_t ticks, bool ootx, bool gen) {
    so->stats.syncs[0]++;
}

/**
 * @brief 只对首个传感器触发解码，保留另一个未解码的光扫。
 * @param so 设备对象。
 * @param channel 硬件通道。
 * @param sensor 感光器编号。
 * @param ticks 设备时钟计数。
 * @param half 半周期标志。
 */
static void decode_sweep(SurviveObject *so, survive_channel channel, int sensor, uint32_t ticks, bool half) {
    if (sensor == 0) {
        so->ctx->sweep_angleproc(so, channel, sensor, ticks, 1, 0.125);
    }
}

/**
 * @brief 用命中数确认诊断钩子向原解算器转发了角度。
 * @param so 设备对象。
 * @param channel 硬件通道。
 * @param sensor 感光器编号。
 * @param ticks 设备时钟计数。
 * @param plane 扫描平面。
 * @param angle 实测角（弧度）。
 */
static void count_angle(SurviveObject *so, survive_channel channel, int sensor, uint32_t ticks, int8_t plane, FLT angle) {
    so->stats.accepted_data[0]++;
}

/**
 * @brief 生成跨硬件时钟回绕的光扫和过期位姿样本，不启动硬件。
 * @param out 由 Python 分配的窗口。
 * @param size Python 结构体字节数。
 * @return 缓冲区或回调错误返回非零。
 */
int simulate_light(HandumiLightBatch *out, size_t size) {
    SurviveContext ctx = {0};  /**< 独立的模拟场景。 */
    HandumiSurviveHandle handle = {.ctx = &ctx};  /**< 仅在本次测试使用的会话。 */
    ctx.user_ptr = &handle;
    ctx.syncproc = count_sync;
    ctx.sweepproc = decode_sweep;
    ctx.sweep_angleproc = count_angle;
    strcpy(handle.target_serial, "fixture");
    handle.latest.pose_monotonic_ns = monotonic_time_ns();
    ctx.lh_version = 1;
    for (int i = 0; i < NUM_GEN2_LIGHTHOUSES; i++) {  /**< 清除未分配的槽位。 */
        ctx.bsd[i].mode = 0xff;
    }
    ctx.bsd_map[5] = 0;
    ctx.bsd[0].mode = 5;
    ctx.bsd[0].PositionSet = 1;
    ctx.bsd[0].Pose.Rot[0] = 1;
    ctx.bsd[0].Pose.Pos[2] = 1;
    ctx.bsd[0].BaseStationID = 123;
    ctx.floor_offset = 0.1;
    handle.has_frame = 1;
    handle.world_to_frame.Rot[0] = 1;
    handle.world_to_frame.Pos[0] = 0.2;
    handle.latest.pose_valid = 1;
    FLT sensors[6] = {0};  /**< 两个传感器，测试点取在光轴上。 */
    SurviveObject so = {0};  /**< 目标 Tracker，设备时钟 48 MHz。 */
    so.ctx = &ctx;
    so.object_subtype = SURVIVE_OBJECT_SUBTYPE_TRACKER_GEN2;
    strcpy(so.serial_number, "fixture");
    so.timebase_hz = 48000000;
    so.sensor_ct = 2;
    so.sensor_locations = sensors;
    so.OutPoseIMU.Rot[0] = 1;
    so.OutPose_timecode = UINT32_MAX - 9;
    if (handumi_survive_read_lighthouse(&handle, out, size)) {
        return 1;
    }
    ctx.syncproc(&so, 5, 8, true, false);
    ctx.sweepproc(&so, 5, 0, 10, true);
    ctx.sweepproc(&so, 5, 1, 11, false);
    ctx.sweepproc(&so, 5, 0, 1000000, false);
    strcpy(handle.target_serial, "different");
    ctx.sweepproc(&so, 5, 0, 1000001, false);
    int status = handumi_survive_read_lighthouse(&handle, out, size);  /**< 读取整个窗口的返回码。 */
    free(handle.light);
    return status || so.stats.accepted_data[0] != 3 || so.stats.syncs[0] != 1;
}
