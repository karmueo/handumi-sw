/**
 * @file handumi_survive.c
 * @brief 基于 libsurvive 的 Vive Tracker 位姿、电量和 Lighthouse 光扫采集包装实现。
 *
 * 核心回调、姿态有效性校验与电量占位过滤逻辑参考 libsurvive/vive-tracker-demo.c。
 */

#include "handumi_survive.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <survive.h>
#include <survive_reproject.h>
#include <time.h>

/**
 * @brief 单个追踪会话的内部状态。
 */
struct HandumiSurviveHandle {
    SurviveContext *ctx;          /**< libsurvive 运行时上下文指针。 */
    HandumiLightBatch *light;     /**< 仅录制光扫时分配的窗口缓存。 */
    HandumiLightEvent *pending;   /**< 光扫解码期间关联到同步触发的角度回调。 */
    sync_process_func prior_sync;                /**< 已安装的同步回调，可能包含全局场景求解。 */
    sweep_process_func prior_sweep;              /**< 二代光扫解码回调。 */
    sweep_angle_process_func prior_sweep_angle;  /**< 二代角度融合回调。 */
    light_process_func prior_light;              /**< 一代光扫解码回调。 */
    angle_process_func prior_angle;              /**< 一代角度融合回调。 */
    HandumiSurviveSample latest;  /**< 最近一次由回调和轮询维护的样本快照。 */
    SurvivePose world_to_frame;   /**< 世界坐标系到目标桌面坐标系的刚体逆变换。 */
    int has_frame;                /**< 是否已加载并启用桌面坐标系变换（0/1）。 */
    char target_serial[32];       /**< 期望绑定的 Tracker 序列号；为空表示绑定首个 Tracker。 */
    pthread_mutex_t diag_lock;    /**< 保护诊断日志缓冲与权限错误标志的互斥锁。 */
    int diag_lock_initialized;    /**< 诊断互斥锁是否已完成初始化（0/1）。 */
    char last_diag[512];          /**< 最近一条值得报告的诊断/权限错误日志。 */
    int usb_access_error;         /**< 是否在日志中观测到 LIBUSB_ERROR_ACCESS（0/1）。 */
};

/**
 * @brief 安全写入错误信息缓冲区。
 *
 * @param err_buf 目标错误缓冲区，可为 NULL。
 * @param err_buf_size 缓冲区总大小（字节）。
 * @param message 待写入的文本。
 */
static void set_error_text(char *err_buf, size_t err_buf_size, const char *message) {
    if (!err_buf || err_buf_size == 0) {
        return;
    }
    snprintf(err_buf, err_buf_size, "%s", message ? message : "unknown error");
}

/**
 * @brief 安全复制固定长度字符串，确保始终以 NUL 结尾。
 *
 * @param dst 目标缓冲区。
 * @param dst_size 目标缓冲区字节长度。
 * @param src 源字符串指针。
 * @param src_max 源缓冲区的最大读取字节数。
 */
static void copy_bounded_str(char *dst, size_t dst_size, const char *src, size_t src_max) {
    if (!dst || dst_size == 0) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t limit = dst_size - 1;  /**< 预留末尾 NUL 字节后的最大可写长度。 */
    if (src_max < limit) {
        limit = src_max;
    }
    size_t len = strnlen(src, limit);  /**< 实际需要复制的有效字符长度。 */
    memcpy(dst, src, len);
    dst[len] = '\0';
}

/**
 * @brief 获取当前主机 CLOCK_MONOTONIC 单调时钟时间戳（纳秒）。
 *
 * @return 当前单调时钟纳秒值。
 */
static int64_t monotonic_time_ns(void) {
    struct timespec now;  /**< 系统单调时钟原始结构。 */
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)now.tv_sec * 1000000000LL + (int64_t)now.tv_nsec;
}

/**
 * @brief 判断对象是否为 Vive Tracker（支持 1.0/2.0/3.0）且符合序列号过滤条件。
 *
 * @param handle 会话句柄。
 * @param object 待检查的 libsurvive 设备对象。
 * @return 匹配返回 true，否则返回 false。
 */
static bool matches_tracker(const HandumiSurviveHandle *handle, const SurviveObject *object) {
    if (!object || !object->serial_number[0]) {
        return false;
    }
    bool is_tracker = (
        object->object_subtype == SURVIVE_OBJECT_SUBTYPE_TRACKER_GEN2 ||
        object->object_subtype == SURVIVE_OBJECT_SUBTYPE_TRACKER
    );  /**< 兼容 Vive Tracker 1.0 与 2.0/3.0（GEN2）。 */
    if (!is_tracker) {
        return false;
    }
    if (handle->target_serial[0]) {
        return strncmp(handle->target_serial, object->serial_number, sizeof(object->serial_number)) == 0;
    }
    if (handle->latest.serial[0]) {
        return strncmp(handle->latest.serial, object->serial_number, sizeof(object->serial_number)) == 0;
    }
    return true;
}

/**
 * @brief 校验 SurvivePose 位置与四元数全部为有限值且四元数模长非零。
 *
 * @param pose 待校验的位姿指针。
 * @return 有效返回 true，否则返回 false。
 */
static bool valid_pose(const SurvivePose *pose) {
    if (!pose) {
        return false;
    }
    for (size_t i = 0; i < 3; i++) {  /**< 位置分量索引。 */
        if (!isfinite(pose->Pos[i])) {
            return false;
        }
    }
    for (size_t i = 0; i < 4; i++) {  /**< 四元数分量索引。 */
        if (!isfinite(pose->Rot[i])) {
            return false;
        }
    }
    FLT magnitude = quatmagnitude(pose->Rot);  /**< 四元数欧氏模长。 */
    return isfinite(magnitude) && magnitude > 0.0;
}

/**
 * @brief libsurvive 日志回调：将日志写入 stderr 并捕获关键 USB 权限诊断。
 *
 * @param ctx libsurvive 上下文。
 * @param level 日志级别。
 * @param message 日志正文。
 */
static void log_message(SurviveContext *ctx, SurviveLogLevel level, const char *message) {
    if (!message) {
        return;
    }
    HandumiSurviveHandle *handle = ctx ? (HandumiSurviveHandle *)ctx->user_ptr : NULL;  /**< 关联的包装会话句柄。 */
    if (handle) {
        bool is_usb_access = (
            strstr(message, "LIBUSB_ERROR_ACCESS") != NULL ||
            strstr(message, "Permission denied") != NULL
        );  /**< 是否命中 USB 权限拒绝关键字。 */
        if (is_usb_access || level <= SURVIVE_LOG_LEVEL_ERROR) {
            pthread_mutex_lock(&handle->diag_lock);
            if (is_usb_access) {
                handle->usb_access_error = 1;
            }
            copy_bounded_str(handle->last_diag, sizeof(handle->last_diag), message, sizeof(handle->last_diag) - 1);
            pthread_mutex_unlock(&handle->diag_lock);
        }
    }
    FILE *target = (ctx && ctx->log_target && ctx->log_target != stdout) ? ctx->log_target : stderr;  /**< 始终避免向 stdout 写日志。 */
    fprintf(target, "%s\n", message);
}

/**
 * @brief 读取并校验 desk.frame 帧文件，计算世界系到桌面系的逆变换。
 *
 * 与 libsurvive/vive-tracker-demo.c 的 load_frame 保持完全一致的文件格式与求逆约定：
 * 文件内容为 7 个空白分隔数值 x y z qw qx qy qz（表示 frame_to_world）。
 *
 * @param path desk.frame 文件路径。
 * @param out_world_to_frame 输出世界系到桌面系变换，不可为 NULL。
 * @param out_frame_to_world 可选输出归一化后的桌面系到世界系变换，可为 NULL。
 * @param err_buf 错误信息缓冲区，可为 NULL。
 * @param err_buf_size 错误信息缓冲区长度。
 * @return 成功返回 true，失败返回 false 并写入 err_buf。
 */
static bool load_frame_file_internal(
    const char *path,
    SurvivePose *out_world_to_frame,
    SurvivePose *out_frame_to_world,
    char *err_buf,
    size_t err_buf_size
) {
    if (!path || !path[0] || !out_world_to_frame) {
        set_error_text(err_buf, err_buf_size, "桌面帧文件路径为空或参数无效");
        return false;
    }

    FILE *file = fopen(path, "r");  /**< 打开的桌面帧文件流。 */
    if (!file) {
        char msg[512];  /**< 格式化后的打开失败错误信息。 */
        snprintf(msg, sizeof(msg), "无法打开桌面帧文件 %s（%s）", path, strerror(errno));
        set_error_text(err_buf, err_buf_size, msg);
        return false;
    }

    SurvivePose frame_to_world = {0};  /**< 文件中存储的桌面系到世界系原始位姿。 */
    char extra = '\0';                 /**< 用于检测末尾是否存在多余字符的占位字符。 */
    int fields = fscanf(
        file,
        SurvivePose_sformat " %c",
        SURVIVE_POSE_SCAN_EXPAND(frame_to_world),
        &extra
    );  /**< 成功解析的空白分隔字段数量。 */
    bool read_ok = !ferror(file);  /**< 文件流读取期间是否未发生 I/O 错误。 */
    fclose(file);

    if (!read_ok || fields != 7 || !valid_pose(&frame_to_world)) {
        char msg[512];  /**< 格式化后的格式校验失败信息。 */
        snprintf(
            msg,
            sizeof(msg),
            "桌面帧文件 %s 格式无效，期望 7 个有限数值（x y z qw qx qy qz）",
            path
        );
        set_error_text(err_buf, err_buf_size, msg);
        return false;
    }

    FLT magnitude = quatmagnitude(frame_to_world.Rot);  /**< 原始四元数欧氏模长。 */
    if (!isfinite(magnitude) || magnitude == 0) {
        char msg[512];  /**< 四元数模长无效错误信息。 */
        snprintf(msg, sizeof(msg), "桌面帧文件 %s 中的四元数模长为零或非有限值", path);
        set_error_text(err_buf, err_buf_size, msg);
        return false;
    }

    quatnormalize(frame_to_world.Rot, frame_to_world.Rot);
    SurvivePose world_to_frame = {0};  /**< 求逆后的世界系到桌面系变换。 */
    InvertPose(&world_to_frame, &frame_to_world);
    if (!valid_pose(&world_to_frame)) {
        char msg[512];  /**< 逆变换校验失败信息。 */
        snprintf(msg, sizeof(msg), "桌面帧文件 %s 求逆后产生非有限变换", path);
        set_error_text(err_buf, err_buf_size, msg);
        return false;
    }

    *out_world_to_frame = world_to_frame;
    if (out_frame_to_world) {
        *out_frame_to_world = frame_to_world;
    }
    return true;
}

/**
 * @brief 将数组形式的位置和 (qw, qx, qy, qz) 四元数拷贝到 SurvivePose 结构。
 *
 * @param dst 目标 SurvivePose 指针。
 * @param pos 输入位置数组 [3]。
 * @param wxyz 输入四元数数组 (qw, qx, qy, qz) [4]。
 */
static void fill_survive_pose(SurvivePose *dst, const double pos[3], const double wxyz[4]) {
    dst->Pos[0] = (FLT)pos[0];
    dst->Pos[1] = (FLT)pos[1];
    dst->Pos[2] = (FLT)pos[2];
    dst->Rot[0] = (FLT)wxyz[0];
    dst->Rot[1] = (FLT)wxyz[1];
    dst->Rot[2] = (FLT)wxyz[2];
    dst->Rot[3] = (FLT)wxyz[3];
}

/**
 * @brief 将 SurvivePose 的位置和四元数写回双精度输出数组。
 *
 * @param src 源 SurvivePose 指针。
 * @param out_pos 可选输出位置数组 [3]。
 * @param out_wxyz 可选输出四元数数组 (qw, qx, qy, qz) [4]。
 */
static void export_survive_pose(const SurvivePose *src, double out_pos[3], double out_wxyz[4]) {
    if (out_pos) {
        out_pos[0] = (double)src->Pos[0];
        out_pos[1] = (double)src->Pos[1];
        out_pos[2] = (double)src->Pos[2];
    }
    if (out_wxyz) {
        out_wxyz[0] = (double)src->Rot[0];
        out_wxyz[1] = (double)src->Rot[1];
        out_wxyz[2] = (double)src->Rot[2];
        out_wxyz[3] = (double)src->Rot[3];
    }
}

/**
 * @brief 为目标 Tracker 保留光扫事件，满时计数并继续正常定位。
 * @param so 产生光扫的设备。
 * @param generation 基站代际。
 * @param channel 硬件通道。
 * @param sensor 感光器编号，负值表示同步。
 * @param ticks 原始硬件时间。
 * @return 对应的写入位置，未采集时为空。
 */
static HandumiLightEvent *new_light(SurviveObject *so, int generation, int channel, int sensor, uint32_t ticks) {
    HandumiSurviveHandle *handle = so->ctx->user_ptr;  /**< 当前采集会话。 */
    if ((!handle->latest.serial[0] && !handle->target_serial[0]) ||
        !matches_tracker(handle, so) || channel < 0 || channel >= NUM_GEN2_LIGHTHOUSES) {
        return NULL;
    }
    HandumiLightBatch *batch = handle->light;  /**< 本轮写入缓存。 */
    if (batch->count == HANDUMI_LIGHT_CAPACITY) {
        batch->dropped++;
        return NULL;
    }
    batch->timebase_hz = so->timebase_hz;
    batch->sensor_count = so->sensor_ct;
    HandumiLightEvent *event = &batch->events[batch->count++];  /**< 当前光扫槽位。 */
    *event = (HandumiLightEvent){
        .monotonic_ns = monotonic_time_ns(), .angle = NAN, .predicted = NAN,
        .ticks = ticks, .pose_delta = INT32_MIN, .sensor = sensor, .plane = -1,
        .generation = generation, .channel = channel, .raw = 1,
    };
    return event;
}

/**
 * @brief 在默认解算器融合本次光扫前，按最近的 IMU 世界位姿重投影传感器。
 * @param so 当前设备，感光器坐标位于 IMU 系。
 * @param station 运行时基站索引。
 * @param sensor 感光器编号。
 * @param ticks 实测光扫时钟。
 * @param plane 扫描平面。
 * @param angle 实测角（弧度）。
 */
static void record_angle(SurviveObject *so, int station, int sensor, uint32_t ticks, int plane, FLT angle) {
    HandumiSurviveHandle *handle = so->ctx->user_ptr;  /**< 当前会话。 */
    if (station < 0 || station >= NUM_GEN2_LIGHTHOUSES || !matches_tracker(handle, so)) {
        return;
    }
    BaseStationData *base = &so->ctx->bsd[station];  /**< 解算器实际使用的基站。 */
    HandumiLightEvent *event = handle->pending;  /**< 默认光扫处理函数同步触发角度回调。 */
    if (!event || event->ticks != ticks || event->sensor != sensor || event->channel != base->mode) {
        /* 回放驱动也可能直接提供角度，不将这种记录计为原始命中。 */
        if (handle->light->count == HANDUMI_LIGHT_CAPACITY) {
            return;
        }
        event = new_light(so, so->ctx->lh_version + 1, base->mode, sensor, ticks);
        if (!event) {
            return;
        }
        event->raw = 0;
    }
    event->plane = plane;
    event->angle = angle;
    if (!so->OutPose_timecode || !handle->latest.pose_valid || so->timebase_hz <= 0) {
        return;
    }
    /* 先在 32 位计数域内相减，跨回绕时仍能得到相邻事件的有符号间隔。 */
    event->pose_delta = (int32_t)(ticks - (uint32_t)so->OutPose_timecode);
    if (fabs((double)event->pose_delta) > so->timebase_hz * 0.020 ||
        event->monotonic_ns - handle->latest.pose_monotonic_ns > 50000000LL ||
        !base->PositionSet || !valid_pose(&base->Pose) || !valid_pose(&so->OutPoseIMU) ||
        !so->sensor_locations || sensor < 0 || sensor >= so->sensor_ct || plane < 0 || plane > 1 ||
        so->ctx->lh_version != event->generation - 1) {
        return;
    }
    survive_reproject_full_xy_fn_t project = survive_reproject_model(so->ctx)->reprojectAxisFullFn[plane];  /**< 对应代际和平面的投影函数。 */
    if (!project) {
        return;
    }
    const FLT *point = so->sensor_locations + sensor * 3;  /**< IMU 系传感器位置（米）。 */
    LinmathPoint3d scaled;  /**< 与定位器一致，绕追踪参考系原点缩放后的感光器坐标。 */
    if (so->sensor_scale > 0 && so->sensor_scale != 1) {
        SurvivePose inverse = InvertPoseRtn(&so->imu2trackref);  /**< 追踪参考系到 IMU 系。 */
        LinmathPoint3d ref;  /**< 追踪参考系下的感光器坐标。 */
        ApplyPoseToPoint(ref, &so->imu2trackref, point);
        scale3d(ref, ref, so->sensor_scale);
        ApplyPoseToPoint(scaled, &inverse, ref);
        point = scaled;
    }
    SurvivePose world_to_lh = InvertPoseRtn(&base->Pose);  /**< 未施加桌面变换的世界系到基站系。 */
    event->predicted = project(&so->OutPoseIMU, point, &world_to_lh, &base->fcal[plane]);
}

/**
 * @brief 记录二代同步脉冲的通道、设备计数、OOTX 和 gen 位，随后调用原处理函数。
 * @param so 产生事件的设备。
 * @param channel 硬件通道。
 * @param ticks 原始设备时钟计数。
 * @param ootx 同步数据位。
 * @param gen 二代同步标志。
 */
static void capture_sync(SurviveObject *so, survive_channel channel, uint32_t ticks, bool ootx, bool gen) {
    HandumiLightEvent *event = new_light(so, 2, channel, -1, ticks);  /**< 当前同步事件。 */
    if (event) {
        event->code = ootx;
        event->sync_gen = gen;
    }
    HandumiSurviveHandle *handle = so->ctx->user_ptr;  /**< 原同步回调所在会话。 */
    handle->prior_sync(so, channel, ticks, ootx, gen);
}

/**
 * @brief 保存二代原始光扫，解码失败时仍保留设备时间、传感器和半周期位。
 * @param so 产生事件的设备。
 * @param channel 硬件通道。
 * @param sensor 感光器编号，负值表示同步。
 * @param ticks 原始设备时钟计数。
 * @param half 半周期标志。
 */
static void capture_sweep(SurviveObject *so, survive_channel channel, int sensor, uint32_t ticks, bool half) {
    HandumiSurviveHandle *handle = so->ctx->user_ptr;  /**< 缓存当前待解码事件的会话。 */
    handle->pending = new_light(so, 2, channel, sensor, ticks);
    if (handle->pending) {
        handle->pending->code = half;
    }
    handle->prior_sweep(so, channel, sensor, ticks, half);
    handle->pending = NULL;
}

/**
 * @brief 将二代解码平面和弧度角关联到光扫，保留默认融合处理。
 * @param so 产生事件的设备。
 * @param channel 硬件通道。
 * @param sensor 感光器编号，负值表示同步。
 * @param ticks 原始设备时钟计数。
 * @param plane 扫描平面。
 * @param angle 实测角（弧度）。
 */
static void capture_sweep_angle(SurviveObject *so, survive_channel channel, int sensor, uint32_t ticks, int8_t plane, FLT angle) {
    if (channel < NUM_GEN2_LIGHTHOUSES) {
        record_angle(so, so->ctx->bsd_map[channel], sensor, ticks, plane, angle);
    }
    HandumiSurviveHandle *handle = so->ctx->user_ptr;  /**< 原二代角度回调所在会话。 */
    handle->prior_sweep_angle(so, channel, sensor, ticks, plane, angle);
}

/**
 * @brief 保存一代已分站的光扫与同步事件，包括脉冲宽度及相对同步的设备计数。
 * @param so 产生事件的设备。
 * @param sensor 感光器编号，负值表示同步。
 * @param code 一代轴与同步编码。
 * @param offset 扫内时间计数。
 * @param ticks 原始设备时钟计数。
 * @param length 脉冲宽度计数。
 * @param channel 硬件通道。
 */
static void capture_light(SurviveObject *so, int sensor, int code, int offset, uint32_t ticks, uint32_t length, uint32_t channel) {
    HandumiSurviveHandle *handle = so->ctx->user_ptr;  /**< 缓存当前待解码事件的会话。 */
    handle->pending = new_light(so, 1, channel, sensor, ticks);
    if (handle->pending) {
        handle->pending->code = code;
        handle->pending->sweep_ticks = offset;
        handle->pending->length = length;
    }
    handle->prior_light(so, sensor, code, offset, ticks, length, channel);
    handle->pending = NULL;
}

/**
 * @brief 记录一代扫描轴及实测角（弧度），向原定位器转发完整参数。
 * @param so 产生事件的设备。
 * @param sensor 感光器编号，负值表示同步。
 * @param code 一代轴与同步编码。
 * @param ticks 原始设备时钟计数。
 * @param length 脉冲宽度（秒）。
 * @param angle 实测角（弧度）。
 * @param station 基站索引。
 */
static void capture_angle(SurviveObject *so, int sensor, int code, uint32_t ticks, FLT length, FLT angle, uint32_t station) {
    record_angle(so, station, sensor, ticks, code & 1, angle);
    HandumiSurviveHandle *handle = so->ctx->user_ptr;  /**< 原一代角度回调所在会话。 */
    handle->prior_angle(so, sensor, code, ticks, length, angle, station);
}

int handumi_survive_read_lighthouse(HandumiSurviveHandle *handle, HandumiLightBatch *batch, size_t size) {
    if (!handle || !handle->ctx || !batch || size != sizeof(*batch)) {
        return -1;
    }
    _Static_assert(HANDUMI_STATION_CAPACITY == NUM_GEN2_LIGHTHOUSES, "基站槽位数量不匹配");
    SurviveContext *ctx = handle->ctx;  /**< 与轮询调用共享同一上下文锁。 */
    if (!handle->light) {
        handle->light = calloc(1, sizeof(*batch));
        if (!handle->light) {
            return -1;
        }
        /* 驱动启动后可能已挂接场景求解器，必须保留原回调链。 */
        handle->prior_sync = survive_install_sync_fn(ctx, capture_sync);
        handle->prior_sweep = survive_install_sweep_fn(ctx, capture_sweep);
        handle->prior_sweep_angle = survive_install_sweep_angle_fn(ctx, capture_sweep_angle);
        handle->prior_light = survive_install_light_fn(ctx, capture_light);
        handle->prior_angle = survive_install_angle_fn(ctx, capture_angle);
    }
    memcpy(batch, handle->light, offsetof(HandumiLightBatch, events) + handle->light->count * sizeof(HandumiLightEvent));
    handle->light->count = handle->light->dropped = 0;
    batch->end_ns = monotonic_time_ns();
    handle->light->start_ns = batch->end_ns;
    for (int i = 0; i < HANDUMI_STATION_CAPACITY; i++) {  /**< libsurvive 基站索引。 */
        const BaseStationData *base = &ctx->bsd[i];  /**< 窗口末尾的运行时状态。 */
        HandumiStation *station = &batch->stations[i];  /**< 返回给录制线程的快照。 */
        station->channel = base->mode >= NUM_GEN2_LIGHTHOUSES ? -1 : base->mode;
        station->id = base->BaseStationID;
        station->ootx = base->OOTXSet;
        station->disabled = base->disable;
        if (station->channel >= 0 && base->PositionSet && valid_pose(&base->Pose)) {
            SurvivePose pose = base->Pose;  /**< 依次应用和 Tracker 相同的地面及桌面变换。 */
            pose.Pos[2] -= ctx->floor_offset;
            if (handle->has_frame) {
                ApplyPoseToPose(&pose, &handle->world_to_frame, &pose);
            }
            export_survive_pose(&pose, station->pose, NULL);
            for (int j = 0; j < 4; j++) {  /**< 将 wxyz 排列为 ROS 使用的 xyzw。 */
                station->pose[3 + j] = pose.Rot[(j + 1) % 4];
            }
            station->positioned = 1;
        }
    }
    return 0;
}

/**
 * @brief libsurvive 位姿回调：若启用桌面帧则先变换到桌面系，再校验、归一化并记录快照。
 *
 * @param object 产生位姿更新的设备对象。
 * @param timecode 设备硬件时钟计数。
 * @param pose 世界系下的设备位姿。
 */
static void capture_pose(SurviveObject *object, survive_long_timecode timecode, const SurvivePose *pose) {
    survive_default_pose_process(object, timecode, pose);
    HandumiSurviveHandle *handle = (HandumiSurviveHandle *)object->ctx->user_ptr;  /**< 会话状态指针。 */
    if (!handle || !matches_tracker(handle, object) || object->timebase_hz <= 0 || !valid_pose(pose)) {
        return;
    }

    SurvivePose effective_pose = *pose;  /**< 实际输出位姿（未加载帧文件时为世界系，加载后为桌面系）。 */
    if (handle->has_frame) {
        ApplyPoseToPose(&effective_pose, &handle->world_to_frame, pose);
        if (!valid_pose(&effective_pose)) {
            return;
        }
    }

    LinmathQuat normalized_rot = {0};  /**< 归一化后的 (qw, qx, qy, qz) 四元数。 */
    quatnormalize(normalized_rot, effective_pose.Rot);
    if (!isfinite(normalized_rot[0]) || !isfinite(normalized_rot[1]) ||
        !isfinite(normalized_rot[2]) || !isfinite(normalized_rot[3])) {
        return;
    }

    copy_bounded_str(handle->latest.serial, sizeof(handle->latest.serial), object->serial_number, sizeof(object->serial_number));
    copy_bounded_str(handle->latest.codename, sizeof(handle->latest.codename), object->codename, sizeof(object->codename));
    handle->latest.pos[0] = (double)effective_pose.Pos[0];
    handle->latest.pos[1] = (double)effective_pose.Pos[1];
    handle->latest.pos[2] = (double)effective_pose.Pos[2];
    handle->latest.quat_wxyz[0] = (double)normalized_rot[0];
    handle->latest.quat_wxyz[1] = (double)normalized_rot[1];
    handle->latest.quat_wxyz[2] = (double)normalized_rot[2];
    handle->latest.quat_wxyz[3] = (double)normalized_rot[3];
    handle->latest.device_time_s = (double)timecode / (double)object->timebase_hz;
    handle->latest.pose_monotonic_ns = monotonic_time_ns();
    handle->latest.pose_sequence += 1;
    handle->latest.connected = 1;
    handle->latest.pose_valid = 1;
}

/**
 * @brief libsurvive 断连回调：目标 Tracker 断开时立即置位无效状态。
 *
 * @param object 断开的设备对象。
 */
static void tracker_disconnected(SurviveObject *object) {
    survive_default_disconnect_process(object);
    HandumiSurviveHandle *handle = (HandumiSurviveHandle *)object->ctx->user_ptr;  /**< 会话状态指针。 */
    if (handle && matches_tracker(handle, object)) {
        handle->latest.connected = 0;
        handle->latest.pose_valid = 0;
    }
}

/**
 * @brief 在上下文锁保护下刷新目标 Tracker 的在线状态和电量字段。
 *
 * @param handle 会话句柄。
 */
static void refresh_object_status(HandumiSurviveHandle *handle) {
    SurviveContext *ctx = handle->ctx;  /**< 当前 libsurvive 上下文。 */
    bool found_online = false;          /**< 本轮是否在活跃对象列表中找到目标 Tracker。 */

    for (int i = 0; i < ctx->objs_ct; i++) {  /**< 对象列表索引。 */
        SurviveObject *object = ctx->objs[i];  /**< 当前检查的设备对象。 */
        if (!matches_tracker(handle, object)) {
            continue;
        }
        found_online = true;
        copy_bounded_str(handle->latest.serial, sizeof(handle->latest.serial), object->serial_number, sizeof(object->serial_number));
        copy_bounded_str(handle->latest.codename, sizeof(handle->latest.codename), object->codename, sizeof(object->codename));

        const int percent = survive_object_charge(object);       /**< 驱动报告的电量百分比。 */
        const bool charging = survive_object_charging(object);   /**< 驱动报告的充电状态。 */
        /* 驱动在收到首次电量包前会把 percent 和 charging 都保持为 0，此处跳过该占位态。 */
        if (percent >= 0 && percent <= 100 && !(percent == 0 && !charging)) {
            handle->latest.battery_valid = 1;
            handle->latest.battery_percent = percent;
            handle->latest.battery_charging = charging ? 1 : 0;
        }
        break;
    }

    if (!found_online) {
        handle->latest.connected = 0;
        handle->latest.pose_valid = 0;
    } else if (!handle->latest.connected) {
        handle->latest.connected = 1;
    }
}

HandumiSurviveHandle *handumi_survive_open(
    const char *serial,
    const char *configfile,
    int lock_scene,
    int verbosity,
    char *err_buf,
    size_t err_buf_size
) {
    return handumi_survive_open_with_frame(
        serial,
        configfile,
        NULL,
        lock_scene,
        verbosity,
        err_buf,
        err_buf_size
    );
}

HandumiSurviveHandle *handumi_survive_open_with_frame(
    const char *serial,
    const char *configfile,
    const char *frame_file,
    int lock_scene,
    int verbosity,
    char *err_buf,
    size_t err_buf_size
) {
    HandumiSurviveHandle *handle = (HandumiSurviveHandle *)calloc(1, sizeof(HandumiSurviveHandle));  /**< 新分配的会话状态对象。 */
    if (!handle) {
        set_error_text(err_buf, err_buf_size, "无法为 libsurvive 会话分配内存");
        return NULL;
    }

    if (pthread_mutex_init(&handle->diag_lock, NULL) != 0) {
        set_error_text(err_buf, err_buf_size, "无法初始化诊断互斥锁");
        free(handle);
        return NULL;
    }
    handle->diag_lock_initialized = 1;

    if (frame_file && frame_file[0]) {
        if (!load_frame_file_internal(frame_file, &handle->world_to_frame, NULL, err_buf, err_buf_size)) {
            pthread_mutex_destroy(&handle->diag_lock);
            free(handle);
            return NULL;
        }
        handle->has_frame = 1;
        lock_scene = 1;  /* 加载桌面坐标系后必须锁定场景，避免 globalscenesolver 漂移。 */
    }

    if (serial && serial[0]) {
        copy_bounded_str(handle->target_serial, sizeof(handle->target_serial), serial, sizeof(handle->target_serial) - 1);
    }

    char verbosity_str[32];  /**< 格式化后的日志级别参数字符串。 */
    snprintf(verbosity_str, sizeof(verbosity_str), "%d", verbosity);

    char *argv_buf[8];  /**< 传递给 survive_init_with_logger 的命令行参数表。 */
    int argc = 0;       /**< 实际填充的参数个数。 */
    argv_buf[argc++] = "handumi-survive";
    if (verbosity > 0) {
        argv_buf[argc++] = "--v";
        argv_buf[argc++] = verbosity_str;
    }
    if (configfile && configfile[0]) {
        argv_buf[argc++] = "--configfile";
        argv_buf[argc++] = (char *)configfile;
    }
    argv_buf[argc] = NULL;

    SurviveContext *ctx = survive_init_with_logger(argc, argv_buf, handle, log_message);  /**< 初始化后的 libsurvive 上下文。 */
    if (!ctx) {
        set_error_text(err_buf, err_buf_size, "survive_init_with_logger 初始化失败");
        pthread_mutex_destroy(&handle->diag_lock);
        free(handle);
        return NULL;
    }
    handle->ctx = ctx;

    if (ctx->log_target == stdout) {
        ctx->log_target = stderr;
    }
    survive_configb(ctx, "record-stdout", SC_SET | SC_OVERRIDE, false);
    if (lock_scene) {
        survive_configi(ctx, "globalscenesolver", SC_SET | SC_OVERRIDE, 0);
    }
    survive_install_pose_fn(ctx, capture_pose);
    survive_install_disconnect_fn(ctx, tracker_disconnected);

    int status = survive_startup(ctx);  /**< libsurvive 驱动启动状态码。 */
    if (status != SURVIVE_OK) {
        char msg[768];        /**< 拼接后的启动失败说明。 */
        char diag_copy[512];  /**< 在锁保护下复制出的诊断日志文本。 */
        int usb_err = 0;      /**< 在锁保护下读取的 USB 权限错误标志。 */
        pthread_mutex_lock(&handle->diag_lock);
        usb_err = handle->usb_access_error;
        copy_bounded_str(diag_copy, sizeof(diag_copy), handle->last_diag, sizeof(diag_copy) - 1);
        pthread_mutex_unlock(&handle->diag_lock);
        if (usb_err) {
            snprintf(
                msg,
                sizeof(msg),
                "libsurvive 启动失败（status=%d，USB 权限不足 LIBUSB_ERROR_ACCESS）。"
                "请关闭 SteamVR，执行 lsusb -d 28de:2101 后使用 sudo setfacl -m u:$(id -un):rw /dev/bus/usb/BUS/DEV "
                "或配置 udev 规则。详情：%s",
                status,
                diag_copy
            );
        } else if (diag_copy[0]) {
            snprintf(msg, sizeof(msg), "libsurvive 启动失败（status=%d）：%s", status, diag_copy);
        } else {
            snprintf(
                msg,
                sizeof(msg),
                "libsurvive 启动失败（status=%d）。请确认 Watchman USB 接收器已连接、权限正常且已关闭 SteamVR。",
                status
            );
        }
        set_error_text(err_buf, err_buf_size, msg);
        survive_close(ctx);
        pthread_mutex_destroy(&handle->diag_lock);
        free(handle);
        return NULL;
    }

    return handle;
}

int handumi_survive_step(
    HandumiSurviveHandle *handle,
    HandumiSurviveSample *out_sample,
    char *err_buf,
    size_t err_buf_size
) {
    if (!handle || !handle->ctx || !out_sample) {
        set_error_text(err_buf, err_buf_size, "无效的 handumi_survive_step 参数");
        return -1;
    }

    int status = survive_poll(handle->ctx);  /**< 单步轮询返回码。 */
    if (status != SURVIVE_OK) {
        char msg[768];        /**< 拼接后的轮询异常说明。 */
        char diag_copy[512];  /**< 在锁保护下复制出的诊断日志文本。 */
        int usb_err = 0;      /**< 在锁保护下读取的 USB 权限错误标志。 */
        pthread_mutex_lock(&handle->diag_lock);
        usb_err = handle->usb_access_error;
        copy_bounded_str(diag_copy, sizeof(diag_copy), handle->last_diag, sizeof(diag_copy) - 1);
        pthread_mutex_unlock(&handle->diag_lock);
        if (usb_err) {
            snprintf(
                msg,
                sizeof(msg),
                "libsurvive 轮询中断（status=%d，USB 权限不足 LIBUSB_ERROR_ACCESS）：%s",
                status,
                diag_copy
            );
        } else if (diag_copy[0]) {
            snprintf(msg, sizeof(msg), "libsurvive 轮询中断（status=%d）：%s", status, diag_copy);
        } else {
            snprintf(msg, sizeof(msg), "libsurvive 轮询中断（status=%d）", status);
        }
        set_error_text(err_buf, err_buf_size, msg);
        return status;
    }

    refresh_object_status(handle);
    *out_sample = handle->latest;
    return 0;
}

int handumi_survive_load_frame_file(
    const char *frame_file,
    double out_frame_to_world_pos[3],
    double out_frame_to_world_wxyz[4],
    double out_world_to_frame_pos[3],
    double out_world_to_frame_wxyz[4],
    char *err_buf,
    size_t err_buf_size
) {
    SurvivePose world_to_frame = {0};  /**< 求逆后的世界到桌面变换。 */
    SurvivePose frame_to_world = {0};  /**< 归一化后的桌面到世界变换。 */
    if (!load_frame_file_internal(frame_file, &world_to_frame, &frame_to_world, err_buf, err_buf_size)) {
        return -1;
    }
    export_survive_pose(&frame_to_world, out_frame_to_world_pos, out_frame_to_world_wxyz);
    export_survive_pose(&world_to_frame, out_world_to_frame_pos, out_world_to_frame_wxyz);
    return 0;
}

int handumi_survive_transform_pose(
    const double world_to_frame_pos[3],
    const double world_to_frame_wxyz[4],
    const double in_pos[3],
    const double in_wxyz[4],
    double out_pos[3],
    double out_wxyz[4],
    char *err_buf,
    size_t err_buf_size
) {
    if (!world_to_frame_pos || !world_to_frame_wxyz || !in_pos || !in_wxyz || !out_pos || !out_wxyz) {
        set_error_text(err_buf, err_buf_size, "无效的位姿变换空指针参数");
        return -1;
    }

    SurvivePose world_to_frame = {0};  /**< 世界到桌面变换矩阵对应的 SurvivePose。 */
    SurvivePose input_pose = {0};      /**< 原始世界坐标系下的输入位姿。 */
    fill_survive_pose(&world_to_frame, world_to_frame_pos, world_to_frame_wxyz);
    fill_survive_pose(&input_pose, in_pos, in_wxyz);
    if (!valid_pose(&world_to_frame) || !valid_pose(&input_pose)) {
        set_error_text(err_buf, err_buf_size, "输入位姿或变换包含非有限数值或零四元数");
        return -1;
    }

    quatnormalize(world_to_frame.Rot, world_to_frame.Rot);
    quatnormalize(input_pose.Rot, input_pose.Rot);

    SurvivePose transformed = {0};  /**< 变换到桌面坐标系后的位姿。 */
    ApplyPoseToPose(&transformed, &world_to_frame, &input_pose);
    if (!valid_pose(&transformed)) {
        set_error_text(err_buf, err_buf_size, "位姿变换产生非有限结果");
        return -1;
    }

    LinmathQuat normalized_rot = {0};  /**< 归一化后的桌面系输出四元数。 */
    quatnormalize(normalized_rot, transformed.Rot);
    transformed.Rot[0] = normalized_rot[0];
    transformed.Rot[1] = normalized_rot[1];
    transformed.Rot[2] = normalized_rot[2];
    transformed.Rot[3] = normalized_rot[3];
    export_survive_pose(&transformed, out_pos, out_wxyz);
    return 0;
}

void handumi_survive_close(HandumiSurviveHandle *handle) {
    if (!handle) {
        return;
    }
    if (handle->ctx) {
        survive_close(handle->ctx);
        handle->ctx = NULL;
    }
    if (handle->diag_lock_initialized) {
        pthread_mutex_destroy(&handle->diag_lock);
        handle->diag_lock_initialized = 0;
    }
    free(handle->light);
    free(handle);
}
