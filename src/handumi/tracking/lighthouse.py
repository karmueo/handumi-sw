"""定义原生 Lighthouse 光扫窗口，并按基站整理 MCAP 诊断数据。"""

from __future__ import annotations

import ctypes as ct
import math


class LightEvent(ct.Structure):
    """与 HandumiLightEvent 对齐，保留原始设备计数和解码前后的数据。"""

    _fields_ = [
        ("monotonic_ns", ct.c_int64),
        ("angle", ct.c_double),
        ("predicted", ct.c_double),
        ("ticks", ct.c_uint32),
        ("pose_delta", ct.c_int32),
        ("sensor", ct.c_int32),
        ("plane", ct.c_int32),
        ("code", ct.c_int32),
        ("sweep_ticks", ct.c_int32),
        ("length", ct.c_uint32),
        ("generation", ct.c_uint8),
        ("channel", ct.c_uint8),
        ("sync_gen", ct.c_uint8),
        ("raw", ct.c_uint8),
    ]

    def as_dict(self, epoch_offset_ns: int) -> dict:
        """将主机时间转为 Unix 纳秒，保留回绕的硬件计数，角度和有符号残差用弧度。"""
        row = {
            "stamp_ns": self.monotonic_ns + epoch_offset_ns,
            "ticks": self.ticks,
            "sensor": self.sensor,
            "generation": self.generation,
            "raw": bool(self.raw),
        }
        if self.raw:
            if self.generation == 1:
                row.update(
                    acode=self.code,
                    sweep_ticks=self.sweep_ticks,
                    length_ticks=self.length,
                )
            elif self.sensor < 0:
                row.update(ootx=bool(self.code), gen=bool(self.sync_gen))
            else:
                row["half_clock"] = bool(self.code)
        if self.sensor >= 0:
            angle = self.angle if math.isfinite(self.angle) else None
            prediction = self.predicted if math.isfinite(self.predicted) else None
            residual = None
            if angle is not None and prediction is not None:
                residual = math.remainder(angle - prediction, math.tau)
            row.update(
                plane=self.plane if self.plane >= 0 else None,
                angle_rad=angle,
                predicted_rad=prediction,
                residual_rad=residual,
                pose_delta_ticks=None
                if self.pose_delta == -(1 << 31)
                else self.pose_delta,
            )
        return row


class Station(ct.Structure):
    """与 HandumiStation 对齐，位姿为 Tracker 输出参考系下的米和 xyzw 四元数。"""

    _fields_ = [
        ("pose", ct.c_double * 7),
        ("id", ct.c_uint32),
        ("channel", ct.c_int32),
        ("positioned", ct.c_int32),
        ("ootx", ct.c_int32),
        ("disabled", ct.c_int32),
    ]


class LightBatch(ct.Structure):
    """一个轮询窗口，按运行时通道将光扫关联到实际基站及其窗口末尾位姿。"""

    _fields_ = [
        ("start_ns", ct.c_int64),
        ("end_ns", ct.c_int64),
        ("count", ct.c_uint32),
        ("dropped", ct.c_uint32),
        ("timebase_hz", ct.c_int32),
        ("sensor_count", ct.c_int32),
        ("stations", Station * 16),
        ("events", LightEvent * 4096),
    ]

    def _station_record(self, channel: int, index: int | None = None) -> dict:
        """初始化通道记录，首次同步前尚未分配基站索引时将未知字段保留为 None。"""
        if index is None:
            station_id = pose = ootx_set = disabled = None
        else:
            base = self.stations[index]
            station_id = base.id
            pose = list(base.pose) if base.positioned else None
            ootx_set = bool(base.ootx)
            disabled = bool(base.disabled)
        return {
            "index": index,
            "channel": channel,
            "id": station_id,
            "pose": pose,
            "ootx_set": ootx_set,
            "disabled": disabled,
            "sweeps": [],
            "syncs": [],
        }

    def diagnostics(
        self,
        start_ns: int,
        end_ns: int,
        epoch_offset_ns: int,
        frame_id: str,
    ) -> dict | None:
        """按录制单调时间裁剪事件，返回各站独立的可见性及有效角残差统计。"""
        begin, end = max(start_ns, self.start_ns), min(end_ns, self.end_ns)
        if end <= begin:
            return None
        stations = {
            base.channel: self._station_record(base.channel, index)
            for index, base in enumerate(self.stations)
            if base.channel >= 0
        }
        for i in range(self.count):
            event = self.events[i]
            if not begin <= event.monotonic_ns <= end:
                continue
            if event.channel not in stations:
                stations[event.channel] = self._station_record(event.channel)
            key = "syncs" if event.sensor < 0 else "sweeps"
            stations[event.channel][key].append(event.as_dict(epoch_offset_ns))

        for station in stations.values():
            sweeps = station["sweeps"]
            visible = sorted({row["sensor"] for row in sweeps if row["raw"]})
            errors = [
                row["residual_rad"] for row in sweeps if row["residual_rad"] is not None
            ]
            station.update(
                visible_sensors=visible,
                visible_count=len(visible),
                residual_count=len(errors),
                residual_rms_rad=math.sqrt(sum(x * x for x in errors) / len(errors))
                if errors
                else None,
            )
        return {
            "version": 1,
            "frame_id": frame_id,
            "start_ns": begin + epoch_offset_ns,
            "end_ns": end + epoch_offset_ns,
            "snapshot_ns": self.end_ns + epoch_offset_ns,
            "timebase_hz": self.timebase_hz,
            "sensor_count": self.sensor_count,
            "dropped_events": self.dropped,
            "stations": list(stations.values()),
        }
