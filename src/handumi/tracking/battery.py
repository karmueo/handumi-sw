"""Vive Tracker 电池状态模型、低电量节流监测与终端/面板格式化工具。"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

DEFAULT_LOW_BATTERY_PERCENT = 15
DEFAULT_BATTERY_ALERT_INTERVAL_S = 30.0


@dataclass(frozen=True)
class TrackerBatteryStatus:
    """描述单台 Tracker 最近一次上报的电池状态。

    Attributes:
        percent: 剩余电量百分比（0..100）；尚未收到有效上报时为 None。
        charging: 是否正在充电；未知时为 None。
        updated_at_ns: 最近一次收到有效电量上报的主机单调时钟（纳秒）。
        serial: 对应的 Tracker 序列号。
    """

    percent: int | None = None
    charging: bool | None = None
    updated_at_ns: int = 0
    serial: str = ""

    @property
    def known(self) -> bool:
        """返回是否已收到有效的电量百分比。"""
        return self.percent is not None


def parse_low_battery_percent(value: object) -> int:
    """校验低电量报警阈值为 0..100 的整数；0 表示关闭报警。"""
    if isinstance(value, bool):
        raise TypeError("低电量阈值必须为 0 到 100 之间的整数（0 表示关闭）")
    try:
        percent = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("低电量阈值必须为 0 到 100 之间的整数（0 表示关闭）") from exc
    if not 0 <= percent <= 100:
        raise ValueError("低电量阈值必须为 0 到 100 之间的整数（0 表示关闭）")
    return percent


def is_low_battery(
    battery: TrackerBatteryStatus | None,
    threshold_percent: int = DEFAULT_LOW_BATTERY_PERCENT,
) -> bool:
    """判断当前是否处于需要告警的低电量状态（非充电且电量严格低于阈值）。"""
    if threshold_percent <= 0 or battery is None or battery.percent is None:
        return False
    if battery.charging is True:
        return False
    return battery.percent < threshold_percent


def format_battery_short(battery: TrackerBatteryStatus | None) -> str:
    """生成用于诊断输出的单行简短电量文本。"""
    if battery is None or battery.percent is None:
        return "unknown"
    if battery.charging is True:
        return f"{battery.percent}%(charging)"
    return f"{battery.percent}%"


def format_battery_status_markdown(
    battery: TrackerBatteryStatus | None,
    *,
    low_threshold_percent: int = DEFAULT_LOW_BATTERY_PERCENT,
) -> str:
    """生成用于在 Rerun 采集状态面板展示的中文电量状态。"""
    if battery is None or battery.percent is None:
        return "未知（等待上报）"
    if battery.charging is True:
        return f"{battery.percent}%（充电中）"
    if is_low_battery(battery, low_threshold_percent):
        return (
            f"⚠️ {battery.percent}%（低电量报警：< {low_threshold_percent}%，"
            "请及时充电或更换 Tracker）"
        )
    return f"{battery.percent}%"


def format_terminal_alert(
    message: str,
    *,
    is_tty: bool | None = None,
    bell: bool = True,
) -> str:
    """在交互终端中为低电量警告添加高亮与响铃，非 TTY 保持纯文本。"""
    interactive = sys.stdout.isatty() if is_tty is None else bool(is_tty)
    if not interactive:
        return message
    prefix = "\a" if bell else ""
    return f"{prefix}\033[1;31m{message}\033[0m"


class TrackerBatteryMonitor:
    """对 Tracker 低电量状态进行节流监测，避免采集循环刷屏。"""

    def __init__(
        self,
        *,
        low_threshold_percent: int = DEFAULT_LOW_BATTERY_PERCENT,
        repeat_interval_s: float = DEFAULT_BATTERY_ALERT_INTERVAL_S,
    ) -> None:
        """初始化低电量阈值与重复提醒间隔。"""
        self.low_threshold_percent = parse_low_battery_percent(low_threshold_percent)
        if repeat_interval_s < 0:
            raise ValueError("重复提醒间隔必须为非负数")
        self.repeat_interval_s = float(repeat_interval_s)
        self._last_alert_s: float | None = None
        self._last_alert_percent: int | None = None

    def evaluate(
        self,
        battery: TrackerBatteryStatus | None,
        *,
        now_s: float | None = None,
    ) -> str | None:
        """评估当前电量；仅在首次低电、电量继续下降或超过节流间隔时返回警告文案。"""
        if not is_low_battery(battery, self.low_threshold_percent):
            self._last_alert_s = None
            self._last_alert_percent = None
            return None

        assert battery is not None and battery.percent is not None
        now = time.monotonic() if now_s is None else float(now_s)
        should_alert = (
            self._last_alert_s is None
            or self._last_alert_percent is None
            or battery.percent < self._last_alert_percent
            or (now - self._last_alert_s) >= self.repeat_interval_s
        )
        if not should_alert:
            return None

        self._last_alert_s = now
        self._last_alert_percent = battery.percent
        serial_suffix = f"（{battery.serial}）" if battery.serial else ""
        return (
            f"低电量报警：Vive Tracker{serial_suffix} 剩余电量 {battery.percent}% "
            f"（低于阈值 {self.low_threshold_percent}%），请及时充电或更换 Tracker！"
        )


__all__ = [
    "DEFAULT_BATTERY_ALERT_INTERVAL_S",
    "DEFAULT_LOW_BATTERY_PERCENT",
    "TrackerBatteryMonitor",
    "TrackerBatteryStatus",
    "format_battery_short",
    "format_battery_status_markdown",
    "format_terminal_alert",
    "is_low_battery",
    "parse_low_battery_percent",
]
