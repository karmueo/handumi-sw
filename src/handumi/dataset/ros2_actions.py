"""定义 ROS2 离线转换和 ACT 混合共用的动作来源及转换标签语义。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pyarrow as pa

LEGACY_COMMAND_SEMANTICS = "same_sample_published_command"
COMMAND_SEMANTICS = "published_or_null_during_return"
ACTION_SOURCES = ("command", "future_state")


def convert_action_metadata(action_source: str) -> dict[str, str]:
    """校验动作来源，描述 ROS2 单独转换后七轴与夹爪的下一拍标签。"""
    if action_source not in ACTION_SOURCES:
        raise ValueError(f"--action-source 必须为 {' 或 '.join(ACTION_SOURCES)}")
    return {
        "action_source": action_source,
        "arm_action": "command[t+1]" if action_source == "command" else "feedback[t+1]",
        "gripper_action": "feedback[t+1]",
    }


def training_sample_count(table: pa.Table, action_source: str) -> int:
    """校验回位段为连续空指令后缀，返回含末帧标签的可用采样数。旧录制只有已发指令。"""
    missing = table["command"].is_null().to_pylist()
    if "command_source" not in table.column_names:
        if any(missing):
            raise ValueError("未标记来源的原始指令不能为空")
        return table.num_rows
    sources = table["command_source"].to_pylist()
    published = 0
    for index, (source, empty) in enumerate(zip(sources, missing, strict=True)):
        if source == "published" and not empty and index == published:
            published += 1
        elif source != "return" or not empty:
            raise ValueError(f"第 {index} 帧 command_source 与指令或回位顺序不符")
    return published if action_source == "command" else table.num_rows
