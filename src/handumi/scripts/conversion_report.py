"""保存关节转换结果，并按源回合编号汇总失败原因。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def write_report(
    root: Path, *, source: str, robot: str, output: Path,
    episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """向输出目录写入 UTF-8 JSON 报告，输出位置使用最终发布路径。"""
    succeeded = sum(item["status"] == "success" for item in episodes)
    report = {
        "schema_version": 1, "source": source, "robot": robot,
        "output": str(output),
        "summary": {"total": len(episodes), "succeeded": succeeded,
                    "failed": len(episodes) - succeeded},
        "episodes": episodes,
    }
    path = root / "meta" / "conversion_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _failure_summary(reason: str) -> str:
    """汇总严格 IK 验收记录的超差源帧，保留其他失败的完整诊断。"""
    marker = "; frames (position/rotation): "
    prefix, separator, details = reason.partition(marker)
    if not separator or not prefix.startswith("IK fidelity threshold exceeded"):
        return reason
    frames = []
    for entry in details.split(", "):
        match = re.fullmatch(r"(\d+): (\d+\.\d+)mm/(\d+\.\d+)deg", entry)
        if match is None:
            return reason
        frame, position, rotation = match.groups()
        frames.append((int(frame), float(position), float(rotation)))
    pos = max(frames, key=lambda item: item[1])
    rot = max(frames, key=lambda item: item[2])
    return (
        f"TCP 超差 {len(frames)} 帧，超差帧中最大位置误差 {pos[1]:.2f} mm（帧 {pos[0]}），"
        f"最大朝向误差 {rot[2]:.2f}°（帧 {rot[0]}）"
    )


def print_report(report: dict[str, Any], path: Path) -> None:
    """在终端显示统计、每个失败源回合的详细原因及报告路径。"""
    summary = report["summary"]
    print(f"\n转换报告（完成总结）：共 {summary['total']} 个回合，成功 {summary['succeeded']} 个，失败 {summary['failed']} 个")
    stages = {"load": "读取", "quality": "录制质量", "conversion": "IK 转换"}
    for item in report["episodes"]:
        if item["status"] != "failed":
            continue
        print(f"  源回合 {item['source_episode_index']} [{stages[item['stage']]}]：{_failure_summary(item['reason'])}")
        for finding in item.get("quality", {}).get("findings", []):
            if finding["severity"] == "reject":
                print(f"    {finding['code']}: {finding['message']} {finding['metrics']}")
    print(f"报告：{path}")
