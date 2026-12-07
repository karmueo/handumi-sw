"""保存关节转换结果，并按源回合编号汇总失败原因。"""

from __future__ import annotations

import json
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


def print_report(report: dict[str, Any], path: Path) -> None:
    """在终端显示统计、每个失败源回合的详细原因及报告路径。"""
    summary = report["summary"]
    print(f"\n转换报告：处理 {summary['total']}，成功 {summary['succeeded']}，失败 {summary['failed']}")
    stages = {"load": "读取", "quality": "录制质量", "conversion": "IK 转换"}
    for item in report["episodes"]:
        if item["status"] != "failed":
            continue
        print(f"  episode {item['source_episode_index']} [{stages[item['stage']]}]: {item['reason']}")
        for finding in item.get("quality", {}).get("findings", []):
            if finding["severity"] == "reject":
                print(f"    {finding['code']}: {finding['message']} {finding['metrics']}")
    print(f"报告：{path}")
