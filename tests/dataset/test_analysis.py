from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from handumi.dataset.analysis import (
    analyze_dataset,
    load_analysis_report,
    render_analysis_markdown,
    write_analysis_markdown,
    write_analysis_report,
)


def _create_dataset(root: Path, lengths: list[int], *, fps: int = 1) -> None:
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (2,),
            "names": ["position", "gripper"],
        },
        "action": {
            "dtype": "float32",
            "shape": (2,),
            "names": ["position", "gripper"],
        },
    }
    dataset = LeRobotDataset.create(
        "local/source",
        fps=fps,
        features=features,
        root=root,
        use_videos=False,
    )
    for episode_index, length in enumerate(lengths):
        for frame_index in range(length):
            value = np.array([episode_index, frame_index], dtype=np.float32)
            dataset.add_frame(
                {
                    "observation.state": value,
                    "action": value,
                    "task": "test task",
                }
            )
        dataset.save_episode()
    dataset.finalize()


def test_analysis_detects_outliers_without_automatic_removal(tmp_path: Path) -> None:
    """时长异常只标记待复核，Markdown 使用中文状态。"""
    root = tmp_path / "source"
    _create_dataset(root, [2, 5, 6, 20])

    report = analyze_dataset(root, repo_id="local/source")

    assert report["candidates_for_review"] == [3]
    assert report["method"]["automatic_removal"] is False
    assert report["episodes"][0]["status"] == "accepted"
    assert report["episodes"][3]["status"] == "outlier"
    assert sum(item["count"] for item in report["summary"]["histogram"]) == 4
    assert report["summary"]["duration_seconds"]["mean"] == pytest.approx(8.25)
    assert report["summary"]["task_distribution_episodes"] == {"test task": 4}
    assert report["summary"]["state_action_alignment"]["exact_equal_fraction"] == 1.0
    assert "| 3 | 20.00 | 待复核 |" in render_analysis_markdown(report)
    assert "| 最短 | 0 | 2.00 | 通过 |" in render_analysis_markdown(report)


def test_analysis_merges_quality_rejections_and_round_trips_report(
    tmp_path: Path,
) -> None:
    root = tmp_path / "source"
    _create_dataset(root, [5, 5, 5])
    quality_path = root / "meta" / "handumi_quality.json"
    quality_path.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "episode_index": 1,
                        "status": "rejected",
                        "findings": [
                            {
                                "code": "tracking_quality_fraction",
                                "severity": "reject",
                                "message": "tracking failed",
                                "metrics": {"fraction": 0.2},
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = analyze_dataset(root)
    report_path = write_analysis_report(root / "meta" / "analysis.json", report)

    assert report["candidates_for_review"] == [1]
    finding = report["episodes"][1]["findings"][0]
    # The producer is named so a merged review says which dimension objected.
    assert finding["source"] == "quality"
    assert load_analysis_report(report_path) == report


def test_analysis_markdown_is_chinese_and_preserves_report(tmp_path: Path) -> None:
    """中文报告保留问题代码、数值和命令，且不修改机器可读数据。"""
    root = tmp_path / "source"
    _create_dataset(root, [5, 5, 5])
    report = analyze_dataset(root)
    markdown = render_analysis_markdown(report)
    assert "# HandUMI 数据集分析报告" in markdown
    assert "| 起始（秒） | 结束（秒） | 回合数 |" in markdown
    assert "| 最长 | 0 | 5.00 | 通过 |" in markdown
    assert "未发现问题" in markdown
    assert "本报告不会自动删除回合" in markdown
    assert "handumi dataset curate --exclude" in markdown

    report["episodes"][1].update(
        status="rejected",
        findings=[{"code": "tracking_quality_fraction"}],
    )
    report["episodes"][2].update(
        status="outlier",
        findings=[{"code": "reversed_demonstration"}, {"code": "custom_check"}],
    )
    report["summary"].update(accepted=1, outliers_for_review=1, quality_rejected=1)
    report["candidates_for_review"] = [1, 2]
    original = json.dumps(report, sort_keys=True)
    markdown = render_analysis_markdown(report)
    assert "| 1 | 5.00 | 拒绝 | 追踪异常占比超限（tracking_quality_fraction） |" in markdown
    assert "| 2 | 5.00 | 待复核 | 示教方向反转（reversed_demonstration）；未知问题（custom_check） |" in markdown
    assert "- 通过： **1**" in markdown
    assert "- 自动标记的待复核回合： `[1, 2]`" in markdown
    output = write_analysis_markdown(tmp_path / "reports" / "analysis.md", report)
    assert output.read_bytes() == markdown.encode("utf-8")
    assert json.dumps(report, sort_keys=True) == original
