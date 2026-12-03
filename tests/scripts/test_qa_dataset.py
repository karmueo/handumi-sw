"""验证 QA 的录制检查及汇总顺序。"""

from __future__ import annotations

import pytest

from handumi.dataset.analysis import discover_quality_reports
from handumi.scripts import cli
from handumi.scripts.qa_dataset import build_parser, review_steps


def _args(argv: list[str]):
    return build_parser().parse_args(argv)


def test_validation_can_reuse_an_existing_report() -> None:
    """指定复用质量报告时跳过录制验证。"""
    args = _args(["ds", "--skip-validate"])
    assert "recording quality" not in [name for name, _ in review_steps(args, "ds")]


def test_direction_can_be_left_out() -> None:
    """工作台画面或回合不足时可以跳过示教方向检查。"""
    args = _args(["ds", "--skip-direction"])
    assert "demonstration direction" not in [
        name for name, _ in review_steps(args, "ds")
    ]


def test_qa_runs_recording_reviews_before_analysis() -> None:
    """质量检查和方向检查按顺序生成汇总报告。"""
    args = _args(["ds", "--jobs", "3"])
    assert review_steps(args, "ds") == [
        ("recording quality", ["validate", "ds", "--jobs", "3"]),
        ("demonstration direction", ["dataset", "direction", "ds"]),
        ("merged analysis", ["dataset", "analyze", "ds"]),
    ]


def test_qa_detects_only_recording_reports(tmp_path) -> None:
    """旧的机器人筛选报告不会自动进入 QA 汇总。"""
    meta = tmp_path / "meta"
    meta.mkdir()
    reports = [meta / "handumi_quality.json", meta / "handumi_direction.json"]
    for path in (*reports, meta / "handumi_screening_rm75b.json"):
        path.touch()
    assert discover_quality_reports(tmp_path) == reports


def test_dataset_screen_command_is_removed() -> None:
    """已移除的子命令通过 CLI 的未知命令路径报错。"""
    with pytest.raises(SystemExit, match="Unknown HandUMI command 'dataset screen'"):
        cli.main(["dataset", "screen", "--help"])
