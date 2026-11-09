"""覆盖抓取放置动作检测的事件顺序、高度和异常分类。"""

import json
import sys
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

from handumi.dataset.pick_place import PickPlaceConfig, detect_pick_place


@pytest.fixture
def trajectory():
    """构造低位抓取、夹持搬运、低位释放和抬起的逐帧轨迹。"""
    tcp = np.zeros((45, 7))
    tcp[:, 2] = 0.05
    tcp[:, 6] = 1
    tcp[15:25, 2] = 0.13
    tcp[15:25, 0] = np.linspace(0, 0.2, 10)
    tcp[25:, 0] = 0.2
    tcp[35:, 2] = 0.11
    opening = np.full(45, 0.95)
    opening[10:30] = 0.62
    return tcp, opening


def _detect(tcp, opening):
    """按默认阈值检查 30 FPS 的测试轨迹。"""
    return detect_pick_place(tcp, opening, fps=30, config=PickPlaceConfig())


def test_pick_place_accepts_nonzero_closed_aperture_and_short_noise(trajectory):
    """短促开度抖动保留夹持状态，事件帧回溯到连续区间的起点。"""
    tcp, opening = trajectory
    opening[18:22] = 0.95
    report = _detect(tcp, opening)
    assert report["status"] == "accepted"
    assert [event["frame_index"] for event in report["events"]] == [0, 10, 30]
    assert report["metrics"]["xy_distance_m"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("same_xy", "insufficient_xy_displacement"),
        ("high_release", "insufficient_carry_height"),
        ("no_departure", "insufficient_departure_height"),
        ("height_spike", "insufficient_carry_height"),
        ("no_release", "incomplete_cycle"),
        ("constant_aperture", "insufficient_aperture_change"),
    ],
)
def test_rejects_incomplete_or_invalid_motion(trajectory, fault, reason):
    """不同阶段失败时报告对应原因。"""
    tcp, opening = trajectory
    if fault == "same_xy":
        tcp[:, 0] = 0
    elif fault == "high_release":
        tcp[25:35, 2] = 0.13
    elif fault == "no_departure":
        tcp[35:, 2] = 0.05
    elif fault == "height_spike":
        tcp[16:25, 2] = 0.05
    elif fault == "no_release":
        opening[30:] = 0.62
    elif fault == "constant_aperture":
        opening[:] = 0.62
    report = _detect(tcp, opening)
    assert report["status"] == "rejected"
    assert reason in report["reasons"]


def test_multiple_closures_require_review(trajectory):
    """完整动作后的再次稳定闭合也需要人工复核。"""
    tcp, opening = trajectory
    opening[40:] = 0.62
    report = _detect(tcp, opening)
    assert report["status"] == "needs_review"
    assert report["reasons"] == ["multiple_closures"]
    assert [event["frame_index"] for event in report["events"]] == [0, 10, 30, 40]


@pytest.mark.parametrize("disable_review", [False, True])
def test_cli_reviews_only_flagged_episodes_after_writing_report(
    tmp_path, monkeypatch, disable_review
):
    """异常回合在报告落盘后交给 Viewer，严格模式保留退出码。"""
    from handumi.scripts import _pick_place_review, validate_pick_place

    episodes = [
        {"episode_index": 0, "status": "accepted"},
        {"episode_index": 1, "status": "rejected"},
        {"episode_index": 2, "status": "needs_review"},
    ]
    report = {"fps": 30, "episodes": episodes, "summary": {"accepted": 1, "total": 3}}
    output = tmp_path / "meta" / "handumi_pick_place.json"
    reviewed = []

    def open_review(root, fps, findings, *, tcp_key):
        """捕获交给查看器的回合，并检查报告已经落盘。"""
        assert json.loads(output.read_text()) == report
        assert root == tmp_path
        assert fps == 30
        assert tcp_key == validate_pick_place.TCP
        reviewed.extend(findings)

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: False))
    monkeypatch.setattr(validate_pick_place, "_validate", lambda *_: report)
    monkeypatch.setattr(_pick_place_review, "open_review", open_review)
    argv = ["handumi validate-pick-place", str(tmp_path), "--strict"]
    if disable_review:
        argv.append("--no-rerun")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        validate_pick_place.main()
    assert exc.value.code == 2
    assert reviewed == ([] if disable_review else episodes[1:])


@pytest.mark.parametrize("destination", ["metadata", "symlink", "default_symlink", "hardlink"])
def test_cli_report_preserves_dataset_metadata(tmp_path, monkeypatch, destination):
    """拒绝元数据路径和指向元数据的符号链接，写入外部硬链接时保留源文件。"""
    from handumi.scripts import validate_pick_place

    root = tmp_path / "dataset"
    info = root / "meta" / "info.json"
    info.parent.mkdir(parents=True)
    info.write_text('{"fps": 30}', encoding="utf-8")
    report = {"summary": {"accepted": 1, "total": 1}}
    validate = Mock(return_value=report)
    monkeypatch.setattr(validate_pick_place, "_validate", validate)
    argv = ["handumi validate-pick-place", str(root), "--no-rerun"]
    output = tmp_path / "report.json"
    if destination == "metadata":
        output = info
    elif destination == "default_symlink":
        output = info.parent / "handumi_pick_place.json"
        output.symlink_to(info)
    elif destination == "symlink":
        output.symlink_to(info)
    else:
        output.hardlink_to(info)
    if destination != "default_symlink":
        argv.extend(["--report", str(output)])
    monkeypatch.setattr(sys, "argv", argv)

    if destination == "hardlink":
        validate_pick_place.main()
        assert json.loads(output.read_text(encoding="utf-8")) == report
    else:
        with pytest.raises(SystemExit, match="数据集内仅允许写入"):
            validate_pick_place.main()
        validate.assert_not_called()
    assert json.loads(info.read_text(encoding="utf-8")) == {"fps": 30}


def test_cli_refuses_review_when_dataset_changes_during_detection(tmp_path, monkeypatch):
    """检测期间的数据变化使旧编号失效，禁止打开审核并应用删除。"""
    from handumi.scripts import _pick_place_review, validate_pick_place

    info = tmp_path / "meta" / "info.json"
    info.parent.mkdir()
    info.write_text('{"total_episodes": 2}', encoding="utf-8")

    def validate(*_):
        """模拟另一进程在生成报告前发布了重编号的数据。"""
        info.write_text('{"total_episodes": 1}', encoding="utf-8")
        return {
            "episodes": [{"episode_index": 0, "status": "rejected"}],
            "summary": {"accepted": 0, "total": 2},
        }

    viewer = Mock()
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr(sys, "argv", ["handumi validate-pick-place", str(tmp_path)])
    monkeypatch.setattr(validate_pick_place, "_validate", validate)
    monkeypatch.setattr(_pick_place_review, "open_review", viewer)

    with pytest.raises(SystemExit, match="检测期间源数据发生变化"):
        validate_pick_place.main()
    viewer.assert_not_called()


@pytest.mark.parametrize("removed", [[], [1], [1, 2]])
def test_cli_strict_counts_flagged_episodes_remaining_after_review(
    tmp_path, monkeypatch, removed
):
    """严格模式检查人工审核后仍留在数据集里的异常回合。"""
    from handumi.dataset.analysis import dataset_payload_manifest
    from handumi.scripts import (
        _pick_place_curation,
        _pick_place_review,
        validate_pick_place,
    )

    report = {
        "fps": 30,
        "episodes": [
            {"episode_index": 0, "status": "accepted"},
            {"episode_index": 1, "status": "rejected"},
            {"episode_index": 2, "status": "needs_review"},
        ],
        "summary": {"accepted": 1, "total": 3},
    }
    source_manifest = dataset_payload_manifest(tmp_path)
    curate = Mock(return_value=tmp_path / "backup")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr(sys, "argv", ["handumi validate-pick-place", str(tmp_path), "--strict"])
    monkeypatch.setattr(validate_pick_place, "_validate", Mock(return_value=report))
    monkeypatch.setattr(_pick_place_review, "open_review", Mock(return_value=removed))
    monkeypatch.setattr(_pick_place_curation, "remove_reviewed_episodes", curate)

    if len(removed) < 2:
        with pytest.raises(SystemExit) as exc:
            validate_pick_place.main()
        assert exc.value.code == 2
    else:
        validate_pick_place.main()
    if removed:
        curate.assert_called_once_with(tmp_path, report, removed, source_manifest)
    else:
        curate.assert_not_called()
    output = tmp_path / "meta" / "handumi_pick_place.json"
    review = json.loads(output.read_text(encoding="utf-8"))["manual_review"]
    assert review["confirmed_keep_source_episode_indices"] == [
        index for index in (1, 2) if index not in removed
    ]


@pytest.mark.parametrize(
    ("keys", "expected"),
    [("n\x7f\r", [40]), ("\x08q", None), ("\r", []), ("\x7f\x08\r", [5, 40])],
)
def test_terminal_review_commits_only_explicit_backspaces(keys, expected):
    """逐段审核保留当前编号，回车才提交，取消丢弃暂存选择。"""
    from handumi.scripts._pick_place_review import _confirm_episodes

    viewer = Mock()
    viewer.poll.return_value = None
    read_key = iter(keys).__next__
    findings = [{"episode_index": 5}, {"episode_index": 40}]
    assert _confirm_episodes(
        ["5.rrd", "40.rrd"], findings, read_key, lambda _: nullcontext(viewer)
    ) == expected
