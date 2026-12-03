"""验证公开单臂命令的固定桌面重定向和关节回放兼容性。"""

import argparse

import pytest

from handumi.scripts.cli import main


@pytest.mark.parametrize("command", [("convert",), ("replay",)])
def test_public_commands_reject_removed_placement_options(command, capsys):
    """普通帮助、补全来源和实际参数解析都不再接受摆放开关。"""
    with pytest.raises(SystemExit) as help_exit:
        main([*command, "--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    if command in (("convert",), ("replay",)):
        main([*command, "--help-advanced"])
        help_text += capsys.readouterr().out
    for flag, value in (
        ("--deployment-profile", "local"),
        ("--retarget-mode", "absolute-tcp"),
        ("--base-placement", "fixed"),
        ("--deployment-calibration", "table.yaml"),
    ):
        assert flag not in help_text
        with pytest.raises(SystemExit) as error:
            main([*command, "unused", "--robot", "rm75b", flag, value])
        assert error.value.code == 2
        assert flag in capsys.readouterr().err


@pytest.mark.parametrize("command", [("convert",), ("replay",)])
@pytest.mark.parametrize("workspace", ["tracking", "table"])
def test_missing_table_calibration_fails_before_episodes(command, workspace, tmp_path, capsys):
    """缺少录制或部署桌面标定时，在求解和写报告前报错。"""
    import json

    from handumi.dataset.raw import HANDUMI_CAPTURE_SCHEMA, HANDUMI_STATE_SEMANTICS, HANDUMI_TRACKING_SCHEMA

    root = tmp_path / "recording"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({
        "fps": 30, "total_episodes": 1,
        "handumi": {
            "capture_schema": HANDUMI_CAPTURE_SCHEMA,
            "state_semantics": HANDUMI_STATE_SEMANTICS,
            "tracking_schema": HANDUMI_TRACKING_SCHEMA,
            "tracking_workspace": workspace,
        },
    }))
    with pytest.raises(SystemExit) as error:
        main([*command, str(root), "--robot", "rm75b", "--rig-config", str(tmp_path / "rig.yaml")])
    if workspace == "tracking":
        assert error.value.code == 2
        assert "calibrated table workspace" in capsys.readouterr().err
    else:
        assert "No lab-local table calibration" in str(error.value)
    assert list((root / "meta").iterdir()) == [root / "meta/info.json"]


@pytest.mark.parametrize("metadata,expected", [
    ({}, "absolute"),
    ({"start_reference": "absolute"}, "absolute"),
    ({"start_reference": "episode-relative"}, "episode-relative"),
])
def test_joint_verification_uses_recorded_start_reference(tmp_path, monkeypatch, metadata, expected):
    """验证按保存的起点策略重算，并支持缺少该字段的旧数据。"""
    from handumi.scripts.replay import replay_in_sim, replay_in_sim_joints

    def solve(args):
        """记录交给历史共享求解器的起点。"""
        return args.start_reference

    monkeypatch.setattr(replay_in_sim, "solve_episode", solve)
    options = argparse.Namespace(robot="rm75b", revision="main", rig_config=tmp_path / "rig.yaml")
    assert replay_in_sim_joints._solve_source_episode(options, metadata, tmp_path, 0) == expected
