"""验证实机基座标定的候选、独立验收及原子发布流程。"""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from handumi.calibration.deployment import resolve_deployment_calibration
from handumi.scripts import calibrate_robot_table as workflow


@pytest.fixture
def run(tmp_path, monkeypatch):
    """以固定几何结果驱动真实会话、配置和发布读写。"""
    session = tmp_path / "session"
    session.mkdir()
    rig = tmp_path / "rig.yaml"
    rig.write_text("deployment: {lab: test-lab}")
    config = {
        "tags": {i: {"size_m": 0.055} for i in range(4)},
        "tag_family": "tag36h11",
        "anchor_tag_id": 0,
    }
    for key in workflow.INPUT_PATHS:
        (session / key).write_text("fixture")
        config[key] = key
    (session / "config.yaml").write_text(yaml.safe_dump(config))
    matrix = np.eye(4)
    matrix[:3, 3] = [0.2, 0.1, 0.37]
    monkeypatch.setattr(workflow, "load_inputs", lambda *_, **__: ([], [], {}, {}, {}))
    monkeypatch.setattr(
        workflow,
        "solve_geometry",
        lambda *_, **__: {"T_table_base": matrix.tolist(), "baseline": None},
    )
    rows = [
        {
            "group": f"V{i:02d}",
            "tag_id": tag,
            "horizontal_mm": 1.0,
            "dz_mm": -1.9,
            "distance_mm": 2.1,
            "angle_deg": 1.0,
            "tilt_deg": 4.0,
        }
        for i, tag in enumerate((0, 1, 2, 3), 1)
    ]
    monkeypatch.setattr(
        workflow,
        "verify_geometry",
        lambda _result, _views, tags, _camera, *, center_distance_tag_ids=None: {
            "rows": [row for row in rows if row["tag_id"] in tags], "rejected": [],
            "center_distance_m": 0.301 if center_distance_tag_ids else None,
        },
    )

    def invoke(command: str) -> None:
        """调用路由使用的真实命令入口。"""
        workflow.main([command, "--session", str(session), "--rig-config", str(rig)])

    invoke("solve")
    assert not (session / "val_config.yaml").exists()
    (session / "val_config.yaml").write_text(yaml.safe_dump({
        "tags": config["tags"],
        "center_distance_m": {"tag_ids": [1, 2], "measured_m": 0.3},
    }))
    invoke("verify")
    return invoke, rig, session, rows


@pytest.mark.parametrize("rig_contents", [
    "recording: {}",
    "deployment:",
    "deployment: invalid",
    "deployment: {}",
    "deployment: {lab: 123}",
    "deployment: {lab: '  '}",
])
def test_solve_explains_invalid_deployment_lab(run, rig_contents, capsys):
    """缺少有效实验室标识时，终端和失败报告均指出所需配置及文件。"""
    invoke, rig, session, _ = run
    rig.write_text(rig_contents)

    with pytest.raises(SystemExit) as failure:
        invoke("solve")

    assert failure.value.code == 1
    error = json.loads((session / "solve-error.json").read_text())["error"]
    assert "deployment.lab" in error
    assert str(rig) in error
    assert error in capsys.readouterr().err


def test_publish_and_read_back(run):
    """用独立验收报告发布，并回读部署方向、实验室和报告标识。"""
    invoke, rig, session, _ = run
    invoke("publish")
    result = resolve_deployment_calibration("rm75b", profile="local", rig_config=rig)
    assert result.verified and result.lab == "test-lab"
    assert np.allclose(result.pose7, [-0.2, -0.1, -0.37, 0, 0, 0, 1])
    report = json.loads((session / "verification.json").read_text())
    assert result.path is not None
    installed = yaml.safe_load(result.path.read_text())
    assert installed["verification_id"] == report["verification_id"]


@pytest.mark.parametrize(
    "failure", ["stale", "coverage", "modified_report", "interrupt"]
)
def test_preserve_installed(run, failure, monkeypatch):
    """验收失效、机位不足或发布中断时保留上一份部署。"""
    invoke, rig, session, rows = run
    invoke("publish")
    target = rig.parent / "calibration/table/local/rm75b.yaml"
    original = target.read_bytes()
    if failure == "modified_report":
        path = session / "verification.json"
        report = json.loads(path.read_text())
        report["rows"][0]["dz_mm"] = 0.0
        path.write_text(json.dumps(report))
    elif failure == "stale":
        invoke("solve")
    elif failure == "coverage":
        # 同一机位拍到多枚标签，仍只计为一个机位。
        rows[-1]["group"] = rows[0]["group"]
        invoke("verify")
    else:
        replace = workflow.os.replace

        def interrupted(source, dest):
            """模拟最终替换文件前的中断。"""
            if Path(dest) == target:
                raise KeyboardInterrupt
            replace(source, dest)

        monkeypatch.setattr(workflow.os, "replace", interrupted)
    with pytest.raises((SystemExit, KeyboardInterrupt)):
        invoke("publish")
    assert target.read_bytes() == original


def test_rejects_obsolete_model_root_offset(run):
    """旧版偏置配置须提示迁移，避免在新版直接使用逆变换时静默忽略偏置。"""
    invoke, _, session, _ = run
    path = session / "config.yaml"
    config = yaml.safe_load(path.read_text())
    config["robot_world_from_base"] = np.eye(4).tolist()
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit):
        invoke("solve")
    assert "robot_world_from_base" in json.loads((session / "solve-error.json").read_text())["error"]


@pytest.mark.parametrize("changed", ["tags", "distance_pair", "hand_eye", "umi_mcap"])
def test_publish_rejects_changed_inputs_after_verification(run, changed):
    """验收后更改统计标签或替换同路径输入时，发布须失败并保留已有部署。"""
    invoke, rig, session, _ = run
    target = rig.parent / "calibration/table/local/rm75b.yaml"
    target.parent.mkdir(parents=True)
    original = (session / "candidate.yaml").read_bytes()
    target.write_bytes(original)
    if changed in ("tags", "distance_pair"):
        path = session / "val_config.yaml"
        config = yaml.safe_load(path.read_text())
        if changed == "tags":
            del config["tags"][0]
        else:
            config["center_distance_m"]["tag_ids"] = [0, 2]
        path.write_text(yaml.safe_dump(config))
    else:
        (session / changed).write_bytes(b"replaced input")

    with pytest.raises(SystemExit) as error:
        invoke("publish")
    assert error.value.code == 1
    assert target.read_bytes() == original


@pytest.mark.parametrize(("key", "default"), [
    ("image_topic", "/camera/image_raw/compressed"), ("pose_topic", "/tracker/pose"),
])
def test_verify_binds_effective_topic(run, key, default):
    """默认话题的显式写法可沿用原解，切换录包数据流须重新求解。"""
    invoke, _, session, _ = run
    path = session / "config.yaml"
    config = yaml.safe_load(path.read_text())
    config[key] = default
    path.write_text(yaml.safe_dump(config))
    invoke("verify")
    config[key] = "/alternate" + default
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit):
        invoke("verify")
    assert "重新 solve" in json.loads((session / "verify-error.json").read_text())["error"]


def test_verify_warns_but_publish_rejects_repeated_wrist_pose(run, monkeypatch, capsys):
    """重复机位可打印统计，发布时须拦截含重复机位的报告。"""
    invoke, _, session, _ = run
    pose = np.eye(4)
    wrist = [{"group": group, "T_parent_cam": pose} for group in ("V01", "V02")]
    monkeypatch.setattr(workflow, "load_inputs", lambda *_, **__: ([], wrist, {}, {}, {}))
    invoke("verify")
    report = json.loads((session / "verification.json").read_text())
    assert "同一停稳姿态" in report["data_quality_issues"][0]
    assert "同一停稳姿态" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        invoke("publish")
    assert "同一停稳姿态" in json.loads((session / "publish-error.json").read_text())["error"]


def test_optional_center_distance_and_legacy_config_use_original_solution(run):
    """省略标签列表时用求解配置，旧容差字段不参与验收。"""
    invoke, _, session, _ = run
    path = session / "val_config.yaml"
    solution = (session / "solution.json").read_bytes()
    report = json.loads((session / "verification.json").read_text())
    assert report["center_distance_tag_ids"] == [1, 2]
    assert report["center_distance_error_mm"] == pytest.approx(1)
    config = yaml.safe_load(path.read_text())
    del config["center_distance_m"]
    del config["tags"]
    config["limits_mm"] = {"horizontal": 0.01, "height": 0.01}
    path.write_text(yaml.safe_dump(config))
    invoke("verify")
    report = json.loads((session / "verification.json").read_text())
    assert report["center_distance_error_mm"] is None
    assert set(report["tag_summary"]) == {"0", "1", "2", "3"}
    assert "limits_mm" not in report
    assert (session / "solution.json").read_bytes() == solution


@pytest.mark.parametrize("change", [None, "early", "missing", "same", "copy", "fit", "verify"])
def test_mcap_workflow_binds_distinct_bags(run, monkeypatch, change):
    """允许求解前独立录制验收包，并在发布时复核两份录包及验收配置。"""
    invoke, rig, session, _ = run
    path = session / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["wrist_solve_mcap"] = "fit.mcap"
    path.write_text(yaml.safe_dump(cfg))
    (session / "fit.mcap").write_bytes(b"fit")
    fit_pose = np.eye(4)

    def load_inputs(_cfg, _session, phase, **_kwargs):
        """用固定机位和录包开始时间驱动真实求解、验收及发布入口。"""
        if phase == "solve":
            return [], [{"group": "R01", "T_parent_cam": fit_pose}], {}, {}, {}
        views = []
        for i in range(1, 5):
            pose = np.eye(4)
            pose[0, 3] = i * .05
            views.append({"group": f"V{i:02d}", "T_parent_cam": pose})
        return [], views, {}, {}, {"wrist_mcap": {"started_ns": 10 if change == "early" else 30}}

    monkeypatch.setattr(workflow, "load_inputs", load_inputs)
    monkeypatch.setattr(workflow, "time_ns", lambda: 20)
    invoke("solve")
    val_path = session / "val_config.yaml"
    val = yaml.safe_load(val_path.read_text())
    if change != "missing":
        val["wrist_verify_mcap"] = "fit.mcap" if change == "same" else "verify.mcap"
    (session / "verify.mcap").write_bytes(b"fit" if change == "copy" else b"verify")
    val_path.write_text(yaml.safe_dump(val))
    messages = {"missing": "wrist_verify_mcap", "same": "独立", "copy": "独立"}
    if change in messages:
        with pytest.raises(SystemExit):
            invoke("verify")
        assert messages[change] in json.loads((session / "verify-error.json").read_text())["error"]
        return

    invoke("verify")
    invoke("publish")
    assert resolve_deployment_calibration("rm75b", profile="local", rig_config=rig).verified
    if change in ("fit", "verify"):
        target = rig.parent / "calibration/table/local/rm75b.yaml"
        old = target.read_bytes()
        (session / f"{change}.mcap").write_bytes(b"changed")
        with pytest.raises(SystemExit):
            invoke("publish")
        assert target.read_bytes() == old


def test_verify_prints_selected_tag_statistics_without_thresholds(run, capsys):
    """距离使用绝对垂直偏差，倾角先按标签平均，缺测标签显示明确提示。"""
    invoke, _, session, rows = run
    val_path = session / "val_config.yaml"
    val = yaml.safe_load(val_path.read_text())
    del val["tags"][3]
    val_path.write_text(yaml.safe_dump(val))
    rows[0].update(horizontal_mm=30.0, dz_mm=-10.0, tilt_deg=2.0)
    rows[1].update(tilt_deg=12.0)
    rows[2] = dict(rows[0], group="V03", horizontal_mm=10.0, dz_mm=6.0, tilt_deg=6.0)
    capsys.readouterr()
    invoke("verify")

    output = capsys.readouterr().out
    assert "ID 0" in output and "20.00 mm" in output and "8.00 mm" in output
    assert "ID 2 无有效观测" in output
    assert "ID 3" not in output
    assert "8.00°" in output
    report = json.loads((session / "verification.json").read_text())
    assert report["tag_summary"]["0"] == {
        "observations": 2, "mean_horizontal_mm": 20.0, "mean_vertical_mm": 8.0,
    }
    assert report["tag_summary"]["2"] == {
        "observations": 0, "mean_horizontal_mm": None, "mean_vertical_mm": None,
    }
    assert report["mean_tilt_deg"] == pytest.approx(8.0)


def test_verify_prints_missing_statistics_when_no_selected_tag_has_observations(run, capsys):
    """所有选定标签缺测时报告空统计，并提示机位不足。"""
    invoke, _, session, rows = run
    rows.clear()
    capsys.readouterr()
    invoke("verify")
    output = capsys.readouterr().out
    assert "所有标签平均倾角 无有效观测" in output
    assert "当前 0 组" in output
    report = json.loads((session / "verification.json").read_text())
    assert report["mean_tilt_deg"] is None
    assert all(stats["observations"] == 0 for stats in report["tag_summary"].values())


@pytest.mark.parametrize("anchor", [9, True, -1, "0"])
def test_invalid_anchor(run, anchor):
    """锚点必须是已登记的非负整数标签编号。"""
    _, _, session, _ = run
    path = session / "config.yaml"
    config = yaml.safe_load(path.read_text())
    config["anchor_tag_id"] = anchor
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="anchor_tag_id"):
        workflow._config(session)


@pytest.mark.parametrize(("field", "value"), [
    ("center_distance_m", {"tag_ids": [1, 1], "measured_m": 0.4}),
    ("center_distance_m", {"tag_ids": [1, 9], "measured_m": 0.4}),
    ("center_distance_m", {"tag_ids": [1, True], "measured_m": 0.4}),
    ("center_distance_m", {"tag_ids": [1, 2], "measured_m": float("nan")}),
    ("tags", {}),
    ("tags", {1: {"size_m": 0.056}}),
    ("tags", {9: {"size_m": 0.055}}),
    ("tags", {True: {"size_m": 0.055}}),
])
def test_verify_rejects_invalid_validation_settings(run, field, value):
    """验收配置拒绝无效的中心距、标签 ID 和求解时未使用的边长。"""
    invoke, _, session, _ = run
    path = session / "val_config.yaml"
    config = yaml.safe_load(path.read_text())
    config[field] = value
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit):
        invoke("verify")
    assert field in json.loads((session / "verify-error.json").read_text())["error"]


@pytest.mark.parametrize("key", ["anchor_tag_id", "tag_size"])
def test_all_tags_bind_solution(run, key):
    """更换锚点或任一登记边长都需要重新求解。"""
    invoke, _, session, _ = run
    path = session / "config.yaml"
    config = yaml.safe_load(path.read_text())
    if key == "anchor_tag_id":
        config[key] = 2
    else:
        config["tags"][3]["size_m"] = 0.06
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit):
        invoke("verify")
    assert "重新 solve" in json.loads((session / "verify-error.json").read_text())["error"]
