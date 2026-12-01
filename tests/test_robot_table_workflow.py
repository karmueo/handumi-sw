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
        "tags": {
            i: {"size_m": 0.055, "role": "holdout" if i == 1 else "fit"}
            for i in range(4)
        },
        "tag_family": "tag36h11",
        "center_distance_m": 0.3,
        "limits_mm": {
            zone: {"horizontal": 4, "height": 2} for zone in ("grasp", "place")
        },
        "robot_world_from_base": np.eye(4).tolist(),
    }
    for key in workflow.INPUT_PATHS:
        (session / key).write_text("fixture")
        config[key] = key
    (session / "config.yaml").write_text(yaml.safe_dump(config))
    matrix = np.eye(4)
    matrix[:3, 3] = [0.2, 0.1, 0.37]
    monkeypatch.setattr(workflow, "load_inputs", lambda *_: ([], [], {}, {}, {}))
    monkeypatch.setattr(
        workflow,
        "solve_geometry",
        lambda *_: {"T_table_base": matrix.tolist(), "baseline": None},
    )
    rows = [
        {
            "group": f"V{i:02d}",
            "region": zone,
            "tag_id": 1,
            "horizontal_mm": 1.0,
            "dz_mm": -1.9,
            "distance_mm": 2.1,
            "angle_deg": 1.0,
        }
        for i, zone in enumerate(("grasp", "grasp", "place", "place"), 1)
    ]
    monkeypatch.setattr(
        workflow,
        "verify_geometry",
        lambda *_: {"rows": rows, "rejected": [], "center_distance_m": 0.301},
    )

    def invoke(command, *args):
        """调用路由使用的真实命令入口。"""
        workflow.main(
            [command, "--session", str(session), "--rig-config", str(rig), *args]
        )

    invoke("solve")
    invoke("verify")
    report = json.loads((session / "verification.json").read_text())
    checks = {
        "verification_id": report["verification_id"],
        "measurements_mm": {
            zone: {"horizontal": 1.0, "height": -1.0} for zone in ("grasp", "place")
        },
    }
    physical = session / "physical.yaml"
    physical.write_text(yaml.safe_dump(checks))
    return invoke, rig, session, physical, rows


def test_publish_and_read_back(run):
    """回读已验收文件，确认单位、部署方向和实验室。"""
    invoke, rig, _, physical, _ = run
    invoke("publish", "--physical", str(physical))
    result = resolve_deployment_calibration("rm75b", profile="local", rig_config=rig)
    assert result.verified and result.lab == "test-lab"
    assert np.allclose(result.pose7, [-0.2, -0.1, -0.37, 0, 0, 0, 1])


@pytest.mark.parametrize(
    "failure", ["height", "stale", "coverage", "modified_report", "interrupt"]
)
def test_preserve_installed(run, failure, monkeypatch):
    """实物偏差超限、验收失效、区域缺测或中断均保留旧文件。"""
    invoke, rig, session, physical, rows = run
    invoke("publish", "--physical", str(physical))
    target = rig.parent / "calibration/table/local/rm75b.yaml"
    original = target.read_bytes()
    if failure == "height":
        data = yaml.safe_load(physical.read_text())
        data["measurements_mm"]["grasp"]["height"] = -2.1
        physical.write_text(yaml.safe_dump(data))
    elif failure == "modified_report":
        path = session / "verification.json"
        report = json.loads(path.read_text())
        report["rows"][0]["dz_mm"] = 0.0
        path.write_text(json.dumps(report))
    elif failure == "stale":
        invoke("solve")
    elif failure == "coverage":
        rows.pop()
        with pytest.raises(SystemExit):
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
        invoke("publish", "--physical", str(physical))
    assert target.read_bytes() == original


def test_nonidentity_model_root_and_config_binding(run):
    """模型根偏置应左乘桌面到 base 的解；变更配置后验收须重算。"""
    invoke, rig, session, _, _ = run
    config = session / "config.yaml"
    data = yaml.safe_load(config.read_text())
    world_base = np.array(
        [[0, -1, 0, 0.10], [1, 0, 0, 0], [0, 0, 1, 0.02], [0, 0, 0, 1]]
    )
    data["robot_world_from_base"] = world_base.tolist()
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit):
        invoke("verify")
    invoke("solve")
    candidate = workflow.load_deployment_calibration(session / "candidate.yaml")
    assert not candidate.verified
    assert np.allclose(candidate.pose7, [0.20, -0.20, -0.35, 0, 0, 2**-0.5, 2**-0.5])


@pytest.mark.parametrize("changed", ["limits", "hand_eye", "umi_mcap"])
def test_publish_rejects_changed_inputs_after_verification(run, changed):
    """验收后收紧容差或替换同路径输入时，发布须失败并保留已有部署。"""
    invoke, rig, session, physical, _ = run
    target = rig.parent / "calibration/table/local/rm75b.yaml"
    target.parent.mkdir(parents=True)
    original = (session / "candidate.yaml").read_bytes()
    target.write_bytes(original)
    if changed == "limits":
        path = session / "config.yaml"
        config = yaml.safe_load(path.read_text())
        config["limits_mm"]["grasp"]["height"] = 0.5
        path.write_text(yaml.safe_dump(config))
    else:
        (session / changed).write_bytes(b"replaced input")

    with pytest.raises(SystemExit) as error:
        invoke("publish", "--physical", str(physical))
    assert error.value.code == 1
    assert target.read_bytes() == original
    assert not (session / "physical-check.json").exists()


def test_verify_declines_repeated_wrist_pose(run, monkeypatch):
    """同一停稳位置换组号不能计为两次独立验收。"""
    invoke, _, session, _, _ = run
    pose = np.eye(4)
    wrist = [{"group": group, "T_parent_cam": pose} for group in ("V01", "V02")]
    monkeypatch.setattr(workflow, "load_inputs", lambda *_: ([], wrist, {}, {}, {}))
    with pytest.raises(SystemExit):
        invoke("verify")
    report = json.loads((session / "verification.json").read_text())
    assert not report["accepted"]
    assert "同一停稳姿态" in report["errors"][0]


def test_reserved_tag_must_appear_in_verification(run):
    """远端额外预留的标签也需要腕部的独立验收记录。"""
    invoke, _, session, _, _ = run
    path = session / "config.yaml"
    config = yaml.safe_load(path.read_text())
    config["tags"][5] = {"role": "holdout", "size_m": 0.04}
    path.write_text(yaml.safe_dump(config))
    invoke("solve")
    with pytest.raises(SystemExit):
        invoke("verify")
    report = json.loads((session / "verification.json").read_text())
    assert report["accepted"] is False
    assert "预留标签" in report["errors"][0]
