"""验证 回放和转换对数据集共享摆放的选择及缓存身份。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from handumi.scripts import conversion
from handumi.scripts.replay import replay_deployment, replay_in_sim, replay_prepare


@pytest.fixture
def shared_root(tmp_path: Path) -> Path:
    """建立与共享搜索产物同格式、仅用于测试的数据集目录。"""
    path = tmp_path / ".handumi" / "base_placement" / "rm75b.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump({
        "schema_version": 1,
        "kind": "handumi_robot_table_calibration",
        "robot": "rm75b", "scope": "simulation", "verified": False,
        "source": "dataset_xy_yaw_search",
        "calibration": {"robot_from_table": {
            "position": [0.5, 0.2, 0.0], "quaternion": [0, 0, 0, 1],
        }},
    }), encoding="utf-8")
    return tmp_path


def _replay(root: Path, *options: str):
    """构造回放参数，保持入口的解析顺序。"""
    args = replay_in_sim.build_parser().parse_args([
        str(root), "--robot", "rm75b", "--rig-config", str(root / "missing-rig.yaml"), *options,
    ])
    args.dataset_root = root
    args.repo_id = "local/test"
    replay_deployment.select_saved_dataset_placement(args, allow_explicit=True)
    replay_in_sim.resolve_replay_options(args)
    return args


def test_auto_uses_same_shared_layout_and_strict_defaults(shared_root):
    """自动模式采用搜索布局，严格门槛与重复解析后均保持一致。"""
    args = _replay(shared_root)
    assert (args.retarget_mode, args.base_placement) == ("absolute-tcp", "dataset-xy-yaw")
    assert args.deployment_selection.profile == "dataset-xy-yaw"
    assert args.deployment_selection.path == shared_root / ".handumi/base_placement/rm75b.yaml"
    assert (args.initial_position_tolerance_m, args.max_ik_position_error_m,
            args.max_ik_rotation_error_deg, args.absolute_orientation) == (0.005, 0.005, 5, "table-absolute")
    replay_in_sim.resolve_replay_options(args)
    assert (args.initial_position_tolerance_m, args.max_ik_position_error_m,
            args.max_ik_rotation_error_deg) == (0.005, 0.005, 5)


def test_explicit_thresholds_survive_auto_selection_and_repeated_resolution(shared_root):
    """显式阈值即使等于另一模式默认值，也不能被自动识别为可覆盖默认值。"""
    args = _replay(shared_root, "--initial-position-tolerance-m", "0.01",
                   "--max-ik-position-error-m", "0.03", "--max-ik-rotation-error-deg", "45")
    replay_in_sim.resolve_replay_options(args)
    assert (args.initial_position_tolerance_m, args.max_ik_position_error_m,
            args.max_ik_rotation_error_deg) == (0.01, 0.03, 45)


@pytest.mark.parametrize("options", [
    ["--base-placement", "fixed"],
    ["--retarget-mode", "absolute-table"],
    ["--retarget-mode", "local-relative"],
    ["--deployment-calibration", "custom.yaml"],
    ["--deployment-profile", "local"],
])
def test_explicit_options_take_precedence(shared_root, options):
    """显式模式、布局和实体配置不会被共享仿真布局覆盖。"""
    args = _replay(shared_root, *options)
    assert args.base_placement != "dataset-xy-yaw"
    assert not hasattr(args, "deployment_selection")


def test_auto_preserves_local_physical_priority_and_sim_ignores_it(shared_root):
    """auto 选择本地实体标定，显式 sim 使用已保存仿真布局。"""
    local = shared_root / "physical.yaml"
    local.write_text("scope: physical\n")
    rig = shared_root / "rig.yaml"
    rig.write_text(yaml.safe_dump({"deployment": {"table_calibrations": {"rm75b": str(local)}}}))
    auto = _replay(shared_root, "--rig-config", str(rig))
    assert auto.base_placement == "auto" and auto.retarget_mode == "auto"
    sim = _replay(shared_root, "--rig-config", str(rig), "--deployment-profile", "sim")
    assert sim.base_placement == "dataset-xy-yaw"


def test_absent_or_invalid_shared_layout(shared_root):
    """缺失时维持原有默认；布局声明错误时明确报错，不退回粗估。"""
    path = shared_root / ".handumi/base_placement/rm75b.yaml"
    original = path.read_text()
    path.unlink()
    assert _replay(shared_root).base_placement == "auto"
    with pytest.raises(SystemExit, match="has not been resolved"):
        _replay(shared_root, "--retarget-mode", "absolute-tcp", "--base-placement", "dataset-xy-yaw")
    payload = yaml.safe_load(original)
    for key, invalid in (("robot", "piper"), ("scope", "physical"), ("source", "other")):
        broken = dict(payload)
        broken[key] = invalid
        path.write_text(yaml.safe_dump(broken))
        with pytest.raises(SystemExit):
            _replay(shared_root)


@pytest.mark.parametrize("convert_tolerance", [None, "0.005"])
def test_local_entrypoints_separate_cache_by_ik_policy_and_thresholds(
    shared_root, monkeypatch, convert_tolerance,
):
    """仅当首帧补救、首尾裁剪及误差阈值均匹配时复用逐段缓存。"""
    from handumi.calibration import robot_tcp
    from handumi.robots import registry

    tcp_path = shared_root / "robot-tcp.yaml"
    tcp_path.write_text("test")
    tool = SimpleNamespace(path=tcp_path, sha256="test", verified=False,
                           matrices={"right": np.eye(4)}, ee_links={"right": "Link7"})
    cfg = SimpleNamespace(arms={"right": SimpleNamespace(ee_link="Link7", joint_names=("joint1",))},
                          ik_weights=SimpleNamespace(collision_enabled=False),
                          urdf=shared_root / "robot.urdf", gripper_max_width_m=0.036)
    monkeypatch.setattr(robot_tcp, "load_robot_tcp_calibration", lambda *args, **kwargs: tool)
    monkeypatch.setattr(registry, "load_robot_config", lambda *args: cfg)
    monkeypatch.setattr(replay_prepare, "_source_calibration", lambda *args: {"source": "test"})
    monkeypatch.setattr(replay_in_sim, "_resolved_controller_device", lambda *args: "vive")
    from handumi.calibration.deployment import resolve_deployment_calibration

    physical_path = shared_root / "physical.yaml"
    data = yaml.safe_load((shared_root / ".handumi/base_placement/rm75b.yaml").read_text())
    data.update(scope="physical", lab="fixture", source="measured")
    physical_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    rig = shared_root / "rig.yaml"
    rig.write_text(yaml.safe_dump({"deployment": {
        "lab": "fixture", "table_calibrations": {"rm75b": str(physical_path)},
    }}), encoding="utf-8")
    deployment = resolve_deployment_calibration("rm75b", profile="local", rig_config=rig)
    info = {"handumi": {"tracking_workspace": "table", "recording_device": "vive"}}
    loaded = (np.zeros((2, 16)), 30.0, info, None)
    default = replay_in_sim.build_parser(public=True).parse_args([str(shared_root), "--rig-config", str(rig)])
    default.dataset_root, default.repo_id = shared_root, "local/test"
    default.deployment_selection = deployment
    parser = conversion.build_parser()
    arguments = [str(shared_root), "--rig-config", str(rig)]
    if convert_tolerance is not None:
        arguments.extend(["--max-ik-position-error-m", convert_tolerance])
    converted = parser.parse_args(arguments)
    converted.root, converted.repo_id = shared_root, "local/test"
    converted.deployment_selection = deployment
    converted.controller_device = "vive"
    conversion._resolve_cli_profile(parser, converted)
    replay_identity = replay_prepare.episode_identity(default, loaded)
    conversion_args = conversion._replay_args_for_episode(converted, 0)
    convert_identity = replay_prepare.episode_identity(conversion_args, loaded)
    assert conversion_args._recover_initial_pose
    assert conversion_args._recover_contiguous_trajectory
    assert conversion_args._crop_failed_ik_endpoints
    assert replay_identity != convert_identity

    del conversion_args._recover_initial_pose
    assert replay_identity != replay_prepare.episode_identity(conversion_args, loaded)
    del conversion_args._recover_contiguous_trajectory
    assert replay_identity != replay_prepare.episode_identity(conversion_args, loaded)
    del conversion_args._crop_failed_ik_endpoints
    del conversion_args._gripper_motion_epsilon_m
    same_policy = replay_prepare.episode_identity(conversion_args, loaded)
    assert (replay_identity == same_policy) is (convert_tolerance is not None)
