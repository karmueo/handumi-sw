"""RM75B 基座到示教桌面的离线求解、留出验收及本机发布入口。"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import yaml

from handumi.calibration.deployment import (
    load_deployment_calibration,
    local_calibration_path,
)
from handumi.calibration.robot_table_geometry import solve_geometry, verify_geometry
from handumi.calibration.robot_table_inputs import (
    load_inputs,
    mcap_files,
    umi_topics,
    uses_region_limits,
)
from handumi.calibration.robot_table_session import same_camera_pose
from handumi.calibration.umi import digest, pose7, transform

INPUT_PATHS = (
    "umi_mcap",
    "desk_frame",
    "umi_calibration",
    "wrist_intrinsics",
    "hand_eye",
)
REGIONS = ("grasp", "place")


def _read(path: Path) -> dict:
    """读取实验配置或 JSON 报告并检查顶层映射。"""
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream) if path.suffix == ".json" else yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise TypeError(f"{path} 须为映射")
    return data


def _write(path: Path, value: dict, *, deployment: bool = False) -> None:
    """在同目录生成完整文件，部署文件经项目加载器回读后原子替换。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False, encoding="utf-8"
        ) as f:
            temp = Path(f.name)
            if path.suffix == ".json":
                json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
            else:
                yaml.safe_dump(value, f, allow_unicode=True, sort_keys=False)
            f.flush()
            os.fsync(f.fileno())
        if deployment:
            load_deployment_calibration(temp, expected_robot="rm75b")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _number(value: object, name: str, *, positive: bool = False) -> float:
    """校验尺寸、误差或限值，拒绝布尔量及非有限数。"""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} 须为有限数值")
    if positive and value <= 0:
        raise ValueError(f"{name} 须为正数")
    return float(value)


def _config(session: Path, *, verify: bool = False) -> dict:
    """读取以会话为基准的输入路径；新会话只在验收与发布阶段需要留出标签和容差。"""
    cfg = _read(session / "config.yaml")
    for name in INPUT_PATHS:
        cfg[name] = str((session / Path(cfg[name]).expanduser()).resolve())
    if not isinstance(cfg["tags"], dict):
        raise TypeError("tags 须为标签 ID 到实测边长及用途的映射")
    for tag, spec in cfg["tags"].items():
        if type(tag) is not int or tag < 0 or spec["role"] not in {"fit", "holdout"}:
            raise ValueError("tags 需要非负整数 ID 和 fit 或 holdout 用途")
        _number(spec["size_m"], "标签边长（米）", positive=True)
    limits = cfg.get("limits_mm")
    regional = uses_region_limits(limits)
    if not regional:
        cfg.update(umi_topics(cfg))
    if cfg["tags"].get(0, {}).get("role") != "fit":
        raise ValueError("ID 0 须作地图锚点")
    if (verify or regional or 1 in cfg["tags"]) and cfg["tags"].get(1, {}).get("role") != "holdout":
        raise ValueError("ID 0 须作地图锚点，ID 1 须留出验收")
    if regional or (verify and cfg.get("center_distance_m") is not None):
        _number(cfg["center_distance_m"], "ID 0–1 中心距（米）", positive=True)
    if regional or verify:
        if not isinstance(limits, dict):
            raise ValueError("验收需要填写 limits_mm 的水平和高度容差（毫米）")
        for bounds in ([limits[zone] for zone in REGIONS] if regional else [limits]):
            for axis in ("horizontal", "height"):
                _number(bounds[axis], f"{axis} 容差（毫米）", positive=True)
    transform(cfg["robot_world_from_base"])
    return cfg


def _provenance(cfg: dict) -> dict:
    """绑定求解所用的配置、标定和录包；旧会话沿用整份配置摘要。"""
    hashes = {}
    for key in INPUT_PATHS:
        path = Path(cfg[key])
        files = mcap_files(path) if key == "umi_mcap" else [path]
        for file in files:
            with file.open("rb") as stream:
                hashes[str(file)] = hashlib.file_digest(stream, "sha256").hexdigest()
    fit_config = cfg
    if not uses_region_limits(cfg.get("limits_mm")):
        fit_keys = (*INPUT_PATHS, "tag_family", "robot_world_from_base")
        fit_config = {key: cfg[key] for key in fit_keys}
        fit_config.update(umi_topics(cfg))
        fit_config["tags"] = {tag: spec for tag, spec in cfg["tags"].items() if spec["role"] == "fit"}
    return {"config": digest(fit_config), "files": hashes}


def _lab(rig: Path) -> str:
    """从本机 rig 读取实物部署标识。"""
    lab = _read(rig)["deployment"]["lab"]
    if not isinstance(lab, str) or not lab.strip():
        raise ValueError("请先填写 rig.yaml 的 deployment.lab")
    return lab.strip()


def _solve(session: Path, cfg: dict, lab: str) -> None:
    """拟合 R 组并保存带唯一身份的未验证候选。"""
    evidence = _provenance(cfg)
    # 会话保留本次使用的标定原文，即使工作站后续重新标定也可复算。
    calibration_files = {
        key: Path(cfg[key]).read_text() for key in INPUT_PATHS if key != "umi_mcap"
    }
    umi, wrist, uc, wc, diagnostics = load_inputs(cfg, session, "solve")
    _write(session / "solve-observations.json", diagnostics)
    regional = uses_region_limits(cfg.get("limits_mm"))
    result = solve_geometry(umi, wrist, cfg["tags"], uc, wc, require_multitag=regional)
    base = transform(result["T_table_base"])
    deploy_pose = pose7(transform(cfg["robot_world_from_base"]) @ np.linalg.inv(base))
    candidate = {
        "schema_version": 1,
        "kind": "handumi_robot_table_calibration",
        "robot": "rm75b",
        "scope": "physical",
        "lab": lab,
        "source": "measured_rm75b_table",
        "verified": False,
        "calibration": {
            "robot_from_table": {
                "position": deploy_pose[:3].tolist(),
                "quaternion": deploy_pose[3:].tolist(),
            }
        },
    }
    _write(session / "candidate.yaml", candidate, deployment=True)
    _write(
        session / "solution.json",
        {
            "solution_id": uuid4().hex,
            "candidate_digest": digest(candidate),
            "inputs": evidence,
            "geometry": result,
            **({"limits_mm": cfg["limits_mm"]} if regional else {}),
            "umi_camera": uc,
            "wrist_camera": wc,
            "calibration_files": calibration_files,
            "fit_camera_poses": {
                v["group"]: transform(v["T_parent_cam"]).tolist() for v in wrist
            },
        },
    )
    print(
        f"候选已保存到 {session / 'candidate.yaml'}，基座原点在桌面系的位置（米）{base[:3, 3]}"
    )


def _evaluate(rows: list[dict], limits: dict) -> list[str]:
    """按全桌容差核验独立的四组 ID 1 观测；旧会话按区核验两组。"""
    problems = []
    regional = uses_region_limits(limits)
    coverage = {zone: set() for zone in REGIONS} if regional else {"全桌": set()}
    for row in rows:
        zone = row["region"] if regional else "全桌"
        if regional or row["tag_id"] == 1:
            coverage[zone].add(row["group"])
        bounds = limits[zone] if regional else limits
        xy = _number(row["horizontal_mm"], "水平偏差")
        dz = _number(row["dz_mm"], "高度偏差")
        if (
            xy < 0
            or xy > bounds["horizontal"]
            or abs(dz) > bounds["height"]
        ):
            problems.append(f"{zone}/{row['group']} 留出误差超限")
    for zone, groups in coverage.items():
        needed = 2 if regional else 4
        if len(groups) < needed:
            problems.append(f"{zone} 独立验收组不足，当前 {len(groups)} 组，需要 {needed} 组")
    return problems


def _load_current_solution(session: Path, cfg: dict) -> dict:
    """读取求解结果，核对当前会话配置、标定文件和手持录包的内容摘要。"""
    solution = _read(session / "solution.json")
    if _provenance(cfg) != solution["inputs"]:
        raise ValueError("配置、标定或手持 MCAP 已改变，请重新 solve")
    return solution


def _verify(session: Path, cfg: dict) -> None:
    """固定主解后读取留出数据，写入与当前解绑定的独立验收报告。"""
    solution = _load_current_solution(session, cfg)
    umi, wrist, uc, wc, diagnostics = load_inputs(cfg, session, "verify")
    _write(session / "verify-observations.json", diagnostics)
    # 用实际相机位姿识别原位重复按键，防止同一停稳姿态以多个组号通过验收。
    recorded = {group: transform(pose) for group, pose in solution["fit_camera_poses"].items()}
    repeated = []
    for view in wrist:
        group = view["group"]
        pose = transform(view["T_parent_cam"])
        for old_group, old_pose in recorded.items():
            if same_camera_pose(old_pose, pose):
                repeated.append(f"{group} 与 {old_group} 为同一停稳姿态，请换新姿态")
                break
        recorded[group] = pose
    report = verify_geometry(solution["geometry"], umi, wrist, cfg["tags"], uc, wc)
    limits = cfg["limits_mm"]
    regional = uses_region_limits(limits)
    errors = repeated + _evaluate(report["rows"], limits)
    holdouts = {tag for tag, spec in cfg["tags"].items() if spec["role"] == "holdout"} if regional else {1}
    missing = holdouts - {row["tag_id"] for row in report["rows"]}
    if missing:
        errors.append(f"缺少预留标签的独立腕部验收记录：{sorted(missing)}")
    center = report["center_distance_m"]
    if center is None:
        errors.append("缺少 ID 0–1 尺度复核")
    measured = cfg.get("center_distance_m")
    report.update(
        center_distance_error_mm=None
        if center is None or measured is None
        else 1000 * (_number(center, "中心距") - measured),
        measured_center_distance_m=measured,
        limits_mm=limits,
        run_id=uuid4().hex,
        solution_digest=digest(solution),
        accepted=not errors,
        errors=errors,
    )
    if not regional:
        report["verification_config_digest"] = digest(cfg)
    report["verification_id"] = digest(report)
    _write(session / "verification.json", report)
    if errors:
        raise ValueError("；".join(errors))
    template = {
        "verification_id": report["verification_id"],
        "measurements_mm": {
            name: {"horizontal": None, "height": None}
            for name in (REGIONS if regional else ("point_1", "point_2"))
        },
    }
    _write(session / "physical-template.yaml", template)
    print(f"留出验收通过。请核对 {session / 'verification.json'}，填写两处实测偏差。")


def _publish(session: Path, rig: Path, physical: Path) -> None:
    """复核当前求解输入、验收依据和两处实物偏差，原子安装当前实验室的部署配置。"""
    cfg = _config(session, verify=True)
    solution = _load_current_solution(session, cfg)
    limits = cfg["limits_mm"]
    regional = uses_region_limits(limits)
    candidate = _read(session / "candidate.yaml")
    report = _read(session / "verification.json")
    checks = _read(physical)
    verification_id = report.pop("verification_id")
    if (
        report["solution_digest"] != digest(solution)
        or solution["candidate_digest"] != digest(candidate)
        or candidate["lab"] != _lab(rig)
    ):
        raise ValueError("候选、验收报告或实验室不匹配")
    if (
        report["accepted"] is not True
        or verification_id != digest(report)
        or checks["verification_id"] != verification_id
        or (not regional and report.get("verification_config_digest") != digest(cfg))
        or _evaluate(report["rows"], limits)
    ):
        raise ValueError("留出验收未通过或实物记录已过期")
    measurements = checks["measurements_mm"]
    if not isinstance(measurements, dict):
        raise ValueError("实测 measurements_mm 须为两个具名测点的映射")
    if not regional:
        names = {name.strip() for name in measurements if isinstance(name, str) and name.strip()}
        if len(measurements) != 2 or len(names) != 2:
            raise ValueError("实物核验需要两个不同且非空的测点名")
    for name in (REGIONS if regional else measurements):
        bounds = limits[name] if regional else limits
        for axis in ("horizontal", "height"):
            error = _number(measurements[name][axis], f"{name} {axis}")
            limit = bounds[axis]
            if (axis == "horizontal" and error < 0) or abs(error) > limit:
                raise ValueError(f"{name} 实物 {axis} 偏差超限（{error:g} mm）")
    path = local_calibration_path("rm75b", rig_config=rig)
    if path is None:
        path = rig.parent / "calibration/table/local/rm75b.yaml"
    installed = dict(candidate, verified=True, verification_id=verification_id)
    _write(session / "physical-check.json", checks)
    _write(path, installed, deployment=True)
    print(f"已发布 {path}，回放使用 --deployment-profile local")


def main(argv: list[str] | None = None) -> None:
    """运行求解、验收或发布，失败时返回非零退出状态。"""
    parser = argparse.ArgumentParser(prog="handumi calibrate robot-table")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("solve", "解算基座位姿"),
        ("verify", "核验留出组"),
        ("publish", "核验实测记录并发布"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--session", type=Path, required=True, help="含 config.yaml 的会话目录"
        )
        cmd.add_argument("--rig-config", type=Path, default=Path("configs/rig.yaml"))
        if name == "publish":
            cmd.add_argument(
                "--physical", type=Path, required=True, help="填写后的实物核验 YAML"
            )
    args = parser.parse_args(argv)
    session = args.session.resolve()
    try:
        with (session / ".robot-table.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.command in {"solve", "verify"}:
                (session / "verification.json").unlink(missing_ok=True)
            try:
                if args.command == "solve":
                    (session / "solution.json").unlink(missing_ok=True)
                    (session / "candidate.yaml").unlink(missing_ok=True)
                    _solve(session, _config(session), _lab(args.rig_config))
                elif args.command == "verify":
                    _verify(session, _config(session, verify=True))
                else:
                    _publish(session, args.rig_config, args.physical)
            except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
                failure = {"error": str(exc)}
                if hasattr(exc, "diagnostics"):
                    failure["observations"] = exc.diagnostics
                _write(session / f"{args.command}-error.json", failure)
                raise
            (session / f"{args.command}-error.json").unlink(missing_ok=True)
    except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
        parser.exit(1, f"{args.command} 失败：{exc}\n")
