"""RM75B 基座到示教桌面的离线求解、独立验收及本机发布入口。"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from time import time_ns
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
    wrist_mcap_files,
)
from handumi.calibration.robot_table_session import same_camera_pose, session_anchor_tag_id, tag_sizes
from handumi.calibration.umi import digest, pose7, transform

INPUT_PATHS = (
    "umi_mcap",
    "desk_frame",
    "umi_calibration",
    "wrist_intrinsics",
    "hand_eye",
)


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


def _input_path(session: Path, config: dict, name: str) -> str:
    """将配置中的非空输入路径解析为以会话目录为基准的绝对路径。"""
    value = config[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 须为非空文件或目录路径")
    return str((session / Path(value).expanduser()).resolve())


def _config(session: Path) -> dict:
    """读取求解配置，校验标签边长和定义地图坐标系的锚点。"""
    cfg = _read(session / "config.yaml")
    moved = cfg.keys() & {"wrist_verify_mcap", "center_distance_m"}
    obsolete = cfg.keys() & {"holdout_tag_id", "robot_world_from_base"}
    if moved or obsolete:
        changes = []
        if moved:
            changes.append(f"在 val_config.yaml 中按新版格式填写 {', '.join(sorted(moved))}")
        if obsolete:
            changes.append(f"移除 {', '.join(sorted(obsolete))}")
        raise ValueError("请迁移 config.yaml：" + "；".join(changes))
    cfg["anchor_tag_id"] = session_anchor_tag_id(cfg)
    for name in INPUT_PATHS:
        cfg[name] = _input_path(session, cfg, name)
    if "wrist_solve_mcap" in cfg:
        cfg["wrist_solve_mcap"] = _input_path(session, cfg, "wrist_solve_mcap")
    cfg.update(umi_topics(cfg))
    return cfg


def _validation_config(session: Path, cfg: dict) -> dict:
    """读取独立验收录包、统计标签及可选的实测中心距（米）。"""
    raw = _read(session / "val_config.yaml")
    sizes = tag_sizes(raw.get("tags", cfg["tags"]))
    for tag, size in sizes.items():
        if tag not in cfg["tags"]:
            raise ValueError(f"验收 tags 中的标签 {tag} 须在求解配置中登记")
        if size != cfg["tags"][tag]["size_m"]:
            raise ValueError(f"验收 tags 中标签 {tag} 的 size_m 须与求解配置一致")
    val = {"tags": {tag: {"size_m": size} for tag, size in sizes.items()}}
    if "wrist_solve_mcap" in cfg:
        if "wrist_verify_mcap" not in raw:
            raise ValueError("请在 val_config.yaml 中设置独立的 wrist_verify_mcap")
        val["wrist_verify_mcap"] = _input_path(session, raw, "wrist_verify_mcap")
    elif "wrist_verify_mcap" in raw:
        raise ValueError("使用 wrist_verify_mcap 须先配置 wrist_solve_mcap")

    if (center := raw.get("center_distance_m")) is not None:
        ids = center.get("tag_ids") if isinstance(center, dict) else None
        if (not isinstance(ids, list) or len(ids) != 2
                or any(type(tag) is not int or tag not in cfg["tags"] for tag in ids)
                or ids[0] == ids[1]):
            raise ValueError("center_distance_m.tag_ids 须填写两个不同且已登记的标签 ID")
        val["center_distance_m"] = {
            "tag_ids": ids,
            "measured_m": _number(center.get("measured_m"), "center_distance_m.measured_m", positive=True),
        }
    return val


def _provenance(cfg: dict) -> dict:
    """绑定实际求解所用的标签、话题、标定和录包内容。"""
    hashes = {}
    for key in INPUT_PATHS:
        path = Path(cfg[key])
        files = mcap_files(path) if key == "umi_mcap" else [path]
        for file in files:
            with file.open("rb") as stream:
                hashes[str(file)] = hashlib.file_digest(stream, "sha256").hexdigest()
    fit_keys = (*INPUT_PATHS, "tag_family", "anchor_tag_id", "pose_topic", "image_topic")
    fit_config = {key: cfg[key] for key in fit_keys}
    fit_config["tags"] = {tag: {"size_m": float(spec["size_m"])} for tag, spec in cfg["tags"].items()}
    evidence = {"config": digest(fit_config), "files": hashes}
    if path := cfg.get("wrist_solve_mcap"):
        evidence["wrist_solve_mcap"] = _wrist_hashes(path)
    return evidence


def _wrist_hashes(path: str) -> list[dict[str, str]]:
    """按实际读取的分片计算腕部录包摘要，绑定文件内容及分片顺序。"""
    hashes = []
    for file in wrist_mcap_files(Path(path)):
        with file.open("rb") as stream:
            hashes.append({"path": str(file), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    return hashes


def _verification_wrist_hashes(path: str, solution: dict) -> list[dict[str, str]]:
    """返回验收 MCAP 摘要，拒绝复用任一求解分片。"""
    fit = solution["inputs"]["wrist_solve_mcap"]
    evidence = _wrist_hashes(path)
    for key in ("path", "sha256"):
        if {entry[key] for entry in fit} & {entry[key] for entry in evidence}:
            raise ValueError("wrist_verify_mcap 须使用独立录制的验收包")
    return evidence


def _lab(rig: Path) -> str:
    """从指定的 rig 配置读取非空实物部署标识，缺失时指出配置路径。"""
    deployment = _read(rig).get("deployment")
    lab = deployment.get("lab") if isinstance(deployment, dict) else None
    if not isinstance(lab, str) or not lab.strip():
        raise ValueError(f"请在 {rig} 中将 deployment.lab 设为非空的实验室标识字符串")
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
    result = solve_geometry(umi, wrist, cfg["tags"], uc, wc, anchor_tag_id=cfg["anchor_tag_id"])
    base = transform(result["T_table_base"])
    deploy_pose = pose7(np.linalg.inv(base))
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
            "umi_camera": uc,
            "wrist_camera": wc,
            "calibration_files": calibration_files,
            **({"solved_at_ns": time_ns()} if "wrist_solve_mcap" in cfg else {}),
            "fit_camera_poses": {
                v["group"]: transform(v["T_parent_cam"]).tolist() for v in wrist
            },
        },
    )
    print(
        f"候选已保存到 {session / 'candidate.yaml'}，基座原点在桌面系的位置（米）{base[:3, 3]}"
    )


def _tag_statistics(tags: dict[int, dict], rows: list[dict]) -> tuple[dict, float | None]:
    """汇总各标签的毫米级偏差，并按标签等权平均桌面倾角（度）。"""
    by_tag = {tag: [] for tag in sorted(tags)}
    for row in rows:
        by_tag[row["tag_id"]].append(row)
    summary = {}
    tilts = []
    for tag, observations in by_tag.items():
        summary[str(tag)] = {
            "observations": len(observations),
            "mean_horizontal_mm": fmean(row["horizontal_mm"] for row in observations) if observations else None,
            "mean_vertical_mm": fmean(abs(row["dz_mm"]) for row in observations) if observations else None,
        }
        if observations:
            tilts.append(fmean(row["tilt_deg"] for row in observations))
    return summary, fmean(tilts) if tilts else None


def _load_current_solution(session: Path, cfg: dict) -> dict:
    """读取求解结果，核对当前会话配置、标定文件和手持录包的内容摘要。"""
    solution = _read(session / "solution.json")
    if _provenance(cfg) != solution["inputs"]:
        raise ValueError("求解配置、标定或录包已改变，请重新 solve")
    return solution


def _verify(session: Path, cfg: dict) -> None:
    """用固定主解统计并打印腕部验收结果，保存供人工复核的报告。"""
    solution = _load_current_solution(session, cfg)
    val = _validation_config(session, cfg)
    path = val.get("wrist_verify_mcap")
    evidence = _verification_wrist_hashes(path, solution) if path else None
    _, wrist, _, wc, diagnostics = load_inputs(cfg, session, "verify", wrist_mcap=path)
    _write(session / "verify-observations.json", diagnostics)
    # 用实际相机位姿识别原位重复按键，发布时据此检查机位独立性。
    recorded = {group: transform(pose) for group, pose in solution["fit_camera_poses"].items()}
    quality_issues = []
    for view in wrist:
        group = view["group"]
        pose = transform(view["T_parent_cam"])
        for old_group, old_pose in recorded.items():
            if same_camera_pose(old_pose, pose):
                quality_issues.append(f"{group} 与 {old_group} 为同一停稳姿态，请换新姿态")
                break
        recorded[group] = pose
    distance_config = val.get("center_distance_m", {})
    pair = distance_config.get("tag_ids")
    measured = distance_config.get("measured_m")
    report = verify_geometry(solution["geometry"], wrist, val["tags"], wc, center_distance_tag_ids=pair)
    rows = report["rows"]
    summary, tilt = _tag_statistics(val["tags"], rows)
    group_count = len({row["group"] for row in rows})
    if group_count < 4:
        quality_issues.append(f"独立验收组不足，当前 {group_count} 组，需要 4 组")
    center = report["center_distance_m"]
    report.update(
        anchor_tag_id=cfg["anchor_tag_id"],
        center_distance_tag_ids=pair,
        center_distance_error_mm=None
        if center is None or measured is None
        else 1000 * (_number(center, "中心距") - measured),
        measured_center_distance_m=measured,
        tag_summary=summary,
        mean_tilt_deg=tilt,
        run_id=uuid4().hex,
        solution_digest=digest(solution),
        verification_config_digest=digest(val),
        data_quality_issues=quality_issues,
    )
    if evidence is not None:
        report["wrist_verify_mcap"] = evidence
    report["verification_id"] = digest(report)
    _write(session / "verification.json", report)
    for tag, stats in summary.items():
        if stats["observations"]:
            print(
                f"ID {tag}（{stats['observations']} 次观测）"
                f"平均水平偏差 {stats['mean_horizontal_mm']:.2f} mm，"
                f"平均垂直偏差 {stats['mean_vertical_mm']:.2f} mm"
            )
        else:
            print(f"ID {tag} 无有效观测")
    print("所有标签平均倾角 " + (f"{tilt:.2f}°" if tilt is not None else "无有效观测"))
    for issue in quality_issues:
        print(f"机位提示：{issue}")
    print(f"验收报告已保存到 {session / 'verification.json'}")


def _publish(session: Path, rig: Path) -> None:
    """核对独立验收报告和机位，原子写入当前实验室的部署配置。"""
    cfg = _config(session)
    solution = _load_current_solution(session, cfg)
    val = _validation_config(session, cfg)
    candidate = _read(session / "candidate.yaml")
    report = _read(session / "verification.json")
    verification_id = report.pop("verification_id", None)
    if (
        report["solution_digest"] != digest(solution)
        or solution["candidate_digest"] != digest(candidate)
        or candidate["lab"] != _lab(rig)
    ):
        raise ValueError("候选、验收报告或实验室不匹配")
    if (
        "data_quality_issues" not in report
        or verification_id != digest(report)
        or report.get("verification_config_digest") != digest(val)
    ):
        raise ValueError("验收报告无效或已过期，请重新 verify")
    if report["data_quality_issues"]:
        raise ValueError("验收机位检查未通过：" + "；".join(report["data_quality_issues"]))
    wrist_path = val.get("wrist_verify_mcap")
    if wrist_path and report.get("wrist_verify_mcap") != _verification_wrist_hashes(wrist_path, solution):
        raise ValueError("验收录包已改变，请重新 verify")
    path = local_calibration_path("rm75b", rig_config=rig)
    if path is None:
        path = rig.parent / "calibration/table/local/rm75b.yaml"
    installed = dict(candidate, verified=True, verification_id=verification_id)
    _write(path, installed, deployment=True)
    print(f"已发布 {path}，回放将通过本机 rig 配置查找桌面标定")


def main(argv: list[str] | None = None) -> None:
    """运行求解、验收或发布，失败时返回非零退出状态。"""
    parser = argparse.ArgumentParser(prog="handumi calibrate robot-table")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("solve", "解算基座位姿"),
        ("verify", "核验独立腕部观测"),
        ("publish", "核对验收报告并发布"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        config_files = "config.yaml" if name == "solve" else "config.yaml 和 val_config.yaml"
        cmd.add_argument("--session", type=Path, required=True, help=f"含 {config_files} 的会话目录")
        cmd.add_argument("--rig-config", type=Path, default=Path("configs/rig.yaml"))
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
                    _verify(session, _config(session))
                else:
                    _publish(session, args.rig_config)
            except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
                failure = {"error": str(exc)}
                if hasattr(exc, "diagnostics"):
                    failure["observations"] = exc.diagnostics
                _write(session / f"{args.command}-error.json", failure)
                raise
            (session / f"{args.command}-error.json").unlink(missing_ok=True)
    except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
        parser.exit(1, f"{args.command} 失败：{exc}\n")
