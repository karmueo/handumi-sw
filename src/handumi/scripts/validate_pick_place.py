"""读取本地 HandUMI 录制并生成独立的抓取放置检测报告。"""

import argparse
import json
import os
import sys
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.dataset as ds

from handumi.dataset.gripper import V2_CAPTURE_SCHEMA, read_normalized
from handumi.dataset.pick_place import PickPlaceConfig, detect_pick_place
from handumi.dataset.raw import TRACKING_VALIDITY_NAMES
from handumi.dataset.reader import load_info, validate_raw_state_metadata

TCP = "observation.tracking.right_tcp_pose"
TRACKED = "observation.tracking.right_tracked"
VALIDITY = "observation.valid"
RIGHT_POSE_VALID = TRACKING_VALIDITY_NAMES.index("right_pose_valid")
STATUSES = ("accepted", "rejected", "needs_review")


def build_parser():
    """定义本地数据集、选段和检测阈值参数。"""
    parser = argparse.ArgumentParser(
        description="检测桌面系 TCP 录制中的单次抓取放置动作。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("dataset", type=Path, help="本地数据集目录")
    parser.add_argument("--episodes", help="以逗号分隔的源回合编号，默认全部")
    parser.add_argument(
        "--report",
        type=Path,
        help="写入数据集外部，默认写入 meta/handumi_pick_place.json",
    )
    parser.add_argument(
        "--strict", action="store_true", help="仍有拒绝或待审核回合时返回 2",
    )
    parser.add_argument("--no-rerun", action="store_true", help="不自动打开异常回合的 Rerun 回看")
    defaults = PickPlaceConfig()
    parser.add_argument("--min-aperture-change", type=float,
                        default=defaults.min_aperture_change, help="最小归一化开度变化")
    parser.add_argument("--min-lift-m", type=float,
                        default=defaults.min_lift_m, help="最小抬升高度，单位为米")
    parser.add_argument("--min-xy-distance-m", type=float,
                        default=defaults.min_xy_distance_m, help="最小水平搬运距离，单位为米")
    parser.add_argument("--stable-seconds", type=float,
                        default=defaults.stable_seconds, help="动作状态的最短持续时间")
    return parser


def _parquet(root, required_columns):
    """打开 LeRobot Parquet 分片并检查必需列。"""
    files = sorted(root.glob("chunk-*/*.parquet"))
    if not files:
        raise ValueError(f"缺少 Parquet 数据：{root}")
    dataset = ds.dataset(files, format="parquet")
    missing = set(required_columns) - set(dataset.schema.names)
    if missing:
        raise ValueError(f"{root} 缺少列：{', '.join(sorted(missing))}")
    return dataset


def _episode_indices(value, total):
    """解析源回合编号，拒绝空值和越界编号，按升序去重。"""
    if total <= 0:
        raise ValueError("数据集没有回合")
    if value is None:
        return range(total)
    indices = sorted({int(part) for part in value.split(",")})
    if any(index < 0 or index >= total for index in indices):
        raise ValueError(f"回合编号必须在 [0, {total - 1}] 内")
    return indices


def _reject(reason, *, detail=None):
    """构造数据无效时的逐段结果。"""
    result = {"status": "rejected", "reasons": [reason], "events": [], "metrics": {}}
    if detail is not None:
        result["detail"] = detail
    return result


def _grade(table, length, metadata, fps, config):
    """核对回合完整性及测量有效性，再交给纯轨迹检测。"""
    if length <= 0 or table.num_rows != length:
        return _reject("missing_frames")
    table = table.sort_by("frame_index")
    if table["frame_index"].to_pylist() != list(range(length)):
        return _reject("missing_frames")
    values = {key: np.asarray(table[key].to_pylist()) for key in table.column_names}
    validity = values[VALIDITY]
    tracked = values[TRACKED]
    if (
        validity.shape != (length, len(TRACKING_VALIDITY_NAMES))
        or tracked.shape not in ((length,), (length, 1))
        or not np.all(tracked == 1)
        or not np.all(validity[:, RIGHT_POSE_VALID] == 1)
    ):
        return _reject("invalid_tracking")
    tcp = np.asarray(values[TCP], dtype=np.float64)
    if tcp.shape != (length, 7) or not np.isfinite(tcp).all():
        return _reject("invalid_tcp")
    try:
        opening = read_normalized(values, metadata)[:, 1]
    except (ValueError, TypeError) as exc:
        return _reject("invalid_gripper", detail=str(exc))
    return detect_pick_place(tcp, opening, fps=fps, config=config)


def _validate(root, selection, config):
    """检查桌面 TCP 数据契约，逐回合读取并汇总结果。"""
    info = load_info(root)
    validate_raw_state_metadata(info)
    metadata = info["handumi"]
    tcp_meta = metadata.get("tcp_pose", {})
    if (
        metadata.get("capture_schema") != V2_CAPTURE_SCHEMA
        or metadata.get("active_sides") != ["right"]
        or tcp_meta.get("frame") != "table"
        or tcp_meta.get("feature") != TCP
    ):
        raise ValueError("需要单右侧、桌面系 TCP 的 synchronized_sources_v2 数据")
    fps = float(info["fps"])
    if not isfinite(fps) or fps <= 0 or not isfinite(fps * config.stable_seconds):
        raise ValueError("FPS 或稳定时间无效")
    indices = _episode_indices(selection, int(info["total_episodes"]))
    camera = metadata["sources"]["gripper"]["right"]["camera"]
    if not isinstance(camera, str) or not camera:
        raise ValueError("缺少右夹爪的来源相机")
    columns = ["frame_index", TCP, TRACKED, VALIDITY]
    columns.extend(
        f"observation.gripper.{side}.{suffix}"
        for side in ("left", "right")
        for suffix in ("normalized", "valid", "sample_time_ns", "sequence")
    )
    columns.extend(
        f"observation.camera.{camera}.{suffix}" for suffix in ("sample_time_ns", "sequence")
    )
    data = _parquet(root / "data", [*columns, "episode_index"])
    episode_columns = ["episode_index", "length"]
    episodes = _parquet(root / "meta" / "episodes", episode_columns)
    lengths = {}
    for row in episodes.to_table(columns=episode_columns).to_pylist():
        index = row["episode_index"]
        if index in lengths:
            raise ValueError(f"回合元数据中存在重复编号：{index}")
        lengths[index] = row["length"]
    if any(index not in lengths for index in indices):
        raise ValueError("回合元数据缺少请求的编号")

    reports = []
    summary = dict.fromkeys(STATUSES, 0)
    for index in indices:
        table = data.to_table(columns=columns, filter=ds.field("episode_index") == index)
        result = _grade(table, lengths[index], metadata, fps, config)
        status = result["status"]
        summary[status] += 1
        reports.append({"episode_index": index, **result})
        reasons = ", ".join(result["reasons"]) or "clean"
        print(f"Episode {index}  {status.upper()}  {reasons}")
    return {
        "schema_version": 1,
        "dataset": str(root),
        "fps": fps,
        "config": asdict(config),
        "summary": {"total": len(reports), **summary},
        "episodes": reports,
    }


def _has_graphical_session():
    """判断当前会话能否尝试打开本地图形回看。"""
    return not sys.platform.startswith("linux") or bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )


def _review_findings(root, report, source_manifest):
    """打开异常回合，并把终端确认的删除应用到当前数据集。"""
    flagged = [
        item for item in report["episodes"]
        if item["status"] in ("rejected", "needs_review")
    ]
    if not flagged:
        return
    if not _has_graphical_session():
        print("当前没有图形会话，跳过 Rerun 回看。", file=sys.stderr)
        return
    if source_manifest is not None:
        from handumi.dataset.analysis import dataset_payload_manifest

        if dataset_payload_manifest(root) != source_manifest:
            raise RuntimeError("检测期间源数据发生变化，请重新验证")
    try:
        from handumi.scripts._pick_place_review import open_review

        removed = open_review(root, report["fps"], flagged, tcp_key=TCP)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f"Rerun 回看不可用：{exc}", file=sys.stderr)
        return None
    if removed is None:
        return None
    backup = None
    if removed:
        if source_manifest is None:
            raise RuntimeError("缺少检测前的数据指纹，请重新验证")
        from handumi.scripts._pick_place_curation import remove_reviewed_episodes

        backup = remove_reviewed_episodes(root, report, removed, source_manifest)
        print(f"已从当前数据集移除源回合 {removed}。原始备份：{backup}", flush=True)
    kept = [item["episode_index"] for item in flagged if item["episode_index"] not in removed]
    print(f"人工审核完成，保留异常候选回合 {kept}。")
    return {
        "removed_source_episode_indices": removed,
        "confirmed_keep_source_episode_indices": kept,
        "backup": str(backup) if backup else None,
    }


def _report_path(root, requested):
    """解析报告位置，数据集内仅允许写入默认报告路径。"""
    default = root / "meta" / "handumi_pick_place.json"
    path = requested.expanduser().absolute() if requested is not None else default
    output = path.resolve()
    if output != default and (path.is_relative_to(root) or output.is_relative_to(root)):
        raise ValueError(
            "数据集内仅允许写入 meta/handumi_pick_place.json，请指定外部报告路径"
        )
    return output


def _write_report(output, report):
    """原子替换报告文件，避免写穿已有硬链接或留下半份报告。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".handumi-pick-place-", dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(output)


def main():
    """执行动作检测，写入独立报告并按严格模式返回退出状态。"""
    parser = build_parser()
    args = parser.parse_args()
    config = PickPlaceConfig(**{name: getattr(args, name) for name in asdict(PickPlaceConfig())})
    if any(not isfinite(value) or value <= 0 for value in asdict(config).values()):
        parser.error("检测阈值必须是有限正数")
    if config.min_aperture_change > 1:
        parser.error("--min-aperture-change 不能超过 1")
    root = args.dataset.expanduser().resolve()
    source_manifest = None  # 仅交互审核可以删段，因此只为该路径记录指纹。
    try:
        output = _report_path(root, args.report)
        if not args.no_rerun and sys.stdin.isatty() and _has_graphical_session():
            from handumi.dataset.analysis import dataset_payload_manifest

            source_manifest = dataset_payload_manifest(root)
        report = _validate(root, args.episodes, config)
        _write_report(output, report)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        raise SystemExit(f"抓取放置检测失败：{exc}") from exc
    print(f"Report: {output}")
    print(json.dumps(report["summary"]))
    remaining = report["summary"]["total"] - report["summary"]["accepted"]
    try:
        if not args.no_rerun:
            review = _review_findings(root, report, source_manifest)
            if review is not None:
                report["manual_review"] = review
                _write_report(output, report)
                remaining = len(review["confirmed_keep_source_episode_indices"])
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"人工审核处理失败：{exc}") from exc
    if args.strict and remaining:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
