"""应用抓取放置人工审核结论，并保留完整原始数据集备份。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import pyarrow.dataset as ds

from handumi.dataset.analysis import (
    ANALYSIS_KIND,
    ANALYSIS_SCHEMA_VERSION,
    dataset_payload_manifest,
)
from handumi.dataset.curation import curate_dataset, plan_dataset_curation
from handumi.dataset.reader import load_info


def remove_reviewed_episodes(root, report, removed, source_manifest):
    """验证裁剪结果后替换源目录，发布失败时还原源数据。"""
    root = root.resolve()
    info = load_info(root)
    results = {item["episode_index"]: item for item in report["episodes"]}
    files = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    rows = ds.dataset(files, format="parquet").to_table(
        columns=["episode_index", "length"]
    ).to_pylist()
    analysis = {
        "kind": ANALYSIS_KIND,
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "dataset": {
            "root": str(root),
            "total_episodes": info["total_episodes"],
            "total_frames": info["total_frames"],
            "payload_manifest": source_manifest,
        },
        "candidates_for_review": sorted(removed),
        "episodes": [
            {
                **results.get(row["episode_index"], {}),
                "source_episode_index": row["episode_index"],
                "frame_count": row["length"],
            }
            for row in rows
        ],
    }
    with TemporaryDirectory(prefix=f".{root.name}.review-", dir=root.parent) as folder:
        staging = Path(folder)
        analysis_path = staging / "handumi_pick_place_review.json"
        analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")
        plan = plan_dataset_curation(
            root,
            analysis_path=analysis_path,
            output_root=staging / root.name,
            exclude_episode_indices=removed,
        )
        result = curate_dataset(plan)
        if dataset_payload_manifest(root) != source_manifest:
            raise RuntimeError("审核期间源数据发生变化，请重新验证")
        # 审计报告由裁剪器生成，发布时记录实际目录而非临时目录。
        audit = json.loads(result.report_path.read_text(encoding="utf-8"))
        audit["output"]["root"] = str(root)
        audit["analysis_report"] = "embedded:analysis"
        result.report_path.write_text(
            json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        backup_dir = Path(mkdtemp(prefix=f"{root.name}.backup-", dir=root.parent))
        backup = backup_dir / root.name
        try:
            root.rename(backup)
            result.root.rename(root)
        except BaseException:
            if backup.exists() and not root.exists():
                try:
                    backup.rename(root)
                except OSError as exc:
                    raise RuntimeError(f"发布及还原失败，原始数据位于 {backup}") from exc
            if not backup.exists():
                backup_dir.rmdir()
            raise
    return backup
