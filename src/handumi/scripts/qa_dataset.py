#!/usr/bin/env python3
"""依次检查录制质量和示教方向，生成用于数据整理的汇总报告。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from handumi.dataset.analysis import discover_quality_reports
from handumi.dataset.selection import resolve_dataset_selection


def build_parser() -> argparse.ArgumentParser:
    """构建录制质量和示教方向检查的命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Review recording quality and demonstration direction in one analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("dataset", help="Local dataset path or Hugging Face repo id.")
    parser.add_argument("--revision", default="main", help="Hub dataset revision.")
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Maximum processes used for recording validation.",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="Reuse the existing recording-quality report instead of recomputing.",
    )
    parser.add_argument(
        "--skip-direction",
        action="store_true",
        help="Skip the demonstration-direction check. It needs a workspace "
        "camera and at least three episodes to have a majority to compare "
        "against.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the review plan without running it.",
    )
    return parser


# Invoke through the interpreter rather than the `handumi` console script: the
# entry point is only on PATH when the environment is activated, and a review
# command must not fail for that reason.
_CLI = [sys.executable, "-m", "handumi.scripts.cli"]


def _run(step: str, command: list[str]) -> None:
    print(f"\n=== {step} ===\n$ handumi {' '.join(command)}", flush=True)
    result = subprocess.run(_CLI + command, check=False)
    if result.returncode != 0:
        raise SystemExit(f"[qa] {step} failed with exit code {result.returncode}.")


def review_steps(args: argparse.Namespace, root: str) -> list[tuple[str, list[str]]]:
    """按录制质检、方向检查、汇总分析的顺序生成 QA 步骤。"""
    steps: list[tuple[str, list[str]]] = []
    if not args.skip_validate:
        command = ["validate", root]
        if args.jobs is not None:
            command += ["--jobs", str(args.jobs)]
        steps.append(("recording quality", command))
    if not args.skip_direction:
        steps.append(("demonstration direction", ["dataset", "direction", root]))
    steps.append(("merged analysis", ["dataset", "analyze", root]))
    return steps


def main() -> None:
    """对指定数据集执行 QA，写入并汇总检查结果。"""
    args = build_parser().parse_args()
    try:
        selection = resolve_dataset_selection(args.dataset, revision=args.revision)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    root = str(selection.root)
    steps = review_steps(args, root)

    print(
        "Review plan\n"
        f"  Dataset: {root}\n"
        f"  Steps: {len(steps)}"
    )
    if args.dry_run:
        for step, command in steps:
            print(f"  - {step}: handumi {' '.join(command)}")
        return

    for step, command in steps:
        _run(step, command)

    reports = discover_quality_reports(selection.root)
    print("\n[qa] findings reports merged into the analysis:")
    for path in reports:
        print(f"  - {path}")

    analysis_path = selection.root / "meta" / "handumi_analysis.json"
    rejected: list[int] = []
    review: list[int] = []
    if analysis_path.is_file():
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
        for item in analysis.get("episodes", []):
            index = int(item["source_episode_index"])
            if item.get("status") == "rejected":
                rejected.append(index)
            elif item.get("status") != "accepted":
                review.append(index)

    if rejected:
        print(f"[qa] rejected, removable without review: {rejected}")
    if review:
        print(f"[qa] flagged for your judgement: {review}")
        print("     read meta/handumi_analysis.md before deciding on these")
    if not rejected and not review:
        print("[qa] no episode was flagged.")
        return
    command = f"  handumi dataset curate {root} --output <new_root>"
    if rejected:
        command += " --exclude-rejected"
    if review:
        command += " --exclude <the ones you reject>"
    print(f"[qa] curate with:\n{command}")


if __name__ == "__main__":
    sys.exit(main())
