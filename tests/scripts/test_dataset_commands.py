from pathlib import Path

from handumi.scripts.analyze_dataset import build_parser as analysis_parser
from handumi.scripts.curate_dataset import build_parser as curation_parser


def test_analysis_cli_is_automatic() -> None:
    args = analysis_parser().parse_args(["outputs/demo", "--dry-run"])
    assert args.dataset == "outputs/demo"
    assert args.dry_run


def test_curation_cli_requires_explicit_output() -> None:
    args = curation_parser().parse_args(
        [
            "outputs/demo",
            "--output",
            "outputs/demo_clean",
            "--analysis",
            "analysis.json",
            "--exclude",
            "6,75",
        ]
    )
    assert args.output == Path("outputs/demo_clean")
    assert args.analysis == Path("analysis.json")
    assert args.exclude == "6,75"


def test_joint_dataset_names_state_their_robot_and_kind() -> None:
    """A joint dataset is specific to one embodiment, so its name must say so.

    Otherwise the same capture converted for two robots yields names that
    differ only by a suffix nobody can interpret, and neither is
    distinguishable from the robot-agnostic source.
    """
    from handumi.scripts.conversion import _default_output_repo_id

    assert (
        _default_output_repo_id("local/handumi-demo-clean", "piper")
        == "local/handumi-demo-clean-piper-joints"
    )
    assert (
        _default_output_repo_id("local/handumi-demo-clean", "metal")
        == "local/handumi-demo-clean-metal-joints"
    )
    # A bare name keeps its namespace absent rather than inventing one.
    assert _default_output_repo_id("handumi-demo", "yam") == "handumi-demo-yam-joints"


def test_output_layout_names_the_plugin_vector() -> None:
    from handumi.dataset.external_layouts import BI_PIPER_FOLLOWER
    from handumi.scripts.export_dataset import default_output_name

    assert default_output_name("handumi-demo-clean-piper-joints", BI_PIPER_FOLLOWER) == (
        "handumi-demo-clean-bi_piper_follower"
    )
    assert default_output_name("handumi-demo-clean", BI_PIPER_FOLLOWER) == (
        "handumi-demo-clean-bi_piper_follower"
    )


def test_convert_writes_only_single_arm_canonical_layout() -> None:
    """公开转换接受单臂目标，旧插件布局改由独立导出命令处理。"""
    import pytest

    from handumi.scripts.conversion import build_parser

    parser = build_parser()
    assert parser.parse_args(["raw"]).embodiment == "rm75b"
    assert parser.parse_args(["raw", "--robot", "franka_emika_panda"]).embodiment == "franka_emika_panda"
    with pytest.raises(SystemExit):
        parser.parse_args(["raw", "--robot", "piper"])
    with pytest.raises(SystemExit):
        parser.parse_args(["raw", "--output-layout", "bi_piper_follower"])


def test_convert_defaults_to_twenty_mm_tcp_position_error() -> None:
    """转换默认允许 20 mm 的单帧 TCP 位置误差，并接受显式覆盖。"""
    from handumi.scripts.conversion import _resolve_cli_profile, build_parser

    parser = build_parser()
    options = ["outputs/umi-demo", "--robot", "rm75b"]
    args = parser.parse_args(options)
    _resolve_cli_profile(parser, args)
    assert args.max_ik_position_error_m == 0.02

    args = parser.parse_args([*options, "--max-ik-position-error-m", "0.01"])
    _resolve_cli_profile(parser, args)
    assert args.max_ik_position_error_m == 0.01
