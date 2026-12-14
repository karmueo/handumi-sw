"""准备混合 UMI 和 ROS2 回合的 LeRobot ACT 训练集。"""

from __future__ import annotations

import argparse
from pathlib import Path

from handumi.dataset.ros2_actions import ACTION_SOURCES


def build_parser() -> argparse.ArgumentParser:
    """声明两份 LeRobot 数据、动作来源、可选原始录制及训练集输出参数。"""
    parser = argparse.ArgumentParser(prog="handumi dataset prepare-act-mix", description=__doc__)
    parser.add_argument("--umi", required=True, type=Path, help="handumi convert 输出的 RM75B 关节数据集")
    parser.add_argument("--ros2", required=True, type=Path, help="ROS2 convert 输出的 LeRobot 数据集")
    parser.add_argument(
        "--action-source", choices=ACTION_SOURCES, default="command",
        help="ROS2 动作取下一拍完整指令（默认 command）或保留下一拍实测反馈（future_state）",
    )
    parser.add_argument(
        "--ros2-raw", type=Path,
        help="与 --ros2 对应的原始录制目录，command 模式必填，future_state 模式可选用于核对反馈",
    )
    parser.add_argument("--output", required=True, type=Path, help="新建 LeRobot 训练集目录")
    parser.add_argument("--repo-id", help="训练用的数据集标识，默认 local/<输出目录名>")
    return parser


def main() -> None:
    """执行本地训练集准备并输出训练入口需要的路径和标识。"""
    parser = build_parser()
    args = parser.parse_args()
    repo_id = args.repo_id if args.repo_id is not None else f"local/{args.output.resolve().name}"

    from av.error import FFmpegError

    from handumi.dataset.act_mix import prepare_act_mix

    try:
        result = prepare_act_mix(
            args.umi, args.ros2, args.ros2_raw, args.output, repo_id=repo_id, action_source=args.action_source,
        )
    except (FFmpegError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"ACT 训练集已保存到 {result}")
    print(f"训练参数 --dataset.repo_id={repo_id} --dataset.root={result} "
          "--dataset.image_transforms.enable=false --dataset.video_backend=pyav")


if __name__ == "__main__":
    main()
