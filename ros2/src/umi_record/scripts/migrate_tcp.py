"""用遥操端的 RM75B 正解为旧版原始录制原地补齐同帧 TCP，保留可恢复备份。"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from record_dataset import SAMPLE_SCHEMA, TCP_QUATERNION_ATOL, RecordDataset, _atomic_publish, _robot_vector

from handumi.dataset.ros2_actions import training_sample_count
from handumi.dataset.umi_raw import write_json

_INFO = Path("meta/info.json")
_REPORT = Path("meta/tcp_migration.json")
_TCP = {"actual_tcp", "target_tcp"}


def _digest(path: Path) -> str:
    """计算单个采样表或标定文件的 SHA-256。"""
    return sha256(path.read_bytes()).hexdigest()


def _fk(executable: Path, calibration: Path, joints: np.ndarray) -> np.ndarray:
    """批量输入七轴弧度，核对 SDK 返回的基座系米制 xyz 和单位四元数 xyzw。"""
    stream = io.StringIO()
    np.savetxt(stream, joints, fmt="%.17g")
    result = subprocess.run(
        [executable, calibration], input=stream.getvalue(), text=True, capture_output=True, check=False,
    )
    if result.returncode:
        raise ValueError(f"RM75B 正解失败：{result.stderr.strip()}")
    poses = np.loadtxt(io.StringIO(result.stdout), ndmin=2)
    if (poses.shape != joints.shape or not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, rtol=0, atol=TCP_QUATERNION_ATOL)):
        raise ValueError("正解帧数、位姿维度、数值或四元数范数无效")
    return poses


def _reconstruct(table: pa.Table, executable: Path, calibration: Path) -> pa.Table:
    """先按原表校验指令来源，再用同帧反馈和指令重建 TCP，仅明确标记的回位段保留空目标。"""
    stamps = table["stamp_ns"].to_numpy()
    if (not np.array_equal(table["frame_index"], np.arange(len(table)))
            or stamps[0] <= 0 or not np.all(np.diff(stamps) > 0)):
        raise ValueError("原始帧号或时间戳无效")
    images = table["image_stamp_ns"].to_numpy()
    if images[0] != stamps[0] or not np.all((images[1:] == stamps[1:]) | (images[1:] == stamps[:-1])):
        raise ValueError("相机图像来源时间戳无效")
    published = training_sample_count(table, "command")
    if "command_source" not in table.column_names:
        table = table.append_column("command_source", pa.array(["published"] * published))
    vectors = table["state"].to_pylist() + table["command"][:published].to_pylist()
    joints = np.stack([_robot_vector(vector)[:7] for vector in vectors])
    poses = _fk(executable, calibration, joints)
    table = table.append_column("actual_tcp", pa.array(poses[:len(table)].tolist(), type=pa.list_(pa.float64())))
    targets = poses[len(table):].tolist() + [None] * (len(table) - published)
    table = table.append_column("target_tcp", pa.array(targets, type=pa.list_(pa.float64())))
    if not table.schema.equals(SAMPLE_SCHEMA):
        raise ValueError("采样表列名、顺序或类型与录制端不一致")
    return table


def _sample(root: Path, index: int) -> Path:
    """定位已通过录制端编号校验的回合采样表。"""
    return root / "episodes" / f"{index:06d}" / "samples.parquet"


def _publish(root: Path, backup: Path, staged: Path, report: dict) -> None:
    """逐表原子替换，异常时从独立备份恢复本次替换的文件，清单最后发布。"""
    replaced = []
    try:
        for index in report["episodes"]:
            dest = _sample(root, index)
            hashes = report["hashes"][str(index)]
            current = _digest(dest)
            if current == hashes["after"]:
                continue
            if current != hashes["before"]:
                raise ValueError(f"采样表在迁移过程中被修改：{dest}")
            replaced.append(index)
            os.replace(_sample(staged, index), dest)
        write_json(root / _REPORT, report)
    except BaseException:
        for index in reversed(replaced):
            temp = _sample(staged, index)
            if temp.exists():
                # 替换操作本身失败时该表仍为原件，不应再次尝试覆盖它。
                continue
            shutil.copy2(_sample(backup, index), temp)
            os.replace(temp, _sample(root, index))
        raise


def _load_backup_report(
    root: Path, backup: Path, pending: list[int], calibration_sha256: str,
) -> dict:
    """恢复中断的迁移前，核对标定、数据集信息和各回合文件，返回原备份清单。"""
    report = json.loads((backup / _REPORT).read_text())
    if (report["calibration_sha256"] != calibration_sha256
            or (backup / _INFO).read_bytes() != (root / _INFO).read_bytes()
            or not set(pending).issubset(report["episodes"])):
        raise ValueError("已有备份与本次迁移不匹配")
    for index in report["episodes"]:
        hashes = report["hashes"][str(index)]
        if (_digest(_sample(backup, index)) != hashes["before"]
                or _digest(_sample(root, index)) not in (hashes["before"], hashes["after"])):
            raise ValueError(f"回合 {index:06d} 与迁移备份不匹配")
    return report


def _stage_episode(
    path: Path, staged: Path, index: int, executable: Path, calibration: Path,
) -> tuple[int, dict[str, str]]:
    """重建并回读临时采样表，返回帧数和迁移前后的文件摘要。"""
    dest = _sample(staged, index)
    dest.parent.mkdir(parents=True)
    try:
        table = pq.read_table(path)
        updated = _reconstruct(table, executable, calibration)
        pq.write_table(updated, dest, compression="snappy")
        if not pq.read_table(dest).equals(updated) or not updated.select(table.column_names).equals(table):
            raise ValueError("采样表回读校验失败")
    except Exception as exc:
        raise ValueError(f"回合 {index:06d} 迁移失败：{exc}") from exc
    hashes = {"before": _digest(path), "after": _digest(dest)}
    return len(table), hashes


def migrate(root: Path, executable: Path, calibration: Path, *, dry_run: bool = False) -> None:
    """独占原始目录，预计算并校验所有旧表，正式迁移时先发布备份再换表。"""
    root = root.expanduser().absolute()
    backup = root.with_name(f"{root.name}_backup_before_tcp")
    info = json.loads((root / _INFO).read_text())
    with RecordDataset(root, info["repo_id"], info["task"], resume=True) as dataset, TemporaryDirectory(
        prefix=f".{root.name}.tcp-", dir=root.parent,
    ) as work:
        pending = []
        for index in range(dataset.saved_episodes):
            path = _sample(root, index)
            if path.is_symlink():
                raise ValueError(f"拒绝替换符号链接：{path}")
            fields = _TCP.intersection(pq.read_schema(path).names)
            if not fields:
                pending.append(index)
            elif fields != _TCP:
                raise ValueError(f"{path} 仅有部分 TCP 列，拒绝覆盖")
        if not pending and ((root / _REPORT).exists() or not backup.exists()):
            print("所有回合均已包含 TCP，无需迁移")
            return
        if (root / _REPORT).exists() or backup.is_symlink():
            raise ValueError("已有迁移记录或备份路径异常，请检查数据集")
        staged = Path(work) / "new"
        original = Path(work) / "original"
        tool = Path(work) / "tool.yaml"
        shutil.copyfile(calibration, tool)
        report = {
            "schema_version": 1, "created_utc": datetime.now(UTC).isoformat(),
            "source": "RM75B SDK FK × T_end_tcp", "frame_id": "base_link",
            "actual_tcp": "state[t,:7]", "target_tcp": "command[t,:7] or null",
            "calibration_sha256": _digest(tool), "episodes": pending, "frames": 0, "hashes": {},
        }
        # 进程被强制终止时，已发布的备份清单用于识别原表和本次生成的表。
        recovering = backup.exists()
        if recovering:
            report = _load_backup_report(root, backup, pending, report["calibration_sha256"])
        else:
            (original / "meta").mkdir(parents=True)
            shutil.copy2(root / _INFO, original / _INFO)
        for index in pending:
            path = _sample(root, index)
            frames, hashes = _stage_episode(path, staged, index, executable, tool)
            if recovering:
                if hashes != report["hashes"][str(index)]:
                    raise ValueError(f"回合 {index:06d} 重建结果与备份清单不一致")
            else:
                copy = _sample(original, index)
                copy.parent.mkdir(parents=True)
                shutil.copy2(path, copy)
                if _digest(copy) != hashes["before"]:
                    raise ValueError(f"回合 {index:06d} 备份校验失败")
                report["hashes"][str(index)] = hashes
                report["frames"] += frames
        print(f"预检查通过，共 {len(report['episodes'])} 个迁移回合，{report['frames']} 帧")
        if dry_run:
            return
        if not recovering:
            write_json(original / _REPORT, report)
            _atomic_publish(original, backup)
        _publish(root, backup, staged, report)
        print(f"迁移完成，原始采样表和清单备份于 {backup}")


def main() -> None:
    """从已加载的遥操包读取正解程序及默认工具标定，执行原始录制迁移。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="已停止录制的 ROS 原始数据集")
    parser.add_argument("--dry-run", action="store_true", help="仅计算和校验，不发布备份或修改原始数据")
    parser.add_argument("--tcp-calibration", type=Path, help="覆盖遥操配置中的机器人 TCP 标定")
    args = parser.parse_args()
    prefix = Path(os.environ["UMI_TELEOP_PREFIX"])
    try:
        calibration = args.tcp_calibration
        if calibration is None:
            config = yaml.safe_load((prefix / "share/umi_teleop/config/teleop.yaml").read_text())
            calibration = Path(config["umi_teleop"]["ros__parameters"]["robot_tcp_calibration"])
        migrate(args.source, prefix / "lib/umi_teleop/tcp_fk", calibration.expanduser(), dry_run=args.dry_run)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
