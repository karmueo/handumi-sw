"""纯 Python ROS2 XCDR1 序列化与 rosbag2 MCAP 目录写入器。"""

from __future__ import annotations

import json
import shutil
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import yaml
from mcap.writer import CompressionType, Writer

_CDR_ENCAPSULATION_LE = b"\x00\x01\x00\x00"  # XCDR1 小端封装头（无选项）。
_MAX_ROS2_TIME_NS = (1 << 63) - 1  # rosbag2 空包使用的默认起始时间戳哨兵值。

V4L2_METADATA_NAME = "handumi.v4l2"  # 按图像话题记录驱动实际返回的取戳点。

_SEPARATOR = "=" * 80

LIGHTHOUSE_TOPIC = "/tracker/lighthouse"
LIGHTHOUSE_SCHEMA_NAME = "std_msgs/msg/String"

POSE_STAMPED_SCHEMA_NAME = "geometry_msgs/msg/PoseStamped"
POSE_STAMPED_SCHEMA_TEXT = "\n".join(
    [
        "std_msgs/Header header",
        "Pose pose",
        "",
        _SEPARATOR,
        "MSG: geometry_msgs/Pose",
        "Point position",
        "Quaternion orientation",
        "",
        _SEPARATOR,
        "MSG: geometry_msgs/Point",
        "float64 x",
        "float64 y",
        "float64 z",
        "",
        _SEPARATOR,
        "MSG: geometry_msgs/Quaternion",
        "float64 x 0",
        "float64 y 0",
        "float64 z 0",
        "float64 w 1",
        "",
        _SEPARATOR,
        "MSG: std_msgs/Header",
        "builtin_interfaces/Time stamp",
        "string frame_id",
        "",
        _SEPARATOR,
        "MSG: builtin_interfaces/Time",
        "int32 sec",
        "uint32 nanosec",
        "",
    ]
)

COMPRESSED_IMAGE_SCHEMA_NAME = "sensor_msgs/msg/CompressedImage"
COMPRESSED_IMAGE_SCHEMA_TEXT = "\n".join(
    [
        "std_msgs/Header header",
        "string format",
        "uint8[] data",
        "",
        _SEPARATOR,
        "MSG: std_msgs/Header",
        "builtin_interfaces/Time stamp",
        "string frame_id",
        "",
        _SEPARATOR,
        "MSG: builtin_interfaces/Time",
        "int32 sec",
        "uint32 nanosec",
        "",
    ]
)


def _split_ros_time(stamp_ns: int) -> tuple[int, int]:
    """将纳秒时间戳拆分为 ROS2 ``builtin_interfaces/Time`` 的 (sec, nanosec)。"""
    if stamp_ns < 0:
        raise ValueError(f"时间戳不能为负：{stamp_ns}")
    sec, nanosec = divmod(int(stamp_ns), 1_000_000_000)
    if sec > 0x7FFFFFFF:
        raise ValueError(f"秒级时间戳超出 int32 范围：{sec}")
    return sec, nanosec


class _CdrBuffer:
    """按 ROS2 XCDR1 小端规则进行字节对齐与打包的轻量缓冲区。"""

    def __init__(self) -> None:
        self._buf = bytearray(_CDR_ENCAPSULATION_LE)  # 预置 4 字节 CDR 封装头。

    def _align(self, alignment: int) -> None:
        """按相对封装头之后的偏移量填充零字节以对齐到 ``alignment``。"""
        payload_offset = len(self._buf) - 4
        remainder = payload_offset % alignment
        if remainder:
            self._buf.extend(b"\x00" * (alignment - remainder))

    def write_time(self, stamp_ns: int) -> None:
        """写入 ``builtin_interfaces/Time``（4 字节对齐）。"""
        sec, nanosec = _split_ros_time(stamp_ns)
        self._align(4)
        self._buf.extend(struct.pack("<iI", sec, nanosec))

    def write_string(self, value: str) -> None:
        """写入含 NUL 终止符的 UTF-8 字符串（4 字节对齐长度前缀）。"""
        encoded = value.encode("utf-8")
        self._align(4)
        self._buf.extend(struct.pack("<I", len(encoded) + 1))
        self._buf.extend(encoded)
        self._buf.append(0)

    def write_uint8_sequence(self, data: bytes) -> None:
        """写入 ``uint8[]`` 字节序列（4 字节对齐长度前缀）。"""
        self._align(4)
        self._buf.extend(struct.pack("<I", len(data)))
        self._buf.extend(data)

    def write_float64_tuple(self, values: Sequence[float]) -> None:
        """写入连续的 ``float64`` 字段（8 字节对齐）。"""
        self._align(8)
        self._buf.extend(struct.pack(f"<{len(values)}d", *values))

    def to_bytes(self) -> bytes:
        """返回完整 CDR 字节串。"""
        return bytes(self._buf)


def encode_compressed_image(
    stamp_ns: int,
    frame_id: str,
    fmt: str,
    data: bytes,
) -> bytes:
    """将压缩图像参数编码为 ROS2 ``sensor_msgs/msg/CompressedImage`` CDR 字节流。

    Args:
        stamp_ns: 采集时间戳（纳秒）。
        frame_id: 相机坐标系名称。
        fmt: 图像压缩格式（如 ``"jpeg"``）。
        data: 压缩后的图像二进制字节流。

    Returns:
        包含 4 字节 XCDR1 封装头的完整消息字节串。
    """
    cdr = _CdrBuffer()
    cdr.write_time(stamp_ns)
    cdr.write_string(frame_id)
    cdr.write_string(fmt)
    cdr.write_uint8_sequence(data)
    return cdr.to_bytes()


def decode_compressed_image(payload: bytes) -> tuple[str, bytes]:
    """解码 ROS2 XCDR1 小端 ``sensor_msgs/msg/CompressedImage`` 字节流。

    Args:
        payload: 包含 4 字节 XCDR1 封装头的 CDR 消息字节串。

    Returns:
        二元组 ``(format_str, image_bytes)``，分别为压缩格式名与原始图像字节串。

    Raises:
        ValueError: CDR 头部或字段长度无效、消息截断时抛出。
    """
    if len(payload) < 16:
        raise ValueError("CompressedImage CDR 消息长度不足")
    if payload[0] != 0x00 or payload[1] != 0x01:
        raise ValueError(f"仅支持小端 XCDR1 封装头，当前为 {payload[:4].hex()}")

    offset = 4  # 跳过 4 字节封装头。

    def _align4(pos: int) -> int:
        rem = (pos - 4) % 4
        return pos + (4 - rem if rem else 0)

    def _read_u32(pos: int) -> tuple[int, int]:
        pos = _align4(pos)
        if pos + 4 > len(payload):
            raise ValueError("CompressedImage CDR 数据意外截断")
        return struct.unpack_from("<I", payload, pos)[0], pos + 4

    # 跳过 builtin_interfaces/Time (int32 sec + uint32 nanosec)。
    offset = _align4(offset) + 8
    # 跳过 header.frame_id 字符串（长度含 NUL 终止符）。
    frame_id_len, offset = _read_u32(offset)
    if offset + frame_id_len > len(payload):
        raise ValueError("CompressedImage header.frame_id 长度超出消息边界")
    offset += frame_id_len
    # 读取 format 字符串。
    fmt_len, offset = _read_u32(offset)
    if offset + fmt_len > len(payload):
        raise ValueError("CompressedImage format 长度超出消息边界")
    fmt_raw = payload[offset : offset + fmt_len]
    fmt = fmt_raw.rstrip(b"\x00").decode("utf-8", errors="replace")
    offset += fmt_len
    # 读取 uint8[] data。
    data_len, offset = _read_u32(offset)
    if offset + data_len > len(payload):
        raise ValueError("CompressedImage 图像负载长度超出消息边界")
    return fmt, payload[offset : offset + data_len]


def encode_pose_stamped(
    stamp_ns: int,
    frame_id: str,
    pose7: Sequence[float],
) -> bytes:
    """将 7 维位姿 ``[x, y, z, qx, qy, qz, qw]`` 编码为 ``geometry_msgs/msg/PoseStamped`` CDR 字节流。

    Args:
        stamp_ns: 采样时间戳（纳秒）。
        frame_id: 参考世界坐标系名称。
        pose7: 位置与 xyzw 四元数共 7 个浮点数。

    Returns:
        包含 4 字节 XCDR1 封装头的完整消息字节串。
    """
    if len(pose7) != 7:
        raise ValueError(f"pose7 长度必须为 7，当前为 {len(pose7)}")
    values = [float(v) for v in pose7]
    cdr = _CdrBuffer()
    cdr.write_time(stamp_ns)
    cdr.write_string(frame_id)
    cdr.write_float64_tuple(values)
    return cdr.to_bytes()


@dataclass(frozen=True)
class BagSummary:
    """已完成写入的 rosbag2 MCAP 目录汇总信息。"""

    output_dir: Path
    mcap_path: Path
    metadata_path: Path
    image_count: int
    pose_count: int
    total_count: int
    start_time_ns: int | None
    end_time_ns: int | None
    duration_ns: int
    lighthouse_count: int = 0


def validate_bag_topics(image_topic: str, pose_topic: str, *, lighthouse: bool) -> None:
    """在采集或建包前检查话题名称，启用基站诊断时保留其专用话题。"""
    if not image_topic.strip() or not pose_topic.strip():
        raise ValueError("topic 名称不能为空")
    if image_topic == pose_topic:
        raise ValueError("图像 topic 与位姿 topic 不能相同")
    if lighthouse and LIGHTHOUSE_TOPIC in (image_topic, pose_topic):
        raise ValueError(f"图像或位姿 topic 与诊断话题 {LIGHTHOUSE_TOPIC} 冲突")


def validate_bag_directory(output_dir: Path, *, overwrite: bool) -> bool:
    """校验 rosbag2 目标路径安全性与可写性，返回是否需要清理已有非空目录。"""
    if output_dir.is_symlink():
        raise ValueError(f"输出路径不能为符号链接：{output_dir}")
    resolved = output_dir.resolve()
    protected = {
        Path.home().resolve(),
        Path.cwd().resolve(),
        *Path.cwd().resolve().parents,
    }
    if resolved == Path(resolved.anchor) or resolved in protected:
        raise ValueError(f"拒绝写入受保护的系统或工作目录：{output_dir}")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"输出路径已存在且不是目录：{output_dir}")
        has_contents = any(output_dir.iterdir())
        if has_contents and not overwrite:
            raise FileExistsError(
                f"输出目录已存在且非空：{output_dir}。请更换路径或使用 --overwrite。"
            )
        return has_contents
    return False


def _prepare_bag_directory(output_dir: Path, *, overwrite: bool) -> None:
    """校验输出目录安全性并准备空目录；拒绝覆盖危险路径或非空未授权目录。"""
    has_contents = validate_bag_directory(output_dir, overwrite=overwrite)
    if has_contents and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


class Ros2McapBagWriter:
    """写入包含 ``.mcap`` 与 ``metadata.yaml`` 的标准 ROS2 rosbag2 目录。"""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        image_topic: str = "/camera/image_raw/compressed",
        pose_topic: str = "/tracker/pose",
        overwrite: bool = False,
        lighthouse: bool = False,
    ) -> None:
        """初始化输出目录、打开 MCAP 文件并注册 ROS2 schema 与 topic。

        Args:
            output_dir: rosbag2 目标目录路径。
            image_topic: 压缩图像 topic 名称。
            pose_topic: Tracker 位姿 topic 名称。
            overwrite: 若目标目录已存在且非空，是否删除后重建。
            lighthouse: 是否注册基站诊断话题。
        """
        validate_bag_topics(image_topic, pose_topic, lighthouse=lighthouse)

        self.output_dir = Path(output_dir)
        self.image_topic = image_topic
        self.pose_topic = pose_topic
        _prepare_bag_directory(self.output_dir, overwrite=overwrite)

        bag_name = self.output_dir.name or "rosbag2"
        self.mcap_path = self.output_dir / f"{bag_name}_0.mcap"
        self.metadata_path = self.output_dir / "metadata.yaml"

        self._stream: IO[bytes] | None = open(self.mcap_path, "wb")
        self._writer: Writer | None = Writer(
            self._stream, compression=CompressionType.NONE
        )
        self._writer.start(profile="ros2", library="handumi")

        image_schema_id = self._writer.register_schema(
            name=COMPRESSED_IMAGE_SCHEMA_NAME,
            encoding="ros2msg",
            data=COMPRESSED_IMAGE_SCHEMA_TEXT.encode("utf-8"),
        )
        pose_schema_id = self._writer.register_schema(
            name=POSE_STAMPED_SCHEMA_NAME,
            encoding="ros2msg",
            data=POSE_STAMPED_SCHEMA_TEXT.encode("utf-8"),
        )

        self._image_channel_id = self._writer.register_channel(
            topic=self.image_topic,
            message_encoding="cdr",
            schema_id=image_schema_id,
            metadata={"offered_qos_profiles": ""},
        )
        self._pose_channel_id = self._writer.register_channel(
            topic=self.pose_topic,
            message_encoding="cdr",
            schema_id=pose_schema_id,
            metadata={"offered_qos_profiles": ""},
        )

        self._light_channel_id = None
        self._light_count = 0
        if lighthouse:
            schema = self._writer.register_schema(
                name=LIGHTHOUSE_SCHEMA_NAME, encoding="ros2msg", data=b"string data\n"
            )
            self._light_channel_id = self._writer.register_channel(
                topic=LIGHTHOUSE_TOPIC, message_encoding="cdr", schema_id=schema,
                metadata={"offered_qos_profiles": ""},
            )

        self._image_count = 0
        self._pose_count = 0
        self._sequence = 0  # MCAP 全局单调递增消息序号。
        self._start_time_ns: int | None = None
        self._end_time_ns: int | None = None
        self._closed = False
        self._summary: BagSummary | None = None
        self._close_error: BaseException | None = None

    def __enter__(self) -> Ros2McapBagWriter:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _record_time(self, log_time_ns: int) -> None:
        """更新当前 bag 的最早和最晚消息时间戳。"""
        if self._start_time_ns is None or log_time_ns < self._start_time_ns:
            self._start_time_ns = log_time_ns
        if self._end_time_ns is None or log_time_ns > self._end_time_ns:
            self._end_time_ns = log_time_ns

    def write_timestamp_source(self, source: str) -> None:
        """将图像话题与驱动确认的取戳点写入 MCAP，在首条图像消息前调用一次。"""
        if self._closed or self._writer is None:
            raise RuntimeError("Ros2McapBagWriter 已关闭")
        if source not in ("eof", "soe"):
            raise ValueError(f"相机未提供有效的 V4L2 驱动取戳点：{source!r}")
        self._writer.add_metadata(
            V4L2_METADATA_NAME, {"image_topic": self.image_topic, "timestamp_source": source}
        )

    def write_compressed_image(
        self,
        stamp_ns: int,
        frame_id: str,
        data: bytes,
        fmt: str = "jpeg",
        *,
        log_time_ns: int | None = None,
    ) -> None:
        """向 MCAP 写入一条 ``sensor_msgs/msg/CompressedImage`` 消息。"""
        if self._closed or self._writer is None:
            raise RuntimeError("Ros2McapBagWriter 已关闭")
        effective_log_ns = int(stamp_ns if log_time_ns is None else log_time_ns)
        payload = encode_compressed_image(stamp_ns, frame_id, fmt, data)
        self._sequence += 1
        self._writer.add_message(
            channel_id=self._image_channel_id,
            log_time=effective_log_ns,
            publish_time=int(stamp_ns),
            sequence=self._sequence,
            data=payload,
        )
        self._image_count += 1
        self._record_time(effective_log_ns)

    def write_lighthouse(self, diagnostics: dict) -> None:
        """用窗口末尾的 Unix 纳秒时间写入一条 ROS2 String，内容为标准 JSON。"""
        if self._closed or self._writer is None:
            raise RuntimeError("Ros2McapBagWriter 已关闭")
        if self._light_channel_id is None:
            raise RuntimeError("未启用 Lighthouse 诊断话题")
        stamp_ns = diagnostics["end_ns"]
        cdr = _CdrBuffer()
        cdr.write_string(json.dumps(diagnostics, allow_nan=False, separators=(",", ":")))
        self._sequence += 1
        self._writer.add_message(
            channel_id=self._light_channel_id, log_time=stamp_ns, publish_time=stamp_ns,
            sequence=self._sequence, data=cdr.to_bytes(),
        )
        self._light_count += 1
        self._record_time(stamp_ns)

    def write_pose_stamped(
        self,
        stamp_ns: int,
        frame_id: str,
        pose7: Sequence[float],
        *,
        log_time_ns: int | None = None,
    ) -> None:
        """向 MCAP 写入一条 ``geometry_msgs/msg/PoseStamped`` 消息。"""
        if self._closed or self._writer is None:
            raise RuntimeError("Ros2McapBagWriter 已关闭")
        effective_log_ns = int(stamp_ns if log_time_ns is None else log_time_ns)
        payload = encode_pose_stamped(stamp_ns, frame_id, pose7)
        self._sequence += 1
        self._writer.add_message(
            channel_id=self._pose_channel_id,
            log_time=effective_log_ns,
            publish_time=int(stamp_ns),
            sequence=self._sequence,
            data=payload,
        )
        self._pose_count += 1
        self._record_time(effective_log_ns)

    def close(self) -> BagSummary:
        """完成 MCAP 索引写入、关闭文件流并生成 ``metadata.yaml``（幂等）。"""
        if self._closed:
            if self._summary is not None:
                return self._summary
            raise RuntimeError(
                "Ros2McapBagWriter 先前关闭失败，无法生成汇总"
            ) from self._close_error

        self._closed = True
        try:
            try:
                if self._writer is not None:
                    self._writer.finish()
            finally:
                self._writer = None
                if self._stream is not None:
                    self._stream.close()
                    self._stream = None

            total_count = self._image_count + self._pose_count + self._light_count
            if self._start_time_ns is not None and self._end_time_ns is not None:
                meta_start_ns = self._start_time_ns
                duration_ns = max(0, self._end_time_ns - self._start_time_ns)
            else:
                meta_start_ns = _MAX_ROS2_TIME_NS
                duration_ns = 0

            topics = [
                (self.image_topic, COMPRESSED_IMAGE_SCHEMA_NAME, self._image_count),
                (self.pose_topic, POSE_STAMPED_SCHEMA_NAME, self._pose_count),
            ]
            if self._light_channel_id is not None:
                topics.append((LIGHTHOUSE_TOPIC, LIGHTHOUSE_SCHEMA_NAME, self._light_count))
            metadata = {
                "rosbag2_bagfile_information": {
                    "version": 5,
                    "storage_identifier": "mcap",
                    "duration": {"nanoseconds": duration_ns},
                    "starting_time": {"nanoseconds_since_epoch": meta_start_ns},
                    "message_count": total_count,
                    "topics_with_message_count": [
                        {
                            "topic_metadata": {
                                "name": name,
                                "type": schema,
                                "serialization_format": "cdr",
                                "offered_qos_profiles": "",
                            },
                            "message_count": count,
                        }
                        for name, schema, count in topics
                    ],
                    "compression_format": "",
                    "compression_mode": "",
                    "relative_file_paths": [self.mcap_path.name],
                    "files": [
                        {
                            "path": self.mcap_path.name,
                            "starting_time": {"nanoseconds_since_epoch": meta_start_ns},
                            "duration": {"nanoseconds": duration_ns},
                            "message_count": total_count,
                        }
                    ],
                }
            }
            self.metadata_path.write_text(
                yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8"
            )

            self._summary = BagSummary(
                output_dir=self.output_dir,
                mcap_path=self.mcap_path,
                metadata_path=self.metadata_path,
                image_count=self._image_count,
                pose_count=self._pose_count,
                lighthouse_count=self._light_count,
                total_count=total_count,
                start_time_ns=self._start_time_ns,
                end_time_ns=self._end_time_ns,
                duration_ns=duration_ns,
            )
            return self._summary
        except BaseException as exc:
            self._close_error = exc
            raise
