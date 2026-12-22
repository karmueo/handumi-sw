"""验证 handumi mcap 的手动相机参数解析、应用顺序与回读检查。"""

import errno
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from handumi.cameras import v4l2
from handumi.scripts import record_mcap


def _camera(tmp_path: Path, **fields: int) -> v4l2.V4L2MjpegCameraDevice:
    """从临时多相机配置中选取腕部相机，以空设备替代真实硬件。"""
    rig = tmp_path / "rig.yaml"
    rig.write_text(yaml.safe_dump({"cameras": {
        "other": {"index_or_path": 0, "gain": 50},
        "wrist": {"index_or_path": "/dev/null", **fields},
    }}))
    args = record_mcap.build_parser().parse_args(["--rig-config", str(rig), "--camera", "wrist"])
    return record_mcap._create_default_camera(record_mcap.resolve_capture_settings(args))


@pytest.mark.parametrize("autogain", [True, False])
def test_mcap_controls_before_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, autogain: bool,
) -> None:
    """设置视频模式后先关自动控制再写手动值，在分配缓冲前核对所有参数。"""
    camera = _camera(tmp_path, exposure_us=5000, gain=0, white_balance_k=4500)
    writes = {}
    reads = []

    def ioctl(fd, number, data, direction=3):
        """模拟驱动，记录控制调用并在请求缓冲时结束测试。"""
        if number == 0:
            data[21] = 0x04000001
        elif number in (5, 22):
            assert not writes
        elif number == 27:
            if data.id == 0x980912 and not autogain:
                raise OSError(errno.EINVAL, "unsupported")
            if writes:
                reads.append(data.id)
                data.value = writes[data.id]
        elif number == 28:
            writes[data.id] = data.value
        else:
            assert number == 8
            raise OSError("缓冲分配")

    monkeypatch.setattr(v4l2, "_ioctl", ioctl)
    with pytest.raises(OSError, match="缓冲分配"):
        camera.connect()
    expected = [(0x9A0901, 1)]
    if autogain:
        expected.append((0x980912, 0))
    expected.extend([(0x98090C, 0), (0x9A0902, 50), (0x980913, 0), (0x98091A, 4500)])
    assert list(writes.items()) == expected
    assert reads == list(writes)
    assert camera.status == "closed"


def test_mcap_legacy_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """旧配置不读写手动控件，也不继承其他相机的增益。"""
    ioctl = Mock()
    monkeypatch.setattr(v4l2, "_ioctl", ioctl)
    _camera(tmp_path).controls.apply(0)
    ioctl.assert_not_called()


@pytest.mark.parametrize("field,value", [
    ("exposure_us", 0), ("exposure_us", 1234), ("exposure_us", 34000),
    ("gain", -1), ("gain", True), ("white_balance_k", 0),
])
def test_mcap_invalid_control(tmp_path: Path, field: str, value: int) -> None:
    """连接前拒绝非法参数和超过单帧周期的曝光时间。"""
    with pytest.raises(ValueError, match=field):
        _camera(tmp_path, **{field: value})


@pytest.mark.parametrize("failure", ["write", "read", "clamp"])
def test_mcap_control_failure(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """驱动拒绝写入、读取失败或静默截断时均报告参数名。"""
    def ioctl(fd, number, data):
        """模拟仅支持较低白平衡色温的驱动。"""
        if data.id == 0x98091A:
            if (failure, number) in {("write", 28), ("read", 27)}:
                raise OSError("设备错误")
            data.value = 4000

    monkeypatch.setattr(v4l2, "_ioctl", ioctl)
    with pytest.raises(OSError, match="white_balance_k"):
        v4l2.V4L2Controls(white_balance_k=4500).apply(0)
