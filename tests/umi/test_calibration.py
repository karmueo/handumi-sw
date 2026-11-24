"""验证独立 UMI 标定配置校验、实时摘要计算与时间标定失效规则。"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from handumi.calibration.umi import geometry_digest, verify
from handumi.scripts import calibrate_umi


def _minimal_config():
    """构造最小手写 UMI 配置字典（省略默认字段与几何摘要）。"""
    tracker_camera = np.eye(4)
    tracker_camera[0, 3] = -0.1
    tracker_tcp = np.eye(4)
    tracker_tcp[:3, 3] = [-0.1, 0.2, 0.0]
    return {
        "schema": "umi_calibration_v1",
        "camera_device": 0,
        "resolution": [640, 480],
        "intrinsics": [500, 500, 320, 240],
        "distortion": [0, 0, 0, 0],
        "tracker_camera": tracker_camera.tolist(),
        "tracker_tcp": tracker_tcp.tolist(),
        "gripper": {
            "min_marker_dist_mm": 40,
            "max_marker_dist_mm": 120,
            "marker_size_mm": 16,
            "dictionary_name": "DICT_4X4_50",
            "left_finger_tag_id": 0,
            "right_finger_tag_id": 1,
        },
    }


def test_manual_config_verifies_geometry_and_invalidates_stale_time():
    """手写配置无需预先计算摘要；几何变动后旧时间标定自动失效。"""
    raw = _minimal_config()
    checked = verify(raw, require_time=False)
    assert checked["fps"] == 30
    assert checked["fourcc"] == "MJPG"
    assert checked["time"] is None
    assert checked["geometry_digest"] == geometry_digest(raw)

    with pytest.raises(ValueError, match="时间标定"):
        verify(checked)

    checked["time"] = {
        "accepted": True,
        "offset_s": -0.02,
        "geometry_digest": checked["geometry_digest"],
    }
    verified = verify(checked)
    assert verified["time"]["offset_s"] == -0.02

    # 模拟用户修改硬件或几何参数，未重跑时间标定。
    verified["fps"] = 60
    with pytest.raises(ValueError, match="配置已变化"):
        verify(verified)

    # require_time=False（用于预检或重做时间标定）会清除过期时间结果。
    rechecked = verify(verified, require_time=False)
    assert rechecked["time"] is None
    assert rechecked["geometry_digest"] != checked["geometry_digest"]


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda cfg: cfg.update({"serial": "LHR-OLD"}), "serial"),
        (lambda cfg: cfg.update({"tracker_clock": "host_query_midpoint"}), "tracker_clock"),
        (lambda cfg: cfg.update({"camera_clock": "opencv_host_capture"}), "camera_clock"),
        (lambda cfg: cfg.update({"camera_device": "/dev/video0"}), "camera_device"),
        (lambda cfg: cfg.update({"camera_device": -1}), "camera_device"),
        (lambda cfg: cfg.update({"camera_device": True}), "camera_device"),
        (lambda cfg: cfg.update({"resolution": [640, -480]}), "resolution"),
        (lambda cfg: cfg.update({"fps": 0}), "fps"),
        (lambda cfg: cfg.update({"fourcc": "MJ"}), "fourcc"),
        (lambda cfg: cfg.update({"intrinsics": [0, 500, 320, 240]}), "fx"),
        (lambda cfg: cfg.update({"distortion": [0, 0, 0]}), "distortion"),
        (
            lambda cfg: cfg.update({"tracker_camera": [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}),
            "SO\\(3\\)",
        ),
        (
            lambda cfg: cfg["gripper"].pop("marker_size_mm"),
            "marker_size_mm",
        ),
        (
            lambda cfg: cfg["gripper"].update(
                {"crop_reference": {"left_x": 200, "top_y": 100, "right_x": 100, "bottom_y": 200}}
            ),
            "crop_reference",
        ),
    ],
)
def test_verify_rejects_invalid_manual_fields(mutator, message):
    """手写配置中的非法设备、相机、外参或夹爪字段均会被清晰拒绝。"""
    cfg = _minimal_config()
    mutator(cfg)
    with pytest.raises(ValueError, match=message):
        verify(cfg, require_time=False)


def test_example_template_is_valid_geometry_config():
    """仓库内提供的配置模板本身合法，可直接用于 --geometry-only 预检。"""
    template = Path("configs/calibration/umi/example.yaml")
    snapshot = verify(yaml.safe_load(template.read_text()), require_time=False)
    assert snapshot["schema"] == "umi_calibration_v1"
    assert snapshot["time"] is None


def test_cli_verify_geometry_only_and_full_verify(tmp_path, capsys):
    """CLI 支持 verify --geometry-only 预检，缺少时间标定时完整 verify 报错。"""
    calibration = tmp_path / "calibration.yaml"
    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError, match="example.yaml"):
        calibrate_umi.main(["verify", "--geometry-only", "--calibration", str(missing)])

    cfg = _minimal_config()
    calibration.write_text(yaml.safe_dump(cfg, sort_keys=False))

    calibrate_umi.main(["verify", "--geometry-only", "--calibration", str(calibration)])
    output = capsys.readouterr().out
    assert "ID=0" in output
    assert "几何与硬件配置检查通过" in output

    with pytest.raises(ValueError, match="时间标定"):
        calibrate_umi.main(["verify", "--calibration", str(calibration)])

    # 写入绑定时间结果后完整 verify 通过。
    digest_value = geometry_digest(cfg)
    cfg["geometry_digest"] = digest_value
    cfg["time"] = {"accepted": True, "offset_s": 0.015, "geometry_digest": digest_value}
    calibration.write_text(yaml.safe_dump(cfg, sort_keys=False))

    calibrate_umi.main(["verify", "--calibration", str(calibration)])
    assert "几何与时间标定绑定检查通过" in capsys.readouterr().out
