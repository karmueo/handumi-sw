"""验证独立 UMI 标定配置校验、手动编辑兼容性与向后兼容规则。"""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from handumi.calibration.umi import verify
from handumi.scripts import calibrate_import, calibrate_umi, cli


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


def test_manual_config_verifies_and_allows_manual_edits():
    """手写配置无需摘要；手动修改参数或携带历史残留摘要均可通过校验且不落盘摘要。"""
    raw = _minimal_config()
    checked = verify(raw, require_time=False)
    assert checked["fps"] == 30
    assert checked["fourcc"] == "MJPG"
    assert checked["time"] is None
    assert "geometry_digest" not in checked

    with pytest.raises(ValueError, match="时间标定"):
        verify(checked)

    checked["time"] = {
        "accepted": True,
        "offset_s": -0.02,
    }
    verified = verify(checked)
    assert verified["time"]["offset_s"] == -0.02
    assert "geometry_digest" not in verified

    # 模拟用户手动修改硬件或几何参数，无需重跑时间标定即可通过校验。
    verified["fps"] = 60
    verified["camera_device"] = 2
    reverified = verify(verified)
    assert reverified["fps"] == 60
    assert reverified["camera_device"] == 2
    assert reverified["time"]["offset_s"] == -0.02
    assert "geometry_digest" not in reverified

    # 支持稳定 V4L2 设备路径字符串（并自动去除首尾空白）。
    by_path = "/dev/v4l/by-path/platform-3610000.usb-usb-0:4.2:1.0-video-index0"
    reverified["camera_device"] = f" {by_path} "
    path_verified = verify(reverified)
    assert path_verified["camera_device"] == by_path

    # 兼容历史配置文件中残留的顶层 geometry_digest 与 time.geometry_digest，且返回时自动剔除。
    legacy = {
        **reverified,
        "geometry_digest": "legacy_stale_digest",
        "time": {
            "accepted": True,
            "offset_s": -0.02,
            "geometry_digest": "legacy_stale_digest",
        },
    }
    compat = verify(legacy)
    assert "geometry_digest" not in compat
    assert "geometry_digest" not in compat["time"]
    assert compat["time"]["offset_s"] == -0.02


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda cfg: cfg.update({"serial": "LHR-OLD"}), "serial"),
        (lambda cfg: cfg.update({"tracker_clock": "host_query_midpoint"}), "tracker_clock"),
        (lambda cfg: cfg.update({"camera_clock": "opencv_host_capture"}), "camera_clock"),
        (lambda cfg: cfg.update({"camera_device": ""}), "camera_device"),
        (lambda cfg: cfg.update({"camera_device": "   "}), "camera_device"),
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

    # 写入有效时间结果后完整 verify 通过。
    cfg["time"] = {"accepted": True, "offset_s": 0.015}
    calibration.write_text(yaml.safe_dump(cfg, sort_keys=False))

    calibrate_umi.main(["verify", "--calibration", str(calibration)])
    assert "几何与时间标定检查通过" in capsys.readouterr().out


def test_cli_import_tracker_camera_updates_and_binds_calibration(tmp_path, capsys):
    """import-tracker-camera 导入外部外参与时间偏移，随后完整 verify 通过且不写回摘要。"""
    calibration = tmp_path / "calibration.yaml"
    external_file = tmp_path / "tracker_camera.yaml"
    cfg = _minimal_config()
    calibration.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # 构造绕 X 轴旋转 -90 度的合法 SE(3) 外参矩阵与负时间偏移。
    external_matrix = [
        [1.0, 0.0, 0.0, -0.002],
        [0.0, 0.0, 1.0, 0.017],
        [0.0, -1.0, 0.0, -0.08],
        [0.0, 0.0, 0.0, 1.0],
    ]
    external_offset_s = -0.03989445959796174
    external_file.write_text(
        yaml.safe_dump(
            {"tracker_camera": external_matrix, "time": external_offset_s},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    calibrate_umi.main(
        [
            "import-tracker-camera",
            "--input",
            str(external_file),
            "--calibration",
            str(calibration),
        ]
    )
    out = capsys.readouterr().out
    assert "external" in out
    assert "自动求逆" in out
    assert "完整 UMI 标定配置校验通过" in out

    saved = yaml.safe_load(calibration.read_text(encoding="utf-8"))
    assert np.allclose(saved["tracker_camera"], np.linalg.inv(external_matrix))
    assert "geometry_digest" not in saved
    assert saved["time"]["accepted"] is True
    assert saved["time"]["acceptance"] == "external"
    assert saved["time"]["offset_s"] == pytest.approx(external_offset_s)
    assert "geometry_digest" not in saved["time"]

    calibrate_umi.main(["verify", "--calibration", str(calibration)])
    assert "几何与时间标定检查通过" in capsys.readouterr().out

    # 手动修改几何或设备项后无需重新导入即可通过 verify。
    saved["fps"] = 60
    calibration.write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
    calibrate_umi.main(["verify", "--calibration", str(calibration)])
    assert "几何与时间标定检查通过" in capsys.readouterr().out


def test_cli_import_tracker_camera_no_invert_and_invalid_flag(tmp_path, capsys):
    """传入 --no-invert 时保留原外参矩阵；非支持子命令使用 --no-invert 会报错退出。"""
    calibration = tmp_path / "calibration.yaml"
    external_file = tmp_path / "tracker_camera.yaml"
    cfg = _minimal_config()
    calibration.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    external_matrix = [
        [1.0, 0.0, 0.0, 0.001],
        [0.0, 0.0, -1.0, -0.080],
        [0.0, 1.0, 0.0, -0.015],
        [0.0, 0.0, 0.0, 1.0],
    ]
    external_file.write_text(
        yaml.safe_dump(
            {"tracker_camera": external_matrix, "time": -0.02},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    calibrate_umi.main(
        [
            "import-tracker-camera",
            "--input",
            str(external_file),
            "--calibration",
            str(calibration),
            "--no-invert",
        ]
    )
    out = capsys.readouterr().out
    assert "--no-invert" in out
    saved = yaml.safe_load(calibration.read_text(encoding="utf-8"))
    assert np.allclose(saved["tracker_camera"], external_matrix)

    with pytest.raises(SystemExit):
        calibrate_umi.main(["verify", "--no-invert", "--calibration", str(calibration)])


@pytest.mark.parametrize(
    ("payload", "exc_type", "message"),
    [
        (None, ValueError, "映射对象"),
        ({"time": -0.01}, ValueError, "tracker_camera"),
        ({"tracker_camera": np.eye(4).tolist()}, ValueError, "time"),
        (
            {
                "tracker_camera": [
                    [2, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ],
                "time": -0.01,
            },
            ValueError,
            "SO\\(3\\)",
        ),
        ({"tracker_camera": np.eye(4).tolist(), "time": True}, ValueError, "有限数值"),
        ({"tracker_camera": np.eye(4).tolist(), "time": "bad"}, ValueError, "有限数值"),
        ({"tracker_camera": np.eye(4).tolist(), "time": float("nan")}, ValueError, "有限数值"),
    ],
)
def test_cli_import_tracker_camera_rejects_invalid_external_file(
    tmp_path, payload, exc_type, message
):
    """外部 tracker_camera.yaml 非法时拒绝导入且不破坏原 calibration.yaml。"""
    calibration = tmp_path / "calibration.yaml"
    external_file = tmp_path / "tracker_camera.yaml"
    original_text = yaml.safe_dump(_minimal_config(), sort_keys=False)
    calibration.write_text(original_text, encoding="utf-8")
    external_file.write_text(
        "" if payload is None else yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(exc_type, match=message):
        calibrate_umi.main(
            [
                "import-tracker-camera",
                "--input",
                str(external_file),
                "--calibration",
                str(calibration),
            ]
        )
    assert calibration.read_text(encoding="utf-8") == original_text


def test_cli_import_tracker_camera_missing_source_raises(tmp_path):
    """外部标定文件不存在时报错提示。"""
    calibration = tmp_path / "calibration.yaml"
    calibration.write_text(yaml.safe_dump(_minimal_config(), sort_keys=False), encoding="utf-8")
    missing = tmp_path / "missing_tracker_camera.yaml"

    with pytest.raises(FileNotFoundError, match="外部外参与时间标定文件"):
        calibrate_umi.main(
            [
                "import-tracker-camera",
                "--input",
                str(missing),
                "--calibration",
                str(calibration),
            ]
        )


def test_cli_calibrate_import_updates_intrinsics_distortion_and_resolution(tmp_path, capsys):
    """handumi calibrate import 导入 cam0 鱼眼内参、畸变与分辨率并保留有效时间偏移。"""
    calibration = tmp_path / "calibration.yaml"
    calib_file = tmp_path / "calib.yaml"

    cfg = _minimal_config()
    cfg["time"] = {
        "accepted": True,
        "acceptance": "external",
        "offset_s": -0.02,
    }
    calibration.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    calib_payload = {
        "cam0": {
            "intrinsics": [601.35, 601.20, 908.37, 533.27],
            "distortion_model": "fisheye",
            "distortion_coeffs": [0.2266, 0.5028, -0.4819, 0.1765],
            "resolution": [1920, 1080],
        }
    }
    calib_file.write_text(yaml.safe_dump(calib_payload, sort_keys=False), encoding="utf-8")

    cli.main(
        [
            "calibrate",
            "import",
            "--input",
            str(calib_file),
            "--calibration",
            str(calibration),
        ]
    )
    out = capsys.readouterr().out
    assert "节点：cam0" in out
    assert "几何与硬件配置校验通过" in out

    saved = yaml.safe_load(calibration.read_text(encoding="utf-8"))
    assert saved["intrinsics"] == pytest.approx([601.35, 601.20, 908.37, 533.27])
    assert saved["distortion"] == pytest.approx([0.2266, 0.5028, -0.4819, 0.1765])
    assert saved["resolution"] == [1920, 1080]
    assert saved["time"]["accepted"] is True
    assert saved["time"]["offset_s"] == pytest.approx(-0.02)
    assert "geometry_digest" not in saved

    calibrate_umi.main(["verify", "--geometry-only", "--calibration", str(calibration)])
    assert "几何与硬件配置检查通过" in capsys.readouterr().out
    calibrate_umi.main(["verify", "--calibration", str(calibration)])
    assert "几何与时间标定检查通过" in capsys.readouterr().out


def test_cli_calibrate_import_supports_camera_key_flat_json_and_optional_resolution(
    tmp_path, capsys
):
    """支持 --camera-key、JSON 输入、顶层扁平结构以及省略 resolution 时保留原值。"""
    calibration = tmp_path / "calibration.yaml"
    cfg = _minimal_config()
    cfg["resolution"] = [1280, 720]
    calibration.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # 1) JSON + 自定义 --camera-key + 省略 resolution（保留原值 1280x720）
    json_calib = tmp_path / "calib.json"
    json_calib.write_text(
        json.dumps(
            {
                "cam1": {
                    "intrinsics": [520.0, 521.0, 640.0, 360.0],
                    "distortion_model": "equidistant",
                    "distortion_coeffs": [0.1, -0.05, 0.01, -0.002],
                }
            }
        ),
        encoding="utf-8",
    )
    calibrate_import.main(
        [
            str(json_calib),
            "--camera-key",
            "cam1",
            "--calibration",
            str(calibration),
        ]
    )
    out = capsys.readouterr().out
    assert "节点：cam1" in out
    assert "保留原配置" in out
    saved = yaml.safe_load(calibration.read_text(encoding="utf-8"))
    assert saved["resolution"] == [1280, 720]
    assert saved["intrinsics"] == pytest.approx([520.0, 521.0, 640.0, 360.0])
    assert saved["distortion"] == pytest.approx([0.1, -0.05, 0.01, -0.002])

    # 2) 顶层扁平结构 + distortion 别名字段
    flat_calib = tmp_path / "flat.yaml"
    flat_calib.write_text(
        yaml.safe_dump(
            {
                "intrinsics": [610.0, 610.0, 960.0, 540.0],
                "distortion": [0.01, 0.02, 0.03, 0.04],
                "resolution": [1920, 1080],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    calibrate_import.main(["--input", str(flat_calib), "--calibration", str(calibration)])
    saved_flat = yaml.safe_load(calibration.read_text(encoding="utf-8"))
    assert saved_flat["resolution"] == [1920, 1080]
    assert saved_flat["intrinsics"] == pytest.approx([610.0, 610.0, 960.0, 540.0])
    assert saved_flat["distortion"] == pytest.approx([0.01, 0.02, 0.03, 0.04])


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (None, "映射对象"),
        ({"cam1": {"intrinsics": [500, 500, 320, 240], "distortion_coeffs": [0, 0, 0, 0]}}, "cam0"),
        (
            {
                "cam0": {
                    "intrinsics": [500, 500, 320, 240],
                    "distortion_model": "radtan",
                    "distortion_coeffs": [0, 0, 0, 0],
                }
            },
            "distortion_model",
        ),
        (
            {
                "cam0": {
                    "intrinsics": [0, 500, 320, 240],
                    "distortion_coeffs": [0, 0, 0, 0],
                }
            },
            "正有限数值",
        ),
        (
            {
                "cam0": {
                    "intrinsics": [500, 500, 320],
                    "distortion_coeffs": [0, 0, 0, 0],
                }
            },
            "intrinsics",
        ),
        (
            {
                "cam0": {
                    "intrinsics": [500, 500, 320, 240],
                    "distortion_coeffs": [0, 0, 0],
                }
            },
            "distortion_coeffs",
        ),
        (
            {
                "cam0": {
                    "intrinsics": [500, 500, 320, 240],
                    "distortion_coeffs": [0, float("nan"), 0, 0],
                }
            },
            "有限数值",
        ),
        (
            {
                "cam0": {
                    "intrinsics": [500, 500, 320, 240],
                    "distortion_coeffs": [0, 0, 0, 0],
                    "resolution": [1920, -1080],
                }
            },
            "resolution",
        ),
    ],
)
def test_cli_calibrate_import_rejects_invalid_calib_file(tmp_path, payload, message):
    """非法 calib.yaml 报错拒绝且不破坏原 calibration.yaml。"""
    calibration = tmp_path / "calibration.yaml"
    calib_file = tmp_path / "calib.yaml"
    original_text = yaml.safe_dump(_minimal_config(), sort_keys=False)
    calibration.write_text(original_text, encoding="utf-8")
    calib_file.write_text(
        "" if payload is None else yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        calibrate_import.main(["--input", str(calib_file), "--calibration", str(calibration)])
    assert calibration.read_text(encoding="utf-8") == original_text


def test_cli_calibrate_import_error_cases(tmp_path):
    """源文件缺失、目标文件缺失或同时传入位置参数与 --input 时清晰报错。"""
    calibration = tmp_path / "calibration.yaml"
    calib_file = tmp_path / "calib.yaml"
    calibration.write_text(yaml.safe_dump(_minimal_config(), sort_keys=False), encoding="utf-8")
    calib_file.write_text(
        yaml.safe_dump(
            {
                "cam0": {
                    "intrinsics": [600.0, 600.0, 960.0, 540.0],
                    "distortion_model": "fisheye",
                    "distortion_coeffs": [0.1, 0.2, -0.1, 0.05],
                    "resolution": [1920, 1080],
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="未找到相机标定文件"):
        calibrate_import.main(
            ["--input", str(tmp_path / "missing.yaml"), "--calibration", str(calibration)]
        )

    with pytest.raises(FileNotFoundError, match="example.yaml"):
        calibrate_import.main(
            ["--input", str(calib_file), "--calibration", str(tmp_path / "missing_cal.yaml")]
        )

    with pytest.raises(SystemExit):
        calibrate_import.main(
            [str(calib_file), "--input", str(calib_file), "--calibration", str(calibration)]
        )
