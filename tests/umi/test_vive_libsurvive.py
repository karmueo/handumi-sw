"""验证 libsurvive Tracker 位姿转换、后台轮询、断连失效与低电量报警逻辑。"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handumi.calibration.control_tcp import ControllerTcpCalibration
from handumi.calibration.umi import digest
from handumi.calibration.umi_table import (
    TRACKING_ORIGIN,
    session_core,
    validate_session,
)
from handumi.tracking._libsurvive import (
    DEFAULT_SURVIVE_CONFIGFILE,
    LibsurviveBackend,
    SurviveStepSample,
    _bind_library,
    find_handumi_survive_library,
    resolve_survive_configfile_path,
    survive_pose_to_pose7,
)
from handumi.tracking.battery import (
    DEFAULT_LOW_BATTERY_PERCENT,
    TrackerBatteryMonitor,
    TrackerBatteryStatus,
    format_battery_short,
    format_battery_status_markdown,
    format_terminal_alert,
    is_low_battery,
    parse_low_battery_percent,
)
from handumi.tracking.vive import ViveTrackingProvider


class _FakeSurviveBackend:
    """可编程的纯 Python 假后端，记录线程调用并按序列输出位姿/电量样本。"""

    def __init__(self, samples=None, *, open_error=None):
        self._samples = list(samples or [])
        self._open_error = open_error
        self.open_args = None
        self.open_thread_id = None
        self.step_thread_ids = set()
        self.close_thread_id = None
        self.closed = threading.Event()
        self._index = 0

    def open(self, serial, *, configfile=None, lock_scene=False, verbosity=0):
        self.open_thread_id = threading.get_ident()
        self.open_args = {
            "serial": serial,
            "configfile": configfile,
            "lock_scene": lock_scene,
            "verbosity": verbosity,
        }
        if self._open_error is not None:
            raise self._open_error

    def step(self):
        self.step_thread_ids.add(threading.get_ident())
        if not self._samples:
            time.sleep(0.002)
            return SurviveStepSample(
                pos=(0.0, 0.0, 0.0),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                device_time_s=0.0,
                pose_monotonic_ns=0,
                pose_sequence=0,
                connected=False,
                pose_valid=False,
                battery_valid=False,
                battery_percent=0,
                battery_charging=False,
            )
        sample = self._samples[min(self._index, len(self._samples) - 1)]
        if self._index < len(self._samples) - 1:
            self._index += 1
        else:
            time.sleep(0.002)
        return sample

    def close(self):
        self.close_thread_id = threading.get_ident()
        self.closed.set()


def test_survive_pose_to_pose7_converts_wxyz_to_xyzw():
    """libsurvive 四元数 (qw, qx, qy, qz) 必须准确转换为 handumi pose7 (qx, qy, qz, qw)。"""
    rot = Rotation.from_euler("xyz", [25.0, -40.0, 75.0], degrees=True)
    xyzw = rot.as_quat()
    # 故意乘以非单位尺度验证归一化。
    wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]]) * 2.5
    result = survive_pose_to_pose7((0.12, -0.34, 0.56), wxyz)

    assert result.dtype == np.float32
    np.testing.assert_allclose(result[:3], [0.12, -0.34, 0.56], atol=1e-6)
    recovered = Rotation.from_quat(result[3:])
    assert (rot.inv() * recovered).magnitude() == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(ValueError, match="模长为零"):
        survive_pose_to_pose7((0, 0, 0), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="非有限"):
        survive_pose_to_pose7((float("nan"), 0, 0), (1, 0, 0, 0))


def test_provider_streams_poses_battery_and_keeps_single_thread():
    """open/step/close 在同一线程串行执行，并正确发布位姿、精确时间与电量。"""
    identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    base_ns = time.monotonic_ns()
    rot = Rotation.from_euler("z", 90.0, degrees=True)
    xyzw = rot.as_quat()
    wxyz = (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))

    samples = [
        SurviveStepSample(
            pos=(0.1, 0.2, 0.3),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            device_time_s=1.25,
            pose_monotonic_ns=base_ns + 10_000_000,
            pose_sequence=1,
            connected=True,
            pose_valid=True,
            battery_valid=False,
            battery_percent=0,
            battery_charging=False,
            serial="LHR-TEST01",
            codename="T20",
        ),
        SurviveStepSample(
            pos=(0.3, 0.2, 0.3),
            quat_wxyz=wxyz,
            device_time_s=1.27,
            pose_monotonic_ns=base_ns + 30_000_000,
            pose_sequence=2,
            connected=True,
            pose_valid=True,
            battery_valid=True,
            battery_percent=12,
            battery_charging=False,
            serial="LHR-TEST01",
            codename="T20",
        ),
    ]
    backend = _FakeSurviveBackend(samples)
    provider = ViveTrackingProvider(
        "LHR-TEST01",
        ControllerTcpCalibration(identity, identity),
        backend=backend,
        configfile=Path("/tmp/survive-test.json"),
        lock_scene=True,
        verbosity=10,
    )
    provider.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if provider.battery().percent == 12 and len(provider._history) >= 2:
                break
            time.sleep(0.005)
        assert backend.open_args == {
            "serial": "LHR-TEST01",
            "configfile": Path("/tmp/survive-test.json"),
            "lock_scene": True,
            "verbosity": 10,
        }
        battery = provider.battery()
        assert battery.known is True
        assert battery.percent == 12
        assert battery.charging is False
        assert battery.serial == "LHR-TEST01"

        interpolated = provider.sample_at(base_ns + 20_000_000)
        assert interpolated.right_tracked is True
        assert interpolated.right_controller_pose[0] == pytest.approx(0.2, abs=1e-5)
        expected_mid = Rotation.from_euler("z", 45.0, degrees=True)
        actual_mid = Rotation.from_quat(interpolated.right_controller_pose[3:])
        assert (expected_mid.inv() * actual_mid).magnitude() == pytest.approx(0.0, abs=1e-5)
    finally:
        provider.stop()

    assert backend.closed.is_set()
    assert backend.open_thread_id == backend.close_thread_id
    assert backend.step_thread_ids == {backend.open_thread_id}


def test_provider_records_invalid_samples_when_disconnected():
    """断连后写入无效样本，禁止跨缺口插值并使 latest() 返回未追踪。"""
    identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    base_ns = time.monotonic_ns()
    samples = [
        SurviveStepSample(
            pos=(0.0, 0.0, 0.5),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            device_time_s=0.1,
            pose_monotonic_ns=base_ns,
            pose_sequence=1,
            connected=True,
            pose_valid=True,
            battery_valid=False,
            battery_percent=0,
            battery_charging=False,
            serial="LHR-TEST02",
        ),
        SurviveStepSample(
            pos=(0.0, 0.0, 0.5),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            device_time_s=0.1,
            pose_monotonic_ns=base_ns,
            pose_sequence=1,
            connected=False,
            pose_valid=False,
            battery_valid=False,
            battery_percent=0,
            battery_charging=False,
            serial="LHR-TEST02",
        ),
    ]
    backend = _FakeSurviveBackend(samples)
    provider = ViveTrackingProvider(
        "LHR-TEST02",
        ControllerTcpCalibration(identity, identity),
        rate_hz=200,
        backend=backend,
    )
    provider.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with provider._lock:
                if any(not item.right_tracked for item in provider._history):
                    break
            time.sleep(0.005)
        latest = provider.latest()
        assert latest.right_tracked is False
        assert latest.right_pose_valid is False
        assert latest.connected is False
        with provider._lock:
            invalid_items = [item for item in provider._history if not item.right_tracked]
        assert invalid_items
        assert all(item.sequence <= 1 for item in invalid_items)
    finally:
        provider.stop()


def test_provider_start_propagates_open_error():
    """打开 libsurvive 失败（如 USB 权限不足）应在 start() 同步抛出异常。"""
    identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    backend = _FakeSurviveBackend(open_error=RuntimeError("LIBUSB_ERROR_ACCESS"))
    provider = ViveTrackingProvider(
        "LHR-ERR",
        ControllerTcpCalibration(identity, identity),
        backend=backend,
    )
    with pytest.raises(RuntimeError, match="LIBUSB_ERROR_ACCESS"):
        provider.start()
    assert provider._thread is None


def test_provider_auto_binds_single_tracker_without_serial():
    """不指定 serial 时向底层传空串以自动绑定唯一 Vive Tracker，并接收其序列号与电量。"""
    identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    base_ns = time.monotonic_ns()
    samples = [
        SurviveStepSample(
            pos=(0.0, 0.0, 0.5),
            quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            device_time_s=0.1,
            pose_monotonic_ns=base_ns,
            pose_sequence=1,
            connected=True,
            pose_valid=True,
            battery_valid=True,
            battery_percent=85,
            battery_charging=False,
            serial="LHR-AUTO99",
            codename="T20",
        ),
    ]
    backend = _FakeSurviveBackend(samples)
    provider = ViveTrackingProvider(
        None,
        ControllerTcpCalibration(identity, identity),
        backend=backend,
    )
    assert provider.battery().serial == ""
    provider.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if provider.battery().known and provider.latest().right_tracked:
                break
            time.sleep(0.005)
        assert backend.open_args["serial"] == ""
        assert provider.battery().percent == 85
        assert provider.battery().serial == "LHR-AUTO99"
        assert provider.latest().right_tracked is True
    finally:
        provider.stop()


def test_battery_monitor_thresholds_charging_and_throttling():
    """低电量报警满足默认 <15%、充电屏蔽、节流重复提醒与电量下降立即提醒。"""
    assert DEFAULT_LOW_BATTERY_PERCENT == 15
    assert parse_low_battery_percent("15") == 15
    assert parse_low_battery_percent(0) == 0
    for bad in (-1, 101, "abc", True, False):
        with pytest.raises((TypeError, ValueError), match="0 到 100"):
            parse_low_battery_percent(bad)

    monitor = TrackerBatteryMonitor(low_threshold_percent=15, repeat_interval_s=30.0)
    # 未知电量或 >= 15% 不报警。
    assert monitor.evaluate(None, now_s=0.0) is None
    assert monitor.evaluate(TrackerBatteryStatus(percent=None, charging=None), now_s=1.0) is None
    assert monitor.evaluate(TrackerBatteryStatus(percent=15, charging=False), now_s=2.0) is None

    # 首次跌破 15% 触发报警。
    alert1 = monitor.evaluate(
        TrackerBatteryStatus(percent=14, charging=False, serial="LHR-01"), now_s=10.0
    )
    assert alert1 is not None and "14%" in alert1 and "LHR-01" in alert1

    # 节流期内同电量不重复报警。
    assert (
        monitor.evaluate(TrackerBatteryStatus(percent=14, charging=False, serial="LHR-01"), now_s=25.0)
        is None
    )

    # 电量进一步下降（14% -> 13%）立即再次提醒。
    alert2 = monitor.evaluate(
        TrackerBatteryStatus(percent=13, charging=False, serial="LHR-01"), now_s=26.0
    )
    assert alert2 is not None and "13%" in alert2

    # 超过 30s 节流周期后同电量再次提醒。
    alert3 = monitor.evaluate(
        TrackerBatteryStatus(percent=13, charging=False, serial="LHR-01"), now_s=57.0
    )
    assert alert3 is not None and "13%" in alert3

    # 插上充电后停止报警并重置节流状态。
    assert (
        monitor.evaluate(TrackerBatteryStatus(percent=13, charging=True, serial="LHR-01"), now_s=58.0)
        is None
    )
    # 拔掉充电后立即重新触发。
    alert4 = monitor.evaluate(
        TrackerBatteryStatus(percent=13, charging=False, serial="LHR-01"), now_s=59.0
    )
    assert alert4 is not None

    # 阈值为 0 时关闭报警。
    disabled = TrackerBatteryMonitor(low_threshold_percent=0)
    assert disabled.evaluate(TrackerBatteryStatus(percent=5, charging=False), now_s=1.0) is None
    assert is_low_battery(TrackerBatteryStatus(percent=5, charging=False), 0) is False


def test_battery_formatting_helpers():
    """终端高亮与 Rerun 状态面板电量文本在各种状态下格式清晰。"""
    assert format_battery_short(None) == "unknown"
    assert format_battery_short(TrackerBatteryStatus(percent=80, charging=False)) == "80%"
    assert format_battery_short(TrackerBatteryStatus(percent=40, charging=True)) == "40%(charging)"

    assert "未知" in format_battery_status_markdown(None)
    assert "充电中" in format_battery_status_markdown(TrackerBatteryStatus(percent=10, charging=True))
    assert "低电量报警" in format_battery_status_markdown(
        TrackerBatteryStatus(percent=14, charging=False), low_threshold_percent=15
    )
    assert "85%" in format_battery_status_markdown(
        TrackerBatteryStatus(percent=85, charging=False), low_threshold_percent=15
    )

    tty_text = format_terminal_alert("低电", is_tty=True, bell=True)
    assert tty_text.startswith("\a\033[1;31m") and tty_text.endswith("\033[0m")
    assert format_terminal_alert("低电", is_tty=False, bell=True) == "低电"


def test_validate_session_rejects_legacy_openvr_tracking_origin(table_setup):
    """旧 OpenVR 桌面会话必须被拒绝，防止与 libsurvive 世界坐标系混用。"""
    profile, _, session, _ = table_setup
    assert session["tracking_origin"] == TRACKING_ORIGIN == "libsurvive_world"
    validate_session(session, profile)

    legacy = dict(session, tracking_origin="TrackingUniverseRawAndUncalibrated")
    legacy["core_digest"] = digest(session_core(legacy))
    legacy["verification"] = dict(session["verification"], core_digest=legacy["core_digest"])
    with pytest.raises(ValueError, match="追踪后端"):
        validate_session(legacy, profile)


def test_native_wrapper_library_can_be_loaded_if_built(monkeypatch, tmp_path):
    """若本机已构建 libhandumi_survive.so，应能通过 ctypes 正确加载并绑定全部符号。"""
    missing = tmp_path / "missing.so"
    monkeypatch.setenv("HANDUMI_SURVIVE_LIB", str(missing))
    # 环境变量指向不存在路径时仍会回退查找默认构建目录或报错。
    repo_lib = (
        Path(__file__).resolve().parents[2]
        / "external_dependencies/libsurvive/build/handumi_survive/libhandumi_survive.so"
    )
    if repo_lib.is_file():
        found = find_handumi_survive_library()
        assert found == repo_lib
        lib = _bind_library(found)
        assert callable(lib.handumi_survive_open)
        assert callable(lib.handumi_survive_step)
        assert callable(lib.handumi_survive_close)


def test_default_survive_configfile_resolves_to_project_calibration_dir(monkeypatch, tmp_path):
    """未指定 configfile 时默认解析到项目 configs/calibration/lighthouse_config.json 绝对路径。"""
    assert DEFAULT_SURVIVE_CONFIGFILE == Path("configs/calibration/lighthouse_config.json")
    repo_root = Path(__file__).resolve().parents[2]
    expected = (repo_root / "configs/calibration/lighthouse_config.json").resolve()

    assert resolve_survive_configfile_path(None) == expected
    assert resolve_survive_configfile_path("") == expected

    # 从非仓库根目录调用时，仍能回退定位到仓库内的 configs/calibration/lighthouse_config.json。
    monkeypatch.chdir(tmp_path)
    assert resolve_survive_configfile_path(None) == expected

    # 相对路径会展开为绝对路径，避免原生 libsurvive 拼接到 ~/.config/libsurvive/ 下。
    rel = Path("nested/custom_lighthouse.json")
    assert resolve_survive_configfile_path(rel) == (tmp_path / rel).resolve()


def test_libsurvive_backend_open_passes_resolved_configfile(monkeypatch, tmp_path):
    """LibsurviveBackend.open 默认及显式传参时均向底层传递绝对路径并创建父目录。"""
    recorded_calls = []

    class _FakeCLib:
        def handumi_survive_open(self, serial, configfile, lock_scene, verbosity, err_buf, err_size):
            recorded_calls.append(("open", serial, configfile, lock_scene, verbosity))
            return 101

        def handumi_survive_close(self, handle):
            recorded_calls.append(("close", handle))

    monkeypatch.chdir(tmp_path)
    backend = LibsurviveBackend()
    backend._lib = _FakeCLib()

    backend.open("")
    expected_default = resolve_survive_configfile_path(None)
    assert recorded_calls[0] == (
        "open",
        None,
        str(expected_default).encode("utf-8"),
        0,
        0,
    )
    backend.close()

    custom_rel = Path("sub/lighthouse.json")
    backend.open("LHR-01", configfile=custom_rel, lock_scene=True, verbosity=2)
    assert (tmp_path / "sub").is_dir()
    assert recorded_calls[2] == (
        "open",
        b"LHR-01",
        str((tmp_path / custom_rel).resolve()).encode("utf-8"),
        1,
        2,
    )
    backend.close()
