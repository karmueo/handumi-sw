"""验证 Vive Tracker 三点法桌面坐标系标定、C 包装库求逆变换与全流程集成。"""

from __future__ import annotations

import ctypes
import json
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from handumi.calibration.control_tcp import ControllerTcpCalibration
from handumi.calibration.vive_frame import (
    DEFAULT_SURVIVE_FRAME,
    desk_frame_metadata,
    format_desk_frame,
    frame_from_points,
    load_desk_frame,
    parse_desk_frame_text,
    save_desk_frame,
)
from handumi.cameras.base import CameraSample
from handumi.grippers.base import GripperObservation
from handumi.robots.utils import pose7_to_mat
from handumi.scripts import calibrate_umi, record_mcap, umi_capture
from handumi.scripts._umi_session import (
    load_session,
    resolve_umi_table_source,
    survive_frame_path,
    vive_table_height_m,
)
from handumi.tracking._libsurvive import _bind_library, find_handumi_survive_library
from handumi.tracking.base import ControllerPairSample
from handumi.tracking.battery import TrackerBatteryStatus
from handumi.tracking.vive import ViveTrackingProvider


def _world_from_desk_truth(translation, euler_deg) -> np.ndarray:
    """构造测试用的桌面系到世界系刚体真值矩阵。"""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    mat[:3, 3] = np.asarray(translation, dtype=np.float64)
    return mat


def _transform_point(mat: np.ndarray, pt) -> np.ndarray:
    """使用 4×4 齐次矩阵变换三维点。"""
    vec = np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float64)
    return (mat @ vec)[:3]


def test_frame_from_points_math_orthogonalization_and_height():
    """验证任意世界姿态、偏斜 Y 点及 178 mm 高度偏置下的桌面系求解精度。"""
    t_world_desk = _world_from_desk_truth([0.45, -0.80, 0.30], [18.0, -12.0, 127.0])
    height_m = 0.178

    # 在真实桌面坐标系中的三个采集位置：z = 0.178 m；其中 Y 刻意偏斜（x = 0.12 m）。
    p_o_desk = np.array([0.0, 0.0, height_m])
    p_x_desk = np.array([0.40, 0.0, height_m])
    p_y_desk = np.array([0.12, 0.40, height_m])

    p_o_world = _transform_point(t_world_desk, p_o_desk)
    p_x_world = _transform_point(t_world_desk, p_x_desk)
    p_y_world = _transform_point(t_world_desk, p_y_desk)

    pos_xyz, quat_wxyz = frame_from_points(p_o_world, p_x_world, p_y_world, height_m=height_m)

    xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
    solved_world_desk = np.eye(4, dtype=np.float64)
    solved_world_desk[:3, :3] = Rotation.from_quat(xyzw).as_matrix()
    solved_world_desk[:3, 3] = np.asarray(pos_xyz, dtype=np.float64)

    np.testing.assert_allclose(solved_world_desk, t_world_desk, atol=1e-7)

    # 反变换回桌面系验证 O / X / Y 坐标与垂直抬起效果。
    t_desk_world = np.linalg.inv(solved_world_desk)
    np.testing.assert_allclose(_transform_point(t_desk_world, p_o_world), [0.0, 0.0, height_m], atol=1e-7)
    np.testing.assert_allclose(_transform_point(t_desk_world, p_x_world), [0.40, 0.0, height_m], atol=1e-7)
    recovered_y = _transform_point(t_desk_world, p_y_world)
    assert recovered_y[0] == pytest.approx(0.12, abs=1e-7)
    assert recovered_y[1] == pytest.approx(0.40, abs=1e-7)
    assert recovered_y[2] == pytest.approx(height_m, abs=1e-7)

    lifted_world = _transform_point(t_world_desk, [0.0, 0.0, height_m + 0.15])
    lifted_desk = _transform_point(t_desk_world, lifted_world)
    assert lifted_desk[2] == pytest.approx(height_m + 0.15, abs=1e-7)


@pytest.mark.parametrize(
    ("origin", "x_pt", "y_pt", "height", "pattern"),
    [
        ([0, 0, 0], [0.0005, 0, 0], [0, 0.4, 0], 0.0, "距离过近"),
        ([0, 0, 0], [0.4, 0, 0], [0.8, 0, 0], 0.0, "共线"),
        ([float("nan"), 0, 0], [0.4, 0, 0], [0, 0.4, 0], 0.0, "有限数值"),
        ([0, 0, 0], [0.4, 0, 0], [0, 0.4, 0], -0.01, "非负"),
        ([0, 0, 0], [0.4, 0, 0], [0, 0.4, 0], True, "数值"),
    ],
)
def test_frame_from_points_rejects_degenerate_and_invalid_inputs(
    origin, x_pt, y_pt, height, pattern
):
    """三点过近、共线、非有限值以及非法高度均应被拒绝。"""
    with pytest.raises((TypeError, ValueError), match=pattern):
        frame_from_points(origin, x_pt, y_pt, height_m=height)


def test_desk_frame_parse_save_and_atomic_preserve(tmp_path: Path):
    """验证 desk.frame 格式化、归一化加载、严格格式校验与原子写入。"""
    target = tmp_path / "desk.frame"
    # 故意传入非单位四元数验证归一化。
    save_desk_frame(target, (0.1, -0.2, 0.3), (2.0, 0.0, 0.0, 0.0))
    desk = load_desk_frame(target)
    assert desk.frame_to_world_pos == pytest.approx((0.1, -0.2, 0.3))
    assert desk.frame_to_world_quat_wxyz == pytest.approx((1.0, 0.0, 0.0, 0.0))
    np.testing.assert_allclose(
        desk.frame_to_world_mat @ desk.table_from_device_mat, np.eye(4), atol=1e-7
    )

    for bad in [
        "0 0 0 1 0 0",
        "0 0 0 1 0 0 0 extra",
        "0 0 0 0 0 0 0",
        "0 0 nan 1 0 0 0",
        "0 0 0 abc 0 0 0",
    ]:
        with pytest.raises(ValueError):
            parse_desk_frame_text(bad, source="bad.frame")

    # 写入非法参数不得损坏原有文件。
    before = target.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        save_desk_frame(target, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
    assert target.read_text(encoding="utf-8") == before


def test_native_c_wrapper_frame_load_and_pose_transform(tmp_path: Path):
    """直接调用 libhandumi_survive.so 的 C 导出函数，验证文件解析与位姿变换完全等价。"""
    repo_lib = (
        Path(__file__).resolve().parents[2]
        / "external_dependencies/libsurvive/build/handumi_survive/libhandumi_survive.so"
    )
    if not repo_lib.is_file():
        pytest.skip("未找到已编译的 libhandumi_survive.so")

    lib = _bind_library(find_handumi_survive_library(repo_lib))
    assert hasattr(lib, "handumi_survive_open_with_frame")
    assert hasattr(lib, "handumi_survive_load_frame_file")
    assert hasattr(lib, "handumi_survive_transform_pose")

    t_world_desk = _world_from_desk_truth([-0.3, 0.6, 0.25], [-15.0, 22.0, -65.0])
    height_m = 0.178
    p_o = _transform_point(t_world_desk, [0.0, 0.0, height_m])
    p_x = _transform_point(t_world_desk, [0.4, 0.0, height_m])
    p_y = _transform_point(t_world_desk, [0.0, 0.4, height_m])
    pos_xyz, quat_wxyz = frame_from_points(p_o, p_x, p_y, height_m=height_m)

    frame_path = tmp_path / "desk.frame"
    save_desk_frame(frame_path, pos_xyz, quat_wxyz)
    desk = load_desk_frame(frame_path)

    c_f2w_pos = (ctypes.c_double * 3)()
    c_f2w_rot = (ctypes.c_double * 4)()
    c_w2f_pos = (ctypes.c_double * 3)()
    c_w2f_rot = (ctypes.c_double * 4)()
    err = ctypes.create_string_buffer(512)
    rc = lib.handumi_survive_load_frame_file(
        str(frame_path).encode("utf-8"),
        c_f2w_pos,
        c_f2w_rot,
        c_w2f_pos,
        c_w2f_rot,
        err,
        len(err),
    )
    assert rc == 0, err.value.decode("utf-8", errors="replace")

    # 构造一个在桌面系下已知位姿的 Tracker，转换到世界系后交给 C 层变换回桌面系。
    t_desk_tracker = _world_from_desk_truth([0.40, 0.0, height_m], [5.0, -10.0, 35.0])
    t_world_tracker = t_world_desk @ t_desk_tracker
    in_xyzw = Rotation.from_matrix(t_world_tracker[:3, :3]).as_quat()
    in_pos = (ctypes.c_double * 3)(*t_world_tracker[:3, 3])
    in_wxyz = (ctypes.c_double * 4)(in_xyzw[3], in_xyzw[0], in_xyzw[1], in_xyzw[2])
    out_pos = (ctypes.c_double * 3)()
    out_wxyz = (ctypes.c_double * 4)()

    rc_tf = lib.handumi_survive_transform_pose(
        c_w2f_pos, c_w2f_rot, in_pos, in_wxyz, out_pos, out_wxyz, err, len(err)
    )
    assert rc_tf == 0, err.value.decode("utf-8", errors="replace")

    np.testing.assert_allclose(list(out_pos), [0.40, 0.0, height_m], atol=1e-6)
    recovered_rot = Rotation.from_quat([out_wxyz[1], out_wxyz[2], out_wxyz[3], out_wxyz[0]])
    expected_rot = Rotation.from_matrix(t_desk_tracker[:3, :3])
    assert (expected_rot.inv() * recovered_rot).magnitude() == pytest.approx(0.0, abs=1e-6)

    # 验证 C 层对非法帧文件报错。
    bad_path = tmp_path / "bad.frame"
    bad_path.write_text("0 0 0 1 0 0 0 extra\n", encoding="utf-8")
    assert (
        lib.handumi_survive_load_frame_file(
            str(bad_path).encode("utf-8"),
            c_f2w_pos,
            c_f2w_rot,
            c_w2f_pos,
            c_w2f_rot,
            err,
            len(err),
        )
        != 0
    )


def test_vive_table_height_and_frame_path_resolution(tmp_path: Path, monkeypatch):
    """验证 umi.vive_table_height_m、--frame-height 覆盖与 survive_frame_path 解析优先级。"""
    from handumi.scripts import _umi_session

    rig = tmp_path / "rig.yaml"
    rig.write_text(
        yaml.safe_dump(
            {
                "umi": {
                    "survive_frame": str(tmp_path / "custom.frame"),
                    "vive_table_height_m": 0.178,
                }
            }
        ),
        encoding="utf-8",
    )
    args = SimpleNamespace(rig_config=rig, survive_frame=None, frame_height=None)
    assert survive_frame_path(args) == tmp_path / "custom.frame"
    height, source = vive_table_height_m(args)
    assert height == pytest.approx(0.178)
    assert "vive_table_height_m" in source

    # CLI 覆盖 rig.yaml。
    args.survive_frame = tmp_path / "cli.frame"
    args.frame_height = 0.012
    assert survive_frame_path(args) == tmp_path / "cli.frame"
    height_cli, source_cli = vive_table_height_m(args)
    assert height_cli == pytest.approx(0.012)
    assert "命令行" in source_cli

    # 缺失 rig 字段时回退默认。
    monkeypatch.setattr(_umi_session, "DEFAULT_SURVIVE_FRAME", DEFAULT_SURVIVE_FRAME)
    args_default = SimpleNamespace(
        rig_config=tmp_path / "missing.yaml", survive_frame=None, frame_height=None
    )
    assert survive_frame_path(args_default) == DEFAULT_SURVIVE_FRAME
    assert vive_table_height_m(args_default)[0] == pytest.approx(0.0)

    # 非法高度拒绝。
    for bad in (-0.01, float("nan"), True, "0.178"):
        rig.write_text(yaml.safe_dump({"umi": {"vive_table_height_m": bad}}), encoding="utf-8")
        with pytest.raises(ValueError):
            vive_table_height_m(SimpleNamespace(rig_config=rig, frame_height=None))


def test_vive_provider_passes_frame_locks_scene_and_blocks_double_transform(tmp_path: Path):
    """传入 frame_file 时自动锁定场景、透传给后端，并阻止再叠加非单位 workspace。"""
    frame_file = tmp_path / "desk.frame"
    frame_file.write_text(format_desk_frame((0, 0, 0), (1, 0, 0, 0)), encoding="utf-8")
    identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)

    seen_open: dict[str, object] = {}

    class _Backend:
        def open(self, serial, *, configfile=None, frame_file=None, lock_scene=False, verbosity=0):
            seen_open.update(
                serial=serial,
                configfile=configfile,
                frame_file=frame_file,
                lock_scene=lock_scene,
                verbosity=verbosity,
            )

        def step(self):
            raise RuntimeError("stop")

        def close(self):
            pass

    provider = ViveTrackingProvider(
        None,
        ControllerTcpCalibration(identity, identity),
        backend=_Backend(),
        frame_file=frame_file,
        lock_scene=False,
    )
    assert provider.lock_scene is True

    # 禁止叠加非单位桌面变换。
    with pytest.raises(ValueError, match="禁止再叠加"):
        provider.set_workspace_from_device_pose(np.array([0.2, 0, 0, 0, 0, 0, 1], dtype=np.float32))
    provider.set_workspace_from_device_pose(identity)

    provider.start()
    provider.stop()
    assert seen_open["frame_file"] == frame_file
    assert seen_open["lock_scene"] is True


def test_resolve_umi_table_source_conflict_and_priority(tmp_path: Path):
    """验证 desk.frame 与 session.yaml 严格互斥及显式覆盖策略。"""
    frame_file = tmp_path / "desk.frame"
    session_file = tmp_path / "session.yaml"
    rig_file = tmp_path / "rig.yaml"
    rig_file.write_text(
        yaml.safe_dump({"umi": {"survive_frame": str(frame_file)}}), encoding="utf-8"
    )
    fake_session = {"schema": "umi_table_session_v1"}
    loader = Mock(return_value=fake_session)
    args = SimpleNamespace(
        rig_config=rig_file,
        survive_frame=None,
        session_calibration=session_file,
    )

    # 1. 两者均不存在：required=True 报错，required=False 返回空。
    with pytest.raises(ValueError, match="无法读取桌面标定"):
        resolve_umi_table_source(args, {}, required=True, session_loader=load_session)
    assert resolve_umi_table_source(args, {}, required=False, session_loader=load_session) == (None, None)

    # 2. 仅 desk.frame 存在：自动选用 desk.frame。
    save_desk_frame(frame_file, (0, 0, 0), (1, 0, 0, 0))
    session, desk = resolve_umi_table_source(args, {}, required=True, session_loader=loader)
    assert session is None and desk is not None and desk.path == frame_file

    # 3. 两者共存且未显式指定：报错防止混用或双重变换。
    session_file.write_text("schema: umi_table_session_v1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="同时存在"):
        resolve_umi_table_source(args, {}, required=False, session_loader=loader)

    # 4. 显式指定其一则仅加载指定方。
    args_explicit_frame = SimpleNamespace(
        rig_config=rig_file, survive_frame=frame_file, session_calibration=session_file
    )
    session, desk = resolve_umi_table_source(
        args_explicit_frame, {}, required=True, explicit_frame=True, session_loader=loader
    )
    assert session is None and desk is not None and desk.path == frame_file

    session, desk = resolve_umi_table_source(
        args, {}, required=True, explicit_session=True, session_loader=loader
    )
    assert session == fake_session and desk is None

    # 5. 同时显式指定两者直接报错。
    with pytest.raises(ValueError, match="不能同时显式指定"):
        resolve_umi_table_source(
            args_explicit_frame,
            {},
            required=True,
            explicit_session=True,
            explicit_frame=True,
            session_loader=loader,
        )


def test_calibrate_umi_vive_table_and_verify_end_to_end(tmp_path: Path, monkeypatch, capsys):
    """不依赖 calibration.yaml 完成 vive-table 采点保存与 verify-vive-table 核对。"""
    rig_path = tmp_path / "rig.yaml"
    frame_path = tmp_path / "desk.frame"
    rig_path.write_text(
        yaml.safe_dump(
            {"umi": {"survive_frame": str(frame_path), "vive_table_height_m": 0.178}}
        ),
        encoding="utf-8",
    )

    t_world_desk = _world_from_desk_truth([0.2, -0.4, 0.1], [0.0, 0.0, 90.0])
    height_m = 0.178
    points_world = [
        _transform_point(t_world_desk, [0.0, 0.0, height_m]),
        _transform_point(t_world_desk, [0.40, 0.0, height_m]),
        _transform_point(t_world_desk, [0.0, 0.40, height_m]),
    ]

    class _FakePointTracker:
        """在三次输入切换后依次输出 O / X / Y 点样本，并在验证模式输出桌面坐标。"""

        def __init__(self, *, frame_file=None):
            self.frame_file = frame_file
            self.error = None
            self.stage = -1
            self.seq = 0

        def start(self):
            pass

        def stop(self):
            pass

        def battery(self):
            return TrackerBatteryStatus(percent=82, charging=False, serial="LHR-VIVE01")

        def samples_since(self, after_sequence: int = 0):
            if self.stage < 0:
                return []
            pt = points_world[self.stage]
            samples = []
            for _ in range(12):
                self.seq += 1
                if self.seq <= after_sequence:
                    continue
                pose = np.array([pt[0], pt[1], pt[2], 0, 0, 0, 1], dtype=np.float32)
                samples.append(
                    replace(
                        ControllerPairSample.empty("vive"),
                        right_controller_pose=pose,
                        right_device_controller_pose=pose,
                        right_tracked=True,
                        right_pose_valid=True,
                        sequence=self.seq,
                    )
                )
            return samples

        def latest(self):
            assert self.frame_file is not None
            desk = load_desk_frame(self.frame_file)
            # 模拟 C 层已将 O 点世界位姿变换至桌面坐标系。
            p_desk = _transform_point(desk.table_from_device_mat, points_world[0])
            pose = np.array([p_desk[0], p_desk[1], p_desk[2], 0, 0, 0, 1], dtype=np.float32)
            return replace(
                ControllerPairSample.empty("vive"),
                right_controller_pose=pose,
                right_device_controller_pose=pose,
                right_tracked=True,
                right_pose_valid=True,
                device_time_ns=1_500_000_000,
            )

    active_tracker = _FakePointTracker()

    def _fake_factory(*, survive_configfile=None, frame_file=None):
        active_tracker.frame_file = frame_file
        return active_tracker

    prompt_count = 0

    def _fake_input(_prompt=""):
        nonlocal prompt_count
        active_tracker.stage = prompt_count
        prompt_count += 1
        return ""

    # 每次调用 monotonic 推进 0.35 秒，避免依赖固定迭代次数。
    clock_now = {"t": 0.0}

    def _fake_monotonic() -> float:
        clock_now["t"] += 0.35
        return clock_now["t"]

    monkeypatch.setattr(calibrate_umi, "_create_vive_frame_tracker", _fake_factory)
    monkeypatch.setattr(calibrate_umi.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(calibrate_umi.time, "sleep", lambda *_: None)
    monkeypatch.setattr("builtins.input", _fake_input)

    # 即使 calibration.yaml 不存在也能直接完成 vive-table。
    calibrate_umi.main(["vive-table", "--rig-config", str(rig_path)])
    assert frame_path.is_file()
    desk = load_desk_frame(frame_path)
    np.testing.assert_allclose(desk.frame_to_world_mat, t_world_desk, atol=1e-6)

    # 参数错误校验：vive-table 不接受 --board-height-m。
    with pytest.raises(SystemExit):
        calibrate_umi.main(["vive-table", "--rig-config", str(rig_path), "--board-height-m", "0.01"])

    # verify-vive-table 实时输出桌面坐标 (0, 0, 0.178)。
    verify_args = SimpleNamespace(
        rig_config=rig_path,
        survive_frame=frame_path,
        survive_configfile=None,
        frame_height=None,
    )
    calibrate_umi.verify_vive_table_command(verify_args, max_iterations=1)
    captured = capsys.readouterr().out
    assert "0.0000,0.0000,0.1780" in captured
    assert "LHR-VIVE01" in captured


def test_umi_capture_supports_desk_frame_and_resume_validation(tmp_path: Path, monkeypatch):
    """验证 umi_capture 使用 desk.frame 时设置 table 元数据、透传给设备并校验续录。"""
    frame_path = tmp_path / "desk.frame"
    save_desk_frame(frame_path, (0.1, 0.2, 0.0), (1.0, 0.0, 0.0, 0.0))
    desk = load_desk_frame(frame_path)

    snapshot = {
        "schema": "umi_calibration_v1",
        "camera_device": 0,
        "resolution": [64, 48],
        "fps": 30,
        "fourcc": "MJPG",
        "intrinsics": [50.0, 50.0, 32.0, 24.0],
        "distortion": [0.0, 0.0, 0.0, 0.0],
        "tracker_camera": np.eye(4).tolist(),
        "tracker_tcp": np.eye(4).tolist(),
        "gripper": {
            "min_marker_dist_mm": 10.0,
            "max_marker_dist_mm": 100.0,
            "marker_size_mm": 16.0,
            "dictionary_name": "DICT_4X4_50",
            "left_finger_tag_id": 0,
            "right_finger_tag_id": 1,
        },
        "time": {"accepted": True, "offset_s": 0.0, "geometry_digest": "d"},
        "geometry_digest": "d",
    }

    # NativeUmi 禁止同时传 session 和 survive_frame。
    with pytest.raises(ValueError, match="不能同时传入"):
        umi_capture.NativeUmi(snapshot, session={"table_from_device": np.eye(4).tolist()}, survive_frame=frame_path)

    meta = umi_capture.metadata(snapshot, None, desk)
    assert meta["tracking_workspace"] == "table"
    assert meta["tcp_pose"]["frame"] == "table"
    assert meta["vive_desk_frame"] == desk_frame_metadata(desk)

    # 构造已录制数据集目录检查续录校验：未修改允许续录，修改 desk.frame 后拒绝续录。
    dataset_dir = tmp_path / "dataset"
    (dataset_dir / "meta/episodes").mkdir(parents=True)
    (dataset_dir / "meta/tasks.parquet").touch()
    (dataset_dir / "meta/episodes/file-000.parquet").touch()
    (dataset_dir / "meta/info.json").write_text(
        json.dumps(
            {
                "total_episodes": 1,
                "handumi": meta,
                "features": {"observation.tracking.right_tcp_pose": umi_capture.pose7_feature()},
            }
        ),
        encoding="utf-8",
    )
    umi_capture.validate_resume_target(dataset_dir, meta)

    save_desk_frame(frame_path, (0.5, 0.2, 0.0), (1.0, 0.0, 0.0, 0.0))
    changed_meta = umi_capture.metadata(snapshot, None, load_desk_frame(frame_path))
    with pytest.raises(ValueError, match="标定不一致"):
        umi_capture.validate_resume_target(dataset_dir, changed_meta)

    # doctor 模式下验证 umi_capture.main 自动注入 survive_frame 到 NativeUmi。
    cal_path = tmp_path / "calibration.yaml"
    cal_path.write_text("{}", encoding="utf-8")
    rig_path = tmp_path / "rig.yaml"
    rig_path.write_text(
        yaml.safe_dump(
            {
                "umi": {
                    "calibration": str(cal_path),
                    "session_calibration": str(tmp_path / "missing-session.yaml"),
                    "survive_frame": str(frame_path),
                }
            }
        ),
        encoding="utf-8",
    )
    seen_native = {}

    class _FakeDevices:
        def __init__(self, snap, **kwargs):
            seen_native.update(kwargs)
            self.last_health = umi_capture.CaptureHealth(True, True, 150_000_000, 0)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def sample(self, now):
            img = CameraSample(
                image=np.zeros((48, 64, 3), dtype=np.uint8),
                capture_time_ns=now - 150_000_000,
                sequence=1,
            )
            pose = np.array([0, 0, 0.178, 0, 0, 0, 1], dtype=np.float32)
            trk = replace(
                ControllerPairSample.empty("vive"),
                right_controller_pose=pose,
                right_device_controller_pose=pose,
                right_tcp_pose=pose,
                right_tracked=True,
                right_pose_valid=True,
                sequence=1,
            )
            grp = GripperObservation(0.5, True, img.capture_time_ns, 1)
            return img, trk, grp, now, True

    monkeypatch.setattr(umi_capture, "verify", lambda *a, **k: snapshot)
    monkeypatch.setattr(umi_capture, "NativeUmi", _FakeDevices)
    umi_capture.main(["--rig-config", str(rig_path), "--no-preview"], mode="doctor")
    assert seen_native["survive_frame"] == frame_path
    assert seen_native["session"] is None


def test_mcap_settings_and_tracker_use_survive_frame(tmp_path: Path):
    """验证 handumi mcap 自动加载 desk.frame、默认切换 pose_frame_id 并传给 Tracker。"""
    frame_path = tmp_path / "desk.frame"
    save_desk_frame(frame_path, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    rig_path = tmp_path / "rig.yaml"
    rig_path.write_text(
        yaml.safe_dump(
            {
                "cameras": {"wrist": {"index_or_path": 0}},
                "umi": {"survive_frame": str(frame_path)},
            }
        ),
        encoding="utf-8",
    )

    parser = record_mcap.build_parser()
    # 自动加载 desk.frame 且未传 --pose-frame-id 时默认使用 table。
    settings = record_mcap.resolve_capture_settings(
        parser.parse_args(["--rig-config", str(rig_path)]), rig_explicit=True
    )
    assert settings.survive_frame == frame_path
    assert settings.pose_frame_id == "table"

    tracker = record_mcap._create_default_tracker(settings)
    assert tracker.frame_file == frame_path
    assert tracker.lock_scene is True

    # 显式 --pose-frame-id 优先于默认值。
    settings_custom = record_mcap.resolve_capture_settings(
        parser.parse_args(["--rig-config", str(rig_path), "--pose-frame-id", "desk_custom"]),
        rig_explicit=True,
    )
    assert settings_custom.pose_frame_id == "desk_custom"

    # --no-survive-frame 忽略配置中的 desk.frame 并回到 vive_world。
    settings_raw = record_mcap.resolve_capture_settings(
        parser.parse_args(["--rig-config", str(rig_path), "--no-survive-frame"]),
        rig_explicit=True,
    )
    assert settings_raw.survive_frame is None
    assert settings_raw.pose_frame_id == "vive_world"
