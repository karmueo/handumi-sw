"""验证转换报告的逐段结果、编号映射与失败路径。"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from handumi.dataset.writer import DatasetWriteResult
from handumi.scripts import conversion


@pytest.fixture
def run_conversion(tmp_path, monkeypatch):
    """隔离标定和 IK，用真实主循环验证报告发布。"""
    import handumi.cache
    import handumi.dataset
    import handumi.dataset.selection

    output = tmp_path / "out"
    monkeypatch.setattr(handumi.dataset.selection, "resolve_dataset_selection",
                        lambda *a, **kw: SimpleNamespace(repo_id="local/source", root=tmp_path))
    monkeypatch.setattr(handumi.dataset, "ensure_metadata", lambda **kw: {"total_episodes": 4})
    monkeypatch.setattr(conversion, "check_local_tcp_input", lambda *a: (None, None))
    monkeypatch.setattr(conversion, "_resolve_conversion_tcp_calibration",
                        lambda *a: SimpleNamespace(source="test", metadata={}))

    def profile(parser, args):
        """提供主流程打印所需的合成标定。"""
        args.deployment_selection = SimpleNamespace(path="synthetic")
        args.initial_position_tolerance_m = 0.02
        args.max_ik_rotation_error_deg = 5.0

    monkeypatch.setattr(conversion, "_resolve_cli_profile", profile)
    monkeypatch.setattr(handumi.cache, "configure_jax_runtime", lambda **kw: None)
    monkeypatch.setattr(conversion, "_shared_conversion_runtime", lambda args: None)
    monkeypatch.setattr(conversion, "presolve_episodes", lambda *a, **kw: {})
    monkeypatch.setattr(conversion, "_load_source_tasks", lambda root: {})

    def write(root, *args, results, **kwargs):
        """用标志文件确认只有成功结果才触发数据写入。"""
        root.mkdir(parents=True, exist_ok=True)
        (root / "dataset-written").touch()
        return DatasetWriteResult({i: i for i in range(len(results))}, {})

    def run(extra=(), *, quality=False, real_writer=False):
        """执行 CLI 并读取最终位置的报告。"""
        if not real_writer:
            monkeypatch.setattr(conversion, "_write_conversion", write)
        monkeypatch.setattr("sys.argv", ["convert", str(tmp_path), "--output", str(output),
                                        *([] if quality else ["--skip-quality-filter"]), *extra])
        conversion.main()
        if "--dry-run" in extra:
            return None
        return json.loads((output / "meta/conversion_report.json").read_text())

    return run, output


@pytest.mark.parametrize("mode", ["success", "mixed", "failed"])
def test_conversion_report_results(run_conversion, monkeypatch, capsys, mode):
    """读取和求解失败均继续；源编号及成功编号保持正确。"""
    import handumi.dataset

    run, output = run_conversion

    def load(**kwargs):
        """模拟源回合读取失败。"""
        if mode != "success" and kwargs["episode"] == 1:
            raise OSError("missing episode file")
        return SimpleNamespace(states=np.zeros((3, 16)))

    def solve(**kwargs):
        """模拟确定性 IK 错误转为主循环可捕获异常。"""
        if mode == "failed" or (mode == "mixed" and kwargs["source_episode_index"] == 2):
            raise RuntimeError("IK failed at frame 12: 30mm > 20mm")
        return SimpleNamespace(states=np.zeros((2, 8)), task="test")

    monkeypatch.setattr(handumi.dataset, "load_raw_episode", load)
    monkeypatch.setattr(conversion, "process_episode", solve)
    if mode == "failed":
        with pytest.raises(SystemExit) as exc:
            run()
        assert exc.value.code == 1
        report = json.loads((output / "meta/conversion_report.json").read_text())
        assert not (output / "dataset-written").exists()
    else:
        report = run()
        assert (output / "dataset-written").exists()
    expected = {"success": 4, "mixed": 2, "failed": 0}[mode]
    assert report["summary"] == {"total": 4, "succeeded": expected, "failed": 4 - expected}
    assert [ep["source_episode_index"] for ep in report["episodes"]] == [0, 1, 2, 3]
    assert [ep["output_episode_index"] for ep in report["episodes"] if ep["status"] == "success"] == list(range(expected))
    text = capsys.readouterr().out
    assert f"共 4 个回合，成功 {expected} 个，失败 {4 - expected} 个" in text
    if mode != "success":
        assert "源回合 1 [读取]：missing episode file" in text
        assert "frame 12: 30mm > 20mm" in text


def test_selected_episodes_and_debug_publication(run_conversion, monkeypatch):
    """指定回合和调试临时目录发布后的报告使用最终路径。"""
    import handumi.dataset

    run, output = run_conversion
    monkeypatch.setattr(handumi.dataset, "load_raw_episode",
                        lambda **kw: SimpleNamespace(states=np.zeros((3, 16))))
    monkeypatch.setattr(conversion, "process_episode",
                        lambda **kw: SimpleNamespace(states=np.zeros((2, 8)), task="test"))
    report = run(["--episodes", "3,1", "--debug"])
    assert [ep["source_episode_index"] for ep in report["episodes"]] == [3, 1]
    assert report["output"] == str(output)


def test_report_write_failure_is_nonzero(run_conversion, monkeypatch):
    """报告无法保存时以明确错误退出。"""
    import handumi.dataset
    from handumi.scripts import conversion_report

    run, _ = run_conversion
    monkeypatch.setattr(handumi.dataset, "load_raw_episode", lambda **kw: (_ for _ in ()).throw(OSError("bad input")))

    def fail(*args, **kwargs):
        """模拟磁盘写入失败。"""
        raise OSError("disk full")

    monkeypatch.setattr(conversion_report, "write_report", fail)
    with pytest.raises(SystemExit, match="Could not write conversion report: disk full"):
        run()


def test_quality_rejection_continues(run_conversion, monkeypatch, capsys):
    """质量拒绝包含指标且不阻止后续合格回合写入。"""
    import handumi.dataset

    run, _ = run_conversion
    def load(**kwargs):
        """提供有效四元数，仅第二段因时长不足被拒绝。"""
        states = np.zeros((1 if kwargs["episode"] == 1 else 40, 16))
        states[:, [6, 13]] = 1
        states[:, 0] = np.arange(len(states)) * 0.001
        states[:, 7] = states[:, 0]
        return SimpleNamespace(states=states, fps=30, signals={})

    monkeypatch.setattr(handumi.dataset, "load_raw_episode", load)
    monkeypatch.setattr(conversion, "process_episode",
                        lambda **kw: SimpleNamespace(states=np.zeros((2, 8)), task="test"))
    report = run(quality=True)
    assert report["summary"]["succeeded"] == 3
    rejected = report["episodes"][1]
    assert rejected["stage"] == "quality"
    assert rejected["quality"]["findings"][0]["metrics"]["minimum_s"] > 0
    assert "源回合 1 [录制质量]" in capsys.readouterr().out


def test_dry_run_has_no_report(run_conversion):
    """仅打印转换计划时不生成输出目录。"""
    run, output = run_conversion
    assert run(["--dry-run"]) is None
    assert not output.exists()


@pytest.fixture
def process_cropped_episode(monkeypatch):
    """让真实转换流程消费预求解结果，隔离机器人关节布局。"""
    monkeypatch.setattr(conversion, "_canonical_command_states_from_rollout", lambda rollout, **_kw: rollout["qpos"])

    def process(frame_indices, crop, reports):
        """转换八个源帧中的三个关节解，并记录通过验收的报告。"""
        rollout = {
            "qpos": np.zeros((3, 1), dtype=np.float32),
            "frame_indices": frame_indices,
            "endpoint_crop_json": np.asarray([json.dumps(crop)]),
            "retarget_mode": np.asarray(["absolute-tcp"]),
            "base_placement_policy": np.asarray(["fixed"]),
            "base_placement_scope": np.asarray(["physical"]),
            "base_placement_verified": np.asarray([True]),
            "table_from_robot_pose7": np.zeros((1, 7)),
            "robot_from_table_pose7": np.zeros((1, 7)),
            "base_placement_diagnostics_json": np.asarray(["{}"]),
            "initial_solve_iterations": np.asarray([1]),
            "gripper_source": np.asarray(["recorded"]),
        }
        for side in ("left", "right"):
            rollout[f"{side}_pos_error_m"] = np.zeros(3)
            rollout[f"{side}_rot_error_deg"] = np.zeros(3)
        args = SimpleNamespace(
            embodiment="franka_emika_panda", retarget_mode="absolute-tcp", _runtime=object(),
            max_ik_position_error_m=0.02, max_ik_rotation_error_deg=5,
            presolved={7: rollout}, ik_reports=reports,
        )
        return conversion.process_episode(
            args=args, states=np.zeros((8, 16)), episode_index=0, source_episode_index=7, task="test",
        )

    return process


@pytest.mark.parametrize("start_key,end_key", [
    ("source_start_frame_index", "source_end_frame_index"),
    ("source_frame_start", "source_frame_end"),
])
def test_cropped_conversion_requires_consistent_source_range(process_cropped_episode, start_key, end_key):
    """声明区间和实际帧号必须一致，合法裁剪用同一范围生成报告和图像偏移。"""
    frames = np.arange(2, 5)
    reports = []
    with pytest.raises(RuntimeError, match="inconsistent endpoint crop metadata.*episode 7"):
        process_cropped_episode(frames, {start_key: 0, end_key: 2}, reports)
    assert reports == []

    result = process_cropped_episode(frames, {start_key: 2, end_key: 4}, reports)
    assert result.source_start_frame_index == reports[0]["source_start_frame_index"] == 2
    assert reports[0]["source_end_frame_index"] == 4


@pytest.mark.parametrize("frames", [np.array([2, 4, 5]), np.array([254, 255, 0], dtype=np.uint8)],
                         ids=["skipped-frame", "wrapped-indices"])
def test_cropped_conversion_rejects_noncontiguous_source_frames(process_cropped_episode, frames):
    """即使帧数正确，跳帧或整数回绕也不能作为连续裁剪写出。"""
    reports = []
    with pytest.raises(RuntimeError, match="invalid contiguous source frame range.*episode 7"):
        process_cropped_episode(frames, {"source_start_frame_index": 2, "source_end_frame_index": 4}, reports)
    assert reports == []


def test_jpeg_writer_uses_cropped_source_frame_offset(tmp_path, monkeypatch) -> None:
    """裁剪后将图像和观测对齐，并保留最后一个源帧的下一帧动作。"""
    import cv2
    import pyarrow.parquet as pq

    from handumi.dataset import reader, writer
    from handumi.dataset.jpeg import RIGHT_WRIST

    shape = (48, 64, 3)
    jpegs = []
    for i in range(7):
        ok, encoded = cv2.imencode(".jpg", np.full(shape, i * 25, dtype=np.uint8))
        assert ok
        jpegs.append(encoded.tobytes())
    monkeypatch.setattr(writer, "read_episode_jpegs", lambda root, episode: jpegs)
    metadata = {"active_sides": ["right"]}
    openings = np.column_stack((np.zeros(7), [0.8, 0.8, 0.8, 0.2, 0.8, 0.8, 0.8]))
    monkeypatch.setattr(reader, "load_local_episode_state_table",
                        lambda *args, **kwargs: ({"handumi": metadata}, None, None))
    monkeypatch.setattr(writer, "read_normalized", lambda *_: openings)
    episode = writer.EpisodeResult(
        0, np.arange(2, 5, dtype=np.float32)[:, None], np.arange(3, 6, dtype=np.float32)[:, None],
        "test", source_episode_index=4, source_start_frame_index=2,
    )
    root = tmp_path / "out"
    written = writer.write_dataset(
        output_root=root, source_root=tmp_path,
        source_info={"features": {RIGHT_WRIST: {"dtype": "image", "shape": list(shape)}}},
        episodes=[episode], robot_type="rm75b", joint_names=["joint1"], fps=30,
    )
    assert written.output_episode_indices == {0: 0}
    data_file = next((root / "data").rglob("*.parquet"))
    rows = pq.read_table(data_file)
    assert [item["bytes"] for item in rows[RIGHT_WRIST].to_pylist()] == jpegs[2:5]
    assert rows["observation.state"].to_pylist() == [[2], [3], [4]]
    assert rows["action"].to_pylist() == [[3], [4], [5]]
    assert rows["frame_index"].to_pylist() == [0, 1, 2]
    meta_file = next((root / "meta/episodes").rglob("*.parquet"))
    assert pq.read_table(meta_file)["source_frame_start"].to_pylist() == [2]


@pytest.mark.parametrize("failure", ["partial", "debug", "all", "write"])
def test_convert_reports_jpeg_read_errors_per_episode(run_conversion, tmp_path, monkeypatch, failure):
    """验证坏图回合、全部读取失败和输出写入失败各自的发布结果。"""
    import cv2
    import pyarrow as pa
    import pyarrow.parquet as pq

    import handumi.dataset
    from handumi.dataset import writer
    from handumi.dataset.jpeg import RIGHT_WRIST, read_episode_jpegs

    run, output = run_conversion
    shape = (48, 64, 3)
    ok, encoded = cv2.imencode(".jpg", np.zeros(shape, dtype=np.uint8))
    assert ok
    jpeg = encoded.tobytes()
    payloads = [jpeg, None, b"\xff\xd8invalid\xff\xd9", jpeg]
    if failure == "all":
        payloads[0] = payloads[3] = None
    source_info = {
        "total_episodes": len(payloads), "fps": 30,
        "features": {RIGHT_WRIST: {"dtype": "image", "shape": list(shape)}},
    }
    episodes_file = tmp_path / "meta/episodes/chunk-000/file-000.parquet"
    episodes_file.parent.mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text(json.dumps(source_info), encoding="utf-8")
    pq.write_table(pa.table({
        "episode_index": list(range(len(payloads))),
        "length": [3] * len(payloads),
        "data/chunk_index": [0] * len(payloads),
        "data/file_index": [0] * len(payloads),
    }), episodes_file)
    data_file = tmp_path / "data/chunk-000/file-000.parquet"
    data_file.parent.mkdir(parents=True)
    pq.write_table(pa.table({
        "episode_index": np.repeat(np.arange(len(payloads)), 3),
        "frame_index": [0, 1, 2] * len(payloads),
        RIGHT_WRIST: pa.array(
            [{"bytes": payload, "path": None} for payload in payloads for _ in range(3)],
            type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
        ),
    }), data_file)
    monkeypatch.setattr(handumi.dataset, "ensure_metadata", lambda **kw: source_info)
    monkeypatch.setattr(handumi.dataset, "load_raw_episode",
                        lambda **kw: SimpleNamespace(states=np.zeros((3, 16))))
    monkeypatch.setattr(conversion, "_load_source_tasks",
                        lambda root: {i: f"task {i}" for i in range(len(payloads))})
    monkeypatch.setattr(conversion, "_deployment_calibration_metadata", lambda args: None)
    monkeypatch.setattr(conversion, "load_embodiment", lambda robot: SimpleNamespace(
        config=SimpleNamespace(kind="rm75b", canonical_gripper_column="normalized"),
    ))
    monkeypatch.setattr(conversion, "_output_joint_names", lambda *args: [f"joint{i}" for i in range(8)])

    def solve(*, args, source_episode_index, episode_index, task, **kwargs):
        """给每个 IK 结果附带源回合编号，供验证诊断重编号。"""
        args.ik_reports.append({"source_episode_index": source_episode_index})
        if args.debug:
            args.debug_diagnostics[episode_index] = source_episode_index
        values = np.full((2, 8), source_episode_index, dtype=np.float32)
        return writer.EpisodeResult(episode_index, values, values, task, source_episode_index)

    diagnostics = {}
    monkeypatch.setattr(conversion, "process_episode", solve)
    monkeypatch.setattr(conversion.ik_debug, "write_diagnostics",
                        lambda root, episode, source: diagnostics.update({episode: source}))
    if failure == "write":
        def fail_write(*args, **kwargs):
            """模拟输出分片落盘失败。"""
            raise OSError("disk full")

        monkeypatch.setattr(writer, "_write_jpeg_parquet", fail_write)
        with pytest.raises(OSError, match="disk full"):
            run(["--debug"], real_writer=True)
        assert not output.exists()
        return

    if failure == "all":
        with pytest.raises(SystemExit) as exc:
            run(real_writer=True)
        assert exc.value.code == 1
        assert sorted(path.name for path in (output / "meta").iterdir()) == ["conversion_report.json"]
        assert not (output / "data").exists()
        report = json.loads((output / "meta/conversion_report.json").read_text())
        assert report["summary"] == {"total": 4, "succeeded": 0, "failed": 4}
        assert {ep["stage"] for ep in report["episodes"]} == {"load"}
        return

    report = run(["--debug"] if failure == "debug" else [], real_writer=True)
    assert report["summary"] == {"total": 4, "succeeded": 2, "failed": 2}
    first, missing, corrupt, last = report["episodes"]
    assert first["output_episode_index"] == 0 and last["output_episode_index"] == 1
    assert missing["stage"] == corrupt["stage"] == "load"
    assert "缺少完整的内嵌 JPEG" in missing["reason"]
    assert "JPEG 第 0 帧无法解码" in corrupt["reason"]
    assert "output_episode_index" not in missing and "output_episode_index" not in corrupt
    info = writer.load_info(output)
    assert (info["total_episodes"], info["total_frames"], info["total_tasks"]) == (2, 4, 2)
    assert info["handumi"]["converted_source_episodes"] == 2
    assert [ep["source_episode_index"] for ep in info["handumi"]["ik_fidelity"]] == [0, 3]
    meta = pq.read_table(output / "meta/episodes/chunk-000/file-000.parquet")
    assert meta["source_episode_index"].to_pylist() == [0, 3]
    assert meta["dataset_from_index"].to_pylist() == [0, 2]
    assert read_episode_jpegs(output, 0) == read_episode_jpegs(output, 1) == [jpeg, jpeg]
    assert diagnostics == ({0: 0, 1: 3} if failure == "debug" else {})

def test_completion_summary_prints_independent_tcp_peaks(capsys, tmp_path):
    """不同源帧出现位置与朝向峰值时，分别显示帧号和物理单位。"""
    from handumi.scripts.conversion_report import print_report, write_report

    reason = ("IK fidelity threshold exceeded; frames (position/rotation): "
              "12: 24.10mm/4.30deg, 15: 3.20mm/8.50deg")
    report = write_report(tmp_path, source="local/test", robot="rm75b", output=tmp_path,
                          episodes=[dict(source_episode_index=7, status="failed",
                                         stage="conversion", reason=reason)])
    path = tmp_path / "meta/conversion_report.json"
    print_report(report, path)
    text = capsys.readouterr().out
    assert "源回合 7 [IK 转换]：TCP 超差 2 帧" in text
    assert "最大位置误差 24.10 mm（帧 12）" in text
    assert "最大朝向误差 8.50°（帧 15）" in text
    assert json.loads(path.read_text())["episodes"][0]["reason"] == reason
