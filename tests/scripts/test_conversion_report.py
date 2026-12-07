"""验证转换报告的逐段结果、编号映射与失败路径。"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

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
                        lambda *a: SimpleNamespace(source="test"))

    def profile(parser, args):
        """提供主流程打印所需的合成标定。"""
        args.deployment_selection = SimpleNamespace(path="synthetic")

    monkeypatch.setattr(conversion, "_resolve_cli_profile", profile)
    monkeypatch.setattr(handumi.cache, "configure_jax_runtime", lambda **kw: None)
    monkeypatch.setattr(conversion, "_shared_conversion_runtime", lambda args: None)
    monkeypatch.setattr(conversion, "presolve_episodes", lambda *a, **kw: {})
    monkeypatch.setattr(conversion, "_load_source_tasks", lambda root: {})

    def write(root, *args, **kwargs):
        """用标志文件确认只有成功结果才触发数据写入。"""
        root.mkdir(parents=True, exist_ok=True)
        (root / "dataset-written").touch()

    monkeypatch.setattr(conversion, "_write_conversion", write)

    def run(extra=(), *, quality=False):
        """执行 CLI 并读取最终位置的报告。"""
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
    assert "转换报告" in text
    if mode != "success":
        assert "episode 1 [读取]: missing episode file" in text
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
    assert "episode 1 [录制质量]" in capsys.readouterr().out


def test_dry_run_has_no_report(run_conversion):
    """仅打印转换计划时不生成输出目录。"""
    run, output = run_conversion
    assert run(["--dry-run"]) is None
    assert not output.exists()
