"""验证转换的多线程预求解配置、缓存选择、stdout 隔离与失败复用。"""

from __future__ import annotations

import argparse
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from handumi.dataset import parallel
from handumi.scripts import conversion
from handumi.scripts.replay import replay_prepare


def test_jobs_parser_defaults_overrides_and_rejects_invalid_values() -> None:
    """默认八并发，显式参数和无效值在解析时生效。"""
    parser = conversion.build_parser()
    assert parser.parse_args(["dataset", "--robot", "rm75b"]).jobs == 12
    assert parser.parse_args(["dataset", "--robot", "rm75b", "--jobs", "1"]).jobs == 1
    assert parser.parse_args(["dataset", "--robot", "rm75b", "--jobs", "12"]).jobs == 12
    for value in ("0", "-2", "abc"):
        with pytest.raises(SystemExit):
            parser.parse_args(["dataset", "--robot", "rm75b", "--jobs", value])


def test_conversion_worker_limit_respects_cpus_and_small_batches(monkeypatch) -> None:
    """转换允许小批次并行，其他调用保留原降档策略。"""
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 3)
    assert parallel.resolve_jobs(8, 2, min_episodes_per_job=1) == 2
    assert parallel.resolve_jobs(8, 10, min_episodes_per_job=1) == 3
    assert parallel.resolve_jobs(1, 10, min_episodes_per_job=1) == 1
    assert parallel.resolve_jobs(8, 2) == 1


def test_presolve_one_uses_worker_state_and_defers_failure(monkeypatch) -> None:
    """求解调用读取状态；单段异常和 SystemExit 都保留错误供主流程处理。"""
    args = argparse.Namespace(marker=17)
    monkeypatch.setattr(
        conversion, "_replay_args_for_episode",
        lambda config, episode: (config.marker, episode),
    )

    def solve(replay_args):
        """按段返回结果或模拟求解错误。"""
        marker, episode = replay_args
        if episode == 1:
            raise ValueError("invalid segment")
        if episode == 2:
            raise SystemExit("strict failure")
        return {"qpos": np.array([marker, episode]), "extra": "ignored"}

    monkeypatch.setattr(replay_prepare, "prepare_episode", solve)
    state = conversion._presolve_worker_state(args=args)
    np.testing.assert_array_equal(conversion._presolve_one(0, state)["rollout"]["qpos"], [17, 0])
    assert "invalid segment" in conversion._presolve_one(1, state)["error"]
    failed = conversion._presolve_one(2, state)
    assert "strict failure" in failed["error"]
    assert failed["is_system_exit"] is True


def test_thread_pool_presolve_preserves_order_isolates_stdout_and_continues_after_error(
    monkeypatch, capsys
) -> None:
    """多线程共享同进程状态，乱序完成不影响结果且隔离各自打印输出。"""
    args = argparse.Namespace(
        marker=17,
        no_solve_cache=True,
        refresh_cache=False,
        debug=False,
        max_ik_position_error_m=0.005,
        max_ik_rotation_error_deg=5.0,
    )
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(
        conversion, "_replay_args_for_episode",
        lambda config, episode: (config.marker, episode),
    )
    seen_threads: set[int] = set()
    lock = threading.Lock()

    def solve(replay_args):
        """模拟乱序耗时、独立 stdout 打印与局部异常/确定性失败。"""
        marker, episode = replay_args
        with lock:
            seen_threads.add(threading.get_ident())
        print(f"noisy worker log episode={episode}")
        if episode == 3:
            time.sleep(0.08)
        if episode == 1:
            raise ValueError("invalid segment")
        if episode == 4:
            raise SystemExit("deterministic failure")
        return {
            "qpos": np.array([[marker, episode]], dtype=np.float32),
            "frame_indices": np.array([0]),
            "left_pos_error_m": np.array([0.0]),
            "right_pos_error_m": np.array([0.0]),
            "left_rot_error_deg": np.array([0.0]),
            "right_rot_error_deg": np.array([0.0]),
        }

    monkeypatch.setattr(replay_prepare, "prepare_episode", solve)
    result = conversion.presolve_episodes(args, [3, 1, 2, 4], jobs=4)
    out = capsys.readouterr().out
    assert "4 episodes across 4 workers" in out
    assert "noisy worker log" not in out
    assert list(result) == [3, 2]
    np.testing.assert_array_equal(result[3]["qpos"], [[17, 3]])
    np.testing.assert_array_equal(result[2]["qpos"], [[17, 2]])
    assert len(seen_threads) >= 2
    assert os.getpid() == os.getpid()
    assert args._presolve_failures == {4: "deterministic failure"}


def test_presolve_mixed_cache_and_in_memory_reuse(monkeypatch, capsys) -> None:
    """已缓存回合写入内存供主循环直接复用，不重复读取磁盘缓存。"""
    args = argparse.Namespace(
        debug=False,
        no_solve_cache=False,
        refresh_cache=False,
        max_ik_position_error_m=0.005,
        max_ik_rotation_error_deg=5.0,
    )
    cached_ep2 = {
        "qpos": np.array([[2.0]], dtype=np.float32),
        "frame_indices": np.array([0]),
        "left_pos_error_m": np.array([0.0]),
        "right_pos_error_m": np.array([0.0]),
        "left_rot_error_deg": np.array([0.0]),
        "right_rot_error_deg": np.array([0.0]),
    }
    monkeypatch.setattr(
        conversion, "_cached_solve_for",
        lambda _args, ep: cached_ep2 if ep == 2 else None,
    )
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(conversion, "_replay_args_for_episode", lambda _args, ep: ep)
    monkeypatch.setattr(
        replay_prepare, "prepare_episode",
        lambda ep: (
            {"qpos": np.array([[float(ep)]], dtype=np.float32),
             "frame_indices": np.array([0]),
             "left_pos_error_m": np.array([0.0]),
             "right_pos_error_m": np.array([0.0]),
             "left_rot_error_deg": np.array([0.0]),
             "right_rot_error_deg": np.array([0.0])}
            if ep == 3 else (_ for _ in ()).throw(SystemExit("ik failed"))
        ),
    )

    args.presolved = conversion.presolve_episodes(args, [3, 2, 1], jobs=8)
    assert list(args.presolved) == [3]
    assert args._cached_rollouts == {2: cached_ep2}
    assert args._presolve_failures == {1: "ik failed"}
    assert "2 episodes across 2 workers" in capsys.readouterr().out

    # 主循环消费时不得再次读取磁盘缓存或调用 prepare_episode。
    monkeypatch.setattr(
        replay_prepare, "load_prepared_episode",
        lambda *_: pytest.fail("unexpected disk cache reload"),
    )
    monkeypatch.setattr(
        replay_prepare, "prepare_episode",
        lambda *_: pytest.fail("unexpected re-solve"),
    )
    assert conversion._solve_with_replay_pipeline(args=args, source_episode_index=3) is args.presolved[3]
    assert conversion._solve_with_replay_pipeline(args=args, source_episode_index=2) is cached_ep2
    with pytest.raises(SystemExit, match="ik failed"):
        conversion._solve_with_replay_pipeline(args=args, source_episode_index=1)


def test_cached_and_sequential_batches_do_not_create_pool(monkeypatch) -> None:
    """全部缓存命中或只有一个并发度时不创建线程池。"""
    monkeypatch.setattr(
        conversion, "ThreadPoolExecutor",
        lambda *args, **kwargs: pytest.fail("unexpected pool"),
    )
    monkeypatch.setattr(conversion, "_cached_solve_for", lambda *_: {})
    assert conversion.presolve_episodes(argparse.Namespace(), [0, 1], jobs=8) == {}
    monkeypatch.setattr(conversion, "_cached_solve_for", lambda *_: None)
    assert conversion.presolve_episodes(argparse.Namespace(), [0, 1], jobs=1) == {}


def test_complete_cache_and_refresh(monkeypatch) -> None:
    """完整缓存命中无需预求解；刷新和禁用缓存跳过所有缓存。"""
    args = argparse.Namespace(
        no_solve_cache=False, refresh_cache=False, root="dataset", embodiment="rm75b"
    )
    monkeypatch.setattr(conversion, "_replay_args_for_episode", lambda _args, ep: SimpleNamespace(episode=ep))
    cached = {"qpos": np.array([1])}
    monkeypatch.setattr(replay_prepare, "load_prepared_episode", lambda replay_args: cached)
    assert conversion._cached_solve_for(args, 1) is cached
    args.refresh_cache = True
    assert conversion._cached_solve_for(args, 1) is None
    args.refresh_cache = False
    args.no_solve_cache = True
    assert conversion._cached_solve_for(args, 1) is None


def test_probe_cached_solve_skips_known_failures_without_resolving(monkeypatch, capsys) -> None:
    """缓存探查命中确定性失败时不重算且不进入缺失池，主流程直接复用失败信息。"""
    args = argparse.Namespace(
        debug=False,
        no_solve_cache=False,
        refresh_cache=False,
        max_ik_position_error_m=0.005,
        max_ik_rotation_error_deg=5.0,
    )
    ok_rollout = {
        "qpos": np.array([[1.0]], dtype=np.float32),
        "frame_indices": np.array([0]),
        "left_pos_error_m": np.array([0.0]),
        "right_pos_error_m": np.array([0.0]),
        "left_rot_error_deg": np.array([0.0]),
        "right_rot_error_deg": np.array([0.0]),
    }
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(conversion, "_replay_args_for_episode", lambda _args, ep: SimpleNamespace(episode=ep))

    def fake_load(replay_args):
        """回合 0 返回缓存成功轨迹，回合 1 抛出确定性超差异常。"""
        if replay_args.episode == 1:
            raise SystemExit("IK fidelity threshold exceeded: frame 114")
        return ok_rollout

    monkeypatch.setattr(replay_prepare, "load_prepared_episode", fake_load)
    monkeypatch.setattr(
        replay_prepare, "prepare_episode",
        lambda *_: pytest.fail("cached hit and cached strict failure must not re-solve"),
    )

    args.presolved = conversion.presolve_episodes(args, [0, 1], jobs=8)
    assert args.presolved == {}
    assert args._cached_rollouts == {0: ok_rollout}
    assert args._presolve_failures == {1: "IK fidelity threshold exceeded: frame 114"}
    assert "0 episodes; no worker pool needed" in capsys.readouterr().out

    assert conversion._solve_with_replay_pipeline(args=args, source_episode_index=0) is ok_rollout
    with pytest.raises(SystemExit, match="IK fidelity threshold exceeded: frame 114"):
        conversion._solve_with_replay_pipeline(args=args, source_episode_index=1)
