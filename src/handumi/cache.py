"""管理本机持久化缓存目录与 JAX CPU 运行时配置。"""

from __future__ import annotations

import os
from pathlib import Path

_FALSE_DISABLE_VALUES = {"", "0", "false", "no", "off"}


def disk_cache_enabled() -> bool:
    """检查是否允许读写本机持久化缓存；默认启用。"""
    raw = os.environ.get("HANDUMI_DISABLE_DISK_CACHE", "").strip().lower()
    return raw in _FALSE_DISABLE_VALUES


def cache_root() -> Path | None:
    """解析 HandUMI 本机磁盘缓存根目录；禁用时返回 None。"""
    if not disk_cache_enabled():
        return None
    explicit = os.environ.get("HANDUMI_CACHE_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "handumi"
    return Path.home() / ".cache" / "handumi"


def configure_jax_runtime(
    *,
    force_cpu: bool = False,
    single_thread_ops: bool = False,
) -> Path | None:
    """配置 JAX 运行设备、单算子线程限制及持久化编译缓存目录。

    应在导入 ``jax`` 之前调用，使 ``JAX_PLATFORMS``、``XLA_FLAGS`` 与
    ``JAX_COMPILATION_CACHE_DIR`` 生效；若 ``jax`` 已导入，则同步尝试
    更新 ``jax.config`` 中的编译缓存设置。返回生效的缓存目录或 ``None``。
    """
    if force_cpu:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    if single_thread_ops:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        flags = os.environ.get("XLA_FLAGS", "")
        if "--xla_cpu_multi_thread_eigen" not in flags:
            flags += " --xla_cpu_multi_thread_eigen=false"
        if "intra_op_parallelism_threads=" not in flags:
            flags += " intra_op_parallelism_threads=1"
        os.environ["XLA_FLAGS"] = flags.strip()

    explicit_jax_cache = os.environ.get("JAX_COMPILATION_CACHE_DIR", "").strip()
    if explicit_jax_cache:
        jax_dir: Path | None = Path(explicit_jax_cache).expanduser()
    else:
        root = cache_root()
        if root is None:
            return None
        jax_dir = root / "jax"
        try:
            jax_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(jax_dir))

    try:
        import sys

        if "jax" in sys.modules:
            jax = sys.modules["jax"]
            jax.config.update("jax_compilation_cache_dir", str(jax_dir))
            jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        else:
            # JAX 在进程首次 import 时读取这两个环境变量作为持久化门槛，
            # 显式写入默认最小值以确保所有 IK/FK 计算图均可命中磁盘缓存。
            os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
            os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    except Exception:
        pass
    return jax_dir
