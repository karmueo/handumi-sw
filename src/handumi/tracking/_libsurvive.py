"""通过 ctypes 调用原生 libhandumi_survive.so（libsurvive 包装层）。"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from handumi.robots.utils import quat_normalize
from handumi.tracking.lighthouse import LightBatch

_ERROR_BUFFER_SIZE = 1024
_ENV_LIBRARY_PATH = "HANDUMI_SURVIVE_LIB"
_DEFAULT_RELATIVE_LIB = Path(
    "external_dependencies/libsurvive/build/handumi_survive/libhandumi_survive.so"
)
DEFAULT_SURVIVE_CONFIGFILE = Path("configs/calibration/lighthouse_config.json")


class _CHandumiSurviveSample(ctypes.Structure):
    """与 native/handumi_survive/handumi_survive.h 对应的 C 结构体布局。"""

    _fields_ = [
        ("pos", ctypes.c_double * 3),
        ("quat_wxyz", ctypes.c_double * 4),
        ("device_time_s", ctypes.c_double),
        ("pose_monotonic_ns", ctypes.c_int64),
        ("pose_sequence", ctypes.c_uint64),
        ("connected", ctypes.c_int32),
        ("pose_valid", ctypes.c_int32),
        ("battery_valid", ctypes.c_int32),
        ("battery_percent", ctypes.c_int32),
        ("battery_charging", ctypes.c_int32),
        ("serial", ctypes.c_char * 32),
        ("codename", ctypes.c_char * 16),
    ]


@dataclass(frozen=True)
class SurviveStepSample:
    """单次原生轮询解码后的 Tracker 状态快照。"""

    pos: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    device_time_s: float
    pose_monotonic_ns: int
    pose_sequence: int
    connected: bool
    pose_valid: bool
    battery_valid: bool
    battery_percent: int
    battery_charging: bool
    serial: str = ""
    codename: str = ""


def survive_pose_to_pose7(
    pos: tuple[float, float, float] | np.ndarray,
    quat_wxyz: tuple[float, float, float, float] | np.ndarray,
) -> np.ndarray:
    """将 libsurvive 的位置和 (qw, qx, qy, qz) 四元数转换为 handumi pose7 (x, y, z, qx, qy, qz, qw)。"""
    position = np.asarray(pos, dtype=np.float64).reshape(3)
    wxyz = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    if not np.isfinite(position).all() or not np.isfinite(wxyz).all():
        raise ValueError("libsurvive 位姿包含非有限数值")
    norm = float(np.linalg.norm(wxyz))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("libsurvive 四元数模长为零")
    xyzw = quat_normalize(np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]], dtype=np.float64))
    return np.r_[position, xyzw].astype(np.float32)


def find_handumi_survive_library(explicit_path: str | Path | None = None) -> Path:
    """按显式路径、环境变量、仓库默认构建路径与系统库的顺序定位 libhandumi_survive.so。"""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_value = os.environ.get(_ENV_LIBRARY_PATH)
    if env_value:
        candidates.append(Path(env_value))

    # 从当前模块目录向上搜索仓库根目录中的默认构建产物。
    for parent in Path(__file__).resolve().parents:
        candidate = parent / _DEFAULT_RELATIVE_LIB
        if candidate not in candidates:
            candidates.append(candidate)

    cwd_candidate = Path.cwd() / _DEFAULT_RELATIVE_LIB
    if cwd_candidate not in candidates:
        candidates.append(cwd_candidate)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    system_lib = ctypes.util.find_library("handumi_survive")
    if system_lib:
        return Path(system_lib)

    searched = "、".join(str(path) for path in candidates[:3])
    raise RuntimeError(
        "未找到原生 libsurvive 包装库 libhandumi_survive.so"
        f"（已检查：{searched}）。请先运行 `bash install.sh --device vive` 构建原生库，"
        f"或通过环境变量 {_ENV_LIBRARY_PATH} 指定动态库路径。"
    )


def resolve_survive_configfile_path(
    configfile: str | Path | None = None,
) -> Path:
    """解析 libsurvive 基站配置文件的绝对路径，默认指向项目内的 lighthouse_config.json。

    原生 libsurvive 在接收到首字符为字母的相对路径时会拼接到 ``~/.config/libsurvive/`` 下，
    因此此处统一展开用户目录并转为绝对路径，确保读写预期文件。
    """
    if configfile is not None and str(configfile).strip():
        return Path(configfile).expanduser().resolve()

    cwd_candidate = Path.cwd() / DEFAULT_SURVIVE_CONFIGFILE
    if (Path.cwd() / "configs" / "calibration").is_dir():
        return cwd_candidate.resolve()

    for parent in Path(__file__).resolve().parents:
        if (parent / "configs" / "calibration").is_dir():
            return (parent / DEFAULT_SURVIVE_CONFIGFILE).resolve()

    return cwd_candidate.resolve()


def _bind_library(library_path: Path) -> ctypes.CDLL:
    """加载动态库并声明导出函数的参数与返回类型。"""
    lib = ctypes.CDLL(str(library_path))
    lib.handumi_survive_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.handumi_survive_open.restype = ctypes.c_void_p

    if hasattr(lib, "handumi_survive_open_with_frame"):
        lib.handumi_survive_open_with_frame.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.handumi_survive_open_with_frame.restype = ctypes.c_void_p

    if hasattr(lib, "handumi_survive_load_frame_file"):
        lib.handumi_survive_load_frame_file.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.handumi_survive_load_frame_file.restype = ctypes.c_int

    if hasattr(lib, "handumi_survive_transform_pose"):
        lib.handumi_survive_transform_pose.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.handumi_survive_transform_pose.restype = ctypes.c_int

    if hasattr(lib, "handumi_survive_read_lighthouse"):
        lib.handumi_survive_read_lighthouse.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(LightBatch), ctypes.c_size_t,
        ]
        lib.handumi_survive_read_lighthouse.restype = ctypes.c_int

    lib.handumi_survive_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CHandumiSurviveSample),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.handumi_survive_step.restype = ctypes.c_int

    lib.handumi_survive_close.argtypes = [ctypes.c_void_p]
    lib.handumi_survive_close.restype = None
    return lib


class LibsurviveBackend:
    """基于 ctypes 的进程内 libsurvive 后端实现。"""

    def __init__(self, library_path: str | Path | None = None) -> None:
        """保存可选的动态库覆盖路径；构造时不加载库或访问硬件。"""
        self._explicit_library_path = library_path
        self._lib: ctypes.CDLL | None = None
        self._handle: int | None = None

    def open(
        self,
        serial: str,
        *,
        configfile: str | Path | None = None,
        frame_file: str | Path | None = None,
        lock_scene: bool = False,
        verbosity: int = 0,
    ) -> None:
        """打开 libsurvive 会话；失败时抛出包含诊断说明的 RuntimeError。"""
        if self._handle is not None:
            raise RuntimeError("libsurvive 会话已打开")
        if self._lib is None:
            path = find_handumi_survive_library(self._explicit_library_path)
            self._lib = _bind_library(path)

        err_buf = ctypes.create_string_buffer(_ERROR_BUFFER_SIZE)
        serial_bytes = serial.encode("utf-8") if serial else None
        resolved_config = resolve_survive_configfile_path(configfile)
        resolved_config.parent.mkdir(parents=True, exist_ok=True)
        config_bytes = str(resolved_config).encode("utf-8")
        frame_bytes = str(frame_file).encode("utf-8") if frame_file else None
        if frame_bytes is not None:
            if not hasattr(self._lib, "handumi_survive_open_with_frame"):
                raise RuntimeError(
                    "当前 libhandumi_survive.so 不支持桌面帧文件加载，"
                    "请先运行 `bash install.sh --device vive` 重新编译原生库。"
                )
            handle = self._lib.handumi_survive_open_with_frame(
                serial_bytes,
                config_bytes,
                frame_bytes,
                int(bool(lock_scene)),
                int(verbosity),
                err_buf,
                len(err_buf),
            )
        else:
            handle = self._lib.handumi_survive_open(
                serial_bytes,
                config_bytes,
                int(bool(lock_scene)),
                int(verbosity),
                err_buf,
                len(err_buf),
            )
        if not handle:
            detail = err_buf.value.decode("utf-8", errors="replace").strip()
            raise RuntimeError(detail or "无法初始化 libsurvive 会话")
        self._handle = int(handle)

    def read_lighthouse(self) -> LightBatch:
        """首次开启诊断，随后在轮询线程中读取并清空自上个窗口以来的光扫。"""
        if self._lib is None or self._handle is None:
            raise RuntimeError("libsurvive 会话尚未打开")
        read = getattr(self._lib, "handumi_survive_read_lighthouse", None)
        batch = LightBatch()
        if read is None or read(self._handle, ctypes.byref(batch), ctypes.sizeof(batch)):
            raise RuntimeError(
                "无法读取 Lighthouse 诊断，请运行 bash install.sh --device vive 重新编译原生库，"
                "或指定 --no-lighthouse-diagnostics 仅录制图像和位姿"
            )
        return batch

    def step(self) -> SurviveStepSample:
        """执行一次底层轮询并返回最新位姿与电量快照。"""
        if self._lib is None or self._handle is None:
            raise RuntimeError("libsurvive 会话尚未打开")
        raw = _CHandumiSurviveSample()
        err_buf = ctypes.create_string_buffer(_ERROR_BUFFER_SIZE)
        status = self._lib.handumi_survive_step(
            self._handle,
            ctypes.byref(raw),
            err_buf,
            len(err_buf),
        )
        if status != 0:
            detail = err_buf.value.decode("utf-8", errors="replace").strip()
            raise RuntimeError(detail or f"libsurvive 轮询失败（status={status}）")
        return SurviveStepSample(
            pos=(float(raw.pos[0]), float(raw.pos[1]), float(raw.pos[2])),
            quat_wxyz=(
                float(raw.quat_wxyz[0]),
                float(raw.quat_wxyz[1]),
                float(raw.quat_wxyz[2]),
                float(raw.quat_wxyz[3]),
            ),
            device_time_s=float(raw.device_time_s),
            pose_monotonic_ns=int(raw.pose_monotonic_ns),
            pose_sequence=int(raw.pose_sequence),
            connected=bool(raw.connected),
            pose_valid=bool(raw.pose_valid),
            battery_valid=bool(raw.battery_valid),
            battery_percent=int(raw.battery_percent),
            battery_charging=bool(raw.battery_charging),
            serial=raw.serial.decode("utf-8", errors="replace"),
            codename=raw.codename.decode("utf-8", errors="replace"),
        )

    def close(self) -> None:
        """关闭底层 libsurvive 会话；可安全重复调用。"""
        if self._lib is not None and self._handle is not None:
            handle = self._handle
            self._handle = None
            self._lib.handumi_survive_close(handle)


__all__ = [
    "DEFAULT_SURVIVE_CONFIGFILE",
    "LibsurviveBackend",
    "SurviveStepSample",
    "find_handumi_survive_library",
    "resolve_survive_configfile_path",
    "survive_pose_to_pose7",
]
