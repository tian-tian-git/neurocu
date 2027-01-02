"""子进程环境清理与 GUI/Electron 安全启动。

智能体 Bash/Node 宿主环境常带有 ELECTRON_RUN_AS_NODE=1（以及其它 ELECTRON_* 变量），
直接 Popen 启动 Electron 客户端会让其以纯 Node 模式秒退。本模块在启动前清理这些变量，
并在启动前统一开启 Per-Monitor DPI awareness。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
from typing import Any, Callable, Mapping, Optional, Sequence

from neurocu.dpi import ensure_dpi_awareness

__all__ = [
    "clean_electron_env",
    "launch_process",
    "launch_electron_app",
    "restart_client_for_hwnd",
]


def clean_electron_env(
    env: Optional[Mapping[str, Any]] = None,
    *,
    extra_env: Optional[Mapping[str, Any]] = None,
    strip_electron_prefix: bool = True,
    keep: Sequence[str] = (),
) -> dict[str, Any]:
    """返回清理后的子进程环境字典副本（不修改调用方原字典）。

    - 始终移除大小写不敏感的 ELECTRON_RUN_AS_NODE（含 extra_env 中误带的同名键）；
    - strip_electron_prefix=True（默认）时一并清理 ELECTRON_* 变量，可用 keep 显式保留白名单。
    """
    merged: dict[str, Any] = dict(os.environ if env is None else env)
    if extra_env:
        merged.update(extra_env)
    keep_upper = {str(k).upper() for k in keep}
    cleaned: dict[str, Any] = {}
    for key, value in merged.items():
        ks = str(key)
        ku = ks.upper()
        if ku == "ELECTRON_RUN_AS_NODE":
            continue
        if strip_electron_prefix and ku.startswith("ELECTRON_") and ku not in keep_upper:
            continue
        cleaned[ks] = value
    return cleaned


def launch_process(
    args: Sequence[str] | str,
    *,
    env: Optional[Mapping[str, Any]] = None,
    extra_env: Optional[Mapping[str, Any]] = None,
    clean_electron: bool = True,
    strip_electron_prefix: bool = True,
    dpi_aware: bool = True,
    popen_fn: Optional[Callable[..., Any]] = None,
    **popen_kwargs: Any,
) -> Any:
    """启动子进程：默认清理 Electron 宿主环境变量并确保 DPI 感知，返回 Popen 对象。

    env 为 None 时基于当前 os.environ 构造副本；提供 env 时尊重调用方给定基础环境。
    """
    if dpi_aware:
        ensure_dpi_awareness()
    child_env = clean_electron_env(
        env, extra_env=extra_env, strip_electron_prefix=strip_electron_prefix
    ) if clean_electron else dict(os.environ if env is None else env)
    spawn = popen_fn if popen_fn is not None else subprocess.Popen
    return spawn(list(args) if not isinstance(args, str) else args, env=child_env, **popen_kwargs)


def launch_electron_app(
    exe_path: str,
    args: Sequence[str] = (),
    **kwargs: Any,
) -> Any:
    """启动 Electron 客户端（强制清理 ELECTRON_RUN_AS_NODE / ELECTRON_*，开启 DPI 感知）。"""
    kwargs["clean_electron"] = True
    kwargs["dpi_aware"] = True
    return launch_process([str(exe_path), *[str(a) for a in args]], **kwargs)


# ---------------------------------------------------------------- 按目标窗口 PID 重启客户端


def _pid_for_hwnd(hwnd: int) -> int:
    if sys.platform != "win32" or not hwnd:
        return 0
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    pid = wt.DWORD(0)
    u32.GetWindowThreadProcessId(wt.HWND(int(hwnd)), ctypes.byref(pid))
    return int(pid.value)


def _image_path_for_pid(pid: int) -> str:
    """通过 QueryFullProcessImageNameW 获取目标进程 exe 完整路径；失败返回空串。"""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k32.OpenProcess.restype = wt.HANDLE
    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
    h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(len(buf))
        if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)) and size.value > 0:
            return buf[:size.value]
        return ""
    finally:
        k32.CloseHandle(h)


def _terminate_pid(pid: int, timeout_ms: int = 5000) -> bool:
    """只终止指定 PID 的进程（绝不使用按映像名 taskkill，避免误杀同名其它客户端）。"""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k32.OpenProcess.restype = wt.HANDLE
    k32.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
    k32.TerminateProcess.restype = wt.BOOL
    k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    k32.WaitForSingleObject.restype = wt.DWORD
    k32.CloseHandle.argtypes = [wt.HANDLE]
    h = k32.OpenProcess(0x0001 | 0x00100000, False, int(pid))  # TERMINATE | SYNCHRONIZE
    if not h:
        return False
    try:
        if not k32.TerminateProcess(h, 0):
            return False
        return int(k32.WaitForSingleObject(h, max(100, int(timeout_ms)))) == 0  # WAIT_OBJECT_0
    finally:
        k32.CloseHandle(h)


def restart_client_for_hwnd(
    hwnd: int,
    *,
    extra_args: Sequence[str] = (),
    cwd: Optional[str] = None,
    env: Optional[Mapping[str, Any]] = None,
    popen_fn: Optional[Callable[..., Any]] = None,
) -> bool:
    """重启指定窗口所属客户端进程（先取 exe 路径→仅终止该 PID→以干净 Electron 环境重启）。

    安全保护：拒绝 pid<=4 及当前 Python 自身 PID；取不到 exe 路径时不终止进程。
    """
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        pid = int(_pid_for_hwnd(int(hwnd)) or 0)
        if pid <= 4 or pid == os.getpid():
            return False
        exe_path = _image_path_for_pid(pid)
        if not exe_path:
            return False
        if not _terminate_pid(pid):
            return False
        popen_kwargs: dict[str, Any] = {"popen_fn": popen_fn} if popen_fn is not None else {}
        proc = launch_process(
            [exe_path, *[str(a) for a in extra_args]],
            env=env, clean_electron=True, dpi_aware=True, cwd=cwd, **popen_kwargs,
        )
        return proc is not None
    except Exception:
        return False
