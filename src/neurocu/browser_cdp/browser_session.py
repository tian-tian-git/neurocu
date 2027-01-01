"""隔离测试浏览器：独立 user-data-dir + 随机调试端口 + 无头模式，进程零残留。

红线实现：
- 绝不连接 9222：--remote-debugging-port=0 由系统分配随机空闲端口，
  真实端口从 <user-data-dir>/DevToolsActivePort 读取；若读到 9222 立即中止并杀掉自启进程。
- 绝不关闭用户的浏览器：只 terminate()/kill() 自己 Popen 的主进程 pid；
  启动前后用 tasklist 记录 chrome/msedge pid 集合差集，收尾只处理差集内进程，
  且兜底强杀前必须用命令行中的唯一 profile 路径确认归属（绝不误杀他人窗口）。
- 无头 --headless=new 不弹窗打扰机主；headed=True 可切换有头（调试用）。
"""
from __future__ import annotations

import csv
import io
import os
import tempfile
import shutil
import subprocess
import time
import uuid
from pathlib import Path

TASK_DIR = Path(tempfile.gettempdir()) / "neurocu" / "browser_profiles"
BROWSER_IMAGE_NAMES = {"chrome.exe", "msedge.exe"}

_BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def find_browser() -> str:
    """定位本机 Chrome/Edge 可执行文件；找不到抛 FileNotFoundError。"""
    for path in _BROWSER_CANDIDATES:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError("no local chrome.exe/msedge.exe found in standard locations")


def snapshot_browser_pids() -> set[int]:
    """tasklist 快照当前所有 chrome/msedge 进程 pid（只读，不影响任何进程）。"""
    result = subprocess.run(["tasklist", "/FO", "CSV", "/NH"],
                            capture_output=True, timeout=30)
    text = result.stdout.decode("latin-1", errors="replace")
    pids: set[int] = set()
    for row in csv.reader(io.StringIO(text)):
        if len(row) >= 2 and row[0].strip('"').lower() in BROWSER_IMAGE_NAMES:
            try:
                pids.add(int(row[1]))
            except ValueError:
                continue
    return pids


def _pids_using_profile(profile_dir: str) -> set[int]:
    """兜底归属确认：仅返回命令行包含本任务唯一 profile 路径的浏览器进程 pid。"""
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe' OR Name='msedge.exe'\" "
        "| Where-Object { $_.CommandLine -like '*" + profile_dir.replace("'", "''") + "*' } "
        "| ForEach-Object { $_.ProcessId }"
    )
    result = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                            capture_output=True, timeout=60)
    pids: set[int] = set()
    for line in result.stdout.decode("latin-1", errors="replace").split():
        try:
            pids.add(int(line))
        except ValueError:
            continue
    return pids


class IsolatedTestBrowser:
    """上下文管理器：启动隔离无头 Chrome/Edge，退出时只清理自己启动的进程树。

    用法：
        with IsolatedTestBrowser() as browser:
            port = browser.port            # 随机真实端口（绝不为 9222）
            url  = browser.browser_ws_url  # ws://127.0.0.1:port/devtools/browser/<id>
    """

    def __init__(self, executable_path: str | None = None, headed: bool = False,
                 profile_root: str | Path | None = None, keep_profile: bool = False,
                 startup_timeout: float = 30.0, extra_args: list[str] | None = None):
        self.executable_path = executable_path or find_browser()
        self.headed = headed
        self.keep_profile = keep_profile
        self.startup_timeout = startup_timeout
        self.extra_args = list(extra_args or [])
        root = Path(profile_root) if profile_root else TASK_DIR / "_test_profile"
        root.mkdir(parents=True, exist_ok=True)
        self.profile_dir = root / f"iso_{uuid.uuid4().hex[:12]}"
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.ws_path: str | None = None
        self._pids_before: set[int] = set()
        self._pids_diff: set[int] = set()

    # ---------------- 启动 ----------------

    def start(self) -> "IsolatedTestBrowser":
        if self.proc is not None:
            raise RuntimeError("browser already started")
        self._pids_before = snapshot_browser_pids()
        args = [
            self.executable_path,
            "--remote-debugging-port=0",
            f"--user-data-dir={self.profile_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-sync",
            "--disable-extensions",
            "--disable-popup-blocking",
            "--window-size=1280,900",
            "--hide-scrollbars",
            "--mute-audio",
            "about:blank",
        ]
        if not self.headed:
            args.insert(1, "--headless=new")
        args.extend(self.extra_args)
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        try:
            self._wait_devtools_port()
        except Exception:
            self.stop()
            raise
        if self.port == 9222:
            self.stop()
            raise RuntimeError("refusing to use port 9222 (forbidden by task brief)")
        after = snapshot_browser_pids()
        self._pids_diff = after - self._pids_before
        if self.proc.pid not in self._pids_diff:
            # 主进程应出现在差集中；不出现说明快照时机异常，记录但不影响只杀自己 pid 的原则
            self._pids_diff.add(self.proc.pid)
        return self

    def _wait_devtools_port(self) -> None:
        port_file = self.profile_dir / "DevToolsActivePort"
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"browser exited early with code {self.proc.returncode}")
            if port_file.exists():
                try:
                    content = port_file.read_text(encoding="utf-8").strip().splitlines()
                except OSError:
                    content = []
                if len(content) >= 2 and content[0].isdigit():
                    self.port = int(content[0])
                    self.ws_path = content[1].strip()
                    return
            time.sleep(0.1)
        raise TimeoutError("DevToolsActivePort not ready within startup timeout")

    @property
    def browser_ws_url(self) -> str:
        if self.port is None or not self.ws_path:
            raise RuntimeError("browser not started")
        return f"ws://127.0.0.1:{self.port}{self.ws_path}"

    @property
    def http_endpoint(self) -> str:
        if self.port is None:
            raise RuntimeError("browser not started")
        return f"http://127.0.0.1:{self.port}"

    # ---------------- 收尾（只动自己启动的进程） ----------------

    def stop(self) -> None:
        proc = self.proc
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()          # 只 terminate 自己 Popen 的主进程
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()           # 仍只杀自己的 pid
                    proc.wait(timeout=10)
            self.proc = None
        # 差集内若仍有残留（孤儿子进程等），先确认命令行归属本 profile 再强杀
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            leftover = snapshot_browser_pids() - self._pids_before
            if not leftover:
                break
            time.sleep(0.2)
        else:
            leftover = snapshot_browser_pids() - self._pids_before
        if leftover:
            ours = leftover & _pids_using_profile(str(self.profile_dir))
            for pid in sorted(ours):
                subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                               capture_output=True, timeout=30)
        self._pids_diff = snapshot_browser_pids() - self._pids_before
        if not self.keep_profile:
            shutil.rmtree(self.profile_dir, ignore_errors=True)

    def assert_no_leftover(self) -> None:
        """断言：本测试启动的浏览器进程零残留（当前 pid 集合 − 启动前集合 = ∅）。"""
        leftover = snapshot_browser_pids() - self._pids_before
        if leftover:
            raise AssertionError(f"leftover browser pids from this test: {sorted(leftover)}")

    def __enter__(self) -> "IsolatedTestBrowser":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()