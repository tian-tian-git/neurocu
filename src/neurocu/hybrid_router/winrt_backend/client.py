"""长驻 PowerShell WinRT OCR 子进程客户端（内化自 WinRT 参考客户端，完全自包含）。

- stdout / stderr 独立 daemon 线程持续消费，避免 Windows 管道缓冲写满死锁；
- 请求 id 配对，迟到响应丢弃计数；RLock 保证多线程不串包；
- 超时或子进程崩溃自动重启并抛错；close() 发送 quit + EOF，超时强杀回收；
- 临时 PNG 只写入调用方指定 work_dir（默认系统临时目录（tempfile.gettempdir()）），用完立即删除。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import queue
import subprocess
import threading
import time
import uuid
from collections import deque
from typing import Any, Callable, Optional

from ..types import OcrResult


class OcrEngineError(Exception):
    """OCR 引擎/协议失败基类。"""


class OcrTimeoutError(OcrEngineError):
    """等待 worker 响应超时。"""


class OcrWorkerCrashedError(OcrEngineError):
    """worker 进程提前退出或管道断裂。"""


class WinRtOcrClient:
    """Windows.Media.Ocr 长驻 PowerShell worker 客户端。"""

    def __init__(
        self,
        worker_script: Optional[str] = None,
        timeout_s: float = 15.0,
        startup_timeout_s: float = 25.0,
        spawn_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.worker_script = str(
            worker_script or os.path.join(os.path.dirname(os.path.abspath(__file__)), "winrt_ocr_worker.ps1")
        )
        self.timeout_s = float(timeout_s)
        self.startup_timeout_s = float(startup_timeout_s)
        self.spawn_fn = spawn_fn or self._default_spawn
        self._lock = threading.RLock()
        self._seq = 0
        self._proc: Any = None
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._queue: "queue.Queue[str]" = queue.Queue()
        self.stderr_tail: "deque[str]" = deque(maxlen=50)
        self.late_responses_dropped = 0
        self.restart_count = 0
        self.engine_lang = ""
        self._closed = False
        try:
            self._start_worker(do_ping=True)
        except Exception:
            self.close()
            raise

    def _default_spawn(self) -> Any:
        return subprocess.Popen(
            [
                "powershell.exe", "-NoProfile", "-STA", "-ExecutionPolicy",
                "Bypass", "-File", self.worker_script,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

    def _read_stdout(self, proc: Any) -> None:
        try:
            out = proc.stdout
            while True:
                line = out.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if text:
                    self._queue.put(text)
        except Exception:
            pass

    def _read_stderr(self, proc: Any) -> None:
        try:
            err = proc.stderr
            while True:
                line = err.readline()
                if not line:
                    break
                self.stderr_tail.append(line.decode("utf-8", "replace").rstrip())
        except Exception:
            pass

    def _start_worker(self, do_ping: bool) -> None:
        proc = self.spawn_fn()
        self._proc = proc
        self._queue = queue.Queue()
        self._stdout_thread = threading.Thread(target=self._read_stdout, args=(proc,), daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, args=(proc,), daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()
        if do_ping:
            resp = self._request("ping", {}, self.startup_timeout_s, allow_restart=False)
            if not resp.get("ok"):
                raise OcrEngineError("WinRT OCR unavailable: " + str(resp.get("error")))
            self.engine_lang = str(resp.get("engine_lang") or "")

    def _terminate_proc(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=3)
                    except Exception:
                        pass
        finally:
            for attr in ("stdin", "stdout", "stderr"):
                try:
                    handle = getattr(proc, attr, None)
                    if handle:
                        handle.close()
                except Exception:
                    pass
            self._proc = None

    def _restart_worker(self) -> None:
        self._terminate_proc()
        self.restart_count += 1
        self._start_worker(do_ping=False)

    def _request(
        self,
        cmd: str,
        payload: dict,
        timeout: float,
        allow_restart: bool = True,
    ) -> dict:
        with self._lock:
            if self._closed:
                raise OcrEngineError("client is closed")
            if self._proc is None or self._proc.poll() is not None:
                if allow_restart:
                    self._restart_worker()
                else:
                    raise OcrWorkerCrashedError("worker is not running")
            self._seq += 1
            req_id = f"r{self._seq}_{uuid.uuid4().hex[:6]}"
            req = {"id": req_id, "cmd": cmd}
            req.update(payload)
            raw_line = json.dumps(req, ensure_ascii=False).encode("utf-8") + b"\n"
            try:
                self._proc.stdin.write(raw_line)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                if allow_restart:
                    self._restart_worker()
                raise OcrWorkerCrashedError(f"worker stdin write failed: {exc}") from exc

            deadline = time.monotonic() + float(timeout)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if allow_restart:
                        self._restart_worker()
                    raise OcrTimeoutError(f"worker timeout after {timeout}s for cmd={cmd}")
                try:
                    raw = self._queue.get(timeout=min(0.02, remaining))
                except queue.Empty:
                    if self._proc.poll() is not None:
                        if allow_restart:
                            self._restart_worker()
                        raise OcrWorkerCrashedError("worker exited before response")
                    continue
                try:
                    resp = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(resp, dict):
                    continue
                if resp.get("id") != req_id:
                    self.late_responses_dropped += 1
                    continue
                return resp

    def is_alive(self) -> bool:
        return (not self._closed) and self._proc is not None and self._proc.poll() is None

    def ping(self) -> dict:
        return self._request("ping", {}, self.timeout_s)

    def ocr_raw(self, image_path: str) -> dict:
        resp = self._request("ocr", {"image_path": str(image_path)}, self.timeout_s)
        if not resp.get("ok"):
            raise OcrEngineError("ocr_failed: " + str(resp.get("error")))
        return resp

    def ocr_file(self, image_path: str) -> OcrResult:
        started = time.perf_counter()
        resp = self.ocr_raw(image_path)
        result = OcrResult.from_raw(resp)
        result.elapsed_ms = (time.perf_counter() - started) * 1000.0
        return result

    def ocr_png_bytes(self, png_bytes: bytes, work_dir: Optional[str] = None) -> OcrResult:
        """内存 PNG bytes -> 指定 work_dir 下唯一临时文件 -> worker 识别 -> 立即删除。"""
        if not isinstance(png_bytes, (bytes, bytearray)) or not png_bytes:
            return OcrResult()
        digest = hashlib.sha256(bytes(png_bytes)).hexdigest()
        default_work = os.path.join(
                tempfile.gettempdir(), "neurocu_hybrid_router", "ocr_tmp"
            )
        target_dir = os.path.normpath(work_dir or default_work)
        os.makedirs(target_dir, exist_ok=True)
        tmp_path = os.path.join(target_dir, f"ocr_{digest[:16]}_{uuid.uuid4().hex[:8]}.png")
        try:
            with open(tmp_path, "wb") as fp:
                fp.write(bytes(png_bytes))
            return self.ocr_file(tmp_path)
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            if proc is not None:
                try:
                    if proc.poll() is None:
                        try:
                            if proc.stdin:
                                proc.stdin.write(b'{"id":"quit","cmd":"quit"}\n')
                                proc.stdin.flush()
                        except Exception:
                            pass
                        try:
                            if proc.stdin:
                                proc.stdin.close()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=2)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                            try:
                                proc.wait(timeout=3)
                            except Exception:
                                pass
                finally:
                    for attr in ("stdin", "stdout", "stderr"):
                        try:
                            handle = getattr(proc, attr, None)
                            if handle:
                                handle.close()
                        except Exception:
                            pass
            self._proc = None
            for thread in (self._stdout_thread, self._stderr_thread):
                if thread is not None and thread.is_alive():
                    thread.join(timeout=0.5)

    def __enter__(self) -> "WinRtOcrClient":
        if self._closed:
            raise OcrEngineError("client is closed")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
