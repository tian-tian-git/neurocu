"""本地测试页与 127.0.0.1 随机端口 HTTP 服务（仅离线本地，绝不访问公网）。"""
from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path

PAGES_DIR = Path(__file__).resolve().parent / "pages"


class LocalPageServer:
    """线程化 http.server，绑定 127.0.0.1 随机空闲端口，服务 tests/pages。"""

    def __init__(self, directory: Path | None = None):
        directory = directory or PAGES_DIR
        handler = functools.partial(QuietHandler, directory=str(directory))
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "LocalPageServer":
        self._thread.start()
        return self

    def url(self, page: str) -> str:
        return f"http://127.0.0.1:{self.port}/{page}"

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "LocalPageServer":
        return self.start()

    def __exit__(self, *exc):
        self.stop()


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # 静默访问日志
        pass