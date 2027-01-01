"""WinRT 离线 OCR 旁路 + 长驻 PowerShell worker + LRU 哈希缓存边带包。"""
from .client import OcrEngineError, OcrTimeoutError, OcrWorkerCrashedError, WinRtOcrClient
from .sideband import OcrSideband
from .types_def import OcrLineBox, OcrResult, OcrWordBox, map_bbox_to_screen, to_bbox

__all__ = [
    "WinRtOcrClient",
    "OcrSideband",
    "OcrResult",
    "OcrWordBox",
    "OcrLineBox",
    "ProbeWorkerTransport",
    "OcrEngineError",
    "OcrTimeoutError",
    "OcrWorkerCrashedError",
    "map_bbox_to_screen",
    "to_bbox",
]


class ProbeWorkerTransport:
    """离线探针 transport：用假 worker 响应验证协议解析，不启动任何子进程。"""

    def __init__(self, engine_lang: str = "zh-Hans-CN") -> None:
        self.engine_lang = engine_lang
        self.requests: list[dict] = []

    def handle_line(self, line: str) -> dict:
        import json
        req = json.loads(line)
        self.requests.append(req)
        if req.get("cmd") == "ping":
            return {"id": req.get("id"), "ok": True, "pong": True, "engine_lang": self.engine_lang}
        if req.get("cmd") == "quit":
            return {"id": req.get("id"), "ok": True, "bye": True}
        return {"id": req.get("id"), "ok": False, "error": "unknown_cmd"}
