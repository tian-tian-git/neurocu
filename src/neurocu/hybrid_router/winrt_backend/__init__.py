"""自包含内化的 WinRT OCR 长驻客户端（无跨目录 import、不修改 sys.path）。"""
from .client import OcrEngineError, OcrTimeoutError, OcrWorkerCrashedError, WinRtOcrClient

__all__ = ["WinRtOcrClient", "OcrEngineError", "OcrTimeoutError", "OcrWorkerCrashedError"]
