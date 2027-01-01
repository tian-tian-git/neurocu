"""NeuroCU 安全闸门核心包：哈希绑定审批账本 + 禁区框硬守卫 + 反提示注入盾（纯标准库）。

"""
from .approval import ApprovalLedger, ApprovalToken
from .forbidden import ForbiddenZoneGuard
from .gate import SecurityGate
from .injection import PromptInjectionShield
from .roi_hash import dhash_region, exact_roi_hash, hamming_distance

__all__ = [
    "ApprovalLedger",
    "ApprovalToken",
    "LocalROIHasher",
    "ForbiddenZoneGuard",
    "PromptInjectionShield",
    "SecurityGate",
    "dhash_region",
    "exact_roi_hash",
    "hamming_distance",
]


class LocalROIHasher:
    """局部 ROI dHash 门面（模块级函数 ``dhash_region`` / ``hamming_distance`` 的面向对象封装）。"""

    def __init__(self, hash_size: int = 8, max_hamming: int = 2) -> None:
        self.hash_size = int(hash_size)
        self.max_hamming = int(max_hamming)

    def hash(self, pixels_bytes: bytes, width: int, height: int,
             roi_bbox=None, mode: str = "auto") -> str:
        return dhash_region(pixels_bytes, width, height, roi_bbox, self.hash_size, mode)

    def exact_hash(self, pixels_bytes: bytes, width: int, height: int, roi_bbox=None, mode: str = "auto") -> str:
        return exact_roi_hash(pixels_bytes, width, height, roi_bbox, mode)

    def distance(self, h1: str, h2: str) -> int:
        return hamming_distance(h1, h2)

    def is_same(self, h1: str, h2: str) -> bool:
        return self.distance(h1, h2) <= self.max_hamming
