"""动作指纹与目标/文本规范化：仅输出哈希与长度，绝不外泄明文输入文本。"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .guard import StepObservation

_WS_RE = re.compile(r"\s+")
_COORD_RE = re.compile(
    r"^\s*\(?\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\)?\s*$"
)


def normalize_action_type(action_type: str) -> str:
    """规范化动作类型：去首尾空白、折叠内部空白、小写化。"""
    return _WS_RE.sub(" ", str(action_type or "").strip().casefold())


def _quantize(value: float, bucket_size_px: float) -> int:
    # 桶中心就近量化（等价于把桶边界平移到半桶偏移处），桶边长仍为 bucket_size_px
    return int(math.floor(value / bucket_size_px + 0.5))


def normalize_target_key(
    action_type: str, target_key: str, bucket_size_px: float = 8.0
) -> str:
    """按动作类型规范化目标标识。

    - click 且 target_key 含 ``(x, y)`` / ``x, y`` 坐标：按 bucket_size_px 量化为桶号；
    - type_text：折叠空白并 casefold（仅键名/目标标识，不动输入文本本身）；
    - 其他：折叠空白并去首尾空白。
    """
    action = normalize_action_type(action_type)
    raw = str(target_key or "")
    if bucket_size_px <= 0:
        raise ValueError("bucket_size_px must be > 0")
    if action == "click":
        m = _COORD_RE.search(raw)
        if m is not None:
            bx = _quantize(float(m.group(1)), bucket_size_px)
            by = _quantize(float(m.group(2)), bucket_size_px)
            return f"coord:{bx},{by}"
    if action == "type_text":
        return _WS_RE.sub(" ", raw.strip()).casefold()
    return _WS_RE.sub(" ", raw.strip())


def text_semantic_digest(text: str) -> tuple[str, int]:
    """返回（规范化文本的 SHA-256 hex，原始字符长度）；不返回明文。"""
    raw = text or ""
    normalized = _WS_RE.sub(" ", raw.strip()).casefold()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return digest, len(raw)


def action_fingerprint(obs: StepObservation, bucket_size_px: float = 8.0) -> str:
    """SHA-256 截断 16 字节 hex（32 个十六进制字符）。

    输入为（规范化 action_type, 规范化 target_key, 文本语义归一化摘要, 文本长度），
    不将明文文本放入指纹材料以外的任何返回或存储结构（指纹本身为单向哈希）。
    """
    payload = json.dumps(
        [
            normalize_action_type(obs.action_type),
            normalize_target_key(obs.action_type, obs.target_key, bucket_size_px),
            *text_semantic_digest(obs.text),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
