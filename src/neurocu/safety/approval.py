"""哈希绑定人工审批账本：HMAC 签名、原子核销、防重放、TTL 与局部 ROI 绑定。

安全语义（明确写在文档里）：
- 验证顺序：HMAC 签名 → TTL 过期 → 重放检查 → 动作摘要 → 上下文标签 → ROI dHash；
- 原子性：从重放检查到 consumed 写入全程由 ``threading.Lock`` 包住，20 线程并发
  抢同一令牌有且仅有 1 个返回 ``(True, "ok")``；
- 失败不消费：除重放尝试外（本就已消费），签名/摘要/上下文/ROI 校验失败**不**
  写入 consumed，允许持原令牌在修正后重试；过期与重放本身不可恢复；
- 密钥默认 ``secrets.token_bytes(32)``，绝不打印、不硬编码、不写日志。
"""
from __future__ import annotations

import hashlib
import hmac
import math
import json
import secrets
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

from neurocu.contracts import ActionType, MotorAction, TargetRef

from .roi_hash import hamming_distance


@dataclass(frozen=True)
class ApprovalToken:
    """人工审批令牌：绑定动作实质摘要、局部 ROI dHash 与非像素上下文标签。"""

    token_id: str
    action_digest: str
    roi_hash: str
    context_tag: str
    issued_at_ms: float
    expires_at_ms: float
    nonce: str
    hmac_sig: str
    roi_exact_hash: str = ""


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _norm_point_or_list(val: Any) -> Any:
    if _is_num(val):
        fv = float(val)
        return int(round(fv)) if math.isfinite(fv) else str(val)
    if isinstance(val, (list, tuple)):
        out: list[Any] = []
        for v in val:
            if _is_num(v):
                fv = float(v)
                out.append(int(round(fv)) if math.isfinite(fv) else str(val))
            else:
                out.append(v)
        return out
    return val


def _norm_action_text(action: MotorAction) -> str:
    """按键规范化为小写排序组合键（如 'S+ctrl' -> 'ctrl+s'），其余文本保持精确。"""
    action_type = action.action_type
    if isinstance(action_type, ActionType):
        is_key = action_type == ActionType.PRESS_KEY
    else:
        is_key = str(action_type).lower() == "press_key"
    if not is_key:
        return str(action.text or "")
    parts = [p.strip().lower() for p in str(action.text or "").split("+") if p.strip()]
    return "+".join(sorted(parts))


def _canonical_token_fields(token: ApprovalToken) -> dict[str, Any]:
    return {
        "token_id": token.token_id,
        "action_digest": token.action_digest,
        "roi_hash": token.roi_hash,
        "context_tag": token.context_tag,
        "issued_at_ms": float(token.issued_at_ms),
        "expires_at_ms": float(token.expires_at_ms),
        "nonce": token.nonce,
        "roi_exact_hash": str(getattr(token, "roi_exact_hash", "") or ""),
    }


def _canonical_json(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


class ApprovalLedger:
    """审批令牌签发与原子核销账本（线程安全）。"""

    def __init__(
        self,
        secret_key: Optional[bytes] = None,
        default_ttl_ms: int = 60000,
        max_hamming: int = 2,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self._secret_key = bytes(secret_key) if secret_key is not None else secrets.token_bytes(32)
        if not self._secret_key:
            raise ValueError("secret_key must not be empty")
        self.default_ttl_ms = int(default_ttl_ms)
        self.max_hamming = int(max_hamming)
        self.clock_fn = clock_fn or (lambda: time.time() * 1000.0)
        self.consumed: set[str] = set()
        self.consumed_nonces: set[str] = set()
        self.rejection_counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def _now_ms(self, now_ms: Optional[float] = None) -> float:
        return float(self.clock_fn()) if now_ms is None else float(now_ms)

    def _sign(self, token: ApprovalToken) -> str:
        mac = hmac.new(self._secret_key, _canonical_json(_canonical_token_fields(token)), hashlib.sha256)
        return mac.hexdigest()

    def _record_rejection(self, reason: str) -> None:
        self.rejection_counts[reason] = self.rejection_counts.get(reason, 0) + 1

    def action_digest(
        self,
        action: MotorAction,
        resolved_point: Optional[tuple[float, float]] = None,
    ) -> str:
        """对动作实质内容做规范化 SHA256，忽略 meta 备注与 expected 描述。"""
        target: Optional[TargetRef] = action.target
        target_value = _norm_point_or_list(target.value) if target is not None else None
        payload = {
            "action_type": (
                action.action_type.value
                if isinstance(action.action_type, ActionType)
                else str(action.action_type).strip().lower()
            ),
            "target_by": target.by if target is not None else None,
            "target_value": target_value,
            # 孪生按钮消歧上下文必须进摘要：同一 by/value 换 context_hint 即不同实质目标，防审批令牌跨目标复用
            "target_context_hint": str(target.context_hint or "") if target is not None else None,
            "text": _norm_action_text(action),
            "scroll_x": int(action.scroll_x or 0),
            "scroll_y": int(action.scroll_y or 0),
            "resolved_point": _norm_point_or_list(resolved_point) if resolved_point is not None else None,
            "target_bbox": target_value if target is not None and target.by == "bbox" else None,
            # S01/S02 修复：拖拽终点与原始 x/y 也并入审批摘要，防改道
            "to_x": _norm_point_or_list(action.to_x) if action.to_x is not None else None,
            "to_y": _norm_point_or_list(action.to_y) if action.to_y is not None else None,
            "raw_x": _norm_point_or_list(action.x) if action.x is not None else None,
            "raw_y": _norm_point_or_list(action.y) if action.y is not None else None,
        }
        return hashlib.sha256(_canonical_json(payload)).hexdigest()

    def issue_token(
        self,
        action: MotorAction,
        resolved_point: Optional[tuple[float, float]],
        roi_hash: str,
        context_tag: str = "",
        ttl_ms: Optional[int] = None,
        roi_exact_hash: str = "",
    ) -> ApprovalToken:
        """签发绑定动作、ROI 与上下文的审批令牌。"""
        ttl = self.default_ttl_ms if ttl_ms is None else int(ttl_ms)
        if ttl <= 0:
            raise ValueError("ttl_ms must be positive")
        now = self._now_ms()
        token = ApprovalToken(
            token_id="appr_" + secrets.token_hex(12),
            action_digest=self.action_digest(action, resolved_point),
            roi_hash=str(roi_hash),
            context_tag=str(context_tag or ""),
            issued_at_ms=now,
            expires_at_ms=now + ttl,
            nonce=secrets.token_hex(16),
            hmac_sig="",
            roi_exact_hash=str(roi_exact_hash or ""),
        )
        return replace(token, hmac_sig=self._sign(token))

    def verify_and_consume(
        self,
        token: ApprovalToken,
        action: MotorAction,
        resolved_point: Optional[tuple[float, float]],
        current_roi_hash: str,
        context_tag: str = "",
        now_ms: Optional[float] = None,
        current_exact_roi_hash: str = "",
    ) -> tuple[bool, str]:
        """校验并原子核销令牌；成功返回 ``(True, "ok")``。"""
        if not isinstance(token, ApprovalToken):
            return False, "invalid_token"
        expected_sig = self._sign(token)
        if not hmac.compare_digest(str(token.hmac_sig or ""), expected_sig):
            self._record_rejection("invalid_signature")
            return False, "invalid_signature"

        now = self._now_ms(now_ms)
        # S04 修复：TTL 采用半开区间 [issued_at_ms, expires_at_ms)，到期整点即过期
        if now >= token.expires_at_ms:
            self._record_rejection("token_expired")
            return False, "token_expired"

        # 原子临界区：重放检查 -> 实质校验 -> 消费写入，绝不释放锁给并发抢核销者
        with self._lock:
            if token.token_id in self.consumed or token.nonce in self.consumed_nonces:
                self._record_rejection("token_replay_rejected")
                return False, "token_replay_rejected"
            if self.action_digest(action, resolved_point) != token.action_digest:
                self._record_rejection("action_digest_mismatch")
                return False, "action_digest_mismatch"
            if str(context_tag or "") != token.context_tag:
                self._record_rejection("context_changed")
                return False, "context_changed"
            # S06 修复：默认容差收紧为 2；critical 动作要求 dHash 汉明 0 容差，
            # 且当令牌绑定了精确 ROI SHA256 时强制精确像素哈希一致（防 dHash 0-bit 文字替换）
            risk_now = str(getattr(action, "risk", "") or "").strip().lower()
            limit = 0 if risk_now == "critical" else self.max_hamming
            if str(token.roi_exact_hash or ""):
                cur_ex = str(current_exact_roi_hash or "")
                if not cur_ex or not hmac.compare_digest(str(token.roi_exact_hash), cur_ex):
                    self._record_rejection("roi_pixels_tampered")
                    return False, "roi_pixels_tampered"
            try:
                dist = hamming_distance(token.roi_hash, current_roi_hash)
            except ValueError:
                dist = limit + 1
            if dist > limit:
                self._record_rejection("roi_pixels_tampered")
                return False, "roi_pixels_tampered"
            self.consumed.add(token.token_id)
            self.consumed_nonces.add(token.nonce)
            return True, "ok"
