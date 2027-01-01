"""SessionRecorder：JSONL 追加落盘录制（序列号、单调校验、崩溃不丢事件、脱敏）。

安全与完整性：
- 构造时不覆盖/不截断已有文件；首次写入时若文件已存在且未显式 overwrite=True，
  抛 FileExistsError 防止误覆盖历史录制证据；
- 每条事件写入后立即 flush()；事件类型白名单 + seq 从 1 单调递增；
- session_end 写入即封口，后续 record_event 抛 RuntimeError；
- 脱敏：密钥类键名（匹配前做 NFKC 规范化并剔除 Cf 格式字符，保留原键名）递归替换为
  "<REDACTED>"；critical 的 type_text 文本替换为
  "<REDACTED_CRITICAL_TEXT>" 并在 data 保留 text_length 供审计；
  任意 bytes 值替换为 {"_binary_sha256": "sha256:<16hex>", "bytes": len}，
  保证 JSON 永远可序列化。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import unicodedata
import uuid
from typing import Any, Optional

EVENT_TYPES = frozenset({
    "step_start", "packet_observed", "action_proposed",
    "action_executed", "verification", "note", "session_end",
})
SECRET_KEY_TOKENS = (
    "password", "passwd", "token", "secret", "api_key", "apikey",
    "cookie", "authorization",
)
REDACTED = "<REDACTED>"
REDACTED_CRITICAL_TEXT = "<REDACTED_CRITICAL_TEXT>"


class SessionRecorder:
    """带脱敏的 JSONL 会话录制器（支持 with 上下文管理）。"""

    def __init__(
        self,
        output_path: str,
        session_id: Optional[str] = None,
        redact_secrets: bool = True,
        overwrite: bool = False,
        clock_fn=None,
    ) -> None:
        self.output_path = str(output_path)
        self.session_id = session_id or ("sess_" + uuid.uuid4().hex[:12])
        self.redact_secrets = bool(redact_secrets)
        self.overwrite = bool(overwrite)
        self.clock_fn = clock_fn or (lambda: time.time() * 1000.0)
        self._seq = 0
        self._fp = None
        self._sealed = False
        self._closed = False
        parent = os.path.dirname(os.path.abspath(self.output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def closed(self) -> bool:
        return self._closed

    def _open_if_needed(self) -> None:
        if self._fp is not None:
            return
        exists = os.path.exists(self.output_path)
        if exists and not self.overwrite:
            raise FileExistsError(f"recording file already exists: {self.output_path}")
        mode = "w" if (self.overwrite and exists) else "a"
        self._fp = open(self.output_path, mode, encoding="utf-8")

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
            finally:
                self._fp.close()
                self._fp = None
        self._closed = True

    def __enter__(self) -> "SessionRecorder":
        if self._closed:
            raise RuntimeError("recorder is closed")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @staticmethod
    def _binary_marker(raw: bytes) -> dict:
        return {
            "_binary_sha256": "sha256:" + hashlib.sha256(raw).hexdigest()[:16],
            "bytes": len(raw),
        }

    @staticmethod
    def _secret_match_key(key: str) -> str:
        """键名归一化仅用于敏感词匹配：NFKC 兼容分解后剔除全部 Cf 格式字符再小写。"""
        normalized = unicodedata.normalize("NFKC", key)
        return "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf").lower()

    def _sanitize(self, value: Any, key_name: str = "") -> Any:
        if isinstance(value, (bytes, bytearray, memoryview)):
            return self._binary_marker(bytes(value))
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for k, v in value.items():
                k_str = str(k)
                match_key = self._secret_match_key(k_str)
                if self.redact_secrets and any(tok in match_key for tok in SECRET_KEY_TOKENS):
                    # 输出仍保留原始键名，仅替换敏感值，避免破坏下游字段结构
                    out[k_str] = REDACTED
                else:
                    out[k_str] = self._sanitize(v, k_str)
            return out
        if isinstance(value, (list, tuple)):
            return [self._sanitize(v, key_name) for v in value]
        return value

    @staticmethod
    def _redact_critical_actions(node: Any, counters: list[int]) -> None:
        if isinstance(node, dict):
            action_type = (
                node.get("action_type")
                or node.get("action")
                or node.get("type")
            )
            risk = str(node.get("risk") or "normal").strip().lower()
            if risk == "critical" and str(action_type or "").strip().lower() == "type_text":
                raw_text = str(node.get("text") or "")
                counters[0] += 1
                counters[1] += len(raw_text)
                node["text"] = REDACTED_CRITICAL_TEXT
            for value in list(node.values()):
                SessionRecorder._redact_critical_actions(value, counters)
        elif isinstance(node, (list, tuple)):
            for item in node:
                SessionRecorder._redact_critical_actions(item, counters)

    def _redact_payload(self, payload: dict, event_type: str) -> dict:
        data = self._sanitize(payload)
        if self.redact_secrets and event_type in ("action_executed", "action_proposed"):
            counters = [0, 0]  # [命中动作数, 明文总长度]
            self._redact_critical_actions(data, counters)
            if counters[0] > 0:
                data["text_length"] = counters[1]
        return data

    def record_event(
        self,
        event_type: str,
        payload: dict,
        timestamp_ms: Optional[float] = None,
    ) -> dict:
        """追加一条脱敏事件并立即 flush，返回落盘的事件 dict。"""
        if self._sealed or self._closed:
            raise RuntimeError("recording is already sealed; no writes allowed")
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event_type: {event_type}")
        if not isinstance(payload, dict):
            raise ValueError("payload must be a dict")

        self._open_if_needed()
        self._seq += 1
        ts = float(self.clock_fn()) if timestamp_ms is None else float(timestamp_ms)
        event = {
            "seq": self._seq,
            "session_id": self.session_id,
            "ts_ms": ts,
            "type": event_type,
            "data": self._redact_payload(payload, event_type),
        }
        self._fp.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self._fp.flush()

        if event_type == "session_end":
            self._sealed = True
            self.close()
        return event
