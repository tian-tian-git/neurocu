"""增量 SSE / 文本流中平衡括号 JSON 对象提取与逐动作 yield。

核心目标：**流式首动作早执行**。只要第一个完整动作 JSON 的闭合括号到达，就立刻
``yield`` 该 dict，绝不等待整段 SSE 流（或后续慢 chunk）结束。

设计要点：
- 单遍 O(n) 状态机（in_string / escape / depth），字符串内部的 ``{``、``}``、
  转义引号 ``\\"`` 与中文多字节字符均不会误算括号深度；
- 扫描游标只前进不回退，buffer 在安全边界做摊还压缩，避免 O(n^2) 重扫；
- 容忍 ```` ```json ```` 围栏、思考前言、顶层数组 ``[{...},{...}]``：
  数组内的每个完整对象在自身右括号闭合时立即 yield，第一个对象无需等数组结束；
- 支持 SSE ``data:`` 多行拼接、``\\n\\n`` / ``\\r\\n\\r\\n`` 事件分隔、
  ``data: [DONE]``、OpenAI delta 增量文本、裸文本自动检测以及 bytes 分块。
"""
from __future__ import annotations

import codecs
import json
from typing import Any, Iterable, Iterator, Optional

_COMPACT_THRESHOLD = 4096


class _BalancedObjectScanner:
    """在持续追加的文本 buffer 中单遍扫描平衡 JSON 对象。"""

    def __init__(self) -> None:
        self.buf: str = ""
        self.pos: int = 0                    # 下一个待扫描字符下标
        self.obj_start: Optional[int] = None  # 当前候选对象 '{' 的下标
        self.depth: int = 0
        self.in_string: bool = False
        self.escape: bool = False

    def feed(self, text: str, out: list[dict]) -> None:
        if not text:
            return
        self.buf += text
        buf = self.buf
        n = len(buf)
        i = self.pos
        while i < n:
            ch = buf[i]
            if self.in_string:
                if self.escape:
                    self.escape = False
                elif ch == "\\":
                    self.escape = True
                elif ch == '"':
                    self.in_string = False
                i += 1
                continue

            if self.depth == 0:
                # 忽略对象之间的任何噪声：markdown 围栏、前言、数组括号、逗号、空白
                if ch == "{":
                    self.obj_start = i
                    self.depth = 1
                i += 1
                continue

            if ch == '"':
                self.in_string = True
            elif ch == "{":
                self.depth += 1
            elif ch == "}":
                self.depth -= 1
                if self.depth == 0:
                    raw = buf[self.obj_start:i + 1]
                    self.obj_start = None
                    self.in_string = False
                    self.escape = False
                    i += 1
                    try:
                        obj = json.loads(raw)
                    except (ValueError, TypeError, OverflowError, RecursionError):
                        obj = None
                    if isinstance(obj, dict):
                        out.append(obj)
                    continue
            i += 1

        self.pos = i
        self._compact()

    def _compact(self) -> None:
        """丢弃不再需要的 buffer 前缀（摊还 O(1)）。"""
        cut = self.obj_start if self.obj_start is not None else self.pos
        if cut >= _COMPACT_THRESHOLD:
            self.buf = self.buf[cut:]
            self.pos -= cut
            if self.obj_start is not None:
                self.obj_start = 0


class _StreamAccumulator:
    """SSE 事件重组 + delta 文本提取 + 平衡括号扫描。"""

    def __init__(self, raw_text: bool = False) -> None:
        self.raw_text = raw_text
        self.mode: Optional[str] = "raw" if raw_text else None  # None | "sse" | "raw"
        self.utf8_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.sse_buf: str = ""
        self.scanner = _BalancedObjectScanner()
        self.done: bool = False

    def feed_bytes(self, chunk: str | bytes | bytearray | memoryview) -> list[dict]:
        if isinstance(chunk, (bytes, bytearray, memoryview)):
            text = self.utf8_decoder.decode(bytes(chunk), final=False)
        else:
            text = str(chunk)
        return self.feed_text(text)

    def feed_text(self, text: str) -> list[dict]:
        out: list[dict] = []
        if self.done or not text:
            return out
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        if self.mode is None:
            stripped = text.lstrip()
            if not stripped:
                return out
            if stripped.startswith(("data:", "event:", "id:", "retry:", ":")):
                self.mode = "sse"
            else:
                self.mode = "raw"

        if self.mode == "raw":
            self.scanner.feed(text, out)
            return out

        self.sse_buf += text
        while "\n\n" in self.sse_buf:
            event, self.sse_buf = self.sse_buf.split("\n\n", 1)
            payload = self._event_data(event)
            if payload is None:
                continue
            if payload.strip() == "[DONE]":
                self.done = True
                return out
            fed = self._payload_to_text(payload)
            if fed:
                self.scanner.feed(fed, out)
        return out

    @staticmethod
    def _event_data(event: str) -> Optional[str]:
        lines: list[str] = []
        for line in event.split("\n"):
            if line.startswith("data:"):
                value = line[5:]
                if value.startswith(" "):
                    value = value[1:]
                lines.append(value)
        return "\n".join(lines) if lines else None

    @staticmethod
    def _payload_to_text(payload: str) -> Optional[str]:
        try:
            obj = json.loads(payload)
        except (ValueError, TypeError, OverflowError, RecursionError):
            return payload
        if isinstance(obj, dict) and isinstance(obj.get("choices"), list):
            parts: list[str] = []
            for choice in obj["choices"]:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta")
                content = delta.get("content") if isinstance(delta, dict) else None
                if content is None:
                    content = choice.get("text")
                if content is None and isinstance(choice.get("message"), dict):
                    content = choice["message"].get("content")
                if isinstance(content, str):
                    parts.append(content)
            return "".join(parts) or None
        if isinstance(obj, (dict, list)):
            return json.dumps(obj, ensure_ascii=False)
        return None


def iter_sse_json_objects(
    chunks: Iterable[str | bytes],
    raw_text: bool = False,
) -> Iterator[dict]:
    """从增量 SSE/文本 chunk 流逐个 yield 完整闭合的 JSON 对象。

    参数：
        chunks: 字符串或 bytes 的可迭代流（可逐 chunk 不完整）。
        raw_text: 强制按裸文本流解析（跳过 SSE 自动检测）。

    Yield：
        每个完整闭合的 JSON object（dict）。畸形或非 dict 对象会被跳过。
    """
    acc = _StreamAccumulator(raw_text=raw_text)
    for chunk in chunks:
        for obj in acc.feed_bytes(chunk):
            yield obj
        if acc.done:
            return
