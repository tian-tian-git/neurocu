"""OpenAI 兼容 HTTP 流式客户端（标准库 urllib 实现，支持 Mock transport 注入）。

生产默认走 ``urllib.request``；测试注入 fake transport 即可 0 网络 socket 跑通。
``stream_actions`` 是惰性 generator：第一个完整动作 JSON 闭合即 yield 合法 MotorAction，
绝不等待后续慢 chunk 到达。
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable, Iterable, Iterator, Optional

from neurocu.contracts import MotorAction, ScreenPacket
from .action_clean import sanitize_action
from .prompt_builder import build_text_brain_messages
from .stream_parser import iter_sse_json_objects

Transport = Callable[[str, dict, dict], Iterable[bytes]]


class OpenAICompatStreamClient:
    """OpenAI Chat Completions 兼容的流式动作客户端。"""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "deepseek-flash",
        timeout_s: float = 60,
        transport: Optional[Transport] = None,
    ) -> None:
        self.base_url = str(base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.timeout_s = float(timeout_s)
        self.transport: Optional[Transport] = transport
        self.skipped_invalid: int = 0
        self.last_url: str = ""
        self.last_headers: dict = {}
        self.last_payload: dict = {}

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def _headers(self) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _default_transport(
        self, url: str, headers: dict, payload_dict: dict
    ) -> Iterable[bytes]:
        body = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                yield chunk

    def stream_actions(
        self,
        task: str,
        packet: ScreenPacket,
        history_items: Optional[list] = None,
    ) -> Iterator[MotorAction]:
        """逐动作 yield 合法 MotorAction；畸形对象计入 skipped_invalid 并跳过。"""
        messages = build_text_brain_messages(task, packet, history_items)
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": 512,
            "temperature": 0,
        }
        url = self._endpoint()
        headers = self._headers()
        self.last_url = url
        self.last_headers = headers
        self.last_payload = payload

        transport = self.transport or self._default_transport
        chunks = transport(url, headers, payload)
        for obj in iter_sse_json_objects(chunks):
            action, _reason = sanitize_action(
                obj, screen_w=packet.width, screen_h=packet.height
            )
            if action is None:
                self.skipped_invalid += 1
                continue
            yield action
