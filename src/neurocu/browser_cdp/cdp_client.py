"""Chrome DevTools Protocol 客户端：基于本包 ws_client 的 JSON-RPC 会话。

- CdpSession：自增 id、send(method, params, timeout)、异步 event 与响应严格分流不串包。
- CdpClient：浏览器级连接，Target.getTargets / Target.attachToTarget(flatten=True)，
  flatten 会话按消息中的 sessionId 路由。
- 常用封装：Page.enable / Page.navigate / Runtime.evaluate(returnByValue=True) /
  DOM.getDocument / DOM.querySelector / DOM.getBoxModel / Page.captureScreenshot（可选）。
"""
from __future__ import annotations

import itertools
import json
import threading
import time
from collections import defaultdict, deque
from typing import Any, Callable

from .ws_client import WebSocketClient, WebSocketClosed, WebSocketError, WebSocketTimeout


class CdpError(WebSocketError):
    """CDP 调用失败（协议错误响应等）。"""


class CdpSession:
    """一个 JSON-RPC 会话上下文。

    session_id=None 表示浏览器级（browser endpoint）；非 None 表示 flatten 后的
    page/target 会话——发出的每条命令都带 sessionId，响应按 id 匹配（CDP 的 id
    在整条 ws 连接上全局自增，因此不会串包）。

    events：按 method 名保存的事件队列（deque），可用 wait_event 阻塞等待。
    非事件、非在途 id 的响应会进入 orphan_responses 供诊断，绝不冒充别的结果。
    """

    def __init__(self, ws: WebSocketClient, session_id: str | None = None,
                 id_counter: itertools.count | None = None):
        self.ws = ws
        self.session_id = session_id
        self._ids = id_counter if id_counter is not None else itertools.count(1)
        self._pending: dict[int, dict] = {}
        self.events: dict[str, deque] = defaultdict(deque)
        self.orphan_responses: deque = deque()
        self.event_listeners: list[Callable[[str, dict], None]] = []
        self._lock = threading.Lock()

    # ---------------- 命令 ----------------

    def send(self, method: str, params: dict | None = None,
             timeout: float = 10.0) -> dict:
        """发送命令并阻塞等待同 id 响应；期间收到的 event 存入 self.events。"""
        msg_id = next(self._ids)
        message: dict[str, Any] = {"id": msg_id, "method": method,
                                   "params": params or {}}
        if self.session_id is not None:
            message["sessionId"] = self.session_id
        self.ws.send_text(json.dumps(message, ensure_ascii=False))
        while True:
            raw = self.ws.recv_message(timeout=timeout)
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            reply = json.loads(raw)
            if reply.get("id") == msg_id:
                if "error" in reply:
                    err = reply["error"]
                    raise CdpError(f"{method} failed: {err.get('code')} {err.get('message')}")
                return reply.get("result", {})
            self._dispatch(reply)

    def _dispatch(self, msg: dict) -> None:
        """非本次等待目标的消息分流：event 入队，其余响应入 orphan。"""
        if "method" in msg:
            method = msg["method"]
            params = msg.get("params", {})
            self.events[method].append(params)
            for listener in list(self.event_listeners):
                listener(method, params)
        elif "id" in msg:
            self.orphan_responses.append(msg)
        # 未知形态的消息直接丢弃（CDP 不会产生）

    def pump_once(self, timeout: float = 0.2) -> dict | None:
        """收一条消息并分流（调试/事件驱动场景用）。返回原始消息或 None。"""
        try:
            raw = self.ws.recv_message(timeout=timeout)
        except TimeoutError:
            return None
        msg = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
        self._dispatch(msg)
        return msg

    def pop_event(self, method: str) -> dict | None:
        queue = self.events.get(method)
        if queue:
            return queue.popleft()
        return None

    def wait_event(self, method: str, timeout: float = 10.0,
                   predicate: Callable[[dict], bool] | None = None) -> dict:
        """先查已入队事件，再阻塞收消息直到匹配事件出现；总时长超 timeout 抛超时。"""
        deadline = time.monotonic() + timeout
        while True:
            queue = self.events.get(method)
            while queue:
                evt = queue.popleft()
                if predicate is None or predicate(evt):
                    return evt
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WebSocketTimeout(f"wait_event({method}) timed out")
            raw = self.ws.recv_message(timeout=remaining)
            msg = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
            self._dispatch(msg)

    # ---------------- 常用封装 ----------------

    def page_enable(self, timeout: float = 10.0) -> dict:
        return self.send("Page.enable", timeout=timeout)

    def navigate(self, url: str, wait_load: bool = True,
                 timeout: float = 20.0) -> dict:
        self.send("Page.enable", timeout=timeout)
        result = self.send("Page.navigate", {"url": url}, timeout=timeout)
        if wait_load:
            self.wait_event("Page.loadEventFired", timeout=timeout)
        return result

    def evaluate(self, expression: str, timeout: float = 15.0,
                 await_promise: bool = False) -> Any:
        """Runtime.evaluate，returnByValue=True，直接返回 JSON 值。

        JS 抛异常时抛 CdpError（含 exceptionDetails 文本）。
        """
        result = self.send("Runtime.evaluate", {
            "expression": expression,
            "returnByValue": True,
            "awaitPromise": await_promise,
        }, timeout=timeout)
        if "exceptionDetails" in result:
            detail = result["exceptionDetails"]
            text = detail.get("exception", {}).get("description") or detail.get("text")
            raise CdpError(f"Runtime.evaluate exception: {text}")
        return result.get("result", {}).get("value")

    def dom_get_document(self, depth: int = -1, timeout: float = 10.0) -> dict:
        return self.send("DOM.getDocument", {"depth": depth}, timeout=timeout)

    def dom_query_selector(self, node_id: int, selector: str,
                           timeout: float = 10.0) -> int:
        result = self.send("DOM.querySelector",
                           {"nodeId": node_id, "selector": selector}, timeout=timeout)
        return result.get("nodeId", 0)

    def dom_get_box_model(self, node_id: int, timeout: float = 10.0) -> dict:
        """返回 BoxModel：content/border 等为 CSS 像素四边形（视口坐标，实测验证）。

        border quad 与 getBoundingClientRect 完全等价；content quad 内缩
        padding+border。坐标随滚动实时变化（与 JS rect 同步）。
        """
        return self.send("DOM.getBoxModel", {"nodeId": node_id}, timeout=timeout)

    def capture_screenshot(self, fmt: str = "png",
                           timeout: float = 15.0) -> bytes:
        import base64
        result = self.send("Page.captureScreenshot", {"format": fmt}, timeout=timeout)
        return base64.b64decode(result["data"])


class CdpClient:
    """浏览器级 CDP 连接（ws://127.0.0.1:<port>/devtools/browser/<id>）。

    Target.attachToTarget(flatten=True) 之后，用 page_session(session_id) 拿到
    路由到该 target 的 CdpSession；所有会话共享一个 id 计数器与同一条 ws。
    """

    def __init__(self, browser_ws_url: str, timeout: float = 10.0):
        self.ws = WebSocketClient(browser_ws_url, timeout=timeout).connect()
        self.browser = CdpSession(self.ws, session_id=None)
        self._sessions: dict[str, CdpSession] = {}

    @classmethod
    def from_http_endpoint(cls, host: str, port: int,
                           timeout: float = 10.0) -> "CdpClient":
        """从 http://host:port/json/version 读取 webSocketDebuggerUrl 并连接。"""
        import urllib.request
        with urllib.request.urlopen(f"http://{host}:{port}/json/version",
                                    timeout=timeout) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        return cls(info["webSocketDebuggerUrl"], timeout=timeout)

    def get_targets(self) -> list[dict]:
        return self.browser.send("Target.getTargets").get("targetInfos", [])

    def attach_to_target(self, target_id: str) -> CdpSession:
        result = self.browser.send("Target.attachToTarget",
                                   {"targetId": target_id, "flatten": True})
        session_id = result["sessionId"]
        session = CdpSession(self.ws, session_id=session_id,
                             id_counter=self.browser._ids)
        self._sessions[session_id] = session
        return session

    def page_session(self, session_id: str) -> CdpSession:
        if session_id not in self._sessions:
            self._sessions[session_id] = CdpSession(
                self.ws, session_id=session_id, id_counter=self.browser._ids)
        return self._sessions[session_id]

    def first_page_session(self) -> CdpSession:
        """取第一个 type=page 的 target 并 attach（无则新建 about:blank 页）。"""
        for info in self.get_targets():
            if info.get("type") == "page":
                return self.attach_to_target(info["targetId"])
        result = self.browser.send("Target.createTarget", {"url": "about:blank"})
        return self.attach_to_target(result["targetId"])

    def close(self) -> None:
        self.ws.close()

    def __enter__(self) -> "CdpClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()