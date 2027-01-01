"""离线单元测试：CDP JSON-RPC id 匹配、乱序事件不串包、sessionId 路由、常用封装。"""
from __future__ import annotations

import base64
import json
import sys
import unittest
from pathlib import Path


from neurocu.browser_cdp.cdp_client import CdpSession, CdpError  # noqa: E402
from neurocu.browser_cdp.ws_client import WebSocketTimeout  # noqa: E402


class FakeWsTransport:
    """内存假 ws：send_text 记录出站 JSON，recv_message 按注入顺序回放。"""

    def __init__(self):
        self.sent: list[dict] = []
        self.inbox: list[str] = []

    def send_text(self, text: str):
        self.sent.append(json.loads(text))

    def recv_message(self, timeout=None):
        if not self.inbox:
            raise WebSocketTimeout("fake inbox empty")
        return self.inbox.pop(0)

    def queue(self, obj: dict):
        self.inbox.append(json.dumps(obj, ensure_ascii=False))


class TestCdpSession(unittest.TestCase):
    def setUp(self):
        self.ws = FakeWsTransport()
        self.session = CdpSession(self.ws, session_id=None)

    def test_send_increments_ids_and_returns_result(self):
        self.ws.queue({"id": 1, "result": {"ok": 1}})
        self.ws.queue({"id": 2, "result": {"ok": 2}})
        r1 = self.session.send("Target.getTargets")
        r2 = self.session.send("Page.enable")
        self.assertEqual((r1, r2), ({"ok": 1}, {"ok": 2}))
        self.assertEqual([m["id"] for m in self.ws.sent], [1, 2])
        self.assertEqual(self.ws.sent[0]["method"], "Target.getTargets")
        self.assertEqual(self.ws.sent[0]["params"], {})

    def test_events_during_send_do_not_cross_talk(self):
        self.ws.queue({"method": "Page.frameNavigated", "params": {"frame": {"id": "F"}}})
        self.ws.queue({"method": "Network.requestWillBeSent", "params": {"requestId": "R"}})
        self.ws.queue({"id": 1, "result": {"value": 42}})
        result = self.session.send("Runtime.evaluate", {"expression": "42"})
        self.assertEqual(result, {"value": 42})
        self.assertEqual(len(self.session.events["Page.frameNavigated"]), 1)
        self.assertEqual(len(self.session.events["Network.requestWillBeSent"]), 1)
        self.assertEqual(self.session.pop_event("Page.frameNavigated"),
                         {"frame": {"id": "F"}})
        self.assertIsNone(self.session.pop_event("Page.frameNavigated"))

    def test_out_of_order_response_not_mismatched(self):
        # 响应乱序：先到 id=2（别的在途命令），后到 id=1；id=2 进 orphan，绝不冒充 id=1
        self.ws.queue({"id": 2, "result": {"wrong": True}})
        self.ws.queue({"id": 1, "result": {"right": True}})
        result = self.session.send("A")
        self.assertEqual(result, {"right": True})
        self.assertEqual(len(self.session.orphan_responses), 1)
        self.assertEqual(self.session.orphan_responses[0]["id"], 2)

    def test_error_response_raises_cdp_error(self):
        self.ws.queue({"id": 1, "error": {"code": -32000, "message": "boom"}})
        with self.assertRaisesRegex(CdpError, "boom"):
            self.session.send("Bad.method")

    def test_send_timeout_propagates(self):
        with self.assertRaises(WebSocketTimeout):
            self.session.send("Never.replies", timeout=0.01)

    def test_session_id_attached_to_outgoing(self):
        ws = FakeWsTransport()
        page = CdpSession(ws, session_id="SESS-1")
        ws.queue({"id": 1, "sessionId": "SESS-1", "result": {}})
        page.send("Page.enable")
        self.assertEqual(ws.sent[0]["sessionId"], "SESS-1")

    def test_shared_id_counter_across_sessions(self):
        ws = FakeWsTransport()
        browser = CdpSession(ws, session_id=None)
        page = CdpSession(ws, session_id="S", id_counter=browser._ids)
        ws.queue({"id": 1, "result": {}})
        ws.queue({"id": 2, "sessionId": "S", "result": {}})
        browser.send("Target.getTargets")
        page.send("Page.enable")
        self.assertEqual([m["id"] for m in ws.sent], [1, 2])

    def test_evaluate_return_by_value_and_exception(self):
        self.ws.queue({"id": 1, "result": {"result": {"type": "object", "value": {"a": 1}}}})
        value = self.session.evaluate("({a:1})")
        self.assertEqual(value, {"a": 1})
        self.assertTrue(self.ws.sent[0]["params"]["returnByValue"])
        self.ws.queue({"id": 2, "result": {"result": {"type": "object"},
                       "exceptionDetails": {"text": "Uncaught", "exception": {"description": "ReferenceError: x"}}}})
        with self.assertRaisesRegex(CdpError, "ReferenceError"):
            self.session.evaluate("x")

    def test_navigate_enables_page_and_waits_load(self):
        self.ws.queue({"id": 1, "result": {}})                     # Page.enable
        self.ws.queue({"id": 2, "result": {"frameId": "F"}})       # Page.navigate
        self.ws.queue({"method": "Page.loadEventFired", "params": {"timestamp": 1.0}})
        result = self.session.navigate("http://127.0.0.1:1/x.html")
        self.assertEqual(result["frameId"], "F")
        self.assertEqual(self.ws.sent[1]["params"]["url"], "http://127.0.0.1:1/x.html")

    def test_wait_event_timeout(self):
        with self.assertRaises(WebSocketTimeout):
            self.session.wait_event("Page.loadEventFired", timeout=0.05)

    def test_wait_event_predicate_filters(self):
        self.ws.queue({"method": "Page.loadEventFired", "params": {"n": 1}})
        self.ws.queue({"method": "Page.loadEventFired", "params": {"n": 2}})
        evt = self.session.wait_event("Page.loadEventFired", timeout=1,
                                      predicate=lambda p: p["n"] == 2)
        self.assertEqual(evt["n"], 2)

    def test_dom_wrappers(self):
        self.ws.queue({"id": 1, "result": {"root": {"nodeId": 7}}})
        doc = self.session.dom_get_document()
        self.assertEqual(doc["root"]["nodeId"], 7)
        self.ws.queue({"id": 2, "result": {"nodeId": 9}})
        self.assertEqual(self.session.dom_query_selector(7, "#save"), 9)
        self.ws.queue({"id": 3, "result": {"model": {"content": [1, 2, 3, 4]}}})
        box = self.session.dom_get_box_model(9)
        self.assertEqual(box["model"]["content"], [1, 2, 3, 4])

    def test_capture_screenshot_decodes_base64(self):
        png = b"\x89PNG\r\n\x1a\n-fake"
        self.ws.queue({"id": 1, "result": {"data": base64.b64encode(png).decode()}})
        self.assertEqual(self.session.capture_screenshot(), png)

    def test_event_listener_callback(self):
        seen = []
        self.session.event_listeners.append(lambda m, p: seen.append((m, p)))
        self.ws.queue({"method": "Page.loadEventFired", "params": {"t": 9}})
        self.ws.queue({"id": 1, "result": {}})
        self.session.send("X")
        self.assertEqual(seen, [("Page.loadEventFired", {"t": 9})])


if __name__ == "__main__":
    unittest.main()
