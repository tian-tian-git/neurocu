"""OpenAICompatStreamClient（Mock transport，0 网络）与 LocalHeuristicPlanner 测试。"""
from __future__ import annotations

import json
import socket
import sys
import unittest
from pathlib import Path


from neurocu.model_io import (
    ActionType,
    BBox,
    LocalHeuristicPlanner,
    MotorAction,
    OpenAICompatStreamClient,
    ScreenPacket,
    TargetRef,
    UIElement,
)


def sse_delta(content: str) -> str:
    return "data: " + json.dumps({"choices": [{"delta": {"content": content}}]}, ensure_ascii=False) + "\n\n"


def make_packet(elements=None, title="测试窗口"):
    return ScreenPacket(
        width=1920, height=1080, frame_seq=1, timestamp_ms=0.0,
        ui_elements=elements or [UIElement(3, "保存", "Button", BBox(100, 100, 80, 30))],
        foreground_title=title,
    )


class TestOpenAICompatStreamClient(unittest.TestCase):
    def setUp(self):
        self.packet = make_packet()

    def test_payload_headers_and_url(self):
        seen = {}

        def fake_transport(url, headers, payload):
            seen.update(url=url, headers=headers, payload=payload)
            return [sse_delta('{"action":"done"}').encode("utf-8")]

        client = OpenAICompatStreamClient(
            "http://mock.local/v1", api_key="sk-fake", model="test-model", transport=fake_transport
        )
        actions = list(client.stream_actions("保存文件", self.packet, ["上一步(10,20)"]))
        self.assertEqual(seen["url"], "http://mock.local/v1/chat/completions")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer sk-fake")
        self.assertEqual(seen["headers"]["Accept"], "text/event-stream")
        payload = seen["payload"]
        self.assertEqual(payload["model"], "test-model")
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["max_tokens"], 512)
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].action_type, ActionType.DONE)

    def test_first_action_yielded_before_later_chunks_emitted(self):
        """核心时机证明：tracking 严格为 ["chunk1_emitted", "action1_yielded", "chunk2_emitted"]。"""
        tracking = []

        def fake_transport(url, headers, payload):
            def chunks():
                tracking.append("chunk1_emitted")
                yield sse_delta('{"action":"click","target":{"by":"index","value":3}}').encode("utf-8")
                tracking.append("chunk2_emitted")
                yield sse_delta('{"action":"wait"}').encode("utf-8")
            return chunks()

        client = OpenAICompatStreamClient("http://mock.local/v1", transport=fake_transport)
        it = client.stream_actions("点击保存", self.packet)
        first = next(it)
        tracking.append("action1_yielded")
        self.assertIsInstance(first, MotorAction)
        self.assertEqual(first.action_type, ActionType.CLICK)
        self.assertEqual(first.target, TargetRef.by_index(3))
        # 第一个动作返回时，chunk2 尚未产生
        self.assertEqual(tracking, ["chunk1_emitted", "action1_yielded"])

        second = next(it)
        tracking.append("action2_yielded")
        self.assertEqual(second.action_type, ActionType.WAIT)
        self.assertEqual(
            tracking[:3], ["chunk1_emitted", "action1_yielded", "chunk2_emitted"]
        )
        self.assertEqual(
            tracking, ["chunk1_emitted", "action1_yielded", "chunk2_emitted", "action2_yielded"]
        )

    def test_top_level_array_first_action_early_yield(self):
        tracking = []

        def fake_transport(url, headers, payload):
            def chunks():
                tracking.append("chunk1_emitted")
                yield sse_delta('[{"action":"click","target":{"by":"index","value":1}},').encode("utf-8")
                tracking.append("chunk2_emitted")
                yield sse_delta('{"action":"done"}]').encode("utf-8")
            return chunks()

        client = OpenAICompatStreamClient("http://mock.local/v1", transport=fake_transport)
        it = client.stream_actions("点第一个", self.packet)
        first = next(it)
        tracking.append("action1_yielded")
        self.assertEqual(first.action_type, ActionType.CLICK)
        self.assertEqual(tracking, ["chunk1_emitted", "action1_yielded"])
        self.assertEqual(next(it).action_type, ActionType.DONE)

    def test_skipped_invalid_counted_without_interrupting_stream(self):
        def fake_transport(url, headers, payload):
            return [
                sse_delta('{"action":"unknown_action"}').encode("utf-8"),
                sse_delta('{"action":"type_text","text":""}').encode("utf-8"),
                sse_delta('{"action":"click","target":{"by":"__class__","value":"x"}}').encode("utf-8"),
                sse_delta('{"action":"click","target":{"by":"index","value":8}}').encode("utf-8"),
                sse_delta('{"action":"done"}').encode("utf-8"),
            ]

        client = OpenAICompatStreamClient("http://mock.local/v1", transport=fake_transport)
        actions = list(client.stream_actions("任务", self.packet))
        self.assertEqual([a.action_type for a in actions], [ActionType.CLICK, ActionType.DONE])
        self.assertEqual(client.skipped_invalid, 3)

    def test_zero_network_socket_connection(self):
        original_socket = socket.socket

        def forbid(*args, **kwargs):
            raise AssertionError("real network socket is forbidden in offline tests")

        socket.socket = forbid
        try:
            def fake_transport(url, headers, payload):
                return [
                    sse_delta('{"action":"click","target":{"by":"index","value":1}}').encode("utf-8"),
                    b"data: [DONE]\n\n",
                ]

            client = OpenAICompatStreamClient("http://mock.local/v1", transport=fake_transport)
            actions = list(client.stream_actions("任务", self.packet))
            self.assertEqual(len(actions), 1)
        finally:
            socket.socket = original_socket

    def test_plain_string_chunks_from_transport(self):
        def fake_transport(url, headers, payload):
            return ['{"action":"wait"}', '{"action":"done"}']

        client = OpenAICompatStreamClient("http://mock.local/v1", transport=fake_transport)
        self.assertEqual(
            [a.action_type for a in client.stream_actions("任务", self.packet)],
            [ActionType.WAIT, ActionType.DONE],
        )

    def test_default_transport_used_when_not_injected(self):
        client = OpenAICompatStreamClient("http://mock.local/v1")
        self.assertIsNone(client.transport)
        self.assertEqual(client._endpoint(), "http://mock.local/v1/chat/completions")
        self.assertEqual(client._headers(), {"Content-Type": "application/json", "Accept": "text/event-stream"})


class TestLocalHeuristicPlanner(unittest.TestCase):
    def setUp(self):
        self.planner = LocalHeuristicPlanner()
        self.elements = [
            UIElement(1, "文件", "MenuItem", BBox(0, 0, 50, 20)),
            UIElement(2, "保存", "Button", BBox(10, 10, 80, 30)),
            UIElement(3, "取消", "Button", BBox(100, 10, 80, 30)),
            UIElement(4, "文件名输入框", "Edit", BBox(10, 50, 200, 30)),
        ]

    def test_quoted_button_match(self):
        packet = make_packet(self.elements)
        actions = self.planner.plan('请点击"取消"按钮', packet)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].action_type, ActionType.CLICK)
        self.assertEqual(actions[0].target, TargetRef.by_index(3))

    def test_chinese_quote_match(self):
        packet = make_packet(self.elements)
        actions = self.planner.plan("点击「保存」", packet)
        self.assertEqual(actions[0].target.value, 2)

    def test_keyword_match_without_quotes(self):
        packet = make_packet(self.elements)
        actions = self.planner.plan("保存当前文档", packet)
        self.assertEqual(actions[0].target.value, 2)

    def test_disabled_and_offscreen_elements_ignored(self):
        els = [
            UIElement(10, "保存", "Button", BBox(0, 0, 10, 10), is_enabled=False),
            UIElement(11, "保存", "Button", BBox(0, 0, 10, 10), is_offscreen=True),
            UIElement(12, "保存", "Button", BBox(0, 0, 10, 10)),
        ]
        actions = self.planner.plan('点击"保存"', make_packet(els))
        self.assertEqual(actions[0].target.value, 12)

    def test_history_text_avoids_repeat_click(self):
        packet = make_packet(self.elements)
        actions = self.planner.plan('点击"保存"', packet, history_text='上一步已点击"保存"结果verified')
        self.assertTrue(all(a.target.value != 2 for a in actions))

    def test_no_match_returns_empty_list(self):
        packet = make_packet(self.elements)
        self.assertEqual(self.planner.plan("去火星旅行", packet), [])

    def test_prefers_interactive_controls_over_container(self):
        els = [
            UIElement(1, "保存", "Pane", BBox(0, 0, 300, 200)),
            UIElement(2, "保存", "Button", BBox(10, 10, 60, 25)),
        ]
        actions = self.planner.plan('点击"保存"', make_packet(els))
        self.assertEqual(actions[0].target.value, 2)

    def test_output_is_pure_by_index_click_no_coords(self):
        actions = self.planner.plan("保存", make_packet(self.elements))
        self.assertEqual(len(actions), 1)
        self.assertIsInstance(actions[0], MotorAction)
        self.assertEqual(actions[0].action_type, ActionType.CLICK)
        self.assertEqual(actions[0].target.by, "index")
        self.assertIsNone(actions[0].x)
        self.assertIsNone(actions[0].y)
        self.assertEqual(actions[0].risk, "normal")


if __name__ == "__main__":
    unittest.main()
