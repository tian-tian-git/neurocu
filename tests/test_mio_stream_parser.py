"""增量 SSE / 文本流解析与流式首动作 yield 时机测试（全离线）。"""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path


from neurocu.model_io import iter_sse_json_objects


def sse_delta(content: str) -> str:
    payload = json.dumps({"choices": [{"delta": {"content": content}}]}, ensure_ascii=False)
    return f"data: {payload}\n\n"


class TestIterSSEJsonObjects(unittest.TestCase):
    def test_single_complete_sse_data_line(self):
        chunk = sse_delta('{"action":"click","target":{"by":"index","value":3}}')
        self.assertEqual(
            list(iter_sse_json_objects([chunk])),
            [{"action": "click", "target": {"by": "index", "value": 3}}],
        )

    def test_json_split_across_two_chunks(self):
        full = '{"action":"click","target":{"by":"index","value":12}}'
        cut = full.index('"index"') + 2
        chunks = [sse_delta(full[:cut]), sse_delta(full[cut:])]
        self.assertEqual(list(iter_sse_json_objects(chunks)), [json.loads(full)])

    def test_multiple_data_lines_in_one_event_are_joined(self):
        payload = json.dumps(
            {"choices": [{"delta": {"content": '{"action":"click","target":{"by":"index","value":7}}'}}]},
            ensure_ascii=False,
        )
        cut = payload.rfind("}}]}")
        event = f"data: {payload[:cut]}\ndata: {payload[cut:]}\n\n"
        self.assertEqual(
            list(iter_sse_json_objects([event])),
            [{"action": "click", "target": {"by": "index", "value": 7}}],
        )

    def test_crlf_crlf_event_separator(self):
        event = sse_delta('{"action":"wait"}').replace("\n", "\r\n")
        self.assertEqual(list(iter_sse_json_objects([event])), [{"action": "wait"}])

    def test_done_marker_stops_pulling_chunks(self):
        pulled = []

        def chunks():
            pulled.append("first")
            yield sse_delta('{"action":"done"}')
            yield "data: [DONE]\n\n"
            pulled.append("SHOULD_NOT_BE_PULLED")
            yield sse_delta('{"action":"click"}')

        self.assertEqual(list(iter_sse_json_objects(chunks())), [{"action": "done"}])
        self.assertEqual(pulled, ["first"])

    def test_raw_text_auto_detection(self):
        text = '思考中 {"action":"click","target":{"by":"index","value":1}} 结束'
        self.assertEqual(
            list(iter_sse_json_objects([text])),
            [{"action": "click", "target": {"by": "index", "value": 1}}],
        )

    def test_raw_text_flag_with_markdown_fence_and_preamble(self):
        text = '我先分析一下\n```json\n[{"action":"wait"},{"action":"done"}]\n```\n'
        self.assertEqual(
            list(iter_sse_json_objects([text], raw_text=True)),
            [{"action": "wait"}, {"action": "done"}],
        )

    def test_braces_inside_string_do_not_break_balance(self):
        text = '{"action":"type_text","text":"请输入 {a: 1} 与 } 符号"}'
        self.assertEqual(
            list(iter_sse_json_objects([text], raw_text=True)),
            [{"action": "type_text", "text": "请输入 {a: 1} 与 } 符号"}],
        )

    def test_escaped_quotes_inside_string(self):
        text = r'{"action":"type_text","text":"他说 \"{hello}\" 没问题"}'
        self.assertEqual(
            list(iter_sse_json_objects([text], raw_text=True)),
            [{"action": "type_text", "text": '他说 "{hello}" 没问题'}],
        )

    def test_chinese_text_with_braces_and_quotes(self):
        text = '{"action":"type_text","text":"中文「{}」\\"括号\\"测试"}'
        self.assertEqual(
            list(iter_sse_json_objects([text], raw_text=True)),
            [{"action": "type_text", "text": '中文「{}」"括号"测试'}],
        )

    def test_partial_json_not_yielded_early(self):
        emitted = []

        def chunks():
            emitted.append("c1")
            yield sse_delta('{"action":"type_text","text":"abc')
            emitted.append("c2")
            yield sse_delta('def"}')
            emitted.append("c3")

        it = iter_sse_json_objects(chunks())
        self.assertEqual(next(it), {"action": "type_text", "text": "abcdef"})
        self.assertEqual(emitted, ["c1", "c2"])

    def test_multiple_complete_objects_in_one_chunk(self):
        text = '{"action":"wait"}{"action":"done"}'
        self.assertEqual(
            list(iter_sse_json_objects([text], raw_text=True)),
            [{"action": "wait"}, {"action": "done"}],
        )

    def test_top_level_array_first_object_yields_before_rest(self):
        """模型直接输出数组时，第一个元素闭合就立刻 yield。"""
        tracking = []

        def chunks():
            tracking.append("chunk1_emitted")
            yield sse_delta('[{"action":"click","target":{"by":"index","value":2}},')
            tracking.append("chunk2_emitted")
            yield sse_delta('{"action":"wait"}]')

        it = iter_sse_json_objects(chunks())
        first = next(it)
        tracking.append("first_yielded")
        self.assertEqual(first, {"action": "click", "target": {"by": "index", "value": 2}})
        self.assertEqual(tracking, ["chunk1_emitted", "first_yielded"])
        self.assertEqual(next(it), {"action": "wait"})
        self.assertEqual(tracking, ["chunk1_emitted", "first_yielded", "chunk2_emitted"])

    def test_array_with_preamble_and_fence(self):
        text = '【计划】\n```json\n[{"action":"click"}, {"action":"done"}]\n```'
        self.assertEqual(
            list(iter_sse_json_objects([text], raw_text=True)),
            [{"action": "click"}, {"action": "done"}],
        )

    def test_nested_objects_not_yielded_separately(self):
        text = '{"action":"click","target":{"by":"index","value":9},"expected":{"text_present":["已保存"]}}'
        self.assertEqual(
            list(iter_sse_json_objects([text], raw_text=True)),
            [json.loads(text)],
        )

    def test_bytes_chunks_split_utf8_sequence(self):
        raw = '{"action":"type_text","text":"中文测试"}'
        data = raw.encode("utf-8")
        cut = data.index("中".encode("utf-8")) + 1  # 切在 UTF-8 三字节字符中间
        self.assertEqual(
            list(iter_sse_json_objects([data[:cut], data[cut:]])),
            [{"action": "type_text", "text": "中文测试"}],
        )

    def test_delta_null_content_and_empty_chunks_ignored(self):
        e1 = json.dumps({"choices": [{"delta": {"role": "assistant", "content": None}}]})
        e2 = json.dumps({"choices": [{"delta": {"content": '{"action":"wait"}'}}]})
        self.assertEqual(
            list(iter_sse_json_objects([": keepalive\n\n", "", f"data: {e1}\n\n", f"data: {e2}\n\n"])),
            [{"action": "wait"}],
        )

    def test_bare_action_object_in_sse_data(self):
        self.assertEqual(
            list(iter_sse_json_objects(['data: {"action":"done"}\n\n'])),
            [{"action": "done"}],
        )

    def test_invalid_json_object_is_skipped_without_stopping_stream(self):
        text = '{"action":bad}{"action":"wait"}{"action":"done"}'
        self.assertEqual(
            list(iter_sse_json_objects([text], raw_text=True)),
            [{"action": "wait"}, {"action": "done"}],
        )

    def test_generator_laziness(self):
        pulled = []

        def chunks():
            pulled.append(1)
            yield sse_delta('{"action":"click"}')
            pulled.append(2)
            yield sse_delta('{"action":"wait"}')

        it = iter_sse_json_objects(chunks())
        self.assertEqual(next(it), {"action": "click"})
        self.assertEqual(pulled, [1])

    def test_large_prefix_and_many_objects_linear(self):
        preamble = "x" * 30000
        objs = [{"action": "wait", "n": i} for i in range(600)]
        text = preamble + "".join(json.dumps(o, ensure_ascii=False) for o in objs)
        t0 = time.monotonic()
        parsed = list(iter_sse_json_objects([text], raw_text=True))
        elapsed = time.monotonic() - t0
        self.assertEqual(parsed, objs)
        self.assertLess(elapsed, 3.0)

    def test_empty_stream_returns_nothing(self):
        self.assertEqual(list(iter_sse_json_objects([])), [])
        self.assertEqual(list(iter_sse_json_objects([": comment\n\n", "data: [DONE]\n\n"])), [])


if __name__ == "__main__":
    unittest.main()
