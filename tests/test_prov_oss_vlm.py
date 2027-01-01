"""Tests for the open-weights VLM text adapters (UI-TARS, Qwen3-VL, Qwen-CUA)."""
from __future__ import annotations

import json
import unittest

from neurocu.contracts import ActionType
from neurocu.providers.oss_vlm_adapter import (
    parse_qwen_actions,
    parse_qwen_text,
    parse_uitars_actions,
    parse_uitars_text,
)

W, H = 1920, 1080


def qwen_xml(action: str, **params) -> str:
    body = f"<parameter=action>\n{action}\n</parameter>\n"
    for k, v in params.items():
        body += f"<parameter={k}>\n{v}\n</parameter>\n"
    return f"<tool_call>\n<function=computer_use>\n{body}</function>\n</tool_call>"


class TestUITarsOfficialTemplate(unittest.TestCase):
    def test_official_click_point_tag(self):
        text = "Thought: Click the Save button\nAction: click(point='<point>197 525</point>')"
        a = parse_uitars_text(text, W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertAlmostEqual(a.x, 197 * 1920 / 1000, places=9)
        self.assertAlmostEqual(a.y, 525 * 1080 / 1000, places=9)
        self.assertEqual((a.x, a.y), (378.24, 567.0))
        self.assertEqual(a.meta["vendor"], "uitars")
        self.assertEqual(a.meta["vlm_action"], "click")

    def test_legacy_start_box_parentheses(self):
        a = parse_uitars_text("Action: click(start_box='(512, 430)')", W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertEqual((a.x, a.y), (983.04, 464.4))

    def test_left_double_and_right_single(self):
        self.assertEqual(parse_uitars_text("Action: left_double(point='<point>10 20</point>')", W, H).action_type, ActionType.DOUBLE_CLICK)
        self.assertEqual(parse_uitars_text("Action: right_single(point='<point>10 20</point>')", W, H).action_type, ActionType.RIGHT_CLICK)

    def test_drag(self):
        a = parse_uitars_text(
            "Action: drag(start_point='<point>100 200</point>', end_point='<point>300 400</point>')", W, H
        )
        self.assertEqual(a.action_type, ActionType.DRAG)
        self.assertEqual((a.x, a.y, a.to_x, a.to_y), (192.0, 216.0, 576.0, 432.0))

    def test_hotkey_spaces_to_plus(self):
        a = parse_uitars_text("Action: hotkey(key='ctrl c')", W, H)
        self.assertEqual(a.action_type, ActionType.PRESS_KEY)
        self.assertEqual(a.text, "ctrl+c")

    def test_type_unescapes_newlines_and_quotes(self):
        a = parse_uitars_text("Action: type(content='hello\\nworld')", W, H)
        self.assertEqual(a.action_type, ActionType.TYPE_TEXT)
        self.assertEqual(a.text, "hello\nworld")
        b = parse_uitars_text("Action: type(content='it\\'s ok')", W, H)
        self.assertEqual(b.text, "it's ok")

    def test_scroll_direction_and_default_amount(self):
        down = parse_uitars_text("Action: scroll(point='<point>500 500</point>', direction='down or up or right or left')", W, H)
        self.assertEqual(down.action_type, ActionType.SCROLL)
        self.assertEqual(down.scroll_y, 3)
        self.assertTrue(down.meta["amount_defaulted"])
        self.assertEqual(down.meta["direction"], "down")
        up = parse_uitars_text("Action: scroll(point='<point>10 10</point>', direction='up')", W, H)
        self.assertEqual(up.scroll_y, -3)
        right = parse_uitars_text("Action: scroll(point='<point>10 10</point>', direction='right')", W, H)
        self.assertEqual(right.scroll_x, 3)

    def test_wait_defaults_to_five_seconds(self):
        a = parse_uitars_text("Action: wait()", W, H)
        self.assertEqual(a.action_type, ActionType.WAIT)
        self.assertEqual(a.duration_ms, 5000)

    def test_finished_becomes_done(self):
        a = parse_uitars_text("Thought: all set\nAction: finished(content='task complete')", W, H)
        self.assertEqual(a.action_type, ActionType.DONE)
        self.assertEqual(a.text, "task complete")

    def test_long_press_and_mobile_only(self):
        lp = parse_uitars_text("Action: long_press(point='<point>100 100</point>')", W, H)
        self.assertEqual(lp.action_type, ActionType.CLICK)
        self.assertTrue(lp.meta["long_press"])
        self.assertIsNone(parse_uitars_text("Action: open_app(app_name='Chrome')", W, H))
        self.assertIsNone(parse_uitars_text("Action: press_home()", W, H))


class TestUITarsRobustness(unittest.TestCase):
    def test_multiple_actions_first_returned_and_all_listed(self):
        text = (
            "Thought: scroll a bit\nAction: scroll(point='<point>500 500</point>', direction='down')\n"
            "Thought: now click\nAction: click(point='<point>30 40</point>')"
        )
        all_actions = parse_uitars_actions(text, W, H)
        self.assertEqual([a.action_type for a in all_actions], [ActionType.SCROLL, ActionType.CLICK])
        first = parse_uitars_text(text, W, H)
        self.assertEqual(first.action_type, ActionType.SCROLL)

    def test_unknown_action_skipped_to_next_valid(self):
        text = "Action: teleport(point='<point>1 1</point>')\nAction: click(point='<point>2 2</point>')"
        a = parse_uitars_text(text, W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)

    def test_clamping(self):
        a = parse_uitars_text("Action: click(point='<point>1500 -20</point>')", W, H)
        self.assertEqual((a.x, a.y), (1919.0, 0.0))

    def test_malformed_returns_none(self):
        self.assertIsNone(parse_uitars_text("", W, H))
        self.assertIsNone(parse_uitars_text(None, W, H))
        self.assertIsNone(parse_uitars_text("Thought: nothing to do here", W, H))
        self.assertIsNone(parse_uitars_text("Action: click()", W, H))
        self.assertIsNone(parse_uitars_text("Action: click(point='<point>abc def</point>')", W, H))
        self.assertIsNone(parse_uitars_text("Action: click(point='<point>10 20</point>'", W, H))
        self.assertEqual(parse_uitars_actions("garbage", W, H), [])


class TestQwenCuaXml(unittest.TestCase):
    def test_left_click_normalized_999(self):
        a = parse_qwen_text(qwen_xml("left_click", coordinate="[500, 420]"), W, H, model_family="qwen_cua")
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertAlmostEqual(a.x, 500 * 1920 / 999, places=9)
        self.assertAlmostEqual(a.y, 420 * 1080 / 999, places=9)
        self.assertAlmostEqual(a.x, 960.960960960961, places=9)
        self.assertEqual(a.meta["model_family"], "qwen_cua")
        self.assertEqual(a.meta["grid"], "norm999")
        self.assertEqual(a.meta["source_field"], "coordinate")

    def test_same_xml_under_qwen3_vl_uses_1000_grid(self):
        a = parse_qwen_text(qwen_xml("left_click", coordinate="[500, 420]"), W, H, model_family="qwen3_vl")
        self.assertEqual((a.x, a.y), (960.0, 453.6))

    def test_families_differ_as_specified(self):
        xml = qwen_xml("left_click", coordinate="[500, 420]")
        cua = parse_qwen_text(xml, W, H, model_family="qwen_cua")
        vl = parse_qwen_text(xml, W, H, model_family="qwen3_vl")
        self.assertNotAlmostEqual(cua.x, vl.x, places=3)
        self.assertGreater(cua.x, vl.x)

    def test_xml_type_press_key_scroll(self):
        t = parse_qwen_text(qwen_xml("type", text="hello"), W, H, model_family="qwen_cua")
        self.assertEqual(t.action_type, ActionType.TYPE_TEXT)
        self.assertEqual(t.text, "hello")
        k = parse_qwen_text(qwen_xml("press_key", key="ctrl+s"), W, H, model_family="qwen_cua")
        self.assertEqual(k.action_type, ActionType.PRESS_KEY)
        self.assertEqual(k.text, "ctrl+s")
        s = parse_qwen_text(qwen_xml("scroll", direction="down", coordinate="[500, 500]"), W, H, model_family="qwen_cua")
        self.assertEqual(s.action_type, ActionType.SCROLL)
        self.assertEqual(s.scroll_y, 3)
        self.assertTrue(s.meta["amount_defaulted"])

    def test_xml_terminate_success_and_failure(self):
        ok = parse_qwen_text(qwen_xml("terminate", status="success", message="done"), W, H, model_family="qwen_cua")
        self.assertEqual(ok.action_type, ActionType.DONE)
        self.assertEqual(ok.text, "done")
        bad = parse_qwen_text(qwen_xml("terminate", status="failure", message="stuck"), W, H, model_family="qwen_cua")
        self.assertEqual(bad.action_type, ActionType.FAIL)


class TestQwenJson(unittest.TestCase):
    def test_tool_call_name_arguments(self):
        text = json.dumps({"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 420]}})
        a = parse_qwen_text(text, W, H, model_family="qwen3_vl")
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertEqual((a.x, a.y), (960.0, 453.6))

    def test_bare_action_object_with_x_y(self):
        text = json.dumps({"action": "click", "x": 500, "y": 420})
        a = parse_qwen_text(text, W, H, model_family="qwen_cua")
        self.assertAlmostEqual(a.x, 500 * 1920 / 999, places=9)
        self.assertAlmostEqual(a.y, 420 * 1080 / 999, places=9)

    def test_bbox_resolves_to_centre(self):
        text = json.dumps({"action": "click", "bbox": [100, 200, 300, 400]})
        a = parse_qwen_text(text, W, H, model_family="qwen3_vl")
        self.assertEqual((a.x, a.y), (384.0, 324.0))
        self.assertEqual(a.meta["kind"], "bbox")

    def test_box_field_alias(self):
        text = json.dumps({"action": "click", "box": "[200, 400, 400, 600]"})
        a = parse_qwen_text(text, W, H, model_family="qwen3_vl")
        # centre of [200,400,400,600] is (300,500) on the 0-1000 grid
        self.assertEqual((a.x, a.y), (576.0, 540.0))

    def test_qwen2_5_vl_absolute_pixels(self):
        text = json.dumps({"action": "click", "coordinate": [960, 540]})
        a = parse_qwen_text(text, W, H, model_family="qwen2_5_vl")
        self.assertEqual((a.x, a.y), (960.0, 540.0))
        self.assertEqual(a.meta["grid"], "pixels")

    def test_fenced_json_block(self):
        text = "```json\n" + json.dumps({"name": "computer_use", "arguments": {"action": "click", "coordinate": [100, 100]}}) + "\n```"
        a = parse_qwen_text(text, W, H, model_family="qwen3_vl")
        self.assertEqual((a.x, a.y), (192.0, 108.0))

    def test_openai_style_function_wrapper(self):
        text = json.dumps({"function": {"name": "computer_use", "arguments": json.dumps({"action": "double_click", "coordinate": [100, 100]})}})
        a = parse_qwen_text(text, W, H, model_family="qwen3_vl")
        self.assertEqual(a.action_type, ActionType.DOUBLE_CLICK)
        self.assertEqual((a.x, a.y), (192.0, 108.0))

    def test_aliases(self):
        def q(obj, fam="qwen3_vl"):
            return parse_qwen_text(json.dumps(obj), W, H, model_family=fam)

        self.assertEqual(q({"action": "hover", "x": 100, "y": 200}).action_type, ActionType.MOVE)
        self.assertEqual(q({"action": "type_text", "text": "hi"}).action_type, ActionType.TYPE_TEXT)
        self.assertEqual(q({"action": "key", "keys": ["ctrl", "c"]}).text, "ctrl+c")
        w = q({"action": "wait", "seconds": 2})
        self.assertEqual((w.action_type, w.duration_ms), (ActionType.WAIT, 2000))
        self.assertEqual(q({"action": "screenshot"}).action_type, ActionType.FOVEATE)
        self.assertEqual(q({"action": "ask_user", "text": "which one?"}).action_type, ActionType.ASK_HUMAN)
        self.assertEqual(q({"action": "right_click", "x": 1, "y": 1}).action_type, ActionType.RIGHT_CLICK)
        self.assertEqual(q({"action": "double_click", "x": 1, "y": 1}).action_type, ActionType.DOUBLE_CLICK)
        drag = q({"action": "drag", "start": [100, 100], "end": [200, 200]})
        self.assertEqual(drag.action_type, ActionType.DRAG)
        self.assertEqual((drag.x, drag.y, drag.to_x, drag.to_y), (192.0, 108.0, 384.0, 216.0))

    def test_scroll_numeric_delta(self):
        a = parse_qwen_text(json.dumps({"action": "scroll", "delta_y": -120}), W, H, model_family="qwen3_vl")
        self.assertEqual(a.action_type, ActionType.SCROLL)
        self.assertEqual(a.scroll_y, -120)

    def test_multiple_json_actions_listed_in_order(self):
        text = json.dumps({"action": "click", "x": 10, "y": 10}) + "\n" + json.dumps({"action": "wait", "seconds": 1})
        acts = parse_qwen_actions(text, W, H, model_family="qwen3_vl")
        self.assertEqual([a.action_type for a in acts], [ActionType.CLICK, ActionType.WAIT])


class TestQwenRobustness(unittest.TestCase):
    def test_grounding_only_json_is_not_an_action(self):
        self.assertIsNone(parse_qwen_text(json.dumps({"point_2d": [100, 200], "label": "Save"}), W, H, model_family="qwen3_vl"))

    def test_invalid_or_incomplete_returns_none(self):
        self.assertIsNone(parse_qwen_text("no json here", W, H))
        self.assertIsNone(parse_qwen_text(None, W, H))
        self.assertIsNone(parse_qwen_text(json.dumps({"action": "click"}), W, H))
        self.assertIsNone(parse_qwen_text(json.dumps({"action": "teleport", "x": 1, "y": 1}), W, H))
        self.assertIsNone(parse_qwen_text('{"action": "click", "x": ', W, H))
        self.assertIsNone(parse_qwen_text(qwen_xml("type"), W, H))

    def test_unknown_model_family_raises(self):
        with self.assertRaises(ValueError):
            parse_qwen_text("{}", W, H, model_family="qwen9_vl")

    def test_clamping_in_qwen_families(self):
        a = parse_qwen_text(json.dumps({"action": "click", "x": 5000, "y": -10}), W, H, model_family="qwen_cua")
        self.assertEqual((a.x, a.y), (1919.0, 0.0))


if __name__ == "__main__":
    unittest.main()
