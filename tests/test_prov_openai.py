"""Tests for the OpenAI Responses computer-tool adapter (incl. safety-check iron rule)."""
from __future__ import annotations

import base64
import unittest

from neurocu.contracts import ActionType
from neurocu.providers.openai_adapter import (
    build_computer_call_output,
    collect_pending_check_ids,
    normalize_pending_safety_checks,
    parse_computer_call,
)

W, H = 1920, 1080
PNG = b"\x89PNG\r\n\x1a\nfake-image"
B64 = base64.b64encode(PNG).decode("ascii")

PENDING = [
    {
        "id": "cu_sc_67cb",
        "code": "malicious_instructions",
        "message": "We've detected instructions that may cause your application to perform malicious or unauthorized actions.",
    }
]


def call(actions, pending=None, **extra) -> dict:
    item = {"type": "computer_call", "call_id": "call_002", "actions": actions, "status": "completed"}
    if pending is not None:
        item["pending_safety_checks"] = pending
    item.update(extra)
    return item


class TestOpenAIBatchParsing(unittest.TestCase):
    def test_batched_click_and_type(self):
        actions, pending = parse_computer_call(call([{"type": "click", "button": "left", "x": 405, "y": 157}, {"type": "type", "text": "penguin"}]), W, H)
        self.assertEqual(pending, [])
        self.assertEqual([a.action_type for a in actions], [ActionType.CLICK, ActionType.TYPE_TEXT])
        click, typing = actions
        self.assertEqual((click.x, click.y), (405.0, 157.0))
        self.assertEqual(click.meta["button"], "left")
        self.assertEqual(click.risk, "normal")
        self.assertEqual(typing.text, "penguin")
        self.assertIsNone(typing.x)
        self.assertIsNone(typing.target)

    def test_first_call_may_be_screenshot_only(self):
        actions, pending = parse_computer_call(call([{"type": "screenshot"}]), W, H)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].action_type, ActionType.FOVEATE)
        self.assertEqual(actions[0].meta["purpose"], "screenshot")
        self.assertIsNone(actions[0].x)

    def test_unknown_actions_are_skipped_not_fatal(self):
        actions, _ = parse_computer_call(call([{"type": "hologram", "x": 1, "y": 2}, {"type": "move", "x": 5, "y": 6}]), W, H)
        self.assertEqual([a.action_type for a in actions], [ActionType.MOVE])

    def test_legacy_single_action_key_is_tolerated(self):
        item = {"type": "computer_call", "call_id": "call_legacy", "action": {"type": "click", "button": "left", "x": 7, "y": 8}}
        actions, _ = parse_computer_call(item, W, H)
        self.assertEqual(len(actions), 1)
        self.assertEqual((actions[0].x, actions[0].y), (7.0, 8.0))

    def test_coordinates_clamped(self):
        actions, _ = parse_computer_call(call([{"type": "click", "button": "left", "x": 9999, "y": -5}]), W, H)
        self.assertEqual((actions[0].x, actions[0].y), (1919.0, 0.0))


class TestOpenAIPointerAndKeyboard(unittest.TestCase):
    def test_right_and_middle_buttons(self):
        actions, _ = parse_computer_call(call([
            {"type": "click", "button": "right", "x": 1, "y": 2},
            {"type": "click", "button": "middle", "x": 3, "y": 4},
        ]), W, H)
        self.assertEqual(actions[0].action_type, ActionType.RIGHT_CLICK)
        self.assertEqual(actions[1].action_type, ActionType.CLICK)
        self.assertEqual(actions[1].meta["button"], "middle")

    def test_wheel_click_becomes_scroll(self):
        actions, _ = parse_computer_call(call([{"type": "click", "button": "wheel", "x": 10, "y": 20, "scroll_x": 0, "scroll_y": -3}]), W, H)
        self.assertEqual(actions[0].action_type, ActionType.SCROLL)
        self.assertEqual(actions[0].scroll_y, -3)
        self.assertEqual(actions[0].meta["button"], "wheel")

    def test_double_click(self):
        actions, _ = parse_computer_call(call([{"type": "double_click", "x": 9, "y": 8}]), W, H)
        self.assertEqual(actions[0].action_type, ActionType.DOUBLE_CLICK)

    def test_keypress_normalisation(self):
        actions, _ = parse_computer_call(call([
            {"type": "keypress", "keys": ["Ctrl", "C"]},
            {"type": "keypress", "keys": ["ENTER"]},
        ]), W, H)
        self.assertEqual(actions[0].action_type, ActionType.PRESS_KEY)
        self.assertEqual(actions[0].text, "ctrl+c")
        self.assertEqual(actions[1].text, "enter")
        self.assertEqual(actions[0].meta["keys"], ["Ctrl", "C"])

    def test_scroll_with_anchor(self):
        actions, _ = parse_computer_call(call([{"type": "scroll", "scroll_x": -3, "scroll_y": 5, "x": 300, "y": 400}]), W, H)
        a = actions[0]
        self.assertEqual(a.action_type, ActionType.SCROLL)
        self.assertEqual((a.scroll_x, a.scroll_y), (-3, 5))
        self.assertEqual((a.x, a.y), (300.0, 400.0))

    def test_drag_path(self):
        path = [{"x": 10, "y": 20}, {"x": 50, "y": 60}, {"x": 100, "y": 200}]
        actions, _ = parse_computer_call(call([{"type": "drag", "path": path}]), W, H)
        a = actions[0]
        self.assertEqual(a.action_type, ActionType.DRAG)
        self.assertEqual((a.x, a.y, a.to_x, a.to_y), (10.0, 20.0, 100.0, 200.0))
        self.assertEqual(len(a.meta["path"]), 3)

    def test_drag_with_too_short_path_skipped(self):
        actions, _ = parse_computer_call(call([{"type": "drag", "path": [{"x": 1, "y": 2}]}]), W, H)
        self.assertEqual(actions, [])

    def test_wait_default_and_explicit(self):
        actions, _ = parse_computer_call(call([{"type": "wait"}, {"type": "wait", "ms": 250}]), W, H)
        self.assertEqual(actions[0].action_type, ActionType.WAIT)
        self.assertEqual(actions[0].duration_ms, 1000)
        self.assertEqual(actions[1].duration_ms, 250)
        self.assertEqual(actions[1].timeout_ms, 5000)


class TestOpenAISafetyChecks(unittest.TestCase):
    def test_pending_checks_force_critical_risk_on_every_action(self):
        actions, pending = parse_computer_call(
            call([{"type": "click", "button": "left", "x": 1, "y": 2}, {"type": "type", "text": "hi"}], pending=PENDING), W, H
        )
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], "cu_sc_67cb")
        self.assertEqual(pending[0]["code"], "malicious_instructions")
        for a in actions:
            self.assertEqual(a.risk, "critical")
            self.assertTrue(a.meta["requires_human_approval"])
            self.assertEqual(a.meta["pending_safety_check_ids"], ["cu_sc_67cb"])

    def test_empty_pending_list_keeps_normal_risk(self):
        actions, pending = parse_computer_call(call([{"type": "click", "button": "left", "x": 1, "y": 2}], pending=[]), W, H)
        self.assertEqual(pending, [])
        self.assertEqual(actions[0].risk, "normal")
        self.assertNotIn("requires_human_approval", actions[0].meta)

    def test_returned_pending_is_a_defensive_copy(self):
        src = [dict(PENDING[0])]
        _, pending = parse_computer_call(call([{"type": "screenshot"}], pending=src), W, H)
        pending[0]["code"] = "tampered"
        self.assertEqual(src[0]["code"], "malicious_instructions")

    def test_malformed_pending_entries_are_dropped(self):
        cleaned = normalize_pending_safety_checks([{"code": "x"}, "nope", {"id": "a", "code": "b", "message": "c"}])
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["id"], "a")
        self.assertEqual(collect_pending_check_ids(cleaned), ["a"])

    def test_build_output_default_never_acknowledges(self):
        _, pending = parse_computer_call(call([{"type": "click", "button": "left", "x": 1, "y": 2}], pending=PENDING), W, H)
        out = build_computer_call_output("call_002", PNG, acknowledged_checks=pending)
        self.assertEqual(out["acknowledged_safety_checks"], [])

    def test_build_output_without_any_arguments_acknowledges_nothing(self):
        out = build_computer_call_output("call_002", PNG)
        self.assertEqual(out["acknowledged_safety_checks"], [])

    def test_only_explicitly_approved_ids_are_echoed(self):
        two = [
            {"id": "cu_sc_1", "code": "malicious_instructions", "message": "m1"},
            {"id": "cu_sc_2", "code": "sensitive_domain", "message": "m2"},
        ]
        out = build_computer_call_output("call_9", PNG, acknowledged_checks=two, safety_check_ids_approved=["cu_sc_2"])
        self.assertEqual(out["acknowledged_safety_checks"], [{"id": "cu_sc_2", "code": "sensitive_domain", "message": "m2"}])

    def test_unknown_approved_id_is_ignored(self):
        out = build_computer_call_output("call_9", PNG, acknowledged_checks=PENDING, safety_check_ids_approved=["not_a_check"])
        self.assertEqual(out["acknowledged_safety_checks"], [])

    def test_approved_ids_without_checks_do_not_fabricate_acknowledgement(self):
        out = build_computer_call_output("call_9", PNG, acknowledged_checks=None, safety_check_ids_approved=["cu_sc_67cb"])
        self.assertEqual(out["acknowledged_safety_checks"], [])

    def test_output_shape(self):
        out = build_computer_call_output("call_002", B64)
        self.assertEqual(out["type"], "computer_call_output")
        self.assertEqual(out["call_id"], "call_002")
        self.assertEqual(out["output"]["type"], "computer_screenshot")
        self.assertEqual(out["output"]["image_url"], "data:image/png;base64," + B64)
        self.assertEqual(out["output"]["detail"], "original")

    def test_output_accepts_bytes_and_strips_data_url_prefix(self):
        a = build_computer_call_output("c", PNG)
        b = build_computer_call_output("c", "data:image/png;base64," + B64)
        self.assertEqual(a["output"]["image_url"], b["output"]["image_url"])

    def test_output_rejects_empty_screenshot(self):
        with self.assertRaises(ValueError):
            build_computer_call_output("c", "")


class TestOpenAIMalformed(unittest.TestCase):
    def test_non_dict_and_wrong_type(self):
        self.assertEqual(parse_computer_call(None, W, H), ([], []))
        self.assertEqual(parse_computer_call("x", W, H), ([], []))
        self.assertEqual(parse_computer_call({"type": "message", "actions": [{"type": "click"}]}, W, H), ([], []))

    def test_actions_not_a_list(self):
        self.assertEqual(parse_computer_call({"type": "computer_call", "actions": "nope"}, W, H), ([], []))

    def test_type_without_text_is_skipped(self):
        actions, _ = parse_computer_call(call([{"type": "type"}]), W, H)
        self.assertEqual(actions, [])

    def test_keypress_without_keys_is_skipped(self):
        actions, _ = parse_computer_call(call([{"type": "keypress", "keys": []}]), W, H)
        self.assertEqual(actions, [])


if __name__ == "__main__":
    unittest.main()
