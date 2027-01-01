"""Tests for the Gemini Interactions ``computer_use`` adapter (0..999 grid)."""
from __future__ import annotations

import json
import unittest

from neurocu.contracts import ActionType
from neurocu.providers import coord_spaces as cs
from neurocu.providers.gemini_adapter import (
    build_gemini_function_response,
    parse_gemini_function_call,
)

W, H = 1920, 1080


def fc(name: str, args: dict | None = None, **extra) -> dict:
    step = {"type": "function_call", "name": name, "arguments": args or {}}
    step.update(extra)
    return step


class TestGeminiPointer(unittest.TestCase):
    def test_click_normalized_999(self):
        a = parse_gemini_function_call(fc("click", {"x": 60, "y": 100, "intent": "Open the menu"}), W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertAlmostEqual(a.x, 60 * 1920 / 999, places=9)
        self.assertAlmostEqual(a.y, 100 * 1080 / 999, places=9)
        self.assertAlmostEqual(a.x, 115.315315315, places=6)
        self.assertEqual(a.meta["intent"], "Open the menu")
        self.assertEqual(a.meta["vendor"], "gemini")
        self.assertEqual(a.risk, "normal")

    def test_click_is_not_pixel_space(self):
        # 60 must not be interpreted as 60 px.
        a = parse_gemini_function_call(fc("click", {"x": 60, "y": 60}), W, H)
        self.assertGreater(a.x, 100.0)

    def test_double_triple_middle_right_move(self):
        self.assertEqual(parse_gemini_function_call(fc("double_click", {"x": 1, "y": 1}), W, H).action_type, ActionType.DOUBLE_CLICK)
        triple = parse_gemini_function_call(fc("triple_click", {"x": 1, "y": 1}), W, H)
        self.assertEqual(triple.action_type, ActionType.CLICK)
        self.assertEqual(triple.meta["clicks"], 3)
        middle = parse_gemini_function_call(fc("middle_click", {"x": 1, "y": 1}), W, H)
        self.assertEqual(middle.meta["button"], "middle")
        self.assertEqual(parse_gemini_function_call(fc("right_click", {"x": 1, "y": 1}), W, H).action_type, ActionType.RIGHT_CLICK)
        self.assertEqual(parse_gemini_function_call(fc("move", {"x": 1, "y": 1}), W, H).action_type, ActionType.MOVE)

    def test_mouse_down_up_are_low_level(self):
        down = parse_gemini_function_call(fc("mouse_down", {"x": 1, "y": 1}), W, H)
        up = parse_gemini_function_call(fc("mouse_up", {"x": 1, "y": 1}), W, H)
        self.assertEqual(down.meta["phase"], "down")
        self.assertTrue(down.meta["low_level"])
        self.assertEqual(up.meta["phase"], "up")

    def test_long_press_duration(self):
        a = parse_gemini_function_call(fc("long_press", {"x": 10, "y": 10}), W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertTrue(a.meta["long_press"])
        self.assertEqual(a.duration_ms, 800)
        b = parse_gemini_function_call(fc("long_press", {"x": 10, "y": 10, "duration_ms": 1500}), W, H)
        self.assertEqual(b.duration_ms, 1500)

    def test_coordinates_clamped(self):
        a = parse_gemini_function_call(fc("click", {"x": 1500, "y": -20}), W, H)
        self.assertEqual((a.x, a.y), (1919.0, 0.0))

    def test_click_without_y_returns_none(self):
        self.assertIsNone(parse_gemini_function_call(fc("click", {"x": 10}), W, H))


class TestGeminiSafety(unittest.TestCase):
    def test_require_confirmation_forces_critical(self):
        a = parse_gemini_function_call(
            fc("click", {"x": 60, "y": 100, "safety_decision": {"explanation": "Must check check-box", "decision": "require_confirmation"}}), W, H
        )
        self.assertEqual(a.risk, "critical")
        self.assertTrue(a.meta["requires_human_approval"])
        self.assertEqual(a.meta["safety_verdict"], "require_confirmation")
        self.assertEqual(a.meta["safety_decision"]["decision"], "require_confirmation")

    def test_blocked_is_critical_and_flagged(self):
        a = parse_gemini_function_call(fc("click", {"x": 1, "y": 1, "safety_decision": {"decision": "blocked", "explanation": "no"}}), W, H)
        self.assertEqual(a.risk, "critical")
        self.assertTrue(a.meta["blocked"])
        self.assertTrue(a.meta["requires_human_approval"])

    def test_allowed_decision_stays_normal(self):
        a = parse_gemini_function_call(fc("click", {"x": 1, "y": 1, "safety_decision": {"decision": "allowed", "explanation": "fine"}}), W, H)
        self.assertEqual(a.risk, "normal")
        self.assertEqual(a.meta["safety_verdict"], "allowed")
        self.assertNotIn("requires_human_approval", a.meta)

    def test_no_safety_decision_stays_normal(self):
        a = parse_gemini_function_call(fc("click", {"x": 1, "y": 1}), W, H)
        self.assertEqual(a.risk, "normal")
        self.assertNotIn("safety_decision", a.meta)


class TestGeminiKeyboardScrollDrag(unittest.TestCase):
    def test_type_and_press_enter_flag(self):
        a = parse_gemini_function_call(fc("type", {"text": "hello", "press_enter": True}), W, H)
        self.assertEqual(a.action_type, ActionType.TYPE_TEXT)
        self.assertEqual(a.text, "hello")
        self.assertTrue(a.meta["press_enter"])

    def test_press_key_and_key_down(self):
        a = parse_gemini_function_call(fc("press_key", {"key": "Enter"}), W, H)
        self.assertEqual(a.action_type, ActionType.PRESS_KEY)
        self.assertEqual(a.text, "enter")
        down = parse_gemini_function_call(fc("key_down", {"keys": ["Shift"]}), W, H)
        self.assertEqual(down.text, "shift")
        self.assertEqual(down.meta["phase"], "down")

    def test_hotkey(self):
        a = parse_gemini_function_call(fc("hotkey", {"keys": ["Ctrl", "Shift", "T"]}), W, H)
        self.assertEqual(a.action_type, ActionType.PRESS_KEY)
        self.assertEqual(a.text, "ctrl+shift+t")

    def test_scroll_down_up_right(self):
        down = parse_gemini_function_call(fc("scroll", {"direction": "down", "magnitude_in_pixels": 300}), W, H)
        self.assertEqual(down.action_type, ActionType.SCROLL)
        self.assertEqual((down.scroll_x, down.scroll_y), (0, 300))
        up = parse_gemini_function_call(fc("scroll", {"direction": "up", "magnitude_in_pixels": 120}), W, H)
        self.assertEqual(up.scroll_y, -120)
        right = parse_gemini_function_call(fc("scroll", {"direction": "right"}), W, H)
        self.assertEqual(right.scroll_x, 300)
        self.assertTrue(right.meta["magnitude_defaulted"])

    def test_scroll_magnitude_clamped_to_999(self):
        a = parse_gemini_function_call(fc("scroll", {"direction": "down", "magnitude_in_pixels": 5000}), W, H)
        self.assertEqual(a.scroll_y, 999)

    def test_scroll_bad_direction_returns_none(self):
        self.assertIsNone(parse_gemini_function_call(fc("scroll", {"direction": "diagonal"}), W, H))

    def test_drag_and_drop(self):
        a = parse_gemini_function_call(fc("drag_and_drop", {"start_x": 100, "start_y": 200, "end_x": 500, "end_y": 500}), W, H)
        self.assertEqual(a.action_type, ActionType.DRAG)
        self.assertAlmostEqual(a.x, 100 * 1920 / 999, places=9)
        self.assertAlmostEqual(a.y, 200 * 1080 / 999, places=9)
        self.assertAlmostEqual(a.to_x, 500 * 1920 / 999, places=9)
        self.assertAlmostEqual(a.to_y, 500 * 1080 / 999, places=9)

    def test_wait_and_screenshot(self):
        w1 = parse_gemini_function_call(fc("wait", {}), W, H)
        self.assertEqual(w1.action_type, ActionType.WAIT)
        self.assertEqual(w1.duration_ms, 1000)
        w2 = parse_gemini_function_call(fc("wait", {"seconds": 2.5}), W, H)
        self.assertEqual(w2.duration_ms, 2500)
        s = parse_gemini_function_call(fc("take_screenshot", {}), W, H)
        self.assertEqual(s.action_type, ActionType.FOVEATE)
        self.assertEqual(s.meta["purpose"], "screenshot")


class TestGeminiNavigationAndMalformed(unittest.TestCase):
    def test_go_back_forward_keyboard_fallback(self):
        back = parse_gemini_function_call(fc("go_back", {}), W, H)
        self.assertEqual(back.action_type, ActionType.PRESS_KEY)
        self.assertEqual(back.text, "alt+left")
        self.assertTrue(back.meta["browser_navigation"])
        fwd = parse_gemini_function_call(fc("go_forward", {}), W, H)
        self.assertEqual(fwd.text, "alt+right")

    def test_navigate_and_mobile_only_return_none(self):
        self.assertIsNone(parse_gemini_function_call(fc("navigate", {"url": "https://example.com"}), W, H))
        self.assertIsNone(parse_gemini_function_call(fc("open_app", {"app_name": "Settings"}), W, H))
        self.assertIsNone(parse_gemini_function_call(fc("list_apps", {}), W, H))

    def test_legacy_at_names_are_rejected(self):
        for legacy in ("click_at", "type_text_at", "scroll_at", "hover_at", "key_combination", "wait_5_seconds"):
            self.assertIsNone(parse_gemini_function_call(fc(legacy, {"x": 1, "y": 1}), W, H), msg=legacy)

    def test_arguments_as_json_string(self):
        a = parse_gemini_function_call({"type": "function_call", "name": "click", "arguments": '{"x": 100, "y": 200}'}, W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertAlmostEqual(a.x, 100 * 1920 / 999, places=9)

    def test_steps_wrapper(self):
        interaction = {"steps": [{"type": "model_output"}, fc("click", {"x": 0, "y": 0})]}
        a = parse_gemini_function_call(interaction, W, H)
        self.assertEqual((a.x, a.y), (0.0, 0.0))

    def test_malformed_inputs_return_none(self):
        self.assertIsNone(parse_gemini_function_call(None, W, H))
        self.assertIsNone(parse_gemini_function_call({}, W, H))
        self.assertIsNone(parse_gemini_function_call({"type": "function_call"}, W, H))
        self.assertIsNone(parse_gemini_function_call({"type": "model_output", "content": "hi"}, W, H))
        self.assertIsNone(parse_gemini_function_call(fc("unknown_function", {"x": 1, "y": 1}), W, H))
        self.assertIsNone(parse_gemini_function_call({"type": "function_call", "name": "click", "arguments": "{bad json"}, W, H))


class TestGeminiFunctionResponse(unittest.TestCase):
    def test_default_response_has_no_safety_acknowledgement(self):
        resp = build_gemini_function_response("click", {"status": "ok"})
        self.assertEqual(resp["type"], "function_result")
        self.assertEqual(resp["name"], "click")
        self.assertNotIn("call_id", resp)
        self.assertEqual(len(resp["result"]), 1)
        self.assertEqual(resp["result"][0]["type"], "text")
        payload = json.loads(resp["result"][0]["text"])
        self.assertEqual(payload, {"status": "ok"})
        self.assertNotIn("safety_acknowledgement", payload)

    def test_explicit_acknowledgement_true(self):
        resp = build_gemini_function_response("click", {"status": "ok"}, safety_acknowledgement=True)
        payload = json.loads(resp["result"][0]["text"])
        self.assertIs(payload["safety_acknowledgement"], True)

    def test_call_id_image_and_url(self):
        resp = build_gemini_function_response(
            "click", {"url": "https://override", "ok": True}, call_id="call_1",
            screenshot_png_base64=b"\x89PNG", url="https://current",
        )
        self.assertEqual(resp["call_id"], "call_1")
        payload = json.loads(resp["result"][0]["text"])
        self.assertEqual(payload["url"], "https://override")
        self.assertTrue(payload["ok"])
        self.assertEqual(len(resp["result"]), 2)
        img = resp["result"][1]
        self.assertEqual(img["type"], "image")
        self.assertEqual(img["mime_type"], "image/png")
        self.assertFalse(img["data"].startswith("data:"))

    def test_url_only_is_merged_first(self):
        resp = build_gemini_function_response("click", {"ok": True}, url="https://current")
        payload = json.loads(resp["result"][0]["text"])
        self.assertEqual(payload, {"url": "https://current", "ok": True})


class TestGeminiNorm1000CrossCheck(unittest.TestCase):
    def test_same_physical_point_via_gemini_999_and_norm1000_within_1_5px(self):
        worst = 0.0
        for g in range(0, 1000, 29):
            gem = parse_gemini_function_call(fc("click", {"x": g, "y": g}), W, H)
            n1000 = cs.screen_to_norm1000(gem.x, gem.y, W, H)
            px, py = cs.norm1000_to_screen(n1000[0], n1000[1], W, H)
            worst = max(worst, abs(gem.x - px), abs(gem.y - py))
        self.assertLessEqual(worst, 1.5)

    def test_round_trip_gemini_grid_to_norm1000_and_back(self):
        g = 750
        a = parse_gemini_function_call(fc("click", {"x": g, "y": g}), W, H)
        n = cs.screen_to_norm1000(a.x, a.y, W, H)
        b = cs.norm1000_to_screen(n[0], n[1], W, H)
        self.assertLessEqual(abs(a.x - b[0]), 1.5)
        self.assertLessEqual(abs(a.y - b[1]), 1.5)


if __name__ == "__main__":
    unittest.main()
