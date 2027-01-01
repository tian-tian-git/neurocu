"""Tests for the Anthropic adapter (toolset 20260801 + legacy computer tool)."""
from __future__ import annotations

import base64
import unittest

from neurocu.contracts import ActionType
from neurocu.providers.anthropic_adapter import (
    check_screenshot_limits,
    image_visual_tokens,
    parse_anthropic_blocks,
    parse_anthropic_tool_use,
    build_tool_result,
)

W, H = 1920, 1080


def toolset(name: str, inp: dict, **extra) -> dict:
    block = {"type": "tool_use", "id": "toolu_01", "name": name, "toolset_name": "computer", "input": inp}
    block.update(extra)
    return block


def legacy(action: str, inp: dict) -> dict:
    payload = {"action": action}
    payload.update(inp)
    return {"type": "tool_use", "id": "toolu_02", "name": "computer", "input": payload}


class TestAnthropicPointerActions(unittest.TestCase):
    def test_toolset_left_click_pixel_space(self):
        a = parse_anthropic_tool_use(toolset("left_click", {"coordinate": [512, 384]}), W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertEqual((a.x, a.y), (512.0, 384.0))
        self.assertEqual(a.target.by, "point")
        self.assertEqual(a.target.value, [512.0, 384.0])
        self.assertEqual(a.meta["toolset_name"], "computer")
        self.assertEqual(a.risk, "normal")

    def test_legacy_computer_tool_input_action(self):
        a = parse_anthropic_tool_use(legacy("left_click", {"coordinate": [100, 200]}), W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertEqual((a.x, a.y), (100.0, 200.0))
        self.assertNotIn("toolset_name", a.meta)

    def test_right_click(self):
        a = parse_anthropic_tool_use(toolset("right_click", {"coordinate": [10, 20]}), W, H)
        self.assertEqual(a.action_type, ActionType.RIGHT_CLICK)

    def test_double_click(self):
        a = parse_anthropic_tool_use(toolset("double_click", {"coordinate": [10, 20]}), W, H)
        self.assertEqual(a.action_type, ActionType.DOUBLE_CLICK)

    def test_middle_click_keeps_button_in_meta(self):
        a = parse_anthropic_tool_use(toolset("middle_click", {"coordinate": [10, 20]}), W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertEqual(a.meta["button"], "middle")

    def test_triple_click_keeps_click_count(self):
        a = parse_anthropic_tool_use(toolset("triple_click", {"coordinate": [10, 20]}), W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertEqual(a.meta["clicks"], 3)

    def test_mouse_move(self):
        a = parse_anthropic_tool_use(toolset("mouse_move", {"coordinate": [10, 20]}), W, H)
        self.assertEqual(a.action_type, ActionType.MOVE)

    def test_left_click_drag_start_and_end(self):
        a = parse_anthropic_tool_use(
            toolset("left_click_drag", {"start_coordinate": [10, 20], "coordinate": [110, 220]}), W, H
        )
        self.assertEqual(a.action_type, ActionType.DRAG)
        self.assertEqual((a.x, a.y, a.to_x, a.to_y), (10.0, 20.0, 110.0, 220.0))

    def test_left_mouse_down_and_up_are_low_level_half_actions(self):
        down = parse_anthropic_tool_use(toolset("left_mouse_down", {"coordinate": [5, 6]}), W, H)
        # A07 安全纠错：低层 up 也要求显式坐标（原来 up 传空 {} 正是 A07 漏洞路径）；无坐标输入现在必须被拒
        up = parse_anthropic_tool_use(toolset("left_mouse_up", {"coordinate": [5, 6]}), W, H)
        self.assertEqual(down.meta["phase"], "down")
        self.assertTrue(down.meta["low_level"])
        self.assertEqual(up.meta["phase"], "up")
        self.assertEqual(up.action_type, ActionType.CLICK)
        self.assertIsNone(parse_anthropic_tool_use(toolset("left_mouse_up", {}), W, H))

    def test_coordinate_as_dict_accepted(self):
        a = parse_anthropic_tool_use(toolset("left_click", {"coordinate": {"x": 5, "y": 6}}), W, H)
        self.assertEqual((a.x, a.y), (5.0, 6.0))

    def test_coordinates_clamped_to_screen(self):
        a = parse_anthropic_tool_use(toolset("left_click", {"coordinate": [5000, -10]}), W, H)
        self.assertEqual((a.x, a.y), (1919.0, 0.0))


class TestAnthropicKeyboardAndScroll(unittest.TestCase):
    def test_type(self):
        a = parse_anthropic_tool_use(toolset("type", {"text": "hello world"}), W, H)
        self.assertEqual(a.action_type, ActionType.TYPE_TEXT)
        self.assertEqual(a.text, "hello world")
        self.assertIsNone(a.x)

    def test_key_combo_and_repeat(self):
        a = parse_anthropic_tool_use(toolset("key", {"text": "ctrl+s", "repeat": 2}), W, H)
        self.assertEqual(a.action_type, ActionType.PRESS_KEY)
        self.assertEqual(a.text, "ctrl+s")
        self.assertEqual(a.meta["repeat"], 2)

    def test_hold_key_duration(self):
        a = parse_anthropic_tool_use(toolset("hold_key", {"text": "shift", "duration": 1.5}), W, H)
        self.assertEqual(a.action_type, ActionType.PRESS_KEY)
        self.assertEqual(a.text, "shift")
        self.assertEqual(a.duration_ms, 1500)
        self.assertTrue(a.meta["hold"])

    def test_scroll_directions_and_signs(self):
        down = parse_anthropic_tool_use(toolset("scroll", {"scroll_direction": "down", "scroll_amount": 4, "coordinate": [30, 40]}), W, H)
        self.assertEqual(down.action_type, ActionType.SCROLL)
        self.assertEqual((down.scroll_y, down.scroll_x), (4, 0))
        self.assertEqual((down.x, down.y), (30.0, 40.0))
        up = parse_anthropic_tool_use(toolset("scroll", {"scroll_direction": "up", "scroll_amount": 2}), W, H)
        self.assertEqual(up.scroll_y, -2)
        right = parse_anthropic_tool_use(toolset("scroll", {"scroll_direction": "right", "scroll_amount": 2}), W, H)
        self.assertEqual(right.scroll_x, 2)
        left = parse_anthropic_tool_use(toolset("scroll", {"scroll_direction": "left", "scroll_amount": 1}), W, H)
        self.assertEqual(left.scroll_x, -1)

    def test_scroll_missing_amount_uses_documented_default(self):
        a = parse_anthropic_tool_use(toolset("scroll", {"scroll_direction": "down"}), W, H)
        self.assertEqual(a.scroll_y, 3)
        self.assertTrue(a.meta["amount_defaulted"])

    def test_scroll_bad_direction_returns_none(self):
        self.assertIsNone(parse_anthropic_tool_use(toolset("scroll", {"scroll_direction": "sideways", "scroll_amount": 2}), W, H))

    def test_wait_duration_seconds_to_ms(self):
        a = parse_anthropic_tool_use(toolset("wait", {"duration": 2}), W, H)
        self.assertEqual(a.action_type, ActionType.WAIT)
        self.assertEqual(a.duration_ms, 2000)
        self.assertEqual(a.timeout_ms, 5000)


class TestAnthropicVisualOnlyActions(unittest.TestCase):
    def test_screenshot_maps_to_foveate_not_click(self):
        a = parse_anthropic_tool_use(toolset("screenshot", {}), W, H)
        self.assertEqual(a.action_type, ActionType.FOVEATE)
        self.assertEqual(a.meta["purpose"], "screenshot")
        self.assertFalse(a.meta["os_side_effect"])
        self.assertIsNone(a.target)
        self.assertIsNone(a.x)

    def test_cursor_position_maps_to_foveate(self):
        a = parse_anthropic_tool_use(toolset("cursor_position", {}), W, H)
        self.assertEqual(a.action_type, ActionType.FOVEATE)
        self.assertEqual(a.meta["purpose"], "cursor_position")

    def test_zoom_maps_to_foveate_with_bbox(self):
        a = parse_anthropic_tool_use(toolset("zoom", {"region": [100, 100, 300, 200]}), W, H)
        self.assertEqual(a.action_type, ActionType.FOVEATE)
        self.assertEqual(a.meta["purpose"], "zoom")
        self.assertEqual(a.target.by, "bbox")
        self.assertEqual(a.target.value, [100, 100, 200, 100])
        self.assertEqual((a.x, a.y), (200.0, 150.0))

    def test_zoom_region_clamped(self):
        a = parse_anthropic_tool_use(toolset("zoom", {"region": [-50, -50, 5000, 5000]}), W, H)
        self.assertEqual(a.meta["region"], [0.0, 0.0, 1919.0, 1079.0])

    def test_zoom_bad_region_returns_none(self):
        self.assertIsNone(parse_anthropic_tool_use(toolset("zoom", {"region": [1, 2, 3]}), W, H))


class TestAnthropicTargetRefExtension(unittest.TestCase):
    def test_ref_dict_wins_over_pixel_point(self):
        a = parse_anthropic_tool_use(
            toolset("left_click", {"coordinate": [10, 20], "ref": {"by": "automation_id", "value": "btnSave"}}), W, H
        )
        self.assertEqual(a.target.by, "automation_id")
        self.assertEqual(a.target.value, "btnSave")
        self.assertEqual((a.x, a.y), (10.0, 20.0))

    def test_index_extension_becomes_by_index(self):
        a = parse_anthropic_tool_use(toolset("left_click", {"index": 7}), W, H)
        self.assertEqual(a.target.by, "index")
        self.assertEqual(a.target.value, 7)
        self.assertIsNone(a.x)

    def test_text_ref_string_becomes_by_text(self):
        a = parse_anthropic_tool_use(toolset("left_click", {"ref": "Save"}), W, H)
        self.assertEqual(a.target.by, "text")
        self.assertEqual(a.target.value, "Save")

    def test_invalid_ref_falls_back_to_point(self):
        a = parse_anthropic_tool_use(
            toolset("left_click", {"coordinate": [11, 22], "ref": {"by": "nonsense", "value": 1}}), W, H
        )
        self.assertEqual(a.target.by, "point")
        self.assertEqual(a.target.value, [11.0, 22.0])


class TestAnthropicMalformed(unittest.TestCase):
    def test_none_and_non_dict(self):
        self.assertIsNone(parse_anthropic_tool_use(None, W, H))
        self.assertIsNone(parse_anthropic_tool_use("nope", W, H))
        self.assertIsNone(parse_anthropic_tool_use([], W, H))

    def test_missing_or_wrong_input(self):
        self.assertIsNone(parse_anthropic_tool_use({"type": "tool_use", "name": "left_click"}, W, H))
        self.assertIsNone(parse_anthropic_tool_use({"type": "tool_use", "name": "left_click", "input": "x"}, W, H))

    def test_non_tool_use_type_rejected(self):
        self.assertIsNone(parse_anthropic_tool_use({"type": "text", "text": "hi"}, W, H))

    def test_unknown_action_returns_none(self):
        self.assertIsNone(parse_anthropic_tool_use(toolset("teleport", {"coordinate": [1, 2]}), W, H))

    def test_click_without_coordinate_returns_none(self):
        self.assertIsNone(parse_anthropic_tool_use(toolset("left_click", {}), W, H))
        self.assertIsNone(parse_anthropic_tool_use(toolset("left_click", {"coordinate": [1]}), W, H))

    def test_type_without_text_returns_none(self):
        self.assertIsNone(parse_anthropic_tool_use(toolset("type", {}), W, H))

    def test_parse_blocks_skips_bad_items(self):
        blocks = [
            {"type": "text", "text": "thinking"},
            toolset("left_click", {"coordinate": [1, 2]}),
            toolset("bogus", {}),
            legacy("double_click", {"coordinate": [3, 4]}),
        ]
        acts = parse_anthropic_blocks(blocks, W, H)
        self.assertEqual([a.action_type for a in acts], [ActionType.CLICK, ActionType.DOUBLE_CLICK])
        self.assertEqual(parse_anthropic_blocks("not a list", W, H), [])


class TestAnthropicToolResult(unittest.TestCase):
    def test_with_png_bytes_image_first_raw_base64(self):
        png = b"\x89PNG\r\n\x1a\nfake"
        msg = build_tool_result("toolu_01", "Clicked Save", screenshot_png=png)
        self.assertEqual(msg["role"], "user")
        block = msg["content"][0]
        self.assertEqual(block["type"], "tool_result")
        self.assertEqual(block["tool_use_id"], "toolu_01")
        self.assertFalse(block["is_error"])
        parts = block["content"]
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0]["type"], "image")
        self.assertEqual(parts[0]["source"]["type"], "base64")
        self.assertEqual(parts[0]["source"]["media_type"], "image/png")
        self.assertEqual(parts[0]["source"]["data"], base64.b64encode(png).decode("ascii"))
        self.assertFalse(parts[0]["source"]["data"].startswith("data:"))
        self.assertEqual(parts[1], {"type": "text", "text": "Clicked Save"})

    def test_without_screenshot_only_text(self):
        msg = build_tool_result("toolu_02", "ok")
        parts = msg["content"][0]["content"]
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0]["type"], "text")

    def test_data_url_prefix_is_stripped(self):
        msg = build_tool_result("toolu_03", "ok", screenshot_png="data:image/png;base64,QUJD")
        self.assertEqual(msg["content"][0]["content"][0]["source"]["data"], "QUJD")

    def test_is_error_flag(self):
        msg = build_tool_result("toolu_04", "failed", is_error=True)
        self.assertTrue(msg["content"][0]["is_error"])


class TestAnthropicImageLimits(unittest.TestCase):
    def test_visual_tokens_patch_math(self):
        self.assertEqual(image_visual_tokens(1920, 1080), 69 * 39)
        with self.assertRaises(ValueError):
            image_visual_tokens(0, 10)

    def test_new_model_limits(self):
        ok = check_screenshot_limits(1920, 1080, newer_model=True)
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["visual_tokens"], 2691)
        big = check_screenshot_limits(3840, 2160, newer_model=True)
        self.assertFalse(big["ok"])
        self.assertEqual(big["visual_tokens"], 138 * 78)
        self.assertTrue(big["reason"])

    def test_older_model_limits(self):
        self.assertFalse(check_screenshot_limits(1920, 1080, newer_model=False)["ok"])
        self.assertTrue(check_screenshot_limits(1024, 768, newer_model=False)["ok"])


if __name__ == "__main__":
    unittest.main()
