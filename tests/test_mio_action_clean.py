"""MotorAction 白名单、别名归一、风险强制升级与坐标清洗测试（全离线）。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


from neurocu.model_io import ActionType, MotorAction, TargetRef, parse_stream_actions, sanitize_action


def sse_delta(content: str) -> str:
    return "data: " + json.dumps({"choices": [{"delta": {"content": content}}]}, ensure_ascii=False) + "\n\n"


class TestSanitizeActionBasics(unittest.TestCase):
    def test_valid_click_by_index(self):
        action, reason = sanitize_action({"action": "click", "target": {"by": "index", "value": 5}})
        self.assertEqual(reason, "ok")
        self.assertIsInstance(action, MotorAction)
        self.assertEqual(action.action_type, ActionType.CLICK)
        self.assertEqual(action.target, TargetRef.by_index(5))
        self.assertEqual(action.risk, "normal")

    def test_action_and_type_aliases(self):
        for key in ("action_type", "action", "type"):
            action, _ = sanitize_action({key: "DOUBLE_CLICK"})
            self.assertEqual(action.action_type, ActionType.DOUBLE_CLICK)

    def test_unknown_action_rejected(self):
        action, reason = sanitize_action({"action": "exec_python"})
        self.assertIsNone(action)
        self.assertEqual(reason, "unknown_action_type")

    def test_non_dict_rejected(self):
        for raw in (None, [], "click", 42, True):
            action, reason = sanitize_action(raw)
            self.assertIsNone(action)
            self.assertEqual(reason, "not_a_dict")

    def test_keys_alias_for_press_key(self):
        action, _ = sanitize_action({"action": "press_key", "keys": "ctrl+s"})
        self.assertEqual(action.text, "ctrl+s")
        self.assertEqual(action.action_type, ActionType.PRESS_KEY)

    def test_dy_alias_rejected_for_sign_safety(self):
        action, reason = sanitize_action({"action": "scroll", "dy": -120})
        self.assertIsNone(action)
        self.assertEqual(reason, "dy_alias_rejected_use_scroll_y")

    def test_scroll_y_and_scrollY_positive_down(self):
        action, _ = sanitize_action({"action": "scroll", "scroll_y": 240})
        self.assertEqual(action.scroll_y, 240)
        action2, _ = sanitize_action({"action": "scroll", "scrollY": -80})
        self.assertEqual(action2.scroll_y, -80)

    def test_risk_strip_lower(self):
        action, _ = sanitize_action({"action": "click", "risk": "  CRITICAL  "})
        self.assertEqual(action.risk, "critical")
        action2, _ = sanitize_action({"action": "click", "risk": "Caution"})
        self.assertEqual(action2.risk, "caution")


class TestEmptyTextAndTargetProtection(unittest.TestCase):
    def test_empty_type_text_rejected(self):
        for txt in ("", "   ", "\n\t"):
            action, reason = sanitize_action({"action": "type_text", "text": txt})
            self.assertIsNone(action)
            self.assertEqual(reason, "empty_text_rejected")

    def test_empty_press_key_rejected(self):
        action, reason = sanitize_action({"action": "press_key", "keys": "   "})
        self.assertIsNone(action)
        self.assertEqual(reason, "empty_key_rejected")

    def test_empty_target_text_value_rejected(self):
        for val in ("", "  ", "\t"):
            action, reason = sanitize_action(
                {"action": "click", "target": {"by": "text", "value": val}}
            )
            self.assertIsNone(action)
            self.assertEqual(reason, "empty_target_text_rejected")

    def test_empty_target_name_and_automation_id_rejected(self):
        for by in ("name", "automation_id"):
            action, reason = sanitize_action({"action": "click", "target": {"by": by, "value": " "}})
            self.assertIsNone(action)
            self.assertEqual(reason, f"empty_target_{by}_rejected")


class TestTargetRefWhitelist(unittest.TestCase):
    def test_target_by_whitelist_rejects_code_injection(self):
        for by in ("__class__", "eval", "exec", "python_code", "javascript", "getattr"):
            action, reason = sanitize_action(
                {"action": "click", "target": {"by": by, "value": "os.system('calc')"}}
            )
            self.assertIsNone(action)
            self.assertEqual(reason, "target_by_not_allowed")

    def test_target_by_index_rejects_injection_string(self):
        for val in ("__import__('os').system('calc')", "3;click(640,360)", "3.5", True, -1):
            action, reason = sanitize_action({"action": "click", "target": {"by": "index", "value": val}})
            self.assertIsNone(action)
            self.assertEqual(reason, "invalid_target_index")

    def test_target_by_index_accepts_digit_string(self):
        action, _ = sanitize_action({"action": "click", "target": {"by": "index", "value": "12"}})
        self.assertEqual(action.target.value, 12)

    def test_target_by_name_and_context_hint(self):
        action, _ = sanitize_action(
            {"action": "click", "target": {"by": "name", "value": "保存", "context_hint": "工具栏"}}
        )
        self.assertEqual(action.target.by, "name")
        self.assertEqual(action.target.value, "保存")
        self.assertEqual(action.target.context_hint, "工具栏")

    def test_bbox_and_runtime_id_targets(self):
        action, _ = sanitize_action({"action": "click", "target": {"by": "bbox", "value": [10, 20, 100, 40]}})
        self.assertEqual(action.target.value, [10, 20, 100, 40])
        action2, _ = sanitize_action({"action": "click", "target": {"by": "runtime_id", "value": [1, 2, 3]}})
        self.assertEqual(action2.target.value, [1, 2, 3])
        action3, reason = sanitize_action(
            {"action": "click", "target": {"by": "runtime_id", "value": ["__import__"]}}
        )
        self.assertIsNone(action3)
        self.assertEqual(reason, "invalid_target_runtime_id")


class TestRiskEscalation(unittest.TestCase):
    def test_delete_keys_force_critical(self):
        for key in ("delete", "DELETE", "shift+delete", "alt+f4"):
            action, _ = sanitize_action(
                {"action": "press_key", "text": key, "risk": "normal"}
            )
            self.assertEqual(action.risk, "critical", msg=key)

    def test_type_text_sensitive_keywords_force_critical(self):
        for kw in ("转账", "支付", "密码", "身份证"):
            action, _ = sanitize_action(
                {"action": "type_text", "text": f"请输入{kw}信息", "risk": "normal"}
            )
            self.assertEqual(action.risk, "critical", msg=kw)

    def test_sensitive_target_name_force_critical(self):
        action, _ = sanitize_action(
            {"action": "click", "target": {"by": "name", "value": "确认转账"}, "risk": "NORMAL"}
        )
        self.assertEqual(action.risk, "critical")

    def test_benign_action_stays_normal(self):
        action, _ = sanitize_action({"action": "click", "target": {"by": "index", "value": 1}, "risk": "normal"})
        self.assertEqual(action.risk, "normal")


class TestCoordinateSanitization(unittest.TestCase):
    def test_xy_auto_becomes_low_confidence_point_target(self):
        action, _ = sanitize_action({"action": "click", "x": 640.0, "y": 360.0})
        self.assertEqual(action.target.by, "point")
        self.assertEqual(action.point_hint(), (640.0, 360.0))
        self.assertTrue(action.meta["low_confidence_coord"])

    def test_negative_coords_clamped_to_zero(self):
        action, _ = sanitize_action({"action": "click", "x": -50, "y": -10})
        self.assertEqual(action.point_hint(), (0.0, 0.0))
        self.assertTrue(action.meta["coord_clamped"])

    def test_extreme_hallucinated_coords_rejected(self):
        for x, y in ((40000, 1600), (640, -30000), (float("nan"), 100)):
            action, reason = sanitize_action({"action": "click", "x": x, "y": y})
            self.assertIsNone(action)
            self.assertIn("coord", reason)

    def test_screen_bounds_overflow_rejected_or_clamped(self):
        action, reason = sanitize_action({"action": "click", "x": 2500, "y": 500}, screen_w=1920, screen_h=1080)
        self.assertIsNone(action)
        self.assertIn("coord", reason)
        clamped, _ = sanitize_action({"action": "click", "x": 2000, "y": 500}, screen_w=1920, screen_h=1080)
        self.assertEqual(clamped.point_hint(), (1920.0, 500.0))
        self.assertTrue(clamped.meta["coord_clamped"])

    def test_norm1000_marking_and_clamp(self):
        action, _ = sanitize_action({
            "action": "foveate",
            "point_norm": [500, 600],
            "meta": {"coord_space": "norm1000"},
        })
        self.assertEqual(action.meta["coord_space"], "norm1000")
        self.assertEqual(action.target.value, [500.0, 600.0])
        self.assertTrue(action.meta["low_confidence_coord"])
        clamped, _ = sanitize_action({"action": "foveate", "point_norm": [1200, -20]})
        self.assertEqual(clamped.target.value, [1000.0, 0.0])
        self.assertEqual(clamped.meta["coord_space"], "norm1000")
        self.assertTrue(clamped.meta["coord_clamped"])

    def test_drag_end_coords_cleaned(self):
        action, _ = sanitize_action({"action": "drag", "x": 100, "y": 100, "to_x": -5, "to_y": 1200},
                                    screen_w=1920, screen_h=1080)
        self.assertEqual((action.to_x, action.to_y), (0.0, 1080.0))
        self.assertTrue(action.meta["coord_clamped"])
        bad, reason = sanitize_action({"action": "drag", "x": 1, "y": 1, "to_x": 1, "to_y": 99999})
        self.assertIsNone(bad)
        self.assertEqual(reason, "invalid_drag_target")


class TestParseStreamActions(unittest.TestCase):
    def test_parse_stream_actions_skips_invalid_objects(self):
        stream = [
            sse_delta('{"action":"click","target":{"by":"index","value":2}}'),
            sse_delta('{"action":"exec_python"}'),
            sse_delta('{"action":"type_text","text":"   "}'),
            sse_delta('{"action":"wait"}'),
            "data: [DONE]\n\n",
        ]
        actions = list(parse_stream_actions(stream, screen_w=1920, screen_h=1080))
        self.assertEqual([a.action_type for a in actions], [ActionType.CLICK, ActionType.WAIT])
        self.assertEqual(actions[0].target, TargetRef.by_index(2))


if __name__ == "__main__":
    unittest.main()
