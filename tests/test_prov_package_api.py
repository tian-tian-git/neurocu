"""Tests for package-level exports and the ``normalize_model_action`` dispatcher."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import neurocu.providers as pkg
from neurocu.contracts import ActionType

W, H = 1920, 1080


class TestExports(unittest.TestCase):
    def test_all_names_exist(self):
        for name in pkg.__all__:
            self.assertTrue(hasattr(pkg, name), msg=name)

    def test_core_functions_exported(self):
        for name in (
            "parse_anthropic_tool_use", "build_tool_result", "parse_computer_call", "build_computer_call_output",
            "parse_gemini_function_call", "build_gemini_function_response", "parse_uitars_text", "parse_qwen_text",
            "normalize_model_action", "norm_range_to_screen",
        ):
            self.assertTrue(callable(getattr(pkg, name)), msg=name)


class TestNormalizeDispatch(unittest.TestCase):
    def test_anthropic_alias(self):
        block = {"type": "tool_use", "name": "double_click", "toolset_name": "computer", "input": {"coordinate": [10, 20]}}
        a = pkg.normalize_model_action("claude", block, W, H)
        self.assertEqual(a.action_type, ActionType.DOUBLE_CLICK)
        self.assertEqual((a.x, a.y), (10.0, 20.0))

    def test_openai_returns_first_action_with_critical_risk(self):
        item = {
            "type": "computer_call", "call_id": "c1",
            "actions": [{"type": "click", "button": "left", "x": 5, "y": 6}, {"type": "type", "text": "hi"}],
            "pending_safety_checks": [{"id": "sc1", "code": "irrelevant_domain", "message": "m"}],
        }
        a = pkg.normalize_model_action("openai", item, W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertEqual(a.risk, "critical")

    def test_gemini_dispatch(self):
        a = pkg.normalize_model_action("google", {"type": "function_call", "name": "click", "arguments": {"x": 999, "y": 999}}, W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertEqual((a.x, a.y), (1919.0, 1079.0))

    def test_uitars_dispatch(self):
        a = pkg.normalize_model_action("ui-tars", "Action: click(point='<point>197 525</point>')", W, H)
        self.assertEqual(a.action_type, ActionType.CLICK)
        self.assertEqual((a.x, a.y), (378.24, 567.0))

    def test_qwen_cua_vs_qwen3_vl_differ(self):
        payload = {"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 420]}}
        cua = pkg.normalize_model_action("qwen_cua", payload, W, H)
        vl = pkg.normalize_model_action("qwen3_vl", payload, W, H)
        self.assertAlmostEqual(cua.x, 500 * 1920 / 999, places=9)
        self.assertEqual(vl.x, 960.0)
        self.assertNotEqual(cua.x, vl.x)

    def test_qwen_generic_uses_model_family_kwarg(self):
        payload = json.dumps({"action": "click", "coordinate": [960, 540]})
        a = pkg.normalize_model_action("qwen", payload, W, H, model_family="qwen2_5_vl")
        self.assertEqual((a.x, a.y), (960.0, 540.0))

    def test_unknown_vendor_raises(self):
        with self.assertRaises(ValueError):
            pkg.normalize_model_action("acme_robotics", {}, W, H)

    def test_non_string_payload_for_text_vendor_returns_none(self):
        self.assertIsNone(pkg.normalize_model_action("uitars", {"not": "text"}, W, H))

    def test_invalid_payload_returns_none(self):
        self.assertIsNone(pkg.normalize_model_action("anthropic", {"type": "tool_use"}, W, H))
        self.assertIsNone(pkg.normalize_model_action("gemini", {"steps": []}, W, H))


class TestVendorCoordSpaceTable(unittest.TestCase):
    def test_mapping_matches_specs(self):
        self.assertEqual(pkg.VENDOR_COORD_SPACES, {
            "anthropic": "pixels",
            "openai": "pixels",
            "gemini": "norm999",
            "uitars": "norm1000",
            "qwen3_vl": "norm1000",
            "qwen_cua": "norm999",
            "qwen2_5_vl": "pixels",
        })

    def test_qwen_families_mapping(self):
        self.assertEqual(pkg.QWEN_FAMILIES["qwen3_vl"], "norm1000")
        self.assertEqual(pkg.QWEN_FAMILIES["qwen_cua"], "norm999")
        self.assertEqual(pkg.QWEN_FAMILIES["qwen2_5_vl"], "pixels")

    @unittest.skipUnless(Path(__file__).resolve().parent.joinpath("fixtures", "providers_specs.json").exists(), "round-1 specs.json not present on this machine")
    def test_mapping_consistent_with_verified_specs_json(self):
        specs = {e["id"]: e for e in json.loads(Path(__file__).resolve().parent.joinpath("fixtures", "providers_specs.json").read_text(encoding="utf-8"))}
        expectations = {
            "anthropic_computer_toolset_20260801": ("anthropic", "pixels"),
            "openai_responses_computer_tool": ("openai", "pixels"),
            "google_gemini_computer_use_interactions": ("gemini", "norm999"),
            "bytedance_ui_tars_1_5_7b": ("uitars", "norm1000"),
            "alibaba_qwen3_vl_series": ("qwen3_vl", "norm1000"),
            "qwen_cua_xlangai": ("qwen_cua", "norm999"),
        }
        for spec_id, (vendor, space) in expectations.items():
            self.assertIn(spec_id, specs)
            self.assertEqual(pkg.VENDOR_COORD_SPACES[vendor], space)
            text = specs[spec_id]["coordinate_space"].lower()
            if space == "pixels":
                self.assertIn("pixel", text, msg=spec_id)
            elif space == "norm999":
                self.assertTrue("999" in text, msg=spec_id)
            else:
                self.assertTrue("1000" in text or "relative" in text, msg=spec_id)


if __name__ == "__main__":
    unittest.main()
