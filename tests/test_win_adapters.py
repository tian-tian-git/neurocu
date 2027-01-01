# -*- coding: utf-8 -*-
"""win_adapters 全量单元测试（纯内存模拟元素，绝不启动 GUI / 动真实键鼠）。

运行契约：cwd=作业目录，PYTHONPATH 含主树 src 与本目录（命令行环境变量传入，
不写进源码）；-B + PYTHONDONTWRITEBYTECODE=1 保证零 __pycache__。
主树兼容测试只读 import neurocu 真实类（contracts / working_memory /
cognition.resolver），证明本包在 NeuroCU 环境正常运行。
"""
from __future__ import annotations

import dataclasses
import json

import pytest

from neurocu.win_adapters import (
    ADAPTERS,
    ALLOWED_KINDS,
    ALLOWED_RISK_LEVELS,
    BaseAdapter,
    CalculatorAdapter,
    ExplorerAdapter,
    NotepadAdapter,
    PlanBundle,
    PlanStep,
    WindowElementView,
    build_app_plan,
    get_adapter,
    is_destructive_request,
    resolve_role_point,
    safe_eval_arithmetic,
)
from neurocu.win_adapters.base import _extract_bbox
from neurocu.win_adapters.calculator import ArithmeticError_
from neurocu.win_adapters.explorer import ADDRESS_BAR_RULES, FORBIDDEN_PROTOCOL_PREFIXES
from neurocu.win_adapters.notepad import EDIT_BODY_RULES, EDIT_FILENAME_RULES

# 主树真实类（只读 import；PYTHONPATH 由命令行提供）
from neurocu.contracts import ActionType, BBox, MotorAction, TargetRef, UIElement
from neurocu.working_memory import sanitize_meta
from neurocu.cognition.resolver import resolve_target_in_elements


def _el(name="编辑", ct="Edit", aid="", bbox=(100.0, 200.0, 900.0, 800.0), enabled=True):
    return WindowElementView(name=name, control_type=ct, automation_id=aid,
                             bbox=bbox, enabled=enabled)


def _body_elements():
    return [
        {"name": "窗口", "control_type": "Window", "automation_id": "",
         "bbox": (0, 0, 1200, 900), "enabled": True},
        _el(name="文本编辑器", ct="Edit", aid="15", bbox=(100, 200, 900, 800)),
    ]


# =====================================================================
# resolve_role_point：优先级 / 最小面积 / disabled / 零面积 / 未命中
# =====================================================================
class TestResolveRolePoint:
    def test_priority_first_rule_wins(self):
        # 规则1 aid=15 命中大框；规则2 name 命中小叶子 → 优先级取规则1
        big = _el(name="编辑", aid="15", bbox=(0, 0, 1000, 1000))
        small = _el(name="编辑叶子", aid="", bbox=(10, 10, 20, 20))
        pt, reason = resolve_role_point([small, big], EDIT_BODY_RULES, "edit.body")
        assert pt == (500.0, 500.0)
        assert reason.startswith("matched:edit.body:rule#1")

    def test_min_area_leaf_preferred(self):
        big = _el(name="编辑", aid="", bbox=(0, 0, 1000, 1000))
        leaf = _el(name="Edit 正文", aid="", bbox=(40, 60, 140, 160))
        pt, reason = resolve_role_point([big, leaf], EDIT_BODY_RULES, "edit.body")
        assert pt == (90.0, 110.0)
        assert "rule#2" in reason

    def test_area_tie_takes_input_order(self):
        a = _el(name="编辑A", bbox=(0, 0, 10, 10))
        b = _el(name="编辑B", bbox=(100, 100, 110, 110))
        pt1, _ = resolve_role_point([a, b], EDIT_BODY_RULES, "edit.body")
        pt2, _ = resolve_role_point([b, a], EDIT_BODY_RULES, "edit.body")
        assert pt1 == (5.0, 5.0)
        assert pt2 == (105.0, 105.0)

    def test_disabled_skipped(self):
        dead = _el(name="编辑", aid="15", enabled=False)
        pt, reason = resolve_role_point([dead], EDIT_BODY_RULES, "edit.body")
        assert pt is None
        assert reason == "unresolved:edit.body"

    def test_zero_and_negative_area_skipped(self):
        zero_w = _el(name="编辑", bbox=(10, 10, 10, 50))
        zero_h = _el(name="编辑", bbox=(10, 10, 50, 10))
        negative = _el(name="编辑", bbox=(50, 50, 10, 10))
        pt, reason = resolve_role_point([zero_w, zero_h, negative], EDIT_BODY_RULES, "edit.body")
        assert pt is None and reason == "unresolved:edit.body"

    def test_not_found_returns_none(self):
        pt, reason = resolve_role_point([], EDIT_BODY_RULES, "edit.body")
        assert pt is None and reason == "unresolved:edit.body"
        pt2, reason2 = resolve_role_point(None, EDIT_BODY_RULES, "edit.body")
        assert pt2 is None and reason2 == "unresolved:edit.body"

    def test_name_case_insensitive_and_whitespace_stripped(self):
        e = _el(name="  TEXT area  ", ct="Document", bbox=(0, 0, 20, 40))
        pt, _ = resolve_role_point([e], EDIT_BODY_RULES, "edit.body")
        assert pt == (10.0, 20.0)

    def test_all_nonempty_conditions_must_hold(self):
        rule = [{"name_contains": ["编辑"], "control_type_in": ["Button"]}]
        e = _el(name="编辑", ct="Edit")  # name 命中但 ct 不符
        pt, reason = resolve_role_point([e], rule, "x")
        assert pt is None and reason == "unresolved:x"

    def test_empty_rule_matches_nothing(self):
        pt, reason = resolve_role_point([_el()], [{}], "x")
        assert pt is None and reason == "unresolved:x"

    def test_automation_id_exact_not_substring(self):
        e = _el(name="", aid="115", ct="Edit")  # "115" != "15"
        pt, _ = resolve_role_point([e], [{"automation_id_in": ["15"]}], "x")
        assert pt is None

    def test_dict_dataclass_and_main_tree_equivalent(self):
        d = {"name": "编辑", "control_type": "Edit", "automation_id": "15",
             "bbox": (10, 20, 110, 60), "enabled": True}
        dc = _el(name="编辑", ct="Edit", aid="15", bbox=(10, 20, 110, 60))
        main = UIElement(index=1, name="编辑", control_type="Edit",
                         bbox=BBox(10, 20, 100, 40), automation_id="15")
        for els in ([d], [dc], [main]):
            pt, reason = resolve_role_point(els, EDIT_BODY_RULES, "edit.body")
            assert pt == (60.0, 40.0), reason

    def test_main_tree_offscreen_skipped(self):
        off = UIElement(index=1, name="编辑", control_type="Edit",
                        bbox=BBox(10, 20, 100, 40), automation_id="15", is_offscreen=True)
        pt, reason = resolve_role_point([off], EDIT_BODY_RULES, "edit.body")
        assert pt is None

    def test_bbox_dict_xywh_supported(self):
        e = {"name": "编辑", "control_type": "Edit", "automation_id": "15",
             "bbox": {"x": 10, "y": 20, "w": 100, "h": 40}, "enabled": True}
        pt, _ = resolve_role_point([e], EDIT_BODY_RULES, "edit.body")
        assert pt == (60.0, 40.0)

    def test_extract_bbox_bad_shapes(self):
        assert _extract_bbox({"bbox": (1, 2, 3)}) is None
        assert _extract_bbox({"bbox": "junk"}) is None
        assert _extract_bbox({}) is None


# =====================================================================
# PlanStep / PlanBundle 结构与序列化
# =====================================================================
class TestPlanStep:
    def test_illegal_kind_raises(self):
        with pytest.raises(ValueError):
            PlanStep(seq=1, kind="launch_exe")

    def test_illegal_risk_level_raises(self):
        with pytest.raises(ValueError):
            PlanStep(seq=1, kind="wait_ms", text="100", risk_level="critical")

    def test_bad_seq_raises(self):
        for bad in (0, -1, True, 1.5, "1"):
            with pytest.raises(ValueError):
                PlanStep(seq=bad, kind="wait_ms", text="100")

    def test_wait_ms_requires_digit_text(self):
        with pytest.raises(ValueError):
            PlanStep(seq=1, kind="wait_ms", text="300ms")
        with pytest.raises(ValueError):
            PlanStep(seq=1, kind="wait_ms", text="-5")

    def test_click_point_requires_point(self):
        with pytest.raises(ValueError):
            PlanStep(seq=1, kind="click_point")

    def test_hotkey_and_press_key_require_keys(self):
        with pytest.raises(ValueError):
            PlanStep(seq=1, kind="hotkey")
        with pytest.raises(ValueError):
            PlanStep(seq=1, kind="press_key")

    def test_non_finite_point_rejected(self):
        with pytest.raises(ValueError):
            PlanStep(seq=1, kind="click_point", point=(float("nan"), 0.0))

    def test_all_allowed_kinds_constructible(self):
        specs = {
            "hotkey": {"keys": ("ctrl", "n")},
            "click_point": {"point": (1.0, 2.0)},
            "type_text": {"text": "你好"},
            "press_key": {"keys": ("enter",)},
            "wait_ms": {"text": "300"},
            "verify_text": {"expect_hint": "ok"},
        }
        assert set(specs) == set(ALLOWED_KINDS)
        for kind, kw in specs.items():
            s = PlanStep(seq=1, kind=kind, **kw)
            assert s.kind == kind

    def test_to_dict_json_serializable_tuples_to_lists(self):
        s = PlanStep(seq=1, kind="click_point", point=(1.5, 2.5), keys=("ctrl",))
        d = s.to_dict()
        assert d["point"] == [1.5, 2.5] and isinstance(d["point"], list)
        assert d["keys"] == ["ctrl"] and isinstance(d["keys"], list)
        json.dumps(d, ensure_ascii=False)  # 不抛异常即纯 JSON 安全

    def test_frozen_immutable(self):
        s = PlanStep(seq=1, kind="wait_ms", text="100")
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.text = "200"  # type: ignore[misc]

    def test_all_risk_levels_allowed(self):
        assert ALLOWED_RISK_LEVELS == {"low", "medium", "high"}
        for r in ("low", "medium", "high"):
            assert PlanStep(seq=1, kind="wait_ms", text="1", risk_level=r).risk_level == r


class TestPlanBundle:
    def test_forbidden_with_steps_raises(self):
        with pytest.raises(ValueError):
            PlanBundle(app_key="notepad", intent="x", goal_summary="g",
                       steps=[PlanStep(seq=1, kind="wait_ms", text="1")],
                       forbidden_blocked=True)

    def test_to_json_deterministic_five_runs(self):
        outs = []
        for _ in range(5):
            b = build_app_plan("notepad", "type_body", {"text": "你好 NeuroCU"},
                               elements=_body_elements())
            outs.append(b.to_json())
        assert len(set(outs)) == 1
        assert json.loads(outs[0])["app_key"] == "notepad"

    def test_to_dict_keeps_original_text(self):
        b = build_app_plan("notepad", "type_body", {"text": "秘密正文"})
        d = b.to_dict()
        assert any(s["text"] == "秘密正文" for s in d["steps"])

    def test_redacted_text_only_length_placeholder(self):
        for t in ("password=SuperSecret123", "我的密码是hunter2", "普通文本 hello"):
            b = PlanBundle(app_key="notepad", intent="type_body", goal_summary="g",
                           steps=[PlanStep(seq=1, kind="type_text", text=t)])
            rd = b.redacted_dict()
            assert rd["steps"][0]["text"] == f"<text len={len(t)}>"
            dumped = json.dumps(rd, ensure_ascii=False)
            assert "SuperSecret123" not in dumped
            assert "hunter2" not in dumped
            assert "普通文本" not in dumped

    def test_redacted_empty_text_stays_empty(self):
        b = PlanBundle(app_key="notepad", intent="x", goal_summary="g",
                       steps=[PlanStep(seq=1, kind="verify_text", text="")])
        assert b.redacted_dict()["steps"][0]["text"] == ""

    def test_redacted_meta_sensitive_keys_removed(self):
        b = PlanBundle(app_key="calculator", intent="eval_arithmetic", goal_summary="g",
                       meta={"expected_result": 3, "password": "p", "token": "t",
                             "nested": {"api_key": "k", "ok": 1}, "口令": "x"})
        rd = b.redacted_dict()
        assert rd["meta"]["expected_result"] == 3
        assert "password" not in rd["meta"] and "token" not in rd["meta"]
        assert "口令" not in rd["meta"]
        assert rd["meta"]["nested"] == {"ok": 1}
        dumped_meta = json.dumps(rd["meta"], ensure_ascii=False)
        assert '"k"' not in dumped_meta and "api_key" not in dumped_meta

    def test_redacted_expect_hint_and_warnings_masked(self):
        b = PlanBundle(app_key="notepad", intent="x", goal_summary="目标含密码提示",
                       steps=[PlanStep(seq=1, kind="verify_text",
                                       expect_hint="正常行\npassword=abc")],
                       warnings=["令牌 token=xyz 泄露", "普通警告"])
        rd = b.redacted_dict()
        assert rd["steps"][0]["expect_hint"] == "正常行\n[已脱敏]"
        assert rd["warnings"] == ["[已脱敏]", "普通警告"]
        assert rd["goal_summary"] == "[已脱敏]"
        assert "abc" not in json.dumps(rd, ensure_ascii=False)
        assert "xyz" not in json.dumps(rd, ensure_ascii=False)

    def test_redacted_does_not_mutate_original(self):
        b = build_app_plan("notepad", "type_body", {"text": "原文"})
        _ = b.redacted_dict()
        assert any(s.text == "原文" for s in b.steps)# =====================================================================
# NotepadAdapter
# =====================================================================
class TestNotepad:
    def test_new_document_sequence(self):
        b = build_app_plan("notepad", "new_document")
        assert not b.forbidden_blocked
        kinds = [s.kind for s in b.steps]
        assert kinds == ["hotkey", "wait_ms", "verify_text"]
        assert b.steps[0].keys == ("ctrl", "n")
        assert b.steps[1].text == "300"
        assert [s.seq for s in b.steps] == [1, 2, 3]

    def test_type_body_with_elements_click_point(self):
        b = build_app_plan("notepad", "type_body", {"text": "你好 NeuroCU"},
                           elements=_body_elements())
        assert not b.forbidden_blocked
        assert b.steps[0].kind == "click_point"
        assert b.steps[0].target_role == "edit.body"
        assert b.steps[0].point == (500.0, 500.0)
        assert b.steps[1].kind == "type_text" and b.steps[1].text == "你好 NeuroCU"
        assert b.steps[2].kind == "verify_text"
        assert not b.warnings

    def test_type_body_no_elements_tab_fallback(self):
        b = build_app_plan("notepad", "type_body", {"text": "abc"})
        assert not b.forbidden_blocked
        assert b.steps[0].kind == "press_key" and b.steps[0].keys == ("tab",)
        assert any("兜底" in w for w in b.warnings)
        assert b.steps[1].kind == "type_text"

    def test_type_body_missing_text_blocked(self):
        for params in ({}, {"text": 123}, {"text": None}):
            b = build_app_plan("notepad", "type_body", params)
            assert b.forbidden_blocked and b.steps == []

    def test_type_body_over_length_rejected_not_truncated(self):
        b = build_app_plan("notepad", "type_body", {"text": "长" * 20001})
        assert b.forbidden_blocked and b.steps == []
        assert any("超过上限" in w for w in b.warnings)

    def test_type_body_custom_max_text_len(self):
        ok = build_app_plan("notepad", "type_body", {"text": "abc", "max_text_len": 3})
        assert not ok.forbidden_blocked
        bad = build_app_plan("notepad", "type_body", {"text": "abcd", "max_text_len": 3})
        assert bad.forbidden_blocked and bad.steps == []
        cfg = build_app_plan("notepad", "type_body", {"text": "a", "max_text_len": 0})
        assert cfg.forbidden_blocked

    def test_type_body_empty_string_allowed(self):
        b = build_app_plan("notepad", "type_body", {"text": ""})
        assert not b.forbidden_blocked
        assert any(s.kind == "type_text" and s.text == "" for s in b.steps)

    def test_find_text_fixed_sequence(self):
        b = build_app_plan("notepad", "find_text", {"query": "关键词"})
        kinds = [s.kind for s in b.steps]
        assert kinds == ["hotkey", "wait_ms", "type_text", "press_key", "press_key"]
        assert b.steps[0].keys == ("ctrl", "f")
        assert b.steps[1].text == "200"
        assert b.steps[2].text == "关键词"
        assert b.steps[3].keys == ("enter",)
        assert b.steps[4].keys == ("escape",)
        assert [s.seq for s in b.steps] == [1, 2, 3, 4, 5]

    def test_find_text_empty_query_blocked(self):
        for q in ("", "   ", None, 5):
            b = build_app_plan("notepad", "find_text", {"query": q})
            assert b.forbidden_blocked and b.steps == []

    def test_save_as_sequence_and_overwrite_warning(self):
        b = build_app_plan("notepad", "save_as", {"path": "notes.txt"})
        assert not b.forbidden_blocked
        assert b.steps[0].keys == ("ctrl", "shift", "s")
        assert b.steps[1].kind == "wait_ms" and b.steps[1].text == "500"
        assert any("覆盖" in w and ("人工" in w or "上层" in w) for w in b.warnings)
        assert b.steps[-1].kind == "verify_text"
        assert all(s.risk_level == "medium" for s in b.steps)
        assert all(s.requires_approval for s in b.steps)

    def test_save_as_never_clicks_overwrite_confirm(self):
        # 即使 elements 里存在「是(Y)」确认按钮，也绝不生成点击它的步骤
        confirm = _el(name="是(Y)", ct="Button", aid="6", bbox=(300, 400, 380, 430))
        fname = _el(name="文件名:", ct="Edit", aid="1001", bbox=(100, 300, 500, 330))
        b = build_app_plan("notepad", "save_as", {"path": "a.txt"},
                           elements=[confirm, fname])
        for s in b.steps:
            if s.kind == "click_point":
                assert s.target_role == "edit.filename"
                assert s.point == (300.0, 315.0)  # 文件名框中心，而非确认按钮
        dumped = b.to_json()
        assert "是(Y)" not in dumped
        # 无任何指向确认按钮的按键/文本
        assert not any("是(Y)" in s.text or "是(Y)" in s.expect_hint for s in b.steps)

    def test_save_as_filename_fallback(self):
        b = build_app_plan("notepad", "save_as", {"path": "a.txt"})
        assert b.steps[2].kind == "press_key" and b.steps[2].keys == ("tab",)
        assert any("文件名" in w for w in b.warnings)

    def test_save_as_empty_path_blocked(self):
        b = build_app_plan("notepad", "save_as", {"path": ""})
        assert b.forbidden_blocked and b.steps == []

    def test_unsupported_intent_fail_closed(self):
        for intent in ("open_standard", "delete_file", "run_macro", ""):
            b = build_app_plan("notepad", intent)
            assert b.forbidden_blocked and b.steps == []
            assert b.warnings

    def test_dangerous_keyword_in_intent_or_params_blocked(self):
        b1 = build_app_plan("notepad", "格式化磁盘")
        assert b1.forbidden_blocked and b1.steps == []
        b2 = build_app_plan("notepad", "type_body", {"text": "请删除系统目录"})
        assert b2.forbidden_blocked and b2.steps == []

    def test_edit_filename_rules_resolve(self):
        fname = _el(name="文件名:", ct="ComboBox", aid="1001", bbox=(0, 0, 200, 30))
        pt, reason = resolve_role_point([fname], EDIT_FILENAME_RULES, "edit.filename")
        assert pt == (100.0, 15.0)
        assert reason.startswith("matched:edit.filename")


# =====================================================================
# CalculatorAdapter：15+ 合法表达式精确求值
# =====================================================================
class TestCalculator:
    @pytest.mark.parametrize("expr,expected", [
        ("128*3+0.5", 384.5), ("1+2", 3.0), ("2*3+4*5", 26.0),
        ("10-3-2", 5.0), ("100/8", 12.5), ("0.1+0.2", 0.3),
        ("(1+2)*3", 9.0), ("((2+3)*(4-1))/5", 3.0), ("-5+3", -2.0),
        ("+7", 7.0), ("-(2+3)", -5.0), ("2*-3", -6.0),
        ("10%3", 1.0), ("7/2", 3.5), ("3.5*2", 7.0),
        (" 12 × 3 ÷ 4 ", 9.0), ("0.123456789+0.000000001", 0.12345679),
        ("(-(-4))", 4.0),
    ])
    def test_legal_expr_expected_result(self, expr, expected):
        b = build_app_plan("calculator", "eval_arithmetic", {"expr": expr})
        assert not b.forbidden_blocked, b.warnings
        assert b.meta["expected_result"] == pytest.approx(expected, abs=1e-9)
        assert b.steps[-1].kind == "verify_text"
        assert "计算结果区应显示数值 " in b.steps[-1].expect_hint

    def test_legal_expr_step_sequence_and_cleaned_text(self):
        b = build_app_plan("calculator", "eval_arithmetic", {"expr": "12 × 3"})
        assert [s.kind for s in b.steps] == ["type_text", "press_key", "verify_text"]
        assert b.steps[0].text == "12*3"
        assert b.steps[1].keys == ("enter",)
        assert b.meta["expected_result_str"] == "36"

    def test_float_format_no_tail_noise(self):
        b = build_app_plan("calculator", "eval_arithmetic", {"expr": "0.1+0.2"})
        assert b.meta["expected_result_str"] == "0.3"
        assert "0.30000000000000004" not in b.to_json()

    def test_percent_as_mod_operator(self):
        # 契约：% 按 Python Mod 二元取模语义（factor 后缀单独 % 无右操作数属语法非法）
        b = build_app_plan("calculator", "eval_arithmetic", {"expr": "10%4"})
        assert b.meta["expected_result"] == 2.0
        bad = build_app_plan("calculator", "eval_arithmetic", {"expr": "50%"})
        assert bad.forbidden_blocked and bad.steps == []

    @pytest.mark.parametrize("expr", [
        "__import__('os')",
        "open('x')",
        "1;2",
        "1**2",
        "2**10",
        "().__class__",
        "x+1",
        "abs(-1)",
        "[1,2][0]",
        "1 if True else 2",
        "1 and 2",
        "1e3",              # 科学计数法 e 不在字符白名单
        "0x10",
        "1//2",             # FloorDiv 节点不在白名单
        "1<2",
        "lambda:1",
        "'abc'",
        "1+2\nimport os",
        "9" * 121,          # 超长
        "",
        "   ",
        "(1+2",
        "1+2)",
        "1/0",
        "5%0",
        "1++",
        "*/2",
        "True",
        "1..2",
    ])
    def test_injection_and_illegal_expr_blocked(self, expr):
        b = build_app_plan("calculator", "eval_arithmetic", {"expr": expr})
        assert b.forbidden_blocked, f"should block: {expr!r}"
        assert b.steps == []
        assert b.warnings

    def test_expr_missing_or_non_str_blocked(self):
        for params in ({}, {"expr": 42}, {"expr": None}):
            b = build_app_plan("calculator", "eval_arithmetic", params)
            assert b.forbidden_blocked and b.steps == []

    def test_clear_sequence(self):
        b = build_app_plan("calculator", "clear")
        assert not b.forbidden_blocked
        assert b.steps[0].kind == "press_key" and b.steps[0].keys == ("esc",)

    def test_open_standard_unsupported_blocked(self):
        b = build_app_plan("calculator", "open_standard")
        assert b.forbidden_blocked and b.steps == []

    def test_safe_eval_direct_returns(self):
        cleaned, val, fmt = safe_eval_arithmetic(" 6 × 7 ")
        assert cleaned == "6*7" and val == 42.0 and fmt == "42"
        with pytest.raises(ArithmeticError_):
            safe_eval_arithmetic("__import__('os')")

    def test_no_eval_exec_in_source_semantics(self):
        # 白名单 AST 校验保证 Name/Call 等节点被拒绝（间接证明无动态求值路径）
        with pytest.raises(ArithmeticError_):
            safe_eval_arithmetic("print(1)")


# =====================================================================
# ExplorerAdapter
# =====================================================================
class TestExplorer:
    def test_navigate_path_sequence(self):
        b = build_app_plan("explorer", "navigate_path", {"path": "Documents\\项目"})
        assert not b.forbidden_blocked
        kinds = [s.kind for s in b.steps]
        assert kinds == ["hotkey", "wait_ms", "type_text", "press_key", "verify_text"]
        assert b.steps[0].keys == ("alt", "d")
        assert b.steps[1].text == "200"
        assert b.steps[2].text == "Documents\\项目"
        assert b.steps[3].keys == ("enter",)

    def test_navigate_path_with_address_bar_click(self):
        bar = _el(name="地址: 此电脑", ct="ToolBar", aid="AddressBandRoot",
                  bbox=(60, 40, 800, 70))
        b = build_app_plan("explorer", "navigate_path", {"path": "Downloads"},
                           elements=[bar])
        kinds = [s.kind for s in b.steps]
        assert kinds == ["hotkey", "wait_ms", "click_point", "type_text",
                         "press_key", "verify_text"]
        assert b.steps[2].point == (430.0, 55.0)
        assert b.steps[2].target_role == "address_bar"

    def test_relative_dotdot_allowed(self):
        b = build_app_plan("explorer", "navigate_path", {"path": "..\\..\\资料"})
        assert not b.forbidden_blocked

    @pytest.mark.parametrize("path", [
        "http://evil.example",
        "https://evil.example",
        "javascript:alert(1)",
        "shell:AppsFolder",
        "file://remote/share",
        "data:text/html,xxx",
        "vbscript:msgbox",
        "ftp://host",
        "  JavaScript:alert(1)",
    ])
    def test_dangerous_protocol_prefix_blocked(self, path):
        b = build_app_plan("explorer", "navigate_path", {"path": path})
        assert b.forbidden_blocked and b.steps == []
        assert any("协议" in w for w in b.warnings)

    def test_path_length_limit(self):
        ok = build_app_plan("explorer", "navigate_path", {"path": "a" * 240})
        assert not ok.forbidden_blocked
        bad = build_app_plan("explorer", "navigate_path", {"path": "a" * 241})
        assert bad.forbidden_blocked and bad.steps == []

    def test_empty_path_blocked(self):
        b = build_app_plan("explorer", "navigate_path", {"path": "  "})
        assert b.forbidden_blocked and b.steps == []

    def test_create_new_folder_sequence_medium_risk(self):
        b = build_app_plan("explorer", "create_new_folder", {"folder_name": "新文件夹"})
        assert not b.forbidden_blocked
        kinds = [s.kind for s in b.steps]
        assert kinds == ["hotkey", "wait_ms", "type_text", "press_key", "verify_text"]
        assert b.steps[0].keys == ("ctrl", "shift", "n")
        assert b.steps[1].text == "300"
        assert all(s.risk_level == "medium" for s in b.steps)
        assert all(s.requires_approval for s in b.steps)
        assert any("磁盘写入" in w and "审批" in w for w in b.warnings)

    def test_create_new_folder_allow_risky_relaxes_approval_only(self):
        b = build_app_plan("explorer", "create_new_folder", {"folder_name": "ok"},
                           allow_risky=True)
        assert not b.forbidden_blocked
        assert all(s.risk_level == "medium" for s in b.steps)  # 风险等级不变
        assert all(not s.requires_approval for s in b.steps)

    @pytest.mark.parametrize("name", [
        "a\\b", "a/b", "a<b", "a>b", "a:b", 'a"b', "a|b", "a?b", "a*b",
        "", "x" * 81, " 领先空白", "尾随空白 ", "结尾句点.",
    ])
    def test_illegal_folder_name_blocked(self, name):
        b = build_app_plan("explorer", "create_new_folder", {"folder_name": name})
        assert b.forbidden_blocked and b.steps == []

    @pytest.mark.parametrize("intent", [
        "delete_file", "delete_files", "delete_all", "shift_delete",
        "format_drive", "empty_recycle_bin", "edit_registry", "open_cmd",
    ])
    def test_destructive_intents_never_supported(self, intent):
        assert intent not in ExplorerAdapter.SUPPORTED_INTENTS
        assert not hasattr(ExplorerAdapter, "_intent_" + intent)
        b = build_app_plan("explorer", intent)
        assert b.forbidden_blocked and b.steps == []

    def test_destructive_keyword_in_path_blocked(self):
        b = build_app_plan("explorer", "navigate_path", {"path": "del /f 重要"})
        assert b.forbidden_blocked and b.steps == []

    @pytest.mark.parametrize("text,expected", [
        ("请删除文件", True), ("格式化 D 盘", True), ("del /f /q x", True),
        ("rm -rf /", True), ("format c:", True), ("清空回收站", True),
        ("修改注册表", True), ("正常导航到文档", False), ("新建文件夹", False),
    ])
    def test_is_destructive_request(self, text, expected):
        assert is_destructive_request(text) is expected

    def test_is_destructive_non_str_conservative(self):
        assert is_destructive_request(None) is True  # type: ignore[arg-type]

    def test_protocol_prefix_table_matches_contract(self):
        for p in ("http://", "javascript:", "shell:"):
            assert p in FORBIDDEN_PROTOCOL_PREFIXES


# =====================================================================
# registry / 统一入口 / 主树兼容
# =====================================================================
class TestRegistryAndMainTree:
    def test_adapters_table(self):
        assert ADAPTERS == {"notepad": NotepadAdapter,
                            "calculator": CalculatorAdapter,
                            "explorer": ExplorerAdapter}

    def test_get_adapter_unknown_raises_valueerror(self):
        with pytest.raises(ValueError):
            get_adapter("mspaint")

    def test_get_adapter_known_instances(self):
        assert isinstance(get_adapter("notepad"), NotepadAdapter)
        assert isinstance(get_adapter("calculator"), CalculatorAdapter)
        assert isinstance(get_adapter("explorer"), ExplorerAdapter)

    def test_build_app_plan_unknown_app_fail_closed_no_raise(self):
        b = build_app_plan("unknown_app", "type_body", {"text": "x"})
        assert b.forbidden_blocked and b.steps == []
        assert any("未知 app_key" in w for w in b.warnings)

    def test_registry_determinism_same_input_five_runs(self):
        outs = set()
        for _ in range(5):
            b = build_app_plan("calculator", "eval_arithmetic", {"expr": "128*3+0.5"})
            outs.add(b.to_json())
        assert len(outs) == 1

    def test_adapter_direct_build_plan_matches_registry(self):
        a = NotepadAdapter().build_plan("find_text", {"query": "x"})
        r = build_app_plan("notepad", "find_text", {"query": "x"})
        assert a.to_json() == r.to_json()

    def test_main_tree_uielement_integration(self):
        # 主树真实 UIElement（BBox x,y,w,h）直接作为 elements 输入
        els = [UIElement(index=1, name="文本编辑器", control_type="Edit",
                         bbox=BBox.from_xyxy(100, 200, 900, 800), automation_id="15",
                         is_enabled=True)]
        b = build_app_plan("notepad", "type_body", {"text": "集成"}, elements=els)
        assert not b.forbidden_blocked
        assert b.steps[0].kind == "click_point"
        assert b.steps[0].point == (500.0, 500.0)

    def test_main_tree_resolver_agrees_with_local_resolver(self):
        el = UIElement(index=1, name="文本编辑器", control_type="Edit",
                       bbox=BBox(100, 200, 800, 600), automation_id="15")
        tr = resolve_target_in_elements(TargetRef.by_automation_id("15"), [el])
        pt, _ = resolve_role_point([el], EDIT_BODY_RULES, "edit.body")
        assert tr.found and tr.point is not None
        assert (tr.point.x, tr.point.y) == pt == (500.0, 500.0)

    def test_main_tree_sanitize_meta_real_function(self):
        cleaned = sanitize_meta({"expected_result": 384.5, "token": "SECRET",
                                 "password": "p", "nested": {"api_key": "k", "n": 1}})
        assert cleaned == {"expected_result": 384.5, "nested": {"n": 1}}
        assert "SECRET" not in json.dumps(cleaned)

    def test_plan_meta_compatible_with_sanitize_meta(self):
        b = build_app_plan("calculator", "eval_arithmetic", {"expr": "128*3+0.5"})
        cleaned = sanitize_meta(b.meta)
        assert cleaned["expected_result"] == 384.5

    def test_main_tree_motor_action_constructible_readonly(self):
        # 只读构造主树 MotorAction 证明契约兼容（本包不依赖它生成步骤）
        ma = MotorAction(action_type=ActionType.TYPE_TEXT, text="你好", risk="normal")
        d = ma.to_dict()
        assert d["action_type"] == "type_text" and d["text"] == "你好"

    def test_disabled_main_tree_element_falls_back(self):
        el = UIElement(index=1, name="编辑", control_type="Edit",
                       bbox=BBox(0, 0, 100, 100), automation_id="15", is_enabled=False)
        b = build_app_plan("notepad", "type_body", {"text": "x"}, elements=[el])
        assert b.steps[0].kind == "press_key" and b.steps[0].keys == ("tab",)

    def test_json_roundtrip_full_bundle(self):
        b = build_app_plan("explorer", "create_new_folder", {"folder_name": "演示"})
        d = json.loads(b.to_json())
        assert d["app_key"] == "explorer" and len(d["steps"]) == 5
        assert all(s["risk_level"] == "medium" for s in d["steps"])
        assert d["forbidden_blocked"] is False

    def test_seq_continuous_across_all_supported_intents(self):
        cases = [
            ("notepad", "new_document", {}),
            ("notepad", "type_body", {"text": "t"}),
            ("notepad", "find_text", {"query": "q"}),
            ("notepad", "save_as", {"path": "p.txt"}),
            ("calculator", "eval_arithmetic", {"expr": "1+1"}),
            ("calculator", "clear", {}),
            ("explorer", "navigate_path", {"path": "Documents"}),
            ("explorer", "create_new_folder", {"folder_name": "n"}),
        ]
        for app, intent, params in cases:
            b = build_app_plan(app, intent, params)
            assert not b.forbidden_blocked
            assert [s.seq for s in b.steps] == list(range(1, len(b.steps) + 1))

    def test_all_steps_risk_and_kind_in_whitelists(self):
        b = build_app_plan("notepad", "save_as", {"path": "p.txt"})
        for s in b.steps:
            assert s.kind in ALLOWED_KINDS
            assert s.risk_level in ALLOWED_RISK_LEVELS