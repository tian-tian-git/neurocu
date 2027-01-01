from __future__ import annotations

import ast
import inspect
import json
import math
import time
from pathlib import Path

import pytest

from neurocu.contracts import BBox, UIElement
from neurocu.screen_geometry import ScreenMapping
from neurocu.scene_digest import (
    _coerce_item,
    _is_password,
    box_dist,
    extract_change_boxes,
    summarize_scene,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _REPO_ROOT / "src" / "neurocu" / "scene_digest.py"


def _image_set() -> set[str]:
    return {
        str(p.relative_to(_REPO_ROOT))
        for p in _REPO_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg"}
    }


_IMAGES_AT_IMPORT = _image_set()


def _item(name="按钮", x=100, y=100, w=40, h=20, **kw):
    d = {
        "name": name,
        "control_type": kw.pop("control_type", "ButtonControl"),
        "bbox": {"x": x, "y": y, "w": w, "h": h},
    }
    d.update(kw)
    return d


def test_ast_import_whitelist():
    tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"))
    allowed = {"__future__", "math", "re", "dataclasses", "typing", "neurocu"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] in allowed


def test_source_has_no_forbidden_tokens_or_io():
    src = _MODULE_PATH.read_text(encoding="utf-8")
    for token in ("subprocess", "socket", "ctypes", "pyautogui", "open("):
        assert token not in src


def test_public_signatures_and_internal_helpers():
    sig = inspect.signature(summarize_scene)
    assert list(sig.parameters) == [
        "elements",
        "screen_rect",
        "change_boxes",
        "focus_xy",
        "budget_chars",
        "max_items",
        "redact_pii",
        "include_offscreen",
        "include_disabled",
        "prev_names",
    ]
    assert sig.parameters["screen_rect"].default == (0, 0, 1920, 1080)
    assert sig.parameters["budget_chars"].default == 1800
    assert sig.parameters["max_items"].default == 60
    sig2 = inspect.signature(extract_change_boxes)
    assert list(sig2.parameters) == ["regions", "dx", "dy"]


def test_mixed_uielement_and_dict_inputs():
    ui = UIElement(
        index=7,
        name="保存",
        control_type="ButtonControl",
        bbox=BBox(100, 200, 50, 20),
        automation_id="saveBtn",
    )
    d1 = _item(" dict 控件 ", x=0, y=0, w=1920, h=1080, control_type="EditControl")
    d2 = {
        "name": "元组",
        "bbox": (960, 540, 0, 0),
    }
    r = summarize_scene([ui, d1, d2], budget_chars=5000)
    text = r["digest_text"]
    assert r["input_count"] == 3
    assert r["skipped_invalid"] == 0
    assert r["filtered_out"] == 0
    assert r["selected_count"] == 3
    assert "@(65,194)" in text
    assert "@(500,500)" in text
    assert "[Button]" in text and "[Edit]" in text and "[Control]" in text
    # 排序：保存(Button交互+name+aid=28) > dict控件(name+交互=25) > 元组(Button默认交互=15)
    lines = text.split("\n")
    assert "保存" in lines[0]
    assert "dict 控件" in lines[1]


def test_coerce_item_defaults_and_fallbacks():
    class Obj:
        name = "ObjName"
        control_type = "CheckBoxControl"
        bbox = BBox(10, 20, 30, 40)
        is_enabled = True
        is_offscreen = False
        automation_id = "cb1"

    c = _coerce_item(Obj(), 5)
    assert c is not None
    assert c["orig_index"] == 5
    assert c["is_password"] is False
    assert c["value"] == ""
    assert _is_password(c) is False
    c2 = _coerce_item({"bbox": (0, 0, 1, 1)}, 0)
    assert c2 is not None and c2["control_type"] == "Control"


def test_invalid_bbox_counted_and_skipped():
    bad = [
        _item("negw", w=-5),
        _item("negh", h=-2),
        _item("nan", w=float("nan")),
        _item("inf", x=float("inf")),
        {"name": "missing", "bbox": {"x": 1, "y": 2, "w": 3}},
        {"name": "none", "bbox": None},
        {"name": "short", "bbox": (1, 2, 3)},
    ]
    r = summarize_scene(bad + [_item("good")], budget_chars=5000)
    assert r["skipped_invalid"] == 7
    assert r["input_count"] == 8
    assert r["selected_count"] == 1
    assert "good" in r["digest_text"]
    assert "nan" not in r["digest_text"]


def test_zero_size_bbox_is_valid():
    r = summarize_scene([_item("point", x=10, y=20, w=0, h=0)], budget_chars=5000)
    assert r["skipped_invalid"] == 0
    assert r["selected_count"] == 1


def test_negative_origin_secondary_monitor_mapping():
    rect = (-2560, 0, 2560, 1440)
    els = [
        _item("左上", x=-2560, y=0, w=0, h=0),
        _item("中心", x=-1280, y=720, w=0, h=0),
        _item("右下", x=0, y=1440, w=0, h=0),
        _item("右上外点夹紧", x=500, y=2000, w=0, h=0),
    ]
    text = summarize_scene(els, screen_rect=rect, budget_chars=5000)["digest_text"]
    assert "@(0,0)" in text
    assert "@(500,500)" in text
    assert "@(1000,1000)" in text
    assert "@(1000,1000)" in text.split("\n")[3] or "@(1000,1000)" in text


def test_cross_resolution_same_norm1000():
    els_a = [_item("A", x=192, y=108, w=96, h=54)]
    els_b = [_item("B", x=128, y=72, w=64, h=36)]
    t1 = summarize_scene(els_a, screen_rect=(0, 0, 1920, 1080), budget_chars=5000)["digest_text"]
    t2 = summarize_scene(els_b, screen_rect=(0, 0, 1280, 720), budget_chars=5000)["digest_text"]
    coord1 = t1.split("@")[1]
    coord2 = t2.split("@")[1]
    assert coord1 == coord2 == "(125,125)"


def test_screen_mapping_crosscheck_consistency():
    ox, oy, sw, sh = -1920, 0, 1920, 1080
    m = ScreenMapping(capture_w=sw, capture_h=sh, origin_x=ox, origin_y=oy, source_w=sw, source_h=sh)
    cx, cy = ox + 321, oy + 654
    px, py = m.screen_to_image(cx, cy)
    nx, ny = m.to_normalized(px, py)
    expected = (round(nx * 1000), round(ny * 1000))
    r = summarize_scene([_item("点", x=cx, y=cy, w=0, h=0)], screen_rect=(ox, oy, sw, sh))
    assert f"@({expected[0]},{expected[1]})" in r["digest_text"]


def test_change_box_priority_beats_far_named_text():
    btn = _item("", x=500, y=500, w=40, h=20, control_type="Button")
    far_text = _item("远处的很长说明文字", x=1500, y=900, w=100, h=20, control_type="Text")
    r = summarize_scene(
        [far_text, btn], change_boxes=[(480, 490, 100, 50)], budget_chars=5000
    )
    lines = r["digest_text"].split("\n")
    assert len(lines) == 2
    assert "*chg" in lines[0]
    assert "@(271,472)" in lines[0]
    assert r["change_hit_count"] == 1


def test_change_distance_bonus_decays_and_boundary_inclusive():
    cbox = (100, 100, 50, 50)
    assert box_dist(150, 150, cbox) == 0.0  # 含边界
    assert box_dist(120, 120, cbox) == 0.0
    assert abs(box_dist(160, 150, cbox) - 10.0) < 1e-9
    assert abs(box_dist(160, 160, cbox) - math.hypot(10, 10)) < 1e-9
    on_edge = _item("edge", x=150, y=120, w=0, h=0)
    near_out = _item("near", x=160, y=125, w=0, h=0)  # d=10 -> +27
    far_out = _item("far", x=300, y=125, w=0, h=0)  # d=150 -> +0
    r = summarize_scene([far_out, near_out, on_edge], change_boxes=[cbox], budget_chars=5000)
    lines = r["digest_text"].split("\n")
    assert "edge" in lines[0] and "*chg" in lines[0]
    assert "near" in lines[1]
    assert "far" in lines[2]
    assert r["change_hit_count"] == 1


def test_focus_xy_proximity_bonus():
    near = _item("near", x=100, y=100, w=10, h=10)
    far = _item("far", x=900, y=900, w=10, h=10)
    r = summarize_scene([far, near], focus_xy=(105, 105), budget_chars=5000)
    assert "near" in r["digest_text"].split("\n")[0]
    r2 = summarize_scene([far, near], budget_chars=5000)  # 无 focus 同分按 orig_index
    assert "far" in r2["digest_text"].split("\n")[0]


def test_tie_break_by_original_index_and_score_components():
    # 基础分相同：name(+10) vs interactive无name(+15)? 用两个 name+interactive 同分
    a = _item("甲", x=10, y=10, w=10, h=10)
    b = _item("乙", x=500, y=500, w=10, h=10)
    r = summarize_scene([a, b], budget_chars=5000)
    assert r["digest_text"].split("\n")[0].find("甲") > 0
    # automation_id +3 使 aid 项优先于 orig_index 更早的同分项
    c = _item("丙", x=700, y=700, w=10, h=10, automation_id="aid")
    r2 = summarize_scene([a, c], budget_chars=5000)
    assert "丙" in r2["digest_text"].split("\n")[0]


def test_disabled_in_change_kept_but_far_disabled_filtered():
    dis_far = _item("远端禁用", x=1500, y=900, is_enabled=False)
    dis_chg = _item("变化区禁用", x=100, y=100, is_enabled=False)
    r = summarize_scene(
        [dis_far, dis_chg], change_boxes=[(90, 90, 60, 40)], budget_chars=5000
    )
    assert r["filtered_out"] == 1
    assert r["selected_count"] == 1
    assert "变化区禁用" in r["digest_text"]
    assert "(disabled)" in r["digest_text"] and "*chg" in r["digest_text"]
    assert r["change_hit_count"] == 1


def test_include_disabled_true_keeps_far_disabled():
    dis_far = _item("远端禁用", is_enabled=False)
    r = summarize_scene([dis_far], include_disabled=True, budget_chars=5000)
    assert r["filtered_out"] == 0
    assert "(disabled)" in r["digest_text"]


def test_offscreen_and_empty_container_pane_filtered():
    off = _item("屏外", is_offscreen=True)
    pane1 = _item("", control_type="Pane", x=1, y=1)
    group = _item("", control_type="GroupControl", x=20, y=1)
    pane_aid = _item("", control_type="Pane", x=40, y=1, automation_id="p1")
    pane_named = _item("有名字的Pane", control_type="Pane", x=60, y=1)
    r = summarize_scene([off, pane1, group, pane_aid, pane_named], budget_chars=5000)
    assert r["filtered_out"] == 3
    assert r["selected_count"] == 2
    r2 = summarize_scene([off], include_offscreen=True, budget_chars=5000)
    assert r2["selected_count"] == 1 and "屏外" in r2["digest_text"]


def test_dedup_same_norm_coord_and_cleaned_label():
    a = _item("确定\n  按钮", x=100, y=100, w=20, h=20)
    b = _item("确定 按钮", x=100, y=100, w=20, h=20)  # 同中心点归一后同坐标
    r = summarize_scene([a, b], budget_chars=5000)
    assert r["dedup_skipped"] == 1
    assert r["selected_count"] == 1
    assert r["digest_text"].count("确定 按钮") == 1


def test_dedup_different_labels_or_positions_kept():
    a = _item("A", x=100, y=100, w=20, h=20)
    b = _item("B", x=100, y=100, w=20, h=20)
    c = _item("A", x=500, y=100, w=20, h=20)
    r = summarize_scene([a, b, c], budget_chars=5000)
    assert r["dedup_skipped"] == 0
    assert r["selected_count"] == 3


@pytest.mark.parametrize("redact_pii", [True, False])
def test_password_value_never_leaks_even_without_pii(redact_pii):
    secret = "SuperSecretPwd!123"
    el = {
        "name": "登录密码",
        "control_type": "EditControl",
        "bbox": {"x": 10, "y": 20, "w": 100, "h": 24},
        "is_password": True,
        "value": secret,
    }
    r = summarize_scene([el], redact_pii=redact_pii, budget_chars=5000)
    text = r["digest_text"]
    assert "SuperSecret" not in text
    assert secret not in text
    assert "[PWD]" in text
    assert "登录密码" in text
    assert r["sensitive_redacted_count"] == 1


def test_password_name_containing_value_and_type_automation_id_triggers():
    secret = "TopSecret9988"
    el1 = {
        "name": f"密码是:{secret}",
        "control_type": "Edit",
        "bbox": (0, 0, 50, 20),
        "is_password": True,
        "value": secret,
    }
    el2 = {
        "name": "登录框",
        "control_type": "PasswordBox",
        "bbox": (0, 40, 50, 20),
        "value": secret,
    }
    el3 = {
        "name": "框3",
        "control_type": "Edit",
        "automation_id": "PasswordInput",
        "bbox": (0, 80, 50, 20),
        "value": secret,
    }
    r = summarize_scene([el1, el2, el3], redact_pii=False, budget_chars=5000)
    assert secret not in r["digest_text"] and "TopSecret" not in r["digest_text"]
    assert "••••" in r["digest_text"]
    assert r["digest_text"].count("[PWD]") == 3
    assert r["sensitive_redacted_count"] == 3


def test_pii_regex_replacements_and_counts():
    p1 = "138" + "12345678"
    p2 = "139" + "00001111"
    idc = "110101" + "19900307" + "8888"
    el1 = _item(f"电话 {p1} 备用 {p2}", control_type="Text")
    el2 = _item("邮箱 test.user@example.com", control_type="Text")
    el3 = _item(f"证件 {idc}", control_type="Text")
    r = summarize_scene([el1, el2, el3], redact_pii=True, budget_chars=5000)
    text = r["digest_text"]
    for raw in (p1, p2, "test.user@example.com", idc):
        assert raw not in text
    assert "[PHONE]" in text and "[EMAIL]" in text and "[IDCARD]" in text
    assert r["sensitive_redacted_count"] == 4


def test_pii_disabled_keeps_plain_text():
    p1 = "138" + "12345678"
    idc = "110101" + "19900307" + "8888"
    el = _item(f"电话 {p1} 邮箱 a@b.co 证件 {idc}", control_type="Text")
    r = summarize_scene([el], redact_pii=False, budget_chars=5000)
    assert p1 in r["digest_text"]
    assert "a@b.co" in r["digest_text"]
    assert idc in r["digest_text"]
    assert r["sensitive_redacted_count"] == 0


def test_name_whitespace_cleaning_and_60_char_limit():
    long_name = "  第一行\t\n" + "甲" * 100 + "  "
    r = summarize_scene([_item(long_name)], budget_chars=5000)
    line = r["digest_text"].split("\n")[0]
    assert line.count("\t") == 0
    assert "…" in line
    label_part = line.split(". ", 1)[1].rsplit(" [Button]", 1)[0]
    assert len(label_part) == 60
    assert label_part.endswith("…")


def test_empty_label_uses_only_ctype_norm():
    r = summarize_scene([_item("", control_type="ButtonControl")], budget_chars=5000)
    line = r["digest_text"]
    assert "[Button]" not in line
    assert "1. Button @(" in line


@pytest.mark.parametrize("budget", [0, 1, 10, 40, 200, 1000])
def test_hard_budget_parametrized(budget):
    els = [_item(f"按钮编号{i}号", x=i * 13, y=i * 7, w=30, h=20) for i in range(30)]
    r = summarize_scene(els, budget_chars=budget)
    assert len(r["digest_text"]) <= budget
    assert r["digest_chars"] == len(r["digest_text"])
    assert r["selected_count"] <= r["selected_count"] and r["selected_count"] <= 30
    assert isinstance(r["truncated_by_budget"], bool)


def test_hard_budget_all_values_again_and_tiny_budget_exact_slice():
    els = [_item(f"长名称按钮{i}" * 5, x=i * 50, y=20, w=40, h=20) for i in range(30)]
    for budget in (0, 1, 10, 40, 200, 1000):
        r = summarize_scene(els, budget_chars=budget)
        assert len(r["digest_text"]) <= max(0, budget)
        if budget in (0, 1, 10, 40):
            assert r["truncated_by_budget"] is True
    r40 = summarize_scene(els, budget_chars=40)
    assert r40["digest_text"] == _expected_first_line(els)[:40]


def _expected_first_line(els):
    return summarize_scene(els, budget_chars=100000)["digest_text"].split("\n")[0]


def test_budget_stops_at_first_unfittable_line():
    els = [_item(f"第{i}个按钮名称较长", x=i * 50, y=30, w=40, h=20) for i in range(10)]
    full_lines = summarize_scene(els, budget_chars=100000)["digest_text"].split("\n")
    budget = len(full_lines[0]) + len(full_lines[1])  # 少 1 个换行符 -> 第2行放不下
    r = summarize_scene(els, budget_chars=budget)
    assert r["digest_text"] == full_lines[0]
    assert r["selected_count"] == 1
    assert r["truncated_by_budget"] is True


def test_max_items_limit_and_digest_chars_consistency():
    els = [_item(f"按钮{i}", x=i * 30, y=10, w=20, h=20) for i in range(20)]
    r = summarize_scene(els, max_items=3, budget_chars=5000)
    assert r["selected_count"] <= 3
    assert r["selected_count"] == 3
    assert len(r["digest_text"].split("\n")) == 3
    assert r["digest_chars"] == len(r["digest_text"])
    r0 = summarize_scene(els, max_items=0, budget_chars=5000)
    assert r0["selected_count"] == 0 and r0["digest_text"] == ""


def test_compression_ratio_over_half_with_many_elements():
    els = [
        _item(
            f"窗口工具栏第{i}号功能按钮带很长很长的中文说明文字",
            x=(i % 10) * 170,
            y=(i // 10) * 80,
            w=120,
            h=30,
            automation_id=f"btn_automation_identifier_{i}",
            value=f"raw_value_payload_string_{i}_0123456789abcdef",
        )
        for i in range(120)
    ]
    r = summarize_scene(els, budget_chars=1200)
    assert r["raw_dump_chars"] > r["digest_chars"]
    assert r["char_reduction_ratio"] > 0.5
    expected_ratio = round(max(0.0, 1.0 - len(r["digest_text"]) / r["raw_dump_chars"]), 4)
    assert r["char_reduction_ratio"] == expected_ratio


def test_return_schema_and_json_serializable():
    r = summarize_scene([_item("按钮", value="明文value")], prev_names={"旧名"}, budget_chars=500)
    expected_keys = {
        "digest_text",
        "selected_count",
        "input_count",
        "skipped_invalid",
        "filtered_out",
        "dedup_skipped",
        "truncated_by_budget",
        "raw_dump_chars",
        "digest_chars",
        "char_reduction_ratio",
        "sensitive_redacted_count",
        "budget_chars",
        "change_hit_count",
    }
    assert set(r) == expected_keys
    assert r["budget_chars"] == 500
    json.dumps(r, ensure_ascii=False)


def test_determinism_identical_outputs_twice():
    els = [
        _item(f"元素{i % 5}", x=(i * 37) % 800, y=(i * 23) % 600, is_enabled=(i % 3 != 0))
        for i in range(40)
    ]
    kw = dict(
        change_boxes=[(100, 100, 200, 80)],
        focus_xy=(200.0, 140.0),
        budget_chars=700,
        max_items=15,
    )
    r1 = summarize_scene(els, **kw)
    r2 = summarize_scene(els, **kw)
    assert r1 == r2
    assert json.dumps(r1, sort_keys=False) == json.dumps(r2, sort_keys=False)


def test_extract_change_boxes_translation_and_bad_items():
    regions = [
        {"box": (10.4, 20.6, 30.2, -5.0)},
        {"box": [0, 0, 0, 0]},
        {"other": (1, 2, 3, 4)},
        {},
        "not-a-dict",
        {"box": (1, 2, 3)},
        {"box": ("bad", 0, 1, 1)},
    ]
    out = extract_change_boxes(regions, dx=5.2, dy=-10.1)
    assert out == [(16, 11, 30, 0), (5, -10, 0, 0)]
    assert all(isinstance(v, int) for t in out for v in t)


def test_extract_change_boxes_from_physical_output():
    regions = [{"box": (100, 200, 50, 40)}]
    out = extract_change_boxes(regions)
    assert out == [(100, 200, 50, 40)]
    r = summarize_scene(
        [_item("按钮", x=110, y=210, w=10, h=10)], change_boxes=out, budget_chars=500
    )
    assert "*chg" in r["digest_text"]


def test_empty_input_and_raw_dump_zero():
    r = summarize_scene([], budget_chars=100)
    assert r["digest_text"] == ""
    assert r["selected_count"] == 0
    assert r["input_count"] == 0
    assert r["raw_dump_chars"] == 0
    assert r["char_reduction_ratio"] == 0.0


def test_suite_runtime_and_repository_images_unchanged():
    t0 = time.perf_counter()
    for _ in range(20):
        summarize_scene([_item(f"项{i}", x=i * 20) for i in range(60)], budget_chars=1800)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert _image_set() == _IMAGES_AT_IMPORT
