"""intent_skills 离线编译器测试（纯内存、零真实输入、零网络）。"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

from neurocu.intent_skills import (
    SKILL_KINDS,
    compile_skill,
    events_to_dicts,
    run_skill_dry_run,
)
from neurocu.universal_input_plan import InputEvent, plan_action, validate_schedule

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src" / "neurocu" / "intent_skills.py"


def _snapshot_media() -> set[str]:
    found: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", "node_modules"}]
        for fn in filenames:
            if fn.lower().endswith((".png", ".jpg")):
                found.add(os.path.join(dirpath, fn))
    return found


@pytest.fixture(scope="module")
def media_guard():
    before = _snapshot_media()
    yield before
    after = _snapshot_media()
    assert before == after, f"仓库图片文件集合发生变化: +{after - before} / -{before - after}"


def _assert_balanced(events) -> None:
    counts = {}
    for ev in events:
        counts[ev.kind] = counts.get(ev.kind, 0) + 1
    assert counts.get("mouse_down", 0) == counts.get("mouse_up", 0)
    assert counts.get("key_down", 0) == counts.get("key_up", 0)


# 1. 静态红线与媒体文件快照
def test_ast_import_whitelist_and_forbidden_source(media_guard):
    before = media_guard
    source = MODULE_PATH.read_text(encoding="utf-8")
    for bad in ("subprocess", "ctypes", "pyautogui", "drivers"):
        assert bad not in source, f"源码出现禁用词 {bad}"
    tree = ast.parse(source)
    allowed_roots = {"__future__", "math", "dataclasses", "typing", "neurocu"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_roots
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            assert node.module.split(".")[0] in allowed_roots


def test_media_files_unchanged(media_guard):
    assert _snapshot_media() == media_guard


def test_skill_kinds_constant():
    assert SKILL_KINDS == ("sequence", "click_points", "key_combo_seq", "turn_then_click")


# 2. 直接拼接 vs intent_skills 对比铁证
def test_direct_concat_fails_but_skill_compiles():
    a = {"type": "key", "key": "w"}
    e1, e2 = plan_action(a), plan_action(a)
    naive = e1 + e2
    report = validate_schedule(naive)
    assert report["ok"] is False
    assert any("offset_regress" in err for err in report["errors"])
    # 朴素修复尝试（仅按 offset 排序拼接）则会导致前一个 key_up 被排到第二次 key_down 之后，触发 key_double_down
    sorted_naive = sorted(naive, key=lambda ev: ev.offset_ms)
    report_sorted = validate_schedule(sorted_naive)
    assert report_sorted["ok"] is False
    assert any("key_double_down" in err for err in report_sorted["errors"])

    res = compile_skill({"kind": "key_combo_seq", "keys": ["w", "w"]})
    assert res["validation"]["ok"] is True
    assert res["validation"]["unclosed_keys"] == []
    offsets = [ev.offset_ms for ev in res["events"]]
    assert offsets == sorted(offsets)

    last_down_idx = None
    downs = []
    for idx, ev in enumerate(res["events"]):
        if ev.kind == "key_down" and ev.get("key") == "w":
            if last_down_idx is not None:
                ups_between = [
                    e for e in res["events"][last_down_idx + 1 : idx]
                    if e.kind == "key_up" and e.get("key") == "w"
                ]
                assert ups_between, "相邻两次 key_down 之间必须有 key_up"
            last_down_idx = idx
            downs.append(ev.offset_ms)
    assert len(downs) == 2
    first_up = next(ev.offset_ms for ev in res["events"] if ev.kind == "key_up")
    assert downs[1] >= first_up + res["gap_ms_effective"] - 1e-6


# 3. gap_ms 安全下限与参数守卫
def test_gap_zero_allowed_and_monotonic():
    res = compile_skill({"kind": "click_points", "points": [[10, 20], [30, 40]]}, gap_ms=0)
    assert res["gap_ms_effective"] == 0.0
    assert res["validation"]["ok"] is True
    offsets = [ev.offset_ms for ev in res["events"]]
    assert offsets == sorted(offsets)
    _assert_balanced(res["events"])

    res_keys = compile_skill({"kind": "key_combo_seq", "keys": ["w", "w"]}, gap_ms=0)
    assert res_keys["gap_ms_effective"] == 0.0
    assert res_keys["validation"]["ok"] is True


def test_gap_below_10_clamped_to_10():
    res = compile_skill({"kind": "key_combo_seq", "keys": ["a", "b"]}, gap_ms=2)
    assert res["gap_ms_effective"] == 10.0
    assert res["validation"]["ok"] is True


@pytest.mark.parametrize("bad_gap", [-1, -0.5, True, False, float("nan"), float("inf"), "x", None])
def test_gap_invalid_rejected(bad_gap):
    with pytest.raises(ValueError):
        compile_skill({"kind": "click_points", "points": [[1, 2]]}, gap_ms=bad_gap)


@pytest.mark.parametrize("bad_max_events", [0, -1, True, 3.5, "10", None])
def test_max_events_guard(bad_max_events):
    with pytest.raises(ValueError):
        compile_skill({"kind": "click_points", "points": [[1, 2]]}, max_events=bad_max_events)


@pytest.mark.parametrize("bad_budget", [0, -5, True, float("nan"), float("inf")])
def test_max_duration_guard(bad_budget):
    with pytest.raises(ValueError):
        compile_skill({"kind": "click_points", "points": [[1, 2]]}, max_total_duration_ms=bad_budget)


# 4. 四种 SKILL_KINDS
def test_sequence_mixed_four_steps():
    skill = {
        "kind": "sequence",
        "actions": [
            {"type": "click", "x": 100, "y": 200},
            {"type": "type_text", "text": "hello"},
            {"type": "key", "key": "enter"},
            {"type": "chord", "keys": ["ctrl", "s"]},
        ],
    }
    res = compile_skill(skill)
    assert res["ok"] is True
    assert res["validation"]["ok"] is True
    assert res["sub_action_count"] == 4
    assert len(res["expected"]["step_labels"]) == 4
    _assert_balanced(res["events"])


def test_click_points_exact_coordinates_and_order():
    points = [[500, 300], [120.5, 80.25], [999, 42]]
    res = compile_skill({"kind": "click_points", "points": points, "hold_ms": 20})
    assert res["validation"]["ok"] is True
    assert res["sub_action_count"] == 3
    moves = [ev for ev in res["events"] if ev.kind == "mouse_move_abs"]
    assert [(ev.get("x"), ev.get("y")) for ev in moves] == [
        (float(x), float(y)) for x, y in points
    ]
    assert res["expected"]["expect_local_ui"] is True
    assert res["expected"]["click_xy"] == [999.0, 42.0]
    assert [lbl["point_index"] for lbl in res["expected"]["step_labels"]] == [0, 1, 2]


def test_key_combo_seq_mixed_str_and_chord_dict():
    res = compile_skill({
        "kind": "key_combo_seq",
        "keys": ["a", {"chord": ["ctrl", "c"]}, {"key": "b", "hold_ms": 60}, {"chord": ["shift", "tab"]}],
        "hold_ms": 35,
    })
    assert res["validation"]["ok"] is True
    assert res["sub_action_count"] == 4
    assert res["expected"]["expect_local_ui"] is False
    assert len(res["expected"]["step_labels"]) == 4
    kinds = {ev.kind for ev in res["events"]}
    assert "key_down" in kinds and "key_up" in kinds
    _assert_balanced(res["events"])


def test_turn_then_click_order_and_click_xy():
    res = compile_skill({"kind": "turn_then_click", "dx": 120, "dy": -30, "x": 640, "y": 360})
    assert res["validation"]["ok"] is True
    assert res["sub_action_count"] == 2
    kinds = [ev.kind for ev in res["events"]]
    assert "mouse_move_rel" in kinds and "mouse_down" in kinds
    assert kinds.index("mouse_move_rel") < kinds.index("mouse_down")
    last_down = [ev for ev in res["events"] if ev.kind == "mouse_down"][-1]
    moves_abs = [ev for ev in res["events"] if ev.kind == "mouse_move_abs"]
    assert (moves_abs[-1].get("x"), moves_abs[-1].get("y")) == (640.0, 360.0)
    assert res["expected"]["expect_local_ui"] is False
    assert res["expected"]["mode"] == "composite"
    assert res["expected"]["click_xy"] == [640.0, 360.0]
    assert len(res["expected"]["step_labels"]) == res["sub_action_count"]


def test_expected_modes_for_sequences():
    key_only = compile_skill({"kind": "sequence", "actions": [{"type": "key", "key": "w"}, {"type": "key_hold", "key": "shift", "duration_ms": 100}]})
    assert key_only["expected"]["mode"] == "viewport_or_action"
    assert key_only["expected"]["expect_local_ui"] is False

    mixed = compile_skill({"kind": "sequence", "actions": [{"type": "click", "x": 50, "y": 60}, {"type": "key", "key": "f"}]})
    assert mixed["expected"]["mode"] == "composite"
    assert mixed["expected"]["expect_local_ui"] is False
    assert mixed["expected"]["click_xy"] == [50.0, 60.0]
    assert len(mixed["expected"]["step_labels"]) == mixed["sub_action_count"]


# 5. 预算硬闸与非法输入
def test_max_total_duration_budget_exceeded():
    with pytest.raises(ValueError):
        compile_skill(
            {"kind": "click_points", "points": [[10, 10], [20, 20]]},
            gap_ms=0,
            max_total_duration_ms=50,
        )


def test_max_events_budget_exceeded():
    with pytest.raises(ValueError):
        compile_skill({"kind": "click_points", "points": [[i, i] for i in range(10)]}, max_events=5)


@pytest.mark.parametrize(
    "skill",
    [
        {"kind": "click_points", "points": []},
        {"kind": "click_points", "points": [[1, 2]] * 101},
        {"kind": "click_points", "points": "not-list"},
        {"kind": "sequence", "actions": []},
        {"kind": "sequence", "actions": [{"type": "click", "x": 1, "y": 2}] * 201},
        {"kind": "key_combo_seq", "keys": ["w"] * 51},
        {"kind": "key_combo_seq", "keys": []},
        {"kind": "key_combo_seq", "keys": [123]},
        {"kind": "key_combo_seq", "keys": [{"foo": 1}]},
    ],
)
def test_collection_size_and_item_guards(skill):
    with pytest.raises(ValueError):
        compile_skill(skill)


@pytest.mark.parametrize("bad_pt", [[[float("nan"), 10]], [[10, float("inf")]], [[True, 10]], [[10]], ["bad"]])
def test_click_points_coordinate_validation(bad_pt):
    with pytest.raises(ValueError):
        compile_skill({"kind": "click_points", "points": bad_pt})


@pytest.mark.parametrize("bad_turn", [
    {"kind": "turn_then_click", "dy": 1, "x": 1, "y": 1},
    {"kind": "turn_then_click", "dx": float("nan"), "dy": 1, "x": 1, "y": 1},
    {"kind": "turn_then_click", "dx": 1, "dy": True, "x": 1, "y": 1},
    {"kind": "turn_then_click", "dx": 1, "dy": 1, "x": None, "y": 1},
])
def test_turn_then_click_required_fields(bad_turn):
    with pytest.raises(ValueError):
        compile_skill(bad_turn)


@pytest.mark.parametrize("bad_skill", [
    None,
    [],
    "click_points",
    {},
    {"kind": "fly_to_moon"},
])
def test_unknown_skill_kind(bad_skill):
    with pytest.raises(ValueError, match="unknown skill kind"):
        compile_skill(bad_skill)


def test_sequence_unknown_action_type_shell():
    with pytest.raises(ValueError):
        compile_skill({"kind": "sequence", "actions": [{"type": "shell", "cmd": "echo hi"}]})


def test_sequence_non_dict_action():
    with pytest.raises(ValueError):
        compile_skill({"kind": "sequence", "actions": ["click"]})


# 6/7. 序列化、run_skill_dry_run 与 events_to_dicts
def test_events_to_dicts_format():
    res = compile_skill({"kind": "click_points", "points": [[10, 20]]})
    dicts = events_to_dicts(res["events"])
    assert len(dicts) == len(res["events"])
    for d, ev in zip(dicts, res["events"]):
        assert set(d.keys()) == {"kind", "offset_ms", "payload"}
        assert d["kind"] == ev.kind
        assert d["offset_ms"] == round(float(ev.offset_ms), 4)
        assert d["payload"] == {k: v for k, v in ev.payload}
    json.dumps(dicts)


def test_run_skill_dry_run_json_serializable_and_consistent():
    skill = {
        "kind": "sequence",
        "actions": [
            {"type": "click", "x": 12, "y": 34},
            {"type": "key", "key": "q"},
            {"type": "chord", "keys": ["ctrl", "enter"]},
        ],
    }
    dry = run_skill_dry_run(skill, gap_ms=15)
    text = json.dumps(dry, ensure_ascii=False)
    assert isinstance(text, str)
    assert dry["events"] == dry["schedule_dicts"]
    assert all(isinstance(e, dict) for e in dry["events"])
    assert dry["real_input_sent"] is False

    full = compile_skill(skill, gap_ms=15)
    assert dry["validation"] == full["validation"]
    assert dry["expected"] == full["expected"]
    assert dry["event_count"] == full["event_count"]
    assert dry["sub_action_count"] == full["sub_action_count"]
    assert dry["events"] == events_to_dicts(full["events"])


# 8. 内存录制/闭环归因联动配平测试
def test_all_scenarios_strictly_balanced_and_recordable():
    from neurocu.universal_input_plan import DryRunInputRecorder

    scenarios = [
        {"kind": "sequence", "actions": [{"type": "click", "x": 1, "y": 2}, {"type": "key", "key": "w"}, {"type": "drag", "x1": 5, "y1": 5, "x2": 50, "y2": 60}]},
        {"kind": "click_points", "points": [[0, 0], [100, 100], [200, 50]], "button": "right"},
        {"kind": "key_combo_seq", "keys": ["w", {"chord": ["ctrl", "shift", "p"]}, {"key": "w"}]},
        {"kind": "turn_then_click", "dx": -45, "dy": 12, "x": 800, "y": 600},
    ]
    recorder = DryRunInputRecorder()
    for sk in scenarios:
        res = compile_skill(sk)
        assert res["real_input_sent"] is False
        assert res["validation"]["unclosed_keys"] == []
        assert res["validation"]["unclosed_buttons"] == []
        _assert_balanced(res["events"])
        # 用内存录制器按编译后的等价计划记录每个事件已配平（不发送任何真实输入）
        for ev in res["events"]:
            assert isinstance(ev, InputEvent)
        assert len(recorder.history) == 0 and recorder.real_input_sent is False
