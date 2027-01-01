"""通用输入计划器与防卡键校验器的纯内存测试（零窗口、零系统输入、零网络）。"""

from pathlib import Path

import pytest

from neurocu.universal_input_plan import (
    DryRunInputRecorder,
    InputEvent,
    half_up_int,
    normalize_key,
    plan_action,
    plan_and_validate,
    validate_schedule,
)


# 1. move_rel 整数分段零累计漂移（12 组参数化）
@pytest.mark.parametrize(
    "dx,dy,steps",
    [
        (37, -22, 10),
        (-37, 41, 7),
        (0, 100, 33),
        (800, -600, 3),
        (1, 1, 50),
        (-999, 555, 64),
        (37.4, -37.6, 10),
        (-0.5, 0.5, 17),
        (0, 0, 100),
        (1234.56, -789.12, 97),
        (5, -5, 1),
        (-3, 2, 99),
    ],
)
def test_move_rel_zero_drift(dx, dy, steps):
    evs = plan_action({"type": "move_rel", "dx": dx, "dy": dy, "steps": steps})
    rels = [e for e in evs if e.kind == "mouse_move_rel"]
    assert len(rels) == steps
    assert sum(e.get("dx") for e in rels) == half_up_int(dx)
    assert sum(e.get("dy") for e in rels) == half_up_int(dy)
    for e in rels:
        assert isinstance(e.get("dx"), int)
        assert isinstance(e.get("dy"), int)
        assert dict(e.payload).keys() == {"dx", "dy"}
    offsets = [e.offset_ms for e in evs]
    assert all(b >= a for a, b in zip(offsets, offsets[1:]))
    assert offsets[0] == 0.0
    report = validate_schedule(evs)
    assert report["ok"] is True
    assert report["errors"] == []


def test_half_up_int_symmetry():
    assert half_up_int(0.5) == 1
    assert half_up_int(-0.5) == -1
    assert half_up_int(2.5) == 3
    assert half_up_int(-2.5) == -3


# 2. chord 组合键
def test_chord_ctrl_s_order_and_pairing():
    evs = plan_action({"type": "chord", "keys": ["Ctrl", "s"]})
    downs = [e.get("key") for e in evs if e.kind == "key_down"]
    ups = [e.get("key") for e in evs if e.kind == "key_up"]
    assert downs == ["ctrl", "s"]
    assert ups == ["s", "ctrl"]
    offs = [e.offset_ms for e in evs]
    assert offs == [0.0, 15.0, 30.0, 45.0]
    assert validate_schedule(evs)["ok"] is True


def test_chord_three_keys_reverse_release():
    evs = plan_action({"type": "chord", "keys": ["ctrl", "shift", "p"]})
    assert [e.get("key") for e in evs if e.kind == "key_down"] == ["ctrl", "shift", "p"]
    assert [e.get("key") for e in evs if e.kind == "key_up"] == ["p", "shift", "ctrl"]
    assert max(e.offset_ms for e in evs if e.kind == "key_up") > max(
        e.offset_ms for e in evs if e.kind == "key_down"
    )
    assert validate_schedule(evs)["ok"] is True


@pytest.mark.parametrize(
    "bad_keys",
    [["ctrl", "ctrl"], ["Ctrl", "ctrl"], [], ["a"] * 7, [], "ctrl", [""], ["a" * 33]],
)
def test_chord_invalid_keys_raise(bad_keys):
    with pytest.raises(ValueError):
        plan_action({"type": "chord", "keys": bad_keys})


def test_normalize_key_rules():
    assert normalize_key("  ENTER ") == "enter"
    assert normalize_key("Ctrl") == "ctrl"
    for bad in ["", "   ", None, 123, "x" * 33]:
        with pytest.raises(ValueError):
            normalize_key(bad)


# 3. key_hold 长按
def test_key_hold_w_600ms():
    evs = plan_action({"type": "key_hold", "key": "W", "duration_ms": 600})
    assert len(evs) == 2
    assert evs[0].kind == "key_down" and evs[0].offset_ms == 0 and evs[0].get("key") == "w"
    assert evs[1].kind == "key_up" and evs[1].offset_ms == 600
    assert evs[1].offset_ms - evs[0].offset_ms == 600
    assert validate_schedule(evs)["total_ms"] == 600


# 4. click 双击与参数夹紧
def test_click_double_click_offsets():
    evs = plan_action(
        {"type": "click", "x": 100, "y": 200, "clicks": 2, "hold_ms": 40, "interval_ms": 100}
    )
    assert len(evs) == 5
    assert evs[0].kind == "mouse_move_abs"
    assert (evs[1].kind, evs[2].kind, evs[3].kind, evs[4].kind) == (
        "mouse_down",
        "mouse_up",
        "mouse_down",
        "mouse_up",
    )
    offs = [e.offset_ms for e in evs]
    assert offs == [0.0, 0.0, 40.0, 140.0, 180.0]
    assert offs[1] < offs[2] < offs[3] < offs[4]
    assert validate_schedule(evs)["ok"] is True


def test_numeric_clamps_and_button_validation():
    evs = plan_action(
        {"type": "click", "x": 0, "y": 0, "button": "RIGHT", "clicks": 99, "hold_ms": 1, "interval_ms": 1}
    )
    assert sum(1 for e in evs if e.kind == "mouse_down") == 3
    assert evs[1].get("button") == "right"
    offs = [e.offset_ms for e in evs]
    assert all(b >= a for a, b in zip(offs, offs[1:]))
    with pytest.raises(ValueError):
        plan_action({"type": "click", "x": 0, "y": 0, "button": "side"})
    with pytest.raises(ValueError):
        plan_action({"type": "move_abs", "x": float("nan"), "y": 1})


# 5. drag 拖拽
def test_drag_exact_endpoint_and_order():
    evs = plan_action(
        {
            "type": "drag",
            "x1": 10.5,
            "y1": 20.25,
            "x2": 333.3333,
            "y2": -77.777,
            "steps": 7,
            "duration_ms": 200,
        }
    )
    moves = [e for e in evs if e.kind == "mouse_move_abs"]
    downs = [e for e in evs if e.kind == "mouse_down"]
    ups = [e for e in evs if e.kind == "mouse_up"]
    assert len(moves) == 8
    assert len(downs) == 1 and len(ups) == 1
    last_move = moves[-1]
    assert (last_move.get("x"), last_move.get("y")) == (float(333.3333), float(-77.777))
    assert type(last_move.get("x")) is float and type(last_move.get("y")) is float
    assert downs[0].offset_ms < evs[2].offset_ms  # down 在第一个插值点前
    assert ups[0].offset_ms > last_move.offset_ms  # up 在最后一个插值点后
    assert last_move.offset_ms < ups[0].offset_ms == 200.0
    offs = [e.offset_ms for e in evs]
    assert all(b >= a for a, b in zip(offs, offs[1:]))
    assert validate_schedule(evs)["ok"] is True


# 6. scroll 滚轮
def test_scroll_segments_and_optional_move():
    evs = plan_action({"type": "scroll", "delta": -120, "steps": 8})
    scrolls = [e for e in evs if e.kind == "scroll"]
    assert len(scrolls) == 8
    assert sum(e.get("delta") for e in scrolls) == -120
    assert all(isinstance(e.get("delta"), int) for e in scrolls)

    evs_xy = plan_action({"type": "scroll", "delta": 120.6, "steps": 5, "x": 50, "y": 60})
    assert evs_xy[0].kind == "mouse_move_abs"
    assert evs_xy[0].offset_ms == 0.0
    assert sum(e.get("delta") for e in evs_xy if e.kind == "scroll") == 121
    assert validate_schedule(evs_xy)["ok"] is True

    evs_only_x = plan_action({"type": "scroll", "delta": 10, "x": 50})
    assert all(e.kind != "mouse_move_abs" for e in evs_only_x)


# 7. 负面防卡键测试
def test_negative_unclosed_key_w():
    report = validate_schedule([InputEvent("key_down", 0.0, (("key", "w"),))])
    assert report["ok"] is False
    assert "w" in report["unclosed_keys"]
    assert report["unclosed_buttons"] == []


def test_negative_key_up_without_down():
    evs = [
        InputEvent("key_up", 0.0, (("key", "w"),)),
        InputEvent("key_down", 10.0, (("key", "w"),)),
        InputEvent("key_up", 20.0, (("key", "w"),)),
    ]
    report = validate_schedule(evs)
    assert report["ok"] is False
    assert any("key_up_without_down:w" in err for err in report["errors"])


def test_negative_key_double_down():
    evs = [
        InputEvent("key_down", 0.0, (("key", "w"),)),
        InputEvent("key_down", 10.0, (("key", "w"),)),
        InputEvent("key_up", 20.0, (("key", "w"),)),
    ]
    report = validate_schedule(evs)
    assert report["ok"] is False
    assert "key_double_down:w" in report["errors"]


def test_negative_offset_regress_and_bad_kind_and_nonfinite():
    evs = [
        InputEvent("text", 10.0, (("text", "a"),)),
        InputEvent("text", 5.0, (("text", "b"),)),
        InputEvent("bogus_kind", -1.0, ()),
        InputEvent("scroll", float("inf"), (("delta", 1),)),
    ]
    report = validate_schedule(evs)
    assert report["ok"] is False
    assert any("offset_regress" in e for e in report["errors"])
    assert any("invalid_kind" in e for e in report["errors"])
    assert any("invalid_offset" in e for e in report["errors"])
    assert validate_schedule([])["total_ms"] == 0.0
    assert validate_schedule([])["event_count"] == 0


def test_negative_unclosed_mouse_button():
    evs = [
        InputEvent("mouse_down", 0.0, (("button", "left"),)),
        InputEvent("mouse_down", 10.0, (("button", "right"),)),
        InputEvent("mouse_up", 20.0, (("button", "left"),)),
        InputEvent("mouse_up", 30.0, (("button", "right"),)),
        InputEvent("mouse_up", 40.0, (("button", "right"),)),
    ]
    report = validate_schedule(evs)
    assert report["ok"] is False
    assert "key_double_down" not in " ".join(report["errors"])  # 命名空间对称独立
    assert any("button_up_without_down:right" in e for e in report["errors"])

    unclosed = validate_schedule([InputEvent("mouse_down", 0.0, (("button", "middle"),))])
    assert unclosed["ok"] is False
    assert unclosed["unclosed_buttons"] == ["middle"]


# 8. DryRunInputRecorder 纯内存记录器
def test_dry_run_recorder_three_batches():
    rec = DryRunInputRecorder()
    actions = [
        {"type": "key", "key": "W"},
        {"type": "click", "x": 10, "y": 20, "clicks": 2},
        {"type": "move_rel", "dx": 37, "dy": -22, "steps": 10},
    ]
    expected_total = sum(len(plan_action(a)) for a in actions)
    for i, a in enumerate(actions, start=1):
        out = rec.run(a)
        assert out["ok"] is True
        assert out["real_input_sent"] is False
        assert out["history_len"] == sum(len(plan_action(x)) for x in actions[:i])
    assert len(rec.history) == expected_total
    assert rec.real_input_sent is False


def test_dry_run_recorder_invalid_action_raises_value_error():
    rec = DryRunInputRecorder()
    with pytest.raises(ValueError):
        rec.run({"type": "not_a_real_type"})
    with pytest.raises(ValueError):
        rec.run("not a dict")
    assert rec.history == []
    assert rec.real_input_sent is False


# 其他契约：type_text、move_abs、plan_and_validate、InputEvent 不可变哈希、入参异常
def test_type_text_and_payload_order():
    evs = plan_action({"type": "type_text", "text": "Hello 世界\n"})
    assert len(evs) == 1 and evs[0].kind == "text" and evs[0].get("text") == "Hello 世界\n"
    assert plan_action({"type": "type_text", "text": ""})[0].get("text") == ""
    with pytest.raises(ValueError):
        plan_action({"type": "type_text", "text": "x" * 2001})
    ev = InputEvent("k", 1.0, (("a", 1), ("b", 2)))
    assert ev.get("b") == 2 and ev.get("missing", "d") == "d"
    assert isinstance(hash(ev), int)


def test_plan_and_validate_and_non_dict_rejected():
    out = plan_and_validate({"type": "move_abs", "x": 1, "y": 2})
    assert set(out.keys()) == {"events", "validation"}
    assert out["validation"]["ok"] is True and out["validation"]["event_count"] == 1
    for bad in (None, [], "click", 123):
        with pytest.raises(ValueError):
            plan_action(bad)
    for bad in ({}, {"type": "unknown"}, {"type": None}):
        with pytest.raises(ValueError):
            plan_action(bad)


def test_payload_sorted_keys_deterministic():
    evs1 = plan_action({"type": "click", "x": 1, "y": 2})
    evs2 = plan_action({"type": "click", "y": 2, "x": 1})
    assert evs1 == evs2 and hash(evs1[0]) == hash(evs2[0])
    for ev in evs1:
        keys = [k for k, _ in ev.payload]
        assert keys == sorted(keys)


# 9. 纯净无系统输入源码扫描（大小写不敏感）
def test_module_source_has_no_system_input_symbols():
    path = Path(__file__).resolve().parents[1] / "src" / "neurocu" / "universal_input_plan.py"
    text = path.read_text(encoding="utf-8").lower()
    for forbidden in (
        "ctypes",
        "sendinput",
        "mouse_event",
        "keybd_event",
        "user32",
        "setcursorpos",
    ):
        assert forbidden not in text, f"模块源码不应出现 {forbidden!r}"
