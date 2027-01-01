from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest

from neurocu.closed_loop_core import (
    DEFAULT_ALLOWED_ACTION_TYPES,
    classify_click_outcome,
    execute_and_verify,
    point_to_box_dist,
    run_episode,
)
from neurocu.synth_arena import (
    ArenaConfig,
    init_state,
    render_frame,
    render_world_only,
    step_sim,
)

ROOT = Path(__file__).resolve().parents[1]


def _image_set() -> set[str]:
    found: set[str] = set()
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in ROOT.rglob(ext):
            found.add(p.relative_to(ROOT).as_posix())
    return found


@pytest.fixture(scope="module", autouse=True)
def _no_image_files_written():
    before = _image_set()
    yield
    assert _image_set() == before


def _rect(img: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    x, y, w, h = box
    img[y : y + h, x : x + w] = color


class FakeUI:
    def __init__(self, boom_keys: tuple[str, ...] = ()) -> None:
        self.w, self.h = 240, 180
        self.button = (32, 56, 48, 32)
        self.decoy = (110, 60, 28, 28)
        self.banner = (180, 120, 44, 24)
        self.world = np.random.default_rng(123).integers(
            20, 235, size=(self.h + 120, self.w + 120, 3), dtype=np.uint8
        )
        self.cooldown = False
        self.notices = 0
        self.cam_x = 0
        self.cam_y = 0
        self.pos = (0.0, 0.0)
        self.boom_keys = set(boom_keys)
        self.actuate_calls = 0

    def render(self) -> np.ndarray:
        frame = self.world[self.cam_y : self.cam_y + self.h, self.cam_x : self.cam_x + self.w].copy()
        _rect(frame, (0, 0, self.w, 22), (24, 28, 36))
        _rect(frame, self.button, (95, 98, 102) if self.cooldown else (40, 215, 90))
        _rect(frame, self.decoy, (130, 110, 60))
        banner_col = (240, 70, 40) if self.notices % 2 else (35, 45, 70)
        _rect(frame, self.banner, banner_col)
        return frame

    def observe(self) -> np.ndarray:
        return self.render()

    def actuate(self, events: list) -> None:
        self.actuate_calls += 1
        for ev in events:
            if ev.kind == "mouse_move_abs":
                self.pos = (float(ev.get("x")), float(ev.get("y")))
            elif ev.kind == "mouse_down":
                x, y = self.pos
                bx, by, bw, bh = self.button
                dx, dy, dw, dh = self.decoy
                if bx <= x <= bx + bw and by <= y <= by + bh:
                    if not self.cooldown:
                        self.cooldown = True
                elif dx <= x <= dx + dw and dy <= y <= dy + dh:
                    self.notices += 1
            elif ev.kind == "key_down":
                key = ev.get("key")
                if key in self.boom_keys:
                    raise RuntimeError("boom")
                if key == "d":
                    self.cam_x += 10
                elif key == "s":
                    self.cam_y += 6


@pytest.mark.parametrize(
    "px,py,box,expected",
    [
        (5.0, 5.0, (2, 3, 10, 10), 0.0),
        (2.0, 8.0, (2, 3, 10, 10), 0.0),
        (12.0, 13.0, (2, 3, 10, 10), 0.0),
        (0.0, 0.0, (2, 3, 10, 10), math.sqrt(13)),
        (-3.0, 4.0, (2, 3, 10, 10), 5.0),
        (15.0, 20.0, (2, 3, 10, 10), math.hypot(3, 7)),
    ],
)
def test_point_to_box_dist(px, py, box, expected):
    d = point_to_box_dist(px, py, box)
    assert isinstance(d, float)
    assert d == pytest.approx(expected)


def test_default_allowed_action_types():
    assert DEFAULT_ALLOWED_ACTION_TYPES == (
        "click", "move_abs", "move_rel", "drag", "scroll", "key", "key_hold", "chord", "type_text",
    )
    assert isinstance(DEFAULT_ALLOWED_ACTION_TYPES, tuple)


def test_module_top_level_imports_whitelist():
    tree = ast.parse((ROOT / "src/neurocu/closed_loop_core.py").read_text(encoding="utf-8"))
    allowed_roots = {"__future__", "math", "dataclasses", "typing", "numpy", "neurocu"}
    forbidden = {"ctypes", "os", "sys", "subprocess", "socket", "pyautogui", "pynput"}
    neurocu_froms = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in (allowed_roots - {"__future__", "neurocu"}) and root not in forbidden
                assert "." not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            assert root in allowed_roots and root not in forbidden
            assert not mod.startswith("neurocu.drivers")
            if root == "neurocu":
                neurocu_froms.add((mod, tuple(a.name for a in node.names)))
    assert neurocu_froms == {
        ("neurocu.synth_arena", ("perceive_ego_compensated",)),
        ("neurocu.universal_input_plan", ("plan_and_validate",)),
    }


def test_fake_ui_click_confirmed_local():
    ui = FakeUI()
    res = execute_and_verify({"type": "click", "x": 56, "y": 72}, observe_fn=ui.observe, actuate_fn=ui.actuate)
    assert res["status"] == "confirmed"
    assert res["effect"] == "local_ui_change"
    assert res["matched_regions"]
    assert res["other_regions_count"] == 0
    assert res["plan_validation_ok"] is True
    assert res["actuate_called"] is True
    assert res["event_count"] == 3
    assert res["action_type"] == "click"


def test_fake_ui_cooldown_second_click_not_executed():
    ui = FakeUI()
    act = {"type": "click", "x": 56, "y": 72}
    first = execute_and_verify(act, observe_fn=ui.observe, actuate_fn=ui.actuate)
    second = execute_and_verify(act, observe_fn=ui.observe, actuate_fn=ui.actuate)
    assert first["status"] == "confirmed"
    assert second["status"] == "not_executed"
    assert second["effect"] == "no_observable_change"
    assert second["matched_regions"] == []


def test_fake_ui_decoy_click_remote_banner_unexpected():
    ui = FakeUI()
    res = execute_and_verify({"type": "click", "x": 124, "y": 74}, observe_fn=ui.observe, actuate_fn=ui.actuate)
    assert res["status"] == "unexpected_region"
    assert res["effect"] == "remote_change"
    assert res["matched_regions"] == []
    assert res["other_regions_count"] >= 1


def test_fake_ui_miss_everything_not_executed():
    ui = FakeUI()
    res = execute_and_verify({"type": "click", "x": 200, "y": 40}, observe_fn=ui.observe, actuate_fn=ui.actuate)
    assert res["status"] == "not_executed"


@pytest.mark.parametrize("pure_world", [False, True])
def test_synth_arena_pan_confirmed_when_not_expecting_local_ui(pure_world):
    cfg = ArenaConfig(width=240, height=160, world_w=600, world_h=500, hud_height=22)
    s0 = init_state(cfg, n_targets=0)
    s1 = step_sim(s0, {"cam_dx": 10, "cam_dy": 6})
    render = render_world_only if pure_world else render_frame
    f0, f1 = render(s0, cfg), render(s1, cfg)
    res = classify_click_outcome(f0, f1, click_xy=(30.0, 100.0), expect_local_ui=False)
    assert (abs(res["best_dx"]) >= 4 or abs(res["best_dy"]) >= 4)
    assert res["self_motion_score"] >= 0.5
    assert res["status"] == "confirmed"
    assert res["effect"] == "ego_viewport_shift"


def test_synth_arena_pan_still_confirmed_when_expect_local_ui_true():
    cfg = ArenaConfig(width=240, height=160, world_w=600, world_h=500, hud_height=22)
    s0 = init_state(cfg, n_targets=0)
    s1 = step_sim(s0, {"cam_dx": 10, "cam_dy": 6})
    res = classify_click_outcome(
        render_frame(s0, cfg), render_frame(s1, cfg), click_xy=(15.0, 145.0), expect_local_ui=True
    )
    assert res["status"] == "confirmed"
    assert res["effect"] == "ego_viewport_shift"


def _fake_perception(monkeypatch, *, regions, dx=0, dy=0, sms=0.0):
    monkeypatch.setattr(
        "neurocu.closed_loop_core.perceive_ego_compensated",
        lambda *a, **kw: {
            "best_dx": dx,
            "best_dy": dy,
            "self_motion_score": sms,
            "raw_changed_ratio": 0.2,
            "compensated_changed_ratio": 0.1,
            "regions": regions,
        },
    )


def test_priority_local_ui_beats_cam_pan(monkeypatch):
    r = {"box": (40, 40, 20, 20), "center": (50, 50), "changed_cells": 2, "mean_diff": 60.0}
    _fake_perception(monkeypatch, regions=[r], dx=-12, dy=0, sms=0.9)
    res = classify_click_outcome(np.zeros((80, 100, 3)), np.zeros((80, 100, 3)), click_xy=(50, 50))
    assert (res["status"], res["effect"]) == ("confirmed", "local_ui_change")


def test_priority_cam_pan_beats_remote_region(monkeypatch):
    r = {"box": (180, 120, 30, 20), "center": (195, 130), "changed_cells": 3, "mean_diff": 80.0}
    _fake_perception(monkeypatch, regions=[r], dx=-10, dy=-6, sms=0.7)
    res = classify_click_outcome(np.zeros((180, 240, 3)), np.zeros((180, 240, 3)), click_xy=(20, 30))
    assert (res["status"], res["effect"]) == ("confirmed", "ego_viewport_shift")


def test_min_changed_cells_and_other_count(monkeypatch):
    small = {"box": (40, 40, 16, 16), "center": (48, 48), "changed_cells": 1, "mean_diff": 40.0}
    far = {"box": (180, 120, 32, 16), "center": (196, 128), "changed_cells": 2, "mean_diff": 50.0}
    _fake_perception(monkeypatch, regions=[small, far])
    frame = np.zeros((180, 240, 3), dtype=np.uint8)
    res = classify_click_outcome(frame, frame, click_xy=(48, 48), min_changed_cells=2)
    assert (res["status"], res["effect"]) == ("unexpected_region", "remote_change")
    assert res["matched_regions"] == []
    assert res["other_regions_count"] == 1


def test_min_changed_cells_all_filtered_not_executed(monkeypatch):
    small = {"box": (40, 40, 16, 16), "center": (48, 48), "changed_cells": 1, "mean_diff": 40.0}
    _fake_perception(monkeypatch, regions=[small])
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    res = classify_click_outcome(frame, frame, click_xy=(48, 48), min_changed_cells=2)
    assert (res["status"], res["effect"]) == ("not_executed", "no_observable_change")


@pytest.mark.parametrize(
    "bad_action",
    [
        {"type": "click", "x": float("nan"), "y": 1},
        {"type": "key", "key": ""},
        {"type": "shell", "cmd": "echo hi"},
        {"type": "click", "x": 10, "y": 20, "command": "whoami"},
        {"type": "click", "x": 10, "y": 20, "PyThOn": "x"},
        "not_a_dict",
    ],
)
def test_safety_gate_blocks_without_any_callback(bad_action):
    calls = {"observe": 0, "actuate": 0}

    def spy_observe():
        calls["observe"] += 1
        return np.zeros((80, 100, 3), dtype=np.uint8)

    def spy_actuate(events):
        calls["actuate"] += 1

    res = execute_and_verify(bad_action, observe_fn=spy_observe, actuate_fn=spy_actuate)
    assert res["status"] == "blocked_invalid_plan"
    assert res["effect"] == "safety_block"
    assert res["actuate_called"] is False
    assert isinstance(res["reason"], str) and len(res["reason"]) <= 160
    assert calls == {"observe": 0, "actuate": 0}


@pytest.mark.parametrize("which", ["observe_fn", "actuate_fn"])
def test_non_callable_callbacks_raise_value_error(which):
    kwargs = {"observe_fn": lambda: np.zeros((10, 10, 3)), "actuate_fn": lambda events: None}
    kwargs[which] = None
    with pytest.raises(ValueError):
        execute_and_verify({"type": "click", "x": 1, "y": 1}, **kwargs)


def test_actuator_exception_returns_actuator_error():
    ui = FakeUI(boom_keys=("b",))
    res = execute_and_verify({"type": "key", "key": "b"}, observe_fn=ui.observe, actuate_fn=ui.actuate)
    assert res["status"] == "actuator_error"
    assert res["effect"] == "actuator_exception"
    assert res["actuate_called"] is True
    assert "boom" in res["reason"]


def test_effect_hint_click_xy_and_xy_overrides():
    ui1 = FakeUI()
    base = execute_and_verify({"type": "click", "x": 124, "y": 74}, observe_fn=ui1.observe, actuate_fn=ui1.actuate)
    assert base["status"] == "unexpected_region"

    ui2 = FakeUI()
    res_xy = execute_and_verify(
        {"type": "click", "x": 124, "y": 74},
        observe_fn=ui2.observe,
        actuate_fn=ui2.actuate,
        effect_hint={"x": 200, "y": 132, "expected_radius": 20.0},
    )
    assert res_xy["status"] == "confirmed" and res_xy["effect"] == "local_ui_change"

    ui3 = FakeUI()
    res_tuple = execute_and_verify(
        {"type": "click", "x": 124, "y": 74},
        observe_fn=ui3.observe,
        actuate_fn=ui3.actuate,
        effect_hint={"click_xy": (200.0, 132.0)},
    )
    assert res_tuple["status"] == "confirmed"


def test_effect_hint_overrides_and_nonclick_defaults(monkeypatch):
    seen = {}
    real_classify = classify_click_outcome

    def spy_classify(prev, nxt, **kwargs):
        seen.update(kwargs)
        return real_classify(prev, nxt, **kwargs)

    monkeypatch.setattr("neurocu.closed_loop_core.classify_click_outcome", spy_classify)
    ui = FakeUI()
    res = execute_and_verify(
        {"type": "key", "key": "d"},
        observe_fn=ui.observe,
        actuate_fn=ui.actuate,
        effect_hint={"expected_radius": 12, "hud_height": 24, "max_shift": 18},
        hud_height=22,
        max_shift=20,
    )
    assert res["status"] == "confirmed" and res["effect"] == "ego_viewport_shift"
    assert seen["click_xy"] == (120.0, 90.0)
    assert seen["expect_local_ui"] is False
    assert seen["expected_radius"] == 12.0
    assert seen["hud_height"] == 24 and seen["max_shift"] == 18


def test_run_episode_six_mixed_steps_json_serializable():
    ui = FakeUI(boom_keys=("b",))
    steps = [
        {"action": {"type": "click", "x": 56, "y": 72}},
        {"action": {"type": "click", "x": 56, "y": 72}},
        {"action": {"type": "click", "x": 124, "y": 74}},
        {"action": {"type": "key", "key": "d"}},
        {"action": {"type": "click", "x": float("nan"), "y": 1}},
        {"action": {"type": "key", "key": "b"}},
    ]
    out = run_episode(ui.observe, ui.actuate, steps)
    assert out["total"] == 6
    statuses = ("confirmed", "not_executed", "unexpected_region", "blocked_invalid_plan", "actuator_error")
    assert sum(out[s] for s in statuses) == 6
    assert (out["confirmed"], out["not_executed"], out["unexpected_region"]) == (2, 1, 1)
    assert (out["blocked_invalid_plan"], out["actuator_error"]) == (1, 1)
    assert out["success_rate"] == round(2 / 6, 4)
    assert len(out["records"]) == 6
    assert [r["status"] for r in out["records"]] == [
        "confirmed", "not_executed", "unexpected_region", "confirmed", "blocked_invalid_plan", "actuator_error",
    ]
    assert out["records"][3]["effect"] == "ego_viewport_shift"
    json.dumps(out, ensure_ascii=False)


def test_run_episode_handles_malformed_items_and_empty():
    ui = FakeUI()
    out = run_episode(ui.observe, ui.actuate, ["bad", {"effect_hint": {}}, {"action": {"type": "key", "key": ""}}])
    assert out["total"] == 3
    assert out["blocked_invalid_plan"] == 3
    assert ui.actuate_calls == 0
    empty = run_episode(ui.observe, ui.actuate, [])
    assert empty["total"] == 0 and empty["success_rate"] == 0.0 and empty["records"] == []
