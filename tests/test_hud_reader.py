from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from neurocu.hud_reader import (
    color_mask,
    diff_bar_fills,
    measure_bar_fill,
    read_bars,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "src" / "neurocu" / "hud_reader.py"

BG = (40, 40, 40)
TRACK = (55, 62, 74)
GREEN = (70, 225, 95)
BLUE = (60, 175, 250)


def _image_set() -> set[str]:
    return {
        str(p)
        for p in REPO_ROOT.rglob("*")
        if p.suffix.lower() in (".png", ".jpg")
    }


def _hbar(k: int, w: int = 200, h: int = 20, color=GREEN) -> np.ndarray:
    img = np.full((h, w, 3), TRACK, dtype=np.uint8)
    if k > 0:
        img[:, :k] = color
    return img


def _vbar(k: int, w: int = 16, h: int = 100, color=BLUE) -> np.ndarray:
    img = np.full((h, w, 3), TRACK, dtype=np.uint8)
    if k > 0:
        img[h - k:, :] = color
    return img


def test_ast_import_whitelist_and_forbidden_tokens():
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    allowed = {"__future__", "math", "dataclasses", "typing", "numpy"}
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                roots.add(node.module.split(".")[0])
    assert roots <= allowed
    for bad in ("subprocess", "socket", "ctypes", "PIL", "cv2"):
        assert bad not in src


def test_no_image_files_written_during_suite():
    before = _image_set()
    img = _hbar(50)
    color_mask(img, GREEN)
    after = _image_set()
    assert before == after


def test_color_mask_basic_shape_and_count():
    img = np.full((20, 30, 3), BG, dtype=np.uint8)
    img[3:8, 5:15] = GREEN
    mask = color_mask(img, GREEN)
    assert mask.shape == (20, 30)
    assert mask.dtype == np.bool_
    assert int(mask.sum()) == 50
    assert bool(mask[3, 5]) and bool(mask[7, 14])
    assert not bool(mask[8, 5]) and not bool(mask[2, 10])


def test_color_mask_chebyshev_boundary():
    img = np.zeros((1, 3, 3), dtype=np.uint8)
    img[0, 0] = (35, 0, 0)   # diff 35 == tol
    img[0, 1] = (36, 0, 0)   # diff 36 > tol
    img[0, 2] = (0, 35, 0)   # channel max diff 35
    mask = color_mask(img, (0, 0, 0), color_tol=35.0)
    assert mask.tolist() == [[True, False, True]]


def test_color_mask_rgba_uses_rgb_only():
    img = np.zeros((4, 5, 4), dtype=np.uint8)
    img[1:3, 1:4, :3] = GREEN
    img[..., 3] = 255
    mask = color_mask(img, GREEN)
    assert mask.shape == (4, 5)
    assert int(mask.sum()) == 6


@pytest.mark.parametrize("bad_roi", [np.zeros((5, 5)), np.zeros(10), np.zeros((0, 5, 3)), np.zeros((4, 0, 3))])
def test_color_mask_invalid_roi_shapes(bad_roi):
    with pytest.raises(ValueError):
        color_mask(bad_roi, GREEN)


def test_color_mask_negative_or_nan_tol():
    img = np.zeros((5, 5, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        color_mask(img, GREEN, color_tol=-1)
    with pytest.raises(ValueError):
        color_mask(img, GREEN, color_tol=float("nan"))


@pytest.mark.parametrize("bad_tc", [(1, 2), (1, 2, 300), (-1, 0, 0), "abc"])
def test_color_mask_bad_target_color(bad_tc):
    with pytest.raises(ValueError):
        color_mask(np.zeros((3, 3, 3), dtype=np.uint8), bad_tc)


@pytest.mark.parametrize(
    ("k", "expected"),
    [(0, 0.0), (62, 0.31), (156, 0.78), (200, 1.0)],
)
def test_horizontal_exact_ratios(k, expected):
    m = measure_bar_fill(_hbar(k), target_color=GREEN, axis="horizontal")
    assert m["fill_ratio"] == expected
    assert m["active_count"] == k
    assert m["width"] == 200 and m["height"] == 20
    json.dumps(m)


def test_horizontal_border_tolerance():
    roi = np.full((20, 200, 3), TRACK, dtype=np.uint8)
    roi[:2, :100] = (0, 0, 0)   # 2px top border
    roi[2:, :100] = GREEN       # 18px fill -> 0.9 col ratio
    m = measure_bar_fill(roi, target_color=GREEN, col_row_threshold=0.5)
    assert m["fill_ratio"] == 0.5
    assert m["active_count"] == 100


def test_horizontal_scattered_active_columns_counted():
    roi = np.full((20, 100, 3), TRACK, dtype=np.uint8)
    roi[:, 10:20] = GREEN
    roi[:, 80:90] = GREEN
    m = measure_bar_fill(roi, target_color=GREEN)
    assert m["fill_ratio"] == 0.2
    assert m["active_count"] == 20


def test_measure_bar_invalid_params():
    roi = _hbar(10)
    with pytest.raises(ValueError):
        measure_bar_fill(roi, target_color=GREEN, axis="diagonal")
    for t in (0, -0.1, 1.2):
        with pytest.raises(ValueError):
            measure_bar_fill(roi, target_color=GREEN, col_row_threshold=t)


@pytest.mark.parametrize(
    ("k", "expected"),
    [(0, 0.0), (62, 0.62), (25, 0.25), (100, 1.0)],
)
def test_vertical_bottom_up_exact_ratios(k, expected):
    m = measure_bar_fill(_vbar(k), target_color=BLUE, axis="vertical")
    assert m["fill_ratio"] == expected
    assert m["active_count"] == k
    json.dumps(m)


def test_vertical_top_drawn_uses_coverage_height():
    roi = np.full((100, 16, 3), TRACK, dtype=np.uint8)
    roi[:25, :] = BLUE  # top 25 rows filled -> coverage from topmost to bottom
    m = measure_bar_fill(roi, target_color=BLUE, axis="vertical")
    assert m["fill_ratio"] == 1.0
    assert m["active_count"] == 25


def test_read_bars_four_named_and_order():
    frame = np.full((400, 600, 3), (25, 25, 30), dtype=np.uint8)
    specs = [
        ("HP", (20, 20, 200, 16), 150, GREEN),
        ("MP", (20, 50, 200, 16), 80, (60, 175, 250)),
        ("EXP", (20, 80, 200, 10), 40, (230, 210, 60)),
        ("SkillCD", (300, 20, 40, 100), 0, GREEN),
    ]
    bars = []
    for name, (x, y, w, h), filled_w, col in specs:
        frame[y:y + h, x:x + filled_w] = col
        bar = {"name": name, "box": (x, y, w, h)}
        if col != GREEN:
            bar["color"] = col
        bars.append(bar)
    out = read_bars(frame, bars)
    assert [r["name"] for r in out] == ["HP", "MP", "EXP", "SkillCD"]
    assert all(r["ok"] and not r["clipped"] for r in out)
    expected = [0.75, 0.40, 0.20, 0.0]
    for r, exp in zip(out, expected):
        assert abs(r["fill_ratio"] - exp) < 0.02
    json.dumps(out)


def test_read_bars_custom_color_overrides_default():
    frame = np.full((100, 100, 3), TRACK, dtype=np.uint8)
    red = (220, 50, 50)
    frame[10:30, 10:64] = red  # 54 / 90 visible columns = 0.6
    out = read_bars(
        frame,
        [{"name": "red", "box": (10, 10, 100, 20), "color": red}],
        default_color=GREEN,
    )
    assert out[0]["ok"] and out[0]["fill_ratio"] == 0.6


def test_read_bars_partial_and_full_outside_and_bad_boxes():
    frame = np.full((100, 100, 3), TRACK, dtype=np.uint8)
    frame[10:30, 0:40] = GREEN  # visible part x=0..40 of box x=-10,w=100 fully colored in overlap? overlap w=90, fill 40/90
    out = read_bars(
        frame,
        [
            {"name": "partial", "box": (-10, 10, 100, 20)},
            {"name": "outside", "box": (9999, 0, 50, 20)},
            {"name": "zero", "box": (10, 10, 0, 20)},
            {"name": "nobox"},
        ],
    )
    assert out[0]["ok"] is True and out[0]["clipped"] is True
    assert out[0]["box_used"] == (0, 10, 90, 20)
    assert abs(out[0]["fill_ratio"] - round(40 / 90, 4)) < 1e-6
    assert out[1]["ok"] is False and out[1]["fill_ratio"] is None and out[1]["clipped"] is True
    assert out[1]["box_used"] == (0, 0, 0, 0)
    assert out[2]["ok"] is False and out[2]["reason"] == "non_positive_box"
    assert out[3]["ok"] is False and out[3]["reason"] == "missing_box" and out[3]["clipped"] is True
    json.dumps(out)


def test_read_bars_vertical_entry():
    frame = np.full((200, 100, 3), TRACK, dtype=np.uint8)
    frame[50:150, 20:40] = BLUE  # bottom 100 of box y=20,h=150 -> coverage 130/150? y 20..170, topmost 50 -> 120/150
    out = read_bars(
        frame,
        [{"name": "v", "box": (20, 20, 20, 150), "color": BLUE, "axis": "vertical"}],
    )
    assert out[0]["ok"] and abs(out[0]["fill_ratio"] - round(120 / 150, 4)) < 1e-6


def test_diff_basic_and_order_and_membership():
    prev = [
        {"name": "HP", "ok": True, "fill_ratio": 0.50},
        {"name": "MP", "ok": True, "fill_ratio": 0.62},
        {"name": "EXP", "fill_ratio": 0.10},  # ok omitted -> default True
        {"name": "Dead", "ok": False, "fill_ratio": 0.9},
        {"name": "OnlyPrev", "fill_ratio": 0.5},
    ]
    nxt = [
        {"name": "EXP", "ok": True, "fill_ratio": 0.20},
        {"name": "MP", "ok": True, "fill_ratio": 0.40},
        {"name": "HP", "ok": True, "fill_ratio": 0.51},
        {"name": "Dead", "ok": True, "fill_ratio": 0.1},
        {"name": "OnlyNext", "fill_ratio": 0.8},
    ]
    changes = diff_bar_fills(prev, nxt)
    by_name = {c["name"]: c for c in changes}
    assert set(by_name) == {"MP", "EXP"}
    assert by_name["MP"]["delta"] == -0.22 and by_name["MP"]["direction"] == "down"
    assert by_name["EXP"]["delta"] == 0.10 and by_name["EXP"]["direction"] == "up"
    assert [c["name"] for c in changes] == ["MP", "EXP"]
    json.dumps(changes)


def test_diff_threshold_zero_epsilon_and_negative():
    prev = [{"name": "MP", "fill_ratio": 0.10}]
    nxt = [{"name": "MP", "fill_ratio": 0.11}]
    assert diff_bar_fills(prev, nxt, threshold=0.0)[0]["direction"] == "up"
    # float boundary 0.03 - 0.01 handled with +1e-12 tolerance
    assert len(diff_bar_fills([{"name": "a", "fill_ratio": 0.01}], [{"name": "a", "fill_ratio": 0.03}], threshold=0.02)) == 1
    with pytest.raises(ValueError):
        diff_bar_fills(prev, nxt, threshold=-0.1)


def test_diff_duplicates_and_null_fill():
    prev = [
        {"name": "MP", "fill_ratio": 0.5},
        {"name": "MP", "fill_ratio": 0.5},
        {"name": "Null", "fill_ratio": None},
    ]
    nxt = [
        {"name": "MP", "fill_ratio": 0.2},
        {"name": "MP", "fill_ratio": 0.9},
        {"name": "Null", "fill_ratio": 0.4},
    ]
    changes = diff_bar_fills(prev, nxt)
    assert len(changes) == 1 and changes[0]["after"] == 0.2


def test_end_to_end_skill_mp_cost_simulation():
    canvas = np.full((120, 320, 3), (18, 20, 26), dtype=np.uint8)
    # HP bar at (10, 10, 200, 12): 80% fixed
    canvas[10:22, 10:170] = GREEN
    # MP bar at (10, 30, 200, 12): 62% -> 40%
    canvas[30:42, 10:134] = BLUE

    bars = [
        {"name": "HP", "box": (10, 10, 200, 12), "color": GREEN},
        {"name": "MP", "box": (10, 30, 200, 12), "color": BLUE},
    ]
    before = read_bars(canvas, bars)
    after_canvas = canvas.copy()
    after_canvas[30:42, :] = TRACK
    after_canvas[30:42, 10:90] = BLUE  # 80/200 = 40%
    after = read_bars(after_canvas, bars)
    changes = diff_bar_fills(before, after)
    assert [c["name"] for c in changes] == ["MP"]
    assert changes[0]["direction"] == "down"
    assert abs(changes[0]["delta"] - (-0.22)) < 0.02
    json.dumps(changes)
