"""tests for neurocu.fovea_frame —— 全部内存 numpy 构造，零截图/零图片落盘。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neurocu.fovea_frame import (
    _as_float_gray,
    diff_change_regions,
    estimate_global_shift,
    fovea_crop,
    thumbnail_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "src" / "neurocu" / "fovea_frame.py"


def _list_image_files() -> set[str]:
    out: set[str] = set()
    for p in REPO_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            out.add(str(p))
    return out


# ---------------------------------------------------------------- thumbnail


def test_thumbnail_1080p_to_480():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[10:20, 30:40] = (10, 200, 255)
    thumb, scale = thumbnail_frame(frame, max_side=480)
    assert thumb.shape == (270, 480, 3)
    assert scale == 480 / 1920 == 0.25
    assert thumb.dtype == np.uint8
    ys = (np.arange(270) * (1080 / 270)).astype(int)
    xs = (np.arange(480) * (1920 / 480)).astype(int)
    assert np.array_equal(thumb, frame[ys][:, xs])


def test_thumbnail_small_not_enlarged_copy():
    frame = np.arange(200 * 300, dtype=np.float32).reshape(200, 300)
    thumb, scale = thumbnail_frame(frame, max_side=512)
    assert thumb.shape == (200, 300)
    assert scale == 1.0
    assert thumb is not frame
    assert np.array_equal(thumb, frame)
    assert thumb.dtype == np.float32


def test_thumbnail_tall_portrait_exact_long_side():
    frame = np.zeros((2000, 1000, 4), dtype=np.uint8)
    thumb, scale = thumbnail_frame(frame, max_side=500)
    assert thumb.shape[0] == 500
    assert thumb.shape[1] == max(1, int(round(1000 * 500 / 2000)))
    assert scale == thumb.shape[1] / 1000
    assert thumb.shape[2] == 4


# ---------------------------------------------------------------- fovea_crop


def test_fovea_crop_center_and_pixels():
    rng = np.random.default_rng(123)
    frame = rng.integers(0, 256, size=(800, 1000, 3), dtype=np.uint8)
    crop, (x0, y0) = fovea_crop(frame, 500, 400, 100, 80)
    assert (x0, y0) == (450, 360)
    assert crop.shape == (80, 100, 3)
    assert crop.dtype == np.uint8
    assert np.array_equal(crop, frame[y0 : y0 + 80, x0 : x0 + 100])


def test_fovea_crop_clamp_top_left_and_bottom_right():
    frame = np.arange(100 * 200).reshape(100, 200)
    crop, (x0, y0) = fovea_crop(frame, 5, 3, 50, 40)
    assert (x0, y0) == (0, 0)
    assert crop.shape == (40, 50)
    assert np.array_equal(crop, frame[0:40, 0:50])

    crop2, (x1, y1) = fovea_crop(frame, 199, 99, 50, 40)
    assert (x1, y1) == (200 - 50, 100 - 40)
    assert crop2.shape == (40, 50)
    assert np.array_equal(crop2, frame[y1 : y1 + 40, x1 : x1 + 50])


def test_fovea_crop_oversized_roi_shrinks_to_frame():
    frame = np.ones((120, 160), dtype=np.uint8)
    crop, (x0, y0) = fovea_crop(frame, 80, 60, 5000, 5000)
    assert crop.shape == (120, 160)
    assert (x0, y0) == (0, 0)
    crop_w, _ = fovea_crop(frame, 80, 60, 5000, 30)
    assert crop_w.shape == (30, 160)


# ---------------------------------------------------------------- diff_change_regions


def test_diff_zero_change_and_shape_mismatch():
    frame = np.full((100, 128, 3), 50, dtype=np.uint8)
    res = diff_change_regions(frame, frame.copy())
    assert res["regions"] == []
    assert res["changed_ratio"] == 0.0
    assert res["grid"] == (8, 7)
    assert res["global_mean_abs_diff"] == 0.0
    with pytest.raises(ValueError):
        diff_change_regions(frame, np.zeros((64, 128, 3), dtype=np.uint8))


def test_diff_merged_region_covers_all_changed_pixels():
    prev = np.zeros((96, 160), dtype=np.uint8)
    nxt = prev.copy()
    nxt[40:56, 100:116] = 255
    res = diff_change_regions(prev, nxt, cell=16, threshold=25.0)
    assert len(res["regions"]) == 1
    reg = res["regions"][0]
    x0, y0, w, h = reg["box"]
    diff_mask = np.abs(nxt.astype(int) - prev.astype(int)) > 0
    ys, xs = np.nonzero(diff_mask)
    assert (xs >= x0).all() and (xs < x0 + w).all()
    assert (ys >= y0).all() and (ys < y0 + h).all()
    assert reg["changed_cells"] == 4  # 2x2 连通格
    assert reg["center"] == (x0 + w / 2, y0 + h / 2)
    assert reg["mean_diff"] > 0
    assert res["changed_ratio"] == round(4 / (6 * 10), 4)


def test_diff_two_distant_regions_sorted_by_y0_x0():
    prev = np.zeros((120, 160), dtype=np.uint8)
    nxt = prev.copy()
    # 后画的在左上，先画的在右下，用于检验 (y0, x0) 排序
    nxt[80:96, 110:126] = 200
    nxt[10:20, 20:30] = 150
    res = diff_change_regions(prev, nxt, cell=16, threshold=25.0)
    assert len(res["regions"]) == 2
    boxes = [r["box"] for r in res["regions"]]
    assert boxes[0][1] < boxes[1][1] or (
        boxes[0][1] == boxes[1][1] and boxes[0][0] < boxes[1][0]
    )
    for reg in res["regions"]:
        assert reg["changed_cells"] >= 1


# ---------------------------------------------------------------- _as_float_gray


def test_as_float_gray_weighted_rgb_and_rgba():
    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    rgb[..., 0] = 100
    rgb[..., 1] = 150
    rgb[..., 2] = 200
    g = _as_float_gray(rgb)
    expected = 0.299 * 100 + 0.587 * 150 + 0.114 * 200
    assert np.allclose(g, expected)
    rgba = np.dstack([rgb, np.full((4, 5), 255, dtype=np.uint8)])
    assert np.allclose(_as_float_gray(rgba), expected)


# ---------------------------------------------------------------- estimate_global_shift


def test_global_shift_direction_dx_neg8_dy_pos12():
    rng = np.random.default_rng(123)
    prev = rng.integers(0, 256, size=(240, 320), dtype=np.uint8)
    nxt = np.roll(prev, (12, -8), axis=(0, 1))
    res = estimate_global_shift(prev, nxt, max_shift=32, step=1)
    assert res["best_dx"] == -8 and res["best_dy"] == 12
    assert res["self_motion_dominated"] is True
    assert res["self_motion_score"] >= 0.95
    assert res["best_sad"] == 0.0
    assert res["zero_sad"] > 0


@pytest.mark.parametrize("dy,dx", [(-8, 12), (6, -4), (-12, -6)])
def test_global_shift_rgb_and_even_step2(dy, dx):
    rng = np.random.default_rng(123)
    base = rng.integers(0, 256, size=(240, 320), dtype=np.uint8)
    prev = np.stack([base, base[::-1], np.roll(base, 3, axis=1)], axis=-1)
    nxt = np.roll(prev, (dy, dx), axis=(0, 1))
    res = estimate_global_shift(prev, nxt, max_shift=32, step=2)
    assert (res["best_dx"], res["best_dy"]) == (dx, dy)
    assert res["self_motion_dominated"] is True
    assert res["self_motion_score"] == pytest.approx(1.0, abs=1e-3)


def test_global_shift_local_target_motion_not_dominated():
    rng = np.random.default_rng(123)
    prev = rng.integers(0, 256, size=(240, 320), dtype=np.uint8)
    nxt = prev.copy()
    nxt[50:70, 60:80] = 255
    res = estimate_global_shift(prev, nxt, max_shift=32, step=1)
    assert res["self_motion_dominated"] is False
    assert res["self_motion_score"] < 0.1
    assert (res["best_dx"], res["best_dy"]) == (0, 0)


def test_global_shift_zero_change():
    rng = np.random.default_rng(123)
    prev = rng.random((120, 160)) * 255.0
    res = estimate_global_shift(prev, prev.copy(), max_shift=16, step=2)
    assert res["zero_sad"] == 0.0
    assert res["best_sad"] == 0.0
    assert res["best_dx"] == 0 and res["best_dy"] == 0
    assert res["self_motion_score"] == 0.0
    assert res["self_motion_dominated"] is False


def test_global_shift_too_small_raises():
    prev = np.zeros((64, 120), dtype=np.uint8)
    with pytest.raises(ValueError):
        estimate_global_shift(prev, prev.copy(), max_shift=32)
    with pytest.raises(ValueError):
        estimate_global_shift(prev, np.zeros((64, 121), dtype=np.uint8))


# ---------------------------------------------------------------- purity & no image files


def test_source_purity_and_zero_image_files_on_disk():
    src = MODULE_PATH.read_text(encoding="utf-8")
    for forbidden in (
        "screen_capture",
        "ImageGrab",
        "pyautogui",
        "mss",
        "win32gui",
        "ctypes",
        "PIL",
        "imwrite",
        "imsave",
        "screenshot",
    ):
        assert forbidden not in src, f"模块源码包含禁用标识: {forbidden}"

    # 校验模块 import 只用 numpy 与标准库
    import ast

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in ("numpy", "__future__", "collections")
        elif isinstance(node, ast.ImportFrom):
            assert node.module is None or node.module.split(".")[0] in (
                "numpy",
                "__future__",
                "collections",
            )

    before = _list_image_files()
    # 再跑一轮核心函数，确认不产生任何图片文件
    rng = np.random.default_rng(123)
    arr = rng.integers(0, 255, size=(200, 260, 3), dtype=np.uint8)
    thumb, _ = thumbnail_frame(arr, 128)
    fovea_crop(arr, 10, 10, 50, 50)
    diff_change_regions(arr, np.roll(arr, (4, 6), axis=(0, 1)))
    estimate_global_shift(arr, np.roll(arr, (4, 6), axis=(0, 1)), step=2)
    after = _list_image_files()
    assert after == before
    assert after - before == set()
