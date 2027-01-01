"""roi_tracker 纯内存单元测试（全部图像 numpy 生成，零文件落盘、零外部依赖）。"""

from __future__ import annotations

import numpy as np

from neurocu.fovea_frame import estimate_global_shift
from neurocu.roi_tracker import (
    TrackTemplate,
    _r_int,
    _to_gray,
    box_center_from_top_left,
    draw_track_marker,
    extract_template,
    to_gray,
    track_target,
    update_template,
)


def _expect_value_error(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def _make_scene(dx: int = 14, dy: int = -10):
    rng = np.random.default_rng(20260101)
    prev = np.full((200, 260, 3), 120, dtype=np.uint8)
    patch = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    x0, y0 = 80, 100
    prev[y0 : y0 + 24, x0 : x0 + 24] = patch

    next_frame = np.full((200, 260, 3), 120, dtype=np.uint8)
    nx, ny = x0 + dx, y0 + dy
    next_frame[ny : ny + 24, nx : nx + 24] = patch

    center = box_center_from_top_left(x0, y0, 24, 24)
    template = extract_template(prev, center[0], center[1], 24, 24)
    true_center = (center[0] + dx, center[1] + dy)
    return prev, next_frame, patch, center, true_center, template


def _repo_image_files() -> set[str]:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    exts = {".png", ".jpg", ".jpeg"}
    return {
        str(p)
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    }


_IMAGES_AT_IMPORT = _repo_image_files()


def test_to_gray_supported_shapes_and_weights():
    rng = np.random.default_rng(1)
    base = rng.integers(0, 256, size=(8, 9, 3)).astype(np.float64)
    g3 = _to_gray(base)
    assert g3.dtype == np.float64 and g3.shape == (8, 9)
    expected = 0.299 * base[..., 0] + 0.587 * base[..., 1] + 0.114 * base[..., 2]
    assert np.allclose(g3, expected)
    assert np.allclose(_to_gray(base[..., :1]), base[..., 0])
    rgba = np.concatenate([base, np.full((8, 9, 1), 255.0)], axis=2)
    assert np.allclose(_to_gray(rgba), expected)
    g2 = np.ones((5, 6), dtype=np.uint8) * 7
    assert np.allclose(_to_gray(g2), 7.0)
    assert np.allclose(to_gray(g2), 7.0)


def test_to_gray_invalid_dimensions():
    for bad in (np.ones(10), np.ones((3, 4, 2)), np.ones((2, 3, 4, 3))):
        _expect_value_error(_to_gray, bad)


def test_box_center_and_rounding_helper():
    assert box_center_from_top_left(10, 20, 24, 24) == (22, 32)
    assert box_center_from_top_left(10, 20, 25, 27) == (22, 33)
    assert _r_int(2.5) == 3 and _r_int(3.5) == 4 and _r_int(-2.5) == -2


def test_extract_template_independent_copy():
    frame = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)
    t = extract_template(frame, 40, 30, 16, 20)
    assert isinstance(t, TrackTemplate) and t.label == ""
    assert t.patch.shape == (20, 16, 3)
    before = frame.copy()
    t.patch[:] = 0
    assert np.array_equal(frame, before)


def test_extract_template_edge_clamped():
    frame = np.random.default_rng(2).integers(0, 255, size=(40, 50, 3), dtype=np.uint8)
    t = extract_template(frame, 1, 2, 20, 18)
    assert t.patch.shape == (18, 20, 3)
    assert np.array_equal(t.patch, frame[0:18, 0:20])


def test_extract_template_small_request_and_tiny_frame():
    frame = np.ones((20, 20, 3), dtype=np.uint8)
    _expect_value_error(extract_template, frame, 10, 10, 3, 10)
    _expect_value_error(extract_template, frame, 10, 10, 10, 3)
    _expect_value_error(extract_template, np.ones((3, 20, 3), dtype=np.uint8), 10, 1, 10, 10)


def test_track_target_param_validation():
    prev, nxt, _, _, _, tmpl = _make_scene()
    _expect_value_error(track_target, prev, nxt, tmpl, metric="ncc", ego_shift=(0, 0))
    _expect_value_error(track_target, prev, nxt, tmpl, step=0, ego_shift=(0, 0))
    _expect_value_error(track_target, prev, nxt, tmpl, search_radius=-1, ego_shift=(0, 0))
    _expect_value_error(track_target, prev, nxt, tmpl, min_confidence=-0.01, ego_shift=(0, 0))
    _expect_value_error(track_target, prev, nxt, tmpl, min_confidence=1.01, ego_shift=(0, 0))
    _expect_value_error(track_target, prev, nxt, np.ones((3, 8, 3)), ego_shift=(0, 0))


def test_next_frame_smaller_than_template():
    prev = np.ones((60, 60, 3), dtype=np.uint8)
    small = np.ones((10, 30, 3), dtype=np.uint8)
    _expect_value_error(track_target, prev, small, np.ones((20, 20)), ego_shift=(0, 0))


def test_track_zncc_explicit_ego_exact():
    prev, nxt, _, center, true_center, tmpl = _make_scene(14, -10)
    res = track_target(
        prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(14, -10), metric="zncc"
    )
    assert res["found"] is True and res["lost"] is False
    assert res["center"] == true_center
    assert res["confidence"] > 0.99
    assert res["predicted_center"] == true_center
    assert res["top_left"] == (true_center[0] - 12, true_center[1] - 12)
    assert isinstance(res["center"][0], int) and isinstance(res["top_left"][0], int)


def test_track_sad_explicit_ego_exact():
    prev, nxt, _, center, true_center, tmpl = _make_scene(14, -10)
    res = track_target(
        prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(14, -10), metric="sad"
    )
    assert res["found"] is True and res["center"] == true_center
    assert res["confidence"] > 0.99
    assert res["metric"] == "sad"


def test_track_accepts_raw_ndarray_template_and_default_anchor():
    prev, nxt, patch, _, true_center, _ = _make_scene(6, 4)
    # 默认 anchor 为图中心；这里目标原中心为 (92, 112)，改用全帧中心放目标的场景
    base = np.full((200, 260, 3), 90, dtype=np.uint8)
    b_prev = base.copy()
    b_prev[88:112, 118:142] = patch
    b_next = base.copy()
    b_next[92:116, 124:148] = patch
    res = track_target(b_prev, b_next, patch, ego_shift=(6, 4), search_radius=8)
    # 图中心 (130, 100) 正好是目标中心 (130, 100)
    assert res["center"] == (130 + 6, 100 + 4)
    assert res["predicted_center"] == (136, 104)
    assert true_center is not None


def test_candidate_zero_offset_and_dedup():
    prev, nxt, _, center, _, tmpl = _make_scene(0, 0)
    r0 = track_target(prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(0, 0), search_radius=0)
    assert r0["candidates_evaluated"] == 1 and r0["center"] == center
    r5 = track_target(prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(0, 0), search_radius=5, step=4)
    # offsets = sorted(set(range(-5, 6, 4)) | {0}) = {-5, -1, 0, 3} -> 4x4 = 16 个去重候选
    assert r5["candidates_evaluated"] == 16
    r5b = track_target(prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(0, 0), search_radius=5, step=4)
    assert r5 == r5b


def test_ego_prior_value_with_and_without():
    prev, nxt, _, center, true_center, tmpl = _make_scene(36, 0)
    no_ego = track_target(
        prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(0, 0), search_radius=16, metric="zncc"
    )
    dist_no = float(np.hypot(no_ego["center"][0] - true_center[0], no_ego["center"][1] - true_center[1]))
    assert (not no_ego["found"]) or dist_no > 10

    with_ego = track_target(
        prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(36, 0), search_radius=16, metric="zncc"
    )
    dist_with = float(np.hypot(with_ego["center"][0] - true_center[0], with_ego["center"][1] - true_center[1]))
    assert with_ego["found"] is True and dist_with <= 2
    assert with_ego["predicted_center"] == true_center


def test_illumination_zncc_robust_vs_sad():
    prev, _, patch, center, _, tmpl = _make_scene(0, 0)
    dx, dy = 6, -4
    lit = np.clip(patch.astype(np.float64) * 0.55 + 12, 0, 255).astype(np.uint8)
    nxt = np.full((200, 260, 3), 120, dtype=np.uint8)
    x0, y0 = 80 + dx, 100 + dy
    nxt[y0 : y0 + 24, x0 : x0 + 24] = lit

    rz = track_target(prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(dx, dy), metric="zncc")
    rs = track_target(prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(dx, dy), metric="sad")
    err_z = float(np.hypot(rz["center"][0] - (center[0] + dx), rz["center"][1] - (center[1] + dy)))
    assert err_z <= 1 and rz["confidence"] > 0.95
    assert rs["confidence"] < rz["confidence"] - 0.2


def test_occlusion_lost_and_red_marker():
    prev, _, _, center, _, tmpl = _make_scene(0, 0)
    occluded = np.full((200, 260, 3), 128, dtype=np.uint8)
    occluded[:, :] = 128
    prev_gray = np.full((200, 260, 3), 128, dtype=np.uint8)
    prev_gray[100:124, 80:104] = tmpl.patch
    res = track_target(
        prev_gray, occluded, tmpl, anchor_prev_center=center, ego_shift=(0, 0), metric="zncc"
    )
    assert res["found"] is False and res["lost"] is True

    before = occluded.copy()
    marked = draw_track_marker(occluded, res)
    assert np.array_equal(occluded, before)
    assert marked is not occluded
    tx, ty = res["top_left"]
    assert tuple(int(v) for v in marked[ty, tx]) == (255, 40, 40)
    assert tuple(int(v) for v in marked[ty, tx + 1]) == (255, 40, 40)


def test_uniform_template_zero_confidence():
    frame = np.random.default_rng(7).integers(0, 256, size=(120, 140, 3), dtype=np.uint8)
    uniform = np.full((16, 16, 3), 200, dtype=np.uint8)
    res = track_target(frame, frame, uniform, ego_shift=(0, 0), search_radius=10, metric="zncc")
    assert res["confidence"] == 0.0 and res["found"] is False and res["lost"] is True


def test_two_distant_identical_targets_ambiguous():
    rng = np.random.default_rng(99)
    patch = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
    img = np.full((140, 200, 3), 110, dtype=np.uint8)
    img[60:80, 20:40] = patch
    img[60:80, 100:120] = patch
    res = track_target(
        img,
        img,
        patch,
        anchor_prev_center=(70, 70),
        ego_shift=(0, 0),
        search_radius=40,
        step=2,
        metric="zncc",
    )
    assert res["found"] is True
    assert res["confidence"] > 0.99 and res["runner_up_confidence"] > 0.99
    assert res["ambiguity_margin"] < 0.08 and res["ambiguous"] is True


def test_close_second_peak_excluded_not_ambiguous():
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(140, 200, 3), dtype=np.uint8)
    patch = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    img[60:84, 40:64] = patch
    img[60:84, 44:68] = patch  # 第二处距最佳左上角仅 4px (< max(2, 24//3)=8)
    res = track_target(
        img,
        img,
        patch,
        anchor_prev_center=(56, 72),
        ego_shift=(0, 0),
        search_radius=20,
        step=1,
        metric="zncc",
    )
    assert res["found"] is True and res["top_left"] == (44, 60)
    assert res["runner_up_confidence"] < 0.5 and res["ambiguous"] is False


def test_ambiguity_margin_threshold_boundary():
    # runner_up 与 best 接近但 margin >= threshold 时不判歧义
    prev, nxt, _, center, _, tmpl = _make_scene(14, -10)
    res = track_target(
        prev,
        nxt,
        tmpl,
        anchor_prev_center=center,
        ego_shift=(14, -10),
        ambiguity_margin_threshold=0.0,
    )
    assert res["ambiguous"] is False


def test_update_template_alpha_zero_and_immutable():
    old = np.full((10, 10, 3), 50, dtype=np.uint8)
    nxt = np.full((30, 30, 3), 200, dtype=np.uint8)
    out = update_template(old, nxt, {"found": True, "ambiguous": False, "top_left": (2, 2)}, alpha=0.0)
    assert np.array_equal(out, old) and out is not old
    out[:] = 0
    assert np.all(old == 50)


def test_update_template_skips_lost_and_ambiguous():
    old = np.full((10, 10, 3), 50, dtype=np.uint8)
    nxt = np.full((30, 30, 3), 200, dtype=np.uint8)
    out_lost = update_template(old, nxt, {"found": False, "ambiguous": False, "top_left": (2, 2)}, alpha=0.5)
    out_amb = update_template(old, nxt, {"found": True, "ambiguous": True, "top_left": (2, 2)}, alpha=0.5)
    assert np.array_equal(out_lost, old) and np.array_equal(out_amb, old)


def test_update_template_blends_dtype_and_bounds():
    old = np.full((10, 10, 3), 50, dtype=np.uint8)
    nxt = np.full((30, 30, 3), 201, dtype=np.uint8)
    res = {"found": True, "ambiguous": False, "top_left": (3, 4)}
    out = update_template(old, nxt, res, alpha=0.5)
    expected = np.clip(0.5 * old + 0.5 * np.full_like(old, 201), 0, 255).astype(np.uint8)
    assert out.dtype == old.dtype and np.array_equal(out, expected)
    assert np.all(out == 125)

    oob = update_template(old, nxt, {"found": True, "ambiguous": False, "top_left": (25, 25)}, alpha=0.5)
    assert np.array_equal(oob, old)
    _expect_value_error(update_template, old, nxt, res, alpha=-0.1)
    _expect_value_error(update_template, old, nxt, res, alpha=1.2)


def test_auto_ego_true_estimates_shift():
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(160, 200, 3), dtype=np.uint8)
    nxt = np.roll(img, (-8, 12), axis=(0, 1))
    est = estimate_global_shift(img, nxt, max_shift=24, step=2)
    assert est["best_dx"] == 12 and est["best_dy"] == -8

    anchor = (100.0, 80.0)
    res = track_target(img, nxt, TrackTemplate(patch=img[68:92, 88:112].copy()), anchor_prev_center=anchor, auto_ego=True, ego_shift=None, search_radius=12, step=2)
    # 目标中心原 (100, 80)，随自运动平移 (12, -8) 到 (112, 72)
    assert res["predicted_center"] == (112, 72)
    assert res["found"] is True and res["center"] == (112, 72)


def test_auto_ego_false_uses_anchor_only():
    prev, nxt, _, center, _, tmpl = _make_scene(0, 0)
    res = track_target(prev, nxt, tmpl, anchor_prev_center=center, ego_shift=None, auto_ego=False, search_radius=4)
    assert res["predicted_center"] == center


def test_result_json_serializable_all_fields():
    import json

    prev, nxt, _, center, _, tmpl = _make_scene(14, -10)
    for metric in ("zncc", "sad"):
        res = track_target(prev, nxt, tmpl, anchor_prev_center=center, ego_shift=(14, -10), metric=metric)
        s = json.dumps(res)
        assert isinstance(s, str)
        expected_keys = {
            "found", "lost", "center", "top_left", "predicted_center",
            "confidence", "runner_up_confidence", "ambiguity_margin", "ambiguous",
            "metric", "search_radius", "candidates_evaluated",
        }
        assert set(res.keys()) == expected_keys
        assert res["confidence"] == round(res["confidence"], 4)
        assert res["ambiguity_margin"] == round(res["ambiguity_margin"], 4)


def test_draw_track_marker_found_color_and_thickness():
    frame = np.zeros((60, 60, 3), dtype=np.uint8)
    before = frame.copy()
    tr = {"found": True, "top_left": (10, 12), "center": (22, 24)}
    marked = draw_track_marker(frame, tr, color=(0, 255, 0))
    assert np.array_equal(frame, before)
    assert tuple(int(v) for v in marked[12, 10]) == (0, 255, 0)
    assert tuple(int(v) for v in marked[13, 11]) == (0, 255, 0)  # 2px 边框厚度
    assert tuple(int(v) for v in marked[22, 22]) == (0, 0, 0)  # 内部未涂色
    # 部分出界不抛异常且安全裁剪
    out_oob = draw_track_marker(frame, {"found": False, "top_left": (-8, -6), "center": (4, 4)})
    assert out_oob.shape == frame.shape


def test_draw_track_marker_grayscale_input():
    gray = np.zeros((40, 40), dtype=np.uint8)
    tr = {"found": False, "top_left": (5, 5), "center": (15, 15)}
    marked = draw_track_marker(gray, tr)
    assert marked.ndim == 2 and marked[5, 5] > 0 and gray[5, 5] == 0


def test_module_ast_whitelist_and_no_images_written():
    import ast
    from pathlib import Path

    allowed = {"__future__", "math", "dataclasses", "typing", "numpy", "neurocu"}
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/neurocu/roi_tracker.py", "tests/test_roi_tracker.py"):
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in allowed
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] in allowed

    src_mod = (root / "src/neurocu/roi_tracker.py").read_text(encoding="utf-8")
    for token in ("sub" + "process", "soc" + "ket", "pyauto" + "gui", "cty" + "pes"):
        assert token not in src_mod

    assert _repo_image_files() == _IMAGES_AT_IMPORT
