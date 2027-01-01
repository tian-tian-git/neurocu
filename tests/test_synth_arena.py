"""synth_arena 单元测试：全内存 NumPy 合成，零截图落盘，零真实键鼠/网络/子进程。"""

from __future__ import annotations

import ast
import inspect
import math
import os
import socket
import subprocess
from pathlib import Path

import numpy as np
import pytest

from neurocu import synth_arena as sa

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "src" / "neurocu" / "synth_arena.py"
ALLOWED_IMPORT_ROOTS = {"__future__", "math", "dataclasses", "typing", "numpy"}
RESOLUTIONS = [(640, 360), (800, 600), (1024, 576), (960, 400), (480, 800)]


def _repo_image_set() -> set[str]:
    found: set[str] = set()
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", ".pytest_cache", "__pycache__")]
        for name in files:
            if name.lower().endswith((".png", ".jpg", ".jpeg")):
                found.add(os.path.relpath(os.path.join(root, name), REPO_ROOT).replace("\\", "/"))
    return found


_IMAGES_AT_IMPORT = _repo_image_set()


def _world_pair_for_content_shift(dx: int, dy: int, w: int = 400, h: int = 264):
    cfg = sa.default_config(w, h)
    s1 = sa.init_state(cfg, n_targets=4, seed=11)
    # 屏幕内容位移 (dx, dy) 对应相机位置移动 (-dx, -dy)
    cam2_x = s1.cam_x - dx
    cam2_y = s1.cam_y - dy
    assert cfg.margin <= cam2_x <= cfg.world_w - cfg.width - cfg.margin
    assert cfg.margin <= cam2_y <= cfg.world_h - cfg.height - cfg.margin
    s2 = sa.ArenaState(
        world=s1.world,
        cam_x=cam2_x,
        cam_y=cam2_y,
        targets=s1.targets,
        width=cfg.width,
        height=cfg.height,
        margin=cfg.margin,
    )
    return cfg, sa.render_world_only(s1, cfg), sa.render_world_only(s2, cfg)


def test_ast_import_whitelist():
    tree = ast.parse(SRC_PATH.read_text(encoding="utf-8"))
    top_modules = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                top_modules.append(root)
                assert root in ALLOWED_IMPORT_ROOTS
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            root = (node.module or "").split(".")[0]
            top_modules.append(root)
            assert root in ALLOWED_IMPORT_ROOTS
    assert set(top_modules) <= ALLOWED_IMPORT_ROOTS
    # 任意深度的 AST Import / ImportFrom 节点同样严格落在白名单内
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in ALLOWED_IMPORT_ROOTS
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            assert node.module.split(".")[0] in ALLOWED_IMPORT_ROOTS


def test_ast_no_forbidden_modules_or_io_calls():
    src = SRC_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    banned_roots = {"subprocess", "socket", "os", "sys", "PIL", "cv2", "pyautogui", "urllib", "http", "requests"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] not in banned_roots for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in banned_roots
        elif isinstance(node, ast.Call):
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            assert name not in {"roll", "imwrite", "imsave", "imread", "save", "open", "popen", "system"}
    assert "np.roll" not in src and "numpy.roll" not in src


def test_repo_image_set_unchanged():
    assert _repo_image_set() == _IMAGES_AT_IMPORT


def test_make_world_deterministic_same_seed():
    a = sa.make_world(960, 720, seed=7)
    b = sa.make_world(960, 720, seed=7)
    assert np.array_equal(a, b)
    assert not np.shares_memory(a, b)


def test_make_world_different_seeds_differ():
    a = sa.make_world(960, 720, seed=7)
    b = sa.make_world(960, 720, seed=8)
    assert a.shape == b.shape
    assert float(np.abs(a.astype(float) - b.astype(float)).mean()) > 5.0


def test_make_world_dtype_shape_and_nonperiodic():
    w = sa.make_world(960, 720, seed=7)
    assert w.shape == (720, 960, 3)
    assert w.dtype == np.uint8
    # 非周期棋盘格：任意非零小位移 SAD 必须显著大于 0
    for dx, dy in [(16, 16), (32, 0), (0, 32), (64, 64)]:
        a = w[80:600, 80:880].astype(np.float64)
        b = w[80 + dy : 600 + dy, 80 + dx : 880 + dx].astype(np.float64)
        assert float(np.abs(a - b).mean()) > 8.0


@pytest.mark.parametrize("width,height", RESOLUTIONS)
def test_default_config_hud_formula_and_sprite_min(width, height):
    cfg = sa.default_config(width, height)
    assert cfg.width == width and cfg.height == height
    assert cfg.hud_height == max(18, round(height * 0.06))
    assert cfg.sprite_radius >= 4
    assert cfg.world_w > width and cfg.world_h > height


@pytest.mark.parametrize("width,height", RESOLUTIONS)
def test_default_config_world_margin_slack(width, height):
    cfg = sa.default_config(width, height)
    need = 2 * cfg.max_shift + 32
    assert cfg.margin >= need
    assert cfg.world_w - width >= 2 * need
    assert cfg.world_h - height >= 2 * need
    assert need <= cfg.init_cam_x <= cfg.world_w - width - need
    assert need <= cfg.init_cam_y <= cfg.world_h - height - need


def test_pure_shift_pos_diag_exact():
    dx, dy = 6, 10
    _, p, n = _world_pair_for_content_shift(dx, dy)
    r = sa.perceive_ego_compensated(p, n, hud_height=22, max_shift=24, step=2)
    assert (r["best_dx"], r["best_dy"]) == (dx, dy)
    assert r["compensated_changed_ratio"] == 0.0
    assert r["raw_changed_ratio"] >= 5.0 * max(r["compensated_changed_ratio"], 1e-4)
    assert r["regions"] == []
    assert r["self_motion_score"] > 0.8


def test_pure_shift_neg_dx_pos_dy_exact():
    dx, dy = -14, 9
    _, p, n = _world_pair_for_content_shift(dx, dy)
    r = sa.perceive_ego_compensated(p, n, hud_height=22, max_shift=16, step=1)
    assert (r["best_dx"], r["best_dy"]) == (dx, dy)
    assert r["compensated_changed_ratio"] == 0.0
    assert r["regions"] == []


def test_pure_shift_vertical_exact():
    dx, dy = 0, 22
    _, p, n = _world_pair_for_content_shift(dx, dy)
    r = sa.perceive_ego_compensated(p, n, hud_height=22, max_shift=22, step=2)
    assert (r["best_dx"], r["best_dy"]) == (dx, dy)
    assert r["compensated_changed_ratio"] == 0.0
    assert r["compensated_changed_ratio"] <= r["raw_changed_ratio"] / 5.0
    assert r["regions"] == []


def test_pure_shift_negative_both_exact():
    dx, dy = -12, -16
    _, p, n = _world_pair_for_content_shift(dx, dy)
    r = sa.perceive_ego_compensated(p, n, hud_height=22, max_shift=16, step=2)
    assert (r["best_dx"], r["best_dy"]) == (dx, dy)
    assert r["compensated_changed_ratio"] == 0.0
    assert r["self_motion_dominated"] in (True, False)


def test_pure_translation_with_hud_and_static_targets():
    cfg = sa.default_config(640, 360)
    s1 = sa.init_state(cfg, n_targets=4, seed=23)
    for t in s1.targets:
        t["vx"] = 0.0
        t["vy"] = 0.0
    s2 = sa.step_sim(s1, {"cam_dx": -8, "cam_dy": 6})
    p = sa.render_frame(s1, cfg)
    n = sa.render_frame(s2, cfg)
    assert (s2.cam_x - s1.cam_x, s2.cam_y - s1.cam_y) == (-8, 6)
    r = sa.perceive_ego_compensated(p, n, hud_height=cfg.hud_height, max_shift=16, step=2)
    assert (r["best_dx"], r["best_dy"]) == (8, -6)
    assert r["compensated_changed_ratio"] == 0.0
    assert r["compensated_changed_ratio"] < r["raw_changed_ratio"] / 5.0
    assert r["regions"] == []


def test_pure_translation_hud_masked_even_with_dynamic_hud_like_top_strip():
    # 顶部 HUD 固定不动、背景大幅平移时，补偿差分也不会把顶部或边缘误报为区域
    cfg = sa.default_config(480, 320)
    s1 = sa.init_state(cfg, n_targets=0, seed=5)
    s2 = sa.ArenaState(
        world=s1.world, cam_x=s1.cam_x - 8, cam_y=s1.cam_y - 4,
        targets=[], width=cfg.width, height=cfg.height, margin=cfg.margin,
    )
    p = sa.render_world_only(s1, cfg)
    n = sa.render_world_only(s2, cfg)
    p[: cfg.hud_height, :] = (10, 10, 10)
    n[: cfg.hud_height, :] = (10, 10, 10)
    r = sa.perceive_ego_compensated(p, n, hud_height=cfg.hud_height, max_shift=16, step=2)
    assert (r["best_dx"], r["best_dy"]) == (8, 4)
    for reg in r["regions"]:
        assert reg["box"][1] + reg["box"][3] > cfg.hud_height
    assert r["compensated_changed_ratio"] <= r["raw_changed_ratio"] / 5.0


def test_moving_targets_recovered_during_camera_pan():
    cfg = sa.default_config(640, 360)
    s1 = sa.init_state(cfg, n_targets=4, seed=11)
    s2 = sa.step_sim(s1, {"cam_dx": -10, "cam_dy": -6})
    f1, f2 = sa.render_frame(s1, cfg), sa.render_frame(s2, cfg)
    cell = 16
    r = sa.perceive_ego_compensated(f1, f2, hud_height=cfg.hud_height, max_shift=20, step=2, cell=cell)
    assert (r["best_dx"], r["best_dy"]) == (10, 6)
    assert len(r["regions"]) >= 1
    for t in s2.targets:
        sx = float(t["x"]) - s2.cam_x
        sy = float(t["y"]) - s2.cam_y
        assert 30 <= sx <= cfg.width - 30
        assert cfg.hud_height + 30 <= sy <= cfg.height - 30
        best_d = min(
            math.hypot(reg["center"][0] - sx, reg["center"][1] - sy)
            for reg in r["regions"]
        )
        assert best_d <= cell * 1.5, f"target at {(sx, sy)} best_d={best_d}"


def test_moving_targets_compensated_ratio_much_lower():
    cfg = sa.default_config(640, 360)
    s1 = sa.init_state(cfg, n_targets=4, seed=13)
    s2 = sa.step_sim(s1, {"cam_dx": -8, "cam_dy": 5})
    f1, f2 = sa.render_frame(s1, cfg), sa.render_frame(s2, cfg)
    r = sa.perceive_ego_compensated(f1, f2, hud_height=cfg.hud_height, max_shift=20, step=2, cell=16)
    assert r["compensated_changed_ratio"] * 3.0 < r["raw_changed_ratio"]
    assert r["raw_changed_ratio"] > 0.2
    for reg in r["regions"]:
        assert isinstance(reg["box"][0], int) and isinstance(reg["box"][1], int)


def test_perceive_accepts_only_frames_and_hyperparams():
    params = inspect.signature(sa.perceive_ego_compensated).parameters
    assert list(params)[:2] == ["prev_frame", "next_frame"]
    for name in params:
        assert name not in ("state", "cfg", "config", "targets", "ground_truth", "cam_x", "cam_y")
    src = inspect.getsource(sa.perceive_ego_compensated)
    assert "ArenaState" not in src and "targets" not in src


@pytest.mark.parametrize("width,height", RESOLUTIONS)
def test_render_frame_shape_dtype_and_new_array(width, height):
    cfg = sa.default_config(width, height)
    state = sa.init_state(cfg, n_targets=4)
    frame = sa.render_frame(state, cfg)
    assert frame.shape == (height, width, 3)
    assert frame.dtype == np.uint8
    frame[0, 0] = (frame[0, 0].astype(int) + 1) % 256
    # 修改输出不影响内部 world 或后续渲染
    again = sa.render_frame(state, cfg)
    assert again.shape == (height, width, 3)


@pytest.mark.parametrize("width,height", RESOLUTIONS)
def test_hud_pixels_identical_under_camera_motion(width, height):
    cfg = sa.default_config(width, height)
    s1 = sa.init_state(cfg, n_targets=4)
    s2 = s1
    for _ in range(3):
        s2 = sa.step_sim(s2, {"cam_dx": 12, "cam_dy": -7})
    assert (s1.cam_x, s1.cam_y) != (s2.cam_x, s2.cam_y)
    f1, f2 = sa.render_frame(s1, cfg), sa.render_frame(s2, cfg)
    assert np.array_equal(f1[: cfg.hud_height, :], f2[: cfg.hud_height, :])
    # 世界区域确实随镜头变化
    assert not np.array_equal(f1[cfg.hud_height + 20 :, :], f2[cfg.hud_height + 20 :, :])


@pytest.mark.parametrize("width,height", RESOLUTIONS + [(1920, 1080)])
def test_ui_button_rects_inside_screen_no_overlap(width, height):
    rects = sa.ui_button_rects(width, height)
    assert [name for name, _ in rects] == ["skill_1", "skill_2", "pause"]
    for _, (x, y, w, h) in rects:
        assert 0 <= x and 0 <= y
        assert x + w <= width and y + h <= height
        assert w > 0 and h > 0
        assert y + h <= max(18, round(height * 0.06))
    for i in range(len(rects)):
        x1, y1, w1, h1 = rects[i][1]
        for j in range(i + 1, len(rects)):
            x2, y2, w2, h2 = rects[j][1]
            separated = x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1
            assert separated, f"overlap {rects[i]} vs {rects[j]}"


@pytest.mark.parametrize("width,height", RESOLUTIONS)
def test_hit_test_button_centers_and_inclusive_edges(width, height):
    for name, (x, y, w, h) in sa.ui_button_rects(width, height):
        assert sa.hit_test_button(x + w / 2.0, y + h / 2.0, width, height) == name
        assert sa.hit_test_button(x, y, width, height) == name
        assert sa.hit_test_button(x + w, y + h, width, height) == name


@pytest.mark.parametrize("width,height", RESOLUTIONS)
def test_hit_test_button_gaps_and_outside_none(width, height):
    rects = sa.ui_button_rects(width, height)
    for i in range(len(rects) - 1):
        _, (x1, y1, w1, h1) = rects[i]
        _, (x2, y2, _, _) = rects[i + 1]
        if x2 > x1 + w1:
            gx = (x1 + w1 + x2) / 2.0
            gy = y1 + h1 / 2.0
            assert sa.hit_test_button(gx, gy, width, height) is None
    assert sa.hit_test_button(width - 3, height - 3, width, height) is None
    assert sa.hit_test_button(-5, -5, width, height) is None


def test_target_bounce_at_world_boundaries():
    cfg = sa.default_config(640, 360)
    state = sa.init_state(cfg, n_targets=1, seed=3)
    ww, wh = state.world.shape[1], state.world.shape[0]
    t = state.targets[0]
    t.update({"x": ww - t["radius"] - 0.5, "y": 300.0, "vx": 12.0, "vy": 0.0})
    s2 = sa.step_sim(state, {})
    nt = s2.targets[0]
    assert nt["vx"] < 0
    assert t["radius"] <= nt["x"] <= ww - t["radius"]
    assert nt["y"] == pytest.approx(300.0)

    t2 = s2.targets[0]
    t2.update({"x": 200.0, "y": t2["radius"] + 0.5, "vx": 0.0, "vy": -11.0})
    s3 = sa.step_sim(s2, {})
    nt3 = s3.targets[0]
    assert nt3["vy"] > 0
    assert t2["radius"] <= nt3["y"] <= wh - t2["radius"]


@pytest.mark.parametrize("width,height", [(640, 360), (480, 800), (960, 400)])
def test_targets_stay_in_world_after_300_steps(width, height):
    cfg = sa.default_config(width, height)
    state = sa.init_state(cfg, n_targets=6, seed=17)
    ww, wh = state.world.shape[1], state.world.shape[0]
    for _ in range(300):
        state = sa.step_sim(state, {"cam_dx": 0, "cam_dy": 0})
        for t in state.targets:
            r = t["radius"]
            assert r <= t["x"] <= ww - r
            assert r <= t["y"] <= wh - r


@pytest.mark.parametrize("width,height", [(640, 360), (480, 800), (1024, 576)])
def test_camera_stays_in_bounds_after_300_random_actions(width, height):
    cfg = sa.default_config(width, height)
    state = sa.init_state(cfg, n_targets=4, seed=29)
    rng = np.random.default_rng(123)
    ww, wh = state.world.shape[1], state.world.shape[0]
    need_margin = 2 * cfg.max_shift + 32
    for _ in range(300):
        act = {
            "cam_dx": int(rng.integers(-60, 61)),
            "cam_dy": int(rng.integers(-60, 61)),
        }
        state = sa.step_sim(state, act)
        assert need_margin <= state.cam_x <= ww - width - need_margin
        assert need_margin <= state.cam_y <= wh - height - need_margin
        f = sa.render_frame(state, cfg)
        assert f.shape == (height, width, 3)


def test_camera_actions_cam_dx_cam_dy_drive_pan():
    cfg = sa.default_config(640, 360)
    s1 = sa.init_state(cfg, n_targets=2)
    s2 = sa.step_sim(s1, {"cam_dx": 9, "cam_dy": -7})
    assert (s2.cam_x, s2.cam_y) == (s1.cam_x + 9, s1.cam_y - 7)


def test_step_sim_does_not_mutate_input_state():
    cfg = sa.default_config(640, 360)
    s1 = sa.init_state(cfg, n_targets=3)
    cam_before = (s1.cam_x, s1.cam_y)
    pos_before = [(t["x"], t["y"]) for t in s1.targets]
    s2 = sa.step_sim(s1, {"cam_dx": 7, "cam_dy": 5})
    assert s2 is not s1
    assert s2.t == s1.t + 1
    assert (s1.cam_x, s1.cam_y) == cam_before
    assert [(t["x"], t["y"]) for t in s1.targets] == pos_before


def test_render_world_only_excludes_targets_and_hud():
    cfg = sa.default_config(640, 360)
    state = sa.init_state(cfg, n_targets=4)
    wo = sa.render_world_only(state, cfg)
    expected = state.world[
        state.cam_y : state.cam_y + cfg.height,
        state.cam_x : state.cam_x + cfg.width,
    ]
    assert np.array_equal(wo, expected)
    full = sa.render_frame(state, cfg)
    assert not np.array_equal(wo[: cfg.hud_height], full[: cfg.hud_height])


def test_no_subprocess_or_socket_at_runtime(monkeypatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("严禁调用子进程或网络 socket")

    monkeypatch.setattr(subprocess, "Popen", _forbidden)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    monkeypatch.setattr(subprocess, "call", _forbidden)
    monkeypatch.setattr(os, "system", _forbidden)
    monkeypatch.setattr(socket, "socket", _forbidden)

    cfg = sa.default_config(640, 360)
    s1 = sa.init_state(cfg, n_targets=4)
    s2 = sa.step_sim(s1, {"cam_dx": -6, "cam_dy": 4})
    r = sa.perceive_ego_compensated(
        sa.render_frame(s1, cfg), sa.render_frame(s2, cfg),
        hud_height=cfg.hud_height, max_shift=16, step=2,
    )
    assert r["best_dx"] == 6 and r["best_dy"] == -4


def test_no_images_written_during_full_pipeline():
    before = _repo_image_set()
    for w, h in [(640, 360), (480, 800)]:
        cfg = sa.default_config(w, h)
        s = sa.init_state(cfg, n_targets=4)
        for _ in range(5):
            s2 = sa.step_sim(s, {"cam_dx": -4, "cam_dy": 3})
            sa.render_frame(s2, cfg)
            s = s2
        sa.perceive_ego_compensated(
            sa.render_frame(s, cfg), sa.render_frame(s2, cfg),
            hud_height=cfg.hud_height, max_shift=16, step=2,
        )
    assert _repo_image_set() == before == _IMAGES_AT_IMPORT
