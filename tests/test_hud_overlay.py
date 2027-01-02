"""NeuroCU hud_overlay 与 hud_logo 单元测试 + Windows 真机分层窗口不抢焦点验证。"""

from __future__ import annotations

import os

import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neurocu.hud_logo import (
    LOGO_APP_SVG,
    LOGO_HORIZONTAL_SVG,
    LOGO_MARK_SVG,
    draw_logo_rgba,
)
from neurocu.hud_overlay import (
    HudOverlay,
    HudOverlayConfig,
    STATUS_PILL_SIZE,
    render_reticle_rgba,
    render_status_pill_rgba,
    rgba_to_premultiplied_bgra_bytes,
    to_premultiplied_bgra_bytes,
    verify_no_focus_steal_styles,
)

WORK_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. HudOverlayConfig 校验
# ---------------------------------------------------------------------------
class TestConfigValidation:
    def test_default_config_valid(self):
        cfg = HudOverlayConfig()
        cfg.validate()
        assert cfg.opacity == 0.78
        assert cfg.ring_radius_px == 36
        assert cfg.position == "top_center"
        assert cfg.corner_guides is False
        assert cfg.monitor_origin == (0, 0)
        assert cfg.monitor_size == (1920, 1080)
        assert cfg.color_rgb == (34, 211, 238)
        assert cfg.pulse_period_s == 2.2
        assert cfg.dry_run is False

    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {"opacity": 0.15},
            {"opacity": 0.95},
            {"opacity": 0.3},
            {"ring_radius_px": 20},
            {"ring_radius_px": 160},
            {"corner_guides": True},
            {"corner_guides": False},
            {"position": "top_right"},
            {"position": "top_center"},
            {"monitor_origin": (-1920, 0)},
            {"monitor_origin": (0, -1080)},
            {"monitor_origin": [10, 20]},
            {"monitor_size": (2560, 1440)},
            {"monitor_size": [1280, 720]},
            {"color_rgb": (0, 0, 0)},
            {"color_rgb": (255, 255, 255)},
            {"color_rgb": [12, 34, 56]},
            {"pulse_period_s": 0.0},
            {"pulse_period_s": 0},
            {"pulse_period_s": 10.0},
            {"dry_run": True},
        ],
    )
    def test_valid_overrides(self, overrides):
        cfg = HudOverlayConfig(**overrides)
        cfg.validate()

    @pytest.mark.parametrize(
        "field,value",
        [
            # opacity
            ("opacity", 0.14), ("opacity", 0.96), ("opacity", 0.0), ("opacity", 1.5),
            ("opacity", -1.0), ("opacity", float("nan")), ("opacity", float("inf")),
            ("opacity", float("-inf")), ("opacity", True), ("opacity", False),
            ("opacity", "0.8"), ("opacity", None),
            # ring_radius_px
            ("ring_radius_px", 19), ("ring_radius_px", 161), ("ring_radius_px", 0),
            ("ring_radius_px", -5), ("ring_radius_px", 36.0), ("ring_radius_px", 20.5),
            ("ring_radius_px", True), ("ring_radius_px", "36"), ("ring_radius_px", None),
            # corner_guides
            ("corner_guides", 1), ("corner_guides", 0), ("corner_guides", "False"),
            ("corner_guides", None),
            # position
            ("position", "bottom_center"), ("position", "center"), ("position", "TOP_RIGHT"),
            ("position", ""), ("position", 0), ("position", None), ("position", ["top_center"]),
            # monitor_origin
            ("monitor_origin", (0,)), ("monitor_origin", (0, 0, 0)), ("monitor_origin", 0),
            ("monitor_origin", (0.0, 0)), ("monitor_origin", (True, 0)),
            ("monitor_origin", ("0", 0)), ("monitor_origin", None),
            # monitor_size
            ("monitor_size", (0, 1080)), ("monitor_size", (1920, 0)),
            ("monitor_size", (-1920, 1080)), ("monitor_size", (1920.0, 1080)),
            ("monitor_size", (1920.5, 1080)), ("monitor_size", (True, 1080)),
            ("monitor_size", ("1920", 1080)), ("monitor_size", (1920,)), ("monitor_size", None),
            # color_rgb
            ("color_rgb", (-1, 0, 0)), ("color_rgb", (0, 256, 0)), ("color_rgb", (0, 0, 999)),
            ("color_rgb", (True, 0, 0)), ("color_rgb", (34.0, 211, 238)), ("color_rgb", (34, 211)),
            ("color_rgb", (34, 211, 238, 255)), ("color_rgb", "cyan"), ("color_rgb", None),
            # pulse_period_s
            ("pulse_period_s", -0.01), ("pulse_period_s", 10.01), ("pulse_period_s", float("nan")),
            ("pulse_period_s", float("inf")), ("pulse_period_s", float("-inf")),
            ("pulse_period_s", True), ("pulse_period_s", False), ("pulse_period_s", "2.2"),
            ("pulse_period_s", None),
            # dry_run
            ("dry_run", 0), ("dry_run", 1), ("dry_run", "True"), ("dry_run", None),
        ],
    )
    def test_invalid_fields_raise_value_error(self, field, value):
        cfg = HudOverlayConfig(**{field: value})
        with pytest.raises(ValueError):
            cfg.validate()

    def test_hudoverlay_constructor_validates_config(self):
        with pytest.raises(ValueError):
            HudOverlay(HudOverlayConfig(opacity=5.0))
        with pytest.raises(ValueError):
            HudOverlay(HudOverlayConfig(pulse_period_s=float("nan")))

    def test_hudoverlay_rejects_non_config_object(self):
        with pytest.raises(ValueError):
            HudOverlay(config={"opacity": 0.5})

    def test_config_is_frozen(self):
        cfg = HudOverlayConfig()
        with pytest.raises(Exception):
            cfg.opacity = 0.5


# ---------------------------------------------------------------------------
# 2. 预乘 Alpha BGRA 字节序转换
# ---------------------------------------------------------------------------
class TestPremultipliedBgra:
    def test_pure_red_half_alpha(self):
        arr = np.array([[[255, 0, 0, 128]]], dtype=np.uint8)
        raw = to_premultiplied_bgra_bytes(arr)
        assert isinstance(raw, bytes)
        assert len(raw) == 4
        # B=0, G=0, R=128, A=128
        assert list(raw) == [0, 0, 128, 128]

    def test_alpha_zero_all_color_channels_zero(self):
        arr = np.array([[[100, 150, 200, 0]]], dtype=np.uint8)
        assert list(to_premultiplied_bgra_bytes(arr)) == [0, 0, 0, 0]

    def test_alpha_255_preserves_color_in_bgra_order(self):
        arr = np.array([[[10, 20, 30, 255]]], dtype=np.uint8)
        assert list(to_premultiplied_bgra_bytes(arr)) == [30, 20, 10, 255]

    def test_blue_channel_not_swapped(self):
        arr = np.array([[[0, 0, 255, 200]]], dtype=np.uint8)
        out = list(to_premultiplied_bgra_bytes(arr))
        assert out[0] == 200 and out[1] == 0 and out[2] == 0 and out[3] == 200

    def test_rounding_formula_edge_cases(self):
        for c, a in ((1, 1), (1, 128), (3, 85), (255, 1), (127, 127), (254, 253)):
            arr = np.array([[[c, c, c, a]]], dtype=np.uint8)
            expected_c = (c * a + 127) // 255
            assert list(to_premultiplied_bgra_bytes(arr)) == [
                expected_c, expected_c, expected_c, a
            ]

    def test_random_100_pixels_formula_match(self):
        rng = np.random.default_rng(20270102)
        arr = rng.integers(0, 256, size=(10, 10, 4), dtype=np.uint8)
        raw = to_premultiplied_bgra_bytes(arr)
        assert len(raw) == 10 * 10 * 4
        got = np.frombuffer(raw, dtype=np.uint8).reshape(10, 10, 4)
        a = arr[:, :, 3].astype(np.uint32)
        assert np.array_equal(got[:, :, 0], ((arr[:, :, 2].astype(np.uint32) * a + 127) // 255))
        assert np.array_equal(got[:, :, 1], ((arr[:, :, 1].astype(np.uint32) * a + 127) // 255))
        assert np.array_equal(got[:, :, 2], ((arr[:, :, 0].astype(np.uint32) * a + 127) // 255))
        assert np.array_equal(got[:, :, 3], arr[:, :, 3])
        # 预乘不变量：所有颜色通道不超过 alpha
        assert np.all(got[:, :, :3] <= got[:, :, 3:4])

    def test_non_contiguous_input_supported(self):
        arr = np.zeros((6, 6, 4), dtype=np.uint8)
        arr[:] = (200, 100, 50, 100)
        sub = arr[::2, ::2, :]
        assert not sub.flags.c_contiguous
        assert len(to_premultiplied_bgra_bytes(sub)) == 3 * 3 * 4

    def test_alias_function_identical(self):
        arr = np.random.default_rng(7).integers(0, 256, (4, 5, 4), dtype=np.uint8)
        assert rgba_to_premultiplied_bgra_bytes(arr) == to_premultiplied_bgra_bytes(arr)

    @pytest.mark.parametrize(
        "bad",
        [
            np.zeros((4, 4, 3), dtype=np.uint8),
            np.zeros((16,), dtype=np.uint8),
            np.zeros((4, 4), dtype=np.uint8),
            np.zeros((4, 4, 5), dtype=np.uint8),
        ],
    )
    def test_bad_shape_raises_value_error(self, bad):
        with pytest.raises(ValueError):
            to_premultiplied_bgra_bytes(bad)

    def test_bad_dtype_raises_value_error(self):
        with pytest.raises(ValueError):
            to_premultiplied_bgra_bytes(np.zeros((4, 4, 4), dtype=np.float32))


# ---------------------------------------------------------------------------
# 3. 纯渲染函数测试
# ---------------------------------------------------------------------------
class TestPureRenderers:
    @pytest.mark.parametrize("size", [(440, 68), (400, 60), (500, 80), (300, 56)])
    def test_pill_shape_dtype_alpha_and_logo_pixels(self, size):
        cfg = HudOverlayConfig(dry_run=True)
        arr = render_status_pill_rgba(size, "感知定位目标", "NeuroCU · 工作中", 0.5, cfg)
        assert arr.shape == (size[1], size[0], 4)
        assert arr.dtype == np.uint8
        assert 0 <= int(arr.min()) and int(arr.max()) <= 255
        # 胶囊四角外部完全透明
        assert arr[0, 0, 3] == 0 and arr[-1, -1, 3] == 0
        # 未画满全图：存在半透明胶囊像素且 alpha < 255（通透感）
        assert arr[:, :, 3].max() < 255
        assert np.count_nonzero(arr[:, :, 3] > 50) > size[0] * size[1] * 0.3
        # 左侧 Logo 区域含有青蓝/翡翠品牌色像素（B > R 且 G > R）
        lx0, lx1 = 12, 12 + min(44, size[1] - 20)
        region = arr[:, lx0:lx1]
        vis = region[region[:, :, 3] > 60]
        assert len(vis) > 20
        cyan_like = (vis[:, 2].astype(int) - vis[:, 0].astype(int) > 50) & (
            vis[:, 1].astype(int) - vis[:, 0].astype(int) > 50
        )
        assert cyan_like.sum() >= 5

    def test_pill_capsule_base_alpha_in_translucent_range(self):
        cfg = HudOverlayConfig(opacity=0.95)
        arr = render_status_pill_rgba((440, 68), "定位", "NeuroCU · 工作中", None, cfg)
        # 取胶囊中部无文字无 Logo 区域附近的 alpha 统计，均 < 255 且 > 50
        center_col = arr[:, 320:360, 3]
        assert 50 < int(center_col.max()) <= 200

    @pytest.mark.parametrize("progress", [None, 0.0, 0.25, 0.65, 1.0])
    def test_pill_progress_variants(self, progress):
        cfg = HudOverlayConfig(dry_run=True)
        arr = render_status_pill_rgba((440, 68), "执行点击", "自定义标签", progress, cfg)
        assert arr.shape == (68, 440, 4)
        if progress == 1.0:
            # 进度满时右侧进度条青色像素明显多于 progress=0
            arr0 = render_status_pill_rgba((440, 68), "执行点击", "自定义标签", 0.0, cfg)
            bar1 = arr[38:48, 315:412]
            bar0 = arr0[38:48, 315:412]
            assert bar1[:, :, 1].astype(int).sum() > bar0[:, :, 1].astype(int).sum()

    def test_pill_custom_logo_img(self):
        logo = Image.new("RGBA", (64, 64), (255, 0, 255, 255))
        cfg = HudOverlayConfig(dry_run=True)
        arr = render_status_pill_rgba((440, 68), "s", "l", None, cfg, logo_img=logo)
        assert arr.shape == (68, 440, 4)
        left = arr[20:48, 15:50]
        assert (left[:, :, 0] > 150).sum() > 20

    def test_pill_opacity_multiplier_scales_alpha(self):
        cfg_lo = HudOverlayConfig(opacity=0.2, dry_run=True)
        cfg_hi = HudOverlayConfig(opacity=0.9, dry_run=True)
        a_lo = render_status_pill_rgba((440, 68), "s", "l", 0.5, cfg_lo)[:, :, 3].astype(float)
        a_hi = render_status_pill_rgba((440, 68), "s", "l", 0.5, cfg_hi)[:, :, 3].astype(float)
        ratio = a_hi.sum() / max(1.0, a_lo.sum())
        assert 3.0 < ratio < 6.0

    @pytest.mark.parametrize(
        "size,radius",
        [((120, 120), 36), ((160, 160), 56), ((88, 88), 20), ((368, 368), 160)],
    )
    def test_reticle_shape_and_center_empty(self, size, radius):
        cfg = HudOverlayConfig(dry_run=True)
        arr = render_reticle_rgba(size, radius, 0.25, None, cfg)
        assert arr.shape == (size[1], size[0], 4)
        assert arr.dtype == np.uint8
        cx, cy = size[0] // 2, size[1] // 2
        assert arr[cy, cx, 3] == 0, "焦点环中心像素必须留空透明"
        # 中心 0.3r 半径邻域完全透明不挡目标
        half = max(1, int(radius * 0.3))
        patch = arr[cy - half:cy + half + 1, cx - half:cx + half + 1, 3]
        assert int(patch.max()) == 0
        # 环本体确实有内容
        assert arr[:, :, 3].max() > 100

    def test_reticle_progress_arc_drawn_when_progress_set(self):
        cfg = HudOverlayConfig(dry_run=True)
        a_none = render_reticle_rgba((120, 120), 36, 0.1, None, cfg)
        a_full = render_reticle_rgba((120, 120), 36, 0.1, 1.0, cfg)
        assert a_full[:, :, 3].astype(int).sum() > a_none[:, :, 3].astype(int).sum() + 500

    def test_reticle_phase_changes_breathing_ring(self):
        cfg = HudOverlayConfig(dry_run=True)
        a0 = render_reticle_rgba((120, 120), 36, 0.0, None, cfg)
        a1 = render_reticle_rgba((120, 120), 36, 0.5, None, cfg)
        assert not np.array_equal(a0, a1)

    def test_reticle_corner_guides_true_compatible(self):
        cfg = HudOverlayConfig(corner_guides=True, dry_run=True)
        arr = render_reticle_rgba((120, 120), 36, 0.0, 0.3, cfg)
        assert arr.shape == (120, 120, 4)
        assert arr[60, 60, 3] == 0

    def test_reticle_click_age_draws_confirmation_ring(self):
        cfg = HudOverlayConfig(dry_run=True)
        a_base = render_reticle_rgba((120, 120), 36, 0.0, None, cfg)
        a_ck = render_reticle_rgba((120, 120), 36, 0.0, None, cfg, click_age_s=0.05)
        assert a_ck[:, :, 3].astype(int).sum() > a_base[:, :, 3].astype(int).sum()

    @pytest.mark.parametrize("p", [-0.01, 1.01, float("nan"), float("inf"), -float("inf"), True, False, "0.5"])
    def test_render_progress_invalid_raises(self, p):
        cfg = HudOverlayConfig(dry_run=True)
        with pytest.raises(ValueError):
            render_status_pill_rgba((440, 68), "s", "l", p, cfg)
        with pytest.raises(ValueError):
            render_reticle_rgba((120, 120), 36, 0.0, p, cfg)

    @pytest.mark.parametrize("s", [123, None, b"abc", ["a"], 1.5])
    def test_render_stage_non_string_raises(self, s):
        cfg = HudOverlayConfig(dry_run=True)
        with pytest.raises(ValueError):
            render_status_pill_rgba((440, 68), s, "l", None, cfg)

    def test_render_size_invalid_raises(self):
        cfg = HudOverlayConfig(dry_run=True)
        for bad_size in ((0, 68), (440, 0), (-1, 20), (10.5, 20), (10,)):
            with pytest.raises(ValueError):
                render_status_pill_rgba(bad_size, "s", "l", None, cfg)


# ---------------------------------------------------------------------------
# 4. dry_run 生命周期、幂等、并发与安全降级
# ---------------------------------------------------------------------------
class TestDryRunLifecycle:
    def test_initial_state_not_running(self):
        hud = HudOverlay(HudOverlayConfig(dry_run=True))
        assert hud.is_running is False
        assert hud.window_handles() == ()
        hud.stop()  # 未 start 调 stop 不报错
        assert hud.is_running is False

    def test_full_lifecycle_and_state_updates(self):
        cfg = HudOverlayConfig(dry_run=True, pulse_period_s=0.2)
        hud = HudOverlay(cfg)
        hud.start(label="NeuroCU · 工作中")
        assert hud.is_running is True
        assert hud.window_handles() == ()
        assert hud._thread is None  # dry_run 不起后台线程

        hud.update_status("感知定位目标", target_xy=(640.5, 360.25), label="神枢执行中", progress=0.42)
        assert hud._stage == "感知定位目标"
        assert hud._target_xy == (640.5, 360.25)
        assert hud._label == "神枢执行中"
        assert hud._progress == 0.42
        assert hud.pill_rgba.shape == (68, 440, 4)
        assert hud.reticle_rgba.shape == (120, 120, 4)

        # target_xy=None 清空焦点目标（隐藏聚焦环）
        hud.update_status("等待目标", target_xy=None, progress=None)
        assert hud._target_xy is None
        assert hud._progress is None

        hud.pulse_click(800, 500, kind="click")
        assert hud.last_click_xy == (800, 500)
        assert hud.last_click_time > 0
        hud.stop()
        assert hud.is_running is False
        assert hud.window_handles() == ()

    def test_repeated_start_and_stop_idempotent(self):
        hud = HudOverlay(HudOverlayConfig(dry_run=True))
        hud.start()
        hud.start()
        hud.start("自定义")
        assert hud.is_running is True
        assert hud.window_handles() == ()
        hud.stop()
        hud.stop()
        assert hud.is_running is False
        # 可重新启动
        hud.start()
        assert hud.is_running is True
        hud.stop()

    def test_context_manager_starts_and_stops(self):
        with HudOverlay(HudOverlayConfig(dry_run=True)) as hud:
            assert hud.is_running is True
            hud.update_status("阶段A", target_xy=(100, 200))
        assert hud.is_running is False
        assert hud.window_handles() == ()

    def test_context_manager_stops_on_exception(self):
        with pytest.raises(RuntimeError):
            with HudOverlay(HudOverlayConfig(dry_run=True)) as hud:
                assert hud.is_running is True
                raise RuntimeError("boom")
        assert hud.is_running is False

    def test_pulse_period_zero_static_mode_pulse_click_draws_frame(self):
        cfg = HudOverlayConfig(dry_run=True, pulse_period_s=0)
        with HudOverlay(cfg) as hud:
            before = hud.reticle_rgba
            hud.pulse_click(500, 300)
            after = hud.reticle_rgba
            assert hud._thread is None
            assert not np.array_equal(before, after), "静态模式 pulse_click 必须立即画出确认环帧"
            assert hud.last_click_xy == (500.0, 300.0)

    @pytest.mark.parametrize("p", [-0.001, 1.001, float("nan"), float("inf"), True, "0.3"])
    def test_update_status_invalid_progress_raises(self, p):
        hud = HudOverlay(HudOverlayConfig(dry_run=True))
        with pytest.raises(ValueError):
            hud.update_status("s", progress=p)

    @pytest.mark.parametrize("stage", [123, None, b"s", ("s",), 0])
    def test_update_status_non_string_stage_raises(self, stage):
        hud = HudOverlay(HudOverlayConfig(dry_run=True))
        with pytest.raises(ValueError):
            hud.update_status(stage)

    def test_update_status_invalid_target_xy_raises(self):
        hud = HudOverlay(HudOverlayConfig(dry_run=True))
        for bad in ((1,), (1, 2, 3), (float("nan"), 2), ("1", 2), 5):
            with pytest.raises(ValueError):
                hud.update_status("s", target_xy=bad)

    def test_pulse_click_invalid_coords_raise(self):
        hud = HudOverlay(HudOverlayConfig(dry_run=True))
        for x, y in ((float("nan"), 1), (1, float("inf")), (True, 2)):
            with pytest.raises(ValueError):
                hud.pulse_click(x, y)

    def test_concurrent_8_threads_update_status_100_each(self):
        hud = HudOverlay(HudOverlayConfig(dry_run=True))
        hud.start()
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                for j in range(100):
                    hud.update_status(
                        f"线程{idx}-步骤{j}",
                        target_xy=(300 + idx * 10 + (j % 5), 200 + j % 7),
                        progress=(j % 101) / 100.0,
                    )
                    if j % 25 == 0:
                        hud.pulse_click(300 + idx * 10, 200 + j)
            except BaseException as exc:  # pragma: no cover - 失败时收集
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        assert not errors, f"并发更新异常: {errors!r}"
        assert hud.is_running is True
        hud.stop()
        assert hud.is_running is False
        hud.stop()  # 幂等

    def test_non_windows_platform_uses_memory_mode(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        hud = HudOverlay(HudOverlayConfig(dry_run=False, pulse_period_s=0.2))
        hud.start()
        assert hud.is_running is True
        assert hud.window_handles() == ()
        hud.update_status("s", target_xy=(10, 20), progress=0.1)
        hud.pulse_click(10, 20)
        hud.stop()
        assert hud.is_running is False

    def test_window_creation_failure_degrades_safely(self, monkeypatch):
        import neurocu.hud_overlay as mod

        class _BrokenBackend:
            def create_layered_window(self, w, h):
                raise OSError("simulated CreateWindowExW failure")

            def destroy_window(self, hwnd):
                pass

            def present_rgba(self, *a, **kw):
                pass

        monkeypatch.setattr(mod, "_get_backend", lambda: _BrokenBackend())
        monkeypatch.setattr(mod.sys, "platform", "win32")
        hud = HudOverlay(HudOverlayConfig(dry_run=False, pulse_period_s=0.2))
        hud.start()  # 不抛异常，自动降级
        assert hud.is_running is True
        assert hud.window_handles() == ()
        assert hud.last_error is not None and "failure" in hud.last_error
        hud.update_status("降级后仍更新", target_xy=(10, 10), progress=0.5)
        hud.pulse_click(10, 10)
        hud.stop()
        assert hud.is_running is False


# ---------------------------------------------------------------------------
# 5. Logo 绘制与资源文件测试
# ---------------------------------------------------------------------------
class TestLogo:
    @pytest.mark.parametrize("size", [32, 64, 128, 256])
    def test_draw_logo_rgba_mark_transparent_corners_and_opaque_center(self, size):
        im = draw_logo_rgba(size, bg_rounded=False)
        assert isinstance(im, Image.Image)
        assert im.mode == "RGBA"
        assert im.size == (size, size)
        arr = np.asarray(im)
        assert arr[0, 0, 3] < 5 and arr[-1, -1, 3] < 5
        assert arr[size // 2, size // 2, 3] > 200

    def test_draw_logo_app_rounded_bg_and_22pct_radius(self):
        im = draw_logo_rgba(256, bg_rounded=True)
        arr = np.asarray(im)
        assert arr[0, 0, 3] < 5  # 圆角外透明
        assert arr[128, 20, 3] > 200  # 圆角矩形底不透明
        bg_rgb = arr[128, 20, :3]
        # 深墨蓝底 B 明显高于 R
        assert int(bg_rgb[2]) > int(bg_rgb[0]) + 10

    @pytest.mark.parametrize("bad_size", [0, -1, 2049, 12.5, True])
    def test_draw_logo_invalid_size_raises(self, bad_size):
        with pytest.raises(ValueError):
            draw_logo_rgba(bad_size)

    def test_svg_strings_contain_brand_design_tokens(self):
        assert "#22D3EE" in LOGO_MARK_SVG and "#34D399" in LOGO_MARK_SVG
        assert "#BAF7FF" in LOGO_MARK_SVG
        assert "#0B1526" in LOGO_APP_SVG and "rx=" in LOGO_APP_SVG
        assert "NeuroCU" in LOGO_HORIZONTAL_SVG
        assert "神枢 · 仿生视觉执行体" in LOGO_HORIZONTAL_SVG
        assert "Microsoft YaHei" in LOGO_HORIZONTAL_SVG
        assert "bold" in LOGO_HORIZONTAL_SVG

    def test_svg_files_exist_and_match_module_strings(self):
        assets = WORK_DIR / "assets"
        assert (assets / "logo_mark.svg").read_text(encoding="utf-8") == LOGO_MARK_SVG
        assert (assets / "logo_app.svg").read_text(encoding="utf-8") == LOGO_APP_SVG
        assert (assets / "logo_horizontal.svg").read_text(encoding="utf-8") == LOGO_HORIZONTAL_SVG

    @pytest.mark.parametrize("name", [
        "logo_mark_64.png", "logo_mark_128.png", "logo_mark_256.png",
        "logo_mark_512.png", "logo_app_512.png",
    ])
    def test_rendered_png_assets_true_transparent_rgba(self, name):
        im = Image.open(WORK_DIR / "assets" / name)
        assert im.mode == "RGBA"
        arr = np.asarray(im)
        assert arr[0, 0, 3] <= 5 and arr[0, -1, 3] <= 5
        assert arr[-1, 0, 3] <= 5 and arr[-1, -1, 3] <= 5
        h, w = arr.shape[:2]
        assert arr[h // 2, w // 2, 3] > 200


# ---------------------------------------------------------------------------
# 6. Windows 真机窗口属性快测（默认包含，测完立即销毁）
# ---------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform != "win32" or bool(os.environ.get("CI")), reason="Windows layered windows only (skipped on headless CI)")
class TestWindowsRealLayeredWindows:
    def test_styles_foreground_unchanged_and_destroyed_cleanly(self):
        import ctypes

        u32 = ctypes.windll.user32
        cfg = HudOverlayConfig(opacity=0.6, pulse_period_s=0.2)
        fg_before = u32.GetForegroundWindow()

        with HudOverlay(cfg) as hud:
            assert hud.is_running is True
            handles = hud.window_handles()
            assert len(handles) == 2
            for hwnd in handles:
                assert u32.IsWindow(hwnd)
                styles = verify_no_focus_steal_styles(hwnd)
                assert styles["ok"] is True
                assert styles["is_layered"] is True
                assert styles["click_through"] is True
                assert styles["no_activate"] is True
                assert styles["topmost"] is True

            # 连续 3 次 update_status + sleep，总时长 <= 1.5s
            t0 = time.perf_counter()
            for i in range(3):
                hud.update_status(f"真机测试阶段 {i + 1}", target_xy=(960 + i * 20, 520), progress=0.2 + i * 0.3)
                time.sleep(0.15)
            assert time.perf_counter() - t0 <= 1.5
            assert u32.GetForegroundWindow() == fg_before

            hud.pulse_click(980, 520)
            time.sleep(0.1)
            assert u32.GetForegroundWindow() == fg_before
            handles_snapshot = handles

        for hwnd in handles_snapshot:
            assert u32.IsWindow(hwnd) is False or u32.IsWindow(hwnd) == 0
        assert hud.window_handles() == ()
        assert hud.is_running is False

    def test_static_period_zero_no_pulse_thread_and_top_right_position(self):
        import ctypes

        u32 = ctypes.windll.user32
        cfg = HudOverlayConfig(pulse_period_s=0, position="top_right", corner_guides=True, dry_run=False)
        with HudOverlay(cfg) as hud:
            assert hud._ui_thread is not None  # 专用消息泵 UI 线程防止 DWM Ghost
            phase0 = hud._phase
            time.sleep(0.12)
            assert hud._phase == phase0  # period=0 相位不推进（无脉冲动画）
            handles = hud.window_handles()
            assert len(handles) == 2
            for h in handles:
                assert verify_no_focus_steal_styles(h)["ok"] is True
            hud.pulse_click(1200, 400)
            hud.stop()
            assert hud.window_handles() == ()
            for h in handles:
                assert not u32.IsWindow(h)
        hud.stop()  # 幂等

    def test_update_status_redraw_under_50ms(self):
        cfg = HudOverlayConfig(pulse_period_s=0, dry_run=False)
        with HudOverlay(cfg) as hud:
            hud.update_status("预热", target_xy=(800, 400))
            timings = []
            for i in range(10):
                t0 = time.perf_counter()
                hud.update_status(f"测速 {i}", target_xy=(800 + i, 400), progress=i / 10.0)
                timings.append((time.perf_counter() - t0) * 1000.0)
            avg_ms = sum(timings) / len(timings)
            print(f"\nupdate_status redraw avg ms = {avg_ms:.2f}, max = {max(timings):.2f}")
            assert avg_ms < 50.0

    def test_unpumped_caller_thread_no_ghost_fast_stop_and_phase_advances(self):
        """模拟真实用户脚本：主线程创建窗口后不泵任何 Win32 消息，也不立刻 stop。
        验证：呼吸相位由 UI 线程自动推进、无 DWM Ghost 窗口、stop 在 2s 内干净销毁所有窗口。"""
        import ctypes

        u32 = ctypes.windll.user32
        cfg = HudOverlayConfig(opacity=0.6, pulse_period_s=0.2)
        fg_before = u32.GetForegroundWindow()
        hud = HudOverlay(cfg)
        hud.start(label="Unpumped caller test")
        handles = hud.window_handles()
        assert len(handles) == 2
        hud.update_status("工作中", target_xy=(1000, 560), progress=0.5)
        phase_start = hud._phase
        # 主线程纯 sleep 不泵消息超过 Ghost 判定前的足够时长，验证窗口自身线程消息泵活跃
        time.sleep(1.2)
        assert hud._phase != phase_start, "pulse_period_s>0 时 UI 线程必须自动推进呼吸相位"
        assert u32.GetForegroundWindow() == fg_before

        # 检查不存在属于本进程 HUD 的 Ghost 窗口
        kernel32 = ctypes.windll.kernel32
        my_pid = kernel32.GetCurrentProcessId()
        ghosts = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _enum_cb(hwnd, lparam):
            pid = ctypes.c_ulong(0)
            u32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
            if pid.value == my_pid:
                cls_buf = ctypes.create_unicode_buffer(64)
                u32.GetClassNameW(ctypes.c_void_p(hwnd), cls_buf, 64)
                if cls_buf.value == "Ghost":
                    ghosts.append(hwnd)
            return True

        u32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        assert ghosts == [], f"Unpumped caller produced DWM Ghost windows: {ghosts}"

        t0 = time.perf_counter()
        hud.stop()
        stop_ms = (time.perf_counter() - t0) * 1000.0
        assert stop_ms < 2000.0, f"stop() took {stop_ms:.1f} ms (must be < 2000 ms)"
        for h in handles:
            assert not u32.IsWindow(h), f"Window {h} still alive after stop()"
        assert hud.window_handles() == ()
        assert hud.is_running is False

    def test_atexit_fallback_destroys_windows_without_explicit_stop(self):
        """验证即使宿主忘记调用 stop()，退出兜底回调 _cleanup_all_overlays 也能销毁全部窗口。"""
        import ctypes

        from neurocu.hud_overlay import _cleanup_all_overlays

        u32 = ctypes.windll.user32
        hud = HudOverlay(HudOverlayConfig(pulse_period_s=0.2))
        hud.start()
        handles = hud.window_handles()
        assert len(handles) == 2
        _cleanup_all_overlays()
        for h in handles:
            assert not u32.IsWindow(h)
        assert hud.is_running is False
        assert hud.window_handles() == ()
