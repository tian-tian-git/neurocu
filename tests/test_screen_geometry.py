"""screen_geometry 纯内存测试：不触碰真实屏幕、窗口、键鼠或网络。"""

import math

import pytest

from neurocu.screen_geometry import (
    ScreenMapping,
    _half_up_int,
    half_up_int,
    offset_mapping,
)


class FakeBBox:
    def __init__(self, x, y, w, h):
        self.x = x
        self.y = y
        self.w = w
        self.h = h


# ---------------------------------------------------------------------------
# 1. 基础手算
# ---------------------------------------------------------------------------
def test_default_1920x1080_center_and_corners():
    m = ScreenMapping(1920, 1080, 0, 0, 1920, 1080)
    assert m.scale_x == 1.0 and m.scale_y == 1.0
    assert m.center_screen == (960.0, 540.0)
    assert m.image_to_screen(960, 540) == (960.0, 540.0)
    assert m.image_to_screen(0, 0) == (0.0, 0.0)
    assert m.image_to_screen(1920, 0) == (1920.0, 0.0)
    assert m.image_to_screen(0, 1080) == (0.0, 1080.0)
    assert m.image_to_screen(1920, 1080) == (1920.0, 1080.0)


def test_scaled_capture_1280x720_to_source_2560x1440_offset():
    m = ScreenMapping(1280, 720, 100, 50, 2560, 1440)
    assert m.scale_x == 2.0 and m.scale_y == 2.0
    sx, sy = m.image_to_screen(640, 360)
    assert abs(sx - 1380.0) < 1e-9
    assert abs(sy - 770.0) < 1e-9
    assert m.center_screen == (1380.0, 770.0)


# ---------------------------------------------------------------------------
# 2. 多显示器负坐标
# ---------------------------------------------------------------------------
def test_left_secondary_monitor_negative_origin():
    m = ScreenMapping(1280, 720, -2560, 0, 2560, 1440)
    assert m.image_to_screen(640, 360) == (-1280.0, 720.0)
    assert m.image_to_screen(0, 0) == (-2560.0, 0.0)
    assert m.image_to_screen(1280, 0) == (0.0, 0.0)
    assert m.image_to_screen_int(640, 360) == (-1280, 720)


def test_top_secondary_monitor_negative_origin_y():
    m = ScreenMapping(1920, 540, 0, -1080, 1920, 1080)
    assert m.image_to_screen(960, 270) == (960.0, -540.0)
    assert m.image_to_screen(0, 0) == (0.0, -1080.0)
    assert m.screen_to_image(960, -540) == (960.0, 270.0)


# ---------------------------------------------------------------------------
# 3. 大矩阵参数化往返测试：8 尺寸 × 4 DPI × 4 原点 = 128 组
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("phys_w,phys_h", [
    (1366, 768),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
    (3440, 1440),
    (1280, 720),
    (1080, 1920),
    (800, 600),
])
@pytest.mark.parametrize("dpi_scale", [1.0, 1.25, 1.5, 2.0])
@pytest.mark.parametrize("origin_x,origin_y", [
    (0, 0),
    (-1920, 120),
    (1920, -1080),
    (375, -260),
])
def test_roundtrip_matrix_8x4x4(phys_w, phys_h, dpi_scale, origin_x, origin_y):
    m = ScreenMapping(1000, 750, origin_x, origin_y, phys_w, phys_h)
    sample_points = [
        (500.0, 375.0),          # 中心点
        (500.0, 0.0),            # 上边界中点
        (500.0, 750.0),          # 下边界中点
        (0.0, 375.0),            # 左边界中点
        (1000.0, 375.0),         # 右边界中点
        (123.4, 567.89),         # 非整数小数点
        (0.0, 0.0),
        (1000.0, 750.0),
    ]
    for px, py in sample_points:
        sx, sy = m.image_to_screen(px, py)
        bx, by = m.screen_to_image(sx, sy)
        assert abs(bx - px) < 1e-9
        assert abs(by - py) < 1e-9
        # DPI 逻辑坐标换算往返
        lx, ly = m.image_to_logical(px, py, dpi_scale)
        rx, ry = m.screen_to_image(*ScreenMapping.logical_to_phys(lx, ly, dpi_scale))
        assert abs(rx - px) < 1e-9
        assert abs(ry - py) < 1e-9


@pytest.mark.parametrize("dpi_scale", [1.0, 1.25, 1.5, 2.0])
@pytest.mark.parametrize("logical_rect", [
    (100, 50, 1280, 720),
    (-1536, -864, 1920, 1080),
    (-102.4, 37.3, 801.5, 603.7),
    (3.3, -7.7, 640, 480),
])
def test_from_logical_rect_matches_formula(dpi_scale, logical_rect):
    x, y, w, h = logical_rect
    m = ScreenMapping.from_logical_rect(logical_rect, dpi_scale, 1000, 750)
    expected_ox = math.floor(x * dpi_scale + 0.5) if x * dpi_scale >= 0 else math.ceil(x * dpi_scale - 0.5)
    expected_oy = math.floor(y * dpi_scale + 0.5) if y * dpi_scale >= 0 else math.ceil(y * dpi_scale - 0.5)
    expected_sw = math.floor(w * dpi_scale + 0.5) if w * dpi_scale >= 0 else math.ceil(w * dpi_scale - 0.5)
    expected_sh = math.floor(h * dpi_scale + 0.5) if h * dpi_scale >= 0 else math.ceil(h * dpi_scale - 0.5)
    assert m.origin_x == expected_ox
    assert m.origin_y == expected_oy
    assert m.source_w == expected_sw
    assert m.source_h == expected_sh


def test_from_rect_and_image_accepts_bbox_and_sequence():
    for rect in [(100, -50, 800, 600), FakeBBox(100, -50, 800, 600)]:
        m = ScreenMapping.from_rect_and_image(rect, 400, 300)
        assert (m.origin_x, m.origin_y, m.source_w, m.source_h) == (100.0, -50.0, 800.0, 600.0)
        assert (m.capture_w, m.capture_h) == (400.0, 300.0)


def test_from_logical_rect_accepts_bbox():
    m = ScreenMapping.from_logical_rect(FakeBBox(10, -20, 100, 50), 1.5, 200, 100)
    assert (m.origin_x, m.origin_y, m.source_w, m.source_h) == (15.0, -30.0, 150.0, 75.0)


# ---------------------------------------------------------------------------
# 4. 对称四舍五入边界
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value,expected", [
    (0.5, 1),
    (1.5, 2),
    (2.5, 3),
    (-0.5, -1),
    (-1.5, -2),
    (-2.5, -3),
    (-959.6, -960),
    (-959.4, -959),
    (0.0, 0),
])
def test_half_up_int_boundaries(value, expected):
    assert round(2.5) == 2  # 证明 Python 默认 round 是银行家舍入
    assert _half_up_int(value) == expected
    assert half_up_int(value) == expected
    assert isinstance(half_up_int(value), int)


def test_image_to_screen_int_negative_half_up():
    # origin_x=-960, scale_x=1，px=0.4 -> sx=-959.6 -> -960
    m = ScreenMapping(100, 100, -960, 0, 100, 100)
    assert m.image_to_screen(0.4, 0) == (-959.6, 0.0)
    assert m.image_to_screen_int(0.4, 0) == (-960, 0)


# ---------------------------------------------------------------------------
# 5. clamp=True 与 clamp=False
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("px,py", [(-1, 10), (1005, 10), (10, -1), (10, 605), (float("nan"), 0), (0, float("inf")), (True, 0)])
def test_image_out_of_bounds_raises_without_clamp(px, py):
    m = ScreenMapping(1000, 600, 10, 20, 2000, 1200)
    with pytest.raises(ValueError):
        m.image_to_screen(px, py)
    with pytest.raises(ValueError):
        m.image_to_screen_int(px, py)


def test_image_out_of_bounds_clamps_to_edges():
    m = ScreenMapping(1000, 600, 10, 20, 2000, 1200)
    assert m.image_to_screen(-1, -5, clamp=True) == (10.0, 20.0)
    assert m.image_to_screen(1005, 605, clamp=True) == (2010.0, 1220.0)


def test_screen_to_image_bounds_tolerance_and_clamp():
    m = ScreenMapping(1000, 600, -500, 100, 2000, 1200)
    px, py = m.screen_to_image(-500 - 5e-7, 100)
    assert abs(px - 0.0) < 1e-6 and abs(py - 0.0) < 1e-9
    with pytest.raises(ValueError):
        m.screen_to_image(-500 - 1.0, 100)
    with pytest.raises(ValueError):
        m.screen_to_image(1500 + 1.0, 100)
    assert m.screen_to_image(-9999, 9999, clamp=True) == (0.0, 600.0)
    assert m.screen_to_image(99999, -9999, clamp=True) == (1000.0, 0.0)


def test_from_vlm_point_default_clamp_protects_out_of_range():
    m = ScreenMapping(1000, 500, 0, 0, 2000, 1000)
    # vx=1200 -> px=1200 夹紧到 1000 -> sx=2000；vy=-50 -> py 夹紧到 0 -> sy=0
    assert m.from_vlm_point(1200, -50) == (2000, 0)
    with pytest.raises(ValueError):
        m.from_vlm_point(1200, -50, clamp=False)


# ---------------------------------------------------------------------------
# 6. from_vlm_point 常规与归一化、非法参数
# ---------------------------------------------------------------------------
def test_from_vlm_point_thousand_scale_center():
    m = ScreenMapping(1280, 720, -2560, 0, 2560, 1440)
    assert m.from_vlm_point(500, 500, vlm_coord_max=1000) == (-1280, 720)
    assert m.from_vlm_point(250, 250, vlm_coord_max=500) == (-1280, 720)


def test_from_vlm_point_normalized():
    m = ScreenMapping(1000, 800, 100, -200, 2000, 1600)
    # normalized (0.25, 0.75) -> px=250, py=600 -> sx=100+500=600, sy=-200+1200=1000
    assert m.from_vlm_point(0.25, 0.75, normalized=True) == (600, 1000)


@pytest.mark.parametrize("vmax", [0, -1, float("nan"), float("inf"), True])
def test_from_vlm_point_invalid_coord_max(vmax):
    m = ScreenMapping(1000, 1000, 0, 0, 1000, 1000)
    with pytest.raises(ValueError):
        m.from_vlm_point(500, 500, vlm_coord_max=vmax)


# ---------------------------------------------------------------------------
# 7. subregion_mapping 中央凹子图嵌套
# ---------------------------------------------------------------------------
def test_subregion_mapping_nested_positions():
    parent = ScreenMapping(1280, 720, 0, 0, 3840, 2160)
    sub = parent.subregion_mapping((400, 200, 320, 180), 640, 360)

    # ① 子图左上角 == 父图 (400, 200) 屏幕坐标
    p_tl = parent.image_to_screen(400, 200)
    s_tl = sub.image_to_screen(0, 0)
    assert abs(s_tl[0] - p_tl[0]) < 1e-9 and abs(s_tl[1] - p_tl[1]) < 1e-9

    # ② 子图中心 == 父图 (560, 290) 屏幕坐标（400+320/2, 200+180/2）
    p_c = parent.image_to_screen(560, 290)
    s_c = sub.image_to_screen(320, 180)
    assert abs(s_c[0] - p_c[0]) < 1e-9 and abs(s_c[1] - p_c[1]) < 1e-9

    # ③ 子图 10 个任意点 -> 屏幕 -> 父图逆算，等于子框内比例位置
    fractions = [
        (0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.1, 0.9), (0.3, 0.7),
        (0.123, 0.456), (0.789, 0.321), (0.25, 0.75), (0.99, 0.01), (0.01, 0.99),
    ]
    for fx, fy in fractions:
        sub_px, sub_py = fx * sub.capture_w, fy * sub.capture_h
        sx, sy = sub.image_to_screen(sub_px, sub_py)
        parent_px, parent_py = parent.screen_to_image(sx, sy)
        expected_px = 400 + fx * 320
        expected_py = 200 + fy * 180
        assert abs(parent_px - expected_px) < 1e-9
        assert abs(parent_py - expected_py) < 1e-9

    # 子图 -> 子图坐标经父图再算回子图屏幕点的两步嵌套往返 < 1e-9
    for sub_px, sub_py in [(12.3, 45.6), (639.9, 359.1), (0.0, 0.0), (640.0, 360.0)]:
        sx, sy = sub.image_to_screen(sub_px, sub_py)
        parent_px, parent_py = parent.screen_to_image(sx, sy)
        back_sx, back_sy = parent.image_to_screen(parent_px, parent_py)
        sub_px2, sub_py2 = sub.screen_to_image(back_sx, back_sy)
        assert abs(sub_px2 - sub_px) < 1e-9
        assert abs(sub_py2 - sub_py) < 1e-9


@pytest.mark.parametrize("box", [
    (-5, 0, 100, 100),
    (0, -5, 100, 100),
    (1200, 0, 100, 100),     # x+bw = 1300 > 1280
    (0, 600, 100, 130),      # y+bh = 730 > 720
    (0, 0, 0, 100),
    (0, 0, 100, -10),
])
def test_subregion_mapping_out_of_bounds_raises(box):
    parent = ScreenMapping(1280, 720, 0, 0, 3840, 2160)
    with pytest.raises(ValueError):
        parent.subregion_mapping(box, 640, 360)


# ---------------------------------------------------------------------------
# 8. offset_mapping 与 contains / normalized / DPI / 构造参数校验
# ---------------------------------------------------------------------------
def test_offset_mapping_shifts_origin_only():
    m = ScreenMapping(1280, 720, -1920, 0, 2560, 1440)
    shifted = offset_mapping(m, -150, 80)
    for px, py in [(0, 0), (640, 360), (1280, 720), (123.4, 567.8)]:
        sx, sy = m.image_to_screen(px, py)
        nsx, nsy = shifted.image_to_screen(px, py)
        assert abs(nsx - (sx - 150)) < 1e-9
        assert abs(nsy - (sy + 80)) < 1e-9
    assert shifted.capture_w == m.capture_w and shifted.capture_h == m.capture_h
    assert shifted.source_w == m.source_w and shifted.source_h == m.source_h
    assert m.origin_x == -1920  # 原实例 frozen 不变


@pytest.mark.parametrize("kwargs", [
    {"capture_w": 0, "capture_h": 720, "origin_x": 0, "origin_y": 0, "source_w": 100, "source_h": 100},
    {"capture_w": 100, "capture_h": -1, "origin_x": 0, "origin_y": 0, "source_w": 100, "source_h": 100},
    {"capture_w": 100, "capture_h": 100, "origin_x": 0, "origin_y": 0, "source_w": 0, "source_h": 100},
    {"capture_w": 100, "capture_h": 100, "origin_x": float("nan"), "origin_y": 0, "source_w": 100, "source_h": 100},
    {"capture_w": True, "capture_h": 100, "origin_x": 0, "origin_y": 0, "source_w": 100, "source_h": 100},
])
def test_invalid_construction_raises(kwargs):
    with pytest.raises(ValueError):
        ScreenMapping(**kwargs)


@pytest.mark.parametrize("dpi", [0, -1.0, float("nan"), float("inf"), True])
def test_invalid_dpi_scale_raises(dpi):
    m = ScreenMapping(1000, 1000, 0, 0, 1000, 1000)
    with pytest.raises(ValueError):
        m.image_to_logical(10, 10, dpi)
    with pytest.raises(ValueError):
        ScreenMapping.logical_to_phys(10, 10, dpi)
    with pytest.raises(ValueError):
        ScreenMapping.phys_to_logical(10, 10, dpi)
    with pytest.raises(ValueError):
        ScreenMapping.from_logical_rect((0, 0, 100, 100), dpi, 100, 100)


def test_from_logical_rect_rounded_size_must_stay_positive():
    # 0.2 * 1.0 = 0.2 -> half_up = 0，宽高必须 > 0
    with pytest.raises(ValueError):
        ScreenMapping.from_logical_rect((0, 0, 0.2, 100), 1.0, 100, 100)


def test_contains_points_closed_interval():
    m = ScreenMapping(100, 100, -50, -50, 200, 200)
    assert m.contains_image_point(0, 0)
    assert m.contains_image_point(100, 100)
    assert not m.contains_image_point(-0.001, 50)
    assert not m.contains_image_point(50, 100.001)
    assert m.contains_screen_point(-50, -50)
    assert m.contains_screen_point(150 + 5e-7, 50)
    assert not m.contains_screen_point(151, 50)


def test_normalized_roundtrip_and_range():
    m = ScreenMapping(800, 600, 10, 20, 1600, 1200)
    assert m.to_normalized(200, 150) == (0.25, 0.25)
    assert m.from_normalized(0.25, 0.25) == (200.0, 150.0)
    assert m.from_normalized(0.5, 0.5) == (400.0, 300.0)
    with pytest.raises(ValueError):
        m.from_normalized(1.2, 0.5)
    assert m.from_normalized(1.2, -0.1, clamp=True) == (800.0, 0.0)


def test_phys_and_logical_static_conversion():
    assert ScreenMapping.logical_to_phys(100, -50, 1.5) == (150.0, -75.0)
    assert ScreenMapping.phys_to_logical(150, -75, 1.5) == (100.0, -50.0)
