"""NeuroCU「中央凹神经虹膜 (Fovea Neural Iris)」Logo 矢量与纯 Pillow 绘制模块。

设计同源说明：
- SVG 字符串与 ``draw_logo_rgba`` 共用同一套几何常量（圆核半径、各层非闭合弧环半径与
  起止角度、突触节点角度与外展突触弧线角度），因此两种渲染途径视觉一致；
- ``draw_logo_rgba`` 只依赖 Pillow（4x 超采样 + LANCZOS 缩小），不读取任何外部文件，
  运行期无 SVG/PNG 路径依赖也能随时获得高清 RGBA Logo。
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

from PIL import Image, ImageDraw, ImageOps

__all__ = [
    "BRAND_CYAN",
    "BRAND_EMERALD",
    "FOCUS_HIGHLIGHT",
    "APP_BG_COLOR",
    "CORNER_RADIUS_RATIO",
    "LOGO_MARK_SVG",
    "LOGO_APP_SVG",
    "LOGO_HORIZONTAL_SVG",
    "build_logo_svg",
    "draw_logo_rgba",
    "get_logo_svg",
]

BRAND_CYAN = "#22D3EE"
BRAND_EMERALD = "#34D399"
FOCUS_HIGHLIGHT = "#BAF7FF"
APP_BG_COLOR = "#0B1526"
CORNER_RADIUS_RATIO = 0.22

FONT_FAMILY = '"Microsoft YaHei", "Segoe UI", sans-serif'

# ---------------------------------------------------------------------------
# 共享几何定义（viewBox 0 0 256 256，圆心 (128, 128)；角度 0°=正右，顺时针为正）
# ---------------------------------------------------------------------------
_CX = 128.0
_CY = 128.0

# (半径, 线宽, [(起始角, 终止角), ...]) —— 三层非闭合精密弧线环，断口角度互相错开
_ARC_RINGS = (
    (46.0, 7.0, ((-96.0, 8.0), (28.0, 132.0), (152.0, 256.0))),
    (71.0, 7.5, ((62.0, 150.0), (182.0, 270.0), (302.0, 390.0))),
    (104.0, 5.0, ((-50.0, 58.0), (70.0, 178.0), (190.0, 298.0))),
)

# 中层环断口上的 3 枚神经突触圆节点（120° 对称分布）
_NODE_RADIUS_RING = 71.0
_NODE_ANGLES = (45.0, 165.0, 285.0)
_NODE_CORE_R = 6.4
_NODE_HALO_R = 11.4

# 每个节点向外舒展的微细突触弧线/分支：(中心半径, 线宽, 起止角偏移或类型)
_DENDRITE_ARC = (90.0, 3.2, -14.0, 14.0)
_DENDRITE_BRANCHES = (
    # ((r0, angle_offset0), (r1, angle_offset1), width)
    ((83.0, -20.0), (100.0, -26.0), 3.2),
    ((83.0, 20.0), (100.0, 26.0), 3.2),
)

_CORE_R = 25.0


def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _polar(r: float, deg: float) -> Tuple[float, float]:
    rad = math.radians(deg)
    return _CX + r * math.cos(rad), _CY + r * math.sin(rad)


def _svg_arc_path(r: float, a0: float, a1: float) -> str:
    x0, y0 = _polar(r, a0)
    x1, y1 = _polar(r, a1)
    large = 1 if (a1 - a0) % 360 > 180 else 0
    return f"M {x0:.3f} {y0:.3f} A {r:.3f} {r:.3f} 0 {large} 1 {x1:.3f} {y1:.3f}"


def _mark_inner_svg() -> str:
    parts = []
    # 焦点外围柔光晕
    parts.append(f'<circle cx="{_CX}" cy="{_CY}" r="37" fill="{BRAND_CYAN}" fill-opacity="0.10"/>')
    parts.append(f'<circle cx="{_CX}" cy="{_CY}" r="31.5" fill="{BRAND_CYAN}" fill-opacity="0.14"/>')

    # 三层非闭合精密弧线环
    for r, w, segs in _ARC_RINGS:
        for a0, a1 in segs:
            parts.append(
                f'<path d="{_svg_arc_path(r, a0, a1)}" fill="none" stroke="url(#brandGrad)" '
                f'stroke-width="{w}" stroke-linecap="round"/>'
            )

    # 神经突触外展微弧与分支
    ra, wa, off0, off1 = _DENDRITE_ARC
    for deg in _NODE_ANGLES:
        parts.append(
            f'<path d="{_svg_arc_path(ra, deg + off0, deg + off1)}" fill="none" '
            f'stroke="url(#brandGrad)" stroke-width="{wa}" stroke-linecap="round" stroke-opacity="0.88"/>'
        )
        for (r0, o0), (r1, o1), w in _DENDRITE_BRANCHES:
            x0, y0 = _polar(r0, deg + o0)
            x1, y1 = _polar(r1, deg + o1)
            parts.append(
                f'<line x1="{x0:.3f}" y1="{y0:.3f}" x2="{x1:.3f}" y2="{y1:.3f}" '
                f'stroke="url(#brandGrad)" stroke-width="{w}" stroke-linecap="round" stroke-opacity="0.85"/>'
            )

    # 突触圆节点（外圈细环 + 亮核 + 高光点）
    for deg in _NODE_ANGLES:
        nx, ny = _polar(_NODE_RADIUS_RING, deg)
        parts.append(
            f'<circle cx="{nx:.3f}" cy="{ny:.3f}" r="{_NODE_HALO_R}" fill="none" '
            f'stroke="url(#brandGrad)" stroke-width="2.3" stroke-opacity="0.75"/>'
        )
        parts.append(
            f'<circle cx="{nx:.3f}" cy="{ny:.3f}" r="{_NODE_CORE_R}" fill="url(#coreGrad)"/>'
        )

    # 中央凹焦点圆核（径向渐变 + 高光弧点）
    parts.append(f'<circle cx="{_CX}" cy="{_CY}" r="{_CORE_R}" fill="url(#coreGrad)"/>')
    parts.append(
        f'<ellipse cx="{_CX - 6.5}" cy="{_CY - 7.5}" rx="7.2" ry="4.2" '
        f'transform="rotate(-32 {_CX - 6.5} {_CY - 7.5})" fill="{FOCUS_HIGHLIGHT}" fill-opacity="0.88"/>'
    )
    return "\n    ".join(parts)


_DEFS = f"""<defs>
    <linearGradient id="brandGrad" gradientUnits="userSpaceOnUse" x1="24" y1="24" x2="232" y2="232">
      <stop offset="0%" stop-color="{BRAND_CYAN}"/>
      <stop offset="100%" stop-color="{BRAND_EMERALD}"/>
    </linearGradient>
    <radialGradient id="coreGrad" gradientUnits="userSpaceOnUse" cx="118" cy="116" r="32" fx="115" fy="112">
      <stop offset="0%" stop-color="{FOCUS_HIGHLIGHT}"/>
      <stop offset="34%" stop-color="#7CEBFA"/>
      <stop offset="70%" stop-color="{BRAND_CYAN}"/>
      <stop offset="100%" stop-color="{BRAND_EMERALD}"/>
    </radialGradient>
    <radialGradient id="appBgGrad" cx="50%" cy="38%" r="72%">
      <stop offset="0%" stop-color="#142A47"/>
      <stop offset="100%" stop-color="{APP_BG_COLOR}"/>
    </radialGradient>
  </defs>"""


@lru_cache(maxsize=4)
def build_logo_svg(kind: str = "mark") -> str:
    """返回 Logo SVG 字符串：``mark``（透明纯图形）、``app``（深墨蓝圆角图标底）、``horizontal``（左图右字）。"""
    if kind == "mark":
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">\n'
            f"  {_DEFS}\n  {_mark_inner_svg()}\n</svg>\n"
        )
    if kind == "app":
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">\n'
            f"  {_DEFS}\n"
            f'  <rect x="0" y="0" width="256" height="256" rx="{256 * CORNER_RADIUS_RATIO:.2f}" fill="{APP_BG_COLOR}"/>\n'
            f'  <rect x="0" y="0" width="256" height="256" rx="{256 * CORNER_RADIUS_RATIO:.2f}" fill="url(#appBgGrad)"/>\n'
            f'  <rect x="1.5" y="1.5" width="253" height="253" rx="{256 * CORNER_RADIUS_RATIO - 1.5:.2f}" '
            f'fill="none" stroke="{BRAND_CYAN}" stroke-opacity="0.24" stroke-width="2"/>\n'
            f'  <g transform="translate(128,128) scale(0.88) translate(-128,-128)">\n'
            f"    {_mark_inner_svg()}\n  </g>\n</svg>\n"
        )
    if kind == "horizontal":
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="256" viewBox="0 0 980 256">\n'
            f"  {_DEFS}\n"
            f'  <g transform="translate(14,14) scale(0.89)">\n'
            f"    {_mark_inner_svg()}\n  </g>\n"
            f'  <text x="276" y="128" font-family=\'{FONT_FAMILY}\' font-size="78" font-weight="bold" '
            f'fill="url(#brandGrad)" letter-spacing="1">NeuroCU</text>\n'
            f'  <text x="280" y="184" font-family=\'{FONT_FAMILY}\' font-size="31" font-weight="normal" '
            f'fill="#64748B" letter-spacing="4">神枢 · 仿生视觉执行体</text>\n'
            "</svg>\n"
        )
    raise ValueError(f"unknown logo kind: {kind!r} (expected 'mark', 'app' or 'horizontal')")


def get_logo_svg(kind: str = "mark") -> str:
    return build_logo_svg(kind)


LOGO_MARK_SVG = build_logo_svg("mark")
LOGO_APP_SVG = build_logo_svg("app")
LOGO_HORIZONTAL_SVG = build_logo_svg("horizontal")


def _draw_round_arc(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, w: float,
                    a0: float, a1: float, fill: int) -> None:
    """按 SVG 圆心线宽语义绘制圆头弧线（Pillow arc 线宽向内生长，故外扩 w/2 补偿）。"""
    half = w / 2.0
    rb = r + half
    bbox = [cx - rb, cy - rb, cx + rb, cy + rb]
    width_px = max(1, int(round(w)))
    draw.arc(bbox, start=a0, end=a1, fill=fill, width=width_px)
    # 圆头端帽
    cap_r = width_px / 2.0
    for deg in (a0, a1):
        rad = math.radians(deg)
        px = cx + r * math.cos(rad)
        py = cy + r * math.sin(rad)
        draw.ellipse([px - cap_r, py - cap_r, px + cap_r, py + cap_r], fill=fill)


@lru_cache(maxsize=32)
def _brand_gradient_rgba(s: int) -> Image.Image:
    # 纯 Pillow 生成对角线性渐变（左上 #22D3EE -> 右下 #34D399）
    big = int(s * 1.45)
    ramp = Image.linear_gradient("L").resize((big, big), Image.BICUBIC).rotate(45, resample=Image.BICUBIC)
    left = (big - s) // 2
    top = (big - s) // 2
    ramp = ramp.crop((left, top, left + s, top + s))
    grad = ImageOps.colorize(ramp, black=BRAND_CYAN, white=BRAND_EMERALD).convert("RGBA")
    return grad


def _mix_rgb(c0: Tuple[int, int, int], c1: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1))


def _draw_core_pillow(img: Image.Image, cx: float, cy: float, r: float, scale: float) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    # 柔光晕
    for rad, alpha in ((37.0 * scale, 26), (31.5 * scale, 36)):
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(34, 211, 238, alpha))
    # 径向同心渐变（与 SVG coreGrad 色标一致，焦点略向左上偏）
    stops = (
        (0.0, _hex_to_rgb(FOCUS_HIGHLIGHT)),
        (0.34, _hex_to_rgb("#7CEBFA")),
        (0.70, _hex_to_rgb(BRAND_CYAN)),
        (1.0, _hex_to_rgb(BRAND_EMERALD)),
    )

    def color_at(t: float) -> Tuple[int, int, int]:
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t <= t1:
                return _mix_rgb(c0, c1, (t - t0) / (t1 - t0))
        return stops[-1][1]

    steps = 56
    for i in range(steps, 0, -1):
        frac = i / steps
        # 圆心从 (cx-0.36r, cy-0.375r) 过渡到正圆心
        shift = frac
        ccx = cx - 0.36 * r * shift
        ccy = cy - 0.375 * r * shift
        rr = r * frac + 0.6 * scale
        col = color_at(frac)
        d.ellipse([ccx - rr, ccy - rr, ccx + rr, ccy + rr], fill=col + (255,))
    # 高光椭圆（用正圆多边形模拟旋转椭圆）
    ex, ey = cx - 6.5 * scale, cy - 7.5 * scale
    rx, ry = 7.2 * scale, 4.2 * scale
    ang = math.radians(-32.0)
    ca, sa = math.cos(ang), math.sin(ang)
    pts = []
    for i in range(48):
        t = 2 * math.pi * i / 48
        lx, ly = rx * math.cos(t), ry * math.sin(t)
        pts.append((ex + lx * ca - ly * sa, ey + lx * sa + ly * ca))
    d.polygon(pts, fill=_hex_to_rgb(FOCUS_HIGHLIGHT) + (224,))


@lru_cache(maxsize=32)
def draw_logo_rgba(size: int, bg_rounded: bool = False) -> Image.Image:
    """纯 Pillow 绘制 Logo RGBA 图像（4x 超采样 + LANCZOS 缩放，边缘抗锯齿顺滑）。

    :param size: 输出正方形边长（像素，正整数，上限 2048）。
    :param bg_rounded: True 时绘制深墨蓝 ``#0B1526`` 圆角矩形底（圆角半径 22%）；False 为透明底纯图形。
    :return: ``PIL.Image.Image``，模式 ``RGBA``，尺寸 ``(size, size)``。
    """
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size > 2048:
        raise ValueError(f"size must be an int in 1..2048, got {size!r}")
    if not isinstance(bg_rounded, bool):
        raise ValueError("bg_rounded must be a bool")

    s = size * 4
    k = s / 256.0
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))

    if bg_rounded:
        radius = int(round(256 * CORNER_RADIUS_RATIO * k))
        # 平滑径向底渐变（#142A47 -> #0B1526），无硬边
        rad_l = Image.radial_gradient("L").resize((s, s), Image.BICUBIC)
        bg_grad = ImageOps.colorize(rad_l, black="#142A47", white=APP_BG_COLOR).convert("RGBA")
        corner_mask = Image.new("L", (s, s), 0)
        ImageDraw.Draw(corner_mask).rounded_rectangle([0, 0, s - 1, s - 1], radius=radius, fill=255)
        bg_grad.putalpha(corner_mask)
        img = Image.alpha_composite(img, bg_grad)
        d_bg = ImageDraw.Draw(img, "RGBA")
        d_bg.rounded_rectangle(
            [1.5 * k, 1.5 * k, s - 1.5 * k, s - 1.5 * k],
            radius=radius - int(1.5 * k),
            outline=(34, 211, 238, 60),
            width=max(1, int(round(2.0 * k))),
        )

    # 若带圆角底，图形整体缩放 0.88 与 SVG app 版一致
    mark_scale = 0.88 if bg_rounded else 1.0
    cx = cy = 128.0 * k

    def tr(r: float) -> float:
        return r * k * mark_scale

    # 弧环、突触与外展分支统一画进亮度蒙版，再贴品牌渐变
    mask = Image.new("L", (s, s), 0)
    dm = ImageDraw.Draw(mask)

    for r, w, segs in _ARC_RINGS:
        for a0, a1 in segs:
            _draw_round_arc(dm, cx, cy, tr(r), w * k * mark_scale, a0, a1, 255)

    ra, wa, off0, off1 = _DENDRITE_ARC
    for deg in _NODE_ANGLES:
        _draw_round_arc(
            dm, cx, cy, tr(ra), wa * k * mark_scale,
            deg + off0, deg + off1, 225,
        )
        for (r0, o0), (r1, o1), w in _DENDRITE_BRANCHES:
            x0 = cx + tr(r0) * math.cos(math.radians(deg + o0))
            y0 = cy + tr(r0) * math.sin(math.radians(deg + o0))
            x1 = cx + tr(r1) * math.cos(math.radians(deg + o1))
            y1 = cy + tr(r1) * math.sin(math.radians(deg + o1))
            dm.line([(x0, y0), (x1, y1)], fill=220, width=max(1, int(round(w * k * mark_scale))))
            cap = (w * k * mark_scale) / 2.0
            for px, py in ((x0, y0), (x1, y1)):
                dm.ellipse([px - cap, py - cap, px + cap, py + cap], fill=220)

    # 突触外圈细环
    for deg in _NODE_ANGLES:
        rad = math.radians(deg)
        nx = cx + tr(_NODE_RADIUS_RING) * math.cos(rad)
        ny = cy + tr(_NODE_RADIUS_RING) * math.sin(rad)
        hr = tr(_NODE_HALO_R)
        dm.ellipse([nx - hr, ny - hr, nx + hr, ny + hr], outline=192,
                   width=max(1, int(round(2.3 * k * mark_scale))))

    grad = _brand_gradient_rgba(s).copy()
    grad.putalpha(mask)
    img = Image.alpha_composite(img, grad)

    # 节点亮核（在渐变之上）
    d_core = ImageDraw.Draw(img, "RGBA")
    for deg in _NODE_ANGLES:
        rad = math.radians(deg)
        nx = cx + tr(_NODE_RADIUS_RING) * math.cos(rad)
        ny = cy + tr(_NODE_RADIUS_RING) * math.sin(rad)
        nr = tr(_NODE_CORE_R)
        d_core.ellipse([nx - nr, ny - nr, nx + nr, ny + nr], fill=(92, 226, 242, 255))
        d_core.ellipse([nx - nr * 0.55, ny - nr * 0.62, nx + nr * 0.35, ny + nr * 0.28],
                       fill=(186, 247, 255, 235))

    _draw_core_pillow(img, cx, cy, tr(_CORE_R), k * mark_scale)

    out = img.resize((size, size), Image.LANCZOS)
    return out.copy()
