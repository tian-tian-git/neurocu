"""Explicit coordinate-space conversions for NeuroCU provider adapters.

Why this module exists
----------------------
Every vendor normalizes coordinates differently and the difference is the single
most common integration bug (see ``model_api_specs_2027/INTEGRATION_GUIDE_EN.md``,
"TL;DR - the ten traps that actually bite"):

* Anthropic ``computer_toolset_20260801`` / ``computer_20251124`` /
  ``computer_20250124``: pixels of the screenshot you returned (specs id
  ``anthropic_computer_toolset_20260801``).
* OpenAI Responses ``computer`` tool: pixels of the screenshot supplied in
  ``computer_call_output`` (specs id ``openai_responses_computer_tool``).
* Google Gemini ``computer_use`` (Interactions API): normalized integers 0-999
  (specs id ``google_gemini_computer_use_interactions``).
* ByteDance UI-TARS: 0-1000 grid relative to the smart-resized image, factor=1000
  (specs id ``bytedance_ui_tars_1_5_7b``).
* Alibaba Qwen3-VL: relative coordinates on the Qwen ecosystem 0-1000 grid
  (specs id ``alibaba_qwen3_vl_series``); Qwen2.5-VL used ABSOLUTE pixels.
* Qwen-CUA: normalized 0..999 grid (specs id ``qwen_cua_xlangai``).

The rules fixed here (and asserted by ``tests/test_coord_spaces.py``)
---------------------------------------------------------------------
NeuroCU contracts are frozen: ``neurocu.contracts`` stores screen PHYSICAL PIXELS
with origin top-left, and its ``from_norm1000`` / ``norm1000`` helpers define

    px = nx * screen_w / 1000.0          (contracts.from_norm1000)

Therefore:

**norm1000** (NeuroCU canonical 0-1000 grid)
    ``px = x * screen_w / 1000.0`` then clamp to ``[0, screen_w - 1]``.
    This is *exactly* ``contracts.from_norm1000`` for every in-range input
    ``0 <= x <= 999``; only ``x == 1000`` (which the contract maps to the
    off-screen coordinate ``screen_w``) is clamped to the last addressable
    pixel ``screen_w - 1``.  We deliberately do NOT use ``(screen_w - 1)`` in
    the divisor because the contract is frozen and a second formula would make
    the same number mean two different pixels in two layers.

**norm999** (Gemini, Qwen-CUA: integers 0..999 inclusive)
    ``px = x * screen_w / 999.0`` then clamp to ``[0, screen_w - 1]``.
    ``scale_max`` is 999, not 1000: the grid has 1000 discrete levels whose
    last level (999) is the right/bottom edge of the screen.  With divisor 999
    the value 999 lands on (and is clamped to) the last pixel; with divisor
    1000 the top of the grid would never reach the edge.  Vendor sample code
    divides by 1000 (``x / 1000 * screen_width``); on screens up to ~2000 px the
    two conventions differ by less than one pixel (999/999 vs 999/1000 of the
    width), which is inside the cross-vendor tolerance of 1.5 px asserted in
    the tests.  Choose ONE rule - this one - and never mix it with norm1000.

**pixels** (Anthropic, OpenAI, Qwen2.5-VL)
    Identity, clamped to ``[0, screen_w - 1]`` x ``[0, screen_h - 1]``.

All converters clamp so that a model that emits 1000, 1500 or -5 can never
produce a point outside the screen.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

from neurocu.contracts import from_norm1000, norm1000

SPACE_PIXELS = "pixels"
SPACE_NORM_1000 = "norm1000"
SPACE_NORM_999 = "norm999"

VALID_SPACES: tuple[str, ...] = (SPACE_PIXELS, SPACE_NORM_1000, SPACE_NORM_999)

_SPACE_ALIASES: dict[str, str] = {
    "pixels": SPACE_PIXELS,
    "pixel": SPACE_PIXELS,
    "px": SPACE_PIXELS,
    "screen": SPACE_PIXELS,
    "norm1000": SPACE_NORM_1000,
    "norm_1000": SPACE_NORM_1000,
    "0-1000": SPACE_NORM_1000,
    "norm999": SPACE_NORM_999,
    "norm_999": SPACE_NORM_999,
    "0-999": SPACE_NORM_999,
}

NORM1000_SCALE_MAX = 1000
NORM999_SCALE_MAX = 999


def _validate_screen(screen_w: int, screen_h: int) -> None:
    if int(screen_w) <= 0 or int(screen_h) <= 0:
        raise ValueError(f"screen size must be positive, got {screen_w!r}x{screen_h!r}")


def _normalize_space(space: str) -> str:
    key = str(space).strip().lower()
    if key not in _SPACE_ALIASES:
        raise ValueError(f"unknown coordinate space {space!r}; expected one of {VALID_SPACES}")
    return _SPACE_ALIASES[key]


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` into ``[lo, hi]`` (inclusive); non-finite raises ValueError (A02)."""
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError("non-finite coordinate")
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def clamp_to_screen(x: float, y: float, screen_w: int, screen_h: int) -> tuple[float, float]:
    """Clamp a screen point to the addressable pixel range ``[0, w-1] x [0, h-1]``."""
    _validate_screen(screen_w, screen_h)
    return (
        clamp(float(x), 0.0, float(screen_w - 1)),
        clamp(float(y), 0.0, float(screen_h - 1)),
    )


def norm_range_to_screen(
    x: float, y: float, scale_max: int, screen_w: int, screen_h: int
) -> tuple[float, float]:
    """Generic linear normalized grid ``0..scale_max`` -> screen pixels.

    Formula (the only one used in this package)::

        px = x * screen_w / scale_max      (then clamped to [0, screen_w - 1])
        py = y * screen_h / scale_max      (then clamped to [0, screen_h - 1])

    ``scale_max`` is the largest value of the grid: 1000 for a 0-1000 grid,
    999 for a 0-999 grid.  ``0`` maps to pixel ``0``; ``scale_max`` maps to the
    right/bottom edge coordinate ``screen_w`` / ``screen_h`` and is clamped to
    the last addressable pixel ``screen_w - 1`` / ``screen_h - 1``.
    """
    _validate_screen(screen_w, screen_h)
    if int(scale_max) <= 0:
        raise ValueError(f"scale_max must be positive, got {scale_max!r}")
    px = float(x) * float(screen_w) / float(scale_max)
    py = float(y) * float(screen_h) / float(scale_max)
    return clamp_to_screen(px, py, screen_w, screen_h)


def norm1000_to_screen(x: float, y: float, screen_w: int, screen_h: int) -> tuple[float, float]:
    """Canonical NeuroCU 0-1000 grid -> screen pixels.

    Delegates to ``neurocu.contracts.from_norm1000`` (px = x * screen_w / 1000)
    and then clamps to ``[0, screen_w - 1]`` so that the boundary value 1000
    cannot escape the screen.  Identical to the contract for 0 <= x <= 999.
    """
    _validate_screen(screen_w, screen_h)
    px, py = from_norm1000(x, y, screen_w, screen_h)
    return clamp_to_screen(px, py, screen_w, screen_h)


def norm999_to_screen(x: float, y: float, screen_w: int, screen_h: int) -> tuple[float, float]:
    """Vendor 0..999 grid (Gemini, Qwen-CUA) -> screen pixels.

    ``px = x * screen_w / 999.0`` (scale_max = 999), clamped to the screen.
    """
    return norm_range_to_screen(x, y, NORM999_SCALE_MAX, screen_w, screen_h)


def pixels_to_screen(x: float, y: float, screen_w: int, screen_h: int) -> tuple[float, float]:
    """Identity for pixel-space vendors, clamped to the addressable screen."""
    return clamp_to_screen(x, y, screen_w, screen_h)


def _round_half_up(value: float) -> int:
    """Deterministic non-negative rounding (avoids banker's rounding surprises)."""
    return int(math.floor(float(value) + 0.5))


def screen_to_norm1000(px: float, py: float, screen_w: int, screen_h: int) -> tuple[int, int]:
    """Screen pixels -> 0..1000 integer grid, using ``contracts.norm1000``."""
    _validate_screen(screen_w, screen_h)
    cx, cy = clamp_to_screen(px, py, screen_w, screen_h)
    return norm1000(cx, cy, screen_w, screen_h)


def screen_to_norm999(px: float, py: float, screen_w: int, screen_h: int) -> tuple[int, int]:
    """Screen pixels -> 0..999 integer grid: ``round(px * 999 / screen_w)``."""
    _validate_screen(screen_w, screen_h)
    cx, cy = clamp_to_screen(px, py, screen_w, screen_h)
    nx = _round_half_up(cx * float(NORM999_SCALE_MAX) / float(screen_w))
    ny = _round_half_up(cy * float(NORM999_SCALE_MAX) / float(screen_h))
    return (int(clamp(nx, 0, NORM999_SCALE_MAX)), int(clamp(ny, 0, NORM999_SCALE_MAX)))


def to_int_pixel(x: float, y: float, screen_w: int, screen_h: int) -> tuple[int, int]:
    """Clamp then round a screen-space float point to integer pixel indices."""
    cx, cy = clamp_to_screen(x, y, screen_w, screen_h)
    ix = int(clamp(_round_half_up(cx), 0, int(screen_w) - 1))
    iy = int(clamp(_round_half_up(cy), 0, int(screen_h) - 1))
    return ix, iy


def to_screen(x: float, y: float, space: str, screen_w: int, screen_h: int) -> tuple[float, float]:
    """Convert vendor coordinates in ``space`` to screen pixels (clamped)."""
    key = _normalize_space(space)
    if key == SPACE_NORM_1000:
        return norm1000_to_screen(x, y, screen_w, screen_h)
    if key == SPACE_NORM_999:
        return norm999_to_screen(x, y, screen_w, screen_h)
    return pixels_to_screen(x, y, screen_w, screen_h)


def from_screen(px: float, py: float, space: str, screen_w: int, screen_h: int) -> tuple[float, float]:
    """Inverse of :func:`to_screen`; pixel space returns the clamped float point."""
    key = _normalize_space(space)
    if key == SPACE_NORM_1000:
        nx, ny = screen_to_norm1000(px, py, screen_w, screen_h)
        return float(nx), float(ny)
    if key == SPACE_NORM_999:
        nx, ny = screen_to_norm999(px, py, screen_w, screen_h)
        return float(nx), float(ny)
    return clamp_to_screen(px, py, screen_w, screen_h)


def round_trip_error(
    space: str, screen_w: int, screen_h: int, samples: Iterable[int] | None = None
) -> dict[str, Any]:
    """Measure ``grid -> screen -> grid -> screen`` error over the whole grid.

    Returns ``{"space", "samples", "max_error_px", "max_error_at"}`` where the
    error is the Euclidean distance in pixels between the first and the second
    screen-space conversion of the same grid value.
    """
    key = _normalize_space(space)
    if key == SPACE_PIXELS:
        xs = list(samples) if samples is not None else [0, screen_w // 2, screen_w - 1]
        ys = xs if samples is not None else [0, screen_h // 2, screen_h - 1]
        max_err, at = 0.0, (0, 0)
        for x in xs:
            for y in ys:
                p1 = pixels_to_screen(x, y, screen_w, screen_h)
                p2 = pixels_to_screen(*from_screen(*p1, SPACE_PIXELS, screen_w, screen_h), screen_w, screen_h)
                err = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                if err > max_err:
                    max_err, at = err, (x, y)
        return {"space": key, "samples": len(xs) * len(ys), "max_error_px": round(max_err, 6), "max_error_at": at}

    scale_max = NORM1000_SCALE_MAX if key == SPACE_NORM_1000 else NORM999_SCALE_MAX
    values = list(samples) if samples is not None else list(range(0, scale_max + 1))
    max_err, at = 0.0, (0, 0)
    for v in values:
        p1 = to_screen(v, v, key, screen_w, screen_h)
        g = from_screen(p1[0], p1[1], key, screen_w, screen_h)
        p2 = to_screen(g[0], g[1], key, screen_w, screen_h)
        err = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        if err > max_err:
            max_err, at = err, (v, v)
    return {"space": key, "samples": len(values), "max_error_px": round(max_err, 6), "max_error_at": at}
