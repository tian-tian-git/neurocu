"""Anthropic Claude computer-use adapter (``computer_toolset_20260801`` + legacy tools).

Spec basis (``model_api_specs_2027/specs.json``, verified 2027-01-01):
  * id ``anthropic_computer_toolset_20260801`` - GA toolset; 17 member tools; each
    call is a ``tool_use`` block whose ``name`` is the member name and which carries
    ``"toolset_name": "computer"``; coordinates are PIXELS of the screenshot you
    returned; no ``display_width_px`` / ``display_height_px``.
  * id ``anthropic_computer_20251124`` - beta tool ``name="computer"`` with
    ``input.action``; pixel space of the declared display; ``zoom`` requires
    ``enable_zoom``.
  * id ``anthropic_computer_20250124`` - earlier beta tool, no ``zoom``.

Both encodings are normalised to one internal ``(member_name, input)`` pair before
mapping to :class:`neurocu.contracts.MotorAction`.
"""
from __future__ import annotations

import base64
import math
from typing import Any

from neurocu.contracts import ActionType, BBox, MotorAction, TargetRef

from . import coord_spaces as cs

# ---------------------------------------------------------------------------
# Spec constants (specs.json -> anthropic_computer_toolset_20260801)
# ---------------------------------------------------------------------------
TOOLSET_TYPE = "computer_toolset_20260801"
LEGACY_TOOL_TYPES = ("computer_20251124", "computer_20250124")
BETA_HEADERS = {
    "computer_20251124": "computer-use-2025-11-24",
    "computer_20250124": "computer-use-2025-01-24",
}

TOOLSET_MEMBER_TOOLS: tuple[str, ...] = (
    "screenshot", "zoom", "left_click", "right_click", "middle_click", "double_click",
    "triple_click", "left_click_drag", "mouse_move", "left_mouse_down", "left_mouse_up",
    "cursor_position", "scroll", "type", "key", "hold_key", "wait",
)

#: Newer models accept up to 2,576 px on the long edge and 4,784 visual tokens
#: (28x28 px patches). Earlier models: 1,568 px and about 1.15 MP.
NEW_MAX_LONG_EDGE = 2576
NEW_MAX_VISUAL_TOKENS = 4784
OLDER_MAX_LONG_EDGE = 1568
OLDER_MAX_MEGAPIXELS = 1.15
PATCH_PX = 28

_SCROLL_DIRECTIONS = {"up": -1, "down": 1, "left": -1, "right": 1}
_DEFAULT_SCROLL_AMOUNT = 3
_DEFAULT_WAIT_SECONDS = 1.0
_MAX_HOLD_SECONDS = 300.0


# ---------------------------------------------------------------------------
# Small parsing helpers (tolerant: malformed input -> None, never an exception)
# ---------------------------------------------------------------------------
def _as_point(value: Any) -> tuple[float, float] | None:
    """Accept ``[x, y]`` / ``(x, y)`` / ``{"x": .., "y": ..}``; reject anything else."""
    if isinstance(value, dict):
        if "x" in value and "y" in value:
            value = [value["x"], value["y"]]
        else:
            return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            fx, fy = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
        return (fx, fy) if (math.isfinite(fx) and math.isfinite(fy)) else None
    return None


def _as_float(value: Any, default: float | None = None) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _extension_target(inp: dict) -> TargetRef | None:
    """Optional NeuroCU extension fields: ``ref`` (dict or text) or ``index``.

    Priority (brief + contracts.py): semantic reference first, raw pixel point last.
    """
    ref = inp.get("ref")
    if isinstance(ref, dict) and isinstance(ref.get("by"), str) and ref.get("by"):
        by = str(ref["by"])
        if by in ("index", "automation_id", "name", "text", "bbox", "point", "runtime_id"):
            try:
                return TargetRef.from_dict(ref)
            except Exception:  # noqa: BLE001 - malformed extension is ignored, never fatal
                pass
    if isinstance(ref, str) and ref.strip():
        return TargetRef.by_text(ref.strip())
    idx = inp.get("index")
    if isinstance(idx, bool):
        idx = None
    if isinstance(idx, int):
        return TargetRef.by_index(idx)
    if isinstance(idx, str) and idx.strip().lstrip("-").isdigit():
        return TargetRef.by_index(int(idx.strip()))
    return None


def _resolve_point(inp: dict, screen_w: int, screen_h: int) -> tuple[float, float] | None:
    raw = inp.get("coordinate")
    if raw is None:
        raw = inp.get("coordinates")
    pt = _as_point(raw)
    if pt is None:
        return None
    return cs.pixels_to_screen(pt[0], pt[1], screen_w, screen_h)


def _target_for(point: tuple[float, float] | None, ext: TargetRef | None) -> TargetRef | None:
    if ext is not None:
        return ext
    if point is not None:
        return TargetRef.by_point(point[0], point[1])
    return None


def _make(
    action_type: ActionType,
    inp: dict,
    screen_w: int,
    screen_h: int,
    *,
    name: str,
    toolset_name: str | None,
    point: tuple[float, float] | None = None,
    ext: TargetRef | None = None,
    text: str = "",
    scroll_x: int = 0,
    scroll_y: int = 0,
    duration_ms: int = 0,
    to_point: tuple[float, float] | None = None,
    timeout_ms: int = 5000,
    meta: dict | None = None,
) -> MotorAction:
    m = {"vendor": "anthropic", "anthropic_action": name}
    if toolset_name:
        m["toolset_name"] = toolset_name
    if meta:
        m.update(meta)
    return MotorAction(
        action_type=action_type,
        target=_target_for(point, ext),
        x=point[0] if point else None,
        y=point[1] if point else None,
        text=text,
        scroll_x=int(scroll_x),
        scroll_y=int(scroll_y),
        duration_ms=int(duration_ms),
        to_x=to_point[0] if to_point else None,
        to_y=to_point[1] if to_point else None,
        timeout_ms=int(timeout_ms),
        risk="normal",
        expected={},
        meta=m,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def parse_anthropic_tool_use(block: dict, screen_w: int, screen_h: int) -> MotorAction | None:
    """Convert one Anthropic ``tool_use`` block into a NeuroCU ``MotorAction``.

    Accepts both shapes:

    * toolset 20260801 member::

          {"type": "tool_use", "id": "toolu_01", "name": "left_click",
           "toolset_name": "computer", "input": {"coordinate": [512, 384]}}

    * legacy beta tool::

          {"type": "tool_use", "id": "toolu_01", "name": "computer",
           "input": {"action": "left_click", "coordinate": [512, 384]}}

    Returns ``None`` for anything malformed or unknown (unknown action names are
    rejected, never guessed into a click).  ``screenshot`` / ``zoom`` /
    ``cursor_position`` become ``ActionType.FOVEATE`` (a pure visual request,
    never an OS click) with ``meta["purpose"]`` set accordingly.
    """
    if not isinstance(block, dict):
        return None
    btype = block.get("type")
    if btype is not None and btype != "tool_use":
        return None
    inp = block.get("input")
    if not isinstance(inp, dict):
        return None
    name = block.get("name") or block.get("tool_name")
    if not isinstance(name, str) or not name:
        return None

    toolset_name = block.get("toolset_name")
    if name == "computer":
        action = inp.get("action")
        if not isinstance(action, str) or not action:
            return None
        action = action.strip()
    else:
        action = name.strip()

    ext = _extension_target(inp)
    point = _resolve_point(inp, screen_w, screen_h)

    # ---- pointer actions -------------------------------------------------
    # A click/move with neither a pixel point nor a semantic reference is
    # un-actionable: reject it instead of emitting a target-less click.
    pointer_ok = point is not None or ext is not None
    if action == "left_click":
        if not pointer_ok:
            return None
        return _make(ActionType.CLICK, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, point=point, ext=ext)
    if action == "right_click":
        if not pointer_ok:
            return None
        return _make(ActionType.RIGHT_CLICK, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, point=point, ext=ext)
    if action == "middle_click":
        if not pointer_ok:
            return None
        return _make(ActionType.CLICK, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, point=point, ext=ext, meta={"button": "middle"})
    if action == "double_click":
        if not pointer_ok:
            return None
        return _make(ActionType.DOUBLE_CLICK, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, point=point, ext=ext)
    if action == "triple_click":
        if not pointer_ok:
            return None
        return _make(ActionType.CLICK, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, point=point, ext=ext, meta={"clicks": 3})
    if action == "mouse_move":
        if not pointer_ok:
            return None
        return _make(ActionType.MOVE, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, point=point, ext=ext)
    if action in ("left_mouse_down", "left_mouse_up"):
        if not pointer_ok:
            return None
        # Low-level press/release primitives: surfaced as a CLICK with a phase flag so
        # the driver (and the guard) can treat them as half-actions, not full clicks.
        return _make(ActionType.CLICK, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, point=point, ext=ext,
                     meta={"button": "left", "phase": "down" if action.endswith("down") else "up", "low_level": True})
    if action == "left_click_drag":
        start = _as_point(inp.get("start_coordinate"))
        end = _as_point(inp.get("coordinate") if inp.get("coordinate") is not None else inp.get("end_coordinate"))
        if start is None and end is None:
            return None
        if start is None:
            # No explicit start: drag begins at the current cursor (no point hint).
            s_pt = None
        else:
            s_pt = cs.pixels_to_screen(start[0], start[1], screen_w, screen_h)
        e_pt = cs.pixels_to_screen(end[0], end[1], screen_w, screen_h) if end is not None else None
        m = _make(ActionType.DRAG, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, point=s_pt, ext=ext, to_point=e_pt)
        if s_pt is None and e_pt is not None:
            m.x, m.y = e_pt[0], e_pt[1]
            m.target = _target_for(e_pt, ext)
        return m

    # ---- keyboard / text -------------------------------------------------
    if action == "type":
        text = inp.get("text")
        if not isinstance(text, str):
            return None
        return _make(ActionType.TYPE_TEXT, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, text=text, meta={"has_point": point is not None})
    if action == "key":
        text = inp.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        meta: dict[str, Any] = {}
        repeat = inp.get("repeat")
        if isinstance(repeat, int) and repeat > 1:
            meta["repeat"] = repeat
        return _make(ActionType.PRESS_KEY, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, text=text.strip(), meta=meta or None)
    if action == "hold_key":
        text = inp.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        seconds = _as_float(inp.get("duration"), 1.0) or 0.0
        seconds = max(0.0, min(seconds, _MAX_HOLD_SECONDS))
        return _make(ActionType.PRESS_KEY, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, text=text.strip(),
                     duration_ms=int(round(seconds * 1000)), meta={"hold": True, "duration_s": seconds})

    # ---- scrolling -------------------------------------------------------
    if action == "scroll":
        direction = str(inp.get("scroll_direction") or "").strip().lower()
        if direction not in _SCROLL_DIRECTIONS:
            return None
        amount = _as_float(inp.get("scroll_amount"), None)
        defaulted = amount is None
        if amount is None:
            amount = float(_DEFAULT_SCROLL_AMOUNT)
        amount = abs(int(round(amount)))
        sign = _SCROLL_DIRECTIONS[direction]
        sx = sign * amount if direction in ("left", "right") else 0
        sy = sign * amount if direction in ("up", "down") else 0
        return _make(ActionType.SCROLL, inp, screen_w, screen_h, name=action, toolset_name=toolset_name, point=point, ext=ext,
                     scroll_x=sx, scroll_y=sy,
                     meta={"direction": direction, "amount": amount, "amount_defaulted": defaulted})

    # ---- waiting ---------------------------------------------------------
    if action == "wait":
        seconds = _as_float(inp.get("duration"), _DEFAULT_WAIT_SECONDS)
        if seconds is None or seconds < 0:
            seconds = _DEFAULT_WAIT_SECONDS
        seconds = min(seconds, _MAX_HOLD_SECONDS)
        ms = int(round(seconds * 1000))
        return _make(ActionType.WAIT, inp, screen_w, screen_h, name=action, toolset_name=toolset_name,
                     duration_ms=ms, timeout_ms=max(5000, ms + 1000), meta={"duration_s": seconds})

    # ---- pure visual requests (never an OS click) --------------------------
    if action == "screenshot":
        return _make(ActionType.FOVEATE, inp, screen_w, screen_h, name=action, toolset_name=toolset_name,
                     meta={"purpose": "screenshot", "os_side_effect": False})
    if action == "cursor_position":
        return _make(ActionType.FOVEATE, inp, screen_w, screen_h, name=action, toolset_name=toolset_name,
                     meta={"purpose": "cursor_position", "os_side_effect": False})
    if action == "zoom":
        region = inp.get("region")
        if not (isinstance(region, (list, tuple)) and len(region) == 4):
            return None
        try:
            x0, y0, x1, y1 = (float(v) for v in region)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            return None
        p0 = cs.pixels_to_screen(min(x0, x1), min(y0, y1), screen_w, screen_h)
        p1 = cs.pixels_to_screen(max(x0, x1), max(y0, y1), screen_w, screen_h)
        box = BBox.from_xyxy(p0[0], p0[1], p1[0], p1[1])
        m = _make(ActionType.FOVEATE, inp, screen_w, screen_h, name=action, toolset_name=toolset_name,
                  point=(box.cx, box.cy),
                  meta={"purpose": "zoom", "region": [p0[0], p0[1], p1[0], p1[1]], "os_side_effect": False})
        m.target = ext if ext is not None else TargetRef.by_bbox(box.x, box.y, box.w, box.h)
        return m

    return None


def parse_anthropic_blocks(blocks: list, screen_w: int, screen_h: int) -> list[MotorAction]:
    """Parse every ``tool_use`` block in an assistant ``content`` array (batch turn).

    Non-``tool_use`` blocks (text, thinking) and malformed items are skipped.
    """
    out: list[MotorAction] = []
    if not isinstance(blocks, (list, tuple)):
        return out
    for b in blocks:
        act = parse_anthropic_tool_use(b, screen_w, screen_h)
        if act is not None:
            out.append(act)
    return out


def build_tool_result(
    tool_use_id: str,
    result_summary: str,
    screenshot_png: bytes | str | None = None,
    is_error: bool = False,
) -> dict:
    """Build the Anthropic user message carrying a ``tool_result`` block.

    Format (specs.json anthropic entries): the image is an Anthropic image block
    ``{"type": "image", "source": {"type": "base64", "media_type": "image/png",
    "data": "<raw base64>"}}`` - raw base64, **without** the
    ``data:image/png;base64,`` data-URL prefix.  The screenshot is placed before
    the text summary inside ``tool_result.content``.

    ``screenshot_png`` accepts raw PNG bytes (base64-encoded here) or an already
    encoded string (a ``data:`` prefix, if present, is stripped).
    """
    content: list[dict] = []
    if screenshot_png is not None:
        b64 = _coerce_base64(screenshot_png)
        if b64:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": b64},
            })
    content.append({"type": "text", "text": str(result_summary)})
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": str(tool_use_id),
                "content": content,
                "is_error": bool(is_error),
            }
        ],
    }


def _coerce_base64(payload: bytes | str) -> str:
    if isinstance(payload, (bytes, bytearray)):
        return base64.b64encode(bytes(payload)).decode("ascii")
    if isinstance(payload, str):
        s = payload.strip()
        if s.startswith("data:") and "," in s:
            s = s.split(",", 1)[1]
        return "".join(s.split())
    return ""


# ---------------------------------------------------------------------------
# Screenshot size helpers (specs.json: oversized tool_result images are REJECTED)
# ---------------------------------------------------------------------------
def image_visual_tokens(width: int, height: int) -> int:
    """``ceil(width / 28) * ceil(height / 28)`` visual tokens for a screenshot."""
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("image dimensions must be positive")
    return math.ceil(int(width) / PATCH_PX) * math.ceil(int(height) / PATCH_PX)


def check_screenshot_limits(width: int, height: int, newer_model: bool = True) -> dict:
    """Check a screenshot against Anthropic's computer-use image limits.

    Newer models (all models supporting ``computer_toolset_20260801``): long edge
    <= 2,576 px and <= 4,784 visual tokens.  Earlier models: long edge <= 1,568 px
    and about 1.15 MP.  The API rejects an oversized ``tool_result`` image with a
    validation error instead of downscaling it, so callers must resize first.
    """
    tokens = image_visual_tokens(width, height)
    long_edge = max(int(width), int(height))
    if newer_model:
        ok = long_edge <= NEW_MAX_LONG_EDGE and tokens <= NEW_MAX_VISUAL_TOKENS
        limits = {"max_long_edge": NEW_MAX_LONG_EDGE, "max_visual_tokens": NEW_MAX_VISUAL_TOKENS}
    else:
        ok = long_edge <= OLDER_MAX_LONG_EDGE and (int(width) * int(height)) <= int(OLDER_MAX_MEGAPIXELS * 1_000_000)
        limits = {"max_long_edge": OLDER_MAX_LONG_EDGE, "max_megapixels": OLDER_MAX_MEGAPIXELS}
    return {
        "ok": bool(ok),
        "width": int(width),
        "height": int(height),
        "long_edge": long_edge,
        "visual_tokens": tokens,
        "limits": limits,
        "reason": "" if ok else "screenshot exceeds the computer-use image limit; resize before returning it as a tool_result",
    }
