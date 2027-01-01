"""Open-weights VLM text-output adapters: UI-TARS, Qwen3-VL, Qwen-CUA.

Spec basis (``model_api_specs_2027/specs.json``, verified 2027-01-01)
--------------------------------------------------------------------
``bytedance_ui_tars_1_5_7b``
    Official template (``codes/ui_tars/prompt.py``)::

        Thought: ...
        Action: click(point='<point>x1 y1</point>')
        left_double(point='<point>x1 y1</point>')
        right_single(point='<point>x1 y1</point>')
        drag(start_point='<point>x1 y1</point>', end_point='<point>x2 y2</point>')
        hotkey(key='ctrl c')
        type(content='xxx')
        scroll(point='<point>x1 y1</point>', direction='down or up or right or left')
        wait()
        finished(content='xxx')

    Coordinates are a 0-1000 grid (factor=1000) relative to the smart-resized
    image, mapped back to the original resolution proportionally - i.e. the
    normalized fraction is what matters, so this adapter applies
    :func:`coord_spaces.norm1000_to_screen`.  Legacy forks used
    ``click(start_box='(512, 430)')``; both ``<point>x y</point>`` and
    ``(x, y)`` / ``[x, y]`` values are accepted.

``alibaba_qwen3_vl_series`` vs ``qwen_cua_xlangai``
    Qwen3-VL uses RELATIVE coordinates on the Qwen 0-1000 grid (Qwen2.5-VL used
    ABSOLUTE pixels - supported here as ``model_family="qwen2_5_vl"``).
    Qwen-CUA emits XML ``<tool_call><function=computer_use><parameter=action>
    left_click</parameter><parameter=coordinate>[500, 420]</parameter>`` on a
    normalized 0..999 grid.  The two families therefore use DIFFERENT scales and
    :func:`parse_qwen_text` requires an explicit ``model_family`` - never one
    formula for all Qwen models.
"""
from __future__ import annotations

import math

import json
import re
from typing import Any, Iterable

from neurocu.contracts import ActionType, BBox, MotorAction, TargetRef

from . import coord_spaces as cs

# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
_NUM = r"-?\d+(?:\.\d+)?"


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, str):
        m = re.search(_NUM, value)
        if m:
            try:
                v = float(m.group(0))
            except (ValueError, OverflowError):
                return None
            return v if math.isfinite(v) else None
    return None


def _unescape_uitars(value: str) -> str:
    """Undo the escapes the UI-TARS prompt asks the model to use (\\n, \\', \\")."""
    return (
        value.replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace("\\'", "'")
        .replace('\\"', '"')
        .replace("\\\\", "\\")
    )


def _norm_combo(value: Any) -> str | None:
    if isinstance(value, str):
        s = value.strip().lower()
        if not s:
            return None
        if "+" in s:
            return "+".join(p.strip() for p in s.split("+") if p.strip())
        parts = s.split()
        return "+".join(parts) if parts else None
    if isinstance(value, (list, tuple)):
        parts = [str(k).strip().lower() for k in value if str(k).strip()]
        return "+".join(parts) if parts else None
    return None


def _mk(action_type: ActionType, vendor: str, raw_name: str, *, point: tuple[float, float] | None = None,
        to_point: tuple[float, float] | None = None, text: str = "", scroll_x: int = 0, scroll_y: int = 0,
        duration_ms: int = 0, timeout_ms: int = 5000, meta: dict | None = None,
        target: TargetRef | None = None) -> MotorAction:
    m: dict[str, Any] = {"vendor": vendor, "vlm_action": raw_name}
    if meta:
        m.update(meta)
    if target is None and point is not None:
        target = TargetRef.by_point(point[0], point[1])
    return MotorAction(
        action_type=action_type,
        target=target,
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


# ===========================================================================
# UI-TARS
# ===========================================================================
_UITARS_ACTION_RE = re.compile(r"Action\s*:\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_KWARG_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|[^,()]+)")
_POINT_TAG_RE = re.compile(rf"<\s*point\s*>\s*({_NUM})\s*[,\s]\s*({_NUM})\s*<\s*/\s*point\s*>", re.I)
_PAREN_PAIR_RE = re.compile(rf"\(\s*({_NUM})\s*,\s*({_NUM})\s*\)")
_BRACKET_PAIR_RE = re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*\]")
_BARE_PAIR_RE = re.compile(rf"^\s*({_NUM})\s*[,\s]\s*({_NUM})\s*$")

_UITARS_SCROLL_DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
_UITARS_DEFAULT_SCROLL = 3
_UITARS_WAIT_MS = 5000
_UITARS_DEFAULT_LONG_PRESS_MS = 800

_POINT_KEYS = ("point", "start_box", "box", "coordinate", "position", "coordinates")
_END_KEYS = ("end_point", "end_box", "end", "to", "end_coordinate")


def _extract_balanced(text: str, open_idx: int) -> tuple[str | None, int | None]:
    """Return the text inside the parentheses starting at ``open_idx`` (quote-aware)."""
    depth = 0
    quote: str | None = None
    i = open_idx
    n = len(text)
    start = open_idx + 1
    while i < n:
        ch = text[i]
        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        else:
            if ch in ("'", '"'):
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[start:i], i
        i += 1
    return None, None


def _parse_kwargs(argstr: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in _KWARG_RE.finditer(argstr):
        key = m.group(1).strip()
        raw = m.group(2).strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
            raw = raw[1:-1]
        out[key] = raw
    return out


def _parse_point_value(value: Any) -> tuple[float, float] | None:
    """Extract one (x, y) pair from ``<point>x y</point>``, ``(x, y)``, ``[x, y]`` or ``x y``."""
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = _to_float(value[0]), _to_float(value[1])
        return (x, y) if x is not None and y is not None else None
    if not isinstance(value, str):
        return None
    for rx in (_POINT_TAG_RE, _PAREN_PAIR_RE, _BRACKET_PAIR_RE, _BARE_PAIR_RE):
        m = rx.search(value)
        if m:
            return float(m.group(1)), float(m.group(2))
    return None


def _first_point(args: dict[str, str], keys: Iterable[str]) -> tuple[float, float] | None:
    for k in keys:
        if k in args:
            pt = _parse_point_value(args[k])
            if pt is not None:
                return pt
    return None


def _build_uitars_action(name: str, args: dict[str, str], screen_w: int, screen_h: int) -> MotorAction | None:
    lname = name.strip().lower()
    raw = f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"

    if lname in ("click", "left_click", "left_single"):
        pt = _first_point(args, _POINT_KEYS)
        if pt is None:
            return None
        return _mk(ActionType.CLICK, "uitars", lname, point=cs.norm1000_to_screen(pt[0], pt[1], screen_w, screen_h),
                   meta={"raw_action": raw})
    if lname in ("left_double", "double_click"):
        pt = _first_point(args, _POINT_KEYS)
        if pt is None:
            return None
        return _mk(ActionType.DOUBLE_CLICK, "uitars", lname, point=cs.norm1000_to_screen(pt[0], pt[1], screen_w, screen_h),
                   meta={"raw_action": raw})
    if lname in ("right_single", "right_click"):
        pt = _first_point(args, _POINT_KEYS)
        if pt is None:
            return None
        return _mk(ActionType.RIGHT_CLICK, "uitars", lname, point=cs.norm1000_to_screen(pt[0], pt[1], screen_w, screen_h),
                   meta={"raw_action": raw})
    if lname == "long_press":
        pt = _first_point(args, _POINT_KEYS)
        if pt is None:
            return None
        return _mk(ActionType.CLICK, "uitars", lname, point=cs.norm1000_to_screen(pt[0], pt[1], screen_w, screen_h),
                   duration_ms=_UITARS_DEFAULT_LONG_PRESS_MS, meta={"long_press": True, "raw_action": raw})
    if lname == "drag":
        start = _first_point(args, ("start_point", "start_box", "start", "from", "point"))
        end = _first_point(args, _END_KEYS)
        if start is None or end is None:
            return None
        s = cs.norm1000_to_screen(start[0], start[1], screen_w, screen_h)
        e = cs.norm1000_to_screen(end[0], end[1], screen_w, screen_h)
        return _mk(ActionType.DRAG, "uitars", lname, point=s, to_point=e, meta={"raw_action": raw})
    if lname == "hotkey":
        combo = _norm_combo(args.get("key") if args.get("key") is not None else args.get("keys"))
        if combo is None:
            return None
        return _mk(ActionType.PRESS_KEY, "uitars", lname, text=combo, meta={"raw_action": raw})
    if lname == "type":
        content = args.get("content") if args.get("content") is not None else args.get("text")
        if content is None:
            return None
        return _mk(ActionType.TYPE_TEXT, "uitars", lname, text=_unescape_uitars(str(content)), meta={"raw_action": raw})
    if lname == "scroll":
        # The template placeholder is literally 'down or up or right or left';
        # tolerate it by taking the first whitespace-separated token.
        direction = str(args.get("direction") or "").strip().lower().split(" ")[0] if str(args.get("direction") or "").strip() else ""
        if direction not in _UITARS_SCROLL_DIRECTIONS:
            return None
        pt = _first_point(args, _POINT_KEYS)
        dx, dy = _UITARS_SCROLL_DIRECTIONS[direction]
        amount = _to_float(args.get("amount"))
        defaulted = amount is None
        amount_i = _UITARS_DEFAULT_SCROLL if amount is None else int(round(abs(amount)))
        point = cs.norm1000_to_screen(pt[0], pt[1], screen_w, screen_h) if pt is not None else None
        return _mk(ActionType.SCROLL, "uitars", lname, point=point, scroll_x=dx * amount_i, scroll_y=dy * amount_i,
                   meta={"direction": direction, "amount": amount_i, "amount_defaulted": defaulted, "raw_action": raw})
    if lname == "wait":
        ms = _to_float(args.get("ms"))
        ms_i = int(round(ms)) if ms is not None and ms >= 0 else _UITARS_WAIT_MS
        return _mk(ActionType.WAIT, "uitars", lname, duration_ms=ms_i, timeout_ms=max(5000, ms_i + 1000),
                   meta={"raw_action": raw})
    if lname in ("finished", "done", "terminate"):
        content = args.get("content") if args.get("content") is not None else args.get("text", "")
        return _mk(ActionType.DONE, "uitars", lname, text=_unescape_uitars(str(content)), meta={"raw_action": raw})
    # open_app / press_home / press_back: mobile-only actions, no desktop primitive.
    return None


def _uitars_calls(text: str) -> list[tuple[str, dict[str, str]]]:
    calls: list[tuple[str, dict[str, str]]] = []
    for m in _UITARS_ACTION_RE.finditer(text):
        name = m.group(1)
        open_idx = m.end() - 1
        argstr, _close = _extract_balanced(text, open_idx)
        if argstr is None:
            continue
        calls.append((name, _parse_kwargs(argstr)))
    return calls


def parse_uitars_actions(text: str, screen_w: int, screen_h: int) -> list[MotorAction]:
    """Parse every ``Action: name(...)`` call in a UI-TARS response (in order)."""
    if not isinstance(text, str) or not text.strip():
        return []
    out: list[MotorAction] = []
    for name, args in _uitars_calls(text):
        act = _build_uitars_action(name, args, screen_w, screen_h)
        if act is not None:
            out.append(act)
    return out


def parse_uitars_text(text: str, screen_w: int, screen_h: int) -> MotorAction | None:
    """Parse the FIRST valid UI-TARS ``Action:`` call; ``None`` if none is parsable.

    ``finished`` / ``finished(content='...')`` becomes ``ActionType.DONE``;
    ``wait()`` becomes ``ActionType.WAIT`` with the template's 5 s default.
    Coordinates use the 0-1000 grid (factor=1000) mapped with
    :func:`coord_spaces.norm1000_to_screen`.  Unknown or mobile-only actions
    return ``None`` (never a guessed click).
    """
    actions = parse_uitars_actions(text, screen_w, screen_h)
    return actions[0] if actions else None


# ===========================================================================
# Qwen (Qwen3-VL JSON tool calls, Qwen-CUA XML tool calls, Qwen2.5-VL pixels)
# ===========================================================================
QWEN_FAMILIES: dict[str, str] = {
    "qwen3_vl": cs.SPACE_NORM_1000,     # relative coordinates, Qwen 0-1000 grid
    "qwen_cua": cs.SPACE_NORM_999,      # normalized 0..999 grid
    "qwen2_5_vl": cs.SPACE_PIXELS,      # legacy: absolute pixels
}
DEFAULT_QWEN_FAMILY = "qwen3_vl"

_QWEN_XML_FUNC_RE = re.compile(r"<\s*function\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*>(.*?)<\s*/\s*function\s*>", re.S)
_QWEN_XML_PARAM_RE = re.compile(r"<\s*parameter\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*>(.*?)<\s*/\s*parameter\s*>", re.S)

_QWEN_POINT_FIELDS = ("coordinate", "coordinates", "point", "point_2d", "position", "target_point")
_QWEN_BBOX_FIELDS = ("bbox", "box", "bbox_2d", "target_bbox", "bounding_box")
_QWEN_START_FIELDS = ("start", "start_coordinate", "from", "start_point", "start_box", "start_position")
_QWEN_END_FIELDS = ("end", "end_coordinate", "to", "end_point", "end_box", "end_position")
_QWEN_SCROLL_DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
_QWEN_DEFAULT_SCROLL = 3
_QWEN_DEFAULT_WAIT_MS = 1000
_QWEN_DEFAULT_LONG_PRESS_MS = 800


def _qwen_family_space(model_family: str) -> str:
    key = str(model_family or "").strip().lower()
    if key not in QWEN_FAMILIES:
        raise ValueError(f"unknown Qwen model_family {model_family!r}; expected one of {sorted(QWEN_FAMILIES)}")
    return QWEN_FAMILIES[key]


def _qwen_to_screen(x: float, y: float, model_family: str, screen_w: int, screen_h: int) -> tuple[float, float]:
    return cs.to_screen(x, y, _qwen_family_space(model_family), screen_w, screen_h)


def _numbers(value: Any) -> list[float] | None:
    """Extract numbers from a list/tuple or a string like ``[500, 420]`` / ``<point>..``."""
    if isinstance(value, (list, tuple)):
        nums = [_to_float(v) for v in value]
        return [n for n in nums if n is not None] if all(n is not None for n in nums) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = _to_float(value)
        return [v] if v is not None else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        # bracketed or parenthesised list first
        m = re.search(r"[\[\(]\s*([^\]\)]+)[\]\)]", s)
        if m:
            parts = re.split(r"[,\s]+", m.group(1).strip())
            try:
                vals = [_to_float(p) for p in parts if p]
            except ValueError:
                return None
            return vals if vals and all(v is not None for v in vals) else None
        tag = re.search(r"<\s*point\s*>\s*(.*?)\s*<\s*/\s*point\s*>", s, re.I)
        if tag:
            parts = re.split(r"[,\s]+", tag.group(1).strip())
            try:
                vals = [_to_float(p) for p in parts if p]
            except ValueError:
                return None
            return vals if vals and all(v is not None for v in vals) else None
        parts = re.split(r"[,\s]+", s)
        try:
            nums = [_to_float(p) for p in parts if p]
            return nums if nums and all(v is not None for v in nums) else None
        except ValueError:
            return None
    return None


def _qwen_point_from(args: dict, fields: Iterable[str]) -> tuple[tuple[float, float], dict] | None:
    """Return ``((x, y), info)`` from the first usable point/bbox field."""
    for f in fields:
        if f not in args:
            continue
        nums = _numbers(args[f])
        if not nums:
            continue
        if len(nums) >= 4:
            x1, y1, x2, y2 = nums[0], nums[1], nums[2], nums[3]
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0), {"source_field": f, "kind": "bbox", "raw": nums[:4]}
        if len(nums) >= 2:
            return (nums[0], nums[1]), {"source_field": f, "kind": "point", "raw": nums[:2]}
    # explicit x / y keys
    if "x" in args and "y" in args:
        x, y = _to_float(args.get("x")), _to_float(args.get("y"))
        if x is not None and y is not None:
            return (x, y), {"source_field": "x,y", "kind": "point", "raw": [x, y]}
    return None


def _qwen_text_arg(args: dict) -> str | None:
    for k in ("text", "content", "value", "input", "string"):
        v = args.get(k)
        if isinstance(v, str):
            return v
    return None


def _build_qwen_action(action: str, args: dict, screen_w: int, screen_h: int, model_family: str) -> MotorAction | None:
    lname = action.strip().lower()
    meta_base = {"model_family": model_family, "grid": QWEN_FAMILIES.get(str(model_family).lower(), "?")}

    def mk(action_type: ActionType, *, pt: tuple[float, float] | None = None, to_pt: tuple[float, float] | None = None,
           text: str = "", scroll_x: int = 0, scroll_y: int = 0, duration_ms: int = 0, timeout_ms: int = 5000,
           meta: dict | None = None, target: TargetRef | None = None) -> MotorAction:
        m = dict(meta_base)
        if meta:
            m.update(meta)
        return _mk(action_type, "qwen", lname, point=pt, to_point=to_pt, text=text, scroll_x=scroll_x,
                   scroll_y=scroll_y, duration_ms=duration_ms, timeout_ms=timeout_ms, meta=m, target=target)

    def screen_point(fields: Iterable[str]) -> tuple[tuple[float, float] | None, dict]:
        found = _qwen_point_from(args, fields)
        if found is None:
            return None, {}
        (x, y), info = found
        return _qwen_to_screen(x, y, model_family, screen_w, screen_h), info

    # ---- pointer ---------------------------------------------------------
    if lname in ("click", "left_click", "left_single", "tap"):
        pt, info = screen_point(_QWEN_POINT_FIELDS + _QWEN_BBOX_FIELDS)
        if pt is None:
            return None
        return mk(ActionType.CLICK, pt=pt, meta=info)
    if lname in ("right_click", "right_single"):
        pt, info = screen_point(_QWEN_POINT_FIELDS + _QWEN_BBOX_FIELDS)
        if pt is None:
            return None
        return mk(ActionType.RIGHT_CLICK, pt=pt, meta={**info, "button": "right"})
    if lname == "middle_click":
        pt, info = screen_point(_QWEN_POINT_FIELDS + _QWEN_BBOX_FIELDS)
        if pt is None:
            return None
        return mk(ActionType.CLICK, pt=pt, meta={**info, "button": "middle"})
    if lname in ("double_click", "left_double"):
        pt, info = screen_point(_QWEN_POINT_FIELDS + _QWEN_BBOX_FIELDS)
        if pt is None:
            return None
        return mk(ActionType.DOUBLE_CLICK, pt=pt, meta=info)
    if lname == "triple_click":
        pt, info = screen_point(_QWEN_POINT_FIELDS + _QWEN_BBOX_FIELDS)
        if pt is None:
            return None
        return mk(ActionType.CLICK, pt=pt, meta={**info, "clicks": 3})
    if lname == "long_press":
        pt, info = screen_point(_QWEN_POINT_FIELDS + _QWEN_BBOX_FIELDS)
        if pt is None:
            return None
        ms = _to_float(args.get("duration_ms"))
        if ms is None:
            secs = _to_float(args.get("seconds"))
            ms = secs * 1000.0 if secs is not None else float(_QWEN_DEFAULT_LONG_PRESS_MS)
        return mk(ActionType.CLICK, pt=pt, duration_ms=int(round(max(0.0, ms))), meta={**info, "long_press": True})
    if lname in ("move", "mouse_move", "hover"):
        pt, info = screen_point(_QWEN_POINT_FIELDS + _QWEN_BBOX_FIELDS)
        if pt is None:
            return None
        return mk(ActionType.MOVE, pt=pt, meta=info)

    # ---- drag ------------------------------------------------------------
    if lname == "drag":
        start, s_info = screen_point(_QWEN_START_FIELDS)
        end, e_info = screen_point(_QWEN_END_FIELDS)
        if start is None or end is None:
            return None
        return mk(ActionType.DRAG, pt=start, to_pt=end, meta={"start": s_info, "end": e_info})

    # ---- text / keys -----------------------------------------------------
    if lname in ("type", "type_text", "input_text", "write"):
        text = _qwen_text_arg(args)
        if text is None:
            return None
        return mk(ActionType.TYPE_TEXT, text=_unescape_uitars(text), meta={"press_enter": bool(args.get("press_enter", False))})
    if lname in ("key", "press_key", "hotkey", "keyboard"):
        raw = None
        for k in ("key", "keys", "text", "combo", "shortcut"):
            if k in args:
                raw = args[k]
                break
        combo = _norm_combo(raw)
        if combo is None:
            return None
        return mk(ActionType.PRESS_KEY, text=combo)
    if lname in ("key_down", "key_up"):
        raw = args.get("key") if args.get("key") is not None else args.get("keys")
        combo = _norm_combo(raw)
        if combo is None:
            return None
        return mk(ActionType.PRESS_KEY, text=combo, meta={"phase": "down" if lname.endswith("down") else "up", "low_level": True})

    # ---- scroll ----------------------------------------------------------
    if lname == "scroll":
        direction = str(args.get("direction") or args.get("scroll_direction") or "").strip().lower()
        if direction not in _QWEN_SCROLL_DIRECTIONS:
            dy = _to_float(args.get("delta_y"))
            dx = _to_float(args.get("delta_x"))
            if dy is not None and dy != 0:
                direction = "down" if dy > 0 else "up"
            elif dx is not None and dx != 0:
                direction = "right" if dx > 0 else "left"
            else:
                return None
        amount_raw = None
        for k in ("amount", "magnitude", "magnitude_in_pixels", "pixels", "clicks", "delta", "delta_y", "delta_x"):
            if k in args:
                amount_raw = _to_float(args[k])
                if amount_raw is not None:
                    amount_raw = abs(amount_raw)
                    break
        defaulted = amount_raw is None
        amount = _QWEN_DEFAULT_SCROLL if amount_raw is None else int(round(abs(amount_raw)))
        dx_s, dy_s = _QWEN_SCROLL_DIRECTIONS[direction]
        pt, info = screen_point(_QWEN_POINT_FIELDS)
        return mk(ActionType.SCROLL, pt=pt, scroll_x=dx_s * amount, scroll_y=dy_s * amount,
                  meta={**info, "direction": direction, "amount": amount, "amount_defaulted": defaulted})

    # ---- waiting ---------------------------------------------------------
    if lname == "wait":
        ms = _to_float(args.get("ms") if args.get("ms") is not None else args.get("milliseconds"))
        if ms is None:
            secs = _to_float(args.get("seconds") if args.get("seconds") is not None else args.get("duration"))
            ms = secs * 1000.0 if secs is not None else float(_QWEN_DEFAULT_WAIT_MS)
        ms_i = int(round(max(0.0, ms)))
        return mk(ActionType.WAIT, duration_ms=ms_i, timeout_ms=max(5000, ms_i + 1000))

    # ---- visual-only -----------------------------------------------------
    if lname in ("screenshot", "take_screenshot"):
        return mk(ActionType.FOVEATE, meta={"purpose": "screenshot", "os_side_effect": False})
    if lname == "zoom":
        found = _qwen_point_from(args, ("region",) + _QWEN_BBOX_FIELDS)
        meta: dict[str, Any] = {"purpose": "zoom", "os_side_effect": False}
        target = None
        if found is not None:
            nums = found[1].get("raw") or []
            if found[1].get("kind") == "bbox" and len(nums) == 4:
                p0 = _qwen_to_screen(nums[0], nums[1], model_family, screen_w, screen_h)
                p1 = _qwen_to_screen(nums[2], nums[3], model_family, screen_w, screen_h)
                box = BBox.from_xyxy(p0[0], p0[1], p1[0], p1[1])
                target = TargetRef.by_bbox(box.x, box.y, box.w, box.h)
                meta["region"] = box.to_list()
                return mk(ActionType.FOVEATE, pt=(box.cx, box.cy), meta=meta, target=target)
        return mk(ActionType.FOVEATE, meta=meta)

    # ---- dialogue / termination -------------------------------------------
    if lname in ("ask", "ask_user", "ask_human", "request_user", "clarify"):
        text = _qwen_text_arg(args) or ""
        return mk(ActionType.ASK_HUMAN, text=text)
    if lname in ("fail", "abort", "error"):
        return mk(ActionType.FAIL, text=_qwen_text_arg(args) or "")
    if lname in ("terminate", "finished", "done", "finish", "complete"):
        status = str(args.get("status") or args.get("result") or "").strip().lower()
        success = args.get("success")
        failed = success is False or status in ("fail", "failed", "failure", "error", "unsuccessful")
        text = _qwen_text_arg(args) or ""
        if text == "" and isinstance(args.get("message"), str):
            text = args["message"]
        return mk(ActionType.FAIL if failed else ActionType.DONE, text=text, meta={"status": status or ("fail" if failed else "success")})

    return None


def _iter_json_dicts(text: str) -> list[dict]:
    """Decode every top-level JSON object embedded in ``text`` (fences tolerated)."""
    decoder = json.JSONDecoder()
    out: list[dict] = []
    idx, n = 0, len(text)
    while idx < n:
        if text[idx] == "{":
            try:
                obj, end = decoder.raw_decode(text, idx)
            except Exception:  # noqa: BLE001
                idx += 1
                continue
            if isinstance(obj, dict):
                out.append(obj)
            idx = end
        else:
            idx += 1
    return out


def _json_call_candidates(obj: dict) -> list[tuple[str, dict]]:
    """Turn one decoded JSON object into ``(action, args)`` candidates."""
    cands: list[tuple[str, dict]] = []
    # OpenAI-style {"function": {"name": ..., "arguments": {...}}}
    fn = obj.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("arguments"), (dict, str)):
        args = fn["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:  # noqa: BLE001
                args = None
        if isinstance(args, dict):
            name = str(fn.get("name") or "").strip().lower()
            action = args.get("action") or args.get("name") or (name if name not in ("computer_use", "computer", "") else None)
            if isinstance(action, str) and action.strip():
                cands.append((action.strip(), args))
                return cands
    # {"name": "computer_use", "arguments": {...}}
    if "name" in obj and "arguments" in obj:
        args = obj["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:  # noqa: BLE001
                args = None
        if isinstance(args, dict):
            name = str(obj.get("name") or "").strip().lower()
            action = args.get("action") or args.get("name") or (name if name not in ("computer_use", "computer", "") else None)
            if isinstance(action, str) and action.strip():
                cands.append((action.strip(), args))
                return cands
    # {"action": "click", ...} (bare action object, arguments inline)
    action = obj.get("action")
    if isinstance(action, str) and action.strip():
        args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj
        cands.append((action.strip(), args))
    return cands


def _qwen_candidates(text: str) -> list[tuple[str, dict]]:
    cands: list[tuple[str, dict]] = []
    # 1) Qwen-CUA XML tool calls
    for m in _QWEN_XML_FUNC_RE.finditer(text):
        func = m.group(1).strip()
        body = m.group(2)
        params: dict[str, Any] = {}
        for pm in _QWEN_XML_PARAM_RE.finditer(body):
            params[pm.group(1).strip()] = pm.group(2).strip()
        action = params.get("action") or params.get("name")
        if not isinstance(action, str) or not action.strip():
            if func.lower() not in ("computer_use", "computer"):
                action = func
        if isinstance(action, str) and action.strip():
            cands.append((action.strip(), params))
    # 2) JSON tool calls / bare JSON objects
    for obj in _iter_json_dicts(text):
        cands.extend(_json_call_candidates(obj))
    return cands


def parse_qwen_actions(
    text: str, screen_w: int, screen_h: int, model_family: str = DEFAULT_QWEN_FAMILY
) -> list[MotorAction]:
    """Parse every Qwen action in ``text`` (XML first, then JSON), in order.

    ``model_family`` is REQUIRED to be one of ``"qwen3_vl"`` (relative 0-1000),
    ``"qwen_cua"`` (normalized 0..999) or ``"qwen2_5_vl"`` (absolute pixels).
    """
    _qwen_family_space(model_family)  # validate early (ValueError on unknown family)
    if not isinstance(text, str) or not text.strip():
        return []
    out: list[MotorAction] = []
    for action, args in _qwen_candidates(text):
        act = _build_qwen_action(action, args, screen_w, screen_h, model_family)
        if act is not None:
            out.append(act)
    return out


def parse_qwen_text(
    text: str, screen_w: int, screen_h: int, model_family: str = DEFAULT_QWEN_FAMILY
) -> MotorAction | None:
    """Parse the first valid Qwen action from XML or JSON output; ``None`` otherwise.

    * ``qwen_cua``: XML ``<function=computer_use><parameter=action>left_click
      </parameter><parameter=coordinate>[500, 420]</parameter>`` on a 0..999 grid.
    * ``qwen3_vl``: JSON tool calls ``{"name": "computer_use", "arguments":
      {"action": "click", "coordinate": [x, y]}}`` or bare ``{"action": ...}``
      on the relative 0-1000 grid.  ``bbox``/``box``/``bbox_2d`` values
      ``[x1, y1, x2, y2]`` resolve to the box centre.
    * ``qwen2_5_vl``: legacy absolute pixel coordinates (no normalization).
    """
    actions = parse_qwen_actions(text, screen_w, screen_h, model_family=model_family)
    return actions[0] if actions else None
