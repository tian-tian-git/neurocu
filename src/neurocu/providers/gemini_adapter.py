"""Google Gemini ``computer_use`` (Interactions API) adapter.

Spec basis (``model_api_specs_2027/specs.json``, verified 2027-01-01):
  * id ``google_gemini_computer_use_interactions`` - tool
    ``{"type": "computer_use", "environment": "browser" | "mobile" | "desktop"}``
    on the Interactions API (``client.interactions.create``); the current
    function names are ``click``, ``double_click``, ``triple_click``,
    ``middle_click``, ``right_click``, ``mouse_down``, ``mouse_up``, ``move``,
    ``type``, ``drag_and_drop``, ``wait``, ``press_key``, ``key_down``,
    ``key_up``, ``hotkey``, ``take_screenshot``, ``scroll`` plus browser-only
    ``go_back`` / ``go_forward`` / ``navigate`` and mobile-only ``open_app`` /
    ``list_apps`` / ``long_press``.  The 2025-era names ``click_at`` /
    ``type_text_at`` / ``scroll_at`` / ``hover_at`` / ``key_combination`` /
    ``wait_5_seconds`` do NOT exist in the current docs and are rejected here.
  * Coordinates: ``x``, ``y`` are ``int (0-999)`` - normalized, not pixels.
    This adapter converts with :func:`coord_spaces.norm999_to_screen`
    (``x * screen_w / 999``, clamped).
  * Safety: ``safety_decision`` lives inside ``function_call.arguments`` as
    ``{"explanation", "decision"}`` with decisions allowed /
    ``require_confirmation`` / blocked.  When ``require_confirmation`` (or
    blocked) the action is forced to ``risk="critical"`` and tagged
    ``meta["requires_human_approval"] = True``; the acknowledgement
    (``safety_acknowledgement: True`` inside the action's result dict) is only
    added by :func:`build_gemini_function_response` when the caller explicitly
    passes ``safety_acknowledgement=True``.
"""
from __future__ import annotations

import math

import base64
import json
from typing import Any

from neurocu.contracts import ActionType, MotorAction, TargetRef

from . import coord_spaces as cs

GRID_MAX = 999
_DEFAULT_SCROLL_MAGNITUDE = 300
_MAX_SCROLL_MAGNITUDE = 999
_DEFAULT_WAIT_SECONDS = 1.0
_DEFAULT_LONG_PRESS_MS = 800

#: Function names documented for each environment (specs.json -> function_names).
ENVIRONMENT_FUNCTIONS: dict[str, tuple[str, ...]] = {
    "browser": (
        "click", "double_click", "triple_click", "middle_click", "right_click",
        "mouse_down", "mouse_up", "move", "type", "drag_and_drop", "wait",
        "press_key", "key_down", "key_up", "hotkey", "take_screenshot", "scroll",
        "go_back", "navigate", "go_forward",
    ),
    "mobile": (
        "open_app", "click", "list_apps", "wait", "go_back", "type",
        "drag_and_drop", "long_press", "press_key", "take_screenshot",
    ),
    "desktop": (
        "click", "double_click", "triple_click", "middle_click", "right_click",
        "mouse_down", "mouse_up", "move", "type", "drag_and_drop", "wait",
        "press_key", "key_down", "key_up", "hotkey", "take_screenshot", "scroll",
    ),
}

#: 2025-era names that must NOT be silently accepted.
LEGACY_REJECTED_NAMES: tuple[str, ...] = (
    "click_at", "type_text_at", "scroll_at", "hover_at", "key_combination",
    "wait_5_seconds", "search",
)

_SCROLL_SIGN = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def _coord(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _extract_arguments(part: dict) -> tuple[str, dict, str | None] | None:
    """Return ``(function_name, arguments_dict, call_id)`` or ``None``."""
    obj: Any = part
    if isinstance(obj, dict) and "steps" in obj and isinstance(obj["steps"], list):
        found = None
        for step in obj["steps"]:
            if isinstance(step, dict) and step.get("type") == "function_call":
                found = step
                break
        if found is None:
            return None
        obj = found
    if not isinstance(obj, dict):
        return None
    stype = obj.get("type")
    if stype is not None and stype not in ("function_call", "function_call_step"):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args = obj.get("arguments")
    if args is None:
        args = obj.get("args")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:  # noqa: BLE001
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    call_id = obj.get("call_id") or obj.get("id")
    return name.strip(), args, (str(call_id) if call_id is not None else None)


def _norm_key_combo(value: Any) -> str | None:
    if isinstance(value, str):
        s = value.strip().lower()
        if not s:
            return None
        if "+" in s:
            return s
        parts = s.split()
        return "+".join(parts) if parts else None
    if isinstance(value, (list, tuple)):
        parts = [str(k).strip().lower() for k in value if str(k).strip()]
        return "+".join(parts) if parts else None
    return None


def _point(args: dict, screen_w: int, screen_h: int) -> tuple[float, float] | None:
    x, y = _coord(args.get("x")), _coord(args.get("y"))
    if x is None or y is None:
        return None
    return cs.norm999_to_screen(x, y, screen_w, screen_h)


def _make(action_type: ActionType, name: str, args: dict, screen_w: int, screen_h: int, *,
          point: tuple[float, float] | None = None, text: str = "", scroll_x: int = 0, scroll_y: int = 0,
          duration_ms: int = 0, to_point: tuple[float, float] | None = None, timeout_ms: int = 5000,
          meta: dict | None = None) -> MotorAction:
    m: dict[str, Any] = {"vendor": "gemini", "gemini_function": name}
    if "intent" in args and isinstance(args.get("intent"), str):
        m["intent"] = args["intent"]
    if meta:
        m.update(meta)
    # Safety decision is never auto-approved here.
    decision = args.get("safety_decision")
    if isinstance(decision, dict):
        m["safety_decision"] = dict(decision)
        verdict = str(decision.get("decision") or "").strip().lower()
        if verdict == "require_confirmation":
            m["requires_human_approval"] = True
            m["safety_verdict"] = "require_confirmation"
        elif verdict == "blocked":
            m["requires_human_approval"] = True
            m["safety_verdict"] = "blocked"
            m["blocked"] = True
        else:
            m["safety_verdict"] = verdict or "allowed"
    risk = "critical" if m.get("requires_human_approval") else "normal"
    target = TargetRef.by_point(point[0], point[1]) if point is not None else None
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
        risk=risk,
        expected={},
        meta=m,
    )


def parse_gemini_function_call(part: dict, screen_w: int, screen_h: int) -> MotorAction | None:
    """Convert one Gemini ``function_call`` step into a NeuroCU ``MotorAction``.

    ``part`` is either the step itself (``{"type": "function_call", "name":
    "click", "arguments": {"x": 60, "y": 100}}``) or an interaction object with a
    ``steps`` list (the first ``function_call`` step is used).  ``arguments`` may
    be a dict or a JSON string.  Malformed input, unknown functions and the
    legacy ``*_at`` names return ``None``.
    """
    if not isinstance(part, dict):
        return None
    extracted = _extract_arguments(part)
    if extracted is None:
        return None
    name, args, _call_id = extracted
    lname = name.lower()

    if lname in LEGACY_REJECTED_NAMES:
        return None

    # ---- pointer clicks --------------------------------------------------
    if lname in ("click", "double_click", "triple_click", "middle_click", "right_click", "mouse_down", "mouse_up", "move"):
        point = _point(args, screen_w, screen_h)
        if point is None:
            return None
        if lname == "click":
            return _make(ActionType.CLICK, name, args, screen_w, screen_h, point=point, meta={"button": "left"})
        if lname == "double_click":
            return _make(ActionType.DOUBLE_CLICK, name, args, screen_w, screen_h, point=point)
        if lname == "triple_click":
            return _make(ActionType.CLICK, name, args, screen_w, screen_h, point=point, meta={"clicks": 3})
        if lname == "middle_click":
            return _make(ActionType.CLICK, name, args, screen_w, screen_h, point=point, meta={"button": "middle"})
        if lname == "right_click":
            return _make(ActionType.RIGHT_CLICK, name, args, screen_w, screen_h, point=point, meta={"button": "right"})
        if lname == "move":
            return _make(ActionType.MOVE, name, args, screen_w, screen_h, point=point)
        # mouse_down / mouse_up: half-actions flagged as low level
        phase = "down" if lname.endswith("down") else "up"
        return _make(ActionType.CLICK, name, args, screen_w, screen_h, point=point,
                     meta={"button": "left", "phase": phase, "low_level": True})

    if lname == "long_press":
        point = _point(args, screen_w, screen_h)
        if point is None:
            return None
        ms = _coord(args.get("duration_ms"))
        if ms is None:
            secs = _coord(args.get("seconds"))
            ms = secs * 1000.0 if secs is not None else float(_DEFAULT_LONG_PRESS_MS)
        ms = max(0.0, ms)
        return _make(ActionType.CLICK, name, args, screen_w, screen_h, point=point,
                     duration_ms=int(round(ms)), meta={"long_press": True})

    # ---- keyboard / text -------------------------------------------------
    if lname == "type":
        text = args.get("text")
        if not isinstance(text, str):
            return None
        press_enter = bool(args.get("press_enter", False))
        return _make(ActionType.TYPE_TEXT, name, args, screen_w, screen_h, text=text,
                     meta={"press_enter": press_enter})
    if lname in ("press_key", "key_down", "key_up"):
        combo = _norm_key_combo(args.get("key") if args.get("key") is not None else args.get("keys"))
        if combo is None:
            return None
        meta: dict[str, Any] = {}
        if lname != "press_key":
            meta = {"phase": "down" if lname.endswith("down") else "up", "low_level": True}
        return _make(ActionType.PRESS_KEY, name, args, screen_w, screen_h, text=combo, meta=meta or None)
    if lname == "hotkey":
        combo = _norm_key_combo(args.get("keys") if args.get("keys") is not None else args.get("key"))
        if combo is None:
            return None
        return _make(ActionType.PRESS_KEY, name, args, screen_w, screen_h, text=combo)

    # ---- scrolling -------------------------------------------------------
    if lname == "scroll":
        direction = str(args.get("direction") or "").strip().lower()
        if direction not in _SCROLL_SIGN:
            return None
        mag = _coord(args.get("magnitude_in_pixels"))
        defaulted = mag is None
        if mag is None:
            mag = float(_DEFAULT_SCROLL_MAGNITUDE)
        mag = int(round(max(0.0, min(abs(mag), float(_MAX_SCROLL_MAGNITUDE)))))
        dx, dy = _SCROLL_SIGN[direction]
        point = _point(args, screen_w, screen_h)  # optional anchor
        return _make(ActionType.SCROLL, name, args, screen_w, screen_h, point=point,
                     scroll_x=dx * mag, scroll_y=dy * mag,
                     meta={"direction": direction, "magnitude_in_pixels": mag, "magnitude_defaulted": defaulted})

    # ---- drag ------------------------------------------------------------
    if lname == "drag_and_drop":
        sx, sy = _coord(args.get("start_x")), _coord(args.get("start_y"))
        ex, ey = _coord(args.get("end_x")), _coord(args.get("end_y"))
        if None in (sx, sy, ex, ey):
            return None
        start = cs.norm999_to_screen(sx, sy, screen_w, screen_h)
        end = cs.norm999_to_screen(ex, ey, screen_w, screen_h)
        return _make(ActionType.DRAG, name, args, screen_w, screen_h, point=start, to_point=end)

    # ---- waiting ---------------------------------------------------------
    if lname == "wait":
        secs = _coord(args.get("seconds"))
        if secs is None or secs < 0:
            secs = _DEFAULT_WAIT_SECONDS
        ms = int(round(secs * 1000))
        return _make(ActionType.WAIT, name, args, screen_w, screen_h, duration_ms=ms,
                     timeout_ms=max(5000, ms + 1000), meta={"seconds": secs})

    # ---- pure visual requests ---------------------------------------------
    if lname == "take_screenshot":
        return _make(ActionType.FOVEATE, name, args, screen_w, screen_h,
                     meta={"purpose": "screenshot", "os_side_effect": False})

    # ---- browser-only navigation (no OS-input primitive: keyboard fallback) ----
    if lname == "go_back":
        return _make(ActionType.PRESS_KEY, name, args, screen_w, screen_h, text="alt+left",
                     meta={"browser_navigation": True, "fallback": "alt+left"})
    if lname == "go_forward":
        return _make(ActionType.PRESS_KEY, name, args, screen_w, screen_h, text="alt+right",
                     meta={"browser_navigation": True, "fallback": "alt+right"})

    # navigate / open_app / list_apps: browser/mobile only, no desktop equivalent.
    return None


def build_gemini_function_response(
    name: str,
    output_dict: dict | None = None,
    *,
    call_id: str | None = None,
    screenshot_png_base64: bytes | str | None = None,
    safety_acknowledgement: bool = False,
    url: str | None = None,
) -> dict:
    """Build a ``function_result`` step to send back to the Interactions API.

    Shape (specs.json result_format_example)::

        {"type": "function_result", "name": name, "call_id": ...,
         "result": [{"type": "text", "text": "<json>"},
                    {"type": "image", "data": "<base64>", "mime_type": "image/png"}]}

    The action's result dict is serialized into the text part; ``url`` (if given)
    is merged first and ``output_dict`` keys override it, matching the official
    ``json.dumps({"url": current_url, **result})`` pattern.  ``safety_acknowledgement``
    is added to that dict **only** when the caller explicitly passes ``True``
    (i.e. after a human confirmed a ``require_confirmation`` decision).
    """
    payload: dict[str, Any] = {}
    if url is not None:
        payload["url"] = url
    if isinstance(output_dict, dict):
        payload.update(output_dict)
    # A06 修复：output_dict 夹带的 safety_acknowledgement 一律清除，只认调用方显式参数
    payload.pop("safety_acknowledgement", None)
    if safety_acknowledgement:
        payload["safety_acknowledgement"] = True

    result: list[dict] = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
    if screenshot_png_base64 is not None:
        b64 = _coerce_base64(screenshot_png_base64)
        if b64:
            result.append({"type": "image", "data": b64, "mime_type": "image/png"})

    resp: dict[str, Any] = {"type": "function_result", "name": str(name), "result": result}
    if call_id is not None:
        resp["call_id"] = str(call_id)
    return resp


def _coerce_base64(payload: bytes | str) -> str:
    if isinstance(payload, (bytes, bytearray)):
        return base64.b64encode(bytes(payload)).decode("ascii")
    if isinstance(payload, str):
        s = payload.strip()
        if s.startswith("data:") and "," in s:
            s = s.split(",", 1)[1]
        return "".join(s.split())
    return ""
