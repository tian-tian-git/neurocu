"""OpenAI Responses ``computer`` tool adapter with strict safety-check gating.

Spec basis (``model_api_specs_2027/specs.json``, verified 2027-01-01):
  * id ``openai_responses_computer_tool`` - tool ``{"type": "computer"}``; output
    items ``type="computer_call"`` with ``call_id`` and an ordered, possibly
    batched ``actions`` array; the client answers with
    ``{"type": "computer_call_output", "call_id": ..., "output": {"type":
    "computer_screenshot", "image_url": "data:image/png;base64,...", "detail":
    "original"}}``; exactly one screenshot per request.
  * ``pending_safety_checks``: list of ``{"id", "code", "message"}`` with codes
    ``malicious_instructions`` | ``irrelevant_domain`` | ``sensitive_domain``.
    Official docs: "You need to pass the safety checks back as
    acknowledged_safety_checks in the next request in order to proceed."

Security iron rule implemented here
-----------------------------------
1. :func:`parse_computer_call` NEVER auto-acknowledges anything.  It returns
   ``(actions, pending_checks_to_review)``; when ``pending_safety_checks`` is
   non-empty every returned action is forced to ``risk="critical"`` and tagged
   ``meta["requires_human_approval"] = True`` with the pending ids.  The caller
   must route them through the human approval ledger before dispatching.
2. :func:`build_computer_call_output` only echoes the checks whose ids appear in
   the caller-supplied ``safety_check_ids_approved`` list.  With the default
   (empty) approval list the output carries ``acknowledged_safety_checks == []``
   no matter what was passed as ``acknowledged_checks``.
"""
from __future__ import annotations

import math

import base64
from typing import Any, Iterable

from neurocu.contracts import ActionType, MotorAction, TargetRef

from . import coord_spaces as cs

SCREENSHOT_DETAIL = "original"
_DEFAULT_WAIT_MS = 1000
_SAFETY_CODES = ("malicious_instructions", "irrelevant_domain", "sensitive_domain")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _coord(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _point_from_xy(action: dict, screen_w: int, screen_h: int) -> tuple[float, float] | None:
    x = _coord(action.get("x"))
    y = _coord(action.get("y"))
    if x is None or y is None:
        return None
    return cs.pixels_to_screen(x, y, screen_w, screen_h)


def normalize_pending_safety_checks(raw: Any) -> list[dict]:
    """Return defensive copies of the ``pending_safety_checks`` entries.

    Each entry keeps its original keys (``id``, ``code``, ``message`` and any
    additional fields) because the acknowledgement must echo them verbatim.
    Non-dict entries and entries without an ``id`` are dropped.
    """
    out: list[dict] = []
    if not isinstance(raw, (list, tuple)):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        cid = item.get("id")
        if cid is None or str(cid) == "":
            continue
        out.append(dict(item))
    return out


def collect_pending_check_ids(pending: Iterable[dict]) -> list[str]:
    return [str(c.get("id")) for c in pending if isinstance(c, dict) and c.get("id") is not None]


def _base_meta(action_type: str, raw: dict) -> dict:
    return {"vendor": "openai", "openai_action": action_type, "raw": dict(raw)}


def _parse_single_action(action: Any, screen_w: int, screen_h: int) -> MotorAction | None:
    if not isinstance(action, dict):
        return None
    atype = action.get("type")
    if not isinstance(atype, str):
        return None
    atype = atype.strip().lower()
    point = _point_from_xy(action, screen_w, screen_h)
    target = TargetRef.by_point(point[0], point[1]) if point is not None else None

    def mk(action_type: ActionType, **kw) -> MotorAction:
        meta = _base_meta(atype, action)
        meta.update(kw.pop("meta", {}) or {})
        return MotorAction(
            action_type=action_type,
            target=kw.pop("target", target),
            x=kw.pop("x", point[0] if point is not None else None),
            y=kw.pop("y", point[1] if point is not None else None),
            text=str(kw.pop("text", "")),
            scroll_x=int(kw.pop("scroll_x", 0)),
            scroll_y=int(kw.pop("scroll_y", 0)),
            duration_ms=int(kw.pop("duration_ms", 0)),
            to_x=kw.pop("to_x", None),
            to_y=kw.pop("to_y", None),
            timeout_ms=int(kw.pop("timeout_ms", 5000)),
            risk="normal",
            expected={},
            meta=meta,
        )

    if atype == "click":
        button = str(action.get("button") or "left").strip().lower()
        if button == "left":
            return mk(ActionType.CLICK, meta={"button": "left"})
        if button == "right":
            return mk(ActionType.RIGHT_CLICK, meta={"button": "right"})
        if button == "middle":
            return mk(ActionType.CLICK, meta={"button": "middle"})
        if button == "wheel":
            sx = _coord(action.get("scroll_x")) or 0.0
            sy = _coord(action.get("scroll_y")) or 0.0
            return mk(ActionType.SCROLL, scroll_x=int(sx), scroll_y=int(sy), meta={"button": "wheel"})
        return None  # back / forward / unknown buttons are not OS-input actions here
    if atype == "double_click":
        return mk(ActionType.DOUBLE_CLICK)
    if atype == "move":
        return mk(ActionType.MOVE)
    if atype == "type":
        text = action.get("text")
        if not isinstance(text, str):
            return None
        return mk(ActionType.TYPE_TEXT, text=text)
    if atype == "keypress":
        keys = action.get("keys")
        if isinstance(keys, str):
            keys = [keys]
        if not isinstance(keys, (list, tuple)) or not keys:
            return None
        combo = "+".join(str(k).strip().lower() for k in keys if str(k).strip())
        if not combo:
            return None
        return mk(ActionType.PRESS_KEY, text=combo, meta={"keys": [str(k) for k in keys]})
    if atype == "scroll":
        sx = _coord(action.get("scroll_x")) or 0.0
        sy = _coord(action.get("scroll_y")) or 0.0
        return mk(ActionType.SCROLL, scroll_x=int(sx), scroll_y=int(sy))
    if atype == "drag":
        path = action.get("path")
        if not isinstance(path, (list, tuple)) or len(path) < 2:
            return None
        pts: list[tuple[float, float]] = []
        for p in path:
            if isinstance(p, dict):
                px, py = _coord(p.get("x")), _coord(p.get("y"))
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                px, py = _coord(p[0]), _coord(p[1])
            else:
                return None
            if px is None or py is None:
                return None
            pts.append(cs.pixels_to_screen(px, py, screen_w, screen_h))
        start, end = pts[0], pts[-1]
        return mk(
            ActionType.DRAG,
            target=TargetRef.by_point(start[0], start[1]),
            x=start[0], y=start[1], to_x=end[0], to_y=end[1],
            meta={"path": [[round(p[0], 3), round(p[1], 3)] for p in pts]},
        )
    if atype == "wait":
        ms = _coord(action.get("ms"))
        ms = _DEFAULT_WAIT_MS if ms is None or ms < 0 else ms
        ms_i = int(round(ms))
        return mk(ActionType.WAIT, target=None, x=None, y=None, duration_ms=ms_i, timeout_ms=max(5000, ms_i + 1000), meta={"ms": ms_i})
    if atype == "screenshot":
        # Pure visual request; never an OS click.
        return mk(ActionType.FOVEATE, target=None, x=None, y=None, meta={"purpose": "screenshot", "os_side_effect": False})
    return None


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def parse_computer_call(call_item: dict, screen_w: int, screen_h: int) -> tuple[list[MotorAction], list[dict]]:
    """Parse an OpenAI Responses ``computer_call`` item.

    Returns ``(actions, pending_checks_to_review)``.

    * ``actions`` is the ordered batch, one :class:`MotorAction` per entry; the
      first call of a session may be ``[{"type": "screenshot"}]`` which becomes
      ``ActionType.FOVEATE``.
    * ``pending_checks_to_review`` is the (sanitised) ``pending_safety_checks``
      list.  **If it is non-empty, every action is forced to ``risk="critical"``**
      and marked ``meta["requires_human_approval"] = True``; the caller must not
      dispatch them until the human approval ledger releases them and must pass
      the approved ids to :func:`build_computer_call_output`.
    """
    empty: tuple[list[MotorAction], list[dict]] = ([], [])
    if not isinstance(call_item, dict):
        return empty
    ctype = call_item.get("type")
    if ctype is not None and ctype not in ("computer_call",):
        return empty

    raw_actions = call_item.get("actions")
    if raw_actions is None and isinstance(call_item.get("action"), dict):
        # Legacy single-action shape (computer-use-preview era): tolerate it.
        raw_actions = [call_item["action"]]
    if not isinstance(raw_actions, (list, tuple)):
        return empty

    raw_pending = call_item.get("pending_safety_checks")
    pending = normalize_pending_safety_checks(raw_pending)
    pending_ids = collect_pending_check_ids(pending)
    # A04 修复：按原始 pending_safety_checks 非空判定（fail-closed），缺 id 畸形项也绝不降级为 normal
    has_pending = bool(raw_pending) if isinstance(raw_pending, (list, tuple, dict, str)) else (raw_pending is not None)

    actions: list[MotorAction] = []
    for raw in raw_actions:
        act = _parse_single_action(raw, screen_w, screen_h)
        if act is None:
            continue
        if has_pending:
            # Security iron rule: a call with pending checks is never executed
            # as-is; force the critical risk class until a human approves it.
            act.risk = "critical"
            act.meta["requires_human_approval"] = True
            act.meta["pending_safety_check_ids"] = list(pending_ids)
        actions.append(act)
    return actions, pending


def build_computer_call_output(
    call_id: str,
    screenshot_png_base64: bytes | str,
    acknowledged_checks: Iterable[dict] | None = None,
    safety_check_ids_approved: Iterable[str] = (),
) -> dict:
    """Build the ``computer_call_output`` item for the next Responses request.

    ``acknowledged_checks`` is the list returned by :func:`parse_computer_call`
    (or any list of ``{"id", "code", "message"}`` dicts).  Only checks whose
    ``id`` is explicitly listed in ``safety_check_ids_approved`` are echoed in
    ``acknowledged_safety_checks``; with the default empty approval list the
    echoed list is ``[]``.  Approval ids that do not match any supplied check are
    ignored (ids alone never fabricate an acknowledgement).
    """
    approved = {str(x) for x in (safety_check_ids_approved or [])}
    acked: list[dict] = []
    seen: set[str] = set()
    if acknowledged_checks is not None:
        for chk in acknowledged_checks:
            if not isinstance(chk, dict):
                continue
            cid = chk.get("id")
            if cid is None:
                continue
            key = str(cid)
            if key in approved and key not in seen:
                seen.add(key)
                acked.append({"id": cid, "code": chk.get("code"), "message": chk.get("message")})

    b64 = _coerce_base64(screenshot_png_base64)
    if not b64:
        raise ValueError("screenshot_png_base64 must contain image data")
    return {
        "type": "computer_call_output",
        "call_id": str(call_id),
        "output": {
            "type": "computer_screenshot",
            "image_url": f"data:image/png;base64,{b64}",
            "detail": SCREENSHOT_DETAIL,
        },
        # Always present so that callers can assert on it; drop the key when empty
        # if the target API rejects an empty list.
        "acknowledged_safety_checks": acked,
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
