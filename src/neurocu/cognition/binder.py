"""``FireTimeBinder`` - fire-time rebinding and atomic execute hand-off.

Contract (``neurocu/contracts.py`` module notes)::

    BoundAction fields: action, point, confidence, ambiguous, status
    ("ok" | "lost" | "ambiguous" | "unsafe" | "disabled"), reason, resolved_bbox
    FireTimeBinder.bind_and_refresh(action, snapshot_fn) -> BoundAction

Iron rules implemented here
---------------------------
1. **Fresh frame every time.**  ``bind()`` calls ``snapshot_fn()`` exactly once
   per call; nothing is cached between calls.  A snapshot may be a
   ``ScreenPacket`` or a ``(ui_elements, screen_w, screen_h)`` tuple (a dict
   with ``ui_elements``/``width``/``height`` is tolerated as well).
2. **Never click nothing.**  Any non-``ok`` outcome returns ``point=None`` and
   ``resolved_bbox=None`` - a stale coordinate from an earlier bind is never
   handed back.  ``execute_fn`` is called only when ``status == "ok"``.
3. **No side effects on the caller's action.**  On success the binder returns a
   deep-copied ``MotorAction`` whose ``x``/``y`` are refreshed to the live
   pixel centre; the caller's object is left untouched.
4. **Atomic hand-off.**  ``bind_and_execute`` resolves and executes inside the
   same call frame with no ``sleep`` and no delay of any kind; the injected
   ``sleep_fn`` is accepted for interface symmetry and is never invoked.
5. **Guard rails.**  Forbidden boxes and an optional occlusion callback turn a
   resolved point into ``status="unsafe"`` (``point=None``).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Optional

from neurocu.contracts import (
    ActionType,
    BBox,
    MotorAction,
    MotorResult,
    Point,
    ScreenPacket,
    TargetRef,
    UIElement,
)

from .resolver import TargetResolution, resolve_target_in_elements

#: Actions that never need a coordinate.
NO_COORD_ACTIONS: frozenset[ActionType] = frozenset({
    ActionType.WAIT, ActionType.FOVEATE, ActionType.DONE, ActionType.FAIL, ActionType.ASK_HUMAN,
})
#: Actions that may be coordinate-free when they carry neither target nor point hint.
NO_COORD_IF_NO_TARGET: frozenset[ActionType] = frozenset({
    ActionType.PRESS_KEY, ActionType.TYPE_TEXT, ActionType.SCROLL,
})
BOUND_STATUSES: tuple[str, ...] = ("ok", "lost", "ambiguous", "unsafe", "disabled")


@dataclass
class BoundAction:
    """Result of a fire-time bind (fields per contracts.py notes)."""

    action: MotorAction
    point: Optional[Point] = None
    confidence: float = 0.0
    ambiguous: bool = False
    status: str = "ok"
    reason: str = ""
    resolved_bbox: Optional[BBox] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.to_dict() if isinstance(self.action, MotorAction) else None,
            "point": self.point.to_list() if self.point is not None else None,
            "confidence": float(self.confidence),
            "ambiguous": bool(self.ambiguous),
            "status": self.status,
            "reason": self.reason,
            "resolved_bbox": self.resolved_bbox.to_list() if self.resolved_bbox is not None else None,
        }


class FireTimeBinder:
    """Resolve a plan's ``TargetRef`` against the newest snapshot right before dispatch."""

    def __init__(
        self,
        forbidden_boxes: list[BBox] | None = None,
        occlusion_check_fn: Callable[[float, float], bool] | None = None,
        min_confidence: float = 0.65,
    ) -> None:
        self.forbidden_boxes: list[BBox] = [copy.deepcopy(b) for b in (forbidden_boxes or [])]
        self.occlusion_check_fn = occlusion_check_fn
        self.min_confidence = float(min_confidence)
        self._last_point: tuple[float, float] | None = None
        self.stats: dict[str, int] = {
            "bind_calls": 0, "ok": 0, "lost": 0, "ambiguous": 0, "unsafe": 0, "disabled": 0, "executed": 0,
        }

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _unpack_snapshot(snapshot_fn: Callable[[], Any]) -> tuple[list[UIElement], int, int]:
        snap = snapshot_fn()
        if isinstance(snap, ScreenPacket):
            elements = list(snap.ui_elements or [])
            return [e for e in elements if e is not None], int(snap.width), int(snap.height)
        if isinstance(snap, tuple) and len(snap) == 3:
            elements, w, h = snap
            return [e for e in (elements or []) if e is not None], int(w), int(h)
        if isinstance(snap, dict):
            elements = snap.get("ui_elements") or snap.get("elements") or []
            return [e for e in elements if e is not None], int(snap.get("width", 0) or 0), int(snap.get("height", 0) or 0)
        raise TypeError(
            "snapshot_fn must return a ScreenPacket, a (ui_elements, screen_w, screen_h) tuple, "
            f"or a dict; got {type(snap).__name__}"
        )

    def _fail(self, action: MotorAction, status: str, reason: str, confidence: float = 0.0,
              ambiguous: bool = False) -> BoundAction:
        if status in self.stats:
            self.stats[status] += 1
        return BoundAction(
            action=action, point=None, confidence=float(confidence), ambiguous=ambiguous,
            status=status, reason=reason, resolved_bbox=None,
        )

    def _ok_without_point(self, action: MotorAction, reason: str) -> BoundAction:
        self.stats["ok"] += 1
        return BoundAction(
            action=copy.deepcopy(action), point=None, confidence=1.0, ambiguous=False,
            status="ok", reason=reason, resolved_bbox=None,
        )

    # ------------------------------------------------------------------ public API
    def bind(self, action: MotorAction, snapshot_fn: Callable[[], Any]) -> BoundAction:
        """Bind ``action`` to the live frame returned by ``snapshot_fn()``.

        ``snapshot_fn`` is called once on every invocation (never cached).
        """
        if not isinstance(action, MotorAction):
            raise TypeError(f"action must be a MotorAction, got {type(action).__name__}")
        self.stats["bind_calls"] += 1

        elements, screen_w, screen_h = self._unpack_snapshot(snapshot_fn)

        at = action.action_type
        if at in NO_COORD_ACTIONS:
            return self._ok_without_point(action, "no_coordinate_required")

        hint = action.point_hint()
        if action.target is None and hint is None:
            if at in NO_COORD_IF_NO_TARGET:
                return self._ok_without_point(action, "no_coordinate_required")
            return self._fail(action, "lost", "no_target_reference")

        target = action.target if action.target is not None else TargetRef.by_point(hint[0], hint[1])
        res: TargetResolution = resolve_target_in_elements(
            target, elements, screen_w, screen_h, prev_point=self._last_point
        )

        if res.ambiguous:
            return self._fail(action, "ambiguous", res.reason or "ambiguous_candidates", res.confidence, ambiguous=True)
        if not res.found:
            if res.reason == "target_disabled":
                return self._fail(action, "disabled", "target_disabled", res.confidence)
            return self._fail(action, "lost", res.reason or "target_not_found", res.confidence)
        if res.point is None:
            return self._fail(action, "lost", "resolution_without_point", res.confidence)
        if res.confidence < self.min_confidence:
            return self._fail(action, "lost", "below_min_confidence", res.confidence)

        px, py = float(res.point.x), float(res.point.y)

        for box in self.forbidden_boxes:
            if box.contains(px, py):
                return self._fail(action, "unsafe", "forbidden_box", res.confidence)

        if self.occlusion_check_fn is not None:
            try:
                occluded = bool(self.occlusion_check_fn(px, py))
            except Exception as exc:  # noqa: BLE001 - fail closed
                return self._fail(action, "unsafe", f"occlusion_check_error:{type(exc).__name__}", res.confidence)
            if occluded:
                return self._fail(action, "unsafe", "occluded_by_window", res.confidence)

        # Success: rebind a deep copy, leave the caller's action untouched.
        bound_action = copy.deepcopy(action)
        bound_action.x = px
        bound_action.y = py
        if bound_action.target is not None and bound_action.target.by == "point":
            bound_action.target = TargetRef.by_point(px, py)

        self._last_point = (px, py)
        self.stats["ok"] += 1
        return BoundAction(
            action=bound_action, point=Point(px, py), confidence=res.confidence, ambiguous=False,
            status="ok", reason=res.reason, resolved_bbox=res.bbox,
        )

    def bind_and_execute(
        self,
        action: MotorAction,
        snapshot_fn: Callable[[], Any],
        execute_fn: Callable[[MotorAction], MotorResult],
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> tuple[BoundAction, MotorResult | None]:
        """Bind against the newest frame and, only if ``status == "ok"``, execute at once.

        No ``sleep``/delay happens between the bind and the execute call.  The
        ``sleep_fn`` parameter exists so that tests and callers can prove this:
        it is deliberately never invoked here.  When the bind is not ``ok`` the
        execute function is not called and ``(bound, None)`` is returned.
        """
        bound = self.bind(action, snapshot_fn)
        if bound.status != "ok":
            return bound, None
        # Atomic hand-off: same call frame, no sleep_fn, no delay.
        result = execute_fn(bound.action)
        self.stats["executed"] += 1
        return bound, result
