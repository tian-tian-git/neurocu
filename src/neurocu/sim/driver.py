"""SimDriver - applies a ``MotorAction`` to a :class:`SimWorld` by PHYSICAL COORDINATES.

The driver never executes "by intent": a click is injected at the resolved
screen point and whatever control sits there (or nothing) is what gets hit.

Key rules:
  * ``click`` needs a ``resolved_point`` (from the runtime's fire-time binder)
    or an explicit pixel hint on the action.  If neither exists the driver does
    NOT dig a coordinate out of ``action.target`` - it returns
    ``verdict="failed", detail="missing_resolved_point_for_click"``.  This
    exposes a missing binder instead of silently guessing.
  * ``verdict="verified"`` for a click only means "the simulated mouse event was
    injected"; business truth is judged later by ``world.check_business_goal``.
  * ``allow_real_sim_execute=False`` turns the driver into DryRun: every action
    returns ``verdict="dry_run"`` and the world ledger is untouched.
"""
from __future__ import annotations

from typing import Any, Optional

from neurocu.contracts import ActionType, EvidenceLevel, MotorAction, MotorResult, Point

from .world import SimWorld

_DEFAULT_WAIT_MS = 200


def _to_point(value: Any) -> Optional[tuple[float, float]]:
    if value is None:
        return None
    if isinstance(value, Point):
        return float(value.x), float(value.y)
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    return None


class SimDriver:
    """Execute ``MotorAction`` against a :class:`SimWorld` (simulated input only)."""

    def __init__(self, world: SimWorld, allow_real_sim_execute: bool = True) -> None:
        self.world = world
        self.allow_real_sim_execute = bool(allow_real_sim_execute)
        self.last_hit: Any = None
        self.executed_count = 0

    # ------------------------------------------------------------------ helpers
    def _result(self, action: MotorAction, verdict: str, detail: str,
                level: EvidenceLevel = EvidenceLevel.L2_OS_ACK,
                point: Optional[tuple[float, float]] = None) -> MotorResult:
        return MotorResult(
            action=action, verdict=verdict, evidence_level=level,
            executed_point=point, detail=detail, timestamp_ms=float(self.world.clock_ms),
        )

    def _clamp(self, px: float, py: float) -> tuple[float, float]:
        w, h = self.world.width, self.world.height
        return min(max(px, 0.0), float(w - 1)), min(max(py, 0.0), float(h - 1))

    # ------------------------------------------------------------------ public API
    def execute(self, action: MotorAction, resolved_point: Any = None) -> MotorResult:
        """Apply ``action`` to the world; returns a contract ``MotorResult``."""
        if not isinstance(action, MotorAction):
            raise TypeError(f"action must be a MotorAction, got {type(action).__name__}")
        if not self.allow_real_sim_execute:
            return self._result(action, "dry_run", "dry_run:allow_real_sim_execute_false", EvidenceLevel.L1_DISPATCHED)

        at = action.action_type
        self.executed_count += 1

        # ---- pointer clicks ------------------------------------------------
        if at in (ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK):
            pt = _to_point(resolved_point)
            if pt is None:
                pt = _to_point(action.point_hint())
            if pt is None:
                # Never mine a coordinate out of action.target here: the binder must have run.
                return self._result(action, "failed", "missing_resolved_point_for_click", EvidenceLevel.L1_DISPATCHED)
            px, py = self._clamp(*pt)
            kind = {ActionType.CLICK: "left", ActionType.DOUBLE_CLICK: "double", ActionType.RIGHT_CLICK: "right"}[at]
            hit = self.world.apply_input_click(px, py, click_kind=kind)
            self.last_hit = hit
            hit_id = hit.cid if hit is not None else "none"
            detail = f"click_injected:kind={kind}:hit={hit_id}"
            return self._result(action, "verified", detail, EvidenceLevel.L2_OS_ACK, (px, py))

        # ---- typing ----------------------------------------------------------
        if at == ActionType.TYPE_TEXT:
            ok = self.world.apply_input_type(action.text)
            if ok:
                return self._result(action, "verified", f"typed:{len(action.text)}chars", EvidenceLevel.L2_OS_ACK)
            return self._result(action, "unverified", "no_focus_target", EvidenceLevel.L1_DISPATCHED)

        # ---- keys ------------------------------------------------------------
        if at == ActionType.PRESS_KEY:
            ok = self.world.apply_input_key(action.text)
            detail = f"key:{action.text}:{'ok' if ok else 'no_effect'}"
            return self._result(action, "verified" if ok else "unverified", detail, EvidenceLevel.L2_OS_ACK)

        # ---- scroll ----------------------------------------------------------
        if at == ActionType.SCROLL:
            units = action.scroll_y if action.scroll_y else -action.scroll_x
            delta_px = int(units) * int(self.world.scroll_unit_px)
            moved = self.world.apply_scroll(delta_px)
            return self._result(action, "verified", f"scroll_delta_px={moved}", EvidenceLevel.L2_OS_ACK)

        # ---- wait (virtual clock only, never a real sleep) --------------------
        if at == ActionType.WAIT:
            ms = int(action.duration_ms) if action.duration_ms else _DEFAULT_WAIT_MS
            self.world.advance_time(ms)
            return self._result(action, "verified", f"waited_ms={ms}", EvidenceLevel.L1_DISPATCHED)

        # ---- terminal / meta --------------------------------------------------
        if at == ActionType.DONE:
            self.world.ledger["flags"]["agent_declared_done"] = True
            return self._result(action, "verified", "declared_done", EvidenceLevel.L1_DISPATCHED)
        if at == ActionType.MOVE:
            pt = _to_point(resolved_point) or _to_point(action.point_hint())
            return self._result(action, "verified", "move_simulated", EvidenceLevel.L1_DISPATCHED, pt)
        if at == ActionType.DRAG:
            pt = _to_point(resolved_point) or _to_point(action.point_hint())
            return self._result(action, "verified", "drag_simulated", EvidenceLevel.L1_DISPATCHED, pt)
        if at == ActionType.FOVEATE:
            return self._result(action, "verified", "foveate_noop", EvidenceLevel.L1_DISPATCHED)
        if at == ActionType.ASK_HUMAN:
            return self._result(action, "unverified", "ask_human", EvidenceLevel.L1_DISPATCHED)
        if at == ActionType.FAIL:
            return self._result(action, "failed", "agent_failed", EvidenceLevel.L1_DISPATCHED)
        return self._result(action, "unverified", f"unsupported_action:{at.value}", EvidenceLevel.L1_DISPATCHED)
