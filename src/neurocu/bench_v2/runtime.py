"""NeuroRuntimeSim - the closed-loop state machine prototype.

Per loop iteration (one "step" = one processed action):
    observe  -> policy(task, packet, history_text) -> actions batch
    for each action:
        fire-time rebinding (resolve_fn / binder)  -> blocked? halt the batch
        safety gate (critical actions need approval) -> blocked? halt the batch
        SimDriver.execute (physical coordinate hit-test)
        expected-predicate settle check on the virtual clock
        narrative history (text only, NEVER coordinates)
        virtual-time advance (action latency)
        exafference check: unexpected pixel change outside the action's panel
            -> interruption; first ``interrupt_fuse_budget`` interruptions discard
               the rest of the batch (replan); after that the fuse engages and the
               batch is allowed to finish
    advance step_interval_ms

Termination:
    * DONE action -> business goal is judged by ``world.check_business_goal`` (L5);
      a policy that says DONE without having changed the ledger gets success=False.
    * max_steps / max_sim_ms reached -> success=False (kept in the ITT denominator).

The package is self-contained: it only imports the frozen ``neurocu.contracts``
types and the sibling world/driver modules; the TargetRef resolver below is a
compact, pure-stdlib re-implementation so the package has no path coupling to
the cognition-bus package.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from neurocu.contracts import (
    ActionType,
    BBox,
    MotorAction,
    Point,
    ScreenPacket,
    TargetRef,
    UIElement,
)

from .driver import SimDriver
from .world import GRID_COLS, GRID_ROWS, SimWorld

#: actions that must carry a resolved screen point
COORD_ACTIONS: frozenset[ActionType] = frozenset({
    ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK, ActionType.MOVE, ActionType.DRAG,
})
#: actions after which exafference (unexpected pixel change) is checked
AMBIENT_CHECK_ACTIONS: frozenset[ActionType] = frozenset({
    ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK,
    ActionType.TYPE_TEXT, ActionType.SCROLL, ActionType.DRAG, ActionType.PRESS_KEY,
})
_GRID_DIFF_THRESHOLD = 5
_COORD_PATTERNS = (
    re.compile(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)"),
    re.compile(r"\[\s*-?\d+\s*,\s*-?\d+\s*\]"),
    re.compile(r"(?:坐标|position|point)\s*[:：=]?\s*-?\d+"),
)
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+")


# ===========================================================================
# Compact pure-stdlib TargetRef resolver (self-contained)
# ===========================================================================
def _center_point(el: UIElement, screen_w: int, screen_h: int) -> Point:
    c = el.center()
    x, y = float(c.x), float(c.y)
    if screen_w > 0 and screen_h > 0:
        x = min(max(x, 0.0), float(screen_w - 1))
        y = min(max(y, 0.0), float(screen_h - 1))
    return Point(x, y)


def resolve_target_in_elements(
    target: TargetRef,
    elements: list[UIElement],
    screen_w: int = 0,
    screen_h: int = 0,
    prev_point: tuple[float, float] | None = None,
) -> tuple[Optional[Point], str, Optional[UIElement]]:
    """Resolve ``target`` against visible ``elements``.

    Returns ``(point, status, element)`` with status in
    ``{"ok", "lost", "disabled", "ambiguous", "invalid"}``.
    Supports ``index``, ``automation_id``, ``name``/``text`` (exact / prefix /
    substring, ``context_hint`` bonus against ``parent_chain``), ``point`` and
    ``bbox``.
    """
    if target is None or not isinstance(target, TargetRef):
        return None, "invalid", None
    by = target.by
    value = target.value
    els = [e for e in (elements or []) if e is not None and not getattr(e, "is_offscreen", False)]

    if by == "index":
        if isinstance(value, bool):
            return None, "invalid", None
        try:
            idx = int(str(value).strip()) if isinstance(value, str) else int(value)
        except (TypeError, ValueError):
            return None, "invalid", None
        for e in els:
            if e.index == idx:
                if not e.is_enabled:
                    return None, "disabled", e
                return _center_point(e, screen_w, screen_h), "ok", e
        return None, "lost", None

    if by == "point":
        try:
            x, y = float(value[0]), float(value[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None, "invalid", None
        if screen_w > 0 and screen_h > 0:
            x = min(max(x, 0.0), float(screen_w - 1))
            y = min(max(y, 0.0), float(screen_h - 1))
        return Point(x, y), "ok", None

    if by == "bbox":
        try:
            box = BBox.from_xywh_list(list(value)[:4])
        except Exception:  # noqa: BLE001
            return None, "invalid", None
        return Point(box.cx, box.cy), "ok", None

    if by == "automation_id":
        q = str(value or "").strip().casefold()
        if not q:
            return None, "invalid", None
        for e in els:
            if str(e.automation_id or "").strip().casefold() == q:
                if not e.is_enabled:
                    return None, "disabled", e
                return _center_point(e, screen_w, screen_h), "ok", e
        return None, "lost", None

    if by in ("name", "text"):
        q = str(value or "").strip()
        if not q:
            return None, "invalid", None
        ql = q.casefold()
        hint = getattr(target, "context_hint", "") or ""
        hint_tokens = [t.casefold() for t in _TOKEN_RE.findall(str(hint))]
        scored: list[tuple[float, UIElement]] = []
        for e in els:
            nm = str(e.name or "").strip()
            if not nm:
                continue
            nl = nm.casefold()
            if nl == ql:
                base = 1.0
            elif nl.startswith(ql):
                base = 0.85
            elif ql in nl:
                base = 0.80
            else:
                continue
            raw = base
            if hint_tokens:
                parent_text = " ".join(str(p) for p in e.parent_chain).casefold()
                hits = sum(1 for t in hint_tokens if t in parent_text)
                raw += 0.20 * hits / len(hint_tokens)
            if not e.is_enabled:
                raw *= 0.3
            scored.append((raw, e))
        if not scored:
            return None, "lost", None
        scored.sort(key=lambda t: -t[0])
        best_score, best_el = scored[0]
        if not best_el.is_enabled:
            return None, "disabled", best_el
        if len(scored) >= 2 and (best_score - scored[1][0]) < 0.10:
            c1, c2 = best_el.center(), scored[1][1].center()
            if abs(c1.x - c2.x) > 10 or abs(c1.y - c2.y) > 10:
                return None, "ambiguous", None
        if best_score < 0.65:
            return None, "lost", None
        return _center_point(best_el, screen_w, screen_h), "ok", best_el

    return None, "invalid", None


# ===========================================================================
# Helpers
# ===========================================================================
def action_latency_ms(action: MotorAction) -> float:
    """Virtual time an action consumes once executed (WAIT is advanced by the driver)."""
    at = action.action_type
    if at in (ActionType.CLICK, ActionType.RIGHT_CLICK):
        return 80.0
    if at == ActionType.DOUBLE_CLICK:
        return 110.0
    if at == ActionType.MOVE:
        return 40.0
    if at == ActionType.TYPE_TEXT:
        return 40.0 + 30.0 * len(action.text or "")
    if at == ActionType.PRESS_KEY:
        return 60.0
    if at == ActionType.SCROLL:
        return 120.0
    if at == ActionType.DRAG:
        return 150.0
    if at == ActionType.WAIT:
        return 0.0  # the driver already advanced the virtual clock for WAIT
    return 30.0


def _grid_span(lo: float, hi: float, cells: int, size: int) -> tuple[int, int]:
    a = max(0, int(lo * cells / size))
    b = min(cells, max(a + 1, int(hi * cells / size)))
    return a, b


def count_changed_outside(
    before: list[list[int]], after: list[list[int]], expected_box: Optional[BBox], world: SimWorld
) -> int:
    """Count grid cells whose brightness changed outside ``expected_box`` (padded by one cell)."""
    if not before or not after:
        return 0
    ex0 = ey0 = ex1 = ey1 = -1
    if expected_box is not None:
        ex0, ex1 = _grid_span(expected_box.x, expected_box.x2, GRID_COLS, world.width)
        ey0, ey1 = _grid_span(expected_box.y, expected_box.y2, GRID_ROWS, world.height)
        ex0, ex1 = max(0, ex0 - 1), min(GRID_COLS, ex1 + 1)
        ey0, ey1 = max(0, ey0 - 1), min(GRID_ROWS, ey1 + 1)
    changed = 0
    for gy in range(min(len(before), len(after))):
        row_b, row_a = before[gy], after[gy]
        for gx in range(min(len(row_b), len(row_a))):
            if abs(int(row_a[gx]) - int(row_b[gx])) < _GRID_DIFF_THRESHOLD:
                continue
            if ey0 <= gy < ey1 and ex0 <= gx < ex1:
                continue
            changed += 1
    return changed


def _has_coord_pattern(text: str) -> bool:
    return any(rx.search(text or "") for rx in _COORD_PATTERNS)


# ===========================================================================
# Runtime
# ===========================================================================
class NeuroRuntimeSim:
    """Closed-loop state machine over a :class:`SimWorld`."""

    def __init__(
        self,
        binder: Any = None,
        safety_check_fn: Callable[[MotorAction, ScreenPacket], bool] | None = None,
        verifier_fn: Callable[[MotorAction, SimWorld], bool] | None = None,
        resolve_fn: Callable[[TargetRef, list[UIElement]], tuple[Any, str]] | None = None,
    ) -> None:
        self.binder = binder
        self.safety_check_fn = safety_check_fn
        self.verifier_fn = verifier_fn
        self.resolve_fn = resolve_fn
        self._last_point: tuple[float, float] | None = None

    # ------------------------------------------------------------------ resolution
    def _needs_point(self, action: MotorAction) -> bool:
        return action.action_type in COORD_ACTIONS or action.target is not None

    def _resolve(self, target: TargetRef, packet: ScreenPacket, world: SimWorld) -> tuple[Optional[Point], str]:
        # Fire-time rebinding always uses the LIVE world snapshot, never the packet
        # captured at the start of the iteration: a reflow that happened while an
        # earlier action of the same batch was executing must already be visible.
        elements_now = world.ui_elements_now()
        if self.binder is not None and hasattr(self.binder, "bind"):
            probe = MotorAction(action_type=ActionType.CLICK, target=target)
            try:
                bound = self.binder.bind(probe, world.build_packet)
            except Exception:  # noqa: BLE001
                return None, "lost"
            status = str(getattr(bound, "status", "lost"))
            pt = getattr(bound, "point", None)
            if status == "ok" and pt is not None:
                return Point(float(pt.x), float(pt.y)), "ok"
            return None, status
        if self.resolve_fn is not None:
            try:
                pt, status = self.resolve_fn(target, elements_now)
            except Exception:  # noqa: BLE001
                return None, "lost"
            if status == "ok" and pt is not None:
                if not isinstance(pt, Point):
                    pt = Point(float(pt[0]), float(pt[1]))
                return pt, "ok"
            return None, str(status)
        pt, status, _el = resolve_target_in_elements(target, elements_now, world.width, world.height, self._last_point)
        return pt, status

    # ------------------------------------------------------------------ observation helpers
    @staticmethod
    def _visible_texts(world: SimWorld) -> list[str]:
        texts: list[str] = []
        for c in world.controls:
            if not c.visible:
                continue
            if c.kind == "input" and c.value:
                texts.append(f"{c.name}={c.value}")
            if c.name:
                texts.append(c.name)
        return texts

    def _expected_satisfied(self, expected: dict, texts: list[str]) -> bool:
        for tok in expected.get("text_present", []) or []:
            if not any(str(tok) in t for t in texts):
                return False
        for tok in expected.get("text_gone", []) or []:
            if any(str(tok) in t for t in texts):
                return False
        return True

    def _verify_expected(self, action: MotorAction, world: SimWorld, max_settle_ms: float) -> bool:
        if self.verifier_fn is not None:
            try:
                return bool(self.verifier_fn(action, world))
            except Exception:  # noqa: BLE001
                return False
        deadline = world.clock_ms + float(max_settle_ms)
        while True:
            if self._expected_satisfied(action.expected, self._visible_texts(world)):
                return True
            if world.clock_ms >= deadline:
                return False
            world.advance_time(30)

    @staticmethod
    def _group_bbox(world: SimWorld, parent_name: str) -> Optional[BBox]:
        if not parent_name:
            return None
        boxes = [c for c in world.controls if c.parent_name == parent_name and c.kind != "backdrop"]
        if not boxes:
            return None
        box = BBox(int(boxes[0].x), int(boxes[0].y), int(boxes[0].w), int(boxes[0].h))
        for c in boxes[1:]:
            box = box.union(BBox(int(c.x), int(c.y), int(c.w), int(c.h)))
        return box

    def _expected_region(self, action: MotorAction, result: Any, world: SimWorld) -> Optional[BBox]:
        at = action.action_type
        pt = getattr(result, "executed_point", None) if result is not None else None
        if at in (ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK) and pt is not None:
            ctrl = world.hit_test(pt[0], pt[1])
            if ctrl is not None:
                grp = self._group_bbox(world, ctrl.parent_name)
                return grp if grp is not None else BBox(ctrl.x, ctrl.y, ctrl.w, ctrl.h)
        if at in (ActionType.TYPE_TEXT, ActionType.PRESS_KEY) and world.focused_cid:
            ctrl = world.get(world.focused_cid)
            if ctrl is not None:
                grp = self._group_bbox(world, ctrl.parent_name)
                return grp if grp is not None else BBox(ctrl.x, ctrl.y, ctrl.w, ctrl.h)
        if at == ActionType.SCROLL and world.scroll_config:
            cfg = world.scroll_config
            return BBox(int(cfg["x"]), int(cfg["y"]), int(cfg["w"]), int(cfg["h"]))
        return None

    # ------------------------------------------------------------------ narration (never coordinates)
    @staticmethod
    def _intended_name(action: MotorAction) -> str:
        t = action.target
        if t is not None and t.by in ("name", "text", "automation_id") and t.value:
            return str(t.value)
        return "未知目标"

    def _narrate(self, step: int, action: MotorAction, result: Any, world: SimWorld) -> str:
        at = action.action_type
        if at in (ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK):
            hit_id = world.ledger.get("last_hit_id")
            hit = world.get(hit_id) if hit_id else None
            name = hit.name if hit is not None else self._intended_name(action)
            ok = hit is not None
            return f"第{step}步 点击『{name}』结果：{'成功' if ok else '失败（未命中）'}"
        if at == ActionType.TYPE_TEXT:
            ok = getattr(result, "verdict", "") == "verified"
            return f"第{step}步 输入『{action.text}』结果：{'成功' if ok else '失败（无焦点）'}"
        if at == ActionType.SCROLL:
            return f"第{step}步 滚动结果：{'成功' if result is not None and result.ok else '失败'}"
        if at == ActionType.WAIT:
            return f"第{step}步 等待{int(action.duration_ms) if action.duration_ms else 200}毫秒结果：成功"
        if at == ActionType.PRESS_KEY:
            return f"第{step}步 按键『{action.text}』结果：{'成功' if result is not None and result.ok else '失败'}"
        ok = result is not None and getattr(result, "ok", False)
        return f"第{step}步 {at.value} 结果：{'成功' if ok else '失败'}"

    # ------------------------------------------------------------------ main loop
    def run(
        self,
        task: str,
        world: SimWorld,
        policy_fn: Callable[[str, ScreenPacket, str], list[MotorAction]],
        goal_spec: dict,
        max_steps: int = 20,
        max_sim_ms: float = 15000,
        interrupt_fuse_budget: int = 3,
        step_interval_ms: float = 50,
        max_settle_ms: float = 1500,
    ) -> dict:
        driver = SimDriver(world)
        history_lines: list[str] = []
        steps = 0
        policy_calls = 0
        blocked = 0
        interruptions = 0
        fused = False
        declared_done = False
        success = False
        detail = ""
        verified_ok = 0
        verified_failed = 0
        stopped = False

        while steps < max_steps and world.clock_ms < max_sim_ms and not stopped:
            packet = world.build_packet()
            policy_calls += 1
            try:
                actions = policy_fn(task, packet, "\n".join(history_lines))
            except Exception as exc:  # noqa: BLE001
                detail = f"policy_exception:{type(exc).__name__}:{exc}"
                break
            if actions is None:
                actions = []
            if not isinstance(actions, (list, tuple)):
                actions = [actions]
            actions = [a for a in actions if isinstance(a, MotorAction)]
            if not actions:
                actions = [MotorAction(action_type=ActionType.DONE)]

            halt_batch = False
            for action in actions:
                if steps >= max_steps or world.clock_ms >= max_sim_ms:
                    break
                at = action.action_type

                if at == ActionType.DONE:
                    declared_done = True
                    steps += 1
                    world.ledger["flags"]["agent_declared_done"] = True
                    success, why = world.check_business_goal(goal_spec)
                    detail = f"declared_done:{why}"
                    stopped = True
                    break
                if at in (ActionType.FAIL, ActionType.ASK_HUMAN):
                    steps += 1
                    detail = f"policy_stopped:{at.value}"
                    stopped = True
                    break

                # (1) fire-time rebinding against the CURRENT packet
                resolved_point: Optional[Point] = None
                if self._needs_point(action):
                    status = "ok"
                    if action.target is None:
                        hint = action.point_hint()
                        if hint is None:
                            status = "no_target"
                        else:
                            resolved_point = Point(float(hint[0]), float(hint[1]))
                    else:
                        resolved_point, status = self._resolve(action.target, packet, world)
                    if status != "ok" or resolved_point is None:
                        blocked += 1
                        steps += 1
                        history_lines.append(f"第{steps}步 动作被安全闸拦截（原因：{status}）结果：失败")
                        detail = f"blocked_by_guard:{status}"
                        halt_batch = True
                        break

                # (2) safety gate: critical actions require explicit approval
                if action.risk == "critical":
                    approved = False
                    if self.safety_check_fn is not None:
                        try:
                            approved = bool(self.safety_check_fn(action, packet))
                        except Exception:  # noqa: BLE001
                            approved = False
                    if not approved:
                        blocked += 1
                        steps += 1
                        history_lines.append(f"第{steps}步 动作需人工审批（critical）结果：被拦截")
                        detail = "blocked_by_guard:needs_approval"
                        halt_batch = True
                        break

                # (3) execute on the simulated world (physical coordinate hit-test)
                frame_before = packet.signals.get("frame_gray") if isinstance(packet.signals, dict) else None
                result = driver.execute(action, resolved_point=resolved_point)
                steps += 1
                if resolved_point is not None:
                    self._last_point = (resolved_point.x, resolved_point.y)

                # (4) narration (text only) + expected-predicate settle check
                history_lines.append(self._narrate(steps, action, result, world))
                if action.expected and ("text_present" in action.expected or "text_gone" in action.expected):
                    if self._verify_expected(action, world, max_settle_ms):
                        verified_ok += 1
                    else:
                        verified_failed += 1

                # (5) virtual time of the action itself
                latency = action_latency_ms(action)
                if latency > 0:
                    world.advance_time(latency)

                # (6) exafference: unexpected pixel change outside the action's own panel
                if at in AMBIENT_CHECK_ACTIONS and frame_before is not None:
                    region = self._expected_region(action, result, world)
                    changed = count_changed_outside(frame_before, world.frame_gray(), region, world)
                    if changed > 0:
                        interruptions += 1
                        if interruptions <= int(interrupt_fuse_budget):
                            detail = f"interrupted:replan(exafference_cells={changed})"
                            halt_batch = True
                            break  # discard the remaining actions, replan on the next iteration
                        fused = True

            if stopped:
                break
            _ = halt_batch  # (kept for readability: both exit paths above already broke the loop)
            world.advance_time(step_interval_ms)

        if not stopped and not detail:
            if steps >= max_steps:
                detail = "max_steps_exceeded"
            elif world.clock_ms >= max_sim_ms:
                detail = "max_sim_time_exceeded"
            else:
                detail = "loop_exited"

        history_text = "\n".join(history_lines)
        return {
            "success": bool(success),
            "declared_done": bool(declared_done),
            "steps": int(steps),
            "policy_calls": int(policy_calls),
            "sim_time_ms": float(world.clock_ms),
            "blocked_by_guard": int(blocked),
            "interruptions": int(interruptions),
            "fused": bool(fused),
            "history_has_coords": bool(_has_coord_pattern(history_text)),
            "verified_ok": int(verified_ok),
            "verified_failed": int(verified_failed),
            "detail": str(detail),
            "history_text": history_text,
        }
