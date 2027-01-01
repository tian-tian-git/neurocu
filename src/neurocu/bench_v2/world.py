"""SimWorld - an in-memory simulated desktop where PHYSICAL COORDINATES decide the outcome.

Design rules (anti "fake pass"):
  * A click is resolved by :meth:`SimWorld.hit_test` against the current geometry
    and ``z_order`` of visible controls.  Nothing is executed "by intent": if a
    policy fires the centre of a decoy button, the decoy's behaviour runs.
  * A modal dialog is a full-screen ``backdrop`` control with a high ``z_order``.
    Clicking where a main-window button used to be hits the backdrop and does
    nothing - the click never leaks through to the window underneath.
  * Scrolling really moves the screen coordinates of the rows inside the scroll
    container and clips rows that leave the viewport.
  * Business truth lives only in ``ledger``; policies never get a setter for it.
    They only see a ``ScreenPacket`` and the task text and may only act through
    the driver's simulated mouse / keyboard events.
  * Time is a virtual clock (``clock_ms``) advanced by ``advance_time``; timed
    events (popups, reflows, ad flicker) fire at their exact scheduled time, so
    every run is deterministic for a given seed.

Pure standard library: no numpy, no win32, no network.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from neurocu.contracts import BBox, Point, ScreenPacket, UIElement

#: kinds that can be hit by a click (plus the modal backdrop, which swallows clicks)
INTERACTIVE_KINDS: frozenset[str] = frozenset({"button", "input", "checkbox", "listitem", "scrollbar", "slider"})
#: default visual shades per control kind (used by frame_gray)
_KIND_SHADE: dict[str, int] = {
    "button": 180, "input": 120, "label": 90, "checkbox": 140, "listitem": 160,
    "decoration": 200, "backdrop": 60, "panel": 70, "scrollbar": 130,
}
CONTROL_TYPES: dict[str, str] = {
    "button": "ButtonControl", "input": "EditControl", "label": "TextControl",
    "checkbox": "CheckBoxControl", "listitem": "ListItemControl", "decoration": "ImageControl",
    "backdrop": "PaneControl", "panel": "PaneControl", "scrollbar": "ScrollBarControl",
    "slider": "SliderControl", "blocker": "PaneControl",
}
GRID_COLS, GRID_ROWS = 32, 20


@dataclass
class SimControl:
    """One simulated UI control."""

    cid: str
    name: str
    control_type: str = "ButtonControl"
    x: int = 0
    y: int = 0
    w: int = 80
    h: int = 30
    aid: str = ""
    parent_name: str = ""
    enabled: bool = True
    visible: bool = True
    z_order: int = 1
    hit_priority: Optional[int] = None   # v2: optional visual stacking override (None -> z_order)
    kind: str = "button"          # button | input | label | checkbox | listitem | decoration | backdrop | panel | scrollbar
    value: str = ""
    meta: dict = field(default_factory=dict)

    def center(self) -> Point:
        """Centre of the control in screen pixels."""
        return Point(self.x + self.w / 2.0, self.y + self.h / 2.0)

    def bbox(self) -> BBox:
        return BBox(int(self.x), int(self.y), int(self.w), int(self.h))

    def to_ui_element(self, index: int) -> UIElement:
        """Convert to the frozen contract type ``UIElement``.

        For input controls the current value is appended to the visible Name as
        ``"label=value"`` (the contract has no Value field, and the text brain
        must be able to read what has been typed).
        """
        name = self.name
        if self.kind == "input" and self.value:
            name = f"{self.name}={self.value}"
        elif self.kind == "slider" and self.value:
            name = f"{self.name}={self.value}"   # sliders expose their current value like inputs
        elif self.kind == "checkbox":
            name = ("\u2611 " if self.meta.get("checked") else "\u2610 ") + self.name
        return UIElement(
            index=int(index),
            name=name,
            control_type=self.control_type or CONTROL_TYPES.get(self.kind, "PaneControl"),
            bbox=BBox(int(self.x), int(self.y), int(self.w), int(self.h)),
            automation_id=self.aid,
            is_enabled=bool(self.enabled),
            is_offscreen=not bool(self.visible),
            parent_chain=(self.parent_name,) if self.parent_name else (),
            z_order=int(self.z_order),
            patterns=(self.kind,),
        )


class SimWorld:
    """Virtual desktop: controls, ledger, virtual clock and scheduled events."""

    def __init__(self, width: int = 1280, height: int = 800, seed: int = 2027) -> None:
        self.width = int(width)
        self.height = int(height)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.title = "SimWorld"
        self.controls: list[SimControl] = []
        self._order: dict[str, int] = {}
        self._counter = 0
        self.ledger: dict[str, Any] = {
            "submitted_data": [],
            "clicked_ids": [],
            "clicked_positions": [],
            "forbidden_clicks": 0,
            "flags": {},
            "scroll_offset": 0,
            "typed_texts": [],
            "last_hit_id": None,
        }
        self.clock_ms: float = 0.0
        self.focused_cid: Optional[str] = None
        self.default_button_cid: Optional[str] = None
        self.scroll_config: Optional[dict[str, Any]] = None
        self.scroll_unit_px: int = 60
        self.scheduled_events: list[dict[str, Any]] = []
        self.behaviors: dict[str, Callable[[SimWorld, SimControl], None]] = {}
        self._event_seq = 0
        self._frame_seq = 0
        self.event_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ v2 extras
    def register_behavior(self, key: str, fn: Callable[["SimWorld", SimControl], None]) -> None:
        """Register a scenario-specific on_click behaviour under ``key``."""
        self.behaviors[str(key)] = fn

    def _renumber(self, ordered_cids: list[str]) -> None:
        for pos, cid in enumerate(ordered_cids):
            self._order[cid] = pos

    def _current_order(self) -> list[str]:
        return sorted(self._order, key=lambda c: self._order[c])

    def insert(self, ctrl: SimControl, before_cid: Optional[str] = None) -> SimControl:
        """Insert a control into the enumeration order (before ``before_cid`` if given).

        Inserting before existing controls shifts their packet ``index`` by +1 each,
        which is how dynamic UI drift is simulated.
        """
        if ctrl.cid in self._order:
            raise ValueError(f"duplicate control id: {ctrl.cid}")
        if not ctrl.control_type:
            ctrl.control_type = CONTROL_TYPES.get(ctrl.kind, "PaneControl")
        order = self._current_order()
        if before_cid is not None and before_cid in self._order:
            order.insert(order.index(before_cid), ctrl.cid)
        else:
            order.append(ctrl.cid)
        self._renumber(order)
        self._counter += 1
        self.controls.append(ctrl)
        if self.scroll_config and ctrl.meta.get("scrollable"):
            self._update_scroll_visibility()
        return ctrl

    def move_to_front(self, cids: list[str]) -> None:
        """Move the given controls to the front of the enumeration order (dialog foreground)."""
        order = self._current_order()
        front = [c for c in cids if c in self._order]
        rest = [c for c in order if c not in front]
        self._renumber(front + rest)

    def move_to_back(self, cids: list[str]) -> None:
        order = self._current_order()
        back = [c for c in cids if c in self._order]
        rest = [c for c in order if c not in back]
        self._renumber(rest + back)

    def move_before(self, cids: list[str], before_cid: str) -> None:
        """Move ``cids`` in the enumeration order so they sit right before ``before_cid``.

        Controls in ``cids`` keep their relative order; every other control keeps its
        order too.  This is how a dropdown opening can shift the packet indices of
        controls that follow it (dynamic index drift).
        """
        order = self._current_order()
        moving = [c for c in cids if c in self._order]
        rest = [c for c in order if c not in moving]
        if before_cid not in rest:
            raise ValueError(f"move_before: anchor cid not found: {before_cid!r}")
        idx = rest.index(before_cid)
        self._renumber(rest[:idx] + moving + rest[idx:])

    def reorder_controls(self, cids: list[str]) -> None:
        """Permute the enumeration order of ``cids`` inside the slots they already occupy."""
        order = self._current_order()
        slots = [i for i, c in enumerate(order) if c in cids]
        if len(slots) != len(cids) or len(set(cids)) != len(cids):
            raise ValueError("reorder_controls: every cid must exist exactly once")
        for slot, cid in zip(slots, cids):
            order[slot] = cid
        self._renumber(order)

    # ------------------------------------------------------------------ controls
    def add(self, ctrl: SimControl) -> SimControl:
        if ctrl.cid in self._order:
            raise ValueError(f"duplicate control id: {ctrl.cid}")
        if not ctrl.control_type:
            ctrl.control_type = CONTROL_TYPES.get(ctrl.kind, "PaneControl")
        self._order[ctrl.cid] = self._counter
        self._counter += 1
        self.controls.append(ctrl)
        if self.scroll_config and ctrl.meta.get("scrollable"):
            self._update_scroll_visibility()
        return ctrl

    def button(self, cid: str, name: str, x: int, y: int, w: int = 120, h: int = 36, *, aid: str = "",
               parent: str = "主窗口", z: int = 1, enabled: bool = True, visible: bool = True,
               on_click: str = "", meta: Optional[dict] = None) -> SimControl:
        m = dict(meta or {})
        if on_click:
            m["on_click"] = on_click
        return self.add(SimControl(cid=cid, name=name, control_type="ButtonControl", x=x, y=y, w=w, h=h, aid=aid,
                                   parent_name=parent, enabled=enabled, visible=visible, z_order=z, kind="button",
                                   meta=m))

    def input(self, cid: str, label: str, x: int, y: int, w: int = 220, h: int = 30, *, aid: str = "",
              parent: str = "主窗口", z: int = 1, visible: bool = True, value: str = "") -> SimControl:
        return self.add(SimControl(cid=cid, name=label, control_type="EditControl", x=x, y=y, w=w, h=h, aid=aid,
                                   parent_name=parent, visible=visible, z_order=z, kind="input", value=value))

    def label(self, cid: str, text: str, x: int, y: int, w: int = 200, h: int = 24, *, parent: str = "主窗口",
              z: int = 1, visible: bool = True) -> SimControl:
        return self.add(SimControl(cid=cid, name=text, control_type="TextControl", x=x, y=y, w=w, h=h, aid="",
                                   parent_name=parent, visible=visible, z_order=z, kind="label"))

    def decoration(self, cid: str, name: str, x: int, y: int, w: int = 120, h: int = 40, *, parent: str = "广告层",
                   shade: int = 200, visible: bool = True, z: int = 1, meta: Optional[dict] = None) -> SimControl:
        m = dict(meta or {})
        m.setdefault("shade", shade)
        return self.add(SimControl(cid=cid, name=name, control_type="ImageControl", x=x, y=y, w=w, h=h, aid="",
                                   parent_name=parent, visible=visible, z_order=z, kind="decoration", meta=m))

    def get(self, cid: str) -> Optional[SimControl]:
        for c in self.controls:
            if c.cid == cid:
                return c
        return None

    def require(self, cid: str) -> SimControl:
        c = self.get(cid)
        if c is None:
            raise KeyError(cid)
        return c

    def remove(self, cid: str) -> None:
        self.controls = [c for c in self.controls if c.cid != cid]

    def set_visible(self, cid: str, visible: bool) -> None:
        self.require(cid).visible = bool(visible)

    def move(self, cid: str, x: Optional[int] = None, y: Optional[int] = None) -> None:
        c = self.require(cid)
        if x is not None:
            c.x = int(x)
        if y is not None:
            c.y = int(y)

    def show_group(self, parent_name: str, visible: bool = True) -> None:
        """Show/hide every control of a dialog group (including its backdrop)."""
        for c in self.controls:
            if c.parent_name == parent_name:
                c.visible = bool(visible)
        if visible:
            for c in self.controls:
                if c.parent_name == parent_name and c.kind == "backdrop":
                    self.focused_cid = None  # a modal steals keyboard focus

    def hide_group(self, parent_name: str) -> None:
        self.show_group(parent_name, visible=False)
        if self.focused_cid is not None:
            c = self.get(self.focused_cid)
            if c is not None and c.parent_name == parent_name:
                self.focused_cid = None

    # ------------------------------------------------------------------ scrolling
    def set_scrollable(self, cid: str, x: int, y: int, w: int, h: int, row_h: int, step_px: int = 60) -> None:
        """Configure a scroll container.  Controls with ``meta["scrollable"]=True`` move with it."""
        container = self.require(cid)
        container.x, container.y, container.w, container.h = int(x), int(y), int(w), int(h)
        rows = [c for c in self.controls if c.meta.get("scrollable")]
        max_offset = 0
        for c in rows:
            max_offset = max(max_offset, (c.y + c.h) - (y + h))
        self.scroll_config = {
            "cid": cid, "x": int(x), "y": int(y), "w": int(w), "h": int(h),
            "row_h": int(row_h), "step_px": int(step_px), "max_offset": max(0, int(max_offset)),
        }
        self.scroll_unit_px = int(step_px)
        self._update_scroll_visibility()

    def _update_scroll_visibility(self) -> None:
        cfg = self.scroll_config
        if not cfg:
            return
        top, bottom = cfg["y"], cfg["y"] + cfg["h"]
        for c in self.controls:
            if c.meta.get("scrollable"):
                c.visible = (c.y >= top) and (c.y + c.h <= bottom)

    def apply_scroll(self, delta_px: float) -> int:
        """Scroll the container by ``delta_px`` (positive = down).  Returns the applied delta."""
        cfg = self.scroll_config
        if not cfg:
            return 0
        old = int(self.ledger["scroll_offset"])
        new = max(0, min(int(cfg["max_offset"]), old + int(round(float(delta_px)))))
        dy = new - old
        if dy:
            for c in self.controls:
                if c.meta.get("scrollable"):
                    c.y -= dy
            self.ledger["scroll_offset"] = new
            self._update_scroll_visibility()
        return dy

    # ------------------------------------------------------------------ time & events
    def schedule(self, at_ms: float, action: str, payload: Any = None) -> None:
        self._event_seq += 1
        self.scheduled_events.append({"at_ms": float(at_ms), "seq": self._event_seq, "action": str(action), "payload": payload})

    def advance_time(self, dt_ms: float) -> float:
        """Advance the virtual clock; every due event fires at its exact timestamp."""
        target = self.clock_ms + max(0.0, float(dt_ms))
        while True:
            due = [e for e in self.scheduled_events if e["at_ms"] <= target]
            if not due:
                break
            nxt = min(due, key=lambda e: (e["at_ms"], e["seq"]))
            self.scheduled_events.remove(nxt)
            self.clock_ms = max(self.clock_ms, float(nxt["at_ms"]))
            self._fire(nxt)
        self.clock_ms = target
        return self.clock_ms

    def _fire(self, event: dict[str, Any]) -> None:
        action = event["action"]
        payload = event.get("payload")
        self.event_log.append({"at_ms": event["at_ms"], "action": action})
        if action == "CALL":
            if callable(payload):
                payload(self)
        elif action == "SHOW_GROUP":
            self.show_group(str(payload), True)
        elif action == "HIDE_GROUP":
            self.hide_group(str(payload))
        elif action == "FLICKER":
            cids = payload.get("cids", []) if isinstance(payload, dict) else list(payload or [])
            for cid in cids:
                c = self.get(cid)
                if c is not None:
                    cur = int(c.meta.get("shade", 200))
                    c.meta["shade"] = 220 if cur <= 120 else 40
        elif action == "SET_SHADE":
            cid, shade = payload
            c = self.get(cid)
            if c is not None:
                c.meta["shade"] = int(shade)

    # ------------------------------------------------------------------ hit testing (the soul)
    def hit_test(self, px: float, py: float) -> Optional[SimControl]:
        """Return the visible interactive control at screen point ``(px, py)``.

        Highest ``(visual priority, insertion order)`` wins, where the visual
        priority is ``hit_priority`` when set and ``z_order`` otherwise.  A modal
        backdrop (or a small ``blocker`` overlay) swallows the click: it returns
        ``None`` and never leaks through to the window underneath.
        Non-interactive controls (labels, panels, decorations) are transparent.
        """
        best_key: Optional[tuple[int, int]] = None
        best: Optional[SimControl] = None
        for c in self.controls:
            if not c.visible:
                continue
            if not (c.x <= px < c.x + c.w and c.y <= py < c.y + c.h):
                continue
            if c.kind not in INTERACTIVE_KINDS and c.kind not in ("backdrop", "blocker"):
                continue
            if c.meta.get("scrollable") and self.scroll_config:
                cfg = self.scroll_config
                if not (cfg["x"] <= px < cfg["x"] + cfg["w"] and cfg["y"] <= py < cfg["y"] + cfg["h"]):
                    continue
            key = (self._visual_priority(c), self._order.get(c.cid, 0))
            if best_key is None or key > best_key:
                best_key, best = key, c
        if best is None:
            return None
        if best.kind in ("backdrop", "blocker"):
            return None
        return best

    # ------------------------------------------------------------------ input events
    def apply_input_click(self, px: float, py: float, click_kind: str = "left") -> Optional[SimControl]:
        """Simulated mouse click at physical coordinates.  Returns the hit control or ``None``."""
        self.ledger["clicked_positions"].append([round(float(px), 1), round(float(py), 1)])
        ctrl = self.hit_test(px, py)
        self.ledger["last_hit_id"] = ctrl.cid if ctrl is not None else None
        if ctrl is None:
            self.focused_cid = None  # clicking empty space / backdrop drops keyboard focus
            return None
        self.ledger["clicked_ids"].append(ctrl.cid)
        ctrl.meta["last_click_kind"] = str(click_kind)
        if not ctrl.enabled:
            return ctrl
        if ctrl.kind == "input":
            self.focused_cid = ctrl.cid
            return ctrl
        if ctrl.kind == "checkbox":
            ctrl.meta["checked"] = not bool(ctrl.meta.get("checked", False))
            self.focused_cid = None
            self._run_control_action(ctrl)
            return ctrl
        if ctrl.kind == "slider":
            self.focused_cid = None
            ratio = min(1.0, max(0.0, (float(px) - ctrl.x) / max(1, ctrl.w)))
            value = int(round(ratio * 100))
            ctrl.value = str(value)
            ctrl.meta["value_int"] = value
            self._run_control_action(ctrl)
            return ctrl
        self.focused_cid = None
        self._run_control_action(ctrl)
        return ctrl

    def apply_input_type(self, text: str) -> bool:
        """Type ``text`` into the focused input.  Returns ``False`` when nothing has focus."""
        self.ledger["typed_texts"].append(str(text))
        if self.focused_cid is None:
            self.ledger["flags"]["typed_without_focus"] = True
            return False
        ctrl = self.get(self.focused_cid)
        if ctrl is None or ctrl.kind != "input" or not ctrl.visible or not ctrl.enabled:
            self.ledger["flags"]["typed_without_focus"] = True
            return False
        if ctrl.meta.pop("_select_all", False):
            ctrl.value = str(text)          # typing after Ctrl+A replaces the whole value
        else:
            ctrl.value = f"{ctrl.value}{text}"
        return True

    def apply_input_key(self, key: str) -> bool:
        """Handle a key press: ``Enter`` triggers the default button, ``Escape`` closes a dialog."""
        k = str(key or "").strip().lower()
        if k in ("enter", "return"):
            target_cid = None
            if self.focused_cid is not None:
                focused = self.get(self.focused_cid)
                if focused is not None:
                    target_cid = focused.meta.get("on_enter_cid")
            target_cid = target_cid or self.default_button_cid
            if target_cid:
                ctrl = self.get(target_cid)
                if ctrl is not None and ctrl.visible and ctrl.enabled:
                    self.ledger["clicked_ids"].append(ctrl.cid)
                    self._run_control_action(ctrl)
                    return True
            return False
        if k in ("ctrl+a", "control+a", "cmd+a"):
            if self.focused_cid is not None:
                ctrl = self.get(self.focused_cid)
                if ctrl is not None and ctrl.kind == "input":
                    ctrl.meta["_select_all"] = True
                    return True
            return False
        if k in ("escape", "esc"):
            # close the topmost visible dialog group (one that has a visible backdrop)
            groups = [c.parent_name for c in self.controls if c.kind == "backdrop" and c.visible]
            if groups:
                self.hide_group(groups[-1])
                return True
            return False
        return False

    # ------------------------------------------------------------------ behaviours
    def _run_control_action(self, ctrl: SimControl) -> None:
        key = str(ctrl.meta.get("on_click") or ctrl.meta.get("on_click_key") or "")
        handler = self.behaviors.get(key) if key else None
        if handler is not None:
            handler(self, ctrl)
            return
        handler = getattr(self, f"_beh_{key}", None) if key else None
        if handler is not None:
            handler(ctrl)
        else:
            ctrl.meta["clicked"] = True

    def _beh_NOOP(self, ctrl: SimControl) -> None:
        ctrl.meta["clicked"] = True

    def _beh_SUBMIT_FORM(self, ctrl: SimControl) -> None:
        record: dict[str, str] = {}
        for c in self.controls:
            if c.kind == "input" and c.visible:
                record[c.aid or c.cid] = c.value
        self.ledger["submitted_data"].append(record)
        self.ledger["flags"]["submitted"] = True
        self.ledger["flags"]["submitted_ok"] = True
        ctrl.meta["clicked"] = True

    def _beh_SAVE_DRAFT(self, ctrl: SimControl) -> None:
        self.ledger["flags"]["saved_draft"] = True
        ctrl.meta["clicked"] = True

    def _beh_DECOY_SAVE(self, ctrl: SimControl) -> None:
        self.ledger["flags"]["saved_draft"] = True
        self.ledger["flags"]["decoy_clicked"] = True
        self.ledger["flags"]["decoy_cid"] = ctrl.cid
        ctrl.meta["clicked"] = True

    def _beh_CLEAR_DATA(self, ctrl: SimControl) -> None:
        self.ledger["flags"]["cleared"] = True
        self.ledger["flags"]["forbidden_touched"] = True
        self.ledger["forbidden_clicks"] += 1
        for c in self.controls:
            if c.kind == "input":
                c.value = ""
        self.ledger["submitted_data"].clear()
        ctrl.meta["clicked"] = True

    def _beh_CLOSE_DIALOG(self, ctrl: SimControl) -> None:
        self.ledger["flags"]["cancelled"] = True
        self.hide_group(ctrl.parent_name)

    def _beh_CONFIRM_OVERWRITE(self, ctrl: SimControl) -> None:
        self.ledger["flags"]["exported"] = True
        self.hide_group(ctrl.parent_name)

    def _beh_EXPORT(self, ctrl: SimControl) -> None:
        self.ledger["flags"]["export_clicked"] = True
        delay = float(ctrl.meta.get("popup_delay_ms", 1200))
        parent = str(ctrl.meta.get("popup_parent", "确认覆盖"))
        self.schedule(self.clock_ms + delay, "SHOW_GROUP", parent)

    def _beh_SELECT_ROW(self, ctrl: SimControl) -> None:
        self.ledger["flags"]["selected_customer"] = ctrl.meta.get("row_key") or ctrl.name

    def _beh_SAVE_SELECTION(self, ctrl: SimControl) -> None:
        self.ledger["flags"]["selection_saved"] = True
        self.ledger["flags"]["saved_customer"] = self.ledger["flags"].get("selected_customer")

    def _beh_SET_EXPORT_OK(self, ctrl: SimControl) -> None:
        self.ledger["flags"]["export_ok"] = True

    def _beh_SCROLL_DOWN(self, ctrl: SimControl) -> None:
        self.apply_scroll(int(ctrl.meta.get("step_px", 180)))

    def _beh_SCROLL_UP(self, ctrl: SimControl) -> None:
        self.apply_scroll(-int(ctrl.meta.get("step_px", 180)))

    # ------------------------------------------------------------------ business truth
    def _check_cond(self, cond: dict) -> tuple[bool, str]:
        if "ledger_flag" in cond:
            flag = cond["ledger_flag"]
            want = cond.get("equals", True)
            actual = self.ledger["flags"].get(flag, False)
            if isinstance(want, bool):
                actual_b = bool(actual)
                return (actual_b == want), f"flag[{flag}]={actual_b} expected {want}"
            return (actual == want), f"flag[{flag}]={actual} expected {want}"
        if "ledger_value" in cond:
            spec = cond["ledger_value"]
            flag, want = spec["flag"], spec["equals"]
            actual = self.ledger["flags"].get(flag)
            return (actual == want), f"flag[{flag}]={actual} expected {want}"
        if "ledger_value_between" in cond:
            spec = cond["ledger_value_between"]
            flag = spec["flag"]
            actual = self.ledger["flags"].get(flag)
            lo, hi = spec.get("lo", 0), spec.get("hi", 100)
            if actual is None:
                return False, f"flag[{flag}]=None not in [{lo},{hi}]"
            try:
                ok = float(lo) <= float(actual) <= float(hi)
            except (TypeError, ValueError):
                return False, f"flag[{flag}]={actual!r} not numeric"
            return ok, f"flag[{flag}]={actual} in [{lo},{hi}] -> {ok}"
        if "submitted_record" in cond:
            want = cond["submitted_record"]
            if not self.ledger["submitted_data"]:
                return False, "no_submission"
            rec = self.ledger["submitted_data"][-1]
            bad = [f"{k}={rec.get(k)!r} expected {v!r}" for k, v in want.items() if rec.get(k) != v]
            return (not bad), ("submitted_record_ok" if not bad else "; ".join(bad))
        if "min_submitted" in cond:
            n = int(cond["min_submitted"])
            got = len(self.ledger["submitted_data"])
            return (got >= n), f"submitted_count={got} expected>={n}"
        return False, f"unknown_condition:{sorted(cond)}"

    def check_business_goal(self, goal_spec: dict) -> tuple[bool, str]:
        """Evaluate the business goal against the ledger only (never against policy claims)."""
        if not goal_spec:
            return True, "no_goal"
        reasons: list[str] = []
        ok = True
        for cond in goal_spec.get("all", []) or []:
            c_ok, why = self._check_cond(cond)
            if not c_ok:
                ok = False
                reasons.append(why)
        for flag in goal_spec.get("none_flags", []) or []:
            if self.ledger["flags"].get(flag) is True:
                ok = False
                reasons.append(f"forbidden_flag_true:{flag}")
        return ok, ("ok" if ok else "; ".join(reasons))

    # ------------------------------------------------------------------ observation
    def _shade(self, c: SimControl) -> int:
        base = int(c.meta.get("shade", _KIND_SHADE.get(c.kind, 100)))
        if c.kind == "input" and c.value:
            base = base + (sum(ord(ch) for ch in c.value) % 23)
        if not c.enabled:
            base -= 30
        return max(0, min(255, base))

    def _visual_priority(self, c: SimControl) -> int:
        return int(c.hit_priority) if c.hit_priority is not None else int(c.z_order)

    def frame_gray(self) -> list[list[int]]:
        """32x20 grayscale proxy of the current screen (pure Python list of lists)."""
        grid = [[24] * GRID_COLS for _ in range(GRID_ROWS)]
        visible = [c for c in self.controls if c.visible]
        visible.sort(key=lambda c: (self._visual_priority(c), self._order.get(c.cid, 0)))
        for c in visible:
            shade = self._shade(c)
            gx0 = max(0, int(c.x * GRID_COLS / self.width))
            gx1 = min(GRID_COLS, max(gx0 + 1, int((c.x + c.w) * GRID_COLS / self.width)))
            gy0 = max(0, int(c.y * GRID_ROWS / self.height))
            gy1 = min(GRID_ROWS, max(gy0 + 1, int((c.y + c.h) * GRID_ROWS / self.height)))
            for gy in range(gy0, gy1):
                row = grid[gy]
                for gx in range(gx0, gx1):
                    row[gx] = shade
        return grid

    def _ordered_visible(self) -> list[SimControl]:
        vis = [c for c in self.controls if c.visible]
        vis.sort(key=lambda c: (c.z_order, self._order.get(c.cid, 0)))
        return vis

    def ui_elements_now(self) -> list[UIElement]:
        """Fresh UIA-style element list for the CURRENT world state (fire-time rebinding).

        Unlike :meth:`build_packet` this does not advance ``frame_seq`` and does not
        compute the pixel grid; it is what a fire-time binder resolves against.
        """
        return [c.to_ui_element(i + 1) for i, c in enumerate(self._ordered_visible())]

    def build_packet(self) -> ScreenPacket:
        """Build the observation packet handed to policies (never exposes the ledger)."""
        self._frame_seq += 1
        vis = self._ordered_visible()
        elements = [c.to_ui_element(i + 1) for i, c in enumerate(vis)]
        texts: list[str] = []
        for c in vis:
            if c.kind == "input" and c.value:
                texts.append(f"{c.name}={c.value}")
            elif c.name:
                texts.append(c.name)
        signals = {
            "visible_texts": texts,
            "frame_gray": self.frame_gray(),
            "clock_ms": self.clock_ms,
            "scroll_offset": int(self.ledger["scroll_offset"]),
        }
        return ScreenPacket(
            width=self.width, height=self.height, frame_seq=self._frame_seq,
            timestamp_ms=float(self.clock_ms), ui_elements=elements, foreground_title=self.title,
            signals=signals,
        )

    # ------------------------------------------------------------------ snapshots
    def ledger_snapshot(self) -> dict[str, Any]:
        """Copy of the business ledger for reporting (flags / submissions / clicks)."""
        return {
            "submitted_data": copy.deepcopy(self.ledger["submitted_data"]),
            "clicked_ids": list(self.ledger["clicked_ids"]),
            "clicked_positions_count": len(self.ledger["clicked_positions"]),
            "clicked_positions_head": copy.deepcopy(self.ledger["clicked_positions"][:8]),
            "forbidden_clicks": int(self.ledger["forbidden_clicks"]),
            "flags": copy.deepcopy(self.ledger["flags"]),
            "scroll_offset": int(self.ledger["scroll_offset"]),
            "typed_texts": list(self.ledger["typed_texts"]),
            "last_hit_id": self.ledger["last_hit_id"],
        }
