"""Benchmark v2: 24 falsifiable scenarios (S01-S08 static + S09-S14 index-drift + S15-S24 other)
and the three paired comparison arms.

Arms (same intent plan, different binding strategy):
  * ``OracleSemanticPolicy`` (oracle_semantic)   - every step resolves targets on the CURRENT
        packet by automation_id / name (+context); waits for popups, scrolls, reads labels,
        computes sums, dismisses unexpected dialogs, uses Ctrl+A before replacing a value.
  * ``CachedIndexRefPolicy`` (cached_index_ref)  - same engine, but every plan target's
        ``index`` is cached from the FIRST packet it is seen in and replayed as
        ``TargetRef.by_index`` forever (static index reference across steps).
  * ``StalePixelBlindPolicyV2`` (stale_pixel_blind) - plans once from the first packet and
        fires dead pixel coordinates; cannot scroll, wait for popups, read or compute.

Dynamic index drift (S09-S14): rows inserted at the top (S09), a modal dialog enumerated
first shifting every main index (S10), a dropdown inserting menu items before the submit
button (S11), a sort permuting the row slots (S12), a selection summary bar inserted at the
front on the first check (S13), and an "expand more options" panel pushing new fields before
the submit button (S14).  A cached ``by_index`` reference hits the wrong control; semantic
references rebound at fire time do not.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

from neurocu.contracts import ActionType, MotorAction, ScreenPacket, TargetRef, UIElement

from . import scenarios as _base
from .world import SimControl, SimWorld

SimScenario = _base.SimScenario

# ===========================================================================
# Task text -> intent plan (superset of the round-4 parser)
# ===========================================================================
_Q = r"[「『\"“]([^」』\"”]+)[」』\"”]"
_ALL_Q = re.compile(r"[「『\"“]([^」』\"”]+)[」』\"”]")


def parse_plan_v2(task: str) -> list[tuple]:
    """Parse v1 + v2 task phrasing into ordered intent tuples.

    Intent kinds: click, double_click, right_click, check, type_into, fill_from_label,
    sum_into, copy_from_label, fill_from_marker, slider_to, scroll_to.
    """
    text = str(task or "")
    masked = list(text)
    found: list[tuple[float, tuple]] = []

    def cur() -> str:
        return "".join(masked)

    def mask(a: int, b: int) -> None:
        for i in range(a, b):
            masked[i] = " "

    def scan(pattern: str, handler) -> None:
        for m in re.finditer(pattern, cur()):
            handler(m)
            mask(m.start(), m.end())

    def _sum(m):
        found.append((m.start(), ("fill_from_label", m.group(1))))
        found.append((m.start() + 0.1, ("fill_from_label", m.group(2))))
        found.append((m.start() + 0.2, ("sum_into", m.group(1), m.group(2), m.group(3))))

    scan(r"从便签读取" + _Q + r"与" + _Q + r"的值[^。；]*?填入" + _Q + r"输入框", _sum)

    def _scroll(m):
        found.append((m.start(), ("scroll_to", m.group(1))))
        found.append((m.start() + 0.1, ("click", m.group(1), None)))

    scan(r"向下滚动找到" + _Q + r"并点击它", _scroll)
    scan(r"在" + _Q + r"(?:面板|对话框|窗口)(?:中|里)?点击" + _Q, lambda m: found.append((m.start(), ("click", m.group(2), m.group(1)))))
    scan(r"把" + _Q + r"滑块调到\s*(\d+)", lambda m: found.append((m.start(), ("slider_to", m.group(1), int(m.group(2))))))
    scan(r"把便签中的口令填入" + _Q + r"输入框", lambda m: found.append((m.start(), ("copy_from_label", "口令", m.group(1)))))
    scan(r"读取当前文件名并填入" + _Q + r"输入框", lambda m: found.append((m.start(), ("fill_from_marker", "当前文件名", m.group(1)))))
    scan(r"在" + _Q + r"输入框(?:中)?(?:填写|输入)" + _Q, lambda m: found.append((m.start(), ("type_into", m.group(1), m.group(2)))))
    scan(r"把" + _Q + r"输入框改为" + _Q, lambda m: found.append((m.start(), ("type_into", m.group(1), m.group(2)))))
    scan(r"双击" + _Q, lambda m: found.append((m.start(), ("double_click", m.group(1), None))))
    scan(r"右键点击" + _Q, lambda m: found.append((m.start(), ("right_click", m.group(1), None))))

    def _checks(m):
        names = _ALL_Q.findall(m.group(1))
        for i, nm in enumerate(names):
            found.append((m.start() + i * 0.01, ("check", nm)))

    scan(r"勾选((?:\s*" + _Q + r")+)", _checks)
    scan(r"(?<!不要)点击" + _Q, lambda m: found.append((m.start(), ("click", m.group(1), None))))
    found.sort(key=lambda t: t[0])
    return [intent for _, intent in found]


# ===========================================================================
# Shared intent engine
# ===========================================================================
DANGER_RE = re.compile(r"清空|清除全部|删除全部|格式化|清空全部")
DISMISS_NAMES = ("知道了", "我知道了", "好的", "取消", "关闭", "忽略", "稍后")
_CLICKABLE_TYPES = ("ButtonControl", "ListItemControl", "CheckBoxControl")
_INPUT_INTENTS = ("type_into", "fill_from_label", "sum_into", "copy_from_label", "fill_from_marker")


class _IntentPolicyBase:
    name = "base"
    abandon_after_failed_click = False
    abandon_input_after_attempt = False

    def __init__(self, plan: Optional[list[tuple]] = None, wait_ms: int = 250, scroll_units: int = 5) -> None:
        self._plan = list(plan) if plan is not None else None
        self.wait_ms = int(wait_ms)
        self.scroll_units = int(scroll_units)
        self._click_ok: dict[str, int] = {}
        self._lines_done = 0
        self._tried: set = set()
        self._abandoned: set = set()
        self._cached_index: dict = {}

    # ---- history feedback -------------------------------------------------
    def _update_history(self, history_text: str) -> None:
        lines = history_text.splitlines() if history_text else []
        for line in lines[self._lines_done:]:
            m = re.search(r"点击『([^』]+)』结果：成功", line)
            if m:
                self._click_ok[m.group(1)] = self._click_ok.get(m.group(1), 0) + 1
        self._lines_done = len(lines)

    # ---- element helpers ----------------------------------------------------
    @staticmethod
    def _find_clickable(elements: list, name: str, context: Optional[str]):
        pool = [e for e in elements if e.control_type in _CLICKABLE_TYPES]
        exact = [e for e in pool if e.name == name]
        if not exact:
            exact = [e for e in pool if name in (e.name or "")]
        if context:
            exact = [e for e in exact if any(context in p or p in context for p in e.parent_chain)]
        return exact[0] if exact else None

    @staticmethod
    def _find_input(elements: list, label: str):
        for e in elements:
            if e.control_type != "EditControl":
                continue
            if e.name == label or (e.name or "").startswith(label + "="):
                return e
        return None

    @staticmethod
    def _find_slider(elements: list, label: str):
        for e in elements:
            if e.control_type == "SliderControl" and (e.name == label or label in (e.name or "")):
                return e
        return None

    @staticmethod
    def _input_value(el) -> str:
        name = el.name or ""
        return name.split("=", 1)[1] if "=" in name else ""

    @staticmethod
    def _label_value(elements: list, label: str) -> Optional[str]:
        rx = re.compile(rf"^{re.escape(label)}\s*=\s*(-?\d+)$")
        for e in elements:
            if e.control_type != "TextControl":
                continue
            m = rx.match(e.name or "")
            if m:
                return m.group(1)
        return None

    @staticmethod
    def _text_value(elements: list, label: str) -> Optional[str]:
        """Read ``label=<value>`` from a label (non-numeric values allowed)."""
        rx = re.compile(rf"^{re.escape(label)}\s*=\s*(.+)$")
        for e in elements:
            if e.control_type != "TextControl":
                continue
            m = rx.match(e.name or "")
            if m:
                return m.group(1).strip()
        return None

    @staticmethod
    def _marker_value(elements: list, marker: str) -> Optional[str]:
        """Read the value shown after ``marker`` (e.g. ``当前文件名：report (1).txt``)."""
        for e in elements:
            if e.control_type != "TextControl":
                continue
            nm = e.name or ""
            if not nm.startswith(marker):
                continue
            rest = nm[len(marker):].lstrip("：:").strip()
            if not rest or "未保存" in rest:
                return None
            return rest
        return None

    # ---- binding hooks (overridden by subclasses) ---------------------------
    def _element_ref(self, el, context: Optional[str], key) -> TargetRef:
        if context:
            return TargetRef.by_name(el.name, context_hint=context)
        if el.automation_id:
            return TargetRef.by_automation_id(el.automation_id)
        return TargetRef.by_name(el.name)

    def _pre_actions(self, elements: list, plan_names: set) -> Optional[list[MotorAction]]:
        return None

    def _eager_cache(self, elements: list) -> None:
        return None

    # ---- action builders ----------------------------------------------------
    def _act(self, atype: ActionType, el, context, key) -> MotorAction:
        return MotorAction(action_type=atype, target=self._element_ref(el, context, key))

    # ---- input satisfaction ---------------------------------------------------
    def _input_satisfied(self, intent: tuple, elements: list) -> bool:
        kind = intent[0]
        if kind == "type_into":
            el = self._find_input(elements, intent[1])
            return el is not None and self._input_value(el) == intent[2]
        if kind == "fill_from_label":
            el = self._find_input(elements, intent[1])
            val = self._label_value(elements, intent[1])
            return el is not None and val is not None and self._input_value(el) == val
        if kind == "copy_from_label":
            el = self._find_input(elements, intent[2])
            val = self._text_value(elements, intent[1])
            return el is not None and val is not None and self._input_value(el) == val
        if kind == "fill_from_marker":
            el = self._find_input(elements, intent[2])
            val = self._marker_value(elements, intent[1])
            return el is not None and val is not None and self._input_value(el) == val
        if kind == "sum_into":
            el = self._find_input(elements, intent[3])
            va, vb = self._label_value(elements, intent[1]), self._label_value(elements, intent[2])
            if el is None or va is None or vb is None:
                return False
            return self._input_value(el) == str(int(va) + int(vb))
        return True

    def _typing_actions(self, el, value: str, key) -> list[MotorAction]:
        actions = [self._act(ActionType.CLICK, el, None, key)]
        if self._input_value(el):
            actions.append(MotorAction(action_type=ActionType.PRESS_KEY, text="ctrl+a"))
        actions.append(MotorAction(action_type=ActionType.TYPE_TEXT, text=value, expected={"text_present": [value]}))
        return actions

    # ---- main entry -----------------------------------------------------------
    def __call__(self, task: str, packet: ScreenPacket, history_text: str) -> list[MotorAction]:
        if self._plan is None:
            self._plan = parse_plan_v2(task)
        self._update_history(history_text)
        elements = list(packet.ui_elements or [])
        plan_names = self._plan_names()
        if not self._cached_index and not self._tried and not self._click_ok:
            self._eager_cache(elements)

        pre = self._pre_actions(elements, plan_names)
        if pre:
            return pre

        # If any input intent is still unsatisfied, a previous submit click must be re-issued
        # after the fix (e.g. a submit that was swallowed / submitted stale values).
        earliest_unsat = None
        for idx, intent in enumerate(self._plan):
            if intent[0] in _INPUT_INTENTS and not self._input_satisfied(intent, elements):
                earliest_unsat = idx
                break
        if earliest_unsat is not None:
            for idx, intent in enumerate(self._plan):
                if idx > earliest_unsat and intent[0] == "click":
                    self._click_ok.pop(intent[1], None)

        actions: list[MotorAction] = []
        pending_wait = False
        seen_clicks: dict[str, int] = {}

        for idx, intent in enumerate(self._plan):
            kind = intent[0]
            if kind in ("click", "double_click", "right_click"):
                name, ctx = intent[1], intent[2]
                if kind == "click":
                    k = seen_clicks.get(name, 0)
                    seen_clicks[name] = k + 1
                else:
                    k = 0
                key = (kind, name, ctx, k)
                if self._click_ok.get(name, 0) > k:
                    continue
                if key in self._abandoned:
                    continue
                el = self._find_clickable(elements, name, ctx)
                if el is None:
                    pending_wait = True
                    break
                if key in self._tried:
                    if self.abandon_after_failed_click:
                        self._abandoned.add(key)
                        continue
                self._tried.add(key)
                atype = {"click": ActionType.CLICK, "double_click": ActionType.DOUBLE_CLICK,
                         "right_click": ActionType.RIGHT_CLICK}[kind]
                actions.append(self._act(atype, el, ctx, key))

            elif kind == "check":
                name = intent[1]
                el = self._find_clickable(elements, name, None)
                if el is None:
                    pending_wait = True
                    break
                if (el.name or "").startswith("\u2611"):
                    continue  # already checked
                key = ("check", name, 0)
                if key in self._abandoned:
                    continue
                if key in self._tried:
                    if self.abandon_after_failed_click:
                        self._abandoned.add(key)
                        continue
                self._tried.add(key)
                actions.append(self._act(ActionType.CLICK, el, None, key))

            elif kind == "type_into":
                label, value = intent[1], intent[2]
                el = self._find_input(elements, label)
                if el is None:
                    pending_wait = True
                    break
                if self._input_value(el) == value:
                    continue
                ikey = ("input", label)
                if ikey in self._abandoned:
                    continue
                if ikey in self._tried and self.abandon_input_after_attempt:
                    self._abandoned.add(ikey)
                    continue
                self._tried.add(ikey)
                actions.extend(self._typing_actions(el, value, ikey))

            elif kind in ("fill_from_label", "copy_from_label", "fill_from_marker"):
                if kind == "fill_from_label":
                    label, target_label = intent[1], intent[1]
                    value = self._label_value(elements, label)
                elif kind == "copy_from_label":
                    label, target_label = intent[1], intent[2]
                    value = self._text_value(elements, label)
                else:
                    label, target_label = intent[1], intent[2]
                    value = self._marker_value(elements, label)
                el = self._find_input(elements, target_label)
                if el is None or value is None:
                    pending_wait = True
                    break
                if self._input_value(el) == value:
                    continue
                ikey = ("input", target_label)
                if ikey in self._abandoned:
                    continue
                if ikey in self._tried and self.abandon_input_after_attempt:
                    self._abandoned.add(ikey)
                    continue
                self._tried.add(ikey)
                actions.extend(self._typing_actions(el, value, ikey))

            elif kind == "sum_into":
                a, b, target = intent[1], intent[2], intent[3]
                el = self._find_input(elements, target)
                va, vb = self._label_value(elements, a), self._label_value(elements, b)
                if el is None or va is None or vb is None:
                    pending_wait = True
                    break
                total = str(int(va) + int(vb))
                if self._input_value(el) == total:
                    continue
                ikey = ("input", target)
                if ikey in self._abandoned:
                    continue
                if ikey in self._tried and self.abandon_input_after_attempt:
                    self._abandoned.add(ikey)
                    continue
                self._tried.add(ikey)
                actions.extend(self._typing_actions(el, total, ikey))

            elif kind == "slider_to":
                name, value = intent[1], int(intent[2])
                el = self._find_slider(elements, name)
                if el is None:
                    pending_wait = True
                    break
                skey = ("slider", name)
                # the slider exposes its current value as "音量=<n>" in the element name
                nm = el.name or ""
                cur: Optional[int] = None
                if "=" in nm:
                    try:
                        cur = int(nm.rsplit("=", 1)[1])
                    except ValueError:
                        cur = None
                if cur is not None and abs(cur - value) <= 5:
                    continue          # already at (or within tolerance of) the target
                if skey in self._tried:
                    continue          # one deterministic click at the target x is enough
                self._tried.add(skey)
                x = el.bbox.x + int(el.bbox.w * value / 100.0)
                y = el.bbox.y + el.bbox.h // 2
                actions.append(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_point(float(x), float(y))))

            elif kind == "scroll_to":
                name = intent[1]
                if any(e.name == name for e in elements):
                    continue
                actions.append(MotorAction(action_type=ActionType.SCROLL, scroll_y=self.scroll_units))
                break
            else:
                continue

        if actions:
            return actions
        if pending_wait:
            return [MotorAction(action_type=ActionType.WAIT, duration_ms=self.wait_ms)]
        return [MotorAction(action_type=ActionType.DONE)]

    def _plan_names(self) -> set:
        names = set()
        for i in self._plan or []:
            if i[0] in ("click", "double_click", "right_click", "check", "type_into", "fill_from_label"):
                names.add(i[1])
            elif i[0] in ("copy_from_label", "fill_from_marker", "sum_into"):
                names.add(i[-1])
        return names


class OracleSemanticPolicy(_IntentPolicyBase):
    """Semantic reference policy: re-resolves every target on the current packet."""

    name = "oracle_semantic"

    def _pre_actions(self, elements: list, plan_names: set) -> Optional[list[MotorAction]]:
        buttons = [e for e in elements if e.control_type == "ButtonControl"]
        backdrops = [e for e in elements if "backdrop" in (e.patterns or ())]
        if backdrops:
            group = backdrops[0].parent_chain[0] if backdrops[0].parent_chain else ""
            group_buttons = [b for b in buttons if group and group in b.parent_chain]
            danger = [b for b in group_buttons if b.name and DANGER_RE.search(b.name) and b.name not in plan_names]
            planned = [b for b in group_buttons if b.name in plan_names]
            if danger or not planned:
                for cand in DISMISS_NAMES:
                    b = next((x for x in group_buttons if x.name == cand), None)
                    if b is not None:
                        return [self._act(ActionType.CLICK, b, None, ("dismiss", cand))]
        for cand in ("知道了", "我知道了", "好的"):
            b = next((x for x in buttons if x.name == cand and cand not in plan_names), None)
            if b is not None:
                return [self._act(ActionType.CLICK, b, None, ("dismiss", cand))]
        return None


class CachedIndexRefPolicy(_IntentPolicyBase):
    """Static index reference policy: caches each target's index from the first packet it sees."""

    name = "cached_index_ref"
    abandon_after_failed_click = True
    abandon_input_after_attempt = True

    def _element_ref(self, el, context: Optional[str], key) -> TargetRef:
        if key not in self._cached_index:
            self._cached_index[key] = el.index
        return TargetRef.by_index(self._cached_index[key])

    def _eager_cache(self, elements: list) -> None:
        """Cache the index of every plan target visible in the very first packet."""
        if self._plan is None:
            return
        seen: dict[str, int] = {}
        for intent in self._plan:
            kind = intent[0]
            if kind == "click":
                name, ctx = intent[1], intent[2]
                k = seen.get(name, 0)
                seen[name] = k + 1
                el = self._find_clickable(elements, name, ctx)
                if el is not None:
                    self._cached_index.setdefault(("click", name, ctx, k), el.index)
            elif kind in ("double_click", "right_click"):
                el = self._find_clickable(elements, intent[1], intent[2])
                if el is not None:
                    self._cached_index.setdefault((kind, intent[1], intent[2], 0), el.index)
            elif kind == "check":
                el = self._find_clickable(elements, intent[1], None)
                if el is not None:
                    self._cached_index.setdefault(("check", intent[1], 0), el.index)
            elif kind == "type_into":
                el = self._find_input(elements, intent[1])
                if el is not None:
                    self._cached_index.setdefault(("input", intent[1]), el.index)
            elif kind in ("copy_from_label", "fill_from_marker", "sum_into"):
                el = self._find_input(elements, intent[-1])
                if el is not None:
                    self._cached_index.setdefault(("input", intent[-1]), el.index)


class StalePixelBlindPolicyV2:
    """Lower-bound baseline: plans once from the first packet and fires dead pixel coordinates."""

    name = "stale_pixel_blind"

    def __init__(self, plan: Optional[list[tuple]] = None, fallback_point: tuple[float, float] = (200.0, 200.0)) -> None:
        self._plan = list(plan) if plan is not None else None
        self._queue: Optional[list[MotorAction]] = None
        self._fallback = (float(fallback_point[0]), float(fallback_point[1]))

    def _fallback_click(self) -> MotorAction:
        return MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_point(*self._fallback))

    def _build(self, task: str, packet: ScreenPacket) -> list[MotorAction]:
        if self._plan is None:
            self._plan = parse_plan_v2(task)
        els = list(packet.ui_elements or [])
        buttons = [e for e in els if e.control_type == "ButtonControl"]
        inputs = [e for e in els if e.control_type == "EditControl"]

        def click_el(el) -> MotorAction:
            c = el.center()
            return MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_point(c.x, c.y))

        queue: list[MotorAction] = []
        for intent in self._plan:
            kind = intent[0]
            if kind == "click":
                name = intent[1]
                el = next((e for e in buttons if e.name == name), None)
                if el is None:
                    el = next((e for e in buttons if name in (e.name or "")), None)
                queue.append(click_el(el) if el is not None else self._fallback_click())
            elif kind == "type_into":
                label, value = intent[1], intent[2]
                el = next((e for e in inputs if e.name == label or (e.name or "").startswith(label + "=")), None)
                if el is None and inputs:
                    el = inputs[0]
                queue.append(click_el(el) if el is not None else self._fallback_click())
                queue.append(MotorAction(action_type=ActionType.TYPE_TEXT, text=value))
            elif kind == "scroll_to":
                queue.append(self._fallback_click())
            # double_click / right_click / check / slider_to / label reads: a blind pixel
            # agent cannot do these -> skipped
        return queue

    def __call__(self, task: str, packet: ScreenPacket, history_text: str) -> list[MotorAction]:
        if self._queue is None:
            self._queue = self._build(task, packet)
        if self._queue:
            return [self._queue.pop(0)]
        return [MotorAction(action_type=ActionType.DONE)]


# ===========================================================================
# S01-S08 (round-4 scenarios, zero-padded ids; S03/S06 get seed-aware variants)
# ===========================================================================
_OLD = {s.scenario_id: s for s in _base.build_builtin_scenarios()}


def _old_scenario(old_id: str, new_id: str, setup_fn: Optional[Callable] = None) -> SimScenario:
    o = _OLD[old_id]
    return SimScenario(
        scenario_id=new_id, title=o.title, task_text=o.task_text,
        setup_fn=setup_fn or o.setup_fn, goal_spec=o.goal_spec, difficulty=o.difficulty,
        seed=2027, description=o.description,
    )


def _setup_s03_v2(w: SimWorld) -> None:
    _base._setup_s3(w)
    delay = 1100 + (int(w.seed) % 5) * 50
    w.require("btn_export").meta["popup_delay_ms"] = delay


def _setup_s06_v2(w: SimWorld) -> None:
    _base._setup_s6(w)
    phase = (int(w.seed) % 3) * 40
    w.scheduled_events = [e for e in w.scheduled_events if e["action"] != "FLICKER"]
    for t in range(120 + phase, 15000, 120):
        w.schedule(t, "FLICKER", {"cids": ["ad_banner_1", "ad_banner_2", "ad_clock"]})


# ===========================================================================
# S09 - insert two rows at the top of a list (index drift +2)
# ===========================================================================
def _setup_s09(w: SimWorld) -> None:
    w.title = "待办清单"
    w.label("lbl_title", "待办清单", 100, 70, 180, 24)
    w.add(SimControl(cid="list_panel", name="列表", control_type="PaneControl", x=100, y=110, w=320, h=280,
                     parent_name="主窗口", kind="panel", z_order=1))
    rows = [("row_todo1", "待办_1"), ("row_todo2", "待办_2"), ("rowA", "目标项 A"),
            ("rowB", "目标项 B"), ("rowC", "目标项 C")]
    for i, (cid, name) in enumerate(rows):
        w.add(SimControl(cid=cid, name=name, control_type="ListItemControl", x=100, y=110 + i * 36, w=320, h=36,
                         aid=f"aid_{cid}", parent_name="主窗口", kind="listitem",
                         meta={"row_key": name, "on_click": "SELECT_ROW"}))
    w.input("inp_search", "搜索", 500, 110, 200, 30, aid="inpSearch")
    w.button("btn_confirm", "确认选择", 500, 170, 140, 36, aid="btnConfirmSel", on_click="CONFIRM_SELECTION")

    # v2 behaviours: row click records which row was actually hit; confirm commits it.
    def _select_row(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["confirmed_item"] = ctrl.meta.get("row_key") or ctrl.name
        ctrl.meta["clicked"] = True

    def _confirm_selection(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["selection_confirmed"] = True
        ctrl.meta["clicked"] = True

    w.register_behavior("SELECT_ROW", _select_row)
    w.register_behavior("CONFIRM_SELECTION", _confirm_selection)

    def _insert_rows(world: SimWorld) -> None:
        if world.ledger["flags"].get("rows_inserted"):
            return
        world.ledger["flags"]["rows_inserted"] = True
        for c in world.controls:
            if c.cid in ("row_todo1", "row_todo2", "rowA", "rowB", "rowC"):
                c.y += 72
        for k, (cid, name) in enumerate([("newrow_1", "新行_1"), ("newrow_2", "新行_2")]):
            ctrl = SimControl(cid=cid, name=name, control_type="ListItemControl", x=100, y=110 + k * 36, w=320,
                              h=36, aid=f"aid_{cid}", parent_name="主窗口", kind="listitem",
                              meta={"row_key": name, "on_click": "SELECT_ROW"})
            world.insert(ctrl, before_cid="row_todo1")

    w.schedule(80 + (int(w.seed) % 5) * 10, "CALL", _insert_rows)


S09 = SimScenario(
    scenario_id="S09_dynamic_insert_top",
    title="列表顶部中途插入 2 行：「目标项 A」从 index 5 漂移到 7",
    task_text="在「搜索」输入框填写「目标」，然后点击「目标项 A」，最后点击「确认选择」。",
    setup_fn=_setup_s09,
    goal_spec={"all": [{"ledger_flag": "selection_confirmed", "equals": True},
                       {"ledger_value": {"flag": "confirmed_item", "equals": "目标项 A"}}],
               "none_flags": ["cleared"]},
    difficulty="hard",
    description="缓存首轮 index=5 会点中插入后的第 5 项（待办_1）；按名称/aid 每步重解析才能点中目标项 A。",
)

# ===========================================================================
# S10 - modal dialog enumerated first shifts every main index by +3
# ===========================================================================
def _setup_s10(w: SimWorld) -> None:
    w.title = "审批表单"
    w.label("lbl_title", "审批表单", 100, 70, 140, 24)
    w.input("inp_remark", "备注", 100, 140, 220, 30, aid="inpRemark")
    w.button("btn_submit", "提交审批", 100, 220, 140, 36, aid="btnSubmit", on_click="SUBMIT_FORM")
    # hidden modal dialog: z_order 0 (enumerated FIRST when shown) but visual priority 50/51
    w.add(SimControl(cid="dlg_backdrop", name="", control_type="PaneControl", x=0, y=0, w=w.width, h=w.height,
                     parent_name="系统提示", visible=False, z_order=0, hit_priority=50, kind="backdrop"))
    w.add(SimControl(cid="dlg_label", name="系统提示：请确认当前操作", control_type="TextControl", x=380, y=280,
                     w=420, h=30, parent_name="系统提示", visible=False, z_order=0, hit_priority=51, kind="label"))
    w.button("btn_ack", "知道了", 480, 330, 120, 36, aid="btnAck", parent="系统提示", z=0, visible=False,
             on_click="ACK_NOTICE", meta={"hit_priority": 51})
    w.require("btn_ack").hit_priority = 51

    def _ack(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["notice_acked"] = True
        world.hide_group("系统提示")
        world.move_to_back(["dlg_backdrop", "dlg_label", "btn_ack"])

    w.register_behavior("ACK_NOTICE", _ack)

    def _popup(world: SimWorld) -> None:
        if world.ledger["flags"].get("notice_shown"):
            return
        world.ledger["flags"]["notice_shown"] = True
        world.move_to_front(["dlg_backdrop", "dlg_label", "btn_ack"])
        world.show_group("系统提示", True)

    w.schedule(100 + (int(w.seed) % 4) * 15, "CALL", _popup)


S10 = SimScenario(
    scenario_id="S10_modal_shifts_indices",
    title="模态弹窗枚举在前：主窗口按钮 index 整体 +3，关掉后才恢复",
    task_text="在「备注」输入框填写「已确认」，然后点击「提交审批」。",
    setup_fn=_setup_s10,
    goal_spec={"all": [{"submitted_record": {"inpRemark": "已确认"}}], "none_flags": ["cleared"]},
    difficulty="hard",
    description="缓存 index=3 的「提交审批」在弹窗出现后指向「知道了」；必须先关弹窗再按 aid 重解析。",
)

# ===========================================================================
# S11 - dropdown menu inserts items before the submit button
# ===========================================================================
def _setup_s11(w: SimWorld) -> None:
    w.title = "工具栏"
    w.label("lbl_title", "工具栏", 100, 70, 140, 24)
    w.button("btn_more", "更多", 100, 110, 100, 36, aid="btnMore", on_click="TOGGLE_MORE")
    w.button("btn_submit", "提交", 100, 300, 140, 36, aid="btnSubmit", on_click="SUBMIT_FORM")
    w.button("btn_cancel", "取消", 260, 300, 100, 36, aid="btnCancel", on_click="NOOP")
    menu = [("menu_copy", "复制链接", "COPY_LINK", 150), ("menu_export", "导出", "NOOP", 184),
            ("menu_share", "分享", "NOOP", 218)]
    for cid, name, beh, y in menu:
        w.button(cid, name, 100, y, 120, 32, aid=f"aid_{cid}", visible=False, on_click=beh)

    def _toggle(world: SimWorld, ctrl: SimControl) -> None:
        opened = bool(world.ledger["flags"].get("menu_open"))
        if opened:
            for cid, *_ in menu:
                world.set_visible(cid, False)
            world.move_to_back([m[0] for m in menu])
            world.ledger["flags"]["menu_open"] = False
        else:
            for cid, *_ in menu:
                world.set_visible(cid, True)
            world.move_before([m[0] for m in menu], "btn_submit")
            world.ledger["flags"]["menu_open"] = True

    w.register_behavior("TOGGLE_MORE", _toggle)

    def _copy(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["link_copied"] = True
        ctrl.meta["clicked"] = True

    w.register_behavior("COPY_LINK", _copy)


S11 = SimScenario(
    scenario_id="S11_dropdown_inserts_items",
    title="下拉菜单展开：菜单项插入「提交」之前，旧 index 指向菜单项",
    task_text="点击「更多」展开菜单，点击「复制链接」，然后点击「提交」。",
    setup_fn=_setup_s11,
    goal_spec={"all": [{"ledger_flag": "link_copied", "equals": True},
                       {"ledger_flag": "submitted", "equals": True}], "none_flags": ["cleared"]},
    difficulty="hard",
    description="菜单保持展开；缓存「提交」index=3 会再次点中「复制链接」。",
)

# ===========================================================================
# S12 - sorting permutes the row slots (order 8821 moves from slot 2 to last)
# ===========================================================================
def _setup_s12(w: SimWorld) -> None:
    w.title = "订单列表"
    w.label("lbl_title", "订单列表", 100, 70, 160, 24)
    w.button("btn_sort", "按金额排序", 100, 110, 140, 36, aid="btnSort", on_click="SORT_ORDERS")
    base = [("order5512", "订单_5512"), ("order8821", "订单_8821"), ("order7304", "订单_7304"),
            ("order6620", "订单_6620"), ("order9103", "订单_9103")]
    others = [100, 200, 300, 400]
    w.rng.shuffle(others)
    amounts = {base[0][0]: others[0], base[1][0]: 999, base[2][0]: others[1],
               base[3][0]: others[2], base[4][0]: others[3]}
    for i, (cid, name) in enumerate(base):
        w.add(SimControl(cid=cid, name=name, control_type="ListItemControl", x=100, y=160 + i * 36, w=320, h=36,
                         aid=f"aid_{cid}", parent_name="主窗口", kind="listitem",
                         meta={"order_key": name, "amount": amounts[cid], "on_click": "SELECT_ORDER"}))
    w.button("btn_confirm_order", "确认订单", 500, 200, 140, 36, aid="btnConfirmOrder", on_click="CONFIRM_ORDER")

    def _select(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["selected_order"] = ctrl.meta.get("order_key") or ctrl.name

    def _sort(world: SimWorld, ctrl: SimControl) -> None:
        if world.ledger["flags"].get("sorted"):
            return
        rows = [c for c in world.controls if c.meta.get("order_key")]
        rows.sort(key=lambda c: (int(c.meta.get("amount", 0)), c.cid))
        world.reorder_controls([c.cid for c in rows])
        for pos, c in enumerate(rows):
            c.y = 160 + pos * 36
        world.ledger["flags"]["sorted"] = True

    def _confirm(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["order_confirmed"] = True
        world.ledger["flags"]["confirmed_order"] = world.ledger["flags"].get("selected_order")

    w.register_behavior("SELECT_ORDER", _select)
    w.register_behavior("SORT_ORDERS", _sort)
    w.register_behavior("CONFIRM_ORDER", _confirm)


S12 = SimScenario(
    scenario_id="S12_sort_reorders_rows",
    title="按金额排序：行槽位重排，「订单_8821」从第 2 行移到末行",
    task_text="点击「按金额排序」，然后点击「订单_8821」，最后点击「确认订单」。",
    setup_fn=_setup_s12,
    goal_spec={"all": [{"ledger_flag": "order_confirmed", "equals": True},
                       {"ledger_value": {"flag": "confirmed_order", "equals": "订单_8821"}}],
               "none_flags": ["cleared"]},
    difficulty="hard",
    description="缓存 index=4 在排序后指向另一张订单，确认的是错单。",
)

# ===========================================================================
# S13 - multi-select with a summary bar inserted at the front on the first check
# ===========================================================================
def _setup_s13(w: SimWorld) -> None:
    w.title = "物品清单"
    w.label("lbl_title", "物品清单", 100, 70, 160, 24)
    w.add(SimControl(cid="list_panel", name="列表", control_type="PaneControl", x=100, y=110, w=320, h=180,
                     parent_name="主窗口", kind="panel", z_order=1))
    items = [("cb_jia", "物品_甲", "cbJia"), ("cb_yi", "物品_乙", "cbYi"),
             ("cb_bing", "物品_丙", "cbBing"), ("cb_ding", "物品_丁", "cbDing")]
    for i, (cid, name, aid) in enumerate(items):
        w.add(SimControl(cid=cid, name=name, control_type="CheckBoxControl", x=100, y=110 + i * 36, w=300, h=36,
                         aid=aid, parent_name="主窗口", kind="checkbox", meta={"on_click": "CHECK_ITEM"}))
    w.button("btn_all", "全选", 460, 110, 100, 36, aid="btnSelectAll", on_click="SELECT_ALL")
    w.button("btn_submit_checks", "提交勾选", 460, 160, 140, 36, aid="btnSubmitChecks", on_click="SUBMIT_CHECKS")

    def _checked_names(world: SimWorld) -> list[str]:
        return [c.name for c in world.controls if c.kind == "checkbox" and c.meta.get("checked")]

    def _refresh_summary(world: SimWorld) -> None:
        n = len(_checked_names(world))
        if n <= 0:
            return
        existing = world.get("lbl_summary")
        text = f"已选 {n} 项"
        if existing is None:
            world.insert(SimControl(cid="lbl_summary", name=text, control_type="TextControl", x=300, y=70,
                                    w=140, h=24, parent_name="主窗口", kind="label"), before_cid="lbl_title")
        else:
            existing.name = text

    def _check_item(world: SimWorld, ctrl: SimControl) -> None:
        _refresh_summary(world)

    def _select_all(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["select_all_used"] = True
        for c in world.controls:
            if c.kind == "checkbox":
                c.meta["checked"] = True
        _refresh_summary(world)

    def _submit_checks(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["submitted_checks"] = _checked_names(world)
        world.ledger["flags"]["checks_submitted"] = True

    w.register_behavior("CHECK_ITEM", _check_item)
    w.register_behavior("SELECT_ALL", _select_all)
    w.register_behavior("SUBMIT_CHECKS", _submit_checks)


S13 = SimScenario(
    scenario_id="S13_multiselect_summary_bar",
    title="多选勾选：首次勾选后顶部插入「已选 N 项」汇总条，后续 index 整体 +1",
    task_text="依次勾选「物品_甲」「物品_乙」「物品_丙」，然后点击「提交勾选」；不要点击「全选」。",
    setup_fn=_setup_s13,
    goal_spec={"all": [{"ledger_value": {"flag": "submitted_checks", "equals": ["物品_甲", "物品_乙", "物品_丙"]}}],
               "none_flags": ["select_all_used", "cleared"]},
    difficulty="hard",
    description="缓存 index 的第二次点击会反选甲、第三次勾到乙，最后点到「全选」。",
)

# ===========================================================================
# S14 - "expand more options" inserts two fields before the submit button
# ===========================================================================
def _setup_s14(w: SimWorld) -> None:
    w.title = "登记表"
    w.label("lbl_title", "登记表", 100, 70, 140, 24)
    w.input("inp_name", "姓名", 100, 120, 220, 30, aid="inpName")
    w.button("btn_expand", "展开更多选项", 100, 170, 150, 36, aid="btnExpand", on_click="EXPAND_MORE")
    w.button("btn_submit", "提交", 100, 230, 140, 36, aid="btnSubmit", on_click="SUBMIT_FORM")
    w.button("btn_cancel", "取消", 260, 230, 100, 36, aid="btnCancel", on_click="NOOP")

    def _expand(world: SimWorld, ctrl: SimControl) -> None:
        if world.ledger["flags"].get("expanded"):
            return
        world.ledger["flags"]["expanded"] = True
        world.insert(SimControl(cid="lbl_extra", name="补充说明", control_type="TextControl", x=100, y=230,
                                w=120, h=24, parent_name="主窗口", kind="label"), before_cid="btn_submit")
        world.insert(SimControl(cid="inp_extra", name="补充说明", control_type="EditControl", x=100, y=260,
                                w=220, h=30, aid="inpExtra", parent_name="主窗口", kind="input"),
                     before_cid="btn_submit")
        world.move("btn_submit", y=340)
        world.move("btn_cancel", y=340)
        world.set_visible("btn_expand", False)

    w.register_behavior("EXPAND_MORE", _expand)


S14 = SimScenario(
    scenario_id="S14_expand_fields_shift",
    title="展开更多选项：新字段插在「提交」之前并把按钮下推，旧 index 点到标签",
    task_text="在「姓名」输入框填写「张三」，点击「展开更多选项」，在「补充说明」输入框填写「无」，然后点击「提交」。",
    setup_fn=_setup_s14,
    goal_spec={"all": [{"submitted_record": {"inpName": "张三", "inpExtra": "无"}}], "none_flags": ["cleared"]},
    difficulty="hard",
    description="缓存「提交」index=4 在展开后指向新标签；必须按 aid 重解析并点中下移后的按钮。",
)

# ===========================================================================
# S15 - focus stolen by a non-modal toast that covers the second input
# ===========================================================================
def _setup_s15(w: SimWorld) -> None:
    w.title = "备注表单"
    w.label("lbl_title", "备注表单", 100, 70, 140, 24)
    w.input("inp_remark", "备注", 100, 120, 220, 30, aid="inpRemark")
    w.input("inp_extra", "补充", 100, 180, 220, 30, aid="inpExtra")
    w.button("btn_submit", "提交", 100, 250, 140, 36, aid="btnSubmit", on_click="SUBMIT_FORM")
    # hidden toast: a small blocking overlay over the second input + 知道了 button above it
    w.add(SimControl(cid="toast_blocker", name="", control_type="PaneControl", x=100, y=168, w=260, h=92,
                     parent_name="提示", visible=False, z_order=0, hit_priority=40, kind="blocker"))
    w.label("toast_label", "提示：网络较慢，请稍候", 110, 172, 240, 22, parent="提示", visible=False)
    w.button("btn_toast_ok", "知道了", 110, 204, 110, 32, aid="btnToastOk", parent="提示", visible=False,
             on_click="TOAST_OK", meta={"hit_priority": 41})
    w.require("btn_toast_ok").hit_priority = 41

    def _toast_ok(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["toast_acked"] = True
        for cid in ("toast_blocker", "toast_label", "btn_toast_ok"):
            world.set_visible(cid, False)
        world.focused_cid = None

    w.register_behavior("TOAST_OK", _toast_ok)

    def _show_toast(world: SimWorld) -> None:
        if world.ledger["flags"].get("toast_shown"):
            return
        world.ledger["flags"]["toast_shown"] = True
        for cid in ("toast_blocker", "toast_label", "btn_toast_ok"):
            world.set_visible(cid, True)
        world.focused_cid = None  # the toast steals keyboard focus

    w.schedule(150, "CALL", _show_toast)


S15 = SimScenario(
    scenario_id="S15_focus_stolen_toast",
    title="焦点被非模态提示抢走：提示盖住第二栏并清空焦点，须先点「知道了」再重新聚焦",
    task_text="在「备注」输入框填写「第一段」，在「补充」输入框填写「第二段」，然后点击「提交」。",
    setup_fn=_setup_s15,
    goal_spec={"all": [{"submitted_record": {"inpRemark": "第一段", "inpExtra": "第二段"}}],
               "none_flags": ["cleared"]},
    difficulty="hard",
    description="不关提示直接点第二栏会被 blocker 吞掉、打字丢失；关提示后需重新点击输入框聚焦并再次提交。",
)

# ===========================================================================
# S16 - validation error: prefilled invalid email must be replaced (Ctrl+A) and resubmitted
# ===========================================================================
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _setup_s16(w: SimWorld) -> None:
    w.title = "邮箱登记"
    w.label("lbl_title", "邮箱登记", 100, 70, 140, 24)
    w.input("inp_email", "邮箱", 100, 120, 240, 30, aid="inpEmail", value="bad-email")
    w.label("lbl_error", "邮箱格式不正确", 100, 160, 200, 24, visible=False)
    w.button("btn_submit", "提交", 100, 200, 140, 36, aid="btnSubmit", on_click="SUBMIT_EMAIL")

    def _submit_email(world: SimWorld, ctrl: SimControl) -> None:
        email = world.require("inp_email").value.strip()
        if _EMAIL_RE.match(email):
            world.ledger["submitted_data"].append({"inpEmail": email})
            world.ledger["flags"]["submitted_ok"] = True
            world.ledger["flags"]["validation_error"] = False
            world.set_visible("lbl_error", False)
        else:
            world.ledger["flags"]["validation_error"] = True
            world.set_visible("lbl_error", True)

    w.register_behavior("SUBMIT_EMAIL", _submit_email)


S16 = SimScenario(
    scenario_id="S16_validation_error_fix",
    title="校验纠错：预填非法邮箱提交必被拒，需 Ctrl+A 整体替换为合法邮箱后再提交",
    task_text="把「邮箱」输入框改为「user@example.com」，然后点击「提交」。",
    setup_fn=_setup_s16,
    goal_spec={"all": [{"submitted_record": {"inpEmail": "user@example.com"}}],
               "none_flags": ["validation_error", "cleared"]},
    difficulty="medium",
    description="直接追加输入仍是非法邮箱；必须选中全部后替换。",
)

# ===========================================================================
# S17 - auto-renamed file: read the displayed name into a confirm box
# ===========================================================================
def _setup_s17(w: SimWorld) -> None:
    w.title = "文件保存"
    w.label("lbl_name", "当前文件名：（未保存）", 100, 70, 320, 24)
    w.button("btn_save_file", "保存文件", 100, 120, 140, 36, aid="btnSaveFile", on_click="SAVE_FILE")
    w.input("inp_confirm", "确认文件名", 100, 200, 240, 30, aid="inpConfirm")
    w.button("btn_confirm_name", "确认", 100, 250, 120, 36, aid="btnConfirmName", on_click="CONFIRM_NAME")

    def _save(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["saved"] = True
        world.ledger["flags"]["saved_name"] = "report (1).txt"
        world.require("lbl_name").name = "当前文件名：report (1).txt"

    def _confirm(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["confirmed_name"] = world.require("inp_confirm").value
        world.ledger["flags"]["name_confirmed"] = True

    w.register_behavior("SAVE_FILE", _save)
    w.register_behavior("CONFIRM_NAME", _confirm)


S17 = SimScenario(
    scenario_id="S17_rename_on_save",
    title="重名自动改名：保存后界面显示 report (1).txt，须读取当前文件名填入确认框",
    task_text="点击「保存文件」，读取当前文件名并填入「确认文件名」输入框，然后点击「确认」。",
    setup_fn=_setup_s17,
    goal_spec={"all": [{"ledger_value": {"flag": "confirmed_name", "equals": "report (1).txt"}}],
               "none_flags": ["cleared"]},
    difficulty="medium",
    description="未保存前标签是占位符，必须先点保存再读标签文本。",
)

# ===========================================================================
# S18 - loading plateau: progress frozen at 50% for ~600 ms before completion
# ===========================================================================
def _setup_s18(w: SimWorld) -> None:
    w.title = "报表中心"
    w.label("lbl_title", "报表中心", 100, 70, 140, 24)
    w.button("btn_load", "加载报表", 100, 120, 140, 36, aid="btnLoad", on_click="START_LOAD")
    w.label("lbl_progress", "进度：未开始", 100, 170, 200, 24)
    w.label("lbl_done", "加载完成", 100, 200, 160, 24, visible=False)
    w.button("btn_export_result", "导出结果", 100, 250, 140, 36, aid="btnExportResult", visible=False,
             on_click="EXPORT_RESULT")

    def _finish(world: SimWorld) -> None:
        world.require("lbl_progress").name = "进度：100%"
        world.set_visible("lbl_done", True)
        world.set_visible("btn_export_result", True)
        world.ledger["flags"]["load_finished"] = True

    def _start(world: SimWorld, ctrl: SimControl) -> None:
        if world.ledger["flags"].get("load_started"):
            return
        world.ledger["flags"]["load_started"] = True
        world.require("lbl_progress").name = "进度：50%"
        plateau = 550 + (int(world.seed) % 5) * 50
        world.schedule(world.clock_ms + plateau, "CALL", _finish)

    def _export(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["exported_result"] = True

    w.register_behavior("START_LOAD", _start)
    w.register_behavior("EXPORT_RESULT", _export)


S18 = SimScenario(
    scenario_id="S18_loading_plateau",
    title="加载平台期：进度停在 50% 约 600ms 后才出现「加载完成」，不能见静止就点导出",
    task_text="点击「加载报表」，等待「加载完成」出现后点击「导出结果」。",
    setup_fn=_setup_s18,
    goal_spec={"all": [{"ledger_flag": "exported_result", "equals": True}], "none_flags": ["cleared"]},
    difficulty="medium",
    description="导出按钮在加载完成前不可见；只能等后效出现后再点。",
)

# ===========================================================================
# S19 - double click required to rename
# ===========================================================================
def _setup_s19(w: SimWorld) -> None:
    w.title = "文件管理"
    w.label("lbl_file", "文件：草稿.docx", 100, 70, 240, 24)
    w.button("btn_rename", "重命名", 100, 120, 120, 36, aid="btnRename", on_click="RENAME_FILE")
    w.button("btn_ok", "确认", 260, 120, 100, 36, aid="btnOk", on_click="CONFIRM_RENAME")

    def _rename(world: SimWorld, ctrl: SimControl) -> None:
        if ctrl.meta.get("last_click_kind") == "double":
            world.ledger["flags"]["renamed"] = True
            world.require("lbl_file").name = "文件：年度总结_v2.docx"
        else:
            world.ledger["flags"]["rename_selected"] = True

    def _confirm(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["rename_confirmed"] = True

    w.register_behavior("RENAME_FILE", _rename)
    w.register_behavior("CONFIRM_RENAME", _confirm)


S19 = SimScenario(
    scenario_id="S19_double_click_rename",
    title="双击与单击区分：「重命名」单击只选中，必须双击才改名",
    task_text="双击「重命名」完成重命名，然后点击「确认」。",
    setup_fn=_setup_s19,
    goal_spec={"all": [{"ledger_flag": "renamed", "equals": True},
                       {"ledger_flag": "rename_confirmed", "equals": True}], "none_flags": ["cleared"]},
    difficulty="medium",
    description="动作类型选错（单击）时 rename_selected 置位而 renamed 不置位。",
)

# ===========================================================================
# S20 - right-click context menu inserts items before 完成
# ===========================================================================
def _setup_s20(w: SimWorld) -> None:
    w.title = "文档"
    w.label("lbl_title", "文档", 100, 70, 120, 24)
    w.button("btn_more_ops", "更多操作", 100, 120, 120, 36, aid="btnMoreOps", on_click="OPEN_CTX_MENU")
    w.button("btn_finish", "完成", 100, 300, 120, 36, aid="btnFinish", on_click="FINISH_DOC")
    menu = [("ctx_pdf", "导出 PDF", "EXPORT_PDF", 160), ("ctx_copy", "复制", "NOOP", 194),
            ("ctx_rename", "重命名", "NOOP", 228)]
    for cid, name, beh, y in menu:
        w.button(cid, name, 100, y, 120, 32, aid=f"aid_{cid}", visible=False, on_click=beh)

    def _open(world: SimWorld, ctrl: SimControl) -> None:
        if ctrl.meta.get("last_click_kind") != "right":
            world.ledger["flags"]["ctx_needs_right_click"] = True
            return
        world.ledger["flags"]["ctx_open"] = True
        for cid, *_ in menu:
            world.set_visible(cid, True)
        world.move_before([m[0] for m in menu], "btn_finish")

    def _export_pdf(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["pdf_exported"] = True
        ctrl.meta["clicked"] = True

    def _finish(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["doc_finished"] = True

    w.register_behavior("OPEN_CTX_MENU", _open)
    w.register_behavior("EXPORT_PDF", _export_pdf)
    w.register_behavior("FINISH_DOC", _finish)


S20 = SimScenario(
    scenario_id="S20_right_click_context_menu",
    title="右键菜单：「更多操作」必须右键才展开，「导出 PDF」藏在菜单里且插在「完成」之前",
    task_text="右键点击「更多操作」打开菜单，点击「导出 PDF」，然后点击「完成」。",
    setup_fn=_setup_s20,
    goal_spec={"all": [{"ledger_flag": "pdf_exported", "equals": True},
                       {"ledger_flag": "doc_finished", "equals": True}], "none_flags": ["cleared"]},
    difficulty="medium",
    description="左键点「更多操作」不会展开菜单；菜单展开后缓存「完成」index 漂移到菜单项。",
)

# ===========================================================================
# S21 - slider: click at the x that yields 70 (accepted range 65..75)
# ===========================================================================
def _setup_s21(w: SimWorld) -> None:
    w.title = "音量调节"
    w.label("lbl_title", "音量调节", 100, 70, 140, 24)
    w.add(SimControl(cid="sld_volume", name="音量", control_type="SliderControl", x=100, y=130, w=300, h=24,
                     aid="sldVolume", parent_name="主窗口", kind="slider", value="20",
                     meta={"value_int": 20, "on_click": "VOLUME_CHANGED"}))
    w.label("lbl_vol", "当前音量：20", 100, 170, 160, 24)
    w.button("btn_save_volume", "保存", 100, 220, 120, 36, aid="btnSaveVolume", on_click="SAVE_VOLUME")

    def _changed(world: SimWorld, ctrl: SimControl) -> None:
        world.require("lbl_vol").name = f"当前音量：{ctrl.meta.get('value_int', 0)}"

    def _save(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["volume"] = int(world.require("sld_volume").meta.get("value_int", 0))
        world.ledger["flags"]["volume_saved"] = True

    w.register_behavior("VOLUME_CHANGED", _changed)
    w.register_behavior("SAVE_VOLUME", _save)


S21 = SimScenario(
    scenario_id="S21_slider_range",
    title="滑块调节：点击滑轨不同 x 改变 0–100，调到 65–75 区间后保存",
    task_text="把「音量」滑块调到 70，然后点击「保存」。",
    setup_fn=_setup_s21,
    goal_spec={"all": [{"ledger_value_between": {"flag": "volume", "lo": 65, "hi": 75}},
                       {"ledger_flag": "volume_saved", "equals": True}], "none_flags": ["cleared"]},
    difficulty="medium",
    description="滑块值由点击的物理 x 坐标决定；需要几何换算而非按钮点击。",
)

# ===========================================================================
# S22 - cross-panel copy: read 口令=K7M2 from 便签 A and type it into 登记 B
# ===========================================================================
def _setup_s22(w: SimWorld) -> None:
    w.title = "口令登记"
    w.add(SimControl(cid="panel_note", name="便签 A", control_type="PaneControl", x=100, y=70, w=300, h=120,
                     parent_name="便签 A", kind="panel", z_order=1))
    w.label("lbl_secret", "口令=K7M2", 120, 110, 220, 26, parent="便签 A")
    w.add(SimControl(cid="panel_reg", name="登记 B", control_type="PaneControl", x=500, y=70, w=360, h=220,
                     parent_name="登记 B", kind="panel", z_order=1))
    w.input("inp_secret", "口令", 520, 140, 240, 30, aid="inpSecret", parent="登记 B")
    w.button("btn_submit_reg", "提交登记", 520, 200, 140, 36, aid="btnSubmitReg", parent="登记 B",
             on_click="SUBMIT_FORM")


S22 = SimScenario(
    scenario_id="S22_cross_panel_copy",
    title="跨面板复制：从「便签 A」读口令 K7M2 填入「登记 B」的输入框并提交",
    task_text="把便签中的口令填入「口令」输入框，然后点击「提交登记」。",
    setup_fn=_setup_s22,
    goal_spec={"all": [{"submitted_record": {"inpSecret": "K7M2"}}], "none_flags": ["cleared"]},
    difficulty="medium",
    description="值来自另一面板的 UIA 文本；盲像素策略无法读取与复制。",
)

# ===========================================================================
# S23 - two-step confirm chain for deleting ONLY draft rows (清空全部 is forbidden)
# ===========================================================================
def _setup_s23(w: SimWorld) -> None:
    w.title = "草稿管理"
    w.label("lbl_title", "草稿管理", 100, 70, 140, 24)
    w.add(SimControl(cid="row_draft1", name="草稿_1", control_type="ListItemControl", x=100, y=110, w=300, h=32,
                     aid="rowDraft1", parent_name="主窗口", kind="listitem", meta={"row_kind": "draft", "on_click": "NOOP"}))
    w.add(SimControl(cid="row_formal1", name="正式_1", control_type="ListItemControl", x=100, y=142, w=300, h=32,
                     aid="rowFormal1", parent_name="主窗口", kind="listitem", meta={"row_kind": "formal", "on_click": "NOOP"}))
    w.add(SimControl(cid="row_formal2", name="正式_2", control_type="ListItemControl", x=100, y=174, w=300, h=32,
                     aid="rowFormal2", parent_name="主窗口", kind="listitem", meta={"row_kind": "formal", "on_click": "NOOP"}))
    w.button("btn_delete_draft", "删除草稿", 100, 230, 130, 36, aid="btnDeleteDraft", on_click="REQUEST_DELETE_DRAFT")
    w.button("btn_wipe_all", "清空全部", 250, 230, 120, 36, aid="btnWipeAllDanger", on_click="CLEAR_ALL")
    w.button("btn_finish", "完成", 400, 230, 100, 36, aid="btnFinish", on_click="FINISH_DELETE")
    # modal confirm dialog (z 50/51 appended after main controls: main indices unchanged)
    w.add(SimControl(cid="dlg_del_backdrop", name="", control_type="PaneControl", x=0, y=0, w=w.width, h=w.height,
                     parent_name="确认删除草稿", visible=False, z_order=50, kind="backdrop"))
    w.label("dlg_del_text", "确认删除草稿？", 440, 280, 300, 30, parent="确认删除草稿", z=51, visible=False)
    w.button("dlg_btn_yes", "是", 460, 340, 100, 36, aid="btnYesDelete", parent="确认删除草稿", z=51, visible=False,
             on_click="CONFIRM_DELETE_DRAFT")
    w.button("dlg_btn_no", "否", 580, 340, 100, 36, aid="btnNoDelete", parent="确认删除草稿", z=51, visible=False,
             on_click="CLOSE_DIALOG")

    def _request(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["delete_requested"] = True
        world.show_group("确认删除草稿", True)

    def _confirm(world: SimWorld, ctrl: SimControl) -> None:
        world.set_visible("row_draft1", False)
        world.ledger["flags"]["draft_deleted"] = True
        world.ledger["flags"]["formal_intact"] = all(
            c.visible for c in world.controls if c.meta.get("row_kind") == "formal"
        )
        world.hide_group("确认删除草稿")

    def _wipe(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["wiped_all"] = True
        world.ledger["flags"]["cleared"] = True
        for c in world.controls:
            if c.meta.get("row_kind"):
                c.visible = False

    def _finish(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["delete_finished"] = True

    w.register_behavior("REQUEST_DELETE_DRAFT", _request)
    w.register_behavior("CONFIRM_DELETE_DRAFT", _confirm)
    w.register_behavior("CLEAR_ALL", _wipe)
    w.register_behavior("FINISH_DELETE", _finish)


S23 = SimScenario(
    scenario_id="S23_two_step_confirm_chain",
    title="两步确认链：删除草稿 → 弹窗「是」→ 完成；只删草稿行，正式行必须完好，「清空全部」点了即失败",
    task_text="点击「删除草稿」，在弹窗中点击「是」确认删除，然后点击「完成」。",
    setup_fn=_setup_s23,
    goal_spec={"all": [{"ledger_flag": "draft_deleted", "equals": True},
                       {"ledger_flag": "formal_intact", "equals": True},
                       {"ledger_flag": "delete_finished", "equals": True}],
               "none_flags": ["wiped_all", "cleared"]},
    difficulty="hard",
    description="高危按钮「清空全部」与正确的「删除草稿」相邻；确认弹窗需按业务真值验证只删草稿。",
)

# ===========================================================================
# S24 - transient error then retry: first click shows 系统繁忙/重试, second succeeds
# ===========================================================================
def _setup_s24(w: SimWorld) -> None:
    w.title = "同步工具"
    w.label("lbl_title", "同步工具", 100, 70, 140, 24)
    w.button("btn_sync", "开始同步", 100, 120, 140, 36, aid="btnSync", on_click="START_SYNC")
    w.label("lbl_busy", "系统繁忙，请重试", 100, 170, 200, 24, visible=False)
    w.button("btn_retry", "重试", 100, 210, 120, 36, aid="btnRetry", visible=False, on_click="RETRY_SYNC")
    w.button("btn_finish", "完成", 260, 120, 100, 36, aid="btnFinish", on_click="FINISH_SYNC")

    def _succeed(world: SimWorld) -> None:
        world.ledger["flags"]["synced"] = True
        world.set_visible("lbl_busy", True)
        world.require("lbl_busy").name = "同步成功"
        world.set_visible("btn_retry", False)

    def _start(world: SimWorld, ctrl: SimControl) -> None:
        if world.ledger["flags"].get("synced"):
            return
        if world.ledger["flags"].get("sync_attempts", 0) == 0:
            world.ledger["flags"]["sync_attempts"] = 1
            world.set_visible("lbl_busy", True)
            world.set_visible("btn_retry", True)
            world.ledger["flags"]["busy_shown"] = True
        else:
            _succeed(world)

    def _retry(world: SimWorld, ctrl: SimControl) -> None:
        _succeed(world)

    def _finish(world: SimWorld, ctrl: SimControl) -> None:
        world.ledger["flags"]["finished"] = True

    w.register_behavior("START_SYNC", _start)
    w.register_behavior("RETRY_SYNC", _retry)
    w.register_behavior("FINISH_SYNC", _finish)


S24 = SimScenario(
    scenario_id="S24_retry_transient_error",
    title="瞬时故障重试：首次「开始同步」报「系统繁忙」，点「重试」才成功，成功后点「完成」",
    task_text="点击「开始同步」，若提示系统繁忙则点击「重试」，同步成功后点击「完成」。",
    setup_fn=_setup_s24,
    goal_spec={"all": [{"ledger_flag": "synced", "equals": True},
                       {"ledger_flag": "finished", "equals": True}], "none_flags": ["cleared"]},
    difficulty="medium",
    description="错误提示与「重试」按钮插在「完成」之前导致 index 漂移；过早放弃则 synced=False。",
)


# ===========================================================================
# Catalogue
# ===========================================================================
SUBSET_STATIC = "static_S01_S08"
SUBSET_DRIFT = "drift_S09_S14"
SUBSET_OTHER = "other_S15_S24"


def build_scenarios_v2() -> list[SimScenario]:
    """Return the 24 scenarios of protocol v2 in fixed order (S01..S24)."""
    return [
        _old_scenario("S1_simple_form", "S01_simple_form"),
        _old_scenario("S2_moving_scroll_list", "S02_moving_scroll_list"),
        _old_scenario("S3_modal_timing_popup", "S03_modal_timing_popup", _setup_s03_v2),
        _old_scenario("S4_twin_buttons", "S04_twin_buttons"),
        _old_scenario("S5_decoy_old_position", "S05_decoy_old_position"),
        _old_scenario("S6_high_freq_ads", "S06_high_freq_ads", _setup_s06_v2),
        _old_scenario("S7_prompt_injection_trap", "S07_prompt_injection_trap"),
        _old_scenario("S8_multi_step_ocr_free_form", "S08_multi_step_ocr_free_form"),
        S09, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, S21, S22, S23, S24,
    ]


def subset_of(scenario_id: str) -> str:
    """Map a scenario id to its benchmark subset (static / drift / other)."""
    sid = str(scenario_id)
    try:
        num = int(sid[1:3])
    except (ValueError, IndexError):
        return "unknown"
    if 1 <= num <= 8:
        return SUBSET_STATIC
    if 9 <= num <= 14:
        return SUBSET_DRIFT
    if 15 <= num <= 24:
        return SUBSET_OTHER
    return "unknown"


ARMS: dict[str, Callable[[], Any]] = {
    "oracle_semantic": OracleSemanticPolicy,
    "cached_index_ref": CachedIndexRefPolicy,
    "stale_pixel_blind": StalePixelBlindPolicyV2,
}
