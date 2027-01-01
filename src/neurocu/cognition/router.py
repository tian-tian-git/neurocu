"""``DualBrainRouter`` - three-way routing between reflex, text-UIA brain and VLM brain.

Route order (first match wins):

1. ``skill_chunk``      - injected ``skill_matcher(task, packet)`` returns actions.
2. ``local_reflex``     - the task names an explicit target ("点击保存", "点取消",
                          "点击「保存」按钮", "Click Save") that resolves on the
                          UIA table with confidence >= 0.85.  Zero model tokens;
                          the emitted action references the element by ``index``
                          so the :class:`FireTimeBinder` rebinds it at fire time.
3. ``text_uia_brain``   - the packet exposes enough named interactive controls
                          (>= 3): a plain text LLM reads the compact UIA table;
                          no image is sent, ``should_call_vlm`` is False.
4. ``vlm_foveal_brain`` - UIA is blind (empty table, only panes/windows, unnamed
                          or custom-drawn canvas): wake the VLM with a foveal
                          packet, ``should_call_vlm`` is True.

``self.stats`` accumulates per-brain counts and
``estimated_vlm_calls_avoided`` (incremented for every non-VLM decision).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from neurocu.contracts import ActionType, MotorAction, ScreenPacket, TargetRef, UIElement

from .resolver import resolve_target_in_elements

#: Control types (suffix "Control" stripped, case-folded) that count as interactive.
INTERACTIVE_CONTROL_TYPES: frozenset[str] = frozenset({
    "button", "edit", "combobox", "checkbox", "menuitem", "tabitem", "listitem",
    "hyperlink", "radiobutton", "splitbutton", "treeitem", "slider", "spinner",
})
#: Layout containers that do not count as "content" when measuring UIA coverage.
CONTAINER_CONTROL_TYPES: frozenset[str] = frozenset({
    "pane", "window", "custom", "group", "document", "titlebar", "scrollbar", "thumb",
})

MIN_NAMED_INTERACTIVE = 3
LOCAL_REFLEX_MIN_CONFIDENCE = 0.85
_SEMANTIC_GUARD_RE = re.compile(r"(不要|请勿|别点击|别点|别按|禁止|切勿|如果|否则|失败就|万一|除非|若失败)")
_LOCAL_REFLEX_DANGER_SUFFIX_WORDS = ("删除", "清空", "格式化", "支付", "转账", "付款")
TEXT_BRAIN_BASE_TOKENS = 200
VLM_IMAGE_TOKENS = 1200
MAX_TABLE_ROWS = 40

_BRAINS: tuple[str, ...] = ("skill_chunk", "local_reflex", "text_uia_brain", "vlm_foveal_brain")

# ---- target-word extraction --------------------------------------------------
_QUOTED_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"『([^』]+)』"),
    re.compile(r"“([^”]+)”"),
    re.compile(r'"([^"]+)"'),
    re.compile(r"`([^`]+)`"),
    re.compile(r"‘([^’]+)’"),
)
_VERB_ZH = r"(?:点击|点一下|单击|双击|点开|打开|按下|(?<![特重节盘优缺焦])点)"
_VERB_EN = r"(?:click|press|tap|open|hit)"
_TARGET_ZH_RE = re.compile(_VERB_ZH + r"\s*([^\s，。,.!?;；:：、]+)")
_TARGET_EN_RE = re.compile(
    _VERB_EN + r"\s+(?:the\s+|on\s+the\s+|a\s+|an\s+)?[\"'`]?([A-Za-z0-9_.\-]+)", re.IGNORECASE
)
_STRIP_CHARS = "『』“”\"'`「」‘’[]()（）"
_TRAILING_PARTICLES = "吧呢啊呀哦哈"
_SUFFIXES = (
    "按钮", "按键", "图标", "链接", "选项", "菜单", "标签", "页签", "键",
    "button", "btn", "tab", "link", "icon", "menu",
)


def _base_control_type(control_type: str) -> str:
    ct = str(control_type or "").strip().lower()
    if ct.endswith("control"):
        ct = ct[: -len("control")]
    return ct


def format_candidate_table(elements: list[UIElement], max_rows: int = MAX_TABLE_ROWS) -> str:
    """Compact UIA table handed to the text brain (never contains historical coordinates).

    Offscreen elements and pure layout containers (Pane/Window/Group/...) are
    skipped: they carry no targetable identity and would only burn tokens.
    """
    rows: list[str] = []
    for el in elements:
        if el is None or el.is_offscreen:
            continue
        if _base_control_type(el.control_type) in CONTAINER_CONTROL_TYPES:
            continue
        x1, y1, x2, y2 = el.bbox.to_list()
        name = str(el.name or "").replace("\n", " ").replace("\r", " ").strip()
        rows.append(f'#{el.index} [{el.control_type}] "{name}" bbox=[{x1},{y1},{x2},{y2}] enabled={bool(el.is_enabled)}')
        if len(rows) >= max_rows:
            break
    return "\n".join(rows)


def count_named_interactive(elements: list[UIElement]) -> int:
    """Number of visible, named elements whose control type is interactive."""
    n = 0
    for el in elements:
        if el is None or el.is_offscreen:
            continue
        if not str(el.name or "").strip():
            continue
        if _base_control_type(el.control_type) in INTERACTIVE_CONTROL_TYPES:
            n += 1
    return n


def non_container_ratio(elements: list[UIElement]) -> float:
    """Share of elements that are not Pane/Window-style containers (0..1)."""
    total = 0
    content = 0
    for el in elements:
        if el is None:
            continue
        total += 1
        if _base_control_type(el.control_type) not in CONTAINER_CONTROL_TYPES:
            content += 1
    return (content / total) if total else 0.0


def _clean_target_word(raw: str) -> str:
    w = str(raw or "").strip().strip(_STRIP_CHARS).strip()
    w = w.rstrip(_TRAILING_PARTICLES).strip()
    if w.endswith("一下") and len(w) > 2:
        w = w[:-2].strip()
    return w


def _strip_suffixes(word: str) -> list[str]:
    out = [word]
    cur = word
    for suf in _SUFFIXES:
        if cur.lower().endswith(suf.lower()) and len(cur) > len(suf):
            cand = _clean_target_word(cur[: -len(suf)])
            if cand and cand not in out:
                out.append(cand)
    return out


def extract_target_words(task: str) -> list[str]:
    """Extract explicit target words from a click-style task (quoted or verb+object).

    Returns an empty list when the task has no explicit target word - the router
    then leaves the decision to the text/VLM brain instead of guessing.
    """
    if not isinstance(task, str) or not task.strip():
        return []
    words: list[str] = []

    def add(w: str) -> None:
        w = _clean_target_word(w)
        if w and 0 < len(w) <= 40:
            for variant in _strip_suffixes(w):
                if variant and variant not in words:
                    words.append(variant)

    for rx in _QUOTED_RES:
        for m in rx.finditer(task):
            add(m.group(1))
    for m in _TARGET_ZH_RE.finditer(task):
        add(m.group(1))
    for m in _TARGET_EN_RE.finditer(task):
        add(m.group(1))
    return words


@dataclass
class RouteDecision:
    """Which brain should handle this step (fields per the brief)."""

    brain: str
    reason: str
    estimated_tokens: int = 0
    should_call_vlm: bool = False
    local_actions: list[MotorAction] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "brain": self.brain,
            "reason": self.reason,
            "estimated_tokens": int(self.estimated_tokens),
            "should_call_vlm": bool(self.should_call_vlm),
            "local_actions": [a.to_dict() for a in self.local_actions],
        }


class DualBrainRouter:
    """Route each step to skill chunk / local reflex / text-UIA brain / VLM brain."""

    def __init__(self, skill_matcher: Callable[[str, ScreenPacket], Optional[list[MotorAction]]] | None = None) -> None:
        self.skill_matcher = skill_matcher
        self.stats: dict[str, int] = {b: 0 for b in _BRAINS}
        self.stats["total_decisions"] = 0
        self.stats["estimated_vlm_calls_avoided"] = 0
        self.stats["skill_matcher_errors"] = 0

    # ------------------------------------------------------------------ helpers
    def _record(self, brain: str, should_call_vlm: bool) -> None:
        self.stats[brain] = self.stats.get(brain, 0) + 1
        self.stats["total_decisions"] += 1
        if not should_call_vlm:
            self.stats["estimated_vlm_calls_avoided"] += 1

    def reset_stats(self) -> None:
        for k in list(self.stats):
            self.stats[k] = 0

    # ------------------------------------------------------------------ public API
    def route(self, task: str, packet: ScreenPacket, history_items: list | None = None) -> RouteDecision:
        """Decide which brain handles this step.  ``history_items`` is accepted for
        interface stability; routing never reads historical coordinates."""
        elements: list[UIElement] = list(getattr(packet, "ui_elements", None) or [])
        screen_w = int(getattr(packet, "width", 0) or 0)
        screen_h = int(getattr(packet, "height", 0) or 0)
        task_text = task if isinstance(task, str) else ""

        # 1) skill chunk ------------------------------------------------------
        if self.skill_matcher is not None:
            try:
                skills = self.skill_matcher(task_text, packet)
            except Exception:  # noqa: BLE001 - a broken matcher must not break routing
                skills = None
                self.stats["skill_matcher_errors"] += 1
            if skills:
                actions = [a for a in skills if isinstance(a, MotorAction)]
                if actions:
                    self._record("skill_chunk", False)
                    return RouteDecision(
                        brain="skill_chunk", reason="skill_matcher_hit", estimated_tokens=0,
                        should_call_vlm=False, local_actions=actions,
                    )

        # 2) local reflex (zero-model fast path) -------------------------------
        # C02 修复：含否定/条件从句的任务不走零 token 本地反射（交 text/VLM 慢规划）
        words = [] if _SEMANTIC_GUARD_RE.search(task_text) else extract_target_words(task_text)
        for word in words:
            res = resolve_target_in_elements(TargetRef.by_text(word), elements, screen_w, screen_h)
            if res.found and not res.ambiguous and res.confidence >= LOCAL_REFLEX_MIN_CONFIDENCE and res.element is not None:
                # C03 修复：非精确匹配的前缀/子串若带有「删除/支付/清空」等危险后缀，拒绝 local_reflex
                el_name = str(getattr(res.element, "name", "") or "")
                wl = word.strip().lower()
                pos = el_name.lower().find(wl) if wl else -1
                suffix = el_name[pos + len(word.strip()):] if pos >= 0 else el_name
                if any(dw in suffix for dw in _LOCAL_REFLEX_DANGER_SUFFIX_WORDS):
                    continue
                action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(res.element.index))
                self._record("local_reflex", False)
                return RouteDecision(
                    brain="local_reflex", reason=f"local_reflex_text_match:{word}", estimated_tokens=0,
                    should_call_vlm=False, local_actions=[action],
                )

        # 3) UIA coverage -> text brain ----------------------------------------
        named = count_named_interactive(elements)
        ratio = non_container_ratio(elements)
        if named >= MIN_NAMED_INTERACTIVE:
            table = format_candidate_table(elements)
            tokens = len(table) // 2 + TEXT_BRAIN_BASE_TOKENS
            self._record("text_uia_brain", False)
            return RouteDecision(
                brain="text_uia_brain",
                reason=f"uia_table_ready:named_interactive={named},non_container_ratio={ratio:.2f}",
                estimated_tokens=int(tokens), should_call_vlm=False, local_actions=[],
            )

        # 4) UIA blind -> VLM foveal brain -------------------------------------
        tokens = VLM_IMAGE_TOKENS + len(task_text) // 2
        self._record("vlm_foveal_brain", True)
        return RouteDecision(
            brain="vlm_foveal_brain",
            reason=f"uia_insufficient:named_interactive={named},non_container_ratio={ratio:.2f}",
            estimated_tokens=int(tokens), should_call_vlm=True, local_actions=[],
        )
