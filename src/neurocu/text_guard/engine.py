"""TextEditGuard：执行前的文本编辑安全守护引擎 + 纯内存模拟器。

设计原则：
- 先读真实状态（TextBoxState 快照），再生成「最小且安全」的原子步骤计划；
- 默认不走全局剪贴板（不生成 ctrl+a / ctrl+v / ctrl+c 之类污染剪贴板或
  可能全选覆盖的动作；全文替换用显式 set_selection(0, len) 表达）；
- 每份计划在返回前都用 simulate() 在内存里预演一遍，模拟结果必须与期望
  完全一致、且 expected_final_contains 声明的关键原句全部保留，否则拦截。
"""

from __future__ import annotations

import re
from typing import Optional, Union

from .models import AtomicStep, EditIntent, TextBoxState

_NEWLINE_RE = re.compile(r"\r\n|\r|\n")

# 日志打码占位符（固定长度，不泄露密码真实长度）
_MASK = "******"

_WARN_CHAT_SPACE = "聊天框 Enter 会发送，已自动将换行替换为空格，防止提前发出半截消息"
_WARN_CHAT_SHIFT = "聊天框 Enter 会发送，已按显式允许改用 Shift+Enter 换行（hotkey，非裸 Enter）"
_WARN_SELECTION_INSERT = "当前存在选区，插入将替换选中文字"


class GuardError(Exception):
    """模拟器遇到不安全/非法操作时抛出（守护层捕获后拦截计划）。"""


def _as_dict(step: Union[AtomicStep, dict]) -> dict:
    if isinstance(step, AtomicStep):
        return step.to_dict()
    if isinstance(step, dict):
        return step
    raise GuardError(f"非法步骤类型：{type(step).__name__}")


def _insert_text(state_value: str, a: int, b: int, text: str,
                 max_length: Optional[int]) -> tuple:
    """在 [a, b) 选区处输入 text，模拟真实控件在 max_length 处的截断行为。

    返回 (新值, 新光标位置)。截断行为使「超长计划」在预演中必然与期望不符，
    构成第二道防线（第一道是 plan 里的 max_length 预估拦截）。
    """
    if max_length is not None:
        kept = len(state_value) - (b - a)
        room = max(0, max_length - kept)
        text = text[:room]
    new_value = state_value[:a] + text + state_value[b:]
    return new_value, a + len(text)


def simulate(state: TextBoxState, steps: list) -> TextBoxState:
    """纯内存预演：不触碰真实鼠标键盘/剪贴板，返回模拟后的新状态副本。

    安全约束（违反即抛 GuardError，绝不静默放行）：
    - 只读/禁用控件拒绝一切修改类操作；
    - enter_submits=True 的聊天框：type_text 含 \\n/\\r 或裸 press_key("enter")
      都会触发发送，一律拒绝；换行只能走 hotkey("shift+enter")。
    """
    if not isinstance(state, TextBoxState):
        raise GuardError("simulate 需要 TextBoxState")
    value = state.current_value
    a, b = state.selection_start, state.selection_end

    for raw in steps:
        step = _as_dict(raw)
        op = step.get("op")
        val = step.get("value")

        if op == "focus":
            continue

        if op == "set_selection":
            if not isinstance(val, dict):
                raise GuardError("set_selection 需要 {'start': int, 'end': int}")
            s, e = val.get("start"), val.get("end")
            if (not isinstance(s, int) or isinstance(s, bool)
                    or not isinstance(e, int) or isinstance(e, bool)
                    or not (0 <= s <= e <= len(value))):
                raise GuardError(f"set_selection 越界：start={s}, end={e}, len={len(value)}")
            a, b = s, e
            continue

        mutating = op in ("type_text", "press_key", "hotkey")
        if mutating and (state.is_readonly or not state.is_enabled):
            raise GuardError("只读/禁用控件不允许修改操作")

        if op == "type_text":
            if not isinstance(val, str):
                raise GuardError("type_text 的 value 必须是 str")
            if state.enter_submits and _NEWLINE_RE.search(val):
                raise GuardError("聊天框 type_text 含换行符，会触发发送键发出半截消息")
            value, cursor = _insert_text(value, a, b, val, state.max_length)
            a = b = cursor
            continue

        if op == "press_key":
            if val == "enter":
                if state.enter_submits:
                    raise GuardError("聊天框裸 Enter 会直接发送消息，禁止生成")
                value, cursor = _insert_text(value, a, b, "\n", state.max_length)
                a = b = cursor
            elif val in ("delete", "backspace"):
                if a != b:
                    value = value[:a] + value[b:]
                elif val == "delete" and a < len(value):
                    value = value[:a] + value[a + 1:]
                elif val == "backspace" and a > 0:
                    value = value[:a - 1] + value[a:]
                    a -= 1
                b = a
            else:
                raise GuardError(f"不支持的按键：{val!r}")
            continue

        if op == "hotkey":
            if val == "shift+enter":
                value, cursor = _insert_text(value, a, b, "\n", state.max_length)
                a = b = cursor
            else:
                raise GuardError(f"不支持的组合键：{val!r}")
            continue

        raise GuardError(f"未知操作：{op!r}")

    return TextBoxState(
        control_id=state.control_id,
        role=state.role,
        current_value=value,
        selection_start=a,
        selection_end=b,
        is_readonly=state.is_readonly,
        is_enabled=state.is_enabled,
        max_length=state.max_length,
        enter_submits=state.enter_submits,
    )


class TextEditGuard:
    """执行前守护层：plan() 生成经过自校验的最小安全计划。

    参数：
    - allow_password：默认 False。密码框默认拒绝一切非 replace_all 的增量
      操作（防止在已有密码后拼出乱密码）；True 时才允许增量且仍打码。
    - allow_chat_shift_enter：默认 False。聊天框含换行时默认安全降级为空格；
      True 时显式改用 hotkey("shift+enter")，绝不生成裸 Enter。
    """

    def __init__(self, allow_password: bool = False,
                 allow_chat_shift_enter: bool = False) -> None:
        self.allow_password = bool(allow_password)
        self.allow_chat_shift_enter = bool(allow_chat_shift_enter)

    # ---------- 对外主入口 ----------

    def plan(self, state: TextBoxState, intent: EditIntent) -> dict:
        if isinstance(state, dict):
            state = TextBoxState(**state)
        if isinstance(intent, dict):
            intent = EditIntent(**intent)
        if not isinstance(state, TextBoxState):
            raise TypeError("state 必须是 TextBoxState")
        if not isinstance(intent, EditIntent):
            raise TypeError("intent 必须是 EditIntent")

        sensitive = state.role == "password"
        warnings: list = []

        # 闸门 1：只读/禁用 —— 0 个动作
        if state.is_readonly or not state.is_enabled:
            return self._blocked("readonly_or_disabled", sensitive,
                                 ["控件只读或禁用，拒绝一切编辑动作"])

        # 闸门 2：密码框增量保护
        if sensitive and intent.mode != "replace_all" and not self.allow_password:
            return self._blocked(
                "password_incremental_forbidden", sensitive,
                ["密码框默认拒绝 append/insert 等增量操作，防止在已有密码后拼出乱密码；"
                 "如确需整体重置请显式使用 replace_all（非空时还需 confirm_overwrite=True）"])

        # 聊天框换行安全策略：先算出「实际会输入的有效文本」
        eff_text, chat_warnings = self._effective_text(state, intent.text)
        warnings.extend(chat_warnings)

        # 按模式生成步骤与期望终值
        built = self._build(state, intent, eff_text, warnings)
        if built.get("blocked"):
            return self._blocked(built["reason"], sensitive, built.get("warnings", warnings),
                                 extra=built.get("extra"))
        steps: list = built["steps"]
        expected: str = built["expected"]
        warnings = built["warnings"]

        # 闸门 3：max_length 预估 —— 不盲目输入一半
        if state.max_length is not None and len(expected) > state.max_length:
            overflow = len(expected) - state.max_length
            return self._blocked(
                "max_length_exceeded", sensitive,
                warnings + [f"预计最终长度 {len(expected)} 超过 max_length={state.max_length}，"
                            f"超长 {overflow} 字；已拦截，拒绝盲目输入一半"])

        # 闸门 4：关键原句保留声明（预检）
        missing = self._missing_contains(expected, intent)
        if missing:
            return self._blocked(
                "expected_final_contains_violated", sensitive,
                warnings + [f"以下关键原句将被破坏，已拦截：{m!r}" for m in missing])

        # 闸门 5：纯内存预演自校验 —— 永不出错计划
        try:
            final_state = simulate(state, steps)
        except GuardError as exc:
            return self._blocked("self_check_failed", sensitive,
                                 warnings + [f"预演发现不安全/非法步骤：{exc}"])
        if final_state.current_value != expected:
            return self._blocked(
                "self_check_failed", sensitive,
                warnings + ["预演结果与期望终值不一致，已拦截（不输出未经证实的计划）"])
        missing = self._missing_contains(final_state.current_value, intent)
        if missing:
            return self._blocked(
                "expected_final_contains_violated", sensitive,
                warnings + [f"预演后关键原句缺失，已拦截：{m!r}" for m in missing])

        step_dicts = [_as_dict(s) for s in steps]
        result = {
            "ok": True,
            "blocked": False,
            "reason": None,
            "steps": step_dicts,
            "expected_value": expected,
            "simulated_value": final_state.current_value,
            "simulated_selection": [final_state.selection_start, final_state.selection_end],
            "warnings": warnings,
            "sensitive": sensitive,
        }
        result["log_safe"] = self._log_safe(result, sensitive)
        return result

    # ---------- 内部构件 ----------

    def _effective_text(self, state: TextBoxState, text: str) -> tuple:
        """聊天框换行安全策略：返回（有效文本, 警告列表）。

        默认把 \\r\\n / \\r / \\n 统一降级为空格；显式允许时保留换行
        （统一为 \\n），由步骤生成器拆成 type_text 段 + hotkey shift+enter。
        """
        if not state.enter_submits or not _NEWLINE_RE.search(text):
            return text, []
        if self.allow_chat_shift_enter:
            return _NEWLINE_RE.sub("\n", text), [_WARN_CHAT_SHIFT]
        return _NEWLINE_RE.sub(" ", text), [_WARN_CHAT_SPACE]

    def _typing_steps(self, state: TextBoxState, eff_text: str) -> list:
        """把有效文本拆成安全输入步骤：聊天框绝不出现含换行的 type_text。"""
        if eff_text == "":
            return []
        if state.enter_submits and "\n" in eff_text:
            # 仅在 allow_chat_shift_enter=True 时走到这里（_effective_text 已降级）
            parts = eff_text.split("\n")
            steps: list = []
            for i, part in enumerate(parts):
                if i > 0:
                    steps.append(AtomicStep("hotkey", "shift+enter"))
                if part:
                    steps.append(AtomicStep("type_text", part))
            return steps
        return [AtomicStep("type_text", eff_text)]

    def _newline_steps(self, state: TextBoxState) -> list:
        """末尾换行的安全表达（append_newline 用）。"""
        if state.enter_submits:
            if self.allow_chat_shift_enter:
                return [AtomicStep("hotkey", "shift+enter")]
            return [AtomicStep("type_text", " ")]
        return [AtomicStep("press_key", "enter")]

    def _build(self, state: TextBoxState, intent: EditIntent,
               eff_text: str, warnings: list) -> dict:
        mode = intent.mode
        value = state.current_value
        n = len(value)
        warnings = list(warnings)
        steps: list = [AtomicStep("focus")]

        if mode in ("replace_all", "clear"):
            new_text = "" if mode == "clear" else eff_text
            if n > 0 and intent.confirm_overwrite is not True:
                return {
                    "blocked": True,
                    "reason": "overwrite_requires_confirmation",
                    "warnings": warnings + [
                        f"目标文本框非空，全文替换将清空原有 {n} 字内容；"
                        "如意图是追加请改用 append，如确需覆盖请设 "
                        "confirm_overwrite=True 并确认已备份"],
                }
            steps.append(AtomicStep("set_selection", {"start": 0, "end": n}))
            if new_text:
                steps.extend(self._typing_steps(state, new_text))
            elif n > 0:
                steps.append(AtomicStep("press_key", "delete"))
            return {"steps": steps, "expected": new_text, "warnings": warnings}

        if mode == "append":
            # 先把光标移到末尾并取消任何已有选区，保护原文一字不少
            steps.append(AtomicStep("set_selection", {"start": n, "end": n}))
            steps.extend(self._typing_steps(state, eff_text))
            return {"steps": steps, "expected": value + eff_text, "warnings": warnings}

        if mode == "append_newline":
            steps.append(AtomicStep("set_selection", {"start": n, "end": n}))
            if state.enter_submits:
                if self.allow_chat_shift_enter:
                    steps.append(AtomicStep("hotkey", "shift+enter"))
                    nl = "\n"
                    if _WARN_CHAT_SHIFT not in warnings:
                        warnings.append(_WARN_CHAT_SHIFT)
                else:
                    steps.append(AtomicStep("type_text", " "))
                    nl = " "
                    if _WARN_CHAT_SPACE not in warnings:
                        warnings.append(_WARN_CHAT_SPACE)
            else:
                steps.append(AtomicStep("press_key", "enter"))
                nl = "\n"
            steps.extend(self._typing_steps(state, eff_text))
            return {"steps": steps, "expected": value + nl + eff_text, "warnings": warnings}

        if mode == "insert_at_cursor":
            a, b = state.selection_start, state.selection_end
            if eff_text == "":
                # 空输入=无操作：折叠光标即可，绝不删除选中文字
                steps.append(AtomicStep("set_selection", {"start": a, "end": a}))
                return {"steps": steps, "expected": value, "warnings": warnings}
            if b > a:
                warnings.append(_WARN_SELECTION_INSERT)
            # 保留当前选区语义：有选中段时输入替换选中文字（已明确警告），
            # 纯光标时在原位插入，绝不移动到其他位置。
            steps.append(AtomicStep("set_selection", {"start": a, "end": b}))
            steps.extend(self._typing_steps(state, eff_text))
            expected = value[:a] + eff_text + value[b:]
            return {"steps": steps, "expected": expected, "warnings": warnings}

        if mode == "replace_substring":
            target = intent.target_substring
            positions = []
            i = value.find(target)
            while i != -1:
                positions.append(i)
                i = value.find(target, i + len(target))
            if not positions:
                return {"blocked": True, "reason": "target_substring_not_found",
                        "warnings": warnings + [f"当前值中找不到目标子串 {target!r}，不执行任何改动"]}
            if intent.occurrence == "first":
                chosen = [positions[0]]
            elif intent.occurrence == "last":
                chosen = [positions[-1]]
            else:
                chosen = positions
            if eff_text == target:
                warnings.append("替换文本与目标子串相同，无需任何改动")
                return {"steps": [], "expected": value, "warnings": warnings}
            # 逐处精确 set_selection 替换（对原稿扰动最小，严禁 Ctrl+A 重写全文）
            delta = 0
            for pos in chosen:
                a = pos + delta
                steps.append(AtomicStep("set_selection", {"start": a, "end": a + len(target)}))
                if eff_text:
                    steps.extend(self._typing_steps(state, eff_text))
                else:
                    steps.append(AtomicStep("press_key", "delete"))
                delta += len(eff_text) - len(target)
            if intent.occurrence == "all":
                expected = value.replace(target, eff_text)
            else:
                pos = chosen[0]
                expected = value[:pos] + eff_text + value[pos + len(target):]
            return {"steps": steps, "expected": expected, "warnings": warnings}

        raise GuardError(f"未知编辑模式：{mode!r}")

    @staticmethod
    def _missing_contains(value: str, intent: EditIntent) -> list:
        if not intent.expected_final_contains:
            return []
        return [s for s in intent.expected_final_contains if s not in value]

    def _blocked(self, reason: str, sensitive: bool, warnings: list,
                 extra: Optional[dict] = None) -> dict:
        result = {
            "ok": False,
            "blocked": True,
            "reason": reason,
            "steps": [],
            "expected_value": None,
            "simulated_value": None,
            "warnings": list(warnings),
            "sensitive": sensitive,
        }
        if extra:
            result.update(extra)
        result["log_safe"] = self._log_safe(result, sensitive)
        return result

    @staticmethod
    def _log_safe(result: dict, sensitive: bool) -> dict:
        """日志安全副本：敏感（密码）计划把一切可能含明文密码的字段打码。"""
        safe = {
            "ok": result["ok"],
            "blocked": result["blocked"],
            "reason": result.get("reason"),
            "steps": [dict(s) for s in result["steps"]],
            "warnings": list(result["warnings"]),
            "sensitive": sensitive,
        }
        if sensitive:
            for s in safe["steps"]:
                if s.get("op") == "type_text" and s.get("value"):
                    s["value"] = _MASK
            if result.get("expected_value"):
                safe["expected_value"] = _MASK
            if result.get("simulated_value"):
                safe["simulated_value"] = _MASK
        else:
            safe["expected_value"] = result.get("expected_value")
            safe["simulated_value"] = result.get("simulated_value")
        return safe