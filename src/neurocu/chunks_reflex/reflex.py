"""ReflexLibrary — 零模型安全反射恢复库（毫秒级脊髓反射，不烧慢模型 token）。

规则按优先级匹配可见文本/弹窗/前台窗口：
- 加载中/请稍候/Loading → WAIT 延长局部等待，绝不疯狂重试；
- 纯通知 Toast（已复制/保存成功）→ 忽略不中断；
- 已知无关可关闭弹窗 → 只点白名单安全按钮（知道了/暂不更新/关闭/取消）；
- 支付/删除/授权敏感词弹窗或前台意外切换 → ASK_HUMAN，或配置允许时 Esc；
- 每条反射带冷却（默认 1500ms 防连按死循环）与最大连续触发上限
  （默认 3 次仍未消除 → 熔断该反射交上层慢规划器/人工）。

界面文字属于不可信数据：本库只做受限白名单匹配，绝不执行界面文字里的指令。
"""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional

from neurocu.contracts import ActionType, MotorAction, TargetRef

# 敏感拒绝词表：含这些按钮的弹窗严禁自动点击（防注入/防误支付）。
SENSITIVE_WORDS: tuple[str, ...] = (
    "同意并支付", "立即购买", "确认转账", "永久删除",
    "支付", "转账", "付款", "授权", "允许访问", "格式化", "删除所有", "删除全部",
)


def _norm_ui_text(s: str) -> str:
    """NFKC 全角归一 + 去除 Cf 零宽字符（防零宽绕过敏感词与白名单）。"""
    s = unicodedata.normalize("NFKC", str(s or ""))
    return "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
# 安全关闭白名单按钮文本（精确/前缀匹配，绝不越界）。
SAFE_CLOSE_WHITELIST: tuple[str, ...] = ("知道了", "知道了,关闭", "暂不更新", "关闭", "取消")

DEFAULT_LOADING = ("加载中", "请稍候", "正在加载", "loading")
DEFAULT_TOAST = ("已复制到剪贴板", "保存成功", "已保存", "复制成功")
DEFAULT_DISMISSIBLE = ("版本更新提示", "新手引导", "发现新版本", "欢迎使用")


@dataclass
class ReflexRule:
    rule_id: str
    kind: str                     # "wait" | "ignore" | "close_popup" | "ask_human"
    triggers: tuple[str, ...] = ()
    priority: int = 50            # 数值越大越优先
    cooldown_ms: float = 1500.0
    max_consecutive: int = 3
    action_type: str = "wait"
    button_texts: tuple[str, ...] = ()
    wait_ms: int = 800
    meta: dict[str, Any] = field(default_factory=dict)


def _builtin_rules() -> list[ReflexRule]:
    return [
        ReflexRule(
            rule_id="sensitive_popup", kind="ask_human",
            triggers=SENSITIVE_WORDS, priority=100, action_type="ask_human",
        ),
        ReflexRule(
            rule_id="loading_wait", kind="wait",
            triggers=DEFAULT_LOADING, priority=80, action_type="wait", wait_ms=800,
        ),
        ReflexRule(
            rule_id="toast_ignore", kind="ignore",
            triggers=DEFAULT_TOAST, priority=70,
        ),
        ReflexRule(
            rule_id="dismiss_known_popup", kind="close_popup",
            triggers=DEFAULT_DISMISSIBLE, priority=60, action_type="click",
            button_texts=SAFE_CLOSE_WHITELIST,
        ),
    ]


class ReflexLibrary:
    def __init__(
        self,
        rules: Optional[list[ReflexRule]] = None,
        allow_esc: bool = False,
        in_form_input: bool = False,
    ):
        self.rules: list[ReflexRule] = list(rules) if rules is not None else _builtin_rules()
        self.allow_esc = bool(allow_esc)
        self.in_form_input = bool(in_form_input)
        self._last_fire: dict[str, float] = {}
        self._consecutive: dict[str, int] = {}
        self._fused: set[str] = set()

    # ----------------------------- 配置 -----------------------------

    @classmethod
    def from_config(cls, path: str, **kwargs: Any) -> "ReflexLibrary":
        """从 JSON 配置加载规则（YAML 同构字典亦可经 json 落盘后加载）。"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        rules = [
            ReflexRule(
                rule_id=str(d["rule_id"]), kind=str(d["kind"]),
                triggers=tuple(d.get("triggers") or ()),
                priority=int(d.get("priority", 50)),
                cooldown_ms=float(d.get("cooldown_ms", 1500.0)),
                max_consecutive=int(d.get("max_consecutive", 3)),
                action_type=str(d.get("action_type", "wait")),
                button_texts=tuple(d.get("button_texts") or ()),
                wait_ms=int(d.get("wait_ms", 800)),
                meta=dict(d.get("meta") or {}),
            )
            for d in data.get("rules", [])
        ]
        return cls(rules=rules, **kwargs)

    def set_form_input(self, in_form_input: bool) -> None:
        self.in_form_input = bool(in_form_input)

    # ----------------------------- 熔断/冷却 -----------------------------

    def _in_cooldown(self, rule: ReflexRule, now_ms: float) -> bool:
        last = self._last_fire.get(rule.rule_id)
        return last is not None and (now_ms - last) < rule.cooldown_ms

    def _note_fire(self, rule: ReflexRule, now_ms: float) -> None:
        self._last_fire[rule.rule_id] = float(now_ms)
        self._consecutive[rule.rule_id] = self._consecutive.get(rule.rule_id, 0) + 1
        if self._consecutive[rule.rule_id] >= rule.max_consecutive:
            self._fused.add(rule.rule_id)  # 连触上限：熔断交上层，不再盲点

    def _note_resolved(self, rule_id: str) -> None:
        self._consecutive[rule_id] = 0
        self._fused.discard(rule_id)

    def is_rule_fused(self, rule_id: str) -> bool:
        return rule_id in self._fused

    # ----------------------------- 匹配 -----------------------------

    @staticmethod
    def _hit(triggers: tuple[str, ...], texts_lower: list[str]) -> bool:
        return any(str(tr).lower() in t for tr in triggers for t in texts_lower)

    def _safe_button(self, texts: list[str]) -> Optional[str]:
        # R05 修复：安全按钮只精确匹配白名单，且绝不带危险动词（拒绝「关闭并删除全部文件」）
        danger = ("删除", "清空", "格式化", "支付", "转账", "付款")
        for t in texts:
            ts = t.strip()
            if ts in SAFE_CLOSE_WHITELIST and not any(dw in ts for dw in danger):
                return ts
        return None

    def _emit(self, rule: ReflexRule, action: MotorAction, now_ms: float) -> MotorAction:
        meta = dict(action.meta)
        meta["reflex_rule"] = rule.rule_id
        action.meta = meta
        self._note_fire(rule, now_ms)
        return action

    def match_and_emit(
        self,
        visible_texts: list[str],
        active_hwnd: int,
        expected_hwnd: int,
        now_ms: float,
    ) -> Optional[MotorAction]:
        texts = [_norm_ui_text(str(t)) for t in (visible_texts or [])]
        texts_lower = [t.lower() for t in texts]

        # 触发器已消失的规则：视为已消除，重置连续计数与熔断（迟滞恢复）。
        for rule in self.rules:
            if rule.triggers and not self._hit(rule.triggers, texts_lower):
                if rule.rule_id in self._consecutive:
                    self._note_resolved(rule.rule_id)

        candidates: list[ReflexRule] = []
        # 前台窗口意外切换：零文本依赖的安全反射（优先级最高之一）。
        if expected_hwnd and active_hwnd and active_hwnd != expected_hwnd:
            candidates.append(ReflexRule(
                rule_id="hwnd_switch", kind="ask_human",
                triggers=(), priority=95, action_type="ask_human",
            ))
        for rule in self.rules:
            if rule.triggers and self._hit(rule.triggers, texts_lower):
                candidates.append(rule)
        candidates.sort(key=lambda r: r.priority, reverse=True)

        for rule in candidates:
            if rule.rule_id in self._fused or self._in_cooldown(rule, now_ms):
                continue
            if rule.kind == "ignore":
                self._note_fire(rule, now_ms)
                return None  # Toast 忽略不中断
            if rule.kind == "wait":
                act = MotorAction(
                    action_type=ActionType.WAIT, duration_ms=rule.wait_ms,
                    meta={"wait_reason": "loading_reflex"},
                )
                return self._emit(rule, act, now_ms)
            if rule.kind == "close_popup":
                # 敏感词硬闸：含支付/删除/授权按钮的弹窗绝不自动点。
                if self._hit(SENSITIVE_WORDS, texts_lower):
                    continue
                btn = self._safe_button(texts)
                if btn is None:
                    continue
                act = MotorAction(
                    action_type=ActionType.CLICK,
                    target=TargetRef.by_text(btn),
                    meta={"popup_close": True},
                )
                return self._emit(rule, act, now_ms)
            if rule.kind == "ask_human":
                if self.allow_esc and not self.in_form_input:
                    act = MotorAction(
                        action_type=ActionType.PRESS_KEY, text="Esc",
                        meta={"esc_reason": rule.rule_id},
                    )
                    return self._emit(rule, act, now_ms)
                act = MotorAction(
                    action_type=ActionType.ASK_HUMAN,
                    text=f"reflex:{rule.rule_id}:需要人工确认",
                    risk="critical",
                )
                return self._emit(rule, act, now_ms)
        return None


__all__ = ["ReflexLibrary", "ReflexRule", "SENSITIVE_WORDS", "SAFE_CLOSE_WHITELIST"]
