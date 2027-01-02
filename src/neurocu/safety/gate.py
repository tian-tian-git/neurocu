"""统一安全闸 SecurityGate：串联禁区硬守卫 + 反注入分级 + 风险分级 + 审批令牌核销。

决策顺序（不可颠倒）：
1. 禁区硬守卫：禁区框/属性命中一律 ``deny``，连人工审批都不能绕过；
   仅「配置了禁区框但无焦点信息」的保守提示升级为 ``needs_approval``。
2. 反注入：仅当 ``action.meta['triggered_by_untrusted_ui']`` 为 True 时检查 action.text；
   ``high`` 无有效令牌 → ``needs_approval``；``low`` 只把 risk 提升一级并留警告标志。
3. 风险分级：``risk == 'critical'`` 或敏感热键或 ``allow_normal_auto=False`` 时必须
   提交有效审批令牌；通过 → ``allow / approved_token_consumed``，失败 → ``deny / verify_reason``。
4. 其余普通动作 → ``allow / auto_allowed_normal``。

``overlay_guard_hash`` 可传静态字符串或 callable（如返回顶层活动窗口 hwnd 指纹），
通过 ``effective_context_tag`` 并入令牌 ``context_tag``，兜底「框外假弹窗覆盖」攻击。
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Union

from neurocu.contracts import ActionType, BBox, MotorAction, UIElement

from .approval import ApprovalLedger, ApprovalToken
from .forbidden import ForbiddenZoneGuard
from .injection import PromptInjectionShield

def _norm_hotkey_combo(text: str) -> str:
    """规范化组合键：别名统一（delete->del、control->ctrl），去空格排序（防拼写绕过）。"""
    aliases = {"delete": "del", "control": "ctrl", "escape": "esc", "return": "enter"}
    parts = []
    for part in str(text or "").split("+"):
        p = part.strip().lower()
        if p:
            parts.append(aliases.get(p, p))
    return "+".join(sorted(parts))


SENSITIVE_HOTKEYS = frozenset(
    _norm_hotkey_combo(k)
    for k in ("del", "shift+del", "alt+f4", "ctrl+alt+del", "win+r")
)
_RISK_UPGRADE = {"normal": "caution", "caution": "critical", "critical": "critical"}


class SecurityGate:
    """统一安全决策入口。"""

    def __init__(
        self,
        ledger: ApprovalLedger,
        forbidden: ForbiddenZoneGuard,
        shield: PromptInjectionShield,
        allow_normal_auto: bool = True,
        overlay_guard_hash: Union[str, Callable[[], str], None] = None,
    ) -> None:
        self.ledger = ledger
        self.forbidden = forbidden
        self.shield = shield
        self.allow_normal_auto = bool(allow_normal_auto)
        self.overlay_guard_hash = overlay_guard_hash

    def effective_context_tag(self, context_tag: str = "") -> str:
        """把非像素上下文因子（弹窗/顶层窗口指纹）并入 context_tag。

        签发令牌时也应使用本方法，保证签发与核销使用同一 context_tag 口径。
        """
        overlay = ""
        if callable(self.overlay_guard_hash):
            overlay = str(self.overlay_guard_hash() or "")
        elif self.overlay_guard_hash is not None:
            overlay = str(self.overlay_guard_hash)
        base = str(context_tag or "")
        return f"{base}|overlay:{overlay}" if overlay else base

    @staticmethod
    def _is_sensitive_hotkey(action: MotorAction) -> bool:
        action_type = action.action_type
        is_press = (
            action_type == ActionType.PRESS_KEY
            if isinstance(action_type, ActionType)
            else str(action_type).strip().lower() == "press_key"
        )
        if not is_press:
            return False
        key = _norm_hotkey_combo(action.text)
        return key in SENSITIVE_HOTKEYS

    def evaluate(
        self,
        action: MotorAction,
        resolved_point: Optional[tuple[float, float]] = None,
        target_elements: Optional[list[UIElement]] = None,
        active_focus_rect: Optional[BBox] = None,
        current_roi_hash: str = "",
        context_tag: str = "",
        approval_token: Optional[ApprovalToken] = None,
        now_ms: Optional[float] = None,
        current_exact_roi_hash: str = "",
    ) -> tuple[str, str]:
        """返回 ``(decision, reason)``，decision ∈ {'allow','needs_approval','deny'}。"""
        if not isinstance(action, MotorAction):
            return "deny", "invalid_action"
        # 1) 禁区硬底线（任何异常都失败关闭）
        try:
            ok, reason = self.forbidden.check_action(action, target_elements, active_focus_rect)
        except Exception:
            return "deny", "forbidden_guard_error"
        if not ok:
            if reason == "focus_unknown_conservative_approval":
                return "needs_approval", reason
            return "deny", reason
        # 1.5) 绑定后的实际落点同样必须过禁区硬底线（action 无 x/y 且 target 未解析时不得绕过）
        if resolved_point is not None:
            try:
                px, py = float(resolved_point[0]), float(resolved_point[1])
            except (TypeError, ValueError, IndexError, KeyError, OverflowError):
                return "deny", "invalid_resolved_point"
            if not (math.isfinite(px) and math.isfinite(py)):
                return "deny", "non_finite_point"
            ok_pt, pt_reason = self.forbidden.check_mouse_point(px, py)
            if not ok_pt:
                return "deny", pt_reason

        # 2) 反提示注入：S17 修复——high 级劫持句式默认对所有 action.text 评估（不再 opt-in 失明），
        # low 级可疑措辞仍在显式不可信标志下做 risk 升级，避免误伤普通合法文本输入。
        meta = action.meta if isinstance(action.meta, dict) else {}
        explicit_untrusted = bool(meta.get("triggered_by_untrusted_ui"))
        high_injection = False
        if str(action.text or ""):
            try:
                assessment = self.shield.assess_text(str(action.text or ""), source="action_text")
            except Exception:
                return "deny", "injection_scan_error"
            if assessment["level"] == "high":
                high_injection = True
                if isinstance(action.meta, dict):
                    action.meta["injection_assessment"] = "high"
            elif assessment["level"] == "low" and explicit_untrusted:
                current_risk = str(action.risk or "normal").strip().lower()
                action.risk = _RISK_UPGRADE.get(current_risk, "critical")
                if isinstance(action.meta, dict):
                    action.meta["injection_warning"] = assessment["matched_patterns"]

        # 3) 风险与令牌校验（未知/畸形风险标签按 critical 失败关闭）
        raw_risk = str(action.risk or "normal").strip().lower()
        risk = raw_risk if raw_risk in ("normal", "caution", "critical") else "critical"
        needs_token = (
            high_injection
            or risk == "critical"
            or self._is_sensitive_hotkey(action)
            or not self.allow_normal_auto
        )
        if not needs_token:
            return "allow", "auto_allowed_normal"

        if approval_token is None:
            reason = (
                "high_injection_requires_human_token"
                if high_injection
                else "critical_requires_human_token"
            )
            return "needs_approval", reason

        try:
            effective_context = self.effective_context_tag(context_tag)
            ok, verify_reason = self.ledger.verify_and_consume(
                approval_token,
                action,
                resolved_point,
                current_roi_hash,
                effective_context,
                now_ms=now_ms,
                current_exact_roi_hash=current_exact_roi_hash,
            )
        except Exception:
            return "deny", "approval_verification_error"
        if ok:
            return "allow", "approved_token_consumed"
        return "deny", verify_reason
