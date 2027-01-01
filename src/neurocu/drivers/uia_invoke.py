# -*- coding: utf-8 -*-
"""UIA 后台执行驱动：InvokePattern.Invoke() 与 ValuePattern.SetValue(text)，不动鼠标不抢焦点。"""
from __future__ import annotations

import time
from typing import Optional

from neurocu.contracts import ActionType, EvidenceLevel, MotorAction, MotorResult, Point, UIElement

from neurocu.drivers.base import Driver, action_type_str, coerce_point
from neurocu.proprio.uia_win import UIAProprioceptor

_INVOKE_NAMES = ("Invoke", "InvokePattern")
_VALUE_NAMES = ("Value", "ValuePattern")


def _has_pattern(el: Optional[UIElement], names: tuple[str, ...]) -> bool:
    if el is None:
        return False
    pats = tuple(el.patterns or ())
    return any(p in pats for p in names)


class UIAInvokeDriver(Driver):
    def __init__(
        self,
        allow_real_input: bool = False,
        proprioceptor: Optional[UIAProprioceptor] = None,
        hwnd: int = 0,
        timeout_s: float = 3.0,
    ) -> None:
        self.allow_real_input = bool(allow_real_input)
        self._proprio = proprioceptor
        self.hwnd = int(hwnd or 0)
        self.timeout_s = float(timeout_s)
        self.approval_validator = None
        self.history: list[MotorAction] = []

    @property
    def proprioceptor(self) -> UIAProprioceptor:
        if self._proprio is None:
            self._proprio = UIAProprioceptor()
        return self._proprio

    def _resolve_element(self, action: MotorAction) -> Optional[UIElement]:
        meta_el = (action.meta or {}).get("uielement")
        if isinstance(meta_el, UIElement):
            return meta_el
        elems = (action.meta or {}).get("elements")
        if action.target is not None and elems:
            from neurocu.proprio.resolver import TargetResolver
            res = TargetResolver().resolve(action.target, elems)
            if res.found and not res.ambiguous:
                return res.element
        return None

    @staticmethod
    def _decorate(res: MotorResult, found_pattern: bool, fallback_safe: bool | None = None) -> MotorResult:
        res.found_pattern = bool(found_pattern)
        if fallback_safe is not None:
            res.uia_fallback_safe = bool(fallback_safe)
        if f"found_pattern={found_pattern}" not in res.detail:
            res.detail = (res.detail + f" | found_pattern={found_pattern}").strip(" |")
        return res

    def _run_pattern(
        self,
        action: MotorAction,
        el: Optional[UIElement],
        use_value: bool,
        started: float,
        resolved_point: Optional[Point] = None,
        hwnd_override: int = 0,
    ) -> MotorResult:
        pt = coerce_point(resolved_point, action)
        elapsed = lambda: (time.perf_counter() - started) * 1000.0
        pat_names = _VALUE_NAMES if use_value else _INVOKE_NAMES
        pat_label = "Value" if use_value else "Invoke"

        guard = self._guard_approval(action, started)
        if guard is not None:
            return self._decorate(guard, False)

        self.history.append(action)

        if not self.allow_real_input:
            fp = el is not None and _has_pattern(el, pat_names)
            return self._decorate(
                MotorResult(
                    action=action, verdict="dry_run", evidence_level=EvidenceLevel.L1_DISPATCHED,
                    executed_point=pt, elapsed_ms=round(elapsed(), 3),
                    detail="dry_run uia pattern (no invoke)", timestamp_ms=time.time() * 1000.0,
                ),
                fp,
            )

        if el is None:
            return self._decorate(
                MotorResult(
                    action=action, verdict="failed", evidence_level=EvidenceLevel.L0_NONE,
                    executed_point=pt, elapsed_ms=round(elapsed(), 3),
                    detail="missing uielement for UIA pattern", timestamp_ms=time.time() * 1000.0,
                ),
                False,
            )

        if not _has_pattern(el, pat_names):
            return self._decorate(
                MotorResult(
                    action=action, verdict="unverified", evidence_level=EvidenceLevel.L0_NONE,
                    executed_point=pt, elapsed_ms=round(elapsed(), 3),
                    detail=f"element lacks {pat_label} pattern", timestamp_ms=time.time() * 1000.0,
                ),
                False,
                fallback_safe=True,
            )

        if not el.is_enabled:
            return self._decorate(
                MotorResult(
                    action=action, verdict="failed", evidence_level=EvidenceLevel.L0_NONE,
                    executed_point=pt, elapsed_ms=round(elapsed(), 3),
                    detail="target element is disabled", timestamp_ms=time.time() * 1000.0,
                ),
                True,
            )

        hwnd_hint = int(hwnd_override or self.hwnd or el.hwnd or 0)
        ok, found_pattern, detail = self.proprioceptor.invoke_control(
            el,
            use_value=use_value,
            text=action.text if use_value else "",
            hwnd_hint=hwnd_hint,
            timeout_s=self.timeout_s,
        )
        if not found_pattern:
            verdict, level = "unverified", EvidenceLevel.L0_NONE
        elif ok:
            verdict, level = "reflex_executed", EvidenceLevel.L2_OS_ACK
        elif "timeout" in detail.lower():
            verdict, level = "unverified", EvidenceLevel.L0_NONE
        else:
            verdict, level = "failed", EvidenceLevel.L1_DISPATCHED

        # 仅当底层明确报告“pattern 不支持”时才允许物理回退；元素丢失/超时/执行失败一律不盲目回退
        fallback_safe = (not found_pattern) and ("unsupported" in detail.lower())
        return self._decorate(
            MotorResult(
                action=action, verdict=verdict, evidence_level=level,
                executed_point=pt, elapsed_ms=round(elapsed(), 3),
                detail=detail, timestamp_ms=time.time() * 1000.0,
            ),
            found_pattern,
            fallback_safe=fallback_safe,
        )

    def invoke_element(self, el: UIElement, hwnd: int = 0) -> MotorResult:
        act = MotorAction(action_type=ActionType.CLICK, meta={"uielement": el}, x=el.bbox.cx, y=el.bbox.cy)
        return self._run_pattern(act, el, False, time.perf_counter(), None, hwnd)

    def set_value(self, el: UIElement, text: str, hwnd: int = 0) -> MotorResult:
        act = MotorAction(action_type=ActionType.TYPE_TEXT, text=str(text), meta={"uielement": el}, x=el.bbox.cx, y=el.bbox.cy)
        return self._run_pattern(act, el, True, time.perf_counter(), None, hwnd)

    def execute(self, action: MotorAction, resolved_point: Optional[Point] = None) -> MotorResult:
        t0 = time.perf_counter()
        guard = self._guard_approval(action, t0)
        if guard is not None:
            return self._decorate(guard, False)
        at = action_type_str(action)
        if at == ActionType.CLICK.value:
            use_value = False
        elif at == ActionType.TYPE_TEXT.value:
            use_value = True
        else:
            res = MotorResult(
                action=action, verdict="failed", evidence_level=EvidenceLevel.L0_NONE,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                detail=f"unsupported_action_type:{at} for UIAInvokeDriver",
                timestamp_ms=time.time() * 1000.0,
            )
            return self._decorate(res, False)
        el = self._resolve_element(action)
        return self._run_pattern(action, el, use_value, t0, resolved_point)
