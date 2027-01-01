# -*- coding: utf-8 -*-
"""混合路由驱动 HybridDriver：默认物理键鼠优先，可选 UIA Invoke / ValuePattern 优先。

安全规则：
- 外层 allow_real_input 为总开关，每次执行前同步到子驱动，可随时紧急切回 DryRun。
- 仅在 UIA 明确「不支持该 pattern」（found_pattern=False）时才回退物理键鼠；
  已调用 pattern 但失败或超时绝不盲目回退物理点击/键盘，杜绝重复执行与叠加输入。
- 解析出的目标元素 disabled / offscreen 时，物理鼠标路径一律拒绝点击。
"""
from __future__ import annotations

import time
from typing import Optional

from neurocu.contracts import ActionType, EvidenceLevel, MotorAction, MotorResult, Point, UIElement

from neurocu.drivers.base import Driver, action_type_str
from neurocu.drivers.uia_invoke import _INVOKE_NAMES, _VALUE_NAMES, UIAInvokeDriver
from neurocu.drivers.win32_input import Win32InputDriver
from neurocu.proprio.uia_win import UIAProprioceptor
from neurocu.proprio.world_model import SpatialWorldModel


class HybridDriver(Driver):
    def __init__(
        self,
        allow_real_input: bool = False,
        win32_driver: Optional[Win32InputDriver] = None,
        uia_driver: Optional[UIAInvokeDriver] = None,
        world_model: Optional[SpatialWorldModel] = None,
        proprioceptor: Optional[UIAProprioceptor] = None,
        prefer_uia_invoke: bool = False,
        prefer_uia_value: bool = False,
        hwnd: int = 0,
    ) -> None:
        self.allow_real_input = bool(allow_real_input)
        self.win32_driver = win32_driver or Win32InputDriver(allow_real_input=allow_real_input)
        self.uia_driver = uia_driver or UIAInvokeDriver(
            allow_real_input=allow_real_input, proprioceptor=proprioceptor, hwnd=hwnd
        )
        self.win32 = self.win32_driver
        self.uia = self.uia_driver
        self.world_model = world_model
        self.proprioceptor = proprioceptor
        self.prefer_uia_invoke = bool(prefer_uia_invoke)
        self.prefer_uia_value = bool(prefer_uia_value)
        self.approval_validator = None
        self._sync_input_flags()

    def _sync_input_flags(self) -> None:
        for sub in (self.win32_driver, self.uia_driver):
            if hasattr(sub, "allow_real_input"):
                sub.allow_real_input = self.allow_real_input

    @staticmethod
    def _uia_pattern_missing(res: MotorResult) -> bool:
        explicit_safe = getattr(res, "uia_fallback_safe", None)
        if explicit_safe is not None:
            return bool(explicit_safe)
        fp = getattr(res, "found_pattern", None)
        if fp is False:
            dl = (res.detail or "").lower()
            if any(k in dl for k in ("element_not_found", "timeout", "disabled", "missing uielement")):
                return False
            return True
        if fp is None and "found_pattern=False" in (res.detail or ""):
            return "element_not_found" not in (res.detail or "").lower()
        return False

    @staticmethod
    def _guard_block(action: MotorAction, started: float, detail: str) -> MotorResult:
        return MotorResult(
            action=action, verdict="blocked_by_guard", evidence_level=EvidenceLevel.L0_NONE,
            elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
            detail=detail, timestamp_ms=time.time() * 1000.0,
        )

    def _with_element(self, action: MotorAction, el: UIElement) -> MotorAction:
        return MotorAction(
            action_type=action.action_type,
            target=action.target,
            x=el.bbox.cx if action.x is None else action.x,
            y=el.bbox.cy if action.y is None else action.y,
            text=action.text,
            scroll_y=action.scroll_y,
            scroll_x=action.scroll_x,
            duration_ms=action.duration_ms,
            to_x=action.to_x,
            to_y=action.to_y,
            timeout_ms=action.timeout_ms,
            risk=action.risk,
            expected=dict(action.expected or {}),
            meta={**(action.meta or {}), "uielement": el},
        )

    def _resolve_ui_element(self, action: MotorAction) -> tuple[Optional[UIElement], bool]:
        meta_el = (action.meta or {}).get("uielement")
        if isinstance(meta_el, UIElement):
            return meta_el, False
        if self.world_model is not None and action.target is not None:
            res = self.world_model.resolve_target(action.target)
            if res.ambiguous:
                return None, True
            if res.found:
                return res.element, False
        return None, False

    def _physical_allowed(self, el: Optional[UIElement]) -> bool:
        if el is None:
            return True
        return bool(el.is_enabled) and not el.is_offscreen

    def execute(self, action: MotorAction, resolved_point: Optional[Point] = None) -> MotorResult:
        t0 = time.perf_counter()
        guard = self._guard_approval(action, t0)
        if guard is not None:
            return guard
        self._sync_input_flags()

        at = action_type_str(action)
        el, ambiguous = self._resolve_ui_element(action)
        pt = resolved_point if resolved_point is not None else (el.center() if el is not None else None)
        if pt is None and action.point_hint() is not None:
            px, py = action.point_hint()
            pt = Point(px, py)

        if ambiguous:
            return MotorResult(
                action=action, verdict="failed", evidence_level=EvidenceLevel.L0_NONE,
                executed_point=None, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                detail="ambiguous target: refuse blind click/invoke",
                timestamp_ms=time.time() * 1000.0,
            )

        is_mouse_or_input = at in (
            ActionType.CLICK.value, ActionType.DOUBLE_CLICK.value,
            ActionType.RIGHT_CLICK.value, ActionType.TYPE_TEXT.value, ActionType.DRAG.value,
        )

        if at == ActionType.CLICK.value and self.prefer_uia_invoke and el is not None and el.is_enabled:
            pats = tuple(el.patterns or ())
            if any(p in pats for p in _INVOKE_NAMES):
                r = self.uia_driver.execute(self._with_element(action, el), resolved_point=pt)
                if not self._uia_pattern_missing(r):
                    r.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    return r

        if at == ActionType.TYPE_TEXT.value:
            if self.prefer_uia_value and el is not None and el.is_enabled:
                pats = tuple(el.patterns or ())
                if any(p in pats for p in _VALUE_NAMES):
                    r = self.uia_driver.execute(self._with_element(action, el), resolved_point=pt)
                    if not self._uia_pattern_missing(r):
                        r.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                        return r

        # 物理键鼠路径：若解析到明确 disabled/offscreen 元素则拒绝盲点击
        if is_mouse_or_input and el is not None and not self._physical_allowed(el):
            return self._guard_block(action, t0, "target_element_disabled_or_offscreen_refused_physical_click")

        if at == ActionType.TYPE_TEXT.value and pt is not None:
            focus_meta = {"from_router_focus_click": True}
            if (action.meta or {}).get("approval_token"):
                focus_meta["approval_token"] = action.meta["approval_token"]
            click_act = MotorAction(
                action_type=ActionType.CLICK,
                x=float(pt.x), y=float(pt.y),
                risk=action.risk, meta=focus_meta,
            )
            c_res = self.win32_driver.execute(click_act, resolved_point=pt)
            if not c_res.ok and c_res.verdict != "dry_run":
                return c_res

        r_out = self.win32_driver.execute(action, resolved_point=pt)
        if r_out.elapsed_ms < (time.perf_counter() - t0) * 1000.0:
            r_out.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return r_out
