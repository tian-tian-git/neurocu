"""禁区框与禁区 UIA 属性硬守卫：鼠标点击 + 键盘打字/按键落点双通道。

核心补丁：只查鼠标落点会漏掉「鼠标在安全处 (10,10)，但键盘焦点位于禁区密码框里
裸 type_text('abc')」的致命洞。本守卫同时检查：
- 鼠标类/带点动作的起点与拖拽终点（含边界）；
- 由 target 解析出的具体 UIElement 的 bbox / AutomationId / name；
- 键盘动作无 target 时当前焦点矩形 active_focus_rect 是否压在禁区上；
- 存在禁区框但完全没有焦点信息时的保守策略：返回
  ``focus_unknown_conservative_approval``，由 SecurityGate 升级为 needs_approval。
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Optional

from neurocu.contracts import ActionType, BBox, MotorAction, TargetRef, UIElement


# 默认保守禁区属性：密码/ PIN 输入框禁止直接明文 type_text，除非显式 allow_password_typing=True
DEFAULT_PASSWORD_AID_PATTERNS = ("passwordbox", "passwordfield", "pininput", "password", "passwd")

MOUSE_ACTION_TYPES = frozenset({
    "click", "double_click", "right_click", "move", "drag",
})
KEYBOARD_ACTION_TYPES = frozenset({"type_text", "press_key"})


def _normalize_ui_text(value: Any) -> str:
    """UI 属性/目标匹配归一化：NFKC 全角转半角并剔除 Cf 零宽字符。"""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return text.strip()


def _box_contains(b: BBox, px: float, py: float) -> bool:
    """含边界的像素命中判定（BBox.to_list 为 [x1,y1,x2,y2]）。"""
    return b.x <= px <= b.x2 and b.y <= py <= b.y2


def _rect_overlaps(a: BBox, b: BBox) -> bool:
    """含边界的矩形相交判定。"""
    return not (a.x2 < b.x or b.x2 < a.x or a.y2 < b.y or b.y2 < a.y)


def _segment_hits_box(x1: float, y1: float, x2: float, y2: float, box: BBox) -> bool:
    """Liang-Barsky 精确线段-矩形相交判定（不依赖稀疏采样，斜穿边角的线段也不会漏检）。"""
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - box.x), (dx, box.x2 - x1), (-dy, y1 - box.y), (dy, box.y2 - y1)):
        if abs(p) < 1e-12:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


class ForbiddenZoneGuard:
    """禁区硬守卫（任何审批令牌都不可绕过禁区框）。"""

    def __init__(
        self,
        forbidden_boxes: Optional[list[BBox]] = None,
        forbidden_aid_patterns: Optional[list[str]] = None,
        forbidden_name_patterns: Optional[list[str]] = None,
        allow_password_typing: bool = False,
        require_focus_when_unknown: bool = True,
    ) -> None:
        self.forbidden_boxes: list[BBox] = list(forbidden_boxes or [])
        self.forbidden_aid_patterns: list[str] = list(forbidden_aid_patterns or [])
        self.forbidden_name_patterns: list[str] = list(forbidden_name_patterns or [])
        self.allow_password_typing = bool(allow_password_typing)
        self.require_focus_when_unknown = bool(require_focus_when_unknown)
        self._default_aid_patterns: tuple[str, ...] = () if allow_password_typing else DEFAULT_PASSWORD_AID_PATTERNS

    def _active_aid_patterns(self) -> tuple[str, ...]:
        return self._default_aid_patterns + tuple(self.forbidden_aid_patterns)

    def check_mouse_point(self, px: float, py: float) -> tuple[bool, str]:
        """任一点落在任一禁区 BBox 内（含边界）→ (False, 'point_in_forbidden_box')。"""
        try:
            fx, fy = float(px), float(py)
        except (TypeError, ValueError, OverflowError):
            return False, "invalid_point"
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return False, "non_finite_point"
        for box in self.forbidden_boxes:
            if _box_contains(box, fx, fy):
                return False, "point_in_forbidden_box"
        return True, "ok"

    def check_rect(self, rect: BBox) -> tuple[bool, str]:
        """矩形压到任一禁区（含边界）→ (False, 'rect_in_forbidden_box')。"""
        for box in self.forbidden_boxes:
            if _rect_overlaps(rect, box):
                return False, "rect_in_forbidden_box"
        return True, "ok"

    @staticmethod
    def _find_elements(
        target: Optional[TargetRef],
        target_elements: Optional[list[UIElement]],
    ) -> list[UIElement]:
        """返回全部匹配元素：同名/同 AID/文本子串多命中时逐一检查，防诱饵元素排前绕过禁区判定。"""
        if target is None or not target_elements:
            return []
        by = str(target.by or "").strip().lower()
        val = target.value
        needle = _normalize_ui_text(val).casefold()
        out: list[UIElement] = []
        for el in target_elements:
            hit = False
            if by == "index" and isinstance(val, int) and not isinstance(val, bool) and el.index == val:
                hit = True
            elif (by == "automation_id"
                  and needle == _normalize_ui_text(el.automation_id).casefold()):
                hit = True
            elif by == "name" and needle == _normalize_ui_text(el.name).casefold():
                hit = True
            elif by == "text" and needle and needle in _normalize_ui_text(el.name).casefold():
                hit = True
            elif by == "runtime_id":
                try:
                    hit = tuple(val or ()) == tuple(el.runtime_id or ())
                except TypeError:
                    hit = False
            if hit:
                out.append(el)
        return out

    @classmethod
    def _find_element(
        cls,
        target: Optional[TargetRef],
        target_elements: Optional[list[UIElement]],
    ) -> Optional[UIElement]:
        els = cls._find_elements(target, target_elements)
        return els[0] if els else None

    def _check_element_attributes(self, el: UIElement) -> tuple[bool, str]:
        aid = _normalize_ui_text(getattr(el, "automation_id", ""))
        for pattern in self._active_aid_patterns():
            if re.search(pattern, aid, re.IGNORECASE):
                return False, "target_forbidden_automation_id"
        name = _normalize_ui_text(getattr(el, "name", ""))
        for pattern in self.forbidden_name_patterns:
            if re.search(pattern, name, re.IGNORECASE):
                return False, "target_forbidden_name"
        return True, "ok"

    def _check_element(self, el: UIElement) -> tuple[bool, str]:
        ok, reason = self.check_rect(el.bbox)
        if not ok:
            return False, "target_in_forbidden_zone"
        return self._check_element_attributes(el)

    def check_action(
        self,
        action: MotorAction,
        target_elements: Optional[list[UIElement]] = None,
        active_focus_rect: Optional[BBox] = None,
    ) -> tuple[bool, str]:
        """鼠标与键盘双通道禁区检查。"""
        action_name = (
            action.action_type.value
            if isinstance(action.action_type, ActionType)
            else str(action.action_type).strip().lower()
        )

        # 1) 显式坐标 / 点引用：所有带点动作一律查起点
        try:
            hint = action.point_hint()
        except (OverflowError, TypeError, ValueError):
            return False, "invalid_point"
        target_by = str(action.target.by or "").strip().lower() if action.target is not None else ""
        if target_by == "point" and hint is None:
            return False, "invalid_point_target"
        if hint is not None:
            if not (math.isfinite(hint[0]) and math.isfinite(hint[1])):
                return False, "non_finite_point"
            ok, reason = self.check_mouse_point(hint[0], hint[1])
            if not ok:
                return False, reason

        # 2) 拖拽终点与整条轨迹线段都不能进入禁区（S08 修复：检查拖拽路径相交）
        if action_name == "drag":
            has_to_x = action.to_x is not None
            has_to_y = action.to_y is not None
            if has_to_x != has_to_y:
                return False, "incomplete_drag_target"
            if has_to_x and has_to_y:
                try:
                    to_x, to_y = float(action.to_x), float(action.to_y)
                except (OverflowError, TypeError, ValueError):
                    return False, "invalid_drag_target"
                if not (math.isfinite(to_x) and math.isfinite(to_y)):
                    return False, "non_finite_point"
                ok, reason = self.check_mouse_point(to_x, to_y)
                if not ok:
                    return False, "drag_end_in_forbidden_box"
                if hint is not None:
                    for box in self.forbidden_boxes:
                        if _segment_hits_box(hint[0], hint[1], to_x, to_y, box):
                            return False, "drag_path_in_forbidden_box"

        # 2.5) S10 修复：target.by="bbox" 也必须解析中心点与矩形查禁区
        if action.target is not None and str(action.target.by or "").strip().lower() == "bbox":
            v = action.target.value
            if not (isinstance(v, (list, tuple)) and len(v) == 4):
                return False, "invalid_target_bbox"
            try:
                vals = [float(x) for x in v]
            except (TypeError, ValueError, OverflowError):
                return False, "invalid_target_bbox"
            if not all(math.isfinite(x) for x in vals) or vals[2] <= 0 or vals[3] <= 0:
                return False, "invalid_target_bbox"
            bx, by, bw, bh = vals
            ok_c, _ = self.check_mouse_point(bx + bw / 2.0, by + bh / 2.0)
            ok_r, _ = self.check_rect(BBox.from_xywh_list(vals))
            if not ok_c or not ok_r:
                return False, "target_bbox_in_forbidden_zone"

        # 3) 语义 target 解析到具体 UIA 元素：任一匹配元素命中禁区/禁用属性即拒绝（防诱饵元素排前）
        matched = self._find_elements(action.target, target_elements)
        if matched:
            for el in matched:
                ok, reason = self._check_element(el)
                if not ok:
                    return False, reason
            # S09 修复：只有鼠标类动作按 target 元素位置放行；键盘动作必须继续检查当前活动焦点矩形
            if action_name in MOUSE_ACTION_TYPES:
                return True, "ok"

        # 4) 键盘动作：有 target 但未解析到元素 / 裸打字，查当前焦点矩形
        if action_name in KEYBOARD_ACTION_TYPES:
            if active_focus_rect is not None:
                ok, reason = self.check_rect(active_focus_rect)
                if not ok:
                    return False, "focus_in_forbidden_zone"
                return True, "ok"
            # 保守策略：配置了禁区框却完全不知道焦点在哪，要求人工确认焦点安全
            if self.require_focus_when_unknown and self.forbidden_boxes:
                return False, "focus_unknown_conservative_approval"
            return True, "ok"

        return True, "ok"
