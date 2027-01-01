"""跨模态融合：Win32 Z-Order 遮挡核验（绕过 GA_ROOTOWNER 陷阱）+ 像素变化与 UIA 控件锚定。"""
from __future__ import annotations

import ctypes
import math
import sys
from ctypes import wintypes
from dataclasses import dataclass, field

from neurocu.contracts import BBox, UIElement

_GA_ROOT = 2
_GA_ROOTOWNER = 3
_GWL_STYLE = -16
_WS_CHILD = 0x40000000

_INTERACTIVE_CT = {
    "button", "edit", "combobox", "checkbox", "menuitem", "tabitem", "listitem",
    "hyperlink", "radiobutton", "splitbutton", "treeitem", "slider", "spinner",
}


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


def _get_user32():
    if sys.platform != "win32":
        return None
    u = ctypes.WinDLL("user32", use_last_error=True)
    u.WindowFromPoint.argtypes = [_POINT]
    u.WindowFromPoint.restype = wintypes.HWND
    u.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    u.GetAncestor.restype = wintypes.HWND
    u.IsChild.argtypes = [wintypes.HWND, wintypes.HWND]
    u.IsChild.restype = wintypes.BOOL
    u.GetParent.argtypes = [wintypes.HWND]
    u.GetParent.restype = wintypes.HWND
    u.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    u.GetWindowLongW.restype = wintypes.LONG
    u.IsWindow.argtypes = [wintypes.HWND]
    u.IsWindow.restype = wintypes.BOOL
    return u


_USER32 = _get_user32()


def _ct_norm(ct: str) -> str:
    s = (ct or "").strip().lower()
    return s[:-7] if s.endswith("control") else s


class WindowOcclusionChecker:
    """毫秒级零像素 Z-Order 遮挡判定。

    已知行为说明：
    1. `WindowFromPoint` 遵循 Windows 原生命中测试规则，带 `WS_EX_TRANSPARENT` 的点击穿透层会被自动穿透，
       返回其下方真实可接收点击的窗口句柄——这正是我们判断“用户点下去会落到谁”所期望的语义。
    2. `GA_ROOTOWNER` 陷阱：被主窗口 owned 的模态对话框/Toplevel 的 `GetAncestor(hwnd, GA_ROOTOWNER)` 返回的是
       主窗口句柄而非弹窗自身。因此不能仅凭 `GA_ROOTOWNER` 相等判定“未遮挡”；本实现优先沿 `WS_CHILD` 祖先链
       与 `WindowFromPoint` 直接返回的 HWND 做严格祖先/后代关系比对；`target_hwnd==0` 或句柄失效时不误报遮挡，
       而有效句柄遇非有限坐标或 USER32 异常时 fail-closed 返回 `(True, 0)`。
    """

    @staticmethod
    def _window_from_point(px: float, py: float) -> int:
        if _USER32 is None:
            return 0
        fx, fy = float(px), float(py)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError("point coordinates must be finite")
        pt = _POINT(int(math.floor(fx)), int(math.floor(fy)))
        hwnd = _USER32.WindowFromPoint(pt)
        return int(hwnd) if hwnd else 0

    def point_owner_root_hwnd(self, px: float, py: float) -> int:
        try:
            hwnd = self._window_from_point(px, py)
            if not hwnd:
                return 0
            root = _USER32.GetAncestor(hwnd, _GA_ROOTOWNER)
            return int(root) if root else hwnd
        except Exception:
            return 0

    @staticmethod
    def _is_strict_descendant(child: int, ancestor: int) -> bool:
        """仅沿 WS_CHILD 链向上找祖先（避开 GetParent 对 owned 顶层弹窗返回 owner 窗口的 Win32 语义坑）。"""
        if _USER32 is None or not child or not ancestor:
            return False
        cur, anc = int(child), int(ancestor)
        for _ in range(32):
            if cur == anc:
                return True
            style = int(_USER32.GetWindowLongW(cur, _GWL_STYLE)) & 0xFFFFFFFF
            if not (style & _WS_CHILD):
                return False
            nxt = int(_USER32.GetParent(cur) or 0)
            if not nxt or nxt == cur:
                return False
            cur = nxt
        return False

    def _related_windows(self, target: int, hit: int) -> bool:
        if not target or not hit:
            return False
        if target == hit:
            return True
        # hit 是 target 内部的子控件，或 target 本身是 hit 的子控件容器（极少见但同窗口内不互相遮挡）
        return self._is_strict_descendant(hit, target) or self._is_strict_descendant(target, hit)

    def is_point_occluded(
        self,
        target_hwnd: int,
        px: float,
        py: float,
        screen_arr=None,
    ) -> tuple[bool, int]:
        """返回 (是否遮挡, 遮挡窗口根句柄)。

        句柄为 0 或已失效时仍不误报；但目标句柄有效而坐标非有限或 USER32 核验异常时
        fail-closed 返回 (True, 0)，避免把未完成的核验当成“未遮挡”放行点击。
        """
        if _USER32 is None:
            return (False, 0)
        target = 0
        try:
            target = int(target_hwnd or 0)
            hit_hwnd = self._window_from_point(px, py)
            top_root = 0
            if hit_hwnd:
                r = _USER32.GetAncestor(hit_hwnd, _GA_ROOTOWNER)
                top_root = int(r) if r else int(hit_hwnd)

            if target == 0 or not _USER32.IsWindow(target):
                # 无窗口归属信息或句柄已失效时不误报遮挡
                return (False, top_root)

            if hit_hwnd:
                if self._related_windows(target, hit_hwnd):
                    return (False, top_root)
                # 关键：即使 GA_ROOTOWNER 相同（owned Toplevel 弹窗），只要 WindowFromPoint 直接命中
                # 的 HWND 与目标控件之间不存在严格父子祖先链关系，就判定被遮挡！
                return (True, top_root)

            # top_root == 0：该点未落在任何交互窗口上，比较目标根窗口关系
            tr = _USER32.GetAncestor(target, _GA_ROOTOWNER)
            target_root = int(tr) if tr else target
            if top_root != target_root:
                return (True, top_root)
            return (False, 0)
        except Exception:
            if not target:
                return (False, 0)
            try:
                if _USER32.IsWindow(target):
                    return (True, 0)
                return (False, 0)
            except Exception:
                # 连目标句柄活性都无法确认且 target 非零时同样保守按遮挡处理
                return (True, 0)


def build_occlusion_aware_text_table(
    elements: list[UIElement],
    occlusion_checker: WindowOcclusionChecker | None = None,
    max_rows: int = 40,
    check_top_n: int = 15,
) -> str:
    """生成 UIA 精简表，并对前 `check_top_n` 个可交互控件做 Z-Order 遮挡核验标注。"""
    checker = occlusion_checker if occlusion_checker is not None else WindowOcclusionChecker()
    lines: list[str] = []
    checked = 0
    for el in list(elements or [])[: max(0, int(max_rows))]:
        try:
            nm = (el.name or "").replace("\n", " ").replace("\r", " ").replace('"', "'").strip()
            if len(nm) > 40:
                nm = nm[:39] + "…"
            x1, y1, x2, y2 = el.bbox.to_list()
            line = f'#{el.index} [{el.control_type}] "{nm}" bbox=[{x1},{y1},{x2},{y2}] enabled={el.is_enabled}'
        except Exception:
            continue

        ct = _ct_norm(el.control_type)
        is_interactive = ct in _INTERACTIVE_CT and el.is_enabled
        if is_interactive and not el.is_offscreen and checked < max(0, int(check_top_n)):
            checked += 1
            try:
                occ, _ = checker.is_point_occluded(int(el.hwnd or 0), float(el.bbox.cx), float(el.bbox.cy))
            except Exception:
                occ = False
            if occ:
                line += " [OCCLUDED_BY_OTHER_WINDOW 不可直点] (提示：该控件被其它窗口或弹窗遮挡，应先关弹窗/激活窗口)"
        lines.append(line)
    return "\n".join(lines)


@dataclass
class AnchoredChange:
    change_bbox: BBox
    matched_elements: list[UIElement] = field(default_factory=list)
    confidence: float = 0.0
    has_uia_match: bool = False


class CrossModalAnchor:
    MATCH_THRESHOLD = 0.25

    @staticmethod
    def _pair_score(change: BBox, el: UIElement) -> float:
        inter_center = change.contains(el.bbox.cx, el.bbox.cy)
        change_in_el = el.bbox.contains(change.cx, change.cy)
        iou = change.iou(el.bbox)
        dist = math.hypot(change.cx - el.bbox.cx, change.cy - el.bbox.cy)
        ref = max(float(max(change.w, change.h)), float(max(el.bbox.w, el.bbox.h)), 32.0)
        prox = math.exp(-dist / ref)
        raw = (0.45 if inter_center else 0.0) + (0.30 if change_in_el else 0.0) + 0.35 * iou + 0.25 * prox
        return min(1.0, raw)

    @classmethod
    def match_changes_to_uia(
        cls,
        change_boxes: list[BBox],
        ui_elements: list[UIElement],
        max_matches_per_change: int = 2,
    ) -> list[AnchoredChange]:
        valid_els = [e for e in (ui_elements or []) if not e.is_offscreen and e.bbox is not None and e.bbox.area > 0]
        out: list[AnchoredChange] = []
        for cb in change_boxes or []:
            scored = [(cls._pair_score(cb, el), el) for el in valid_els]
            scored.sort(key=lambda t: -t[0])
            top = [(sc, el) for sc, el in scored[: max(0, int(max_matches_per_change))] if sc >= cls.MATCH_THRESHOLD]
            best_conf = float(scored[0][0]) if scored else 0.0
            if top:
                out.append(AnchoredChange(
                    change_bbox=cb,
                    matched_elements=[el for _, el in top],
                    confidence=min(1.0, best_conf),
                    has_uia_match=True,
                ))
            else:
                out.append(AnchoredChange(
                    change_bbox=cb,
                    matched_elements=[],
                    confidence=min(1.0, best_conf) if scored else 0.0,
                    has_uia_match=False,
                ))
        return out
