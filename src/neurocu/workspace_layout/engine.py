# -*- coding: utf-8 -*-
"""工作区编排引擎：布局匹配、显示器回退、级联 reflow、安全移动计划、失联诊断。

纯确定性：相同输入必得相同输出；不触碰真实鼠标键盘 / 系统 API / 网络。
"""
from __future__ import annotations

import re

from .geometry import (
    center_of,
    clamp_to_work_area,
    contains,
    distance_between_centers,
    intersect_area,
    intersect_rect,
    ratio_rect,
    rect_area,
    rects_within_tolerance,
)
from .models import LayoutProfile, MonitorInfo, SlotSpec, WindowInfo

# 系统桌面 / 工具窗口排除表（小写比较）
EXCLUDED_PROCESS_NAMES = {
    "dwm.exe",
    "shellexperiencehost.exe",
    "searchhost.exe",
    "startmenuexperiencehost.exe",
    "textinputhost.exe",
    "applicationframehost.exe",
    "lockapp.exe",
}
EXCLUDED_CLASS_NAMES = {
    "progman",
    "workerw",
    "shell_traywnd",
    "shell_secondarytraywnd",
    "windows.ui.core.corewindow",
    "ime",
    "msctfime ui",
    "tooltips_class32",
    "notifyiconoverflowclass",
}
EXCLUDED_TITLES = {"program manager"}

TITLEBAR_STRIP_H = 32  # 诊断用标题条高度（像素）
CASCADE_STEP_PX = 40   # 级联偏移步长


def is_tool_window(win: WindowInfo) -> bool:
    """是否系统桌面/工具窗口（不应被编排）。"""
    if win.process_name.lower() in EXCLUDED_PROCESS_NAMES:
        return True
    if win.class_name.lower() in EXCLUDED_CLASS_NAMES:
        return True
    if win.title.strip().lower() in EXCLUDED_TITLES:
        return True
    return False


def _topology_sorted(monitors: list) -> list:
    """拓扑顺序：从左到右、从上到下（负 x 副屏排最前），同位按 ID。"""
    return sorted(monitors, key=lambda m: (m.rect[0], m.rect[1], m.monitor_id))


def _validate_inputs(profile, monitors, windows, move_tolerance_px, unmatched_policy, move_mode):
    if not isinstance(profile, LayoutProfile):
        raise ValueError(f"profile 必须为 LayoutProfile: {type(profile).__name__}")
    if not isinstance(monitors, (list, tuple)):
        raise ValueError("monitors 必须为列表")
    if not isinstance(windows, (list, tuple)):
        raise ValueError("windows 必须为列表")
    for m in monitors:
        if not isinstance(m, MonitorInfo):
            raise ValueError(f"monitors 元素必须为 MonitorInfo: {m!r}")
    for w in windows:
        if not isinstance(w, WindowInfo):
            raise ValueError(f"windows 元素必须为 WindowInfo: {w!r}")
    if isinstance(move_tolerance_px, bool) or not isinstance(move_tolerance_px, int) or move_tolerance_px < 0:
        raise ValueError(f"move_tolerance_px 必须为非负整数: {move_tolerance_px!r}")
    if unmatched_policy not in ("untouched", "reflow_free_space"):
        raise ValueError(f"unmatched_policy 非法: {unmatched_policy!r}")
    if move_mode not in ("position_and_size", "position_only"):
        raise ValueError(f"move_mode 非法: {move_mode!r}")
    mids = [m.monitor_id for m in monitors]
    if len(mids) != len(set(mids)):
        raise ValueError(f"monitor_id 重复: {mids}")
    wids = [w.window_id for w in windows]
    if len(wids) != len(set(wids)):
        raise ValueError(f"window_id 重复: {wids}")


def _resolve_monitor(slot: SlotSpec, monitors: list, warnings: list):
    """解析槽位目标显示器。返回 (monitor, fallback: bool)。"""
    topo = _topology_sorted(monitors)
    primary = next((m for m in monitors if m.is_primary), None)
    fallback_target = primary if primary is not None else topo[0]
    match = slot.monitor_match
    by = match["by"]
    if by == "primary":
        if primary is not None:
            return primary, False
        warnings.append(f"槽位 {slot.slot_id}: 无主屏标记，按拓扑顺序回退到 {fallback_target.monitor_id}")
        return fallback_target, True
    if by == "monitor_id":
        want = match["value"]
        hit = next((m for m in monitors if m.monitor_id == want), None)
        if hit is not None:
            return hit, False
        warnings.append(
            f"槽位 {slot.slot_id}: 显示器 {want} 不在线，回退到 "
            f"{'主屏' if primary is not None else '拓扑首屏'} {fallback_target.monitor_id}"
        )
        return fallback_target, True
    # by == "index"
    idx = match["value"]
    if idx < len(topo):
        return topo[idx], False
    warnings.append(
        f"槽位 {slot.slot_id}: 显示器索引 {idx} 超出在线数量 {len(topo)}，回退到 "
        f"{'主屏' if primary is not None else '拓扑首屏'} {fallback_target.monitor_id}"
    )
    return fallback_target, True


def _subtract_rect(region: list, occupied: list) -> list:
    """从 region 中挖掉 occupied，返回剩余极大矩形（最多 4 块）。"""
    inter = intersect_rect(region, occupied)
    if inter is None:
        return [list(region)]
    rx, ry, rw, rh = region
    ix, iy, iw, ih = inter
    parts = []
    if ix > rx:  # 左条
        parts.append([rx, ry, ix - rx, rh])
    if ix + iw < rx + rw:  # 右条
        parts.append([ix + iw, ry, rx + rw - (ix + iw), rh])
    if iy > ry:  # 上条
        parts.append([rx, ry, rw, iy - ry])
    if iy + ih < ry + rh:  # 下条
        parts.append([rx, iy + ih, rw, ry + rh - (iy + ih)])
    return [p for p in parts if rect_area(p) > 0]


def _free_regions(work_area: list, placed: list) -> list:
    """work_area 减去所有 placed 后的极大空闲矩形列表。"""
    regions = [list(work_area)]
    for occ in placed:
        nxt = []
        for reg in regions:
            nxt.extend(_subtract_rect(reg, occ))
        regions = nxt
    # 去重 + 去掉被其它块完全包含的小块
    uniq = []
    for r in regions:
        if r not in uniq:
            uniq.append(r)
    maximal = [r for r in uniq if not any(r != o and contains(o, r) for o in uniq)]
    return maximal


def _fit_into_region(desired: list, region: list, ratio: list) -> list:
    """把 desired 尺寸（必要时收缩）放进 region，按槽位比例偏好对齐方位。"""
    dw, dh = desired[2], desired[3]
    rx0, ry0, rw0, rh0 = region
    tw, th = min(dw, rw0), min(dh, rh0)
    rx, ry = ratio[0], ratio[1]
    if rx <= 0.25:
        x = rx0
    elif rx >= 0.75:
        x = rx0 + rw0 - tw
    else:
        x = rx0 + (rw0 - tw) // 2
    if ry <= 0.25:
        y = ry0
    elif ry >= 0.75:
        y = ry0 + rh0 - th
    else:
        y = ry0 + (rh0 - th) // 2
    return clamp_to_work_area([x, y, tw, th], region)


def _reflow_target(desired: list, ratio: list, work_area: list, placed: list, remaining: int):
    """为冲突的回退槽位在空闲区域找位置。

    remaining 为含本槽位在内仍待安置的冲突槽位数：>1 时把最大空闲块
    沿长轴对半切，本槽位取前一半（保持级联顺序），后一半留给后续槽位。
    返回 (rect, note)；无空闲区域时返回 (None, None)。
    """
    regions = _free_regions(work_area, placed)
    if not regions:
        return None, None
    region = max(regions, key=lambda r: (rect_area(r), -r[1], -r[0]))
    note = None
    if remaining > 1:
        x, y, w, h = region
        if w >= h:
            region = [x, y, max(1, w // 2), h]
        else:
            region = [x, y, w, max(1, h // 2)]
        note = "级联切分空闲区域"
    rect = _fit_into_region(desired, region, ratio)
    if rect[2] < desired[2] or rect[3] < desired[3]:
        note = (note + "，" if note else "") + "收缩到空闲区域尺寸"
    return rect, note


def _window_matches(slot: SlotSpec, win: WindowInfo, compiled: dict) -> bool:
    """单窗口匹配判定（正则已预编译，键为 slot_id）。"""
    names = {n.lower() for n in slot.app_match["process_names"]}
    if win.process_name.lower() not in names:
        return False
    pat = compiled.get(slot.slot_id)
    return pat is None or pat.search(win.title) is not None


def _effective_target(base_target: list, win: WindowInfo, work_area: list, move_mode: str) -> list:
    """position_only 模式保留窗口当前尺寸，只取目标位置。"""
    if move_mode == "position_and_size":
        return list(base_target)
    return clamp_to_work_area(
        [base_target[0], base_target[1], win.rect[2], win.rect[3]], work_area
    )


def _emit_window_actions(actions: list, win: WindowInfo, target: list, monitor_id: str,
                         slot: SlotSpec, tol: int) -> bool:
    """按安全顺序生成动作：restore -> unmaximize -> move。返回是否跳过移动。"""
    in_place = rects_within_tolerance(win.rect, target, tol)
    if in_place and not win.is_minimized and not win.is_maximized:
        return True  # 已在目标位 ±tol，跳过避免闪烁
    if win.is_minimized:
        actions.append({"op": "restore", "window_id": win.window_id})
    if win.is_maximized and not slot.is_fullscreen_ratio:
        actions.append({"op": "unmaximize", "window_id": win.window_id})
    actions.append({
        "op": "move",
        "window_id": win.window_id,
        "target_rect": list(target),
        "monitor_id": monitor_id,
    })
    return False


class WorkspaceOrchestrator:
    """确定性工作区编排器（无状态，可复用）。"""

    def plan(self, profile: LayoutProfile, monitors: list, windows: list,
             move_tolerance_px: int = 3, unmatched_policy: str = "untouched",
             move_mode: str = "position_and_size") -> dict:
        _validate_inputs(profile, monitors, windows, move_tolerance_px, unmatched_policy, move_mode)
        warnings: list = []
        actions: list = []
        assignments: list = []
        unassigned: list = []
        untouched: list = []

        # 1) 过滤不可见 / 系统工具窗口
        eligible = []
        filtered_ids = []
        for w in windows:
            if not w.is_visible or is_tool_window(w):
                filtered_ids.append(w.window_id)
                continue
            eligible.append(w)
        if filtered_ids:
            warnings.append(f"已过滤不可见/系统工具窗口: {', '.join(filtered_ids)}")

        if not monitors:
            for s in profile.slots:
                unassigned.append({"slot_id": s.slot_id, "reason": "无在线显示器"})
            warnings.append("无在线显示器，无法生成移动计划")
            return {
                "ok": False, "actions": [], "slot_assignments": [],
                "unassigned_slots": unassigned,
                "untouched_windows": [w.window_id for w in eligible],
                "warnings": warnings,
            }

        # 2) 逐槽位解析显示器（含离线回退）
        resolved = []  # (slot, monitor, fallback)
        for s in profile.slots:
            mon, fb = _resolve_monitor(s, monitors, warnings)
            resolved.append((s, mon, fb))

        # 3) 候选与全局贪心分配：标题正则得分优先，其次中心距离近
        compiled = {
            s.slot_id: (re.compile(s.app_match["title_regex"])
                        if s.app_match.get("title_regex") is not None else None)
            for s, _m, _f in resolved
        }
        pairs = []
        for si, (s, mon, fb) in enumerate(resolved):
            base = clamp_to_work_area(
                ratio_rect(mon.work_area, s.rect_ratio), mon.work_area
            )
            score = 1 if s.app_match.get("title_regex") is not None else 0
            for wi, w in enumerate(eligible):
                if not _window_matches(s, w, compiled):
                    continue
                dist = distance_between_centers(w.rect, base)
                pairs.append((-score, dist, si, wi))
        pairs.sort()
        slot_win = {}
        used_windows = set()
        for neg_score, dist, si, wi in pairs:
            if si in slot_win or wi in used_windows:
                continue
            slot_win[si] = wi
            used_windows.add(wi)

        # 4) 目标矩形：非回退槽位先落位；回退槽位冲突时级联 reflow 到空闲区域
        placed_by_monitor = {}
        for si, (s, mon, fb) in enumerate(resolved):
            if si in slot_win and not fb:
                base = clamp_to_work_area(ratio_rect(mon.work_area, s.rect_ratio), mon.work_area)
                placed_by_monitor.setdefault(mon.monitor_id, []).append(base)

        pending_fallback = []
        final_targets = {}
        for si, (s, mon, fb) in enumerate(resolved):
            if si not in slot_win:
                continue
            base = clamp_to_work_area(ratio_rect(mon.work_area, s.rect_ratio), mon.work_area)
            if not fb:
                final_targets[si] = base
                continue
            placed = placed_by_monitor.setdefault(mon.monitor_id, [])
            if all(intersect_area(base, p) == 0 for p in placed):
                final_targets[si] = base
                placed.append(base)
            else:
                pending_fallback.append((si, s, mon, base))

        # 冲突回退槽位按原布局阅读顺序（先上后下、先左后右）级联安置
        pending_fallback.sort(key=lambda t: (t[3][1], t[3][0], t[0]))
        for k, (si, s, mon, base) in enumerate(pending_fallback):
            placed = placed_by_monitor[mon.monitor_id]
            remaining = len(pending_fallback) - k
            rect, note = _reflow_target(base, s.rect_ratio, mon.work_area, placed, remaining)
            if rect is None:
                # 无空闲区域：级联偏移兜底（钳制保证不越界），并给出警告
                cx, cy = center_of(mon.work_area)
                w, h = base[2], base[3]
                off = CASCADE_STEP_PX * (k + 1)
                rect = clamp_to_work_area(
                    [int(cx - w / 2) + off, int(cy - h / 2) + off, w, h], mon.work_area
                )
                warnings.append(f"槽位 {s.slot_id}: 回退后无空闲区域，级联偏移放置（可能与既有窗口重叠）")
            else:
                if note:
                    warnings.append(f"槽位 {s.slot_id}: 回退 reflow {note}")
                placed.append(rect)
            final_targets[si] = rect

        # 5) 生成动作与 assignment 输出
        assigned_window_ids = set()
        for si, (s, mon, fb) in enumerate(resolved):
            if si not in slot_win:
                unassigned.append({"slot_id": s.slot_id, "reason": "无匹配窗口"})
                continue
            w = eligible[slot_win[si]]
            assigned_window_ids.add(w.window_id)
            target = _effective_target(final_targets[si], w, mon.work_area, move_mode)
            skipped = _emit_window_actions(actions, w, target, mon.monitor_id, s, move_tolerance_px)
            if skipped:
                warnings.append(f"槽位 {s.slot_id}: 窗口 {w.window_id} 已在目标位 ±{move_tolerance_px}px，跳过移动")
            assignments.append({
                "slot_id": s.slot_id,
                "window_id": w.window_id,
                "target_rect": list(target),
                "monitor_id": mon.monitor_id,
                "fallback_monitor": fb,
                "monitor_fallback": fb,  # 任务书第 29 行别名，两者同值
            })

        # 6) 未匹配窗口：默认不动；可选 reflow_free_space 把挡位窗口挪到空闲区
        all_targets = [a["target_rect"] for a in assignments]
        for wi, w in enumerate(eligible):
            if w.window_id in assigned_window_ids:
                continue
            if unmatched_policy == "reflow_free_space":
                blockers = [t for t in all_targets if intersect_area(w.rect, t) > 0]
                if blockers:
                    # 找到第一个被挡目标所在显示器，把窗口挪到该屏空闲区
                    mid = None
                    for a in assignments:
                        if intersect_area(w.rect, a["target_rect"]) > 0:
                            mid = a["monitor_id"]
                            break
                    mon = next(m for m in monitors if m.monitor_id == mid)
                    placed = [t for t in all_targets
                              if intersect_area(t, mon.work_area) > 0]
                    rect, _note = _reflow_target(w.rect, [0, 0, 1, 1], mon.work_area, placed, 1)
                    if rect is not None:
                        target = _effective_target(rect, w, mon.work_area, move_mode)
                        _emit_window_actions(actions, w, target, mon.monitor_id,
                                             _NONFULLSCREEN_SLOT, move_tolerance_px)
                        all_targets.append(target)
                        warnings.append(f"未匹配窗口 {w.window_id} 挡住槽位，已按策略挪到空闲区域")
                        continue
            untouched.append(w.window_id)

        return {
            "ok": True,
            "actions": actions,
            "slot_assignments": assignments,
            "unassigned_slots": unassigned,
            "untouched_windows": untouched,
            "warnings": warnings,
        }


# reflow_free_space 策略挪动未匹配窗口时使用非全屏哨兵：
# 若该窗口恰好最大化，仍先 unmaximize 再移，保证移动有效。
class _NonFullscreenSentinel:
    is_fullscreen_ratio = False


_NONFULLSCREEN_SLOT = _NonFullscreenSentinel()


def monitor_change_audit(monitors: list, windows: list) -> list:
    """失联窗口诊断：找出完全落在所有在线工作区之外、或标题条不可见的窗口。

    返回 [{"window_id","title","reason","current_rect","suggested_rect","monitor_id"}]，
    suggested_rect 为拉回主屏（无主屏标记则拓扑首屏）中心并级联偏移后的安全矩形。
    最小化窗口（坐标为占位值）与不可见/工具窗口不参与诊断。
    """
    if not isinstance(monitors, (list, tuple)) or not isinstance(windows, (list, tuple)):
        raise ValueError("monitors/windows 必须为列表")
    for m in monitors:
        if not isinstance(m, MonitorInfo):
            raise ValueError(f"monitors 元素必须为 MonitorInfo: {m!r}")
    for w in windows:
        if not isinstance(w, WindowInfo):
            raise ValueError(f"windows 元素必须为 WindowInfo: {w!r}")

    work_areas = [m.work_area for m in monitors]
    primary = next((m for m in monitors if m.is_primary), None)
    if primary is None and monitors:
        primary = _topology_sorted(monitors)[0]

    lost = []
    for w in windows:
        if not w.is_visible or w.is_minimized or is_tool_window(w):
            continue
        total_vis = sum(intersect_area(w.rect, wa) for wa in work_areas)
        x, y, ww, wh = w.rect
        titlebar = [x, y, ww, min(wh, TITLEBAR_STRIP_H)]
        titlebar_vis = sum(intersect_area(titlebar, wa) for wa in work_areas)
        if not work_areas or total_vis == 0:
            reason = "fully_offscreen"
        elif titlebar_vis == 0:
            reason = "titlebar_offscreen"
        else:
            continue
        if primary is None:
            lost.append({
                "window_id": w.window_id, "title": w.title, "reason": reason,
                "current_rect": list(w.rect), "suggested_rect": None, "monitor_id": None,
            })
            continue
        wa = primary.work_area
        idx = len(lost)
        cx, cy = center_of(wa)
        off = CASCADE_STEP_PX * idx
        suggested = clamp_to_work_area(
            [int(cx - w.rect[2] / 2) + off, int(cy - w.rect[3] / 2) + off,
             w.rect[2], w.rect[3]],
            wa,
        )
        lost.append({
            "window_id": w.window_id, "title": w.title, "reason": reason,
            "current_rect": list(w.rect), "suggested_rect": suggested,
            "monitor_id": primary.monitor_id,
        })
    return lost
