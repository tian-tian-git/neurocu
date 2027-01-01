"""skill_distiller.resolver — 参数化回放时的多策略定位器解析器。

纯列表匹配、零模型、不依赖任何 Windows API / 浏览器：输入当前界面控件
快照列表，按 spec.locators 优先级依次尝试。安全红线：
- 同名同 role 多命中且无法唯一消歧时，返回 found=False + ambiguous=True，
  绝不盲点第一个（例如每行都有的「删除」按钮）。
- 裸 bbox 坐标兜底只有在当前屏幕尺寸与录制完全一致时才允许。
- visible=False 的控件一律不参与匹配。
"""
from __future__ import annotations

import unicodedata

from .schema import ElementSnapshot, LocatorSpec

# 各策略基础分（越高越稳定）。
_BASE_SCORE = {"automation_id": 1.0, "role_and_name": 0.9, "role_and_path": 0.8, "relative_text_anchor": 0.7}
_FALLBACK_SCORE = 0.1
_GEOM_TOL = 2.0  # 几何相邻判定容差（像素）


def _norm(text):
    if not isinstance(text, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def _as_snapshot(c):
    return c if isinstance(c, ElementSnapshot) else ElementSnapshot.from_dict(c)


def _result(found=False, bbox=None, matched_by=None, ambiguous_count=0, score=0.0, reason="", ambiguous=False):
    return {"found": found, "bbox": list(bbox) if bbox is not None else None,
            "matched_by": matched_by, "ambiguous_count": ambiguous_count,
            "score": score, "reason": reason, "ambiguous": ambiguous}


def _ancestor_entry_match(spec_entry, ctrl_entry):
    if _norm(spec_entry.get("role")) != _norm(ctrl_entry.get("role")):
        return False
    sname = _norm(spec_entry.get("name", ""))
    if sname and sname != _norm(ctrl_entry.get("name", "")):
        return False
    sid = spec_entry.get("automation_id")
    if sid is not None and sid != ctrl_entry.get("automation_id"):
        return False
    return True


def _path_match(spec_path, ctrl_ancestors):
    """祖先链有序子序列匹配；返回 (是否匹配, 是否严格前缀对齐)。

    允许当前界面在祖先链中插入额外动态层（子序列），但顺序必须一致。
    """
    if len(ctrl_ancestors) < len(spec_path):
        return False, False
    positions = []
    ci = 0
    for entry in spec_path:
        while ci < len(ctrl_ancestors) and not _ancestor_entry_match(entry, ctrl_ancestors[ci]):
            ci += 1
        if ci >= len(ctrl_ancestors):
            return False, False
        positions.append(ci)
        ci += 1
    prefix = positions == list(range(len(spec_path)))
    return True, prefix


def _pick_unique_or_top(candidates):
    """candidates: [(score, snapshot)]。唯一命中或严格最高分才返回；平分→歧义。"""
    if not candidates:
        return None, 0
    if len(candidates) == 1:
        return candidates[0], 1
    candidates = sorted(candidates, key=lambda t: -t[0])
    if candidates[0][0] > candidates[1][0]:
        return candidates[0], 1
    top = candidates[0][0]
    tied = sum(1 for s, _ in candidates if s == top)
    return None, tied


def _match_automation_id(loc, controls):
    hits = [c for c in controls if c.automation_id is not None and c.automation_id == loc["value"]]
    return [(1.0, c) for c in hits]


def _match_role_and_name(loc, controls):
    role, name = _norm(loc["role"]), _norm(loc["name"])
    hits = [c for c in controls if _norm(c.role) == role and _norm(c.name) == name]
    return [(_BASE_SCORE["role_and_name"], c) for c in hits]


def _match_role_and_path(loc, controls):
    role = _norm(loc["role"])
    name = _norm(loc.get("name", ""))
    out = []
    for c in controls:
        if _norm(c.role) != role:
            continue
        if name and _norm(c.name) != name:
            continue
        ok, prefix = _path_match(loc["path"], c.ancestors)
        if not ok:
            continue
        score = _BASE_SCORE["role_and_path"] + (0.05 if prefix else 0.0)
        si = loc.get("sibling_index")
        if si is not None:
            if c.sibling_index != si:
                continue
            score += 0.02
        out.append((score, c))
    return out


def _geom_ok(direction, anchor_bbox, cand_bbox):
    ax, ay, aw, ah = anchor_bbox
    cx, cy, cw, ch = cand_bbox
    if direction == "below":
        if cy < ay + ah - _GEOM_TOL or not (cx < ax + aw and cx + cw > ax):
            return None
        return cy - (ay + ah)
    if direction == "above":
        if cy + ch > ay + _GEOM_TOL or not (cx < ax + aw and cx + cw > ax):
            return None
        return ay - (cy + ch)
    if direction == "right":
        if cx < ax + aw - _GEOM_TOL or not (cy < ay + ah and cy + ch > ay):
            return None
        return cx - (ax + aw)
    if direction == "left":
        if cx + cw > ax + _GEOM_TOL or not (cy < ay + ah and cy + ch > ay):
            return None
        return ax - (cx + cw)
    return None


def _match_relative_anchor(loc, controls):
    anchor_name = _norm(loc["anchor"])
    anchors = [c for c in controls if _norm(c.name) == anchor_name and c.bbox is not None]
    if not anchors:
        return []
    if len(anchors) > 1:
        # 锚点本身多义 → 该策略拒绝（返回平分候选触发歧义）。
        return [(_BASE_SCORE["relative_text_anchor"], a) for a in anchors]
    anchor = anchors[0]
    role = _norm(loc["role"]) if loc.get("role") else None
    out = []
    for c in controls:
        if c is anchor or c.bbox is None:
            continue
        if role is not None and _norm(c.role) != role:
            continue
        dist = _geom_ok(loc["offset_dir"], anchor.bbox, c.bbox)
        if dist is None:
            continue
        score = _BASE_SCORE["relative_text_anchor"] - min(max(dist, 0.0), 1000.0) / 10000.0
        out.append((score, c))
    return out


_MATCHERS = {
    "automation_id": _match_automation_id,
    "role_and_name": _match_role_and_name,
    "role_and_path": _match_role_and_path,
    "relative_text_anchor": _match_relative_anchor,
}


def resolve_locator(spec, current_screen_controls, screen_size=(1920, 1080)):
    """按优先级解析定位器；多义歧义拒绝盲选，坐标兜底仅限同分辨率。"""
    spec = spec if isinstance(spec, LocatorSpec) else LocatorSpec.from_dict(spec)
    controls = [_as_snapshot(c) for c in current_screen_controls]
    controls = [c for c in controls if c.visible]
    screen_size = tuple(screen_size)

    reasons = []
    worst_ambiguous = 0
    for loc in spec.locators:
        kind = loc["kind"]
        candidates = _MATCHERS[kind](loc, controls)
        picked, tied = _pick_unique_or_top(candidates)
        if picked is not None:
            score, ctrl = picked
            return _result(found=True, bbox=ctrl.bbox, matched_by=kind, ambiguous_count=1,
                           score=round(score, 6), reason=f"{kind} 唯一命中或明确最高分")
        if tied > 1:
            worst_ambiguous = max(worst_ambiguous, tied)
            reasons.append(f"{kind} 命中 {tied} 个无法唯一消歧，拒绝盲选")
        else:
            reasons.append(f"{kind} 无命中")

    fb = spec.fallback
    if fb is not None:
        if worst_ambiguous > 1:
            # 安全红线：高优先级策略已报多义歧义时，禁止用旧坐标盲点其中一个。
            reasons.append("坐标兜底被拒绝：存在多义歧义，禁止用旧坐标盲点")
        else:
            recorded = tuple(spec.recorded_screen_size) if spec.recorded_screen_size else None
            if recorded is not None and recorded == screen_size:
                return _result(found=True, bbox=fb["bbox"], matched_by="bbox_fallback",
                               ambiguous_count=1, score=_FALLBACK_SCORE,
                               reason="全部锚点策略失效，屏幕尺寸与录制一致，允许最低优先级坐标兜底")
            reasons.append(f"坐标兜底被拒绝：当前屏幕 {screen_size} 与录制 {recorded} 不一致")

    if worst_ambiguous > 1:
        return _result(found=False, ambiguous_count=worst_ambiguous, ambiguous=True,
                       reason="；".join(reasons))
    return _result(found=False, ambiguous_count=0, reason="；".join(reasons) or "无任何定位策略")
