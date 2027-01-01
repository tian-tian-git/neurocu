"""语义与几何联合匹配器：防错配是核心。

打分分层（任务书规定）：
  1. 原文精确相等                -> 1.00
  2. 去空格/括号后缀等规范化后相等 -> 0.90
  3. 包含关系且长度差 <= 4 字     -> 0.75
  4. 字符重叠 Jaccard 按比例      -> 0.30 ~ 0.60
同义限定词冲突（发票/注册/收货、公司/个人、发货/退货、主账号/子账号…）：
  双方共享「地址/仓/账号」等主体词但限定词互斥时，分数硬压到 0.30（< 0.35）。
几何亲和分只在「同 label 多控件」且语义分已 >= 0.60 时辅助 +0.05~0.10，
  文本语义绝对主导，禁止纯靠距离最近选框。
一对一指派：回溯 + 上界剪枝，先最大化映射数量、再最大化总分；
  总分 < 0.60 的请求一律进 unmapped，绝不硬塞低分字段。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .models import FieldRequest, FormFieldControl

MIN_CONFIDENCE = 0.60          # 低于此分一律 unmapped
CONFLICT_CAP = 0.30            # 限定词冲突后的分数上限（< 0.35）
_EPS = 1e-9

# 常见限定词冲突组：同组内不同 token 互斥（双方都出现且无交集 => 冲突）。
QUALIFIER_CONFLICT_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("发票邮寄", "发票", "注册", "收货", "收件"),
    ("公司", "个人"),
    ("发货", "退货"),
    ("主账号", "子账号"),
    ("购方", "购买方", "销方", "销售方"),
    ("收款", "付款"),
    ("收件", "寄件"),
)

_PAREN_RE = re.compile(r"[（(][^（()）]*[)）]")
_WS_RE = re.compile(r"\s+")
_TRIM_CHARS = "*:：·•\u3000"


def normalize_text(text: str) -> str:
    """去括号附注、全部空白、必填星号/冒号等装饰字符。"""
    t = str(text or "")
    t = _PAREN_RE.sub("", t)
    t = _WS_RE.sub("", t)
    return t.strip(_TRIM_CHARS)


def _qualifier_tokens(text: str, group: Tuple[str, ...]) -> set:
    return {tok for tok in group if tok in text}


def has_qualifier_conflict(hint: str, target: str) -> bool:
    """hint 与控件文本在同一冲突组里各含不同限定词 => 冲突。

    仅单方出现限定词不算冲突（如 hint「地址」对 label「注册地址」），
    双方 token 有交集也不算（同限定词是强匹配信号）。
    """
    for group in QUALIFIER_CONFLICT_GROUPS:
        a = _qualifier_tokens(hint, group)
        b = _qualifier_tokens(target, group)
        if a and b and not (a & b):
            return True
    return False


def text_similarity(hint: str, target: str) -> Tuple[float, str]:
    """单个 hint 对单段控件文本的语义分（含冲突惩罚），返回 (score, 说明)。"""
    if not hint or not target:
        return 0.0, "空文本"
    if hint == target:
        return 1.0, "精确相等"
    nh, nt = normalize_text(hint), normalize_text(target)
    if not nh or not nt:
        return 0.0, "规范化后为空"
    if nh == nt:
        score, note = 0.90, "规范化后相等"
    elif (nh in nt or nt in nh) and abs(len(nh) - len(nt)) <= 4:
        score, note = 0.75, "包含且长度差<=4"
    else:
        sa, sb = set(nh), set(nt)
        jac = len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0
        score = 0.30 + 0.30 * jac if jac > 0 else 0.0
        note = f"字符重叠Jaccard={jac:.2f}"
    if has_qualifier_conflict(nh, nt):
        if score > CONFLICT_CAP:
            score = CONFLICT_CAP
            note += "；限定词冲突重罚"
        else:
            note += "；限定词冲突"
    return score, note


def _geometry_affinity(
    ctrl: FormFieldControl, labels: List[FormFieldControl]
) -> float:
    """控件相对同名 text_label 的合理距离加分（右侧 20–150px / 下方 5–40px）。

    距离越近加分越高：0.10（近端）线性降到 0.05（远端）。
    """
    best = 0.0
    cx, cy, cw, ch = (float(v) for v in ctrl.bbox)
    nlabel = normalize_text(ctrl.label)
    for lab in labels:
        if normalize_text(lab.label) != nlabel or not nlabel:
            continue
        lx, ly, lw, lh = (float(v) for v in lab.bbox)
        v_overlap = cy < ly + lh and ly < cy + ch
        h_overlap = cx < lx + lw and lx < cx + cw
        if v_overlap:
            gap = cx - (lx + lw)
            if 20.0 <= gap <= 150.0:
                best = max(best, 0.10 - 0.05 * (gap - 20.0) / 130.0)
        if h_overlap:
            gap = cy - (ly + lh)
            if 5.0 <= gap <= 40.0:
                best = max(best, 0.10 - 0.05 * (gap - 5.0) / 35.0)
    return best


def _pair_score(
    req: FieldRequest, ctrl: FormFieldControl
) -> Tuple[float, str]:
    """请求对控件的语义分：多 hint 取最高，label 与 placeholder 取最高。"""
    best, best_note = 0.0, "无有效hint"
    for hint in req.hints():
        for text, src in ((ctrl.label, "label"), (ctrl.placeholder, "placeholder")):
            s, note = text_similarity(hint, text)
            if s > best:
                best, best_note = s, f"{src}:{note}"
    return best, best_note


def _solve_assignment(
    order: List[str], edges: Dict[str, List[Tuple[float, str]]]
) -> Dict[str, Tuple[str, float]]:
    """回溯 + 上界剪枝的一对一指派：先最大化数量，再最大化总分。

    edges[key] 已按分数降序、仅含 >= MIN_CONFIDENCE 的候选。N 较小，确定性输出。
    """
    n = len(order)
    suffix_best = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        top = edges[order[i]][0][0] if edges[order[i]] else 0.0
        suffix_best[i] = suffix_best[i + 1] + top
    best = {"count": 0, "score": 0.0, "assign": {}}

    def dfs(i: int, used: set, count: int, total: float, assign: dict) -> None:
        opt_count = count + (n - i)
        if opt_count < best["count"]:
            return
        if opt_count == best["count"] and total + suffix_best[i] <= best["score"] + _EPS:
            return
        if i == n:
            if (count, total) > (best["count"], best["score"] + _EPS):
                best.update(count=count, score=total, assign=dict(assign))
            return
        key = order[i]
        for score, cid in edges[key]:
            if cid not in used:
                assign[key] = (cid, score)
                dfs(i + 1, used | {cid}, count + 1, total + score, assign)
                del assign[key]
        dfs(i + 1, used, count, total, assign)

    dfs(0, set(), 0, 0.0, {})
    return best["assign"]


def build_mapping(
    requests: List[FieldRequest], controls: List[FormFieldControl]
) -> dict:
    """生成一对一高置信度映射。输出 {mapped, unmapped, unused_controls}。"""
    keys = [r.key for r in requests]
    if len(keys) != len(set(keys)):
        raise ValueError("FieldRequest.key 重复，无法建立一对一映射")
    ids = [c.control_id for c in controls]
    if len(ids) != len(set(ids)):
        raise ValueError("FormFieldControl.control_id 重复")

    candidates = [c for c in controls if c.is_fillable()]
    labels = [c for c in controls if c.role == "text_label" and c.is_visible]
    # 同 label 多控件时才启用几何辅助
    label_counts: Dict[str, int] = {}
    for c in candidates:
        nl = normalize_text(c.label)
        label_counts[nl] = label_counts.get(nl, 0) + 1

    pair_best: Dict[str, Tuple[float, str, str]] = {}  # key -> (raw语义分, ctrl_id, note)
    edges: Dict[str, List[Tuple[float, str]]] = {}
    notes: Dict[Tuple[str, str], str] = {}
    for req in requests:
        scored: List[Tuple[float, str]] = []
        raw_top = (0.0, "", "无候选")
        for ctrl in candidates:
            sem, note = _pair_score(req, ctrl)
            if sem > raw_top[0]:
                raw_top = (sem, ctrl.control_id, note)
            geo = 0.0
            # 语义绝对主导：仅当语义已达标且同 label 多控件时给几何辅助分
            if (
                sem >= MIN_CONFIDENCE - _EPS
                and label_counts.get(normalize_text(ctrl.label), 0) >= 2
            ):
                geo = _geometry_affinity(ctrl, labels)
            total = sem + geo  # 不封顶 1.0：同 label 多控件时几何分用于打破语义平局
            notes[(req.key, ctrl.control_id)] = (
                f"语义{sem:.2f}（{note}）" + (f"+几何{geo:.3f}" if geo > 0 else "")
            )
            if total >= MIN_CONFIDENCE - _EPS:
                scored.append((total, ctrl.control_id))
        scored.sort(key=lambda t: (-t[0], t[1]))
        edges[req.key] = scored
        pair_best[req.key] = raw_top

    order = sorted(
        (r.key for r in requests if edges[r.key]),
        key=lambda k: (len(edges[k]), k),
    )
    assigned = _solve_assignment(order, edges)

    mapped, unmapped = [], []
    used_ids = set()
    for req in requests:  # 保持请求原始顺序，输出确定性
        if req.key in assigned:
            cid, score = assigned[req.key]
            used_ids.add(cid)
            mapped.append(
                {
                    "key": req.key,
                    "control_id": cid,
                    "score": round(score, 4),
                    "reason": notes[(req.key, cid)],
                }
            )
        else:
            if not candidates:
                reason = "未找到可填写控件，需人工确认"
            elif not edges[req.key]:
                top, top_cid, _ = pair_best[req.key]
                reason = (
                    f"未找到高置信度字段，需人工确认（最高分 {top:.2f} < {MIN_CONFIDENCE:.2f}"
                    + (f"，最近候选 {top_cid}" if top_cid else "")
                    + "）"
                )
            else:
                reason = "候选控件已被其他字段占用，需人工确认"
            unmapped.append({"key": req.key, "reason": reason})

    unused = [c.control_id for c in candidates if c.control_id not in used_ids]
    return {"mapped": mapped, "unmapped": unmapped, "unused_controls": unused}