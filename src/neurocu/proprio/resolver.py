# -*- coding: utf-8 -*-
"""TargetRef 目标解析器：index / automation_id / name / text / point / bbox / runtime_id 解析与孪生消歧。"""
from __future__ import annotations

import math
from collections import OrderedDict
import re
from dataclasses import dataclass, field
from typing import Any

from neurocu.contracts import BBox, Point, TargetRef, UIElement

AMBIGUITY_GAP = 0.12
AMBIGUOUS_CONF_CAP = 0.74
FUZZY_SIM_MIN = 0.6


@dataclass
class TargetResolution:
    found: bool
    point: Point | None = None
    bbox: BBox | None = None
    element: UIElement | None = None
    confidence: float = 0.0
    ambiguous: bool = False
    candidates: list[UIElement] = field(default_factory=list)
    reason: str = ""


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", (text or "")).lower()


def _levenshtein_sim(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if abs(len(a) - len(b)) / max(len(a), len(b)) > (1.0 - FUZZY_SIM_MIN):
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    dist = prev[-1]
    return 1.0 - dist / float(max(len(a), len(b)))


def _tokens(text: str) -> list[str]:
    parts = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", (text or "").lower())
    out: list[str] = []
    for p in parts:
        if p.isascii():
            out.append(p)
        elif len(p) == 1:
            out.append(p)
        elif len(p) == 2:
            out.append(p)
        else:
            out.append(p)
            for i in range(len(p) - 1):
                out.append(p[i : i + 2])
    return list(dict.fromkeys(out))


def _jaccard(a: str, b: str) -> float:
    ta, tb = set(_tokens(a)), set(_tokens(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def _context_score(context_hint: str, parent_chain: tuple[str, ...]) -> float:
    hint = str(context_hint or "").strip()
    if not hint or not parent_chain:
        return 0.0
    hint_c = _compact(hint)
    toks = _tokens(hint)
    best = 0.0
    for anc in parent_chain:
        if not anc:
            continue
        anc_c = _compact(anc)
        if hint_c and hint_c in anc_c:
            best = max(best, 1.0)
            continue
        if toks:
            anc_l = anc.lower()
            hits = sum(1 for t in toks if t in anc_l)
            frac = hits / float(len(toks))
            best = max(best, frac * 0.85)
    return min(1.0, best)


class TargetResolver:
    """目标解析器：内建可失效的精确名称哈希索引缓存（仅缓存「名称->位置」，不缓存解析结果）。

    缓存正确性约定：
    - 指纹为当前传入列表的原始名称元组 ``(el.name for el in elements)``，列表增删/重排或元素名原地修改都会改变指纹；
    - 缓存值只存「归一化名称 -> 原列表位置元组」，查询时用当前列表位置实时取元素对象，bbox/enabled/offscreen/parent_chain/context_hint
      均在每次调用实时读取，任何字段原地修改都会立即反映到结果中；
    - 仅当精确层（exact_pool）非空时走索引直返（原算法也是非空精确层直接 return），子串/模糊层保持原全量扫描逻辑不变，
      从而保证命中列表内容与顺序、分数、歧义判定与原暴力扫描 100% 一致。
    """

    def __init__(self, index_cache_size: int = 8) -> None:
        self._index_cache_size = max(1, int(index_cache_size))
        self._exact_index_cache: "OrderedDict[tuple, dict[str, tuple[int, ...]]]" = OrderedDict()
        self.exact_index_stats = {"hits": 0, "misses": 0, "builds": 0}

    def clear_cache(self) -> None:
        self._exact_index_cache.clear()

    def _exact_positions_index(self, elements: list[UIElement]) -> dict[str, tuple[int, ...]]:
        names_fp = tuple((getattr(el, "name", None) or "") for el in elements)
        cache = self._exact_index_cache
        if names_fp in cache:
            cache.move_to_end(names_fp, last=False)
            self.exact_index_stats["hits"] += 1
            return cache[names_fp]
        buckets: dict[str, list[int]] = {}
        for pos, el in enumerate(elements):
            nm = (getattr(el, "name", None) or "").strip()
            if nm:
                buckets.setdefault(nm.lower(), []).append(pos)
        index_map = {k: tuple(v) for k, v in buckets.items()}
        cache[names_fp] = index_map
        cache.move_to_end(names_fp, last=False)
        while len(cache) > self._index_cache_size:
            cache.popitem(last=False)
        self.exact_index_stats["misses"] += 1
        self.exact_index_stats["builds"] += 1
        return index_map

    def resolve_target(self, target: TargetRef, elements: list[UIElement] | None = None) -> TargetResolution:
        return self.resolve(target, elements or [])

    def resolve(self, target: TargetRef, elements: list[UIElement]) -> TargetResolution:
        if target is None:
            return TargetResolution(found=False, reason="null_target")
        by = str(target.by or "").strip().lower()
        elements = list(elements or [])

        if by == "index":
            return self._by_index(target, elements)
        if by == "automation_id":
            return self._by_automation_id(target, elements)
        if by in ("name", "text"):
            return self._by_name_or_text(target, elements, by)
        if by == "point":
            return self._by_point(target)
        if by == "bbox":
            return self._by_bbox(target, elements)
        if by == "runtime_id":
            return self._by_runtime_id(target, elements)
        return TargetResolution(found=False, reason=f"unsupported_by:{by}")

    def _apply_element_guards(
        self, res: TargetResolution, el: UIElement, score: float
    ) -> TargetResolution:
        reasons = [res.reason]
        conf = float(score)
        if not el.is_enabled:
            conf = min(conf, 0.15)
            reasons.append("disabled")
        if el.is_offscreen:
            conf = min(conf, 0.30)
            reasons.append("offscreen")
        res.confidence = round(max(0.0, min(1.0, conf)), 4)
        res.reason = "|".join(r for r in reasons if r)
        return res

    def _by_index(self, target: TargetRef, elements: list[UIElement]) -> TargetResolution:
        raw = target.value
        if isinstance(raw, bool):
            return TargetResolution(found=False, reason="invalid_index_value")
        if isinstance(raw, float):
            if not math.isfinite(raw) or not raw.is_integer():
                return TargetResolution(found=False, reason="invalid_index_value")
            want = int(raw)
        else:
            try:
                want = int(raw)
            except (TypeError, ValueError, OverflowError):
                return TargetResolution(found=False, reason="invalid_index_value")
        for el in elements:
            if el.index == want:
                return self._apply_element_guards(
                    TargetResolution(
                        found=True,
                        point=el.bbox.center(),
                        bbox=el.bbox,
                        element=el,
                        confidence=0.95,
                        ambiguous=False,
                        candidates=[el],
                        reason="index_match",
                    ),
                    el,
                    0.95,
                )
        return TargetResolution(found=False, reason="index_not_found")

    def _by_automation_id(self, target: TargetRef, elements: list[UIElement]) -> TargetResolution:
        aid = str(target.value if target.value is not None else "")
        if not aid:
            return TargetResolution(found=False, reason="automation_id_not_found")
        matches = [el for el in elements if (el.automation_id or "") == aid]
        if not matches:
            return TargetResolution(found=False, reason="automation_id_not_found")
        return self._rank_scored_pre(target, [(el, 1.0, "automation_id_match") for el in matches])

    def _by_name_or_text(
        self, target: TargetRef, elements: list[UIElement], by: str
    ) -> TargetResolution:
        raw_q = str(target.value if target.value is not None else "").strip()
        if not raw_q:
            return TargetResolution(found=False, reason="empty_query")
        q_lower = raw_q.lower()
        q_compact = _compact(raw_q)
        exact_pool: list[tuple[UIElement, float, str]] = []
        substr_pool: list[tuple[UIElement, float, str]] = []
        fuzzy_pool: list[tuple[UIElement, float, str]] = []

        # 精确层哈希索引快路径：命中时直接交给原 _rank_scored_pre（O(1) 查找取代全量模糊/子串扫描）
        exact_positions = self._exact_positions_index(elements).get(q_lower, ())
        if exact_positions:
            exact_pool = [(elements[p], 1.0, f"{by}_exact") for p in exact_positions]
            return self._rank_scored_pre(target, exact_pool)

        for el in elements:
            nm = (el.name or "").strip()
            if not nm:
                continue
            nm_lower = nm.lower()
            nm_compact = _compact(nm)
            if nm_lower == q_lower:
                exact_pool.append((el, 1.0, f"{by}_exact"))
            elif q_compact and (q_compact in nm_compact or nm_compact in q_compact):
                ratio = min(len(q_compact), len(nm_compact)) / float(max(len(q_compact), len(nm_compact), 1))
                substr_pool.append((el, 0.76 + 0.16 * ratio, f"{by}_substring"))
            else:
                sim = max(_levenshtein_sim(q_compact, nm_compact), _jaccard(q_lower, nm_lower))
                if sim >= FUZZY_SIM_MIN:
                    fuzzy_pool.append((el, 0.35 + 0.5 * sim, f"{by}_fuzzy"))

        # 严格优先级：先精确层，再子串层，最后模糊层（层内才做 context_hint 消歧）
        for pool in (exact_pool, substr_pool, fuzzy_pool):
            if pool:
                return self._rank_scored_pre(target, pool)
        return TargetResolution(found=False, reason=f"{by}_not_found")

    def _rank_scored_pre(
        self, target: TargetRef, scored_pre: list[tuple[UIElement, float, str]]
    ) -> TargetResolution:
        hint = str(target.context_hint or "").strip()
        ranked: list[tuple[float, int, UIElement, str, float, float]] = []
        for pos, (el, base, kind) in enumerate(scored_pre):
            ctx = _context_score(hint, el.parent_chain)
            rank_score = base + (0.30 * ctx if hint else 0.0)
            if not el.is_enabled:
                rank_score -= 0.60
            if el.is_offscreen:
                rank_score -= 0.45
            ranked.append((rank_score, pos, el, kind, ctx, base))
        ranked.sort(key=lambda t: (-t[0], t[1]))

        top_score, _, top_el, top_kind, top_ctx, b_score = ranked[0]
        cand_els = [t[2] for t in ranked[:10]]

        if len(ranked) >= 2 and (top_score - ranked[1][0]) < AMBIGUITY_GAP:
            amb_conf = min(0.72, max(0.0, min(0.72, b_score * 0.95)))
            reason = "ambiguous_multiple_matches"
            if not top_el.is_enabled:
                amb_conf = min(amb_conf, 0.15)
                reason += "|disabled"
            if top_el.is_offscreen:
                amb_conf = min(amb_conf, 0.30)
                reason += "|offscreen"
            return TargetResolution(
                found=False,
                point=None,
                bbox=top_el.bbox,
                element=top_el,
                confidence=round(amb_conf, 4),
                ambiguous=True,
                candidates=cand_els,
                reason=reason,
            )

        conf = min(0.99, b_score * 0.95 + 0.08 * top_ctx)
        reason = top_kind + ("|context_hint" if hint and top_ctx > 0 else "")
        res = TargetResolution(
            found=True,
            point=top_el.bbox.center(),
            bbox=top_el.bbox,
            element=top_el,
            confidence=conf,
            ambiguous=False,
            candidates=cand_els,
            reason=reason,
        )
        return self._apply_element_guards(res, top_el, conf)

    def _by_point(self, target: TargetRef) -> TargetResolution:
        v = target.value
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            try:
                px, py = float(v[0]), float(v[1])
            except (TypeError, ValueError):
                return TargetResolution(found=False, reason="malformed_value")
            if not (math.isfinite(px) and math.isfinite(py)):
                return TargetResolution(found=False, reason="malformed_value")
            p = Point(px, py)
            return TargetResolution(
                found=True, point=p, bbox=None, element=None, confidence=0.99,
                ambiguous=False, candidates=[], reason="point_direct",
            )
        return TargetResolution(found=False, reason="invalid_point_value")

    def _by_bbox(self, target: TargetRef, elements: list[UIElement]) -> TargetResolution:
        v = target.value
        if not (isinstance(v, (list, tuple)) and len(v) == 4):
            return TargetResolution(found=False, reason="invalid_bbox_value")
        try:
            nums = [float(x) for x in v]
        except (TypeError, ValueError):
            return TargetResolution(found=False, reason="malformed_value")
        if not all(math.isfinite(x) for x in nums):
            return TargetResolution(found=False, reason="malformed_value")
        if nums[2] <= 0 or nums[3] <= 0:
            return TargetResolution(found=False, reason="invalid_bbox_value")
        try:
            box = BBox.from_xywh_list(nums)
        except (TypeError, ValueError, OverflowError):
            return TargetResolution(found=False, reason="malformed_value")
        best_el = None
        best_iou = 0.0
        for el in elements:
            iou = el.bbox.iou(box)
            if iou > best_iou:
                best_iou, best_el = iou, el
        el = best_el if best_iou >= 0.5 else None
        res = TargetResolution(
            found=True, point=(el.bbox.center() if el else box.center()), bbox=(el.bbox if el else box), element=el,
            confidence=0.95 if el else 0.85, ambiguous=False, candidates=[el] if el else [],
            reason="bbox_direct",
        )
        if el is not None:
            return self._apply_element_guards(res, el, res.confidence)
        return res

    def _by_runtime_id(self, target: TargetRef, elements: list[UIElement]) -> TargetResolution:
        try:
            want = tuple(target.value or ())
        except TypeError:
            want = ()
        if not want:
            return TargetResolution(found=False, reason="invalid_runtime_id")
        for el in elements:
            if tuple(el.runtime_id or ()) == want:
                return self._apply_element_guards(
                    TargetResolution(
                        found=True, point=el.bbox.center(), bbox=el.bbox, element=el,
                        confidence=0.98, ambiguous=False, candidates=[el], reason="runtime_id_match",
                    ),
                    el,
                    0.98,
                )
        return TargetResolution(found=False, reason="runtime_id_not_found")
