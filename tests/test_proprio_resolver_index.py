# -*- coding: utf-8 -*-
"""TargetResolver 精确名称哈希索引：缓存失效正确性与暴力扫描 100% 一致对拍测试。"""
from __future__ import annotations

import random

from neurocu.contracts import BBox, Point, TargetRef, UIElement
from neurocu.proprio.resolver import (
    AMBIGUITY_GAP, FUZZY_SIM_MIN, TargetResolution, TargetResolver,
    _compact, _context_score, _jaccard, _levenshtein_sim,
)


# ---------------- 独立暴力参考实现（未加索引前的原算法完整逻辑） ----------------

def _ref_guards(res: TargetResolution, el: UIElement, score: float) -> TargetResolution:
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


def _ref_rank(target: TargetRef, scored_pre: list) -> TargetResolution:
    hint = str(target.context_hint or "").strip()
    ranked = []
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
        return TargetResolution(False, None, top_el.bbox, top_el, round(amb_conf, 4), True, cand_els, reason)
    conf = min(0.99, b_score * 0.95 + 0.08 * top_ctx)
    reason = top_kind + ("|context_hint" if hint and top_ctx > 0 else "")
    res = TargetResolution(True, top_el.bbox.center(), top_el.bbox, top_el, conf, False, cand_els, reason)
    return _ref_guards(res, top_el, conf)


def brute_name_resolve(target: TargetRef, elements: list[UIElement]) -> TargetResolution:
    raw_q = str(target.value if target.value is not None else "").strip()
    if not raw_q:
        return TargetResolution(found=False, reason="empty_query")
    q_lower = raw_q.lower()
    q_compact = _compact(raw_q)
    by = str(target.by or "name")
    exact_pool, substr_pool, fuzzy_pool = [], [], []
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
    for pool in (exact_pool, substr_pool, fuzzy_pool):
        if pool:
            return _ref_rank(target, pool)
    return TargetResolution(found=False, reason=f"{by}_not_found")


def assert_same(a: TargetResolution, b: TargetResolution) -> None:
    assert a == b, f"resolution mismatch:\n{a}\n!=\n{b}"
    assert [id(c) for c in a.candidates] == [id(c) for c in b.candidates]


def make_items(n: int, seed: int, pool_size: int = 40) -> list[UIElement]:
    rng = random.Random(seed)
    names = [f"按钮{j}" for j in range(pool_size)] + ["保存", "另存为", "删除", "确定"]
    out = []
    for i in range(n):
        nm = rng.choice(names) if rng.random() < 0.8 else f"控件_{i}_{rng.randint(0, 20)}"
        out.append(UIElement(
            index=i + 1, name=nm, control_type="Button",
            bbox=BBox((i * 13) % 1200, (i * 7) % 800, 60 + (i % 20), 25),
            automation_id=f"aid_{i}", parent_chain=(rng.choice(["面板A", "保存弹窗", "删除确认弹窗"]),),
            is_enabled=rng.random() > 0.08, is_offscreen=rng.random() > 0.08,
        ))
    return out


# 1. N=100 随机重复精确查询
def test_index_matches_bruteforce_n100_repeated():
    items = make_items(100, 1)
    res = TargetResolver()
    for _ in range(10):
        for q in ("按钮5", "保存", "删除", "不存在xyz", "按钮39"):
            t = TargetRef.by_name(q, "面板A")
            assert_same(res.resolve(t, items), brute_name_resolve(t, items))


# 2. N=1000 随机大批混合查询
def test_index_matches_bruteforce_n1000_many_queries():
    items = make_items(1000, 2)
    res = TargetResolver()
    rng = random.Random(22)
    qs = [f"按钮{rng.randint(0, 39)}" for _ in range(60)] + ["保存", "另存为", "控件_10_3", "按钮_错字测试"]
    for q in qs:
        for by in ("name", "text"):
            t = TargetRef(by, q, rng.choice(["", "保存弹窗", "删除确认"]))
            assert_same(res.resolve(t, items), brute_name_resolve(t, items))


# 3. 原地修改列表中元素的 name 触发指纹失效
def test_inplace_name_mutation_invalidates_cache():
    items = make_items(100, 3)
    res = TargetResolver()
    t = TargetRef.by_name("按钮7")
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))
    items[5].name = "按钮7"  # 新增一个同名匹配
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))
    items[0].name = "按钮7"
    items[1].name = "已改掉的旧名"  # 改掉原匹配名
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))


# 4. 原地修改 bbox 不重建名称索引也实时反映新坐标
def test_inplace_bbox_mutation_returns_fresh_bbox_without_stale_point():
    items = [_ for _ in make_items(50, 4) if _.name != "唯一新名"]
    items[3] = UIElement(4, "唯一新名", "Button", BBox(10, 20, 40, 20))
    res = TargetResolver()
    t = TargetRef.by_name("唯一新名")
    r1 = res.resolve(t, items)
    assert r1.point == Point(30.0, 30.0)
    items[3].bbox = BBox(500, 600, 40, 20)  # 原地改 bbox
    r2 = res.resolve(t, items)
    assert_same(r2, brute_name_resolve(t, items))
    assert r2.point == Point(520.0, 610.0) and r2.bbox == BBox(500, 600, 40, 20)


# 5. 原地修改 enabled/offscreen/parent_chain 分数实时更新
def test_inplace_flags_and_parent_chain_mutation_affect_scores():
    items = [
        UIElement(1, "确定", "Button", BBox(0, 0, 40, 20), parent_chain=("保存弹窗",)),
        UIElement(2, "确定", "Button", BBox(100, 0, 40, 20), parent_chain=("删除确认弹窗",)),
    ]
    res = TargetResolver()
    t = TargetRef.by_name("确定", "删除确认")
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))
    items[0].parent_chain = ("删除确认弹窗",)  # 造成歧义上下文
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))
    items[0].is_enabled = False
    items[1].is_offscreen = True
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))


# 6. 列表 append / pop / 顺序重排后索引与顺序一致
def test_list_append_pop_reorder_consistency():
    items = make_items(80, 6)
    res = TargetResolver()
    t = TargetRef.by_name("保存")
    res.resolve(t, items)
    items.append(UIElement(999, "保存", "Button", BBox(900, 900, 30, 20)))
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))
    items.reverse()
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))
    for _ in range(5):
        items.pop()
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))


# 7. 同一 resolver 交替查询不同列表且长度相同名称不同
def test_alternating_lists_same_length_different_names():
    a = [UIElement(i + 1, "甲" if i % 3 == 0 else "乙", "Button", BBox(i * 30, 0, 20, 20)) for i in range(60)]
    b = [UIElement(i + 1, "丙" if i % 4 == 0 else "丁", "Button", BBox(i * 30, 0, 20, 20)) for i in range(60)]
    res = TargetResolver()
    for _ in range(5):
        for pool in (a, b, a):
            for q in ("甲", "乙", "丙", "丁"):
                t = TargetRef.by_name(q)
                assert_same(res.resolve(t, pool), brute_name_resolve(t, pool))


# 8. context_hint 变化与 non-string context_hint 每次实时计算
def test_context_hint_variants_never_stale_cached():
    items = [
        UIElement(1, "保存", "Button", BBox(0, 0, 40, 20), parent_chain=("保存弹窗",)),
        UIElement(2, "保存", "Button", BBox(100, 0, 40, 20), parent_chain=("导出弹窗",)),
    ]
    res = TargetResolver()
    for hint in ("导出", "保存", "", "导出", 123, None):
        t = TargetRef("name", "保存", hint)  # type: ignore[arg-type]
        assert_same(res.resolve(t, items), brute_name_resolve(t, items))


# 9. 同名 disabled/offscreen 排序与歧义候选列表顺序 100% 一致
def test_duplicate_disabled_offscreen_candidate_order_identical():
    items = [
        UIElement(1, "提交", "Button", BBox(0, 0, 40, 20), is_enabled=False),
        UIElement(2, "提交", "Button", BBox(100, 0, 40, 20), is_offscreen=True),
        UIElement(3, "提交", "Button", BBox(200, 0, 40, 20)),
        UIElement(4, "提交", "Button", BBox(300, 0, 40, 20)),
    ]
    res = TargetResolver()
    for _ in range(4):
        t = TargetRef.by_text("提交")
        assert_same(res.resolve(t, items), brute_name_resolve(t, items))
        assert len(res.resolve(t, items).candidates) == len(brute_name_resolve(t, items).candidates)


# 10. 子串与模糊回退路径在精确未命中时与原结果一致（含缓存命中其他名称后的 miss）
def test_substring_and_fuzzy_fallback_after_index_hits():
    items = make_items(300, 10)
    res = TargetResolver()
    # 先命中缓存
    assert_same(res.resolve(TargetRef.by_name("保存"), items), brute_name_resolve(TargetRef.by_name("保存"), items))
    for q in ("按钮1", "保存设", "保存X", "按鈕7", "完全不存在的长字符串名称"):
        t = TargetRef.by_name(q)
        assert_same(res.resolve(t, items), brute_name_resolve(t, items))


# 11. LRU 容量超出后旧指纹被淘汰再查仍正确
def test_lru_eviction_and_rebuild_correct():
    res = TargetResolver(index_cache_size=2)
    pools = [make_items(60, 100 + i) for i in range(5)]
    t = TargetRef.by_name("按钮7")
    for _ in range(2):
        for p in pools:
            assert_same(res.resolve(t, p), brute_name_resolve(t, p))


# 12. 缓存确实命中（hits>0 且 builds 少），且 clear_cache 后重建结果不变
def test_cache_stats_hit_count_and_clear_cache():
    items = make_items(200, 12)
    res = TargetResolver()
    t = TargetRef.by_name("按钮12")
    res.resolve(t, items)
    for _ in range(5):
        res.resolve(t, items)
    assert res.exact_index_stats["hits"] >= 5 and res.exact_index_stats["builds"] == 1
    res.clear_cache()
    assert_same(res.resolve(t, items), brute_name_resolve(t, items))
