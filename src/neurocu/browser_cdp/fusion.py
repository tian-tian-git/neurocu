"""三源投票融合器：UIA / OCR / CDP 候选 → 聚类 → 打分 → 仲裁 → 唯一定位结果。

【接口标准坐标系（写死）】：所有输入 hit 的 bbox=[x,y,w,h] 与输出 x/y/bbox 一律为
**屏幕物理像素**（原点=屏幕左上角），与 NeuroCU contracts 的物理像素铁律一致。
若某来源只能给「视口坐标」，须在该 hit 中声明 coordinate_space="viewport"，
融合器会用 viewport_offset=(ox,oy)（视口原点的屏幕物理像素位置）平移换算；
未声明者一律按屏幕物理像素处理。DPI 换算必须在进入本函数前完成。

打分规则（任务书公式）：
  cluster_score = max(text_match × source_weight) + 多源互证加成 + 遮挡惩罚
  - text_match：精确 1.0 / 词边界前缀 0.7 / 子串 0.4（与 locator.match_score 同构）
  - source_weight：CDP 0.9（含 DOM 结构语义）、UIA 0.85、OCR 0.7（分词误差风险）
  - 互证加成：2 个独立有效来源 +0.25，3 源 +0.4（遮挡/隐藏来源不计入互证）
  - 遮挡惩罚：occluded=True 的来源贡献分 -0.5，且不计入互证
仲裁规则（CDP 与 OCR 冲突时）：
  - CDP 证据 visible=False（DOM 隐藏）→ 该簇一票否决：DOM 是存在性真值，
    OCR/UIA 的命中视为视觉残影/陈旧树，reason 写明。
  - CDP 证据 occluded=True（被弹窗等遮挡）且簇内有效来源只剩 OCR（纯视觉）→
    压制该簇：DOM 说被盖住，视觉残影不可点击；若 UIA 也有效互证则保留（-0.5 已生效）。
  - raw_score 只用于同分排序与代表候选选择，不直接进入公式（防止单源刷分）。
"""
from __future__ import annotations

import math
from typing import Any

from .locator import match_score

SOURCE_WEIGHTS = {"cdp": 0.9, "uia": 0.85, "ocr": 0.7}
UNKNOWN_SOURCE_WEIGHT = 0.5
AGREEMENT_BONUS = {2: 0.25, 3: 0.4}
OCCLUSION_PENALTY = 0.5
IOU_MERGE_THRESHOLD = 0.3
CENTER_DIST_MERGE_PX = 24.0     # 中心点距离 ≤ 24 物理像素也视为同一区域
MIN_FOUND_SCORE = 0.45          # 低于此分不判 found（单源子串/纯遮挡簇均达不到）
MAX_SCORE = 1.3                 # 0.9 + 0.4，用于 confidence 归一化


def _iou(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _center_dist(a: list[float], b: list[float]) -> float:
    acx, acy = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bcx, bcy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    return math.hypot(acx - bcx, acy - bcy)


def _same_region(a: list[float], b: list[float]) -> bool:
    return _iou(a, b) >= IOU_MERGE_THRESHOLD or _center_dist(a, b) <= CENTER_DIST_MERGE_PX


def _validate_hit(hit: dict, viewport_offset: tuple[float, float]) -> dict:
    if not isinstance(hit, dict):
        raise TypeError(f"hit must be dict, got {type(hit)}")
    bbox = hit.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"hit bbox must be [x,y,w,h], got {bbox!r}")
    x, y, w, h = (float(v) for v in bbox)
    if w < 0 or h < 0:
        raise ValueError(f"hit bbox w/h must be >= 0, got {bbox!r}")
    source = str(hit.get("source", "")).lower()
    if hit.get("coordinate_space") == "viewport":
        x += viewport_offset[0]
        y += viewport_offset[1]
    raw = float(hit.get("raw_score", 0.0))
    return {
        "source": source,
        "text": str(hit.get("text", "")),
        "bbox": [x, y, w, h],
        "raw_score": raw,
        "visible": bool(hit.get("visible", True)),
        "occluded": bool(hit.get("occluded", False)),
    }


def fuse_grounding(uia_hits: list[dict], ocr_hits: list[dict], cdp_hits: list[dict],
                   target_text: str, viewport_offset: tuple[float, float] = (0, 0)) -> dict:
    """三源融合定位。返回 {"found","x","y","bbox","sources_agreed","confidence","reason",...}。

    每个 hit：{text, bbox=[x,y,w,h]屏幕物理像素, source, raw_score,
              visible=True, occluded=False, coordinate_space?}。
    """
    prepared: list[dict] = []
    for hits, default_src in ((uia_hits, "uia"), (ocr_hits, "ocr"), (cdp_hits, "cdp")):
        for hit in hits or []:
            item = _validate_hit(hit, viewport_offset)
            if not item["source"]:
                item["source"] = default_src
            item["text_match"] = match_score(target_text, item["text"])
            weight = SOURCE_WEIGHTS.get(item["source"], UNKNOWN_SOURCE_WEIGHT)
            base = item["text_match"] * weight
            # 有效性：DOM 隐藏一票否决；遮挡 -0.5 且不计互证
            if not item["visible"]:
                item["contributing"] = False
                item["effective"] = 0.0
                item["veto"] = True
            elif item["occluded"]:
                item["contributing"] = False
                item["effective"] = max(0.0, base - OCCLUSION_PENALTY)
                item["veto"] = False
            else:
                item["contributing"] = item["text_match"] > 0
                item["effective"] = base
                item["veto"] = False
            prepared.append(item)

    if not prepared:
        return {"found": False, "x": 0, "y": 0, "bbox": [0, 0, 0, 0],
                "sources_agreed": [], "confidence": 0.0,
                "reason": "三源均无候选，无法定位。"}

    # ---- 聚类：按贡献分降序贪心，锚点=簇内首个（最高分）候选，防止链式串簇 ----
    prepared.sort(key=lambda h: (-h["effective"], -h["raw_score"]))
    clusters: list[dict] = []
    for item in prepared:
        for cluster in clusters:
            if _same_region(cluster["anchor"], item["bbox"]):
                cluster["hits"].append(item)
                break
        else:
            clusters.append({"anchor": item["bbox"], "hits": [item]})

    # ---- 簇打分与仲裁 ----
    for cluster in clusters:
        hits = cluster["hits"]
        contributing = [h for h in hits if h["contributing"]]
        sources = sorted({h["source"] for h in contributing},
                         key=lambda s: ["cdp", "uia", "ocr"].index(s)
                         if s in ("cdp", "uia", "ocr") else 99)
        bonus = AGREEMENT_BONUS.get(min(len(sources), 3), 0.0)
        best = max((h["effective"] for h in hits), default=0.0)
        score = best + bonus
        notes: list[str] = []
        suppressed = False

        cdp_evidence = [h for h in hits if h["source"] == "cdp"]
        hidden_cdp = [h for h in cdp_evidence if not h["visible"]]
        occluded_cdp = [h for h in cdp_evidence if h["visible"] and h["occluded"]]
        if hidden_cdp:
            suppressed = True
            score = 0.0
            notes.append("仲裁：CDP 证据 visible=False（DOM 隐藏），一票否决；"
                         "OCR/UIA 命中判为视觉残影或陈旧无障碍树。")
        elif occluded_cdp and sources and set(sources) <= {"ocr"}:
            suppressed = True
            score = 0.0
            notes.append("仲裁：CDP 证据 occluded=True（被弹窗等遮挡）而有效来源仅剩 OCR，"
                         "纯视觉残影不可点击，压制该簇。")
        elif occluded_cdp:
            notes.append("遮挡来源已按 -0.5 降权且不计入互证。")

        cluster["sources"] = sources
        cluster["bonus"] = bonus
        cluster["score"] = score
        cluster["suppressed"] = suppressed
        cluster["notes"] = notes
        # 代表候选：有效贡献者中 effective 最高（同分取 raw_score 高者）
        pool = contributing or hits
        cluster["representative"] = max(pool, key=lambda h: (h["effective"], h["raw_score"]))

    winner = max(clusters, key=lambda c: (c["score"], c["representative"]["raw_score"]))
    rep = winner["representative"]
    bbox = [int(round(v)) for v in rep["bbox"]]
    cx = int(round(rep["bbox"][0] + rep["bbox"][2] / 2.0))
    cy = int(round(rep["bbox"][1] + rep["bbox"][3] / 2.0))
    found = (not winner["suppressed"] and winner["score"] >= MIN_FOUND_SCORE
             and any(h["contributing"] for h in winner["hits"]))
    confidence = round(min(1.0, winner["score"] / MAX_SCORE), 4)

    reason_parts: list[str] = []
    if found:
        tm = rep["text_match"]
        match_desc = {1.0: "精确匹配", 0.7: "词边界前缀匹配", 0.4: "子串匹配"}.get(tm, "弱匹配")
        reason_parts.append(f"胜出簇：{match_desc}（text_match={tm}），"
                            f"来源={winner['sources']}，互证加成+{winner['bonus']}，"
                            f"簇分={round(winner['score'], 4)}。")
    else:
        reason_parts.append(f"未达定位阈值（簇分={round(winner['score'], 4)} < "
                            f"{MIN_FOUND_SCORE}）或簇被仲裁压制。")
    reason_parts.extend(winner["notes"])
    if len(clusters) > 1:
        reason_parts.append(f"共 {len(clusters)} 个空间簇，相邻区域未串簇。")

    return {
        "found": bool(found),
        "x": cx if found else 0,
        "y": cy if found else 0,
        "bbox": bbox if found else [0, 0, 0, 0],
        "sources_agreed": winner["sources"] if found else [],
        "confidence": confidence if found else 0.0,
        "reason": " ".join(reason_parts),
        "cluster_score": round(winner["score"], 4),
        "n_clusters": len(clusters),
    }