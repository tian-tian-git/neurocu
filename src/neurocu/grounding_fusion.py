"""多源空间候选融合与冲突拒识器（纯内存计算，零 I/O 依赖）。"""

from __future__ import annotations

import math

__all__ = [
    "DEFAULT_SOURCE_WEIGHTS",
    "box_iou",
    "box_center",
    "normalize_candidate",
    "fuse_candidates",
]

DEFAULT_SOURCE_WEIGHTS = {"uia": 1.0, "ocr": 0.85, "template": 0.8, "vlm": 0.7}
_UNKNOWN_SOURCE_WEIGHT = 0.6


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        v = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _num_tuple(value: object, length: int) -> tuple[float, ...] | None:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    out: list[float] = []
    for item in value:
        v = _finite_float(item)
        if v is None:
            return None
        out.append(v)
    return tuple(out)


def _validate_threshold(value: object, name: str, lo: float, hi: float, *, lo_inclusive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是有限数值，当前为 {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} 必须是有限数值，当前为 {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} 必须是有限数值，当前为 {value!r}")
    lower_ok = v >= lo if lo_inclusive else v > lo
    if not (lower_ok and v <= hi):
        bracket = "[" if lo_inclusive else "("
        raise ValueError(f"{name} 必须在 {bracket}{lo}, {hi}] 内，当前为 {value!r}")
    return v


def _validate_source_weights(source_weights: object) -> dict[str, float]:
    if not isinstance(source_weights, dict):
        raise ValueError("source_weights 必须是 dict[str, float]")
    cleaned: dict[str, float] = {}
    for source, raw_weight in source_weights.items():
        if not isinstance(source, str) or not source:
            raise ValueError(f"source_weights 的 source 必须是非空字符串，当前为 {source!r}")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"source_weights[{source!r}] 必须是有限数值（拒绝字符串/bool/None）")
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"source_weights[{source!r}] 必须是有限正数") from None
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"source_weights[{source!r}] 必须是有限正数，当前为 {raw_weight!r}")
        cleaned[source] = weight
    return cleaned


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    try:
        ax, ay, aw, ah = (float(v) for v in a)
        bx, by, bw, bh = (float(v) for v in b)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not all(math.isfinite(v) for v in (ax, ay, aw, ah, bx, by, bw, bh)):
        return 0.0
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    magnitude = max(abs(ax), abs(ay), abs(aw), abs(ah), abs(bx), abs(by), abs(bw), abs(bh))
    if magnitude > 1e150:
        shift = -600
        ax, ay, aw, ah = (math.ldexp(v, shift) for v in (ax, ay, aw, ah))
        bx, by, bw, bh = (math.ldexp(v, shift) for v in (bx, by, bw, bh))
        if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
            return 0.0
    elif 0.0 < magnitude < 1e-150:
        shift = 600
        ax, ay, aw, ah = (math.ldexp(v, shift) for v in (ax, ay, aw, ah))
        bx, by, bw, bh = (math.ldexp(v, shift) for v in (bx, by, bw, bh))
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    iw = max(0.0, min(ax2, bx2) - max(ax, bx))
    ih = max(0.0, min(ay2, by2) - max(ay, by))
    inter = iw * ih
    ua = aw * ah + bw * bh - inter
    return inter / ua if ua > 0.0 else 0.0


def box_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def _mapping_attr(mapping: object, name: str) -> float | None:
    if not hasattr(mapping, name):
        return None
    return _finite_float(getattr(mapping, name))


def normalize_candidate(cand: dict) -> dict | None:
    if not isinstance(cand, dict):
        return None
    source = cand.get("source")
    if not isinstance(source, str):
        return None

    raw_conf = cand.get("confidence", 0.8)
    conf = _finite_float(raw_conf)
    if conf is None:
        return None
    conf = min(1.0, max(0.0, conf))

    raw_box = cand.get("box")
    if raw_box is not None:
        coords = _num_tuple(raw_box, 4)
        if coords is None:
            return None
        x, y, w, h = coords
    else:
        center = _num_tuple(cand.get("center"), 2) if cand.get("center") is not None else None
        if center is None:
            return None
        raw_size = cand.get("size")
        size = _num_tuple(raw_size, 2) if raw_size is not None else (24.0, 24.0)
        if size is None:
            return None
        cx, cy = center
        w, h = size
        x, y = cx - w / 2.0, cy - h / 2.0

    space = cand.get("coord_space", "screen")
    if space == "screen":
        px_box = (x, y, w, h)
    elif space == "image":
        mapping = cand.get("mapping")
        if mapping is None:
            return None
        ox = _mapping_attr(mapping, "origin_x")
        oy = _mapping_attr(mapping, "origin_y")
        sx = _mapping_attr(mapping, "scale_x")
        sy = _mapping_attr(mapping, "scale_y")
        if None in (ox, oy, sx, sy):
            return None
        px_box = (ox + x * sx, oy + y * sy, w * sx, h * sy)
    elif space == "norm1000":
        mapping = cand.get("mapping")
        if mapping is None:
            return None
        ox = _mapping_attr(mapping, "origin_x")
        oy = _mapping_attr(mapping, "origin_y")
        sx = _mapping_attr(mapping, "scale_x")
        sy = _mapping_attr(mapping, "scale_y")
        cw = _mapping_attr(mapping, "capture_w")
        ch = _mapping_attr(mapping, "capture_h")
        if None in (ox, oy, sx, sy, cw, ch):
            return None
        px = x / 1000.0 * cw
        py = y / 1000.0 * ch
        pw = w / 1000.0 * cw
        ph = h / 1000.0 * ch
        px_box = (ox + px * sx, oy + py * sy, pw * sx, ph * sy)
    else:
        return None

    fx, fy, fw, fh = (float(v) for v in px_box)
    if not all(math.isfinite(v) for v in (fx, fy, fw, fh)):
        return None
    if fw <= 0.0 or fh <= 0.0:
        return None
    return {"source": source, "box": (fx, fy, fw, fh), "confidence": conf}


def _consensus_box(members: list[dict]) -> tuple[int, int, int, int]:
    total_mw = sum(m["mw"] for m in members)
    use_mw = total_mw > 0.0 and math.isfinite(total_mw)
    denom = total_mw if use_mw else float(len(members))
    sums = [0.0, 0.0, 0.0, 0.0]
    for m in members:
        w = (m["mw"] / denom) if use_mw else (1.0 / denom)
        for i in range(4):
            sums[i] += w * m["box"][i]
    avg = sums
    bx = int(math.floor(avg[0] + 0.5))
    by = int(math.floor(avg[1] + 0.5))
    bw = max(1, int(math.floor(avg[2] + 0.5)))
    bh = max(1, int(math.floor(avg[3] + 0.5)))
    return (bx, by, bw, bh)


def fuse_candidates(
    candidates: list[dict],
    *,
    iou_threshold: float = 0.3,
    source_weights: dict[str, float] | None = None,
    min_confidence: float = 0.0,
    conflict_margin_ratio: float = 0.25,
) -> dict:
    iou_threshold = _validate_threshold(iou_threshold, "iou_threshold", 0.0, 1.0, lo_inclusive=False)
    min_confidence = _validate_threshold(min_confidence, "min_confidence", 0.0, 1.0, lo_inclusive=True)
    conflict_margin_ratio = _validate_threshold(
        conflict_margin_ratio, "conflict_margin_ratio", 0.0, 1.0, lo_inclusive=True
    )
    weights = DEFAULT_SOURCE_WEIGHTS if source_weights is None else _validate_source_weights(source_weights)

    def weight_of(source: str) -> float:
        return float(weights.get(source, _UNKNOWN_SOURCE_WEIGHT))

    skipped_invalid = 0
    filtered_by_confidence = 0
    prepared: list[dict] = []
    for cand in candidates or []:
        norm = normalize_candidate(cand)
        if norm is None:
            skipped_invalid += 1
            continue
        if norm["confidence"] < min_confidence:
            filtered_by_confidence += 1
            continue
        mw = weight_of(norm["source"]) * max(0.05, norm["confidence"])
        prepared.append({**norm, "mw": mw})

    prepared.sort(key=lambda m: (-m["mw"], m["source"], m["box"][0], m["box"][1], m["box"][2], m["box"][3]))

    raw_clusters: list[dict] = []
    for item in prepared:
        best_idx: int | None = None
        best_iou = 0.0
        for idx, cl in enumerate(raw_clusters):
            iou = box_iou(item["box"], cl["consensus_box"])
            if iou >= iou_threshold and (best_idx is None or iou > best_iou):
                best_idx = idx
                best_iou = iou
        if best_idx is None:
            members = [item]
            raw_clusters.append({"members": members, "consensus_box": _consensus_box(members)})
        else:
            cl = raw_clusters[best_idx]
            cl["members"].append(item)
            cl["consensus_box"] = _consensus_box(cl["members"])

    clusters: list[dict] = []
    for cl in raw_clusters:
        members = cl["members"]
        support = 0.0
        for m in members:
            term = weight_of(m["source"]) * m["confidence"]
            if not math.isfinite(term) or not math.isfinite(support + term):
                raise ValueError("source_weights 数值过大导致 support 溢出")
            support += term
        sources = sorted({m["source"] for m in members})
        clusters.append(
            {
                "consensus_box": _consensus_box(members),
                "support": support,
                "sources": sources,
                "member_count": len(members),
            }
        )

    clusters.sort(
        key=lambda c: (-c["support"], -c["member_count"], c["consensus_box"][0], c["consensus_box"][1])
    )
    summary = [
        {"box": c["consensus_box"], "score": round(c["support"], 4), "sources": c["sources"]}
        for c in clusters
    ]

    if not clusters:
        return {
            "decision": "no_candidates",
            "abstain": True,
            "box": None,
            "center": None,
            "score": 0.0,
            "sources": [],
            "source_count": 0,
            "support_count": 0,
            "cluster_count": 0,
            "runner_up_score": 0.0,
            "skipped_invalid": skipped_invalid,
            "filtered_by_confidence": filtered_by_confidence,
            "clusters_summary": [],
        }

    top = clusters[0]
    second = clusters[1] if len(clusters) >= 2 else None
    top_box = top["consensus_box"]
    top_score = top["support"]
    second_score = second["support"] if second is not None else 0.0

    far_rival = None
    for _cand_cl in clusters[1:]:
        if box_iou(top_box, _cand_cl["consensus_box"]) < 0.1:
            if far_rival is None or _cand_cl["support"] > far_rival["support"]:
                far_rival = _cand_cl
    _conflict_ref = far_rival if far_rival is not None else second
    if (
        _conflict_ref is not None
        and (top_score - _conflict_ref["support"]) < max(0.05, top_score * conflict_margin_ratio)
        and box_iou(top_box, _conflict_ref["consensus_box"]) < 0.1
    ):
        decision = "abstain_conflict"
        abstain = True
    elif len(top["sources"]) >= 2:
        decision = "fused"
        abstain = False
    else:
        decision = "single_source"
        abstain = False

    return {
        "decision": decision,
        "abstain": abstain,
        "box": None if abstain else top_box,
        "center": None if abstain else (top_box[0] + top_box[2] // 2, top_box[1] + top_box[3] // 2),
        "score": round(top_score, 4),
        "sources": [] if abstain else top["sources"],
        "source_count": len(top["sources"]),
        "support_count": top["member_count"],
        "cluster_count": len(clusters),
        "runner_up_score": round(second_score, 4),
        "skipped_invalid": skipped_invalid,
        "filtered_by_confidence": filtered_by_confidence,
        "clusters_summary": summary,
    }
