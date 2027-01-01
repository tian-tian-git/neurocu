"""变化优先的屏幕语义压缩器：纯本地、零模型调用的 UIA 场景摘要。"""

from __future__ import annotations

import math
import re

__all__ = ["summarize_scene", "extract_change_boxes"]

_INTERACTIVE_TYPES = frozenset(
    {
        "Button",
        "Edit",
        "ComboBox",
        "CheckBox",
        "RadioButton",
        "MenuItem",
        "TabItem",
        "ListItem",
        "Hyperlink",
        "Slider",
    }
)
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IDCARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_WS_RE = re.compile(r"\s+")
_INVISIBLE_CLASS = "\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\ufff9-\ufffb"
_INVISIBLE_RE = re.compile(f"[{_INVISIBLE_CLASS}]")
_SECRET_GAP_RE = f"[\\s{_INVISIBLE_CLASS}]*"


def _clean_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _password_mask_pattern(value: str) -> str | None:
    core = "".join(ch for ch in _INVISIBLE_RE.sub("", value) if not ch.isspace())
    if not core:
        return None
    return _SECRET_GAP_RE.join(re.escape(ch) for ch in core)


def _norm_ctype(ctype: str) -> str:
    s = (ctype or "Control").strip()
    if s.endswith("Control") and len(s) > len("Control"):
        s = s[: -len("Control")]
    return s or "Control"


def _bbox_tuple(bbox: object) -> tuple[float, float, float, float]:
    if isinstance(bbox, dict):
        raw = (bbox["x"], bbox["y"], bbox["w"], bbox["h"])
    elif all(hasattr(bbox, a) for a in ("x", "y", "w", "h")):
        raw = (bbox.x, bbox.y, bbox.w, bbox.h)  # type: ignore[attr-defined]
    else:
        raw = tuple(bbox)  # type: ignore[arg-type]
        if len(raw) != 4:
            raise ValueError("bbox must have 4 items")
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


def _coerce_item(el: object, idx: int) -> dict | None:
    """把 dict 或 UIElement 归一成普通 dict；bbox 非法时返回 None。"""
    try:
        if isinstance(el, dict):
            name = el.get("name", "")
            ctype = el.get("control_type", "Control")
            bbox = el.get("bbox")
            enabled = el.get("is_enabled", True)
            offscreen = el.get("is_offscreen", False)
            aid = el.get("automation_id", "")
            is_pw = el.get("is_password", False)
            value = el.get("value", "")
        else:
            name = getattr(el, "name", "")
            ctype = getattr(el, "control_type", "Control")
            bbox = getattr(el, "bbox", None)
            enabled = getattr(el, "is_enabled", True)
            offscreen = getattr(el, "is_offscreen", False)
            aid = getattr(el, "automation_id", "")
            is_pw = getattr(el, "is_password", False)
            value = getattr(el, "value", "")
        coords = _bbox_tuple(bbox)
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in coords) or coords[2] < 0 or coords[3] < 0:
        return None
    return {
        "orig_index": int(idx),
        "name": "" if name is None else str(name),
        "control_type": "Control" if ctype is None else str(ctype),
        "bbox": coords,
        "is_enabled": bool(enabled),
        "is_offscreen": bool(offscreen),
        "automation_id": "" if aid is None else str(aid),
        "is_password": bool(is_pw),
        "value": "" if value is None else str(value),
    }


def _is_password(item: dict) -> bool:
    return (
        item.get("is_password") is True
        or "password" in str(item.get("control_type") or "").lower()
        or "password" in str(item.get("automation_id") or "").lower()
    )


def box_dist(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    """点到矩形边的最短欧氏距离（矩形内为 0）。"""
    x, y, w, h = (float(v) for v in box)
    dx = max(x - px, 0.0, px - (x + w))
    dy = max(y - py, 0.0, py - (y + h))
    return math.hypot(dx, dy)


def _point_in_box(px: float, py: float, box: tuple[float, float, float, float]) -> bool:
    x, y, w, h = box
    return x <= px <= x + w and y <= py <= y + h


def _norm_coord(value: float, origin: float, span: float) -> int:
    if span <= 0:
        return 0
    v = (value - origin) / span * 1000.0
    return min(1000, max(0, int(math.floor(v + 0.5))))


def _clean_change_boxes(change_boxes: object) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = []
    if not change_boxes:
        return out
    for box in change_boxes:  # type: ignore[union-attr]
        try:
            vals = tuple(float(v) for v in box)
        except (TypeError, ValueError):
            continue
        if len(vals) == 4 and all(math.isfinite(v) for v in vals):
            out.append(vals)
    return out


def _build_label(item: dict, redact_pii: bool) -> tuple[str, int]:
    name = item["name"]
    if _is_password(item):
        value = item["value"]
        variants = sorted(
            {v for v in (value, value.strip(), _clean_ws(value)) if v},
            key=len,
            reverse=True,
        )
        patterns = []
        for variant in variants:
            pat = _password_mask_pattern(variant)
            if pat is not None:
                patterns.append(re.compile(pat))
        safe_name = name
        for variant in variants:
            safe_name = safe_name.replace(variant, "••••")
        for pat in patterns:
            safe_name = pat.sub("••••", safe_name)
        clean = _clean_ws(safe_name)
        for variant in variants:
            clean = clean.replace(variant, "••••")
        for pat in patterns:
            clean = pat.sub("••••", clean)
        if len(clean) > 60:
            clean = clean[:59] + "…"
        label = f"{clean} [PWD]" if clean else "[PWD]"
        return label, 1
    clean = _clean_ws(name)
    redactions = 0
    if redact_pii:
        for pattern, repl in (
            (_PHONE_RE, "[PHONE]"),
            (_EMAIL_RE, "[EMAIL]"),
            (_IDCARD_RE, "[IDCARD]"),
        ):
            clean, n = pattern.subn(repl, clean)
            redactions += n
    if len(clean) > 60:
        clean = clean[:59] + "…"
    return clean, redactions


def summarize_scene(
    elements,
    *,
    screen_rect: tuple[float, float, float, float] = (0, 0, 1920, 1080),
    change_boxes: list[tuple[float, float, float, float]] | None = None,
    focus_xy: tuple[float, float] | None = None,
    budget_chars: int = 1800,
    max_items: int = 60,
    redact_pii: bool = True,
    include_offscreen: bool = False,
    include_disabled: bool = False,
    prev_names: set[str] | None = None,
) -> dict:
    del prev_names  # 契约保留参数；排序规则固定，不随历史名称改变。
    raw_elements = list(elements or [])
    input_count = len(raw_elements)
    origin_x, origin_y, source_w, source_h = (float(v) for v in screen_rect)
    budget = int(budget_chars)
    max_n = int(max_items)
    cboxes = _clean_change_boxes(change_boxes)

    valid: list[dict] = []
    skipped_invalid = 0
    # 估算口径：初筛（结构解析成功）后、业务过滤前全部元素的原始字段拼接长度加换行符，
    # 不脱敏、不截断，作为未压缩 UIA 列表字符数的保守近似。
    raw_dump_chars = 0
    for idx, el in enumerate(raw_elements):
        item = _coerce_item(el, idx)
        if item is None:
            skipped_invalid += 1
            continue
        valid.append(item)
        name, ctype, (bx, by, bw, bh) = (
            item["name"],
            item["control_type"],
            item["bbox"],
        )
        bbox_str = f"{bx},{by},{bw},{bh}"
        raw_dump_chars += len(f"{name} {ctype} {bbox_str} {item['value']}") + 1

    focus_point = (float(focus_xy[0]), float(focus_xy[1])) if focus_xy is not None else None
    filtered_out = 0
    candidates: list[dict] = []
    for item in valid:
        bx, by, bw, bh = item["bbox"]
        cx, cy = bx + bw / 2.0, by + bh / 2.0
        in_change = any(_point_in_box(cx, cy, cb) for cb in cboxes)
        if item["is_offscreen"] and not include_offscreen:
            filtered_out += 1
            continue
        if not item["is_enabled"] and not include_disabled and not in_change:
            filtered_out += 1
            continue
        raw_ctype = item["control_type"]
        if (
            not item["name"].strip()
            and not item["automation_id"]
            and ("Pane" in raw_ctype or "Group" in raw_ctype)
        ):
            filtered_out += 1
            continue

        ctype_norm = _norm_ctype(raw_ctype)
        score = 0.0
        if _clean_ws(item["name"]):
            score += 10.0
        if ctype_norm in _INTERACTIVE_TYPES:
            score += 15.0
        if item["automation_id"]:
            score += 3.0
        if not item["is_enabled"]:
            score -= 8.0
        if cboxes:
            if in_change:
                score += 60.0
            else:
                d = min(box_dist(cx, cy, cb) for cb in cboxes)
                score += max(0.0, 30.0 - d * 0.3)
        if focus_point is not None:
            fd = math.hypot(cx - focus_point[0], cy - focus_point[1])
            score += max(0.0, 40.0 - fd * 0.05)

        label, redactions = _build_label(item, redact_pii)
        candidates.append(
            {
                "orig_index": item["orig_index"],
                "score": score,
                "ncx": _norm_coord(cx, origin_x, source_w),
                "ncy": _norm_coord(cy, origin_y, source_h),
                "label": label,
                "redactions": redactions,
                "ctype_norm": ctype_norm,
                "is_enabled": item["is_enabled"],
                "chg_hit": in_change,
            }
        )

    candidates.sort(key=lambda c: (-c["score"], c["orig_index"]))

    deduped: list[dict] = []
    seen: set[tuple[int, int, str]] = set()
    dedup_skipped = 0
    for cand in candidates:
        key = (cand["ncx"], cand["ncy"], cand["label"])
        if key in seen:
            dedup_skipped += 1
            continue
        seen.add(key)
        deduped.append(cand)

    def _format_line(cand: dict, seq: int) -> str:
        if cand["label"]:
            line = f"{seq}. {cand['label']} [{cand['ctype_norm']}] @({cand['ncx']},{cand['ncy']})"
        else:
            line = f"{seq}. {cand['ctype_norm']} @({cand['ncx']},{cand['ncy']})"
        if not cand["is_enabled"]:
            line += " (disabled)"
        if cand["chg_hit"]:
            line += " *chg"
        return line

    lines: list[str] = []
    selected: list[dict] = []
    truncated_by_budget = False
    if budget <= 0:
        truncated_by_budget = bool(deduped) and max_n > 0
    elif max_n > 0:
        for cand in deduped:
            if len(selected) >= max_n:
                break
            line = _format_line(cand, len(selected) + 1)
            if len("\n".join([*lines, line])) > budget:
                truncated_by_budget = True
                if not lines:
                    lines.append(line[:budget])
                    selected.append(cand)
                break
            lines.append(line)
            selected.append(cand)

    digest_text = "\n".join(lines)
    if budget <= 0:
        digest_text = ""
    elif len(digest_text) > budget:
        digest_text = digest_text[:budget]

    digest_chars = len(digest_text)
    ratio = round(max(0.0, 1.0 - digest_chars / raw_dump_chars), 4) if raw_dump_chars > 0 else 0.0
    return {
        "digest_text": digest_text,
        "selected_count": len(selected),
        "input_count": input_count,
        "skipped_invalid": skipped_invalid,
        "filtered_out": filtered_out,
        "dedup_skipped": dedup_skipped,
        "truncated_by_budget": truncated_by_budget,
        "raw_dump_chars": int(raw_dump_chars),
        "digest_chars": digest_chars,
        "char_reduction_ratio": ratio,
        "sensitive_redacted_count": sum(c["redactions"] for c in selected),
        "budget_chars": budget,
        "change_hit_count": sum(1 for c in selected if c["chg_hit"]),
    }


def extract_change_boxes(
    regions: list[dict], *, dx: float = 0, dy: float = 0
) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for region in regions or []:
        if not isinstance(region, dict) or "box" not in region:
            continue
        try:
            box = tuple(region["box"])
            if len(box) != 4:
                continue
            x = int(round(float(box[0]) + dx))
            y = int(round(float(box[1]) + dy))
            w = max(0, int(round(float(box[2]))))
            h = max(0, int(round(float(box[3]))))
        except (TypeError, ValueError, OverflowError):
            continue
        out.append((x, y, w, h))
    return out
