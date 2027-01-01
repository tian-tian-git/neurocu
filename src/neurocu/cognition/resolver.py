"""Pure-stdlib ``TargetRef`` resolver over a list of ``UIElement`` snapshots.

Implements the ``TargetResolution`` contract documented at the bottom of
``neurocu/contracts.py`` and the ``SpatialWorldModel.resolve_target`` protocol::

    resolve_target_in_elements(target, elements, screen_w=0, screen_h=0, prev_point=None)
        -> TargetResolution

Safety rules (all covered by ``tests/test_resolver_binder.py``)
---------------------------------------------------------------
* ``target.by`` is whitelisted (``index | automation_id | name | text | bbox |
  point | runtime_id``); anything else - including injection-looking strings
  such as ``"__import__('os').system('calc')"`` - returns
  ``found=False, reason="invalid_target_by"``.  No ``eval``/``getattr`` is ever
  performed on model-provided strings.
* Empty queries are rejected: for ``name`` / ``text`` / ``automation_id`` the
  value must be a non-blank string, otherwise
  ``found=False, reason="empty_query_rejected"``.  An empty substring must never
  match every element (``"" in name`` would be True for all of them).
* Non-numeric index values (``"__import__"``) never raise ``ValueError``; they
  return ``found=False, reason="invalid_index_value"``.
* Disabled elements are never clickable: the best disabled candidate yields
  ``found=False, reason="target_disabled"`` with ``point=None`` and
  ``confidence <= 0.2``.
* Ambiguity is never resolved by guessing: two strong candidates that differ by
  less than ``0.10`` and sit at different positions (> 10 px apart) return
  ``found=False, ambiguous=True`` with both candidates listed.  Ghost duplicates
  (same name, IoU > 0.8, same place) are de-duplicated first so a button that is
  enumerated twice is not mistaken for two buttons.
* ``context_hint`` adds up to ``+0.20`` (times the token hit ratio against
  ``parent_chain`` + ``automation_id``).  The bonus is kept in the *ranking
  score* (which is why a hinted "确定" beats its unhinted twin even when both
  are exact matches) while the reported ``confidence`` is clamped to ``1.0``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from neurocu.contracts import BBox, Point, TargetRef, UIElement

ALLOWED_TARGET_BY: tuple[str, ...] = (
    "index", "automation_id", "name", "text", "bbox", "point", "runtime_id",
)

MIN_ACCEPT_SCORE = 0.65        # below this a text match is "no_confident_match"
AMBIGUITY_GAP = 0.10           # two candidates closer than this are ambiguous
CENTER_DISTINCT_PX = 10.0      # ... if their centres are further apart than this
DUP_IOU_THRESHOLD = 0.8        # ghost duplicates: same name and IoU above this
HINT_BONUS = 0.20
PREV_POINT_BONUS = 0.03
PREV_POINT_RADIUS = 500.0
DISABLED_SCORE_FACTOR = 0.3
DISABLED_CONFIDENCE_CAP = 0.2
POINT_CONFIDENCE = 0.9
BBOX_CONFIDENCE = 0.8
SEVERE_OUT_OF_SCREEN_PX = 500.0

_HINT_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+")
_MATCH_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+")


# ---------------------------------------------------------------------------
# Result contract
# ---------------------------------------------------------------------------
@dataclass
class TargetResolution:
    """Result of resolving a :class:`TargetRef` (fields per contracts.py notes)."""

    found: bool
    point: Optional[Point] = None
    bbox: Optional[BBox] = None
    element: Optional[UIElement] = None
    confidence: float = 0.0
    ambiguous: bool = False
    candidates: list[UIElement] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "found": bool(self.found),
            "point": self.point.to_list() if self.point is not None else None,
            "bbox": self.bbox.to_list() if self.bbox is not None else None,
            "element": self.element.to_compact_dict() if self.element is not None else None,
            "confidence": float(self.confidence),
            "ambiguous": bool(self.ambiguous),
            "candidates": [c.to_compact_dict() for c in self.candidates],
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------
def _fail(reason: str, confidence: float = 0.0, *, ambiguous: bool = False,
          candidates: Iterable[UIElement] = (), element: UIElement | None = None,
          bbox: BBox | None = None, point: Point | None = None) -> TargetResolution:
    return TargetResolution(
        found=False, point=point, bbox=bbox, element=element,
        confidence=float(confidence), ambiguous=ambiguous,
        candidates=list(candidates), reason=reason,
    )


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _numbers(value: Any) -> list[float] | None:
    """Return a list of floats from a list/tuple of numbers, else ``None``."""
    if not isinstance(value, (list, tuple)) or not value:
        return None
    out: list[float] = []
    for v in value:
        if isinstance(v, bool):
            return None
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            return None
    return out


def _tokenize_hint(hint: str) -> list[str]:
    """Split a context hint into Chinese runs and ASCII words (case-folded)."""
    return [t.casefold() for t in _HINT_TOKEN_RE.findall(hint) if t.strip()]


def _norm_text(value: str) -> str:
    return str(value).strip().casefold()


def _clamp_point(x: float, y: float, screen_w: int, screen_h: int) -> tuple[float, float]:
    if screen_w > 0 and screen_h > 0:
        x = min(max(x, 0.0), float(screen_w - 1))
        y = min(max(y, 0.0), float(screen_h - 1))
    return float(x), float(y)


def _match_kind_and_base_score(query: str, field_value: str) -> tuple[str, float] | None:
    """Score a text query against one element field.

    * exact (case-insensitive, stripped): 1.0
    * prefix: 0.85
    * substring: 0.78 + 0.07 * len(query)/len(field)  (shorter relative substring -> lower)
    * fuzzy (token Jaccard or normalized edit similarity >= 0.6): 0.5 + 0.35 * sim
    * below that: no candidate (``None``)
    """
    q = _norm_text(query)
    f = _norm_text(field_value)
    if not q or not f:
        return None
    if f == q:
        return ("exact", 1.0)
    if f.startswith(q):
        return ("prefix", 0.85)
    if q in f:
        ratio = len(q) / max(len(f), 1)
        return ("substring", 0.78 + 0.07 * min(1.0, ratio))
    qt = set(_MATCH_TOKEN_RE.findall(q))
    ft = set(_MATCH_TOKEN_RE.findall(f))
    union = qt | ft
    jaccard = (len(qt & ft) / len(union)) if union else 0.0
    edit_sim = 1.0 - _levenshtein(q, f) / max(len(q), len(f))
    sim = max(jaccard, edit_sim)
    if sim >= 0.6:
        return ("fuzzy", 0.5 + 0.35 * sim)
    return None


def _dedupe_ghosts(elements: list[UIElement]) -> list[UIElement]:
    """Merge ghost duplicates: same normalized name + IoU > 0.8 at the same place.

    The enabled copy wins over a disabled copy; otherwise the first one is kept.
    """
    kept: list[UIElement] = []
    for el in elements:
        merged = False
        for i, k in enumerate(kept):
            if k.bbox.iou(el.bbox) > DUP_IOU_THRESHOLD and _norm_text(k.name) == _norm_text(el.name):
                if (not k.is_enabled) and el.is_enabled:
                    kept[i] = el
                merged = True
                break
        if not merged:
            kept.append(el)
    return kept


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def resolve_target_in_elements(
    target: TargetRef,
    elements: list[UIElement],
    screen_w: int = 0,
    screen_h: int = 0,
    prev_point: tuple[float, float] | None = None,
) -> TargetResolution:
    """Resolve ``target`` against the current ``elements`` snapshot.

    ``screen_w`` / ``screen_h`` are only used for bounds checks (when > 0);
    ``prev_point`` is the last accepted point, used as a micro-bonus (<= 0.03
    within 500 px) that can never override text relevance or ambiguity rules.
    """
    if target is None or not isinstance(target, TargetRef):
        return _fail("invalid_target")
    by = target.by
    if not isinstance(by, str) or by not in ALLOWED_TARGET_BY:
        return _fail("invalid_target_by")

    els = [e for e in (elements or []) if e is not None]
    value = target.value

    # ---- index ------------------------------------------------------------
    if by == "index":
        if isinstance(value, bool):
            return _fail("invalid_index_value")
        try:
            idx = int(str(value).strip()) if isinstance(value, str) else int(value)
        except (TypeError, ValueError, OverflowError):
            return _fail("invalid_index_value")
        if isinstance(value, float) and not float(value).is_integer():
            return _fail("invalid_index_value")
        for el in els:
            if el.index == idx:
                if el.is_offscreen:
                    return _fail("target_offscreen", element=el, bbox=el.bbox)
                if not el.is_enabled:
                    return _fail("target_disabled", DISABLED_CONFIDENCE_CAP, element=el, bbox=el.bbox)
                cx, cy = _clamp_point(el.center().x, el.center().y, screen_w, screen_h)
                return TargetResolution(
                    found=True, point=Point(cx, cy), bbox=el.bbox, element=el,
                    confidence=1.0, ambiguous=False, candidates=[el], reason="index_exact",
                )
        return _fail("index_not_found")

    # ---- point ------------------------------------------------------------
    if by == "point":
        nums = _numbers(value)
        if nums is None or len(nums) < 2:
            return _fail("invalid_point_value")
        x, y = nums[0], nums[1]
        clamped = False
        if screen_w > 0 and screen_h > 0:
            if (x < -SEVERE_OUT_OF_SCREEN_PX or x > screen_w + SEVERE_OUT_OF_SCREEN_PX
                    or y < -SEVERE_OUT_OF_SCREEN_PX or y > screen_h + SEVERE_OUT_OF_SCREEN_PX):
                return _fail("point_out_of_screen")
            cx, cy = _clamp_point(x, y, screen_w, screen_h)
            clamped = (cx != x) or (cy != y)
        else:
            cx, cy = x, y
        return TargetResolution(
            found=True, point=Point(cx, cy), bbox=None, element=None,
            confidence=POINT_CONFIDENCE, ambiguous=False, candidates=[],
            reason="raw_pixel_point_clamped" if clamped else "raw_pixel_point",
        )

    # ---- bbox -------------------------------------------------------------
    if by == "bbox":
        nums = _numbers(value)
        if nums is None or len(nums) != 4:
            return _fail("invalid_bbox_value")
        x, y, w, h = nums
        if w <= 0 or h <= 0:
            return _fail("invalid_bbox_value")
        box = BBox.from_xywh_list([x, y, w, h])
        if screen_w > 0 and screen_h > 0:
            if (box.cx < -SEVERE_OUT_OF_SCREEN_PX or box.cx > screen_w + SEVERE_OUT_OF_SCREEN_PX
                    or box.cy < -SEVERE_OUT_OF_SCREEN_PX or box.cy > screen_h + SEVERE_OUT_OF_SCREEN_PX):
                return _fail("bbox_out_of_screen")
        cx, cy = _clamp_point(box.cx, box.cy, screen_w, screen_h)
        return TargetResolution(
            found=True, point=Point(cx, cy), bbox=box, element=None,
            confidence=BBOX_CONFIDENCE, ambiguous=False, candidates=[], reason="raw_bbox_center",
        )

    # ---- runtime_id -------------------------------------------------------
    if by == "runtime_id":
        if value is None:
            return _fail("empty_query_rejected")

        def _norm_rid(v: Any) -> tuple[str, ...]:
            if isinstance(v, (list, tuple)):
                return tuple(str(x) for x in v)
            return (str(v),)

        want = _norm_rid(value)
        if not want or want == ("",):
            return _fail("empty_query_rejected")
        for el in els:
            if _norm_rid(el.runtime_id) == want:
                if el.is_offscreen:
                    return _fail("target_offscreen", element=el, bbox=el.bbox)
                if not el.is_enabled:
                    return _fail("target_disabled", DISABLED_CONFIDENCE_CAP, element=el, bbox=el.bbox)
                cx, cy = _clamp_point(el.center().x, el.center().y, screen_w, screen_h)
                return TargetResolution(
                    found=True, point=Point(cx, cy), bbox=el.bbox, element=el,
                    confidence=1.0, ambiguous=False, candidates=[el], reason="runtime_id_exact",
                )
        return _fail("runtime_id_not_found")

    # ---- text-like: name / text / automation_id ---------------------------
    if not isinstance(value, str) or not value.strip():
        return _fail("empty_query_rejected")
    query = value.strip()

    visible = [el for el in els if not el.is_offscreen]
    visible = _dedupe_ghosts(visible)

    hint_tokens: list[str] = []
    if isinstance(target.context_hint, str) and target.context_hint.strip():
        hint_tokens = _tokenize_hint(target.context_hint)

    scored: list[dict[str, Any]] = []
    for el in visible:
        if by == "automation_id":
            field_value = str(el.automation_id or "")
        else:  # name / text both match the visible Name
            field_value = str(el.name or "")
        if not field_value.strip():
            continue
        match = _match_kind_and_base_score(query, field_value)
        if match is None:
            continue
        kind, base = match
        raw = base
        hint_ratio = 0.0
        if hint_tokens:
            parent_text = " ".join(str(p) for p in el.parent_chain).casefold()
            aid_text = str(el.automation_id or "").casefold()
            hits = sum(1 for t in hint_tokens if t in parent_text or t in aid_text)
            hint_ratio = hits / len(hint_tokens)
            raw += HINT_BONUS * hint_ratio
        dist = None
        if prev_point is not None:
            c = el.center()
            dist = math.hypot(c.x - float(prev_point[0]), c.y - float(prev_point[1]))
            raw += PREV_POINT_BONUS * max(0.0, 1.0 - dist / PREV_POINT_RADIUS)
        disabled = not el.is_enabled
        if disabled:
            raw *= DISABLED_SCORE_FACTOR
        scored.append({
            "el": el, "kind": kind, "raw": raw, "hint_ratio": hint_ratio,
            "disabled": disabled, "dist": dist if dist is not None else float("inf"),
        })

    if not scored:
        return _fail("no_candidates")

    scored.sort(key=lambda c: (-c["raw"], c["disabled"], c["dist"], c["el"].index))
    best = scored[0]
    best_el: UIElement = best["el"]
    best_raw: float = best["raw"]

    # Disabled best candidate -> never clickable.
    if best["disabled"]:
        conf = round(min(DISABLED_CONFIDENCE_CAP, best_raw, 1.0), 3)
        return _fail(
            "target_disabled", conf, element=best_el, bbox=best_el.bbox,
            candidates=[c["el"] for c in scored[:2]],
        )

    if best_raw < MIN_ACCEPT_SCORE:
        return _fail(
            "no_confident_match", round(min(best_raw, 1.0), 3),
            candidates=[c["el"] for c in scored[:2]],
        )

    # Ambiguity: strong runner-up, close score, distinct position.
    if len(scored) >= 2:
        second = scored[1]
        if second["raw"] > 0 and (best_raw - second["raw"]) < AMBIGUITY_GAP:
            c1, c2 = best_el.center(), second["el"].center()
            if math.hypot(c1.x - c2.x, c1.y - c2.y) > CENTER_DISTINCT_PX:
                return _fail(
                    "ambiguous_candidates", round(min(best_raw, 1.0), 3), ambiguous=True,
                    candidates=[best_el, second["el"]],
                )

    cx, cy = _clamp_point(best_el.center().x, best_el.center().y, screen_w, screen_h)
    reason = f"matched_{best['kind']}" + ("_hint" if best["hint_ratio"] > 0 else "")
    return TargetResolution(
        found=True, point=Point(cx, cy), bbox=best_el.bbox, element=best_el,
        confidence=round(min(best_raw, 1.0), 3), ambiguous=False,
        candidates=[best_el], reason=reason,
    )
