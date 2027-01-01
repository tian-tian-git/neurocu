"""MotorAction 解析、别名归一、风险分级、白名单与坐标清洗。

安全约定：
- 动作白名单与 TargetRef.by 白名单严格限定；任何魔术名 / 代码注入字符串一律拒绝。
- ``dy`` 别名**明确拒绝**：旧 KimiCU MCP 的 ``dy`` 正负号与契约相反，本层只认
  ``scroll_y``（正数向下，负数向上），``scrollY`` 可作为同义别名接受。
- ``type_text`` 空文本、``target.by="text"`` 空值一律拒绝，防止误匹配全屏第一个元素。
- 坐标：负数 clamp 到 0，绝对值 > 20000 判幻觉拒绝；传入 screen_w/screen_h 时，
  超过屏幕尺寸 1.2 倍判无效，轻度越界 clamp 到屏幕内并标 ``meta["coord_clamped"]=True``。
  所有来自模型 x/y/point/point_norm 的坐标都标 ``meta["low_confidence_coord"]=True``，
  由上层 FireTimeBinder 在发射瞬间重绑定。
- 0–1000 归一化坐标（``point_norm`` 或 ``meta.coord_space="norm1000"``）原样保留为
  归一化数值并标注 ``meta["coord_space"]="norm1000"``，交由上层调用
  ``neurocu.contracts.from_norm1000`` 换算，禁止与物理像素混用。
"""
from __future__ import annotations

import math
import unicodedata
from typing import Any, Iterable, Iterator, Optional

from neurocu.contracts import ActionType, MotorAction, TargetRef
from .stream_parser import iter_sse_json_objects

ALLOWED_ACTIONS = frozenset({
    "click", "double_click", "right_click", "type_text", "press_key",
    "scroll", "drag", "wait", "foveate", "done", "fail", "ask_human",
})

TARGET_BY_WHITELIST = frozenset({
    "index", "automation_id", "name", "text", "bbox", "point", "runtime_id",
})

RISK_WHITELIST = frozenset({"normal", "caution", "critical"})

def _norm_key_combo(text: str) -> str:
    aliases = {"delete": "del", "control": "ctrl"}
    parts = []
    for part in str(text or "").split("+"):
        p = part.strip().lower().replace(" ", "")
        if p:
            parts.append(aliases.get(p, p))
    return "+".join(sorted(parts))


# S15/M05：规范化后比对的 critical 热键集合（含 ctrl+alt+del 与 win+r，delete/del 同义）
CRITICAL_KEYS = frozenset(
    _norm_key_combo(k)
    for k in ("del", "shift+del", "alt+f4", "ctrl+alt+del", "win+r")
)


def _norm_keyword_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    return "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
CRITICAL_TEXT_KEYWORDS = ("转账", "支付", "密码", "身份证", "付款", "银行卡", "验证码")
CRITICAL_TARGET_KEYWORDS = ("转账", "支付", "付款", "删除", "发送", "授权", "权限确认")

MAX_ABS_PIXEL = 20000
MAX_INDEX = 100000
MAX_TEXT_LEN = 500


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _coerce_int(val: Any, default: int, lo: int = 0, hi: int = 600000) -> int:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, float) and not math.isfinite(val):
        return default
    try:
        n = int(val)
    except (ValueError, TypeError, OverflowError):
        return default
    return max(lo, min(hi, n))


def _clean_pair(
    raw: Any,
    *,
    norm1000: bool,
    screen_w: Optional[int],
    screen_h: Optional[int],
    meta: dict,
) -> Optional[tuple[float, float]]:
    """清洗二元组坐标，失败返回 None，越界被 clamp 时写 meta['coord_clamped']。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    a, b = raw
    if not (_is_number(a) and _is_number(b)):
        return None
    x, y = float(a), float(b)
    if norm1000:
        cx = max(0.0, min(1000.0, x))
        cy = max(0.0, min(1000.0, y))
        if (cx, cy) != (x, y):
            meta["coord_clamped"] = True
        return cx, cy

    if abs(x) > MAX_ABS_PIXEL or abs(y) > MAX_ABS_PIXEL:
        return None
    if screen_w is not None and screen_w > 0 and x > screen_w * 1.2:
        return None
    if screen_h is not None and screen_h > 0 and y > screen_h * 1.2:
        return None
    cx = max(0.0, x)
    cy = max(0.0, y)
    if screen_w is not None and screen_w > 0:
        cx = min(cx, float(screen_w))
    if screen_h is not None and screen_h > 0:
        cy = min(cy, float(screen_h))
    if (cx, cy) != (x, y):
        meta["coord_clamped"] = True
    return cx, cy


def _parse_target(
    raw_target: Any,
    *,
    norm1000: bool,
    screen_w: Optional[int],
    screen_h: Optional[int],
    meta: dict,
) -> tuple[Optional[TargetRef], str]:
    if not isinstance(raw_target, dict):
        return None, "invalid_target"
    raw_by = raw_target.get("by")
    if not isinstance(raw_by, str):
        return None, "target_by_not_allowed"
    by = raw_by.strip().lower()
    if by not in TARGET_BY_WHITELIST or "__" in by:
        return None, "target_by_not_allowed"
    value = raw_target.get("value")
    context_hint = str(raw_target.get("context_hint") or "")[:200]

    if by == "index":
        if isinstance(value, bool):
            return None, "invalid_target_index"
        if isinstance(value, int):
            idx = value
        elif isinstance(value, str) and value.strip().isdigit():
            idx = int(value.strip())
        else:
            return None, "invalid_target_index"
        if idx < 0 or idx > MAX_INDEX:
            return None, "invalid_target_index"
        return TargetRef("index", idx, context_hint), "ok"

    if by in ("text", "name", "automation_id"):
        if not isinstance(value, str):
            return None, f"invalid_target_{by}_value"
        cleaned = value.strip()
        if not cleaned:
            return None, f"empty_target_{by}_rejected"
        if len(cleaned) > MAX_TEXT_LEN:
            return None, f"invalid_target_{by}_value"
        return TargetRef(by, cleaned, context_hint), "ok"

    if by == "point":
        pair = _clean_pair(value, norm1000=norm1000, screen_w=screen_w, screen_h=screen_h, meta=meta)
        if pair is None:
            return None, "invalid_target_point"
        return TargetRef("point", [pair[0], pair[1]], context_hint), "ok"

    if by == "bbox":
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            return None, "invalid_target_bbox"
        vals = value
        if not all(_is_number(v) for v in vals):
            return None, "invalid_target_bbox"
        x, y, w, h = (float(v) for v in vals)
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > MAX_ABS_PIXEL or y + h > MAX_ABS_PIXEL:
            return None, "invalid_target_bbox"
        if screen_w is not None and screen_w > 0 and x + w > screen_w * 1.2:
            return None, "invalid_target_bbox"
        if screen_h is not None and screen_h > 0 and y + h > screen_h * 1.2:
            return None, "invalid_target_bbox"
        return TargetRef("bbox", [int(x), int(y), int(w), int(h)], context_hint), "ok"

    # runtime_id: 仅允许数字序列，拒绝任意字符串注入
    if not isinstance(value, (list, tuple)) or not (1 <= len(value) <= 16):
        return None, "invalid_target_runtime_id"
    if not all((isinstance(v, int) and not isinstance(v, bool) and v >= 0) or
               (isinstance(v, str) and v.strip().isdigit()) for v in value):
        return None, "invalid_target_runtime_id"
    return TargetRef("runtime_id", [int(v) for v in value], context_hint), "ok"


def sanitize_action(
    raw: Any,
    screen_w: Optional[int] = None,
    screen_h: Optional[int] = None,
) -> tuple[Optional[MotorAction], str]:
    """严格清洗单个模型输出 dict，返回 ``(MotorAction | None, reason)``。"""
    if not isinstance(raw, dict):
        return None, "not_a_dict"

    # dy 别名正负号与契约相反，直接拒绝，防混淆
    if "dy" in raw:
        return None, "dy_alias_rejected_use_scroll_y"

    raw_type = raw.get("action_type")
    if raw_type is None:
        raw_type = raw.get("action")
    if raw_type is None:
        raw_type = raw.get("type")
    if not isinstance(raw_type, str):
        return None, "missing_action_type"
    action_name = raw_type.strip().lower()
    if action_name not in ALLOWED_ACTIONS:
        return None, "unknown_action_type"

    meta = dict(raw.get("meta")) if isinstance(raw.get("meta"), dict) else {}
    # R10 修复：剥离模型自报的信任/证据字段，L5 只能由验证器独立校验授予
    for _trust_key in ("business_verified", "evidence_level", "trusted", "verified"):
        meta.pop(_trust_key, None)
    expected = dict(raw.get("expected")) if isinstance(raw.get("expected"), dict) else {}
    norm1000 = (
        str(meta.get("coord_space") or "").strip().lower() == "norm1000"
        or "point_norm" in raw
    )
    if norm1000:
        meta["coord_space"] = "norm1000"

    # 目标引用：优先语义 target；否则由 x/y / point / point_norm 自动构造低置信 point 引用
    target: Optional[TargetRef] = None
    if "target" in raw and raw.get("target") is not None:
        target, reason = _parse_target(
            raw["target"], norm1000=norm1000, screen_w=screen_w, screen_h=screen_h, meta=meta
        )
        if target is None:
            return None, reason
    else:
        coord_pair: Optional[tuple[float, float]] = None
        if "point_norm" in raw:
            coord_pair = _clean_pair(raw["point_norm"], norm1000=True, screen_w=None, screen_h=None, meta=meta)
        elif "point" in raw:
            coord_pair = _clean_pair(raw["point"], norm1000=norm1000, screen_w=screen_w, screen_h=screen_h, meta=meta)
        elif "x" in raw or "y" in raw:
            if "x" not in raw or "y" not in raw:
                return None, "incomplete_coord"
            coord_pair = _clean_pair([raw["x"], raw["y"]], norm1000=norm1000,
                                     screen_w=screen_w, screen_h=screen_h, meta=meta)
        if "x" in raw or "y" in raw or "point" in raw or "point_norm" in raw:
            if coord_pair is None:
                return None, "invalid_coord"
            target = TargetRef("point", [coord_pair[0], coord_pair[1]])
            meta["low_confidence_coord"] = True

    # 文本与键名（keys / key -> text 仅用于 press_key）
    text_raw = raw.get("text")
    if text_raw is None and action_name == "press_key":
        text_raw = raw.get("keys")
        if text_raw is None:
            text_raw = raw.get("key")
    if text_raw is None:
        text = ""
    elif isinstance(text_raw, str):
        text = text_raw
    else:
        return None, "invalid_text"

    if action_name == "type_text" and not text.strip():
        return None, "empty_text_rejected"
    if action_name == "press_key" and not text.strip():
        return None, "empty_key_rejected"

    # 滚动：只认 scroll_y / scrollY（正数向下），dy 已在开头拒绝
    scroll_y = _coerce_int(raw.get("scroll_y", raw.get("scrollY", 0)), 0, -100000, 100000)
    scroll_x = _coerce_int(raw.get("scroll_x", 0), 0, -100000, 100000)

    # 拖拽终点坐标
    to_x: Optional[float] = None
    to_y: Optional[float] = None
    if "to_x" in raw or "to_y" in raw:
        if "to_x" not in raw or "to_y" not in raw:
            return None, "incomplete_drag_target"
        end = _clean_pair([raw["to_x"], raw["to_y"]], norm1000=norm1000,
                          screen_w=screen_w, screen_h=screen_h, meta=meta)
        if end is None:
            return None, "invalid_drag_target"
        to_x, to_y = end
        meta["low_confidence_coord"] = True

    # 风险分级：统一 strip().lower()，敏感动作强制升级为 critical
    risk = str(raw.get("risk") or "normal").strip().lower()
    if risk not in RISK_WHITELIST:
        risk = "normal"
    if action_name == "press_key":
        norm_key = _norm_key_combo(text)
        if norm_key in CRITICAL_KEYS:
            risk = "critical"
    norm_text_kw = _norm_keyword_text(text)
    if action_name == "type_text" and any(k in norm_text_kw for k in CRITICAL_TEXT_KEYWORDS):
        risk = "critical"
    if target is not None and target.by in ("text", "name") and isinstance(target.value, str):
        norm_target_kw = _norm_keyword_text(target.value)
        if any(k in norm_target_kw for k in CRITICAL_TARGET_KEYWORDS):
            risk = "critical"

    action = MotorAction(
        action_type=ActionType(action_name),
        target=target,
        x=target.value[0] if target is not None and target.by == "point" and isinstance(target.value, list) else None,
        y=target.value[1] if target is not None and target.by == "point" and isinstance(target.value, list) else None,
        text=text,
        scroll_y=scroll_y,
        scroll_x=scroll_x,
        duration_ms=_coerce_int(raw.get("duration_ms"), 0),
        to_x=to_x,
        to_y=to_y,
        timeout_ms=_coerce_int(raw.get("timeout_ms"), 5000),
        risk=risk,
        expected=expected,
        meta=meta,
    )
    return action, "ok"


def parse_stream_actions(
    chunks: Iterable[str | bytes],
    raw_text: bool = False,
    screen_w: Optional[int] = None,
    screen_h: Optional[int] = None,
) -> Iterator[MotorAction]:
    """流式解析并清洗，逐个 yield 合法 MotorAction，静默跳过畸形对象。"""
    for obj in iter_sse_json_objects(chunks, raw_text=raw_text):
        action, _reason = sanitize_action(obj, screen_w=screen_w, screen_h=screen_h)
        if action is not None:
            yield action
