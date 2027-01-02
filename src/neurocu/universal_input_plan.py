"""通用输入动作计划器与防卡键安全校验（纯数学/数据模型，零系统接口调用）。

本模块只把高层动作字典编译为不可变 InputEvent 序列，并在纯内存中校验
按键与鼠标按钮的按下/松开配对，绝不执行任何真实键鼠操作。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "InputEvent",
    "plan_action",
    "validate_schedule",
    "plan_and_validate",
    "DryRunInputRecorder",
    "half_up_int",
    "normalize_key",
]

_VALID_KINDS = frozenset({
    "mouse_move_abs",
    "mouse_move_rel",
    "mouse_down",
    "mouse_up",
    "scroll",
    "key_down",
    "key_up",
    "text",
})

_ALLOWED_BUTTONS = frozenset({"left", "right", "middle"})


@dataclass(frozen=True)
class InputEvent:
    """不可变原子输入事件：kind、相对毫秒偏移、按 key 升序排列的 payload 元组。"""

    kind: str
    offset_ms: float
    payload: tuple[tuple[str, object], ...]

    def get(self, key: str, default: object = None) -> object:
        for k, v in self.payload:
            if k == key:
                return v
        return default


def _ev(kind: str, offset_ms: float, **kw: object) -> InputEvent:
    payload = tuple((k, kw[k]) for k in sorted(kw))
    return InputEvent(kind=kind, offset_ms=float(offset_ms), payload=payload)


def _to_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 不能是布尔值，当前为 {value!r}")
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} 必须是数值，不能是字符串/字节串，当前为 {value!r}")
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} 必须是可转换的有限数值，当前为 {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} 必须是有限数值（拒绝 NaN/Inf），当前为 {value!r}")
    return v


def _req_float(action: dict, name: str) -> float:
    if name not in action or action[name] is None:
        raise ValueError(f"缺少必填数值参数 {name!r}")
    return _to_finite_float(action[name], name)


def _clamp_float(action: dict, name: str, default: float, lo: float, hi: float) -> float:
    if name not in action or action[name] is None:
        return float(default)
    v = _to_finite_float(action[name], name)
    return float(min(hi, max(lo, v)))


def _clamp_int(action: dict, name: str, default: int, lo: int, hi: int) -> int:
    if name not in action or action[name] is None:
        return int(default)
    v = _to_finite_float(action[name], name)
    return int(min(hi, max(lo, int(round(v)))))


def _norm_button(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"button 必须是字符串，当前为 {value!r}")
    b = value.strip().lower()
    if b not in _ALLOWED_BUTTONS:
        raise ValueError(f"非法 button {value!r}，仅允许 left/right/middle")
    return b


def normalize_key(k: object) -> str:
    """规范化按键名：非空字符串、长度 <= 32，去首尾空格并转小写。"""
    if not isinstance(k, str):
        raise ValueError(f"key 必须是非空字符串，当前为 {k!r}")
    if len(k) > 32:
        raise ValueError(f"key 长度不能超过 32，当前长度 {len(k)}")
    out = k.strip().lower()
    if not out:
        raise ValueError("key 不能为空字符串或全空白字符")
    if len(out) > 32:
        raise ValueError(f"规范化后的 key 长度不能超过 32，当前长度 {len(out)}")
    return out


def half_up_int(v: object) -> int:
    """对称四舍五入（half-up）：v >= 0 取 floor(v+0.5)，否则 ceil(v-0.5)。"""
    f = _to_finite_float(v, "v")
    return math.floor(f + 0.5) if f >= 0 else math.ceil(f - 0.5)


def _split_int_segments(total: float, steps: int) -> list[int]:
    """整数分段零累计漂移：先整体取整再做相邻差（望远镜相消）。"""
    target = half_up_int(total)
    segs: list[int] = []
    prev = 0
    for i in range(1, steps + 1):
        cur = half_up_int(target * i / steps)
        segs.append(cur - prev)
        prev = cur
    return segs


def _compile_click(action: dict) -> list[InputEvent]:
    x = _req_float(action, "x")
    y = _req_float(action, "y")
    button = _norm_button(action.get("button", "left") if action.get("button") is not None else "left")
    clicks = _clamp_int(action, "clicks", 1, 1, 3)
    hold_ms = _clamp_float(action, "hold_ms", 30.0, 5.0, 500.0)
    interval_ms = _clamp_float(action, "interval_ms", 90.0, 20.0, 600.0)
    events = [_ev("mouse_move_abs", 0.0, x=x, y=y)]
    period = hold_ms + interval_ms
    for i in range(clicks):
        down_off = i * period
        events.append(_ev("mouse_down", down_off, button=button))
        events.append(_ev("mouse_up", down_off + hold_ms, button=button))
    return events


def _compile_move_abs(action: dict) -> list[InputEvent]:
    x = _req_float(action, "x")
    y = _req_float(action, "y")
    return [_ev("mouse_move_abs", 0.0, x=x, y=y)]


def _compile_move_rel(action: dict) -> list[InputEvent]:
    dx = _req_float(action, "dx")
    dy = _req_float(action, "dy")
    steps = _clamp_int(action, "steps", 1, 1, 100)
    duration_ms = _clamp_float(action, "duration_ms", 50.0, 0.0, 2000.0)
    segs_x = _split_int_segments(dx, steps)
    segs_y = _split_int_segments(dy, steps)
    return [
        _ev("mouse_move_rel", duration_ms * i / steps, dx=segs_x[i], dy=segs_y[i])
        for i in range(steps)
    ]


def _compile_drag(action: dict) -> list[InputEvent]:
    x1 = _req_float(action, "x1")
    y1 = _req_float(action, "y1")
    x2 = _req_float(action, "x2")
    y2 = _req_float(action, "y2")
    button = _norm_button(action.get("button", "left") if action.get("button") is not None else "left")
    steps = _clamp_int(action, "steps", 10, 1, 100)
    duration_ms = _clamp_float(action, "duration_ms", 200.0, 20.0, 2000.0)
    events = [
        _ev("mouse_move_abs", 0.0, x=x1, y=y1),
        _ev("mouse_down", 10.0, button=button),
    ]
    for i in range(1, steps + 1):
        if i == steps:
            px, py = float(x2), float(y2)
        else:
            px = float(x1 + (x2 - x1) * i / steps)
            py = float(y1 + (y2 - y1) * i / steps)
        off = 10.0 + (duration_ms - 20.0) * i / steps
        events.append(_ev("mouse_move_abs", off, x=px, y=py))
    events.append(_ev("mouse_up", duration_ms, button=button))
    return events


def _compile_scroll(action: dict) -> list[InputEvent]:
    delta = _req_float(action, "delta")
    steps = _clamp_int(action, "steps", 1, 1, 20)
    duration_ms = _clamp_float(action, "duration_ms", 60.0, 0.0, 1000.0)
    events: list[InputEvent] = []
    has_pos = action.get("x") is not None and action.get("y") is not None
    start_off = 0.0
    if has_pos:
        x = _req_float(action, "x")
        y = _req_float(action, "y")
        events.append(_ev("mouse_move_abs", 0.0, x=x, y=y))
        start_off = 10.0
    segs = _split_int_segments(delta, steps)
    for i in range(steps):
        off = start_off + duration_ms * i / steps
        events.append(_ev("scroll", off, delta=segs[i]))
    return events


def _compile_key(action: dict) -> list[InputEvent]:
    key = normalize_key(action.get("key"))
    hold_ms = _clamp_float(action, "hold_ms", 25.0, 5.0, 500.0)
    return [
        _ev("key_down", 0.0, key=key),
        _ev("key_up", hold_ms, key=key),
    ]


def _compile_key_hold(action: dict) -> list[InputEvent]:
    key = normalize_key(action.get("key"))
    duration_ms = _clamp_float(action, "duration_ms", 500.0, 10.0, 10000.0)
    return [
        _ev("key_down", 0.0, key=key),
        _ev("key_up", duration_ms, key=key),
    ]


def _compile_chord(action: dict) -> list[InputEvent]:
    raw_keys = action.get("keys")
    if not isinstance(raw_keys, (list, tuple)) or isinstance(raw_keys, (str, bytes)):
        raise ValueError(f"keys 必须是非空数组，当前为 {raw_keys!r}")
    if not (1 <= len(raw_keys) <= 6):
        raise ValueError(f"keys 长度必须在 1–6 之间，当前为 {len(raw_keys)}")
    keys = [normalize_key(k) for k in raw_keys]
    if len(set(keys)) != len(keys):
        raise ValueError(f"chord 内按键不允许重复：{keys!r}")
    n = len(keys)
    stagger_ms = 15.0
    events = [_ev("key_down", i * stagger_ms, key=k) for i, k in enumerate(keys)]
    for j, k in enumerate(reversed(keys)):
        events.append(_ev("key_up", n * stagger_ms + j * stagger_ms, key=k))
    return events


def _compile_type_text(action: dict) -> list[InputEvent]:
    text = action.get("text")
    if not isinstance(text, str):
        raise ValueError(f"text 必须是字符串，当前为 {text!r}")
    if len(text) > 2000:
        raise ValueError(f"text 长度不能超过 2000，当前为 {len(text)}")
    return [_ev("text", 0.0, text=text)]


_COMPILERS = {
    "click": _compile_click,
    "move_abs": _compile_move_abs,
    "move_rel": _compile_move_rel,
    "drag": _compile_drag,
    "scroll": _compile_scroll,
    "key": _compile_key,
    "key_hold": _compile_key_hold,
    "chord": _compile_chord,
    "type_text": _compile_type_text,
}


def plan_action(action: dict) -> list[InputEvent]:
    """把高层动作字典编译为有序原子输入事件列表（纯函数，末尾自检配对完整性）。"""
    if not isinstance(action, dict):
        raise ValueError(f"action 必须是 dict，当前为 {type(action).__name__}")
    atype = action.get("type")
    if not isinstance(atype, str) or atype not in _COMPILERS:
        raise ValueError(f"缺失或未知的 action.type：{atype!r}")
    events = _COMPILERS[atype](action)
    report = validate_schedule(events)
    if not report["ok"]:
        raise RuntimeError(f"计划器内部生成了未通过配平校验的事件序列：{report['errors']}")
    return events


def _is_valid_offset(off: object) -> bool:
    return (
        isinstance(off, (int, float))
        and not isinstance(off, bool)
        and math.isfinite(off)
    )


def validate_schedule(events: object) -> dict:
    """校验事件类型、时间偏移单调非负、按键/鼠标按钮按下与松开严格成对。"""
    try:
        seq = list(events) if not isinstance(events, list) else events
    except TypeError:
        return {
            "ok": False,
            "errors": [f"invalid_events_iterable:{type(events).__name__}"],
            "unclosed_keys": [],
            "unclosed_buttons": [],
            "total_ms": 0.0,
            "event_count": 0,
        }
    errors: list[str] = []
    pressed_keys: set[object] = set()
    pressed_buttons: set[object] = set()
    prev_offset: float | None = None
    total_ms = 0.0

    for ev in seq:
        if not isinstance(ev, InputEvent):
            errors.append(f"invalid_event_type:{type(ev).__name__}")
            continue
        kind = ev.kind
        if kind not in _VALID_KINDS:
            errors.append(f"invalid_kind:{kind}")
        off = ev.offset_ms
        if not _is_valid_offset(off) or off < 0:
            errors.append(f"invalid_offset:{off!r}")
        else:
            if prev_offset is not None and off < prev_offset:
                errors.append(f"offset_regress:{off}<{prev_offset}")
            prev_offset = float(off)
            total_ms = float(off)

        if kind == "key_down":
            k = ev.get("key")
            if not isinstance(k, str) or not k.strip():
                errors.append(f"invalid_key_payload:{k!r}")
            else:
                if k in pressed_keys:
                    errors.append(f"key_double_down:{k}")
                pressed_keys.add(k)
        elif kind == "key_up":
            k = ev.get("key")
            if not isinstance(k, str) or not k.strip():
                errors.append(f"invalid_key_payload:{k!r}")
            elif k not in pressed_keys:
                errors.append(f"key_up_without_down:{k}")
            else:
                pressed_keys.discard(k)
        elif kind == "mouse_down":
            b = ev.get("button")
            if not isinstance(b, str) or b not in _ALLOWED_BUTTONS:
                errors.append(f"invalid_button_payload:{b!r}")
            else:
                if b in pressed_buttons:
                    errors.append(f"button_double_down:{b}")
                pressed_buttons.add(b)
        elif kind == "mouse_up":
            b = ev.get("button")
            if not isinstance(b, str) or b not in _ALLOWED_BUTTONS:
                errors.append(f"invalid_button_payload:{b!r}")
            elif b not in pressed_buttons:
                errors.append(f"button_up_without_down:{b}")
            else:
                pressed_buttons.discard(b)

    unclosed_keys = sorted(str(k) for k in pressed_keys)
    unclosed_buttons = sorted(str(b) for b in pressed_buttons)
    if unclosed_keys:
        errors.append("unclosed_keys:" + ",".join(unclosed_keys))
    if unclosed_buttons:
        errors.append("unclosed_buttons:" + ",".join(unclosed_buttons))

    return {
        "ok": not errors,
        "errors": errors,
        "unclosed_keys": unclosed_keys,
        "unclosed_buttons": unclosed_buttons,
        "total_ms": float(total_ms) if seq else 0.0,
        "event_count": len(seq),
    }


def plan_and_validate(action: dict) -> dict:
    events = plan_action(action)
    return {"events": events, "validation": validate_schedule(events)}


class DryRunInputRecorder:
    """纯内存试运行记录器：只把校验通过的事件追加到内存 list，绝不发送真实输入。"""

    def __init__(self) -> None:
        self.history: list = []
        self.real_input_sent: bool = False

    def run(self, action: dict) -> dict:
        # 非法 action 由 plan_action 统一抛 ValueError；本方法原样透传该异常。
        result = plan_and_validate(action)
        events = result["events"]
        validation = result["validation"]
        ok = bool(validation["ok"])
        if ok:
            self.history.extend(events)
        return {
            "ok": ok,
            "events_added": len(events) if ok else 0,
            "duration_ms": validation["total_ms"],
            "history_len": len(self.history),
            "real_input_sent": False,
        }
