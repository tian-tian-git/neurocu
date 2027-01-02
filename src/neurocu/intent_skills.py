"""高层技能组合编译器（纯离线编译，绝不执行任何真实输入）。

把多步高层技能序列（sequence / click_points / key_combo_seq / turn_then_click）
展开为单动作列表，复用 universal_input_plan.plan_action 编译并用时间游标拼接，
强制安全间隔、总时长与事件数上限保护，产出全局通过 validate_schedule 的事件流，
以及供闭环归因使用的 expected 预期效果提示。
"""

from __future__ import annotations

import math

from neurocu.universal_input_plan import InputEvent, plan_action, validate_schedule

__all__ = [
    "SKILL_KINDS",
    "compile_skill",
    "events_to_dicts",
    "run_skill_dry_run",
]

SKILL_KINDS = ("sequence", "click_points", "key_combo_seq", "turn_then_click")


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} 必须是有限数值（不能是 bool/None），当前为 {value!r}")
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} 必须是有限数值，当前为 {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} 必须是有限数值（拒绝 NaN/Inf），当前为 {value!r}")
    return v


def _req_skill_float(skill: dict, key: str) -> float:
    if key not in skill or skill[key] is None:
        raise ValueError(f"缺少必填数值参数 {key!r}")
    return _finite_float(skill[key], key)


def _expand_skill(skill: dict) -> list[tuple[dict, dict]]:
    kind = skill["kind"]
    subs: list[tuple[dict, dict]] = []

    if kind == "sequence":
        actions = skill.get("actions")
        if not isinstance(actions, list) or not (1 <= len(actions) <= 200):
            raise ValueError("sequence.actions 必须是长度 1..200 的 list")
        for item in actions:
            if not isinstance(item, dict):
                raise ValueError("sequence.actions 的每个元素必须是 dict")
            subs.append((item, {"type": item.get("type")}))
        return subs

    if kind == "click_points":
        points = skill.get("points")
        if not isinstance(points, list) or not (1 <= len(points) <= 100):
            raise ValueError("click_points.points 必须是长度 1..100 的 list")
        button = skill.get("button", "left")
        has_hold = "hold_ms" in skill and skill["hold_ms"] is not None
        hold_ms = skill.get("hold_ms")
        for i, pt in enumerate(points):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"click_points.points[{i}] 必须是 [x, y] 二元序列")
            x = _finite_float(pt[0], f"points[{i}][0]")
            y = _finite_float(pt[1], f"points[{i}][1]")
            action = {"type": "click", "x": x, "y": y, "button": button, "clicks": 1}
            if has_hold:
                action["hold_ms"] = hold_ms
            label = {"type": "click", "point_index": i, "x": x, "y": y}
            subs.append((action, label))
        return subs

    if kind == "key_combo_seq":
        keys = skill.get("keys")
        if not isinstance(keys, list) or not (1 <= len(keys) <= 50):
            raise ValueError("key_combo_seq.keys 必须是长度 1..50 的 list")
        default_hold = skill.get("hold_ms", 40.0)
        for item in keys:
            if isinstance(item, str):
                action = {"type": "key", "key": item, "hold_ms": default_hold}
                subs.append((action, {"type": "key", "key_label": item}))
            elif isinstance(item, dict):
                if "chord" in item:
                    chord_keys = item["chord"]
                    if (
                        not isinstance(chord_keys, (list, tuple))
                        or isinstance(chord_keys, (str, bytes))
                        or not (1 <= len(chord_keys) <= 6)
                    ):
                        raise ValueError("key_combo_seq 的 chord 必须是长度 1..6 的按键 list")
                    action = {"type": "chord", "keys": chord_keys}
                    label_key = "+".join(str(k) for k in chord_keys)
                    subs.append((action, {"type": "chord", "key_label": label_key}))
                elif "key" in item:
                    action = {
                        "type": "key",
                        "key": item["key"],
                        "hold_ms": item.get("hold_ms", default_hold),
                    }
                    subs.append((action, {"type": "key", "key_label": item["key"]}))
                else:
                    raise ValueError("key_combo_seq 的 dict 项必须含 'chord' 或 'key'")
            else:
                raise ValueError(f"key_combo_seq 元素类型非法：{type(item).__name__}")
        return subs

    # turn_then_click
    dx = _req_skill_float(skill, "dx")
    dy = _req_skill_float(skill, "dy")
    x = _req_skill_float(skill, "x")
    y = _req_skill_float(skill, "y")
    button = skill.get("button", "left")
    move_action = {
        "type": "move_rel",
        "dx": dx,
        "dy": dy,
        "steps": skill.get("steps", 5),
        "duration_ms": skill.get("duration_ms", 120.0),
    }
    click_action = {"type": "click", "x": x, "y": y, "button": button, "clicks": 1}
    subs.append((move_action, {"type": "move_rel", "dx": dx, "dy": dy}))
    subs.append((click_action, {"type": "click", "x": float(x), "y": float(y)}))
    return subs


def _build_expected(subs: list[tuple[dict, dict]]) -> dict:
    types = [sa.get("type") for sa, _ in subs]
    click_subs = [sa for sa, _ in subs if sa.get("type") == "click"]
    last_click_xy = (
        [float(click_subs[-1]["x"]), float(click_subs[-1]["y"])] if click_subs else None
    )
    if types and all(t == "click" for t in types):
        expected = {
            "mode": "local_click_or_ui",
            "click_xy": last_click_xy,
            "expect_local_ui": True,
        }
    elif click_subs:
        # 混合序列（click + 其他动作）：建议调用方分步归因，此处给出整体偏好
        expected = {
            "mode": "composite",
            "click_xy": last_click_xy,
            "expect_local_ui": False,
        }
    else:
        expected = {"mode": "viewport_or_action", "expect_local_ui": False}
    expected["step_labels"] = [label for _, label in subs]
    return expected


def compile_skill(
    skill: dict,
    *,
    gap_ms: float = 60.0,
    max_events: int = 2000,
    max_total_duration_ms: float = 60000.0,
) -> dict:
    """把高层技能序列离线编译为全局时间单调、按键/按钮严格配对的 InputEvent 流。

    安全间隔规则（写死）：gap_ms 必须是 >= 0 的有限数值（拒绝 bool）；当
    0 < gap_ms < 10.0 时强制提升到安全下限 10.0 ms，防止极速连发打爆目标软件；
    gap_ms == 0 表示紧贴拼接（仍保证单调非递减与按下/松开配对）。

    预算硬闸：max_events 必须是正整数（拒绝 bool）；max_total_duration_ms 必须是
    正有限数。单个子动作累加前先检查总时长预算，追加事件时逐条检查事件数预算。

    expected 归因提示：
      - 纯 click：mode="local_click_or_ui"，expect_local_ui=True，click_xy 为末次点击坐标；
      - 无 click 的视角/键盘等序列：mode="viewport_or_action"，expect_local_ui=False；
      - 混合序列（既有 click 又有 move_rel/键盘/文本等）：mode="composite"，
        expect_local_ui=False，click_xy 为最后点击坐标或 None。composite 场景建议
        调用方分步执行与分步归因，这里的 expected 只给出整体偏好。

    本函数只在内存中生成数据，绝不发送任何真实输入（real_input_sent 恒为 False）。
    """
    gap_val = _finite_float(gap_ms, "gap_ms")
    if gap_val < 0:
        raise ValueError("gap_ms 必须 >= 0")
    gap_eff = 10.0 if (0.0 < gap_val < 10.0) else gap_val

    if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events <= 0:
        raise ValueError("max_events 必须是正整数（拒绝 bool）")
    duration_budget = _finite_float(max_total_duration_ms, "max_total_duration_ms")
    if duration_budget <= 0:
        raise ValueError("max_total_duration_ms 必须为正有限数")

    if not isinstance(skill, dict) or skill.get("kind") not in SKILL_KINDS:
        raise ValueError("unknown skill kind")

    subs = _expand_skill(skill)

    cursor = 0.0
    all_events: list[InputEvent] = []
    for idx, (sub_action, _label) in enumerate(subs):
        try:
            evs = plan_action(sub_action)
        except (ValueError, OverflowError, TypeError) as exc:
            raise ValueError(f"sub_action #{idx} invalid: {exc}") from None
        end_rel = max(ev.offset_ms for ev in evs)
        rounded_end = max(round(float(ev.offset_ms) + cursor, 4) for ev in evs)
        if cursor + end_rel > duration_budget or rounded_end > duration_budget:
            raise ValueError("skill exceeds max_total_duration_ms budget")
        for ev in evs:
            all_events.append(
                InputEvent(
                    kind=ev.kind,
                    offset_ms=round(float(ev.offset_ms) + cursor, 4),
                    payload=ev.payload,
                )
            )
            if len(all_events) > max_events:
                raise ValueError("skill exceeds max_events budget")
        cursor = round(cursor + end_rel + gap_eff, 4)

    validation = validate_schedule(all_events)
    if not validation["ok"]:
        raise RuntimeError(f"skill schedule failed self-check: {validation['errors']}")

    return {
        "ok": True,
        "kind": skill["kind"],
        "events": all_events,
        "validation": validation,
        "sub_action_count": len(subs),
        "event_count": len(all_events),
        "gap_ms_effective": round(gap_eff, 4),
        "expected": _build_expected(subs),
        "real_input_sent": False,
    }


def events_to_dicts(events) -> list[dict]:
    """把 InputEvent 序列转为可 JSON 序列化的 dict 列表。"""
    return [
        {
            "kind": ev.kind,
            "offset_ms": round(float(ev.offset_ms), 4),
            "payload": {k: v for k, v in ev.payload},
        }
        for ev in events
    ]


def run_skill_dry_run(skill: dict, **kwargs) -> dict:
    """离线试运行编译：返回的 events 与 schedule_dicts 均为 JSON 可序列化 dict 列表。"""
    res = compile_skill(skill, **kwargs)
    schedule_dicts = events_to_dicts(res["events"])
    res["schedule_dicts"] = schedule_dicts
    res["events"] = schedule_dicts
    return res
