"""动作反馈归因与闭环验证核心：只做纯离线计划、回调沙箱执行与画面归因。"""

from __future__ import annotations

import math

import numpy as np

from neurocu.synth_arena import perceive_ego_compensated
from neurocu.universal_input_plan import plan_and_validate

DEFAULT_ALLOWED_ACTION_TYPES: tuple[str, ...] = (
    "click",
    "move_abs",
    "move_rel",
    "drag",
    "scroll",
    "key",
    "key_hold",
    "chord",
    "type_text",
)

_FORBIDDEN_KEYS = frozenset({"cmd", "command", "shell", "exec", "code", "python"})

__all__ = [
    "DEFAULT_ALLOWED_ACTION_TYPES",
    "point_to_box_dist",
    "classify_click_outcome",
    "execute_and_verify",
    "run_episode",
]


def point_to_box_dist(
    px: float,
    py: float,
    box: tuple[float, float, float, float],
) -> float:
    bx, by, bw, bh = box
    dx = max(float(bx) - px, 0.0, px - (float(bx) + float(bw)))
    dy = max(float(by) - py, 0.0, py - (float(by) + float(bh)))
    return float(math.hypot(dx, dy))


def classify_click_outcome(
    prev_frame: np.ndarray,
    next_frame: np.ndarray,
    *,
    click_xy: tuple[float, float],
    expected_radius: float = 28.0,
    expect_local_ui: bool = True,
    hud_height: int = 22,
    max_shift: int = 20,
    step: int = 2,
    cell: int = 16,
    threshold: float = 25.0,
    min_changed_cells: int = 1,
) -> dict:
    p = perceive_ego_compensated(
        prev_frame,
        next_frame,
        hud_height=hud_height,
        max_shift=max_shift,
        step=step,
        cell=cell,
        threshold=threshold,
    )
    sig_regions = [r for r in p["regions"] if r["changed_cells"] >= min_changed_cells]
    near_regions = [
        r
        for r in sig_regions
        if point_to_box_dist(click_xy[0], click_xy[1], r["box"]) <= expected_radius
    ]
    has_cam_pan = (
        abs(p["best_dx"]) >= 4 or abs(p["best_dy"]) >= 4
    ) and p["self_motion_score"] >= 0.5

    if expect_local_ui and near_regions:
        status, effect, reason = "confirmed", "local_ui_change", "点击附近出现预期局部界面变化"
    elif has_cam_pan:
        status, effect, reason = "confirmed", "ego_viewport_shift", "整体视角平移符合伴随放电预期"
    elif sig_regions:
        status, effect, reason = "unexpected_region", "remote_change", "变化出现在远离点击点的区域"
    else:
        status, effect, reason = "not_executed", "no_observable_change", "未观测到符合预期的画面变化"

    near_ids = {id(r) for r in near_regions}
    other_count = sum(1 for r in sig_regions if id(r) not in near_ids)
    return {
        "status": status,
        "effect": effect,
        "best_dx": p["best_dx"],
        "best_dy": p["best_dy"],
        "self_motion_score": p["self_motion_score"],
        "raw_changed_ratio": p["raw_changed_ratio"],
        "compensated_changed_ratio": p["compensated_changed_ratio"],
        "matched_regions": near_regions,
        "other_regions_count": other_count,
        "reason": reason,
    }


def _clean_reason(text: object, limit: int = 160) -> str:
    cleaned = " ".join(str(text).split())[:limit]
    return cleaned or "invalid action plan"


def execute_and_verify(
    action: dict,
    *,
    observe_fn,
    actuate_fn,
    effect_hint: dict | None = None,
    hud_height: int = 22,
    max_shift: int = 20,
) -> dict:
    if not callable(observe_fn):
        raise ValueError("observe_fn 必须可调用")
    if not callable(actuate_fn):
        raise ValueError("actuate_fn 必须可调用")

    if not isinstance(action, dict):
        return {
            "status": "blocked_invalid_plan",
            "effect": "safety_block",
            "reason": "action 必须是 dict",
            "actuate_called": False,
        }
    if any(isinstance(k, str) and k.lower() in _FORBIDDEN_KEYS for k in action):
        return {
            "status": "blocked_invalid_plan",
            "effect": "safety_block",
            "reason": "action 含禁止的危险键名",
            "actuate_called": False,
        }
    try:
        plan = plan_and_validate(action)
    except Exception as exc:
        return {
            "status": "blocked_invalid_plan",
            "effect": "safety_block",
            "reason": _clean_reason(exc),
            "actuate_called": False,
        }
    validation = plan.get("validation") if isinstance(plan, dict) else None
    if not isinstance(validation, dict) or validation.get("ok") is not True:
        errors = validation.get("errors", "validation not ok") if isinstance(validation, dict) else "validation missing"
        return {
            "status": "blocked_invalid_plan",
            "effect": "safety_block",
            "reason": _clean_reason(errors),
            "actuate_called": False,
        }

    prev = np.asarray(observe_fn())
    try:
        actuate_fn(plan["events"])
    except Exception as exc:
        return {
            "status": "actuator_error",
            "effect": "actuator_exception",
            "reason": str(exc)[:160],
            "actuate_called": True,
        }
    nxt = np.asarray(observe_fn())

    hint = effect_hint if isinstance(effect_hint, dict) else {}
    is_click = action["type"] == "click"
    if hint.get("click_xy") is not None:
        click_xy = (float(hint["click_xy"][0]), float(hint["click_xy"][1]))
    elif "x" in hint and "y" in hint:
        click_xy = (float(hint["x"]), float(hint["y"]))
    elif is_click:
        click_xy = (float(action["x"]), float(action["y"]))
    else:
        click_xy = (prev.shape[1] / 2.0, prev.shape[0] / 2.0)

    radius_v = hint.get("expected_radius")
    local_v = hint.get("expect_local_ui")
    hh_v = hint.get("hud_height")
    ms_v = hint.get("max_shift")
    result = classify_click_outcome(
        prev,
        nxt,
        click_xy=click_xy,
        expected_radius=28.0 if radius_v is None else float(radius_v),
        expect_local_ui=is_click if local_v is None else bool(local_v),
        hud_height=hud_height if hh_v is None else int(hh_v),
        max_shift=max_shift if ms_v is None else int(ms_v),
    )
    result.update(
        {
            "plan_validation_ok": True,
            "actuate_called": True,
            "event_count": len(plan["events"]),
            "action_type": action["type"],
        }
    )
    return result


def run_episode(
    observe_fn,
    actuate_fn,
    steps: list[dict],
    *,
    hud_height: int = 22,
    max_shift: int = 20,
) -> dict:
    records: list[dict] = []
    for item in steps:
        if not isinstance(item, dict) or "action" not in item:
            records.append(
                execute_and_verify(
                    None,
                    observe_fn=observe_fn,
                    actuate_fn=actuate_fn,
                    hud_height=hud_height,
                    max_shift=max_shift,
                )
            )
            continue
        records.append(
            execute_and_verify(
                item["action"],
                observe_fn=observe_fn,
                actuate_fn=actuate_fn,
                effect_hint=item.get("effect_hint"),
                hud_height=hud_height,
                max_shift=max_shift,
            )
        )

    summary = {
        "total": len(records),
        "confirmed": 0,
        "not_executed": 0,
        "unexpected_region": 0,
        "blocked_invalid_plan": 0,
        "actuator_error": 0,
        "success_rate": 0.0,
        "records": records,
    }
    for rec in records:
        status = rec.get("status")
        if status in ("confirmed", "not_executed", "unexpected_region", "blocked_invalid_plan", "actuator_error"):
            summary[status] += 1
    summary["success_rate"] = round(summary["confirmed"] / summary["total"], 4) if summary["total"] else 0.0
    return summary
