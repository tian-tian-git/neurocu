"""端到端纯离线仿生 CU 整车演示：全链路内存沙箱，输出可序列化 JSON。"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from neurocu.closed_loop_core import execute_and_verify
from neurocu.intent_skills import compile_skill
from neurocu.roi_tracker import extract_template, track_target
from neurocu.scene_digest import summarize_scene
from neurocu.synth_arena import (
    default_config,
    init_state,
    perceive_ego_compensated,
    render_frame,
    step_sim,
)
from neurocu.universal_input_plan import validate_schedule
from neurocu.vlm_gateway import (
    PrivacyGateError,
    VLMPolicy,
    build_chat_request,
    parse_and_plan_vlm_actions,
)

__all__ = ["DEMO_NAME", "run_synth_pipeline_demo", "main"]

DEMO_NAME = "NeuroCU-SynthPipeline-Demo-1.0"


def _stage1_digest() -> dict[str, Any]:
    password_box = (40, 10, 180, 32)
    skill_box = (120, 60, 120, 36)
    els: list[dict[str, Any]] = [
        {
            "name": "密码框",
            "control_type": "Edit",
            "bbox": password_box,
            "is_password": True,
            "value": "Stage1SecretPwd",
        },
        {
            "name": "技能释放",
            "control_type": "Button",
            "bbox": skill_box,
            "automation_id": "btn_skill_release",
        },
    ]
    labels = [
        ("角色面板", "Button"), ("背包", "Button"), ("装备", "TabItem"),
        ("任务追踪", "Text"), ("世界地图", "Button"), ("队伍列表", "ListItem"),
        ("聊天输入", "Edit"), ("邮件", "Button"), ("成就", "Button"),
        ("设置", "Button"), ("小地图", "Pane"), ("血条数值", "Text"),
        ("能量条数值", "Text"), ("活动入口", "Button"),
    ]
    for i, (name, ctype) in enumerate(labels):
        els.append({
            "name": name,
            "control_type": ctype,
            "bbox": (20 + (i % 4) * 150, 120 + (i // 4) * 50, 120, 32),
        })

    res = summarize_scene(els, change_boxes=[skill_box], budget_chars=450)
    digest_text = res["digest_text"]
    password_leaked = "Stage1SecretPwd" in digest_text
    assert len(digest_text) <= 450
    assert password_leaked is False
    assert 0.0 <= res["char_reduction_ratio"] <= 1.0
    return {
        "budget_chars": 450,
        "digest_chars": int(res["digest_chars"]),
        "char_reduction_ratio": float(res["char_reduction_ratio"]),
        "password_leaked": password_leaked,
        "digest_preview": digest_text[:120],
    }


def _stage2_vlm(seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    frame = rng.integers(0, 256, size=(300, 480, 3), dtype=np.uint8)
    req = build_chat_request(
        "http://127.0.0.1:11434/v1",
        "local-qwen-vl",
        "点击技能释放按钮",
        frame,
        policy=VLMPolicy(max_image_side=240),
    )
    meta = req["meta"]
    sw, sh = int(meta["sent_width"]), int(meta["sent_height"])
    ow, oh = int(meta["orig_width"]), int(meta["orig_height"])
    assert (ow, oh) == (480, 300)
    assert (sw, sh) == (240, 150)

    sent_x = round(160.0 * sw / ow, 6)
    sent_y = round(100.0 * sh / oh, 6)
    fake_response = json.dumps({"actions": [{"type": "click", "x": sent_x, "y": sent_y}]})
    parsed = parse_and_plan_vlm_actions(
        fake_response,
        orig_width=ow,
        orig_height=oh,
        sent_width=sw,
        sent_height=sh,
    )
    actions = parsed["actions"]
    assert len(actions) >= 1
    assert len(parsed["rejected"]) == 0
    assert abs(actions[0]["x"] - 160.0) <= 2.0
    assert abs(actions[0]["y"] - 100.0) <= 2.0

    cloud_blocked = False
    try:
        build_chat_request(
            "https://api.example.com/v1",
            "cloud-vl",
            "test",
            frame,
            policy=VLMPolicy(),
        )
    except PrivacyGateError:
        cloud_blocked = True
    assert cloud_blocked is True

    stage = {
        "sent_width": sw,
        "sent_height": sh,
        "cloud_blocked_by_default": cloud_blocked,
        "parsed_action_count": len(actions),
        "rejected_count": len(parsed["rejected"]),
        "mapped_x": round(float(actions[0]["x"]), 2),
        "mapped_y": round(float(actions[0]["y"]), 2),
    }
    return stage, actions


def _stage3_skill(actions: list[dict[str, Any]]) -> dict[str, Any]:
    sub_actions = [actions[0], {"type": "key", "key": "space"}]
    compiled = compile_skill({"kind": "sequence", "actions": sub_actions})
    validation = validate_schedule(compiled["events"])
    schedule_ok = bool(validation["ok"])
    real_input_sent = bool(compiled["real_input_sent"])
    assert compiled["ok"] is True
    assert schedule_ok is True
    assert real_input_sent is False
    assert compiled["sub_action_count"] >= 2
    assert compiled["event_count"] > 0
    return {
        "sub_action_count": int(compiled["sub_action_count"]),
        "event_count": int(compiled["event_count"]),
        "schedule_ok": schedule_ok,
        "real_input_sent": real_input_sent,
    }


def _stage4_ui() -> dict[str, Any]:
    canvas = np.zeros((240, 360, 3), dtype=np.uint8)
    canvas[:] = (34, 40, 52)
    canvas[216:240, :] = (18, 20, 26)
    bx, by, bw, bh = 100, 60, 80, 36
    normal_color = (70, 160, 240)
    cooldown_color = (110, 115, 120)
    canvas[by:by + bh, bx:bx + bw] = normal_color

    state = {"cooling": False, "observes": 0, "actuates": 0}

    def observe_fn() -> np.ndarray:
        state["observes"] += 1
        return canvas.copy()

    def actuate_fn(events) -> None:
        state["actuates"] += 1
        cx: float | None = None
        cy: float | None = None
        for ev in events:
            kind = getattr(ev, "kind", None)
            if kind == "mouse_move_abs":
                cx, cy = float(ev.get("x")), float(ev.get("y"))
            elif kind == "mouse_down":
                button = ev.get("button")
                if (
                    button == "left"
                    and cx is not None
                    and cy is not None
                    and bx <= cx <= bx + bw
                    and by <= cy <= by + bh
                    and not state["cooling"]
                ):
                    canvas[by:by + bh, bx:bx + bw] = cooldown_color
                    state["cooling"] = True

    hint = {"click_xy": [140, 78], "expect_local_ui": True, "expected_radius": 30}
    first = execute_and_verify(
        {"type": "click", "x": 140, "y": 78},
        observe_fn=observe_fn,
        actuate_fn=actuate_fn,
        effect_hint=hint,
        hud_height=24,
        max_shift=16,
    )
    assert first["status"] == "confirmed"
    assert first["effect"] == "local_ui_change"

    cooldown = execute_and_verify(
        {"type": "click", "x": 140, "y": 78},
        observe_fn=observe_fn,
        actuate_fn=actuate_fn,
        effect_hint=hint,
        hud_height=24,
        max_shift=16,
    )
    assert cooldown["status"] == "not_executed"

    before_invalid = state["observes"] + state["actuates"]
    invalid = execute_and_verify(
        {"type": "click", "x": float("nan"), "y": 78},
        observe_fn=observe_fn,
        actuate_fn=actuate_fn,
        effect_hint=hint,
        hud_height=24,
        max_shift=16,
    )
    after_invalid = state["observes"] + state["actuates"]
    delta = after_invalid - before_invalid
    assert invalid["status"] == "blocked_invalid_plan"
    assert delta == 0

    return {
        "first_click_status": first["status"],
        "first_click_effect": first["effect"],
        "cooldown_click_status": cooldown["status"],
        "invalid_action_status": invalid["status"],
        "callbacks_after_invalid": int(delta),
    }


def _stage5_ego(seed: int) -> dict[str, Any]:
    cfg = default_config(400, 300)
    s0 = init_state(cfg, n_targets=0, seed=seed)
    f0 = render_frame(s0, cfg)
    s1 = step_sim(s0, {"cam_dx": 10, "cam_dy": 6})
    f1 = render_frame(s1, cfg)

    current = {"frame": f0}

    def observe_fn() -> np.ndarray:
        return current["frame"].copy()

    def actuate_fn(events) -> None:
        assert len(events) > 0
        current["frame"] = f1

    res = execute_and_verify(
        {"type": "move_rel", "dx": 20, "dy": 10, "steps": 2},
        observe_fn=observe_fn,
        actuate_fn=actuate_fn,
        effect_hint={"expect_local_ui": False, "click_xy": [200, 150]},
        hud_height=cfg.hud_height,
        max_shift=20,
    )
    assert res["status"] == "confirmed"
    assert res["effect"] == "ego_viewport_shift"

    p = perceive_ego_compensated(
        f0, f1, hud_height=cfg.hud_height, max_shift=20, step=2
    )
    best_dx, best_dy = int(p["best_dx"]), int(p["best_dy"])
    assert abs(best_dx - (-10)) <= 1
    assert abs(best_dy - (-6)) <= 1
    assert p["compensated_changed_ratio"] < p["raw_changed_ratio"] * 0.5

    return {
        "status": res["status"],
        "effect": res["effect"],
        "best_dx": best_dx,
        "best_dy": best_dy,
        "raw_changed_ratio": float(p["raw_changed_ratio"]),
        "compensated_changed_ratio": float(p["compensated_changed_ratio"]),
    }


def _stage6_track(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed) + 101)
    base = rng.integers(0, 256, size=(460, 560, 3), dtype=np.uint8)
    cam_x, cam_y = 100, 100
    cam_dx, cam_dy = 12, 8
    tx_c, ty_c = 160, 120
    wx, wy = cam_x + tx_c, cam_y + ty_c

    x0, y0 = wx - 9, wy - 9
    base[y0:y0 + 18, x0:x0 + 18] = (24, 28, 36)
    base[y0 + 6:y0 + 12, x0 + 2:x0 + 16] = (255, 140, 20)
    base[y0 + 2:y0 + 16, x0 + 6:x0 + 12] = (255, 140, 20)
    base[y0 + 2:y0 + 4, x0 + 2:x0 + 5] = (255, 250, 240)

    f_a = base[cam_y:cam_y + 300, cam_x:cam_x + 400].copy()
    f_b = base[cam_y + cam_dy:cam_y + cam_dy + 300, cam_x + cam_dx:cam_x + cam_dx + 400].copy()
    tmpl = extract_template(f_a, tx_c, ty_c, 18, 18)
    track = track_target(
        f_a,
        f_b,
        tmpl,
        anchor_prev_center=(tx_c, ty_c),
        ego_shift=(-cam_dx, -cam_dy),
        search_radius=10,
        metric="zncc",
    )
    expected_center = [tx_c - cam_dx, ty_c - cam_dy]
    found = bool(track["found"])
    center = [int(track["center"][0]), int(track["center"][1])]
    assert found is True
    assert math.hypot(center[0] - expected_center[0], center[1] - expected_center[1]) <= 2.0
    assert abs(center[0] - expected_center[0]) <= 2
    assert abs(center[1] - expected_center[1]) <= 2

    return {
        "track_found": found,
        "track_center": center,
        "expected_center": expected_center,
        "track_confidence": float(track["confidence"]),
    }


def run_synth_pipeline_demo(*, seed: int = 7) -> dict[str, Any]:
    """在纯内存沙箱按 6 阶段串联 NeuroCU 积木并返回可 JSON 序列化结果。"""
    seed_int = int(seed)
    stage1 = _stage1_digest()
    stage2, parsed_actions = _stage2_vlm(seed_int)
    stage3 = _stage3_skill(parsed_actions)
    stage4 = _stage4_ui()
    stage5 = _stage5_ego(seed_int)
    stage6 = _stage6_track(seed_int)
    return {
        "demo_name": DEMO_NAME,
        "seed": seed_int,
        "completed": True,
        "real_input_sent": False,
        "network_used": False,
        "screenshots_written": False,
        "stage1_digest": stage1,
        "stage2_vlm_dry_request": stage2,
        "stage3_skill_compile": stage3,
        "stage4_ui_attribution": stage4,
        "stage5_ego_pan_attribution": stage5,
        "stage6_target_track": stage6,
    }


def main() -> int:
    result = run_synth_pipeline_demo()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({
        "completed": True,
        "real_input_sent": False,
        "demo_name": DEMO_NAME,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    main()
