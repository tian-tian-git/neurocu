# -*- coding: utf-8 -*-
"""KC-59 live_vision_cli 离线测试：全 fake transport / 合成帧 / 输入桩，零网络零真实键鼠零真实抓屏。"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurocu import live_vision_cli as lvc
from neurocu.contracts import ActionType, MotorAction
from neurocu.vlm_gateway import PrivacyGateError, encode_png_rgb_bytes

FAKE_KEY = "dummy-test-key-0001"
ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"


def make_frame(w: int = 640, h: int = 480) -> np.ndarray:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = (30, 40, 50)
    arr[10:40, 10:60] = (200, 100, 50)
    return arr


def chat_body(obj_or_text) -> bytes:
    content = obj_or_text if isinstance(obj_or_text, str) else json.dumps(obj_or_text, ensure_ascii=False)
    return json.dumps({"choices": [{"message": {"content": content}}]}, ensure_ascii=False).encode("utf-8")


def make_transport(payloads: list, status: int = 200):
    calls = []

    def transport(url, headers, body, timeout_s):
        calls.append((url, headers, body, timeout_s))
        item = payloads[min(len(calls) - 1, len(payloads) - 1)]
        return status, (item if isinstance(item, (bytes, bytearray)) else chat_body(item))

    transport.calls = calls
    return transport


class RecordingDryDriver:
    def __init__(self) -> None:
        self.calls: list[MotorAction] = []

    def execute(self, ma: MotorAction):
        self.calls.append(ma)
        return SimpleNamespace(verdict="dry_run")


def base_cfg(**kw) -> lvc.LiveVisionConfig:
    params = {"goal": "test goal", "steps": 1, "thumb_side": 320}
    params.update(kw)
    return lvc.LiveVisionConfig(**params)


# --------------------------- 1. action_to_motor_action ---------------------------

@pytest.mark.parametrize(
    "action,exp_type,exp_x,exp_y",
    [
        ({"type": "click", "x": 10, "y": 20}, ActionType.CLICK, 10.0, 20.0),
        ({"type": "click", "x": 10, "y": 20, "button": "left"}, ActionType.CLICK, 10.0, 20.0),
        ({"type": "click", "x": 11, "y": 21, "button": "right"}, ActionType.RIGHT_CLICK, 11.0, 21.0),
        ({"type": "click", "x": 12, "y": 22, "clicks": 2}, ActionType.DOUBLE_CLICK, 12.0, 22.0),
        ({"type": "click", "x": 13, "y": 23, "button": "right", "clicks": 2}, ActionType.RIGHT_CLICK, 13.0, 23.0),
        ({"type": "move_abs", "x": 30, "y": 40}, ActionType.MOVE, 30.0, 40.0),
    ],
)
def test_action_mapping_point_types(action, exp_type, exp_x, exp_y):
    ma, reason = lvc.action_to_motor_action(action)
    assert reason == ""
    assert ma is not None and ma.action_type == exp_type
    assert ma.x == exp_x and ma.y == exp_y


@pytest.mark.parametrize(
    "action",
    [
        {"type": "click", "y": 20},
        {"type": "click", "x": 10},
        {"type": "click", "x": None, "y": 20},
        {"type": "move_abs", "x": 5},
        {"type": "drag", "x": 1, "y": 2, "to_x": 5},
    ],
)
def test_action_mapping_missing_points(action):
    ma, reason = lvc.action_to_motor_action(action)
    assert ma is None and reason == "missing_point"


def test_action_mapping_move_rel_and_cursor_guard():
    ma, reason = lvc.action_to_motor_action({"type": "move_rel", "dx": 15, "dy": -25}, cursor_pos_fn=lambda: (100, 60))
    assert reason == "" and ma.action_type == ActionType.MOVE
    assert (ma.x, ma.y) == (115.0, 35.0)
    ma2, reason2 = lvc.action_to_motor_action({"type": "move_rel", "dx": 1, "dy": 2}, cursor_pos_fn=None)
    assert ma2 is None and reason2 == "no_cursor_pos_fn"


@pytest.mark.parametrize(
    "action,exp_y",
    [
        ({"type": "scroll", "delta": 3}, 3),
        ({"type": "scroll", "delta": -4}, -4),
        ({"type": "scroll", "scroll_y": 7}, 7),
    ],
)
def test_action_mapping_scroll(action, exp_y):
    ma, reason = lvc.action_to_motor_action(action)
    assert reason == "" and ma.action_type == ActionType.SCROLL and ma.scroll_y == exp_y


def test_action_mapping_scroll_position_and_empty():
    ma, reason = lvc.action_to_motor_action({"type": "scroll", "delta": 2, "x": 8, "y": 9})
    assert reason == "" and ma.x == 8.0 and ma.y == 9.0
    ma2, reason2 = lvc.action_to_motor_action({"type": "scroll", "delta": 0})
    assert ma2 is None and reason2 == "empty_scroll"


def test_action_mapping_keys_and_chords():
    ma, r = lvc.action_to_motor_action({"type": "key", "key": "enter"})
    assert r == "" and ma.action_type == ActionType.PRESS_KEY and ma.text == "enter" and ma.duration_ms == 10
    ma2, r2 = lvc.action_to_motor_action({"type": "key_hold", "key": "shift", "duration_ms": 2})
    assert r2 == "" and ma2.duration_ms == 10
    ma3, r3 = lvc.action_to_motor_action({"type": "key_hold", "key": "shift"})
    assert r3 == "" and ma3.duration_ms == 200
    ma4, r4 = lvc.action_to_motor_action({"type": "chord", "keys": ["ctrl", "s"]})
    assert r4 == "" and ma4.text == "ctrl+s" and ma4.action_type == ActionType.PRESS_KEY


@pytest.mark.parametrize(
    "action,reason",
    [
        ({"type": "key"}, "missing_key"),
        ({"type": "chord", "keys": []}, "empty_chord"),
        ({"type": "chord", "keys": []}, "empty_chord"),
        ({"type": "teleport", "x": 1}, "unsupported_type"),
        ("not-a-dict", "not_a_dict"),
    ],
)
def test_action_mapping_invalid_keys_and_types(action, reason):
    ma, got = lvc.action_to_motor_action(action)
    assert ma is None and got == reason


def test_action_mapping_type_text_policy():
    act = {"type": "type_text", "text": "hello"}
    ma, reason = lvc.action_to_motor_action(act)
    assert ma is None and reason == "type_text_blocked_by_policy"
    ma2, reason2 = lvc.action_to_motor_action(act, allow_type_text=True)
    assert reason2 == "" and ma2.action_type == ActionType.TYPE_TEXT and ma2.text == "hello"


def test_action_mapping_drag_variants():
    ma, reason = lvc.action_to_motor_action({"type": "drag", "x": 1, "y": 2, "to_x": 30, "to_y": 40})
    assert reason == "" and ma.action_type == ActionType.DRAG
    assert (ma.x, ma.y, ma.to_x, ma.to_y) == (1.0, 2.0, 30.0, 40.0)
    ma2, reason2 = lvc.action_to_motor_action({"type": "drag", "x": 1, "y": 2, "x2": 50, "y2": 60})
    assert reason2 == "" and (ma2.to_x, ma2.to_y) == (50.0, 60.0)
    ma3, reason3 = lvc.action_to_motor_action({"type": "drag", "x1": 1, "y1": 2, "x2": 5, "y2": 6})
    assert reason3 == "" and (ma3.x, ma3.y, ma3.to_x, ma3.to_y) == (1.0, 2.0, 5.0, 6.0)


@pytest.mark.parametrize(
    "action",
    [
        {"type": "click", "x": float("nan"), "y": 1},
        {"type": "click", "x": 1, "y": float("inf")},
        {"type": "move_abs", "x": float("-inf"), "y": 2},
        {"type": "move_rel", "dx": float("nan"), "dy": 1},
        {"type": "scroll", "delta": float("inf")},
        {"type": "drag", "x": 0, "y": 0, "to_x": float("nan"), "to_y": 5},
        {"type": "click", "x": "not-a-number", "y": 5},
    ],
)
def test_action_mapping_nonfinite_and_nonnumeric_never_raise(action):
    ma, reason = lvc.action_to_motor_action(action, cursor_pos_fn=lambda: (1, 2))
    assert ma is None and reason == "invalid_coordinate"


# --------------------------- 2. Config & 隐私闸 ---------------------------

def test_config_defaults():
    c = lvc.LiveVisionConfig()
    assert c.base_url == "http://127.0.0.1:11434/v1"
    assert c.model == "qwen2.5vl:7b"
    assert c.allow_cloud is False and c.allow_real_input is False and c.allow_type_text is False
    assert c.save_debug_dir == "" and c.api_key_env == "NEUROCU_VLM_API_KEY"


@pytest.mark.parametrize("field,value", [
    ("steps", 0), ("steps", 21), ("steps", True),
    ("max_actions", 0), ("max_actions", 21),
    ("thumb_side", 32), ("max_image_side", 32),
    ("coord_space", "pixels"),
    ("timeout_s", 0), ("settle_delay_s", -1),
])
def test_config_invalid_ranges(field, value):
    with pytest.raises(ValueError):
        lvc.LiveVisionConfig(**{field: value})


def test_privacy_nonlocal_blocked_without_cloud_flag():
    cfg = base_cfg(base_url="https://example.com/v1", allow_cloud=False)
    with pytest.raises(PrivacyGateError):
        lvc.run_live_session(cfg, frame_provider=lambda: make_frame(), transport=make_transport([{}]))


@pytest.mark.parametrize("url,allow_cloud", [
    ("https://example.com/v1", False),
    ("http://example.com/v1", True),
])
def test_cli_privacy_gate_returns_rc2(capsys, url, allow_cloud):
    argv = ["--goal", "g", "--base-url", url]
    if allow_cloud:
        argv.append("--allow-cloud")
    rc = lvc.main(argv)
    out = json.loads(capsys.readouterr().out)
    assert rc == 2 and out["error"] == "privacy_gate_blocked"


def test_cloud_https_without_key_rejected_before_capture(monkeypatch):
    monkeypatch.delenv("NEUROCU_VLM_API_KEY", raising=False)
    calls = {"frame": 0}

    def provider():
        calls["frame"] += 1
        return make_frame()

    cfg = base_cfg(base_url="https://example.com/v1", allow_cloud=True)
    with pytest.raises(ValueError):
        lvc.run_live_session(cfg, frame_provider=provider, transport=make_transport([{"actions": []}]))
    assert calls["frame"] == 0


def test_cloud_https_with_key_uses_transport_and_auth_header(monkeypatch):
    monkeypatch.delenv("NEUROCU_VLM_API_KEY", raising=False)
    tr = make_transport([{"thought": "ok", "actions": []}])
    cfg = base_cfg(base_url="https://example.com/v1", allow_cloud=True, goal="g")
    rep = lvc.run_live_session(cfg, frame_provider=make_frame, transport=tr, api_key=FAKE_KEY)
    assert rep["completed"] is True and rep["base_url_host"] == "example.com"
    assert tr.calls[0][1].get("Authorization") == "Bearer " + FAKE_KEY


def test_local_endpoint_default_allowed_and_api_key_from_env(monkeypatch):
    monkeypatch.setenv("NEUROCU_VLM_API_KEY", FAKE_KEY)
    tr = make_transport([{"thought": "ok", "actions": []}])
    rep = lvc.run_live_session(base_cfg(), frame_provider=make_frame, transport=tr)
    assert rep["completed"] is True and rep["base_url_host"] == "127.0.0.1"
    assert FAKE_KEY not in json.dumps(rep)
    assert tr.calls[0][1].get("Authorization") == "Bearer " + FAKE_KEY


@pytest.mark.parametrize("prefix", ["", "   "])
def test_real_input_requires_title_prefix_before_capture(prefix):
    calls = {"frame": 0, "real": 0}

    def provider():
        calls["frame"] += 1
        return make_frame()

    def real_exec(ma):
        calls["real"] += 1

    cfg = base_cfg(allow_real_input=True, confirm_title_prefix=prefix)
    with pytest.raises(ValueError):
        lvc.run_live_session(cfg, frame_provider=provider, real_executor=real_exec, transport=make_transport([{}]))
    assert calls == {"frame": 0, "real": 0}


# --------------------------- 3. 默认 DryRun 闭环 ---------------------------

def test_default_dryrun_blocks_type_text_and_rejects_invalid():
    payload = {
        "thought": "混合动作",
        "actions": [
            {"type": "click", "x": 10, "y": 20},
            {"type": "type_text", "text": "secret text"},
            {"type": "key", "key": "enter"},
            {"type": "unknown_action"},
            {"type": "click", "x": "bad", "y": 1},
        ],
    }
    dry = RecordingDryDriver()
    tr = make_transport([payload])
    rep = lvc.run_live_session(base_cfg(), frame_provider=make_frame, transport=tr, dry_driver=dry)
    assert rep["completed"] is True
    assert rep["real_input_sent"] is False and rep["real_actions_executed"] == 0
    assert rep["dry_run_actions"] == 2 and len(dry.calls) == 2
    assert rep["step_records"][0]["rejected_count"] == 2
    reasons = [s["reason"] for s in rep["step_records"][0]["skipped_actions"]]
    assert "type_text_blocked_by_policy" in reasons
    assert rep["debug_images_written"] == 0 and rep["transport_injected"] is True
    json.dumps(rep, allow_nan=False)


def test_default_dryrun_uses_builtin_dry_driver_when_none_injected():
    tr = make_transport([{"thought": "t", "actions": [{"type": "click", "x": 5, "y": 6}]}])
    rep = lvc.run_live_session(base_cfg(), frame_provider=make_frame, transport=tr)
    assert rep["completed"] is True and rep["dry_run_actions"] == 1 and rep["real_input_sent"] is False


def test_allow_type_text_enables_dry_run():
    tr = make_transport([{"thought": "t", "actions": [{"type": "type_text", "text": "hi"}]}])
    dry = RecordingDryDriver()
    rep = lvc.run_live_session(base_cfg(allow_type_text=True), frame_provider=make_frame, transport=tr, dry_driver=dry)
    assert rep["dry_run_actions"] == 1 and len(dry.calls) == 1 and dry.calls[0].text == "hi"


def test_settle_delay_calls_injected_sleep_between_steps_only():
    slept = []
    tr = make_transport([{"thought": "t", "actions": []}])
    rep = lvc.run_live_session(
        base_cfg(steps=3, settle_delay_s=0.25),
        frame_provider=make_frame,
        transport=tr,
        sleep_fn=lambda s: slept.append(s),
    )
    assert rep["completed"] is True and rep["steps_run"] == 3 and slept == [0.25, 0.25]


def test_prompt_builders_mention_coord_space_and_dims():
    sys_p = lvc.build_system_prompt("goal-x", "image", 4)
    assert "goal-x" in sys_p and "strict JSON" in sys_p and "done" in sys_p
    norm_p = lvc.build_system_prompt("goal-y", "norm1000", 2)
    assert "0..1000" in norm_p or "1000" in norm_p
    user_p = lvc.build_user_prompt(base_cfg(), {"orig_width": 1920, "orig_height": 1080, "sent_width": 960, "sent_height": 540})
    assert "960" in user_p and "540" in user_p and "1920" in user_p and "1080" in user_p


# --------------------------- 4. 真输入双闸 ---------------------------

def test_real_input_title_match_executes_via_stub_only():
    real_calls = []
    dry = RecordingDryDriver()
    payload = {"thought": "go", "actions": [{"type": "click", "x": 10, "y": 20}, {"type": "click", "x": 30, "y": 40}]}
    cfg = base_cfg(allow_real_input=True, confirm_title_prefix="MyGame")
    rep = lvc.run_live_session(
        cfg,
        frame_provider=make_frame,
        transport=make_transport([payload]),
        dry_driver=dry,
        real_executor=lambda ma: real_calls.append(ma),
        foreground_title_fn=lambda: "MyGame - Window",
    )
    assert rep["completed"] is True and rep["real_input_sent"] is True
    assert rep["real_actions_executed"] == 2 and len(real_calls) == 2
    assert dry.calls == [] and rep["dry_run_actions"] == 0


def test_real_input_step2_title_change_halts_without_sending_step2():
    state = {"frame": 0}
    real_calls = []

    def provider():
        state["frame"] += 1
        return make_frame()

    tr = make_transport([{"thought": "1", "actions": [{"type": "click", "x": 10, "y": 20}]}])
    cfg = base_cfg(steps=2, allow_real_input=True, confirm_title_prefix="MyGame")
    rep = lvc.run_live_session(
        cfg,
        frame_provider=provider,
        transport=tr,
        real_executor=lambda ma: real_calls.append(ma),
        foreground_title_fn=lambda: "MyGame - Window" if state["frame"] == 1 else "Bank Login",
    )
    assert rep["completed"] is False and rep["halt_reason"] == "foreground_title_mismatch"
    assert len(real_calls) == 1 and rep["real_actions_executed"] == 1


def test_real_input_title_mutates_between_actions_in_same_step():
    titles = iter(["MyGame good", "Other Window"])
    real_calls = []
    payload = {"thought": "go", "actions": [{"type": "click", "x": 1, "y": 2}, {"type": "click", "x": 3, "y": 4}]}
    cfg = base_cfg(allow_real_input=True, confirm_title_prefix="MyGame")
    rep = lvc.run_live_session(
        cfg,
        frame_provider=make_frame,
        transport=make_transport([payload]),
        real_executor=lambda ma: real_calls.append(ma),
        foreground_title_fn=lambda: next(titles, "Other Window"),
    )
    assert rep["completed"] is False and rep["halt_reason"] == "foreground_title_mismatch"
    assert len(real_calls) == 1 and rep["real_actions_executed"] == 1


@pytest.mark.parametrize("title", ["", "   "])
def test_real_input_empty_foreground_title_never_matches(title):
    real_calls = []
    tr = make_transport([{"actions": [{"type": "click", "x": 5, "y": 5}]}])
    cfg = base_cfg(allow_real_input=True, confirm_title_prefix="MyGame")
    rep = lvc.run_live_session(
        cfg, frame_provider=make_frame, transport=tr,
        real_executor=lambda ma: real_calls.append(ma), foreground_title_fn=lambda: title,
    )
    assert rep["completed"] is False and rep["halt_reason"] == "foreground_title_mismatch" and real_calls == []


# --------------------------- 5. 坐标缩放映射 ---------------------------

def test_coord_space_image_maps_thumbnail_to_original():
    dry = RecordingDryDriver()
    tr = make_transport([{"thought": "map", "actions": [{"type": "click", "x": 200, "y": 100}]}])
    cfg = base_cfg(thumb_side=960, coord_space="image")
    rep = lvc.run_live_session(cfg, frame_provider=lambda: make_frame(1920, 1080), transport=tr, dry_driver=dry)
    assert rep["completed"] is True and len(dry.calls) == 1
    meta = rep["step_records"][0]["meta"]
    assert (meta["sent_width"], meta["sent_height"]) == (960, 540)
    assert abs(dry.calls[0].x - 400) <= 2 and abs(dry.calls[0].y - 200) <= 2


def test_coord_space_norm1000_maps_to_center():
    dry = RecordingDryDriver()
    tr = make_transport([{"thought": "map", "actions": [{"type": "click", "x": 500, "y": 500}]}])
    cfg = base_cfg(thumb_side=960, coord_space="norm1000")
    rep = lvc.run_live_session(cfg, frame_provider=lambda: make_frame(1920, 1080), transport=tr, dry_driver=dry)
    assert rep["completed"] is True and abs(dry.calls[0].x - 960) <= 2 and abs(dry.calls[0].y - 540) <= 2


# --------------------------- 6. done 提前结束 ---------------------------

@pytest.mark.parametrize("payload", [
    {"thought": "任务已达成", "done": True, "actions": []},
    {"thought": "任务已达成", "actions": [{"type": "done"}]},
])
def test_done_signals_finish_early(payload):
    tr = make_transport([payload])
    rep = lvc.run_live_session(base_cfg(steps=5), frame_provider=make_frame, transport=tr)
    assert rep["completed"] is True and rep["steps_run"] == 1
    assert len(tr.calls) == 1 and rep["halt_reason"] != "parse_error"
    assert rep["step_records"][0]["rejected_count"] == 0


def test_done_item_removed_but_other_actions_still_run():
    payload = {"thought": "last", "actions": [{"type": "click", "x": 10, "y": 20}, {"type": "done"}]}
    dry = RecordingDryDriver()
    rep = lvc.run_live_session(base_cfg(steps=3), frame_provider=make_frame, transport=make_transport([payload]), dry_driver=dry)
    assert rep["completed"] is True and rep["steps_run"] == 1 and rep["dry_run_actions"] == 1


# --------------------------- 7. 异常与脱敏 ---------------------------

def test_http_401_with_key_in_body_is_scrubbed():
    tr = make_transport([f"unauthorized key={FAKE_KEY}".encode("utf-8")], status=401)
    rep = lvc.run_live_session(base_cfg(), frame_provider=make_frame, transport=tr, api_key=FAKE_KEY)
    blob = json.dumps(rep)
    assert rep["completed"] is False and rep["halt_reason"] == "vlm_error"
    assert FAKE_KEY not in blob


def test_transport_exception_with_key_is_scrubbed():
    def bad_transport(url, headers, body, timeout_s):
        raise RuntimeError(f"socket failed with token {FAKE_KEY}")

    rep = lvc.run_live_session(base_cfg(), frame_provider=make_frame, transport=bad_transport, api_key=FAKE_KEY)
    assert rep["completed"] is False and rep["halt_reason"] == "vlm_error"
    assert FAKE_KEY not in json.dumps(rep)


def test_thought_and_step_errors_scrub_key_and_truncate():
    long_thought = ("A" * 300) + FAKE_KEY + ("B" * 300)
    tr = make_transport([{"thought": long_thought, "actions": [{"type": "click", "x": 1, "y": 2}]}])
    rep = lvc.run_live_session(base_cfg(), frame_provider=make_frame, transport=tr, api_key=FAKE_KEY)
    assert FAKE_KEY not in json.dumps(rep)
    assert len(rep["step_records"][0]["thought"]) <= 200


@pytest.mark.parametrize("content", ["plain garbage no json", "{unclosed", '{"foo": 1}'])
def test_non_json_or_actionless_model_output_parse_error(content):
    tr = make_transport([content])
    rep = lvc.run_live_session(base_cfg(), frame_provider=make_frame, transport=tr)
    assert rep["completed"] is False and rep["halt_reason"] == "parse_error"
    assert rep["real_input_sent"] is False


def test_capture_exception_halts_before_network_and_scrubs():
    tr = make_transport([{"actions": []}])

    def bad_provider():
        raise RuntimeError(f"grab failed {FAKE_KEY}")

    rep = lvc.run_live_session(base_cfg(), frame_provider=bad_provider, transport=tr, api_key=FAKE_KEY)
    assert rep["completed"] is False and rep["halt_reason"] == "capture_failed"
    assert tr.calls == [] and FAKE_KEY not in json.dumps(rep)


@pytest.mark.parametrize("bad_frame", [
    np.zeros((10, 10), dtype=np.uint8),
    np.zeros((10, 10, 4), dtype=np.uint8),
    np.zeros((0, 10, 3), dtype=np.uint8),
    "not-an-array",
])
def test_bad_frame_shapes_capture_failed(bad_frame):
    tr = make_transport([{"actions": []}])
    rep = lvc.run_live_session(base_cfg(), frame_provider=lambda: bad_frame, transport=tr)
    assert rep["completed"] is False and rep["halt_reason"] == "capture_failed" and tr.calls == []


def test_real_executor_exception_scrubs_and_halts():
    def boom(ma):
        raise RuntimeError(f"real failed {FAKE_KEY}")

    cfg = base_cfg(allow_real_input=True, confirm_title_prefix="Game")
    tr = make_transport([{"actions": [{"type": "click", "x": 5, "y": 5}]}])
    rep = lvc.run_live_session(
        cfg, frame_provider=make_frame, transport=tr, api_key=FAKE_KEY,
        real_executor=boom, foreground_title_fn=lambda: "Game Window",
    )
    assert rep["completed"] is False and rep["halt_reason"] == "execution_error"
    assert FAKE_KEY not in json.dumps(rep)


# --------------------------- 8. 截图与报告落盘安全 ---------------------------

def test_default_zero_png_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = list(tmp_path.rglob("*.png"))
    tr = make_transport([{"thought": "t", "actions": [{"type": "click", "x": 1, "y": 2}]}])
    rep = lvc.run_live_session(base_cfg(steps=2), frame_provider=make_frame, transport=tr)
    assert rep["completed"] is True and rep["steps_run"] == 2
    assert rep["debug_images_written"] == 0 and list(tmp_path.rglob("*.png")) == before


def test_save_debug_dir_tmp_path_writes_thumbnail_pngs_and_cleanup(tmp_path):
    dbg = tmp_path / "dbg"
    tr = make_transport([{"thought": "t", "actions": []}])
    cfg = base_cfg(steps=2, thumb_side=960, save_debug_dir=str(dbg))
    rep = lvc.run_live_session(cfg, frame_provider=lambda: make_frame(1920, 1080), transport=tr)
    assert rep["completed"] is True and rep["debug_images_written"] == 2
    files = sorted(dbg.glob("*.png"))
    assert [f.name for f in files] == ["step_00_thumb.png", "step_01_thumb.png"]
    for f in files:
        raw = f.read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        w, h = struct.unpack(">II", raw[16:24])
        assert (w, h) == (960, 540)
        assert encode_png_rgb_bytes(make_frame(w, h))[:8] == raw[:8]
    for f in files:
        f.unlink()
    dbg.rmdir()


def test_debug_dir_inside_repo_refused_and_never_created(capsys):
    target = ROOT / "src" / "neurocu" / "forbidden_debug_test"
    assert not target.exists()
    cfg = base_cfg(save_debug_dir=str(target))
    with pytest.raises(ValueError, match="debug_dir_inside_repo_refused"):
        lvc.run_live_session(cfg, frame_provider=make_frame, transport=make_transport([{"actions": []}]))
    assert not target.exists()

    rc = lvc.main(["--goal", "g", "--save-debug-dir", str(target)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 2 and out["error"] == "config_rejected" and not target.exists()


def test_debug_dir_other_repo_path_and_dot_git_refused(tmp_path):
    repo_target = ROOT / "kc59_nonexistent_debug_dir"
    with pytest.raises(ValueError):
        lvc.run_live_session(base_cfg(save_debug_dir=str(repo_target)), frame_provider=make_frame, transport=make_transport([{}]))
    assert not repo_target.exists()

    dotgit_dir = tmp_path / "has_dotgit"
    (dotgit_dir / ".git").mkdir(parents=True)
    try:
        with pytest.raises(ValueError):
            lvc.run_live_session(base_cfg(save_debug_dir=str(dotgit_dir)), frame_provider=make_frame, transport=make_transport([{}]))
        assert not list(dotgit_dir.glob("*.png"))
    finally:
        (dotgit_dir / ".git").rmdir()
        dotgit_dir.rmdir()


def test_main_report_out_json_and_image_suffix_refusal(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lvc, "_default_frame_provider", lambda: make_frame())
    monkeypatch.setattr(lvc, "_default_transport", lambda: make_transport([{"thought": "ok", "actions": [{"type": "click", "x": 2, "y": 3}]}]))
    report_path = tmp_path / "report.json"
    rc = lvc.main(["--goal", "g", "--report-out", str(report_path)])
    out_text = capsys.readouterr().out
    report_stdout = json.loads(out_text)
    assert rc == 0 and report_stdout["real_input_sent"] is False
    assert report_path.exists() and json.loads(report_path.read_text(encoding="utf-8")) == report_stdout

    bad_png = tmp_path / "report.png"
    rc2 = lvc.main(["--goal", "g", "--report-out", str(bad_png)])
    capsys.readouterr()
    assert rc2 != 0 and not bad_png.exists()

    src_report = SRC_DIR / "kc59_report_refused.json"
    rc3 = lvc.main(["--goal", "g", "--report-out", str(src_report)])
    capsys.readouterr()
    assert rc3 != 0 and not src_report.exists()


# --------------------------- 9. CLI main ---------------------------

@pytest.mark.parametrize("steps,exp_calls,exp_steps_run", [(1, 1, 1), (2, 2, 2), (4, 2, 2)])
def test_cli_selftest_mock_in_process(capsys, steps, exp_calls, exp_steps_run):
    rc = lvc.main(["--selftest-mock", "--steps", str(steps)])
    raw_out = capsys.readouterr().out
    assert len(raw_out.strip().splitlines()) == 1
    data = json.loads(raw_out)
    assert rc == 0 and data["selftest"] is True and data["completed"] is True
    assert data["real_input_sent"] is False and data["mock_transport_calls"] == exp_calls
    assert data["steps_run"] == exp_steps_run and data["network_sockets_used"] == 0
    assert data["screenshot_files_written"] == 0


def test_cli_selftest_mock_ignores_debug_dir_and_forces_dryrun(tmp_path, capsys):
    forbidden_target = ROOT / "kc59_mock_should_not_write"
    rc = lvc.main([
        "--selftest-mock", "--steps", "2", "--allow-real-input",
        "--save-debug-dir", str(forbidden_target),
    ])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["completed"] is True and data["real_input_sent"] is False
    assert data["screenshot_files_written"] == 0 and not forbidden_target.exists()


def test_main_empty_goal_and_real_input_without_prefix_rejected(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(lvc, "_default_frame_provider", lambda: calls.append(1) or make_frame())
    assert lvc.main([]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "config_rejected"
    assert lvc.main(["--goal", "g", "--allow-real-input"]) == 2
    capsys.readouterr()
    assert calls == []


def test_main_bad_choice_arg_raises_systemexit_2(capsys):
    with pytest.raises(SystemExit) as exc_info:
        lvc.main(["--goal", "g", "--coord-space", "screen"])
    assert exc_info.value.code == 2
    capsys.readouterr()


def test_main_bad_numeric_ranges_return_rc2_json(capsys):
    for extra in (["--steps", "0"], ["--max-actions", "21"], ["--thumb-side", "10"], ["--max-image-side", "10"]):
        rc = lvc.main(["--goal", "g"] + extra)
        assert rc == 2 and json.loads(capsys.readouterr().out)["error"] == "config_rejected"


@pytest.mark.parametrize("argv", [["--api-key", "abc"], ["--api-key=topsecretvalue"]])
def test_main_rejects_api_key_cli_flag_without_echoing_value(argv, capsys):
    with pytest.raises(SystemExit) as exc_info:
        lvc.main(argv)
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "abc" not in captured.err and "abc" not in captured.out
    assert "topsecretvalue" not in captured.err and "topsecretvalue" not in captured.out


def test_main_normal_offline_path(monkeypatch, capsys):
    monkeypatch.setattr(lvc, "_default_frame_provider", lambda: make_frame())
    monkeypatch.setattr(lvc, "_default_transport", lambda: make_transport([{"thought": "ok", "actions": [{"type": "click", "x": 4, "y": 5}]}]))
    rc = lvc.main(["--goal", "offline task"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["completed"] is True and data["real_input_sent"] is False and data["dry_run_actions"] == 1


def test_main_runtime_vlm_failure_rc1(monkeypatch, capsys):
    monkeypatch.setattr(lvc, "_default_frame_provider", lambda: make_frame())
    monkeypatch.setattr(lvc, "_default_transport", lambda: make_transport([b"boom"], status=500))
    rc = lvc.main(["--goal", "offline task"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 1 and data["completed"] is False and data["halt_reason"] == "vlm_error"


# --------------------------- 10. 子进程离线自检 ---------------------------

@pytest.mark.parametrize("steps,exp_calls", [(None, 1), ("2", 2)])
def test_subprocess_selftest_mock_pure_offline(tmp_path, steps, exp_calls):
    sub_cwd = tmp_path / ("sub_cwd_" + str(steps))
    sub_cwd.mkdir()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONNOUSERSITE", None)
    env["PYTHONPATH"] = str(SRC_DIR)
    env.pop("PYTHONUSERBASE", None)
    cmd = [sys.executable, "-B", "-m", "neurocu.live_vision_cli", "--selftest-mock"]
    if steps is not None:
        cmd += ["--steps", steps]
    proc = subprocess.run(cmd, cwd=str(sub_cwd), env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert len(proc.stdout.strip().splitlines()) == 1
    data = json.loads(proc.stdout)
    assert data["selftest"] is True and data["completed"] is True and data["real_input_sent"] is False
    assert data["mock_transport_calls"] == exp_calls and data["screenshot_files_written"] == 0
    assert data["network_sockets_used"] == 0
    assert list(sub_cwd.iterdir()) == []
    assert list(tmp_path.rglob("*.png")) == [] and list(tmp_path.rglob("*.json")) == []


# --------------------------- 11. KC-61 路径安全闸绕过回归测试 ---------------------------

KC61_PKG_DIR = Path(lvc.__file__).resolve().parent
KC61_REPO_ROOT = Path(lvc.__file__).resolve().parents[2]


def kc61_ext_backslash(p) -> str:
    return "\\\\?\\" + str(p)


def kc61_ext_forward(p) -> str:
    return "//?/" + str(p).replace("\\", "/")


def kc61_upper_drive_prefix(p) -> str:
    s = str(p)
    drive, rest = s[:2], s[2:]
    return "\\\\?\\" + drive.upper() + rest.upper()


# --- debug_dir 守卫：扩展长度前缀规范化 ---

@pytest.mark.parametrize("variant", ["backslash", "forward", "subdir_back", "subdir_fwd", "upper_drive", "trailing_space"])
def test_kc61_debug_dir_prefix_variants_forbidden(variant):
    if variant == "backslash":
        raw = kc61_ext_backslash(KC61_PKG_DIR)
    elif variant == "forward":
        raw = kc61_ext_forward(KC61_PKG_DIR)
    elif variant == "subdir_back":
        raw = kc61_ext_backslash(KC61_PKG_DIR) + "\\kc61_nonexistent_sub\\deep"
    elif variant == "subdir_fwd":
        raw = kc61_ext_forward(KC61_PKG_DIR) + "/kc61_nonexistent_sub/deep"
    elif variant == "upper_drive":
        raw = kc61_upper_drive_prefix(KC61_PKG_DIR)
    else:
        raw = kc61_ext_backslash(KC61_PKG_DIR) + " "
    assert lvc._is_forbidden_debug_dir(Path(raw).resolve()) is True


def test_kc61_debug_dir_plain_src_and_repo_root_forbidden():
    assert lvc._is_forbidden_debug_dir(Path(KC61_PKG_DIR)) is True
    assert lvc._is_forbidden_debug_dir(KC61_REPO_ROOT) is True
    assert lvc._is_forbidden_debug_dir(Path(kc61_ext_backslash(KC61_REPO_ROOT))) is True


def test_kc61_debug_dir_tmp_path_outside_src_allowed(tmp_path):
    assert lvc._is_forbidden_debug_dir(tmp_path) is False
    assert lvc._is_forbidden_debug_dir(tmp_path / "brand_new_dir_kc61") is False


def test_kc61_debug_dir_reserved_device_leaf_forbidden(tmp_path):
    for name in ("NUL", "con.txt", "COM1", "lpt2.log"):
        assert lvc._is_forbidden_debug_dir(tmp_path / name) is True


def test_kc61_debug_dir_ads_colon_forbidden(tmp_path):
    assert lvc._is_forbidden_debug_dir(tmp_path / "mydir:stream") is True
    assert lvc._is_forbidden_debug_dir(tmp_path / "child:ads" / "leaf") is True


def test_kc61_debug_dir_nonexistent_safe_no_raise(tmp_path):
    missing = tmp_path / "a" / "b" / "c"
    assert lvc._is_forbidden_debug_dir(missing) is False


@pytest.mark.parametrize("prefix_kind", ["backslash", "forward"])
def test_kc61_run_session_extended_prefix_debug_dir_refused_no_write(prefix_kind):
    target = KC61_PKG_DIR / "kc61_never_created_dbg"
    assert not target.exists()
    before_names = sorted(p.name for p in KC61_PKG_DIR.iterdir())
    raw = kc61_ext_backslash(target) if prefix_kind == "backslash" else kc61_ext_forward(target)
    tr = make_transport([{"thought": "ok", "actions": []}])
    with pytest.raises(ValueError, match="debug_dir_inside_repo_refused"):
        lvc.run_live_session(base_cfg(save_debug_dir=raw), frame_provider=make_frame, transport=tr)
    assert not target.exists() and tr.calls == []
    assert sorted(p.name for p in KC61_PKG_DIR.iterdir()) == before_names


def test_kc61_run_session_extended_prefix_repo_root_debug_dir_refused():
    before_names = sorted(p.name for p in KC61_REPO_ROOT.iterdir())
    raw = kc61_ext_backslash(KC61_REPO_ROOT)
    with pytest.raises(ValueError, match="debug_dir_inside_repo_refused"):
        lvc.run_live_session(base_cfg(save_debug_dir=raw), frame_provider=make_frame, transport=make_transport([{}]))
    assert sorted(p.name for p in KC61_REPO_ROOT.iterdir()) == before_names


def test_kc61_main_extended_prefix_debug_dir_rc2_and_no_fs_change(capsys):
    target = KC61_PKG_DIR / "kc61_main_ext_dbg_never"
    assert not target.exists()
    rc = lvc.main(["--goal", "g", "--save-debug-dir", kc61_ext_backslash(target)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 2 and out["error"] == "config_rejected" and not target.exists()


# --- report_out 守卫：扩展前缀、尾随空格/点、ADS 冒号、保留设备名 ---

@pytest.mark.parametrize("variant", ["backslash", "forward", "subdir_back", "upper_drive", "dot_segment"])
def test_kc61_report_out_extended_prefix_src_refused(variant):
    if variant == "backslash":
        raw = kc61_ext_backslash(KC61_PKG_DIR) + "\\kc61_evil_report.json"
    elif variant == "forward":
        raw = kc61_ext_forward(KC61_PKG_DIR) + "/kc61_evil_report.json"
    elif variant == "subdir_back":
        raw = kc61_ext_backslash(KC61_PKG_DIR) + "\\kc61_sub\\kc61_evil.json"
    elif variant == "upper_drive":
        raw = kc61_upper_drive_prefix(KC61_PKG_DIR) + "\\kc61_evil.json"
    else:
        raw = kc61_ext_backslash(SRC_DIR) + "\\neurocu\\..\\neurocu\\kc61_evil.json"
    with pytest.raises(ValueError) as ei:
        lvc._check_report_out_path(raw)
    assert str(ei.value) == "report_out_inside_src_refused"
    assert not (KC61_PKG_DIR / "kc61_evil_report.json").exists()
    assert not (KC61_PKG_DIR / "kc61_evil.json").exists()


def test_kc61_report_out_image_suffix_in_src_keeps_image_error_code():
    raw = kc61_ext_backslash(KC61_PKG_DIR) + "\\evil.png"
    with pytest.raises(ValueError) as ei:
        lvc._check_report_out_path(raw)
    assert str(ei.value) == "report_out_image_suffix_refused"


@pytest.mark.parametrize("name", ["cover.png ", "cover.png.", "photo.JPG ", "a.jpeg ", "foo.JPEG..", "bar.jpg .", "baz.png..."])
def test_kc61_report_out_trailing_space_dot_image_suffix_refused(tmp_path, name):
    with pytest.raises(ValueError) as ei:
        lvc._check_report_out_path(str(tmp_path / name))
    assert str(ei.value) == "report_out_image_suffix_refused"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name,code", [
    ("report.txt:stream", "report_out_ads_colon_refused"),
    ("a:evil.png", "report_out_image_suffix_refused"),
    ("notes.md:hidden", "report_out_ads_colon_refused"),
])
def test_kc61_report_out_ads_colon_refused(tmp_path, name, code):
    with pytest.raises(ValueError) as ei:
        lvc._check_report_out_path(str(tmp_path / name))
    assert str(ei.value) == code
    assert list(tmp_path.iterdir()) == []


def test_kc61_report_out_ads_colon_in_parent_component_refused(tmp_path):
    p = tmp_path / "dir:stream" / "report.json"
    with pytest.raises(ValueError) as ei:
        lvc._check_report_out_path(str(p))
    assert str(ei.value) == "report_out_ads_colon_refused"


@pytest.mark.parametrize("name", ["NUL", "con.json", "COM1.txt", "lpt1.log", "PRN", "aux.json", "COM9", "LPT9.log", "nul.txt "])
def test_kc61_report_out_reserved_device_refused(tmp_path, name):
    with pytest.raises(ValueError) as ei:
        lvc._check_report_out_path(str(tmp_path / name))
    assert str(ei.value) == "report_out_reserved_device_refused"
    assert list(tmp_path.iterdir()) == []


def test_kc61_report_out_normal_json_returns_clean_resolved_path(tmp_path):
    target = tmp_path / "report.json"
    got = lvc._check_report_out_path(str(target))
    assert isinstance(got, Path) and got == target.resolve()
    assert not str(got).startswith("\\\\?\\")


def test_kc61_report_out_normal_tmp_path_with_extended_input_refused_or_clean(tmp_path):
    p = tmp_path / "ok_report.json"
    got = lvc._check_report_out_path(kc61_ext_backslash(p))
    assert isinstance(got, Path) and got.name == "ok_report.json"
    assert not str(got).startswith("\\\\?\\")


def test_kc61_main_extended_prefix_report_out_refused_before_capture(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(lvc, "_default_frame_provider", lambda: calls.append(1) or make_frame())
    raw = kc61_ext_backslash(KC61_PKG_DIR) + "\\kc61_main_evil.json"
    rc = lvc.main(["--goal", "g", "--report-out", raw])
    out = json.loads(capsys.readouterr().out)
    assert rc == 2 and out["error"] == "config_rejected" and calls == []
    assert not (KC61_PKG_DIR / "kc61_main_evil.json").exists()


# --- 纯规范化与包含关系边界 ---

def test_kc61_strip_extended_prefix_unc_and_local():
    assert lvc._strip_extended_prefix("\\\\?\\UNC\\srv\\share\\x") == "\\\\srv\\share\\x"
    assert lvc._strip_extended_prefix("//?/UNC/srv/share/x") == "\\\\srv\\share\\x"
    assert lvc._strip_extended_prefix("\\\\?\\uNc\\srv\\share\\y") == "\\\\srv\\share\\y"
    drive = str(KC61_PKG_DIR)[:2]
    assert lvc._strip_extended_prefix("\\\\?\\" + drive + "\\a\\b") == drive + "\\a\\b"
    assert lvc._strip_extended_prefix("//?/" + drive + "/a/b") == drive + "\\a\\b"
    plain = drive + "\\plain\\x.json"
    assert lvc._strip_extended_prefix(plain) == plain


def test_kc61_path_identity_ignores_prefix_case_and_trailing_chars():
    base_id = lvc._path_identity(KC61_PKG_DIR)
    assert lvc._path_identity(kc61_ext_backslash(KC61_PKG_DIR)) == base_id
    assert lvc._path_identity(kc61_ext_forward(KC61_PKG_DIR)) == base_id
    assert lvc._path_identity(kc61_ext_backslash(KC61_PKG_DIR) + " .") == base_id
    assert lvc._path_identity(kc61_upper_drive_prefix(KC61_PKG_DIR)) == base_id


def test_kc61_is_within_boundary_no_sibling_prefix_false_positive():
    assert lvc._is_within("c:\\foo", "c:\\foo") is True
    assert lvc._is_within("c:\\foo\\bar", "c:\\foo") is True
    assert lvc._is_within("c:\\foobar", "c:\\foo") is False
    assert lvc._is_within("c:\\foo", "c:\\foobar") is False


def test_kc61_src_sibling_name_not_treated_as_src_inside():
    sibling = SRC_DIR.parent / "src_backup_kc61_never_created"
    assert not sibling.exists()
    assert lvc._is_within(lvc._path_identity(sibling), lvc._path_identity(SRC_DIR)) is False
    got = lvc._check_report_out_path(str(sibling / "report.json"))
    assert got.name == "report.json" and not sibling.exists()


def test_kc61_neurocu_sibling_name_not_treated_as_pkg_inside():
    sibling = KC61_PKG_DIR.parent / "neurocu_backup_kc61_never_created"
    assert lvc._is_within(lvc._path_identity(sibling), lvc._path_identity(KC61_PKG_DIR)) is False


def test_kc61_no_leftover_files_in_pkg_or_repo_root():
    assert list(KC61_PKG_DIR.glob("*.png")) == []
    for p in KC61_PKG_DIR.iterdir():
        assert not p.name.startswith("kc61_"), p.name
    for p in KC61_REPO_ROOT.iterdir():
        assert not p.name.startswith("kc61_"), p.name
