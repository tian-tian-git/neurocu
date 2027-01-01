# -*- coding: utf-8 -*-
"""MM3 剩余 P2 修复专项回归测试（全部在沙箱源码与临时目录上运行）。"""
from __future__ import annotations

import io
import json
import math

import numpy as np
import pytest
from PIL import Image

import neurocu.vision.fusion as fusion_mod
from neurocu.contracts import BBox, ScreenPacket
from neurocu.telemetry import SessionRecorder, SessionReplayer, TimeLedger
from neurocu.telemetry.compressor import TrajectoryToSkillCompressor
from neurocu.telemetry.recorder import REDACTED
from neurocu.vision.fovea_pack import FovealPacker
from neurocu.vision.screen_capture import crop_rgb, to_png_bytes
from neurocu.vision.template_rebind import LocalTemplateRebinder


def _record_payload(tmp_path, payload, redact_secrets=True):
    path = tmp_path / "rec.jsonl"
    with SessionRecorder(str(path), overwrite=True, redact_secrets=redact_secrets) as rec:
        rec.record_event("note", payload, timestamp_ms=1000.0)
    raw = path.read_text(encoding="utf-8")
    return json.loads(raw.splitlines()[0])["data"], raw


# ------------------------- 密钥键名脱敏（r11 根因扩展） -------------------------

def test_zwsp_u200b_secret_keys_redacted(tmp_path):
    payload = {"pass\u200bword": "s1", "to\u200bken": "s2", "api_\u200bkey": "s3"}
    data, raw = _record_payload(tmp_path, payload)
    assert data == {"pass\u200bword": REDACTED, "to\u200bken": REDACTED, "api_\u200bkey": REDACTED}
    assert all(s not in raw for s in ("s1", "s2", "s3"))


def test_zwnj_zwj_u200c_u200d_secret_keys_redacted(tmp_path):
    payload = {"pass\u200cword": "s1", "tok\u200den": "s2"}
    data, _ = _record_payload(tmp_path, payload)
    assert data == {"pass\u200cword": REDACTED, "tok\u200den": REDACTED}


def test_bom_fe_ff_inserted_secret_keys_redacted(tmp_path):
    payload = {"\ufeffpassword": "s1", "pass\ufeffword": "s2", "\ufefftoken\ufeff": "s3"}
    data, _ = _record_payload(tmp_path, payload)
    assert all(v == REDACTED for v in data.values()) and len(data) == 3


def test_nfkc_fullwidth_secret_keys_redacted(tmp_path):
    payload = {"ｐａｓｓｗｏｒｄ": "full-pass", "ＴＯＫＥＮ": "full-tok", "ａｐｉ_ｋｅｙ": "full-key"}
    data, raw = _record_payload(tmp_path, payload)
    assert all(v == REDACTED for v in data.values()) and len(data) == 3
    assert all(s not in raw for s in ("full-pass", "full-tok", "full-key"))


def test_other_cf_format_characters_also_stripped(tmp_path):
    # U+00AD SOFT HYPHEN、U+2060 WORD JOINER、U+200E LRM 均为 Unicode category == 'Cf'
    payload = {"pass\u00adword": "s1", "to\u2060ken": "s2", "sec\u200eret": "s3"}
    data, _ = _record_payload(tmp_path, payload)
    assert all(v == REDACTED for v in data.values()) and len(data) == 3


def test_non_sensitive_words_untouched_and_substring_rule_unchanged(tmp_path):
    payload = {
        "keyboard_layout": "zh-CN",
        "passage_title": "第一章 概述",
        "author_name": "张三",
        "key_signature": "C major",
        "nested": [{"token_count": 42}],  # token_count 含 token，原契约即子串脱敏，验证原规则未放宽
        "normal_tokenizer_note": "keep-if-no-token",  # 含 token 也按原子串规则脱敏
    }
    data, _ = _record_payload(tmp_path, payload)
    assert data["keyboard_layout"] == "zh-CN"
    assert data["passage_title"] == "第一章 概述"
    assert data["author_name"] == "张三"
    assert data["key_signature"] == "C major"
    assert data["nested"] == [{"token_count": REDACTED}]
    assert data["normal_tokenizer_note"] == REDACTED


def test_mixed_case_and_deep_nested_collections_redacted(tmp_path):
    payload = {
        "PaSs\u200bwOrD": "top-secret",
        "items": [
            [{"SeCrEt": "in-list"}],
            {"Deep": {"api\u200c_key": "deep-key"}},
        ],
    }
    data, raw = _record_payload(tmp_path, payload)
    assert data["PaSs\u200bwOrD"] == REDACTED
    assert data["items"][0][0]["SeCrEt"] == REDACTED
    assert data["items"][1]["Deep"]["api\u200c_key"] == REDACTED
    assert all(s not in raw for s in ("top-secret", "in-list", "deep-key"))


def test_redact_secrets_false_still_disables_key_redaction(tmp_path):
    data, _ = _record_payload(tmp_path, {"pass\u200bword": "visible"}, redact_secrets=False)
    assert data["pass\u200bword"] == "visible"


# ------------------------- TimeLedger 浮点溢出（r12 根因扩展） -------------------------

def test_ledger_auto_total_overflow_raises_valueerror_and_is_atomic():
    led = TimeLedger()
    led.record_step(1, {"capture_ms": 10.0})
    with pytest.raises(ValueError):
        led.record_step(2, {"capture_ms": 1e308, "llm_total_ms": 1e308})
    assert len(led.steps) == 1 and led.steps[0]["total_ms"] == 10.0


def test_ledger_summary_total_wall_overflow_raises_valueerror():
    led = TimeLedger()
    led.record_step(1, {"capture_ms": 1.0, "total_ms": 1e308})
    led.record_step(2, {"capture_ms": 1.0, "total_ms": 1e308})
    with pytest.raises(ValueError):
        led.summary()


def test_ledger_large_stage_mean_does_not_overflow_intermediate_sum():
    led = TimeLedger()
    led.record_step(1, {"capture_ms": 1e308, "total_ms": 1.0})
    led.record_step(2, {"capture_ms": 1e308, "total_ms": 1.0})
    s = led.summary()
    assert math.isfinite(s["total_wall_ms"]) and s["total_wall_ms"] == 2.0
    assert math.isfinite(s["stages"]["capture_ms"]["mean_ms"])
    assert s["stages"]["capture_ms"]["mean_ms"] == pytest.approx(1e308, rel=1e-12)


def test_ledger_normal_and_edge_finite_values_stay_finite_nonnegative():
    led = TimeLedger()
    led.record_step(1, {"capture_ms": 0.0, "execute_ms": 3.5, "llm_ttft_ms": 99.0, "llm_total_ms": 7.0})
    s = led.summary()
    assert s["total_wall_ms"] == 10.5
    assert all(math.isfinite(v) and v >= 0 for v in s["stages"]["execute_ms"].values())


# ------------------------- 视觉侧 4 项修复 -------------------------

class _FakeUser32:
    def __init__(self):
        self.fail = False

    def WindowFromPoint(self, pt):
        if self.fail:
            raise OSError("synthetic user32 failure")
        return 200

    def GetAncestor(self, hwnd, flag):
        return int(hwnd) if int(hwnd) in (100, 200) else 0

    def IsWindow(self, hwnd):
        return int(hwnd) in (100, 200)

    def GetWindowLongW(self, hwnd, idx):
        return 0

    def GetParent(self, hwnd):
        return 0

    def IsChild(self, a, b):
        return False


def test_occlusion_valid_target_fail_closed_on_nonfinite_and_user32_error(monkeypatch):
    fake = _FakeUser32()
    monkeypatch.setattr(fusion_mod, "_USER32", fake)
    chk = fusion_mod.WindowOcclusionChecker()
    for px, py in [(float("nan"), 50.0), (50.0, float("inf")), (float("-inf"), 1.0)]:
        occ, owner = chk.is_point_occluded(100, px, py)
        assert occ is True and isinstance(owner, int) and not (occ is False and owner == 0)
    fake.fail = True
    assert chk.is_point_occluded(100, 50.0, 50.0) == (True, 0)
    fake.fail = False
    assert chk.is_point_occluded(100, 50.0, 50.0) == (True, 200)
    # 零句柄与失效句柄仍不误报遮挡
    assert chk.is_point_occluded(0, float("nan"), 0)[0] is False
    assert chk.is_point_occluded(999, 50.0, 50.0)[0] is False


def test_fovea_zero_area_frames_return_text_fallback_without_exception():
    packer = FovealPacker()
    for shape in ((0, 0, 3), (0, 8, 3), (8, 0, 3)):
        pkt = packer.build_packet([], screen_arr=np.zeros(shape, dtype=np.uint8), foreground_hwnd=1)
        assert isinstance(pkt, ScreenPacket)
        assert pkt.width == shape[1] and pkt.height == shape[0]
        assert pkt.foveal_crops == [] and pkt.png_bytes is None


def _make_template_scene():
    rng = np.random.default_rng(7)
    canvas = np.full((240, 320, 3), 30, dtype=np.uint8)
    patch = rng.integers(0, 255, size=(40, 60, 3), dtype=np.uint8)
    canvas[80:120, 100:160] = patch
    reb = LocalTemplateRebinder()
    tmpl = reb.extract_template(canvas, BBox(100, 80, 60, 40))
    return reb, canvas, tmpl


@pytest.mark.parametrize("bbox", [
    BBox(float("nan"), 80, 60, 40),
    BBox(100, float("inf"), 60, 40),
    BBox(100, 80, 60, float("nan")),
])
def test_rebind_nonfinite_prev_bbox_returns_lost(bbox):
    reb, canvas, tmpl = _make_template_scene()
    res = reb.rebind(canvas, bbox, tmpl)
    assert res.found is False and res.status == "lost"


@pytest.mark.parametrize("scales", [(float("nan"),), (float("inf"),), (0.0,), (-2.0,), (1e308,)])
def test_rebind_invalid_scales_filtered_without_exception(scales):
    reb, canvas, tmpl = _make_template_scene()
    res = reb.rebind(canvas, BBox(100, 80, 60, 40), tmpl, scales=scales)
    assert res.found is False and res.status == "lost"


def test_rebind_mixed_valid_and_invalid_scales_keeps_valid_match():
    reb, canvas, tmpl = _make_template_scene()
    res = reb.rebind(canvas, BBox(100, 80, 60, 40), tmpl, scales=(float("nan"), 1.0, float("inf")))
    assert res.found is True and res.status == "ok"


def test_crop_rgb_nonfinite_returns_empty_and_zero_png_encodes_placeholder():
    arr = np.full((50, 60, 3), 128, dtype=np.uint8)
    for b in (BBox(float("nan"), 0, 10, 10), BBox(0, 0, float("inf"), 10), BBox(0, 0, 10, float("nan"))):
        out = crop_rgb(arr, b)
        assert out.shape[0] == 0 or out.shape[1] == 0
    png, w, h = to_png_bytes(np.zeros((0, 0, 3), dtype=np.uint8))
    assert (w, h) == (1, 1) and len(png) > 0
    with Image.open(io.BytesIO(png)) as im:
        assert im.size == (1, 1) and im.format == "PNG"


# ------------------------- 遥测结构容错（r04、r07） -------------------------

def _ev(seq, etype, data, ts=0.0):
    return {"seq": seq, "session_id": "s", "ts_ms": ts, "type": etype, "data": data}


@pytest.mark.parametrize("events", [
    [_ev(1, "action_proposed", {"action": {"action_type": "click"}}),
     _ev(2, "action_executed", {"action": {"action_type": "click"}, "result": "ok"}),
     _ev(3, "verification", {"passed": True, "evidence_level": 5})],
    [_ev(1, "action_proposed", {"action": "click"}),
     _ev(2, "action_executed", {"action": "click"}),
     _ev(3, "verification", {"passed": True, "evidence_level": 5})],
    [_ev(1, "action_proposed", {"action": {"action_type": "click"}}),
     _ev(2, "action_executed", {"action": {"action_type": "click"}}),
     _ev(3, "verification", ["passed", "L5"])],
    [_ev(1, "action_proposed", {"action": {"action_type": "click"}}),
     _ev(2, "action_executed", {"action": {"action_type": "click"}}),
     _ev("x", "verification", {"passed": True, "evidence_level": 5})],
    [_ev(1, "action_proposed", {"action": {"action_type": "click"}}),
     _ev(2, "action_executed", ["not", "dict"]),
     _ev(3, "verification", {"passed": True, "evidence_level": 5})],
])
def test_compressor_malformed_event_shapes_return_structured_result(events):
    comp = TrajectoryToSkillCompressor()
    out = comp.compress_events(events)
    assert isinstance(out["steps"], list)
    for k in ("kept_count", "dropped_unverified_count", "semantic_ref_count", "pixel_fallback_count"):
        assert isinstance(out[k], int) and out[k] >= 0


def test_compressor_non_dict_events_and_meta_do_not_crash_and_valid_flow_kept():
    comp = TrajectoryToSkillCompressor()
    messy = [None, "bad", {"seq": None, "type": "action_proposed", "data": None}]
    assert comp.compress_events(messy)["kept_count"] == 0
    action = {"action_type": "click", "x": 5.0, "y": 6.0, "meta": "not-a-dict"}
    normal = [
        _ev(1, "action_proposed", {"action": action}),
        _ev(2, "action_executed", {"action": action}),
        _ev(3, "verification", {"passed": True, "evidence_level": 5}),
    ]
    assert comp.compress_events(normal)["kept_count"] == 1


def test_replay_malformed_records_summary_and_markdown_stay_finite():
    bad_events = [
        {"seq": 1, "type": "note", "data": {}},
        {"seq": 2, "ts_ms": None, "type": "note", "data": None},
        {"seq": 3, "ts_ms": "not-a-number", "type": "action_executed", "data": {"action": "click"}},
        {"seq": 4, "ts_ms": float("inf"), "type": "note", "data": {}},
    ]
    rep = SessionReplayer(bad_events)
    s = rep.summary()
    for k in ("first_ts_ms", "last_ts_ms", "duration_ms", "success_rate"):
        assert math.isfinite(s[k]) and s[k] >= 0
    md = rep.to_markdown_report()
    assert "NeuroCU 会话复盘报告" in md and "inf" not in md.lower() and "nan" not in md.lower()


def test_replay_from_jsonl_rejects_nonfinite_ts_with_line_number(tmp_path):
    p1 = tmp_path / "inf.jsonl"
    p1.write_text('{"seq": 1, "ts_ms": 1e999, "type": "note", "data": {}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        SessionReplayer.from_jsonl(str(p1))

    p2 = tmp_path / "nan_line2.jsonl"
    p2.write_text(
        '{"seq": 1, "ts_ms": 10.0, "type": "note", "data": {}}\n'
        '{"seq": 2, "ts_ms": NaN, "type": "note", "data": {}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="line 2"):
        SessionReplayer.from_jsonl(str(p2))



# ------------------------- 负面评审边界复验 -------------------------

def test_ledger_huge_int_rejected_as_valueerror_and_max_float_mean_finite():
    import sys
    with pytest.raises(ValueError):
        TimeLedger().record_step(1, {"capture_ms": 10**400})
    led = TimeLedger()
    for _ in range(3):
        led.record_step(1, {"capture_ms": sys.float_info.max, "total_ms": 1.0})
    mean_ms = led.summary()["stages"]["capture_ms"]["mean_ms"]
    assert math.isfinite(mean_ms) and mean_ms <= sys.float_info.max


def test_replay_markdown_survives_ledger_wall_sum_overflow():
    evs = [
        {"seq": 1, "ts_ms": 1000.0, "type": "action_executed",
         "data": {"action": {"action_type": "click"}, "durations": {"execute_ms": 1.0, "total_ms": 1e308}}},
        {"seq": 2, "ts_ms": 1010.0, "type": "action_executed",
         "data": {"action": {"action_type": "click"}, "durations": {"execute_ms": 1.0, "total_ms": 1e308}}},
    ]
    md = SessionReplayer(evs).to_markdown_report()
    assert "NeuroCU 会话复盘报告" in md and "inf" not in md.lower()


def test_rebind_and_crop_derived_overflow_coordinates_do_not_raise():
    reb, canvas, tmpl = _make_template_scene()
    res = reb.rebind(canvas, BBox(1e308, 0, 1e308, 10), tmpl)
    assert res.found is False and res.status == "lost"
    arr = np.zeros((20, 20, 3), dtype=np.uint8)
    out = crop_rgb(arr, BBox(1e308, 0, 1e308, 10))
    assert out.shape[0] == 0 or out.shape[1] == 0


def test_replay_from_jsonl_rejects_numeric_string_ts(tmp_path):
    p = tmp_path / "str_ts.jsonl"
    p.write_text('{"seq": 1, "ts_ms": "1000", "type": "note", "data": {}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        SessionReplayer.from_jsonl(str(p))


def test_occlusion_iswindow_failure_also_fail_closed_for_nonzero_target(monkeypatch):
    class _BrokenUser32(_FakeUser32):
        def WindowFromPoint(self, pt):
            raise OSError("winfrompoint broken")

        def IsWindow(self, hwnd):
            raise OSError("iswindow broken")

    monkeypatch.setattr(fusion_mod, "_USER32", _BrokenUser32())
    chk = fusion_mod.WindowOcclusionChecker()
    assert chk.is_point_occluded(100, 10.0, 10.0) == (True, 0)
    assert chk.is_point_occluded(0, 10.0, 10.0) == (False, 0)
