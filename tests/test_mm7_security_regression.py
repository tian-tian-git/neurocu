# -*- coding: utf-8 -*-
"""MM7 安全补丁永久回归测试（覆盖 R7 红队 18 个 VULNERABLE_REPRODUCED 场景）。

POC 映射：
- r7_08/r7_09/r7_10：vlm_gateway Bearer `~` 尾段泄露、data URL 变体与 HTTP 500 摘要泄露；
- r7_13/r7_14/r7_15/r7_16：scene_digest 密码 name/value 不可见字符与空白错配泄露；
- r7_26：arena_benchmark 硬链接别名绕过落盘闸；
- r7_30/r7_31/r7_32：grounding_fusion 负/NaN/Inf/非法类型 source_weights；
- r7_38：hud_reader read_bars 非 dict 条目裸 AttributeError；
- r7_42：screen_geometry clamp=True 下 1e308 乘法溢出；
- r7_45/r7_46/r7_47：spatial_calibration tolerance/max_offset/min_ratio/min_anchors 非法参数；
- r7_49/r7_50：label_geometry_resolver bbox inf/nan 崩溃与 max_distance_px NaN/Inf 绕过。

全部测试离线纯内存运行（文件落盘测试仅使用 pytest tmp_path），autouse fixture
禁止真实 socket 连接；不依赖任何外部 POC 文件。
"""
from __future__ import annotations

import base64
import json
import math
import os
import socket
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from neurocu import arena_benchmark as ab
from neurocu import hud_reader as hr
from neurocu import vlm_gateway as vg
from neurocu.contracts import BBox, UIElement
from neurocu.grounding_fusion import fuse_candidates
from neurocu.label_geometry_resolver import _coerce_bbox, resolve_with_label_geometry
from neurocu.scene_digest import summarize_scene
from neurocu.screen_geometry import ScreenMapping
from neurocu.spatial_calibration import auto_calibrate, estimate_offset_transform

B64 = base64.b64encode(b"neurocu-mm7-regression-payload-" * 4).decode("ascii")
B64_PROBE = B64[:24]


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch):
    """禁止真实 TCP 连接：任何意外联网立即以 AssertionError 失败。"""

    def _deny(*args, **kwargs):
        raise AssertionError("real network forbidden")

    monkeypatch.setattr(socket.socket, "connect", _deny)
    monkeypatch.setattr(socket.socket, "connect_ex", _deny)
    monkeypatch.setattr(socket, "create_connection", _deny)
    for key in list(os.environ):
        if "proxy" in key.lower():
            monkeypatch.delenv(key, raising=False)


def _assert_plain_value_error(fn) -> None:
    """断言抛出精确的 ValueError（排除 StatisticsError 等子类裸崩）。"""
    with pytest.raises(ValueError) as exc_info:
        fn()
    assert type(exc_info.value) is ValueError


def _compact(text: str) -> str:
    """去空白与 Cf 不可见格式字符后的骨架。"""
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKC", text)
        if not ch.isspace() and unicodedata.category(ch) != "Cf"
    )


def _pw_digest(name: str, value: str) -> dict:
    el = {
        "name": name,
        "control_type": "EditControl",
        "bbox": {"x": 10, "y": 20, "w": 120, "h": 24},
        "is_password": True,
        "value": value,
    }
    return summarize_scene([el], redact_pii=False, budget_chars=2000)


def _assert_password_masked(text: str, secret_core: str) -> None:
    # 密码核心字符串不以连续可见字符形式出现，且去空白/不可见字符后骨架也不可还原。
    assert secret_core not in text
    assert _compact(secret_core) not in _compact(text)
    assert "Secret9" not in text
    assert "••••" in text
    assert "[PWD]" in text


def _pair(dx: float, dy: float, base_x: float = 100.0, base_y: float = 100.0):
    return ((base_x + dx, base_y + dy), (base_x, base_y))


def _mk_el(index: int, name: str, x: int, y: int, w: int = 40, h: int = 24, ct: str = "Button") -> UIElement:
    return UIElement(index=index, name=name, control_type=ct, bbox=BBox(x, y, w, h))


class _OcrAttr:
    def __init__(self, text, x, y, w, h):
        self.text = text
        self.x, self.y, self.w, self.h = x, y, w, h


class _OcrObj:
    def __init__(self, text, bbox):
        self.text = text
        self.bbox = bbox


# ---------------------------------------------------------------------------
# vlm_gateway：r7_08 / r7_09 / r7_10
# ---------------------------------------------------------------------------
def test_r7_08_bearer_tilde_fully_redacted():
    plain_tok = "tok" + "A" * 20 + "." + "B" * 10
    ctrl = vg.redact_secrets(f"Authorization: Bearer {plain_tok} end")
    assert "***REDACTED***" in ctrl
    assert plain_tok not in ctrl and "B" * 10 not in ctrl

    tilde_tok = "tok" + "A" * 20 + "~" + "B" * 10 + "tail"
    for text in (
        f"Authorization: Bearer {tilde_tok} end",
        f"authorization: bearer {tilde_tok} end",
        f"hdr: Bearer\t{tilde_tok}; next",
    ):
        out = vg.redact_secrets(text)
        assert "***REDACTED***" in out
        assert tilde_tok not in out
        assert "tok" + "A" * 20 + "~" not in out
        assert out.endswith("end") or out.endswith("next")


def test_r7_08_api_key_with_tilde_and_error_path_redacted():
    key = "k~" + "C" * 18 + "~tail"
    ctrl = vg.redact_secrets(f"token={key}", api_key=key)
    assert key not in ctrl and "***REDACTED***" in ctrl

    req = vg.build_chat_request("http://127.0.0.1:11434/v1", "m", "hi", api_key=key)

    def boom_transport(url, headers, body, timeout):
        raise RuntimeError(f"upstream auth failed for Bearer {key}")

    with pytest.raises(vg.VLMTransportError) as exc_info:
        vg.execute_chat(req, api_key=key, transport=boom_transport)
    msg = str(exc_info.value)
    assert key not in msg and "tail" not in msg
    assert "***REDACTED***" in msg


def test_r7_09_data_url_mime_param_variants_omitted():
    ctrl = vg.redact_secrets(f"x data:image/png;base64,{B64} y")
    assert ctrl == "x <image_base64_omitted> y"
    assert B64_PROBE not in ctrl

    variants = [
        f"x data:image/png;charset=utf-8;base64,{B64} y",
        f"x data:image/png;name=shot.png;base64,{B64} y",
        f"x data:image/webp;charset=UTF-8;name=a.png;base64,{B64} y",
    ]
    for text in variants:
        out = vg.redact_secrets(text)
        assert out == "x <image_base64_omitted> y"
        assert B64_PROBE not in out


def test_r7_09_data_url_case_and_space_variants_omitted():
    ctrl = vg.redact_secrets(f"DATA:IMAGE/PNG;BASE64,{B64}")
    assert ctrl == "<image_base64_omitted>"

    variants = [
        f"x DATA:IMAGE/PNG;BASE64,{B64} y",
        f"x DaTa:ImAgE/JpEg;ChArSeT=utf-8;BaSe64,{B64} y",
        f"x data:image/png; base64,{B64} y",
        f"x data:image/png;charset=utf-8;   base64,{B64} y",
    ]
    for text in variants:
        out = vg.redact_secrets(text)
        assert out == "x <image_base64_omitted> y"
        assert B64_PROBE not in out


def test_r7_09_data_url_line_wrap_variants_omitted():
    ctrl = vg.redact_secrets(f"x data:image/png;base64,{B64[:20]}\n{B64[20:]} y")
    assert ctrl == "x <image_base64_omitted> y"

    variants = [
        "x data:image/png;base64,AAAA\rBBBB\rCCCC y",
        f"x data:image/png;base64,{B64[:30]}\r{B64[30:]} y",
        f"x data:image/png;charset=utf-8;base64,{B64[:24]}\r\n  {B64[24:]}\n\t{B64[-12:]} y",
    ]
    for text in variants:
        out = vg.redact_secrets(text)
        assert "<image_base64_omitted>" in out
        assert "BBBB" not in out and "AAAA" not in out
        assert B64_PROBE not in out


def test_r7_10_execute_chat_500_data_url_variants_redacted():
    req = vg.build_chat_request("http://127.0.0.1:11434/v1", "m", "hi")

    def transport_for(payload: bytes):
        return lambda url, headers, body, timeout: (500, payload)

    # 正常对照：标准 data URL 在非 2xx 摘要中被省略
    std_body = ('{"error":"data:image/png;base64,' + B64 + '"}').encode("utf-8")
    with pytest.raises(vg.VLMTransportError) as ctrl_exc:
        vg.execute_chat(req, transport=transport_for(std_body))
    assert "HTTP 500" in str(ctrl_exc.value) and B64_PROBE not in str(ctrl_exc.value)

    # 攻击变体：带 charset 参数、大小写与空格变体同样不泄露 base64 内容
    attack_bodies = [
        ('{"error":"bad","echo":"data:image/png;charset=utf-8;base64,' + B64 + '"}').encode("utf-8"),
        ('{"error":"DATA:IMAGE/PNG;BASE64,' + B64 + '"}').encode("utf-8"),
        ('{"error":"data:image/png; base64,' + B64 + '"}').encode("utf-8"),
    ]
    for body in attack_bodies:
        with pytest.raises(vg.VLMTransportError) as exc_info:
            vg.execute_chat(req, transport=transport_for(body))
        msg = str(exc_info.value)
        assert "HTTP 500" in msg
        assert B64_PROBE not in msg
        assert B64[:16] not in msg


# ---------------------------------------------------------------------------
# scene_digest：r7_13 / r7_14 / r7_15 / r7_16
# ---------------------------------------------------------------------------
def test_r7_13_password_name_zwsp_masked():
    secret = "SuperSecret9"
    ctrl = _pw_digest("登录 SuperSecret9 框", secret)
    assert secret not in ctrl["digest_text"] and "••••" in ctrl["digest_text"]
    assert ctrl["sensitive_redacted_count"] == 1

    for name in (
        "登录 Super\u200bSecret9 框",
        "\u200b登录\u200bSuper\u200b\u200bSecret9\u200b框",
        "Super\u200bS\u200becret9",
    ):
        r = _pw_digest(name, secret)
        assert r["sensitive_redacted_count"] == 1
        _assert_password_masked(r["digest_text"], secret)


def test_r7_14_password_name_invisible_chars_masked():
    secret = "SuperSecret9"
    ctrl = _pw_digest("登录 SuperSecret9 框", secret)
    assert "••••" in ctrl["digest_text"] and secret not in ctrl["digest_text"]

    frags = [
        "Super\ufeffSecret9",
        "Super\u00adSecret9",
        "Super\u2060Secret9",
        "Super\u200dSecret9",
        "Super\u200eSecret9",
        "Super\u200b\u00ad\ufeffSecret9",
    ]
    for frag in frags:
        r = _pw_digest(f"登录 {frag} 框", secret)
        assert r["sensitive_redacted_count"] == 1
        _assert_password_masked(r["digest_text"], secret)


def test_r7_15_password_value_invisible_chars_masked():
    secret = "SuperSecret9"
    ctrl = _pw_digest("登录 SuperSecret9 框", "SuperSecret9")
    assert secret not in ctrl["digest_text"] and "••••" in ctrl["digest_text"]

    values = [
        "Super\u200bSecret9",
        "Super\u00adSecret9",
        "\ufeffSuperSecret9",
        "SuperSec\u200bret9",
        "Super\u2060Sec\u200dret9",
    ]
    for value in values:
        r = _pw_digest("登录 SuperSecret9 框", value)
        assert r["sensitive_redacted_count"] == 1
        _assert_password_masked(r["digest_text"], secret)


def test_r7_16_password_whitespace_mismatch_masked():
    cases = [
        ("登录 SuperSecret9 框", "Super Secret9", "SuperSecret9"),
        ("登录 Super Secret9 框", "SuperSecret9", "SuperSecret9"),
        ("登录 SuperSecret9 框", "Super  Secret9", "SuperSecret9"),
        ("登录 Super\tSecret9 框", "Super\nSecret9", "SuperSecret9"),
    ]
    ctrl = _pw_digest("登录 Super Secret9 框", "Super Secret9")
    assert "••••" in ctrl["digest_text"] and "SuperSecret9" not in ctrl["digest_text"]

    for name, value, core in cases:
        r = _pw_digest(name, value)
        assert r["sensitive_redacted_count"] == 1
        _assert_password_masked(r["digest_text"], core)


# ---------------------------------------------------------------------------
# arena_benchmark：r7_26（全程仅在 tmp_path 内建 fake repo 与硬链接）
# ---------------------------------------------------------------------------
def _make_fake_repo(tmp_path: Path) -> tuple[Path, Path, Path]:
    repo = tmp_path / "fake_repo"
    (repo / "src" / "neurocu").mkdir(parents=True)
    readme = repo / "README.md"
    readme.write_text("FAKE_README_SENTINEL\n", encoding="utf-8")
    long_json = repo / "benchmark_output_target_long_name.json"
    long_json.write_text('{"sentinel": "KEEP_ME"}\n', encoding="utf-8")
    return repo, readme, long_json


def test_r7_26_hardlink_alias_to_fake_readme_rejected(tmp_path, monkeypatch):
    repo, readme, _ = _make_fake_repo(tmp_path)
    alias = tmp_path / "outside_alias.json"
    try:
        os.link(str(readme), str(alias))
    except OSError as exc:
        pytest.skip(f"当前文件系统不支持硬链接 os.link: {exc}")

    # 正常对照：tmp_path 下全新的普通 --json-out 路径可正常落盘
    out_json = tmp_path / "normal_report.json"
    monkeypatch.setattr(ab, "run_all_benchmarks", lambda **k: {"ok": True, "n": 1})
    monkeypatch.setattr(ab, "format_markdown_report", lambda r: "stub report")
    assert ab.main(["--quick", "--json-out", str(out_json)]) == 0
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8")) == {"ok": True, "n": 1}

    # 攻击：指向 fake repo 内 README 的仓外硬链接别名被拒绝且不写盘
    calls = []
    monkeypatch.setattr(ab, "run_all_benchmarks", lambda **k: calls.append(k) or {"ok": True})
    assert os.stat(str(alias)).st_nlink > 1
    with pytest.raises(ValueError) as exc_info:
        ab.main(["--quick", "--json-out", str(alias)])
    assert "硬链接" in str(exc_info.value)
    assert calls == []
    assert readme.read_text(encoding="utf-8") == "FAKE_README_SENTINEL\n"
    assert alias.read_text(encoding="utf-8") == "FAKE_README_SENTINEL\n"
    assert repo.joinpath("README.md").stat().st_nlink == os.stat(str(alias)).st_nlink


def test_r7_26_hardlink_alias_to_long_json_rejected_and_single_link_allowed(tmp_path, monkeypatch):
    repo, _, long_json = _make_fake_repo(tmp_path)
    alias_dir = tmp_path / "outside_subdir"
    alias_dir.mkdir()
    alias = alias_dir / "alias_long.json"
    try:
        os.link(str(long_json), str(alias))
    except OSError as exc:
        pytest.skip(f"当前文件系统不支持硬链接 os.link: {exc}")

    # 正常对照：已存在的单链接（st_nlink == 1）普通文件允许被覆盖
    single = tmp_path / "existing_single.json"
    single.write_text("OLD", encoding="utf-8")
    assert single.stat().st_nlink == 1
    monkeypatch.setattr(ab, "run_all_benchmarks", lambda **k: {"ok": True})
    monkeypatch.setattr(ab, "format_markdown_report", lambda r: "stub")
    assert ab.main(["--quick", "--json-out", str(single)]) == 0
    assert json.loads(single.read_text(encoding="utf-8")) == {"ok": True}
    assert repo.is_dir()

    # 攻击：仓外子目录中的硬链接别名同样被 ValueError 拒绝，原 JSON 未被改写
    before = long_json.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        ab.main(["--quick", "--json-out", str(alias)])
    assert long_json.read_text(encoding="utf-8") == before == '{"sentinel": "KEEP_ME"}\n'


# ---------------------------------------------------------------------------
# grounding_fusion：r7_30 / r7_31 / r7_32
# ---------------------------------------------------------------------------
def test_r7_30_negative_source_weights_rejected():
    cands = [
        {"source": "uia", "box": [0, 0, 40, 40], "confidence": 0.8},
        {"source": "ocr", "box": [12, 0, 40, 40], "confidence": 0.8},
    ]
    ctrl = fuse_candidates(cands)
    assert ctrl["decision"] == "fused" and ctrl["box"] == (6, 0, 40, 40)
    assert all(0.0 <= c <= 40.0 for c in ctrl["center"])

    for bad_weights in ({"uia": -0.5, "ocr": 0.6}, {"uia": -0.1}, {"ocr": -1e-9}):
        with pytest.raises(ValueError):
            fuse_candidates(cands, source_weights=bad_weights)
        # 空候选也必须在入口拒绝，不能静默返回 no_candidates
        with pytest.raises(ValueError):
            fuse_candidates([], source_weights=bad_weights)


def test_r7_31_nan_inf_source_weights_rejected():
    cands = [
        {"source": "uia", "box": [0, 0, 40, 40], "confidence": 0.8},
        {"source": "ocr", "box": [4, 0, 40, 40], "confidence": 0.8},
    ]
    ctrl = fuse_candidates(cands, source_weights={"uia": 1.0, "ocr": 0.85})
    assert ctrl["decision"] == "fused" and math.isfinite(ctrl["score"]) and ctrl["score"] > 0

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        for weights in ({"uia": bad_val}, {"uia": 1.0, "ocr": bad_val}):
            with pytest.raises(ValueError):
                fuse_candidates(cands, source_weights=weights)
            with pytest.raises(ValueError):
                fuse_candidates([], source_weights=weights)


def test_r7_32_invalid_source_weights_types_rejected():
    cands = [{"source": "uia", "box": [0, 0, 40, 40], "confidence": 0.9}]
    ctrl = fuse_candidates(cands, source_weights={"uia": 1.0})
    assert ctrl["decision"] == "single_source" and ctrl["box"] == (0, 0, 40, 40)

    bad_weights = [
        "bad",
        [("uia", 1.0)],
        123,
        ["uia"],
        {"uia": None},
        {"uia": True},
        {"uia": False},
        {"uia": "0.9"},
        {1: 1.0},
    ]
    for weights in bad_weights:
        with pytest.raises(ValueError):
            fuse_candidates(cands, source_weights=weights)


# ---------------------------------------------------------------------------
# hud_reader：r7_38
# ---------------------------------------------------------------------------
def test_r7_38_read_bars_non_dict_entries_structured():
    w, h = 40, 20
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, 0:10] = (70, 225, 95)

    ctrl = hr.read_bars(arr, [{"name": "valid", "box": [0, 0, 10, 20]}])
    assert len(ctrl) == 1 and ctrl[0]["ok"] is True and ctrl[0]["fill_ratio"] == 1.0

    bars = [
        None,
        "x",
        123,
        {"name": "valid", "box": [0, 0, 10, 20]},
        {"name": "half", "box": [0, 0, 20, 20]},
        {"name": "bad", "box": "nope"},
        {"name": "miss"},
    ]
    out = hr.read_bars(arr, bars)
    assert len(out) == len(bars)
    for i in (0, 1, 2):
        assert out[i]["ok"] is False and out[i]["reason"] == "invalid_entry"
        assert out[i]["fill_ratio"] is None
    assert out[3]["ok"] is True and out[3]["fill_ratio"] == 1.0
    assert out[4]["ok"] is True and math.isclose(out[4]["fill_ratio"], 0.5)
    assert out[5]["ok"] is False and out[5]["reason"] == "invalid_box"
    assert out[6]["ok"] is False and out[6]["reason"] == "missing_box"


# ---------------------------------------------------------------------------
# screen_geometry：r7_42
# ---------------------------------------------------------------------------
def test_r7_42_vlm_point_extreme_clamp_returns_finite_bounds():
    m = ScreenMapping(
        capture_w=1920.0, capture_h=1080.0, origin_x=100.0, origin_y=50.0,
        source_w=1920.0, source_h=1080.0,
    )
    ctrl = m.from_vlm_point(500.0, 500.0, clamp=True)
    assert ctrl == (1060, 590)

    for val, expected in ((1e308, (2020, 50)), (-1e308, (100, 50))):
        got = m.from_vlm_point(val, 0.0, clamp=True)
        assert got == expected
        assert all(isinstance(v, int) and math.isfinite(v) for v in got)
        got_norm = m.from_vlm_point(val, 0.0, normalized=True, clamp=True)
        assert all(isinstance(v, int) and math.isfinite(v) for v in got_norm)


def test_r7_42_from_normalized_extreme_clamp_and_nonclamp_value_error():
    m2 = ScreenMapping(
        capture_w=1280.0, capture_h=720.0, origin_x=10.0, origin_y=20.0,
        source_w=1280.0, source_h=720.0,
    )
    assert m2.from_normalized(0.5, 0.5, clamp=True) == (640.0, 360.0)
    pos = m2.from_normalized(1e308, 0.5, clamp=True)
    neg = m2.from_normalized(0.5, -1e308, clamp=True)
    assert pos == (1280.0, 360.0)
    assert neg == (640.0, 0.0)

    m = ScreenMapping(
        capture_w=1920.0, capture_h=1080.0, origin_x=100.0, origin_y=50.0,
        source_w=1920.0, source_h=1080.0,
    )
    # 非 clamp 越界或溢出仍为 ValueError；clamp=True 对 NaN/Inf 本身仍拒绝
    with pytest.raises(ValueError):
        m.from_vlm_point(1e308, 0.0, clamp=False)
    with pytest.raises(ValueError):
        m.from_normalized(1.5, 0.5, clamp=False)
    with pytest.raises(ValueError):
        m.from_vlm_point(float("nan"), 0.0, clamp=True)
    with pytest.raises(ValueError):
        m.from_normalized(float("inf"), 0.5, clamp=True)


# ---------------------------------------------------------------------------
# spatial_calibration：r7_45 / r7_46 / r7_47
# ---------------------------------------------------------------------------
def test_r7_45_tolerance_px_invalid_values_raise_value_error():
    good = [_pair(10.0, 5.0), _pair(11.0, 5.0), _pair(12.0, 5.0)]
    ctrl = estimate_offset_transform(good)
    assert ctrl.applied is True and ctrl.dx == 11.0 and ctrl.dy == 5.0 and ctrl.reason == "ok"

    for bad_tol in (float("nan"), float("inf"), float("-inf"), -1.0, -0.5, True, "5"):
        _assert_plain_value_error(lambda v=bad_tol: estimate_offset_transform(good, tolerance_px=v))

    # tolerance_px=0.0 是合法非负边界，不应抛异常
    zero_tol = estimate_offset_transform([_pair(11.0, 5.0)] * 3, tolerance_px=0.0)
    assert zero_tol.applied is True and zero_tol.dx == 11.0


def test_r7_46_max_offset_px_nan_inf_rejected_in_estimate_and_auto():
    far = [_pair(400.5, 200.0), _pair(400.5, 200.0)]
    ctrl = estimate_offset_transform(far)
    assert ctrl.applied is False and ctrl.reason == "offset_exceeds_limit" and ctrl.dx == 0.0

    for bad_max in (float("nan"), float("inf"), float("-inf"), -1.0, True):
        _assert_plain_value_error(lambda v=bad_max: estimate_offset_transform(far, max_offset_px=v))
        # auto_calibrate 公开入口同样拒绝非法 max_offset_px
        _assert_plain_value_error(lambda v=bad_max: auto_calibrate([], [], max_offset_px=v))

    zero_max = estimate_offset_transform(far, max_offset_px=0.0)
    assert zero_max.applied is False and zero_max.reason == "offset_exceeds_limit"


def test_r7_47_min_inlier_ratio_and_min_anchors_guard_not_bypassed():
    anchors = [_pair(10.0, 5.0) for _ in range(4)]
    for dx, dy in ((30.0, 5.0), (30.0, 20.0), (30.0, -25.0), (5.0, 25.0), (5.0, -25.0), (-10.0, 20.0)):
        anchors.append(_pair(dx, dy))
    ctrl_ratio = estimate_offset_transform(anchors, tolerance_px=3.0)
    assert ctrl_ratio.applied is False and ctrl_ratio.reason == "low_inlier_ratio"
    assert ctrl_ratio.inliers == 4 and ctrl_ratio.total_anchors == 10

    one = [_pair(10.0, 5.0)]
    ctrl_one = estimate_offset_transform(one)
    assert ctrl_one.applied is False and ctrl_one.reason == "too_few_anchors"

    _assert_plain_value_error(
        lambda: estimate_offset_transform(anchors, tolerance_px=3.0, min_inlier_ratio=float("nan"))
    )
    _assert_plain_value_error(
        lambda: estimate_offset_transform(anchors, tolerance_px=3.0, min_inlier_ratio=1.5)
    )
    _assert_plain_value_error(lambda: estimate_offset_transform(one, min_anchors=float("nan")))
    _assert_plain_value_error(lambda: estimate_offset_transform(one, min_anchors=True))
    _assert_plain_value_error(lambda: estimate_offset_transform(one, min_anchors=0))
    _assert_plain_value_error(lambda: estimate_offset_transform(one, min_anchors=1.5))


# ---------------------------------------------------------------------------
# label_geometry_resolver：r7_49 / r7_50
# ---------------------------------------------------------------------------
def test_r7_49_ocr_bbox_nonfinite_safely_skipped():
    btn = _mk_el(1, "", 156, 100, w=64, h=28, ct="Button")
    ctrl = resolve_with_label_geometry("保存", [btn], ocr_tokens=[("保存", [100, 102, 44, 24])])
    assert ctrl.found is True and ctrl.element is btn and ctrl.confidence == 0.75

    nan, inf = float("nan"), float("inf")
    bad_tokens = [
        ("保存", [100, 102, inf, 24]),
        ("保存", [100, 102, 44, nan]),
        {"text": "保存", "bbox": [100, 102, 40, nan]},
        {"text": "保存", "bbox": {"x": 100, "y": 102, "w": inf, "h": 24}},
        _OcrObj("保存", _OcrAttr("", 100, 102, inf, 24)),
        _OcrObj("保存", {"x": 100, "y": 102, "w": 40, "h": nan}),
    ]
    for tok in bad_tokens:
        res = resolve_with_label_geometry("保存", [btn], ocr_tokens=[tok])
        assert res.found is False and res.reason == "label_geometry_no_anchor"

    for bad_raw in ([100, 102, inf, 24], [100, 102, 44, nan], {"x": 0, "y": 0, "w": inf, "h": 5}):
        assert _coerce_bbox(bad_raw) is None

    # 坏 token 与好 token 混合时仅跳过坏 bbox，好标签锚点仍能正常命中
    mixed = resolve_with_label_geometry(
        "保存", [btn], ocr_tokens=bad_tokens + [("保存", [100, 102, 44, 24])]
    )
    assert mixed.found is True and mixed.element is btn


def test_r7_50_max_distance_px_invalid_values_cannot_bypass_guard():
    far_btn = _mk_el(1, "", 1900, 104, w=64, h=28, ct="Button")
    near_btn = _mk_el(2, "", 156, 100, w=64, h=28, ct="Button")
    tok = [("保存", BBox(100, 100, 40, 24))]

    ctrl_far = resolve_with_label_geometry("保存", [far_btn], ocr_tokens=tok)
    assert ctrl_far.found is False and ctrl_far.reason == "label_geometry_no_candidate"

    # 距离护栏本身有效：近按钮默认 240px 内命中，收紧到 30px 后拒识
    ctrl_near = resolve_with_label_geometry("保存", [near_btn], ocr_tokens=tok)
    assert ctrl_near.found is True and ctrl_near.reason == "label_geometry"
    tight = resolve_with_label_geometry("保存", [near_btn], ocr_tokens=tok, max_distance_px=30.0)
    assert tight.found is False and tight.reason == "label_geometry_no_candidate"

    for bad_dist in (float("nan"), float("inf"), -5.0, True, "abc"):
        with pytest.raises(ValueError) as exc_info:
            resolve_with_label_geometry("保存", [far_btn], ocr_tokens=tok, max_distance_px=bad_dist)
        assert type(exc_info.value) is ValueError
