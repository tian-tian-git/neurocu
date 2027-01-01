"""vlm_gateway 离线纯内存测试：零真实网络、零真实键鼠、零磁盘图像写入。"""

from __future__ import annotations

import ast
import base64
import json
import os
import struct
import zlib
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest

from neurocu.universal_input_plan import DryRunInputRecorder
from neurocu.vlm_gateway import (
    PrivacyGateError,
    VLMParseError,
    VLMPolicy,
    VLMTransportError,
    assert_endpoint_allowed,
    build_chat_request,
    encode_png_rgb_bytes,
    execute_chat,
    extract_json_payload,
    is_local_endpoint,
    parse_and_plan_vlm_actions,
    plan_from_vlm_response,
    redact_secrets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "src" / "neurocu" / "vlm_gateway.py"


def _collect_image_files() -> set[str]:
    found: set[str] = set()
    exts = {".png", ".jpg", ".jpeg"}
    for root, dirs, files in os.walk(REPO_ROOT):
        for name in files:
            if Path(name).suffix.lower() in exts:
                found.add(str(Path(root) / name))
    return found


@pytest.fixture(scope="module", autouse=True)
def _repo_images_unchanged():
    before = _collect_image_files()
    yield
    after = _collect_image_files()
    assert before == after


def _parse_png_in_memory(png: bytes) -> tuple[int, int, int, int, bytes]:
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    ihdr = None
    idat_parts = []
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos:pos + 4])
        tag = png[pos + 4:pos + 8]
        data = png[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", png[pos + 8 + length:pos + 12 + length])
        assert zlib.crc32(tag + data) & 0xFFFFFFFF == crc
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", data)
        elif tag == b"IDAT":
            idat_parts.append(data)
        elif tag == b"IEND":
            break
        pos += 12 + length
    assert ihdr is not None
    w, h, bitdepth, colortype, comp, filt, interlace = ihdr
    assert comp == 0 and filt == 0 and interlace == 0
    raw = zlib.decompress(b"".join(idat_parts))
    stride = 1 + w * 3
    assert len(raw) == h * stride
    pixels = bytearray()
    for y in range(h):
        row = raw[y * stride:(y + 1) * stride]
        assert row[0] == 0
        pixels.extend(row[1:])
    return w, h, bitdepth, colortype, bytes(pixels)


def _ihdr_dims(png: bytes) -> tuple[int, int]:
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    (length,) = struct.unpack(">I", png[8:12])
    assert png[12:16] == b"IHDR" and length == 13
    w, h = struct.unpack(">II", png[16:24])
    return w, h


# 1. AST / source hygiene

def test_ast_top_level_import_whitelist():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    allowed_modules = {
        "__future__", "base64", "json", "math", "re", "struct", "zlib", "dataclasses",
        "typing", "urllib.parse", "numpy",
        "neurocu.fovea_frame", "neurocu.universal_input_plan",
    }
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name in allowed_modules, alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.module in allowed_modules, node.module


def test_source_no_forbidden_calls_or_modules():
    src = MODULE_PATH.read_text(encoding="utf-8")
    assert "subprocess" not in src
    assert "eval(" not in src
    assert "exec(" not in src
    assert "socket" not in src
    assert "os.system" not in src


def test_urllib_request_only_imported_inside_function():
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(a.name != "urllib.request" for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "urllib.request"


# 2. is_local_endpoint / assert_endpoint_allowed matrix

@pytest.mark.parametrize("url", [
    "http://127.0.0.1:11434/v1",
    "http://localhost:1234/v1",
    "http://[::1]:8080/v1",
    "http://LOCALHOST:11434/v1",
    "https://127.0.0.1:8443/v1",
])
def test_is_local_endpoint_accepts_loopback(url):
    assert is_local_endpoint(url) is True
    assert assert_endpoint_allowed(url, VLMPolicy()) is None


@pytest.mark.parametrize("url", [
    "http://127.0.0.1.evil.com/v1",
    "http://localhost.evil.com",
    "http://192.168.1.5:11434/v1",
    "http://0.0.0.0:11434/v1",
    "file:///etc/passwd",
    "http://user:pw@127.0.0.1:11434/v1",
    "https://api.openai.com/v1",
    "http://[::1].evil.com/v1",
    "not-a-url",
    "",
])
def test_is_local_endpoint_rejects_non_loopback_or_malformed(url):
    assert is_local_endpoint(url) is False
    with pytest.raises(PrivacyGateError):
        assert_endpoint_allowed(url, VLMPolicy())


def test_cloud_https_requires_allow_cloud_flag():
    url = "https://api.openai.com/v1"
    with pytest.raises(PrivacyGateError) as ei:
        assert_endpoint_allowed(url, VLMPolicy(allow_cloud=False))
    assert "non-local endpoint blocked by privacy policy (allow_cloud=False)" in str(ei.value)
    assert assert_endpoint_allowed(url, VLMPolicy(allow_cloud=True)) is None


def test_cloud_plaintext_http_blocked_even_when_allow_cloud_true():
    with pytest.raises(PrivacyGateError):
        assert_endpoint_allowed("http://api.openai.com/v1", VLMPolicy(allow_cloud=True))


def test_privacy_error_does_not_leak_query_secret():
    url = "https://evil.example.com/v1?api_key=supersecretqueryvalue123"
    with pytest.raises(PrivacyGateError) as ei:
        assert_endpoint_allowed(url, VLMPolicy(allow_cloud=False))
    assert "supersecretqueryvalue123" not in str(ei.value)


def test_url_split_edge_cases():
    assert is_local_endpoint("http://127.0.0.1:99999/v1") is False
    assert is_local_endpoint("http://[::1") is False
    assert is_local_endpoint("ftp://127.0.0.1/v1") is False


# 3. Privacy gate spy tests

def test_build_chat_request_blocks_cloud_before_png_encoding(monkeypatch):
    import neurocu.vlm_gateway as vg

    called = {"encode": 0, "transport": 0}
    orig_encode = vg.encode_png_rgb_bytes

    def counting_encode(arr):
        called["encode"] += 1
        return orig_encode(arr)

    monkeypatch.setattr(vg, "encode_png_rgb_bytes", counting_encode)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(PrivacyGateError):
        vg.build_chat_request("https://api.openai.com/v1", "m", "hi", img)
    assert called["encode"] == 0


def test_execute_chat_rechecks_tampered_url_and_never_calls_transport():
    img = np.zeros((20, 30, 3), dtype=np.uint8)
    req = build_chat_request("http://127.0.0.1:11434/v1", "m", "describe", img)
    req["url"] = "https://evil.example.com/v1/chat/completions"
    calls = []

    def spy_transport(url, headers, body, timeout):
        calls.append((url, headers, body, timeout))
        return 200, b'{"choices":[{"message":{"content":"ok"}}]}'

    with pytest.raises(PrivacyGateError):
        execute_chat(req, transport=spy_transport)
    assert calls == []

    req2 = build_chat_request("http://127.0.0.1:11434/v1", "m", "describe")
    req2["url"] = "http://192.168.1.100:11434/v1/chat/completions"
    with pytest.raises(PrivacyGateError):
        execute_chat(req2, policy=VLMPolicy(allow_cloud=True), transport=spy_transport)
    assert calls == []


# 4. Pure in-memory PNG encoding

def test_encode_png_exact_roundtrip_37x53():
    rng = np.random.default_rng(20260101)
    arr = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
    arr[0, 0] = (255, 0, 128)
    arr[36, 52] = (255, 0, 128)
    png = encode_png_rgb_bytes(arr)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    w, h, bd, ct, pixels = _parse_png_in_memory(png)
    assert (w, h, bd, ct) == (53, 37, 8, 2)
    assert pixels == arr.tobytes()


def test_encode_png_clips_and_casts_non_uint8_and_rejects_bad_shape():
    arr = np.array([[[-5.0, 300.2, 127.6]]], dtype=np.float64)
    png = encode_png_rgb_bytes(arr)
    w, h, bd, ct, pixels = _parse_png_in_memory(png)
    assert (w, h, bd, ct) == (1, 1, 8, 2)
    assert pixels == bytes([0, 255, 127])
    with pytest.raises(ValueError):
        encode_png_rgb_bytes(np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        encode_png_rgb_bytes(np.zeros((4, 4, 4), dtype=np.uint8))


# 5. build_chat_request thumbnail, meta, headers, payload

def test_build_chat_request_thumbnail_and_meta():
    img = np.zeros((1000, 2000, 3), dtype=np.uint8)
    req = build_chat_request(
        "http://127.0.0.1:11434/v1/",
        "qwen-vl",
        "what is on screen?",
        img,
        api_key="sk-testsecretkey123456",
        system_prompt="you are a planner",
        policy=VLMPolicy(max_image_side=400, max_tokens=256, temperature=0.2),
    )
    assert req["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer sk-testsecretkey123456"
    assert req["headers"]["Content-Type"] == "application/json"
    payload = req["payload"]
    assert payload["model"] == "qwen-vl"
    assert payload["max_tokens"] == 256
    assert payload["temperature"] == 0.2
    assert payload["stream"] is False
    assert payload["response_format"] == {"type": "json_object"}
    msgs = payload["messages"]
    assert msgs[0] == {"role": "system", "content": "you are a planner"}
    assert msgs[-1]["role"] == "user"
    content = msgs[-1]["content"]
    assert content[0] == {"type": "text", "text": "what is on screen?"}
    data_url = content[1]["image_url"]["url"]
    assert data_url.startswith("data:image/png;base64,")
    png = base64.b64decode(data_url.split(",", 1)[1])
    tw, th = _ihdr_dims(png)
    assert (tw, th) == (400, 200)
    assert req["meta"] == {
        "orig_width": 2000, "orig_height": 1000, "sent_width": 400, "sent_height": 200,
    }
    secret_dump = json.dumps({"payload": payload, "meta": req["meta"]})
    assert "sk-testsecretkey123456" not in secret_dump


def test_build_chat_request_no_image_and_no_json_mode():
    req = build_chat_request("http://localhost:8080", "m", "plain prompt", json_mode=False)
    assert req["url"] == "http://localhost:8080/chat/completions"
    assert req["payload"]["messages"][-1]["content"] == "plain prompt"
    assert "response_format" not in req["payload"]
    assert req["meta"] == {
        "orig_width": None, "orig_height": None, "sent_width": None, "sent_height": None,
    }
    assert "Authorization" not in req["headers"]


# 6. redact_secrets

def test_redact_secrets_removes_keys_bearer_and_base64():
    key = "my-custom-key-999"
    text = (
        f"auth={key} other=sk-ABCDEFGHIJKLMNOP123456 "
        "hdr=Bearer abcDEF0123456789.jwt_token-xyz "
        "img=data:image/png;base64," + ("A" * 5000) + " end"
    )
    out = redact_secrets(text, key)
    assert key not in out
    assert "sk-ABCDEFGHIJKLMNOP123456" not in out
    assert "abcDEF0123456789" not in out
    assert "AAAA" not in out
    assert "<image_base64_omitted>" in out
    assert "***REDACTED***" in out


# 7. execute_chat with fake transport

def test_execute_chat_success_and_request_body():
    seen = {}

    def transport(url, headers, body, timeout):
        seen.update(url=url, headers=headers, body=body, timeout=timeout)
        return 200, json.dumps({"choices": [{"message": {"content": "{\"actions\": []}"}}]}).encode("utf-8")

    req = build_chat_request("http://127.0.0.1:11434/v1", "m", "hello")
    out = execute_chat(req, policy=VLMPolicy(timeout_s=7.5), transport=transport)
    assert out == '{"actions": []}'
    assert seen["url"] == req["url"]
    assert json.loads(seen["body"].decode("utf-8")) == req["payload"]
    assert seen["timeout"] == 7.5


def test_execute_chat_http_500_redacts_api_key():
    key = "sk-live-verysecretkey-abcdef123456"

    def transport(url, headers, body, timeout):
        return 500, f"upstream error token={key} body={'x'*3000}".encode("utf-8")

    req = build_chat_request("http://127.0.0.1:11434/v1", "m", "hi")
    with pytest.raises(VLMTransportError) as ei:
        execute_chat(req, api_key=key, transport=transport)
    msg = str(ei.value)
    assert key not in msg
    assert "500" in msg
    assert len(msg) < 600


def test_execute_chat_transport_exception_redacted():
    key = "sk-secret-transport-123456789"

    def transport(url, headers, body, timeout):
        raise RuntimeError(f"connection refused with key {key}")

    req = build_chat_request("http://127.0.0.1:11434/v1", "m", "hi")
    with pytest.raises(VLMTransportError) as ei:
        execute_chat(req, api_key=key, transport=transport)
    assert key not in str(ei.value)


@pytest.mark.parametrize("bad_body", [
    b"not json",
    b'{"choices": []}',
    b'{"choices": [{"message": {"content": 123}}]}',
    b'{}',
])
def test_execute_chat_bad_structure_raises_parse_error(bad_body):
    def transport(url, headers, body, timeout):
        return 200, bad_body

    req = build_chat_request("http://127.0.0.1:11434/v1", "m", "hi")
    with pytest.raises(VLMParseError) as ei:
        execute_chat(req, transport=transport)
    assert len(str(ei.value)) <= 200


# 8. extract_json_payload

def test_extract_json_fenced_and_prose_and_escapes():
    payload = {"actions": [{"type": "type_text", "text": "a ] b } c \" d ```json [ inner"}]}
    text = "Sure! Here is the result:\n```json\n" + json.dumps(payload) + "\n```\nDone."
    assert extract_json_payload(text) == payload


def test_extract_json_with_chinese_and_surrounding_noise():
    raw = '模型回复：{\"note\": \"包含 ] } 和中文\\\"引号\", \"actions\": []} 完毕'
    obj = extract_json_payload(raw)
    assert obj["actions"] == []
    assert obj["note"] == '包含 ] } 和中文"引号'


def test_extract_json_array_with_trailing_bracket_in_string():
    raw = 'prefix [{"type": "key", "key": "]"}] suffix ]}}'
    assert extract_json_payload(raw) == [{"type": "key", "key": "]"}]


@pytest.mark.parametrize("bad", [
    "just plain words with no json",
    '{"actions": [{"type": "click", "x": 1}',
    "",
])
def test_extract_json_invalid_raises_vlm_parse_error(bad):
    with pytest.raises(VLMParseError) as ei:
        extract_json_payload(bad)
    assert len(str(ei.value)) < 300


# 9. parse_and_plan_vlm_actions

def test_parse_plan_image_space_scales_click_to_orig():
    text = '{"actions": [{"type": "click", "x": 40, "y": 20}]}'
    out = parse_and_plan_vlm_actions(
        text, orig_width=2000, orig_height=1000, sent_width=400, sent_height=200
    )
    assert out["rejected"] == []
    assert len(out["actions"]) == 1 and len(out["plans"]) == 1
    assert out["actions"][0]["x"] == pytest.approx(200)
    assert out["actions"][0]["y"] == pytest.approx(100)
    moves = [e for e in out["plans"][0]["events"] if e.kind == "mouse_move_abs"]
    assert moves[0].get("x") == 200 and moves[0].get("y") == 100


def test_parse_plan_norm1000_space():
    text = '[{"type": "click", "x": 500, "y": 250}]'
    out = parse_and_plan_vlm_actions(text, orig_width=1920, orig_height=1080, coord_space="norm1000")
    assert out["actions"][0]["x"] == pytest.approx(960)
    assert out["actions"][0]["y"] == pytest.approx(270)


def test_parse_plan_drag_move_rel_and_scroll_partial_xy():
    raw = [
        {"type": "drag", "x1": 10, "y1": 20, "x2": 30, "y2": 40},
        {"type": "move_rel", "dx": 4, "dy": -2},
        {"type": "scroll", "delta": 120, "x": 5},
        {"type": "scroll", "delta": -60, "x": 8, "y": 9},
    ]
    out = parse_and_plan_vlm_actions(
        json.dumps(raw), orig_width=2000, orig_height=1000, sent_width=400, sent_height=200
    )
    assert len(out["actions"]) == 4
    d = out["actions"][0]
    assert (d["x1"], d["y1"], d["x2"], d["y2"]) == (50.0, 100.0, 150.0, 200.0)
    mr = out["actions"][1]
    assert (mr["dx"], mr["dy"]) == (20.0, -10.0)
    s1 = out["actions"][2]
    assert "x" not in s1 and "y" not in s1
    s2 = out["actions"][3]
    assert (s2["x"], s2["y"]) == (40.0, 45.0)
    # 原 dict 未被修改
    assert raw[2]["x"] == 5


def test_parse_plan_rejects_bad_types_strings_bool_keys_and_truncates():
    raw = [
        {"type": "click", "x": 10, "y": 10},
        {"type": "shell", "cmd": "rm -rf /"},
        {"type": "exec", "code": "print(1)"},
        {"type": "delete_files", "path": "/"},
        {"type": "click", "x": "abc", "y": 10},
        {"type": "click", "x": True, "y": 10},
        {"type": "key", "key": ""},
        {"type": "click", "x": 20, "y": 20},
        {"type": "move_abs", "x": 30, "y": 30},
    ]
    src_copy = json.loads(json.dumps(raw))
    out = parse_and_plan_vlm_actions(
        json.dumps({"actions": raw}), orig_width=100, orig_height=100, max_actions=8
    )
    assert raw == src_copy  # 未修改入参 dict
    assert len(out["actions"]) == 2
    assert len(out["plans"]) == 2
    assert all(p["validation"]["ok"] is True for p in out["plans"])
    assert "truncated_to_max_actions" in out["warnings"]
    reasons = [r["reason"] for r in out["rejected"]]
    assert reasons.count("unknown_type") == 3
    assert len(out["rejected"]) == 6


def test_parse_plan_rejected_reasons_and_bounds():
    raw = [
        {"type": "shell", "cmd": "x"},
        {"type": "click", "x": "abc", "y": 10},
        {"type": "key", "key": ""},
        {"type": "click", "x": 50, "y": 50},
    ]
    out = parse_and_plan_vlm_actions(json.dumps(raw), orig_width=100, orig_height=100, max_actions=3)
    assert len(out["actions"]) == 0
    assert len(out["rejected"]) == 3
    assert out["rejected"][0]["reason"] == "unknown_type"
    assert all(len(r["reason"]) <= 120 for r in out["rejected"])


def test_parse_plan_dry_run_recorder_no_real_input():
    text = json.dumps({
        "actions": [
            {"type": "click", "x": 10, "y": 20, "button": "left", "clicks": 2},
            {"type": "key", "key": "A"},
            {"type": "chord", "keys": ["ctrl", "c"]},
            {"type": "type_text", "text": "hello 世界"},
            {"type": "key_hold", "key": "shift", "duration_ms": 200},
        ]
    })
    out = parse_and_plan_vlm_actions(text, orig_width=800, orig_height=600)
    assert len(out["actions"]) == 5
    rec = DryRunInputRecorder()
    for action, plan in zip(out["actions"], out["plans"]):
        r = rec.run(action)
        assert r["real_input_sent"] is False and r["ok"] is True
    assert rec.real_input_sent is False
    assert len(rec.history) > 0


def test_parse_plan_single_dict_and_invalid_space_or_dims():
    out = parse_and_plan_vlm_actions('{"type": "key", "key": "esc"}', orig_width=100, orig_height=100)
    assert len(out["actions"]) == 1
    with pytest.raises(ValueError):
        parse_and_plan_vlm_actions("[]", orig_width=100, orig_height=100, coord_space="pixels")
    with pytest.raises(ValueError):
        parse_and_plan_vlm_actions("[]", orig_width=0, orig_height=100)
    with pytest.raises(ValueError):
        parse_and_plan_vlm_actions("[]", orig_width=100, orig_height=float("nan"))
    with pytest.raises(VLMParseError):
        parse_and_plan_vlm_actions('{"foo": 1}', orig_width=100, orig_height=100)


# 10. plan_from_vlm_response end-to-end

def test_plan_from_vlm_response_end_to_end_with_real_meta():
    img = np.full((1000, 2000, 3), 128, dtype=np.uint8)
    req = build_chat_request("http://localhost:1234/v1", "m", "act", img, policy=VLMPolicy(max_image_side=400))
    model_text = '```json\n{"actions": [{"type": "click", "x": 100, "y": 50}, {"type": "scroll", "delta": 3}]}\n```'
    out = plan_from_vlm_response(model_text, req["meta"])
    assert len(out["actions"]) == 2
    # sent 400x200 -> orig 2000x1000：x 放大 5 倍，y 放大 5 倍
    assert out["actions"][0]["x"] == pytest.approx(500)
    assert out["actions"][0]["y"] == pytest.approx(250)
    assert out["plans"][0]["validation"]["ok"] is True


def test_plan_from_vlm_response_text_only_meta_raises_value_error():
    req = build_chat_request("http://127.0.0.1:11434/v1", "m", "no image")
    with pytest.raises(ValueError, match="meta lacks image dimensions"):
        plan_from_vlm_response('[{"type": "click", "x": 1, "y": 2}]', req["meta"])
