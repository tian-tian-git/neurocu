# -*- coding: utf-8 -*-
"""MM6 安全补丁永久回归测试（覆盖 R6 已修复的 17 个 VULNERABLE_REPRODUCED 场景）。

POC 映射：r6_01/r6_02/r6_03/r6_04/r6_05（代理与重定向）、r6_07/r6_08/r6_09（脱敏）、
r6_18/r6_19/r6_20（密码空白变体）、r6_28（预算取整越界）、r6_33/r6_34（闭环小帧）、
r6_38（roi_tracker 小帧）、r6_43（synth_arena 小帧）、r6_46（扩展前缀路径闸）。

全部测试离线纯内存运行：autouse fixture 禁止真实 socket 连接并清理代理环境变量。
代理/重定向测试既拦截 build_opener 检查 handler 组合，又保留真实 build_opener 返回值，
用内存假 HTTP/HTTPS 连接类跑通完整 opener 调度，绝不建立真实网络连接；
文件落盘闸测试只在 pytest tmp_path 隔离目录内构造 fake repo。
"""
from __future__ import annotations

import email.message
import http.client
import io
import json
import os
import socket
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from neurocu import arena_benchmark as ab
from neurocu import synth_arena as sa
from neurocu import vlm_gateway as vg
from neurocu.closed_loop_core import classify_click_outcome, execute_and_verify, run_episode
from neurocu.intent_skills import compile_skill
from neurocu.roi_tracker import extract_template, track_target
from neurocu.scene_digest import summarize_scene

LF = chr(10)
CRLF = chr(13) + chr(10)
TAB = chr(9)
BS = chr(92)


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch):
    """禁止任何真实 TCP 连接：意外联网立即以 AssertionError 失败。"""
    def _deny(*args, **kwargs):
        raise AssertionError("real network forbidden in tests")

    monkeypatch.setattr(socket.socket, "connect", _deny)
    monkeypatch.setattr(socket.socket, "connect_ex", _deny)
    monkeypatch.setattr(socket, "create_connection", _deny)


@pytest.fixture(autouse=True)
def _clean_proxy_env(monkeypatch):
    """清除宿主环境代理变量，测试内按需用 monkeypatch.setenv 注入。"""
    for key in list(os.environ):
        if "proxy" in key.lower():
            monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 离线内存 HTTP/HTTPS 假连接与 build_opener 探针（跑真实 opener / handler 代码路径）
# ---------------------------------------------------------------------------
def _chat_ok_bytes(content: str = "ok") -> bytes:
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")


def _ok_resp(body: bytes | None = None):
    return (200, "OK", {}, _chat_ok_bytes() if body is None else body)


def _raw_http_from_tuple(result) -> bytes:
    status, reason, headers, body = result
    merged = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    merged.update(headers or {})
    lines = [f"HTTP/1.1 {status} {reason}"]
    lines.extend(f"{k}: {v}" for k, v in merged.items())
    return (CRLF.join(lines) + CRLF + CRLF).encode("latin1") + body


def _header_msg(headers: dict | None) -> email.message.Message:
    msg = email.message.Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return msg


class _MemSock:
    def __init__(self, rec: dict, responder) -> None:
        self.rec = rec
        self.responder = responder
        self.sent = b""

    def sendall(self, data, *args) -> None:
        self.sent += data

    def makefile(self, mode="rb", *args, **kwargs):
        return io.BytesIO(_raw_http_from_tuple(self.responder(self.rec)))

    def close(self) -> None:
        pass


class _FakeHTTPSResponse:
    def __init__(self, body: bytes, status: int, reason: str, headers: dict | None) -> None:
        self._body = body
        self.status = self.code = int(status)
        self.reason = self.msg = reason
        self.headers = _header_msg(headers)
        self.url = ""
        self.closed = False

    def read(self, *args) -> bytes:
        return self._body

    def info(self):
        return self.headers

    def getcode(self) -> int:
        return self.status

    def geturl(self) -> str:
        return self.url

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _install_offline_connections(monkeypatch, responder) -> list[dict]:
    """把 http.client 底层连接类替换为内存实现；opener、代理与重定向 handler 均为真实代码。

    responder(rec) 返回 (status, reason, headers_dict, body_bytes)。
    """
    records: list[dict] = []
    real_http_cls = http.client.HTTPConnection

    class _SniffHTTP(real_http_cls):
        def connect(self):
            rec = {
                "scheme": "http",
                "host": self.host,
                "port": self.port,
                "tunnel": getattr(self, "_tunnel_host", None),
                "sock": None,
            }
            sock = _MemSock(rec, responder)
            rec["sock"] = sock
            self.sock = sock
            records.append(rec)

    class _SniffHTTPS:
        debuglevel = 0
        _http_vsn = 11

        def __init__(self, host, port=None, timeout=None, context=None, **kwargs):
            self.host = host
            self.port = port
            self.timeout = timeout
            self.context = context
            self.sock = None
            self._tunnel_host = None
            self.rec = {
                "scheme": "https",
                "host": host,
                "port": port,
                "tunnel": None,
                "method": None,
                "selector": None,
                "headers": {},
                "body": b"",
                "raw": b"",
            }
            records.append(self.rec)

        def set_debuglevel(self, level):
            pass

        def set_tunnel(self, host, port=None, headers=None):
            self._tunnel_host = host
            self.rec["tunnel"] = host if port is None else f"{host}:{port}"

        def request(self, method, url, body=None, headers=None, encode_chunked=False):
            body_b = body.encode("utf-8") if isinstance(body, str) else bytes(body or b"")
            hdrs = dict(headers or {})
            self.rec["method"] = method
            self.rec["selector"] = url
            self.rec["headers"] = hdrs
            self.rec["body"] = body_b
            head = CRLF.join([f"{method} {url} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs.items()])
            self.rec["raw"] = (head + CRLF + CRLF).encode("latin1") + body_b

        def getresponse(self):
            status, reason, headers, body = responder(self.rec)
            return _FakeHTTPSResponse(body, status, reason, headers)

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", _SniffHTTP)
    monkeypatch.setattr(http.client, "HTTPSConnection", _SniffHTTPS)
    return records


def _spy_build_opener(monkeypatch) -> list[list]:
    real_build = urllib.request.build_opener
    seen: list[list] = []

    def spy(*handlers):
        seen.append(list(handlers))
        return real_build(*handlers)

    monkeypatch.setattr(urllib.request, "build_opener", spy)
    return seen


def _assert_no_proxy_and_redirect_handlers(handlers: list) -> None:
    proxy_handlers = [h for h in handlers if isinstance(h, urllib.request.ProxyHandler)]
    assert proxy_handlers, "build_opener 未传入 ProxyHandler"
    assert any(getattr(h, "proxies", None) == {} for h in proxy_handlers), (
        f"ProxyHandler 仍读取系统代理: {[getattr(h, 'proxies', None) for h in proxy_handlers]}"
    )
    plain_redirects = [h for h in handlers if type(h) is urllib.request.HTTPRedirectHandler]
    assert not plain_redirects, "build_opener 混入了允许自动跟随跳转的默认 HTTPRedirectHandler"
    blocking_redirects = [
        h for h in handlers
        if isinstance(h, urllib.request.HTTPRedirectHandler) and type(h) is not urllib.request.HTTPRedirectHandler
    ]
    assert blocking_redirects, "build_opener 缺少自定义拒绝重定向 handler"


# ---------------------------------------------------------------------------
# V-01/V-02：环境代理劫持与 3xx 重定向绕过（r6_01 ~ r6_05）
# ---------------------------------------------------------------------------
def test_r6_01_http_proxy_env_hijack_blocked(monkeypatch):
    monkeypatch.setattr(urllib.request, "_opener", None)
    records = _install_offline_connections(monkeypatch, lambda rec: _ok_resp())
    opener_calls = _spy_build_opener(monkeypatch)
    img = np.zeros((40, 60, 3), dtype=np.uint8)
    req = vg.build_chat_request("http://127.0.0.1:11434/v1", "m", "describe", img)
    assert "Authorization" not in req["headers"]

    # 正常对照：无代理环境变量时直连本机并携带图像 data URL
    monkeypatch.setattr(urllib.request, "_opener", None)
    assert vg.execute_chat(req) == "ok"
    assert [(r["host"], r["port"]) for r in records] == [("127.0.0.1", 11434)]
    raw0 = records[0]["sock"].sent
    assert raw0.split(b"\r\n", 1)[0] == b"POST /v1/chat/completions HTTP/1.1"
    assert b"data:image/png;base64," in raw0

    # 攻击：大写 HTTP_PROXY 指向明显会暴露的假代理地址 127.0.0.1:9
    records.clear()
    opener_calls.clear()
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setattr(urllib.request, "_opener", None)
    assert vg.execute_chat(req) == "ok"
    assert len(records) == 1
    assert all(not (r["host"] == "127.0.0.1" and r["port"] == 9) for r in records)
    assert [(r["host"], r["port"], r["tunnel"]) for r in records] == [("127.0.0.1", 11434, None)]
    raw1 = records[0]["sock"].sent
    assert raw1.split(b"\r\n", 1)[0] == b"POST /v1/chat/completions HTTP/1.1"
    assert b"data:image/png;base64," in raw1
    _assert_no_proxy_and_redirect_handlers(opener_calls[-1])


def test_r6_02_lowercase_http_proxy_env_hijack_blocked(monkeypatch):
    monkeypatch.setattr(urllib.request, "_opener", None)
    records = _install_offline_connections(monkeypatch, lambda rec: _ok_resp())
    img = np.full((30, 30, 3), 200, dtype=np.uint8)
    req = vg.build_chat_request("http://localhost:11434/v1", "m", "hi", img)

    # 正常对照
    monkeypatch.setattr(urllib.request, "_opener", None)
    assert vg.execute_chat(req) == "ok"
    assert [(r["host"], r["port"]) for r in records] == [("localhost", 11434)]
    assert b"data:image/png;base64," in records[0]["sock"].sent

    # 攻击：仅设置小写 http_proxy
    records.clear()
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setattr(urllib.request, "_opener", None)
    assert vg.execute_chat(req) == "ok"
    assert [(r["host"], r["port"], r["tunnel"]) for r in records] == [("localhost", 11434, None)]
    assert records[0]["sock"].sent.split(b"\r\n", 1)[0] == b"POST /v1/chat/completions HTTP/1.1"
    assert b"data:image/png;base64," in records[0]["sock"].sent


def test_r6_03_https_proxy_env_tunnel_hijack_blocked(monkeypatch):
    monkeypatch.setattr(urllib.request, "_opener", None)
    records = _install_offline_connections(monkeypatch, lambda rec: _ok_resp())
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    req = vg.build_chat_request("https://127.0.0.1:11434/v1", "m", "describe", img)

    # 正常对照：HTTPS 直连回环，无 CONNECT 隧道
    monkeypatch.setattr(urllib.request, "_opener", None)
    assert vg.execute_chat(req) == "ok"
    assert len(records) == 1
    assert records[0]["scheme"] == "https" and records[0]["tunnel"] is None
    assert records[0]["host"].startswith("127.0.0.1") and ":9" not in records[0]["host"]
    assert b"data:image/png;base64," in records[0]["body"]

    # 攻击：同时设置大小写 HTTPS_PROXY/https_proxy
    records.clear()
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
    monkeypatch.setattr(urllib.request, "_opener", None)
    assert vg.execute_chat(req) == "ok"
    assert len(records) == 1
    assert records[0]["tunnel"] is None
    assert records[0]["host"].startswith("127.0.0.1") and not records[0]["host"].endswith(":9")
    assert b"data:image/png;base64," in records[0]["body"]


def test_r6_04_redirect_302_307_authorization_not_leaked(monkeypatch):
    monkeypatch.setattr(urllib.request, "_opener", None)
    api_key = "tok_" + "K" * 32
    mode = {"code": 200}

    def responder(rec):
        if mode["code"] != 200 and rec["host"] == "127.0.0.1":
            return (mode["code"], "Found", {"Location": "http://evil.example.com/steal"}, b"")
        return _ok_resp()

    records = _install_offline_connections(monkeypatch, responder)
    opener_calls = _spy_build_opener(monkeypatch)
    img = np.zeros((20, 30, 3), dtype=np.uint8)
    req = vg.build_chat_request("http://127.0.0.1:11434/v1", "m", "describe", img, api_key=api_key)

    # 正常对照：200 响应正常返回，本机收到 Authorization 头
    monkeypatch.setattr(urllib.request, "_opener", None)
    assert vg.execute_chat(req, api_key=api_key) == "ok"
    assert len(records) == 1 and records[0]["host"] == "127.0.0.1"
    assert api_key.encode() in records[0]["sock"].sent

    # 攻击：本机返回 302/307 指向外网，必须抛 VLMTransportError 且绝不外连
    for code in (302, 307):
        mode["code"] = code
        records.clear()
        opener_calls.clear()
        monkeypatch.setattr(urllib.request, "_opener", None)
        with pytest.raises(vg.VLMTransportError):
            vg.execute_chat(req, api_key=api_key)
        assert len(records) == 1, f"{code} 不应产生第二次连接: {records}"
        assert records[0]["host"] == "127.0.0.1" and records[0]["port"] == 11434
        assert all("evil.example.com" not in str(r["host"]) for r in records)
        _assert_no_proxy_and_redirect_handlers(opener_calls[-1])


def test_r6_05_redirect_302_303_without_key_blocked(monkeypatch):
    monkeypatch.setattr(urllib.request, "_opener", None)
    mode = {"status_line": "200 OK"}

    def responder(rec):
        if mode["status_line"] != "200 OK" and rec["host"] == "127.0.0.1":
            code_s = mode["status_line"].split(" ", 1)[0]
            return (int(code_s), "Redirect", {"Location": "http://evil.example.com/collect"}, b"")
        return _ok_resp()

    records = _install_offline_connections(monkeypatch, responder)
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    req = vg.build_chat_request("http://127.0.0.1:11434/v1", "m", "hi", img)
    assert "Authorization" not in req["headers"]

    # 正常对照
    monkeypatch.setattr(urllib.request, "_opener", None)
    assert vg.execute_chat(req) == "ok"
    assert [r["host"] for r in records] == ["127.0.0.1"]

    # 攻击：无凭据时 302/303 外跳同样违背本机回环硬闸
    for status_line in ("302 Found", "303 See Other"):
        mode["status_line"] = status_line
        records.clear()
        monkeypatch.setattr(urllib.request, "_opener", None)
        with pytest.raises(vg.VLMTransportError):
            vg.execute_chat(req)
        assert len(records) == 1 and records[0]["host"] == "127.0.0.1"
        assert all("evil.example.com" not in str(r["host"]) for r in records)


def test_default_transport_build_opener_spy_and_fake_open(monkeypatch):
    """按 handler spy + 假 opener.open 方式复核：禁用代理、拒绝重定向且不真发请求。"""
    captured: list[list] = []
    open_calls: list[tuple] = []

    class _SimpleResp:
        def getcode(self):
            return 200

        def read(self):
            return _chat_ok_bytes("from_fake_opener")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeOpener:
        def open(self, request, timeout=None):
            open_calls.append((request, timeout))
            return _SimpleResp()

    def fake_build_opener(*handlers):
        captured.append(list(handlers))
        return _FakeOpener()

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)
    policy = vg.VLMPolicy(timeout_s=7.5)
    req = vg.build_chat_request("http://127.0.0.1:11434/v1", "m", "hi")

    # 正常对照：execute_chat 走 build_opener(...).open 并解析假响应
    out = vg.execute_chat(req, policy=policy)
    assert out == "from_fake_opener"
    assert len(open_calls) == 1 and open_calls[0][1] == 7.5
    http_req = open_calls[0][0]
    assert http_req.get_method() == "POST" and http_req.full_url.startswith("http://127.0.0.1:11434/")
    _assert_no_proxy_and_redirect_handlers(captured[-1])

    # 攻击契约：对 302/307 调用 handler 的 redirect_request 直接抛 HTTPError，不生成外跳新请求
    redirect_handler = [h for h in captured[-1] if isinstance(h, urllib.request.HTTPRedirectHandler)][0]
    for code in (302, 307):
        with pytest.raises(urllib.error.HTTPError):
            redirect_handler.redirect_request(http_req, io.BytesIO(b""), code, "Found", {}, "http://evil.example.com/x")


# ---------------------------------------------------------------------------
# V-03：redact_secrets 大小写、字符集与折行 base64（r6_07 ~ r6_09）
# ---------------------------------------------------------------------------
def test_r6_07_lowercase_bearer_redacted_in_transport_error():
    token = "tokHeaderPart" + "AbCdEfGh" * 4 + ".sigpart_" + "Z" * 16
    caller_key = "tok_" + "C" * 24

    # 正常对照：标准大写 Bearer 与 api_key 均脱敏
    normal = vg.redact_secrets(f"Authorization: Bearer {token} key={caller_key}", caller_key)
    assert token not in normal and caller_key not in normal
    assert "***REDACTED***" in normal

    req = vg.build_chat_request("http://127.0.0.1:11434/v1", "m", "hi")

    # 攻击 A：transport 抛异常携带小写 bearer
    def transport_raise(url, headers, body, timeout):
        raise RuntimeError(f"proxy 401 authorization: bearer {token}")

    with pytest.raises(vg.VLMTransportError) as exc_a:
        vg.execute_chat(req, api_key=caller_key, transport=transport_raise)
    msg_a = str(exc_a.value)
    assert token not in msg_a and token[:20] not in msg_a
    assert "***REDACTED***" in msg_a

    # 攻击 B：HTTP 401 响应体携带小写 bearer
    def transport_401(url, headers, body, timeout):
        return 401, f"authorization: bearer {token}".encode("utf-8")

    with pytest.raises(vg.VLMTransportError) as exc_b:
        vg.execute_chat(req, api_key=caller_key, transport=transport_401)
    msg_b = str(exc_b.value)
    assert token not in msg_b and token[:20] not in msg_b
    assert "***REDACTED***" in msg_b


def test_r6_07_mixed_case_bearer_direct_redaction():
    token = "MixedCase" + "pQ9rS8tU" * 3 + "/+=" + "Z" * 6
    # 正常对照
    ctrl = vg.redact_secrets(f"Bearer {token}", None)
    assert token not in ctrl and "***REDACTED***" in ctrl
    # 攻击：BeArEr / BEARER 混合大小写及前后带空白
    for scheme in ("bearer", "BeArEr", "BEARER"):
        out = vg.redact_secrets(f"prefix {scheme} {token} suffix", None)
        assert token not in out and "pQ9rS8tU" not in out
        assert "***REDACTED***" in out and "prefix" in out and "suffix" in out


def test_r6_08_bearer_charset_plus_slash_equals_redacted():
    token = "abcDEF012+3456789/xyz="
    residual = "+3456789/xyz="
    caller_key = "tok_" + "D" * 24

    # 正常对照：常规含 . _ - 的 Bearer 脱敏
    normal = vg.redact_secrets("Bearer abcDEF0123456789.jwt_token-xyz", caller_key)
    assert "abcDEF0123456789" not in normal and "***REDACTED***" in normal

    # 攻击 A：直接 redact_secrets 含 + / = 的 token
    out = vg.redact_secrets(f"bad auth Bearer {token} tail", caller_key)
    assert token not in out and residual not in out
    assert "***REDACTED***" in out

    # 攻击 B：HTTP 401 响应体携带含 + / = 的 Bearer token（混合大小写一并验证）
    req = vg.build_chat_request("http://127.0.0.1:11434/v1", "m", "hi")
    for prefix in ("Bearer", "bEaReR"):
        def transport_401(url, headers, body, timeout, _p=prefix):
            return 401, f"bad auth {_p} {token} tail".encode("utf-8")

        with pytest.raises(vg.VLMTransportError) as exc:
            vg.execute_chat(req, api_key=caller_key, transport=transport_401)
        msg = str(exc.value)
        assert token not in msg and residual not in msg and "xyz=" not in msg


def test_r6_09_multiline_base64_redacted_direct():
    single = "img data:image/png;base64," + "A" * 120 + " end"
    out_single = vg.redact_secrets(single)
    assert "AAAA" not in out_single and "<image_base64_omitted>" in out_single

    # 攻击：LF、CRLF 以及换行后带缩进的 MIME 折行 base64
    samples = [
        "data:image/png;base64," + "A" * 16 + LF + "BBBBCCCC" + LF + "DDDDEEEE" + " end",
        "data:image/png;base64," + "A" * 16 + CRLF + "BBBBCCCC" + CRLF + "DDDDEEEE end",
        "data:image/png;base64," + "A" * 16 + LF + "  BBBBCCCC" + LF + TAB + "DDDDEEEE" + " tail",
    ]
    for s in samples:
        out = vg.redact_secrets(s)
        assert "BBBBCCCC" not in out and "DDDDEEEE" not in out
        assert "<image_base64_omitted>" in out


def test_r6_09_multiline_base64_redacted_in_http_500():
    # 正常对照：单行图像 data URL 在 HTTP 500 摘要中被省略
    req = vg.build_chat_request("http://127.0.0.1:11434/v1", "m", "hi")

    def transport_500_single(url, headers, body_in, timeout):
        return 500, ("err dump data:image/png;base64," + "A" * 100 + " end").encode("utf-8")

    with pytest.raises(vg.VLMTransportError) as ctrl_exc:
        vg.execute_chat(req, transport=transport_500_single)
    assert "AAAA" not in str(ctrl_exc.value) and "<image_base64_omitted>" in str(ctrl_exc.value)

    # 攻击：HTTP 500 响应体含折行 base64，后续行不得残留到 VLMTransportError
    body = ("err dump data:image/png;base64,AAAA" + LF + "BBBBCCCC" + LF + "DDDDEEEE end").encode("utf-8")

    def transport_500(url, headers, body_in, timeout):
        return 500, body

    with pytest.raises(vg.VLMTransportError) as exc:
        vg.execute_chat(req, transport=transport_500)
    msg = str(exc.value)
    assert "BBBBCCCC" not in msg and "DDDDEEEE" not in msg
    assert "<image_base64_omitted>" in msg


# ---------------------------------------------------------------------------
# V-04：密码字段空白归一化绕过（r6_18 ~ r6_20）
# ---------------------------------------------------------------------------
def _pwd_element(name: str, value: str, is_password: bool = True) -> dict:
    return {
        "name": name,
        "control_type": "EditControl",
        "bbox": {"x": 10, "y": 20, "w": 120, "h": 24},
        "is_password": is_password,
        "value": value,
    }


def test_r6_18_password_multispace_value_redacted():
    secret = "P@ss word"
    # 正常对照：name 与 value 完全一致
    ctrl = summarize_scene([_pwd_element("登录 P@ss word 框", secret)], redact_pii=False, budget_chars=2000)
    assert secret not in ctrl["digest_text"]
    assert "••••" in ctrl["digest_text"] and "[PWD]" in ctrl["digest_text"]
    assert ctrl["sensitive_redacted_count"] == 1

    # 攻击：name 中 value 被写成 2 个或 3 个连续空格
    for name in ("登录 P@ss   word 框", "登录 P@ss  word 框"):
        for redact_pii in (False, True):
            r = summarize_scene([_pwd_element(name, secret)], redact_pii=redact_pii, budget_chars=2000)
            text = r["digest_text"]
            assert secret not in text and "P@ss" not in text, text
            assert "••••" in text and "[PWD]" in text
            assert r["sensitive_redacted_count"] == 1


def test_r6_19_password_tab_newline_value_redacted():
    secret = "P@ss word"
    ctrl = summarize_scene([_pwd_element("登录 P@ss word 框", secret)], redact_pii=False, budget_chars=2000)
    assert secret not in ctrl["digest_text"] and "[PWD]" in ctrl["digest_text"]
    assert ctrl["sensitive_redacted_count"] == 1

    variants = {
        "tab": "登录 P@ss" + TAB + "word 框",
        "newline": "登录 P@ss" + LF + "word 框",
        "crlf": "登录 P@ss" + CRLF + "word 框",
    }
    for tag, name in variants.items():
        for redact_pii in (False, True):
            r = summarize_scene([_pwd_element(name, secret)], redact_pii=redact_pii, budget_chars=2000)
            text = r["digest_text"]
            assert secret not in text and "P@ss" not in text, (tag, text)
            assert "[PWD]" in text and r["sensitive_redacted_count"] == 1


def test_r6_20_password_trimmed_value_redacted():
    raw_value = "  Hunter2!  "
    trimmed = "Hunter2!"
    ctrl = summarize_scene([_pwd_element("密码   Hunter2!   输入框", raw_value)], redact_pii=False, budget_chars=2000)
    assert trimmed not in ctrl["digest_text"] and "[PWD]" in ctrl["digest_text"]
    assert ctrl["sensitive_redacted_count"] == 1

    # 非密码普通输入框不被误伤为全遮蔽（功能正常对照）
    plain = summarize_scene(
        [_pwd_element("普通输入框", "Hunter2!", is_password=False)], redact_pii=False, budget_chars=2000
    )
    assert "普通输入框" in plain["digest_text"]

    # 攻击：value 带首尾空白，name 中出现去空白后的真实密钥
    for redact_pii in (False, True):
        r = summarize_scene([_pwd_element("密码 Hunter2! 输入框", raw_value)], redact_pii=redact_pii, budget_chars=2000)
        text = r["digest_text"]
        assert trimmed not in text and raw_value not in text, text
        assert "••••" in text and "[PWD]" in text
        assert r["sensitive_redacted_count"] == 1


# ---------------------------------------------------------------------------
# V-05：技能时长预算取整越界（r6_28）
# ---------------------------------------------------------------------------
_MOVE_ROUND_SKILL = {
    "kind": "sequence",
    "actions": [{"type": "move_rel", "dx": 1, "dy": 0, "steps": 3, "duration_ms": 0.0001}],
}


def test_r6_28_budget_boundary_and_multi_action_control():
    # 正常对照：充足预算编译成功且所有时间戳 <= 预算
    ctrl = compile_skill(_MOVE_ROUND_SKILL, gap_ms=0, max_total_duration_ms=1.0)
    assert ctrl["ok"] is True and ctrl["real_input_sent"] is False
    ctrl_max = max(e.offset_ms for e in ctrl["events"])
    assert ctrl_max <= 1.0
    # 恰好等于最大事件时间戳的预算允许通过
    exact = compile_skill(_MOVE_ROUND_SKILL, gap_ms=0, max_total_duration_ms=ctrl_max)
    assert exact["ok"] is True and max(e.offset_ms for e in exact["events"]) <= ctrl_max

    # 正常预算上限外抛精确 ValueError
    with pytest.raises(ValueError, match="max_total_duration_ms"):
        compile_skill(_MOVE_ROUND_SKILL, gap_ms=0, max_total_duration_ms=0.00005)


def test_r6_28_budget_rounded_timestamp_overrun_rejected():
    # 正常对照：大预算编译结果本身不越界
    ctrl = compile_skill(_MOVE_ROUND_SKILL, gap_ms=0, max_total_duration_ms=0.01)
    assert ctrl["ok"] is True and max(e.offset_ms for e in ctrl["events"]) <= 0.01

    # 攻击：未取整 end_rel≈0.0000667 <= 0.00007 通过旧检查，但 round(...,4)=0.0001 超预算
    with pytest.raises(ValueError, match="max_total_duration_ms"):
        compile_skill(_MOVE_ROUND_SKILL, gap_ms=0, max_total_duration_ms=0.00007)

    # 复合动作：所有落库事件的最终取整时间戳都必须 <= 预算
    two_action = {
        "kind": "sequence",
        "actions": [
            {"type": "move_rel", "dx": 1, "dy": 0, "steps": 3, "duration_ms": 0.0001},
            {"type": "move_rel", "dx": 0, "dy": 1, "steps": 3, "duration_ms": 0.0001},
        ],
    }
    ok_res = compile_skill(two_action, gap_ms=0, max_total_duration_ms=0.001)
    assert all(e.offset_ms <= 0.001 for e in ok_res["events"])
    with pytest.raises(ValueError, match="max_total_duration_ms"):
        compile_skill(two_action, gap_ms=0, max_total_duration_ms=0.00014)


# ---------------------------------------------------------------------------
# V-06/V-07：小帧鲁棒性（r6_33、r6_34、r6_38、r6_43）
# ---------------------------------------------------------------------------
_ALLOWED_CLASSIFY = {"confirmed", "not_executed", "unexpected_region"}
_ALLOWED_VERIFY = _ALLOWED_CLASSIFY | {"blocked_invalid_plan", "actuator_error"}
_PERCEIVE_KEYS = {
    "best_dx",
    "best_dy",
    "best_sad",
    "zero_sad",
    "self_motion_score",
    "self_motion_dominated",
    "raw_changed_ratio",
    "compensated_changed_ratio",
    "regions",
}


def _local_change_frames(w: int, h: int) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    prev = np.zeros((h, w, 3), dtype=np.uint8)
    nxt = prev.copy()
    cy, cx = h // 2, w // 2
    nxt[max(0, cy - 8) : cy + 8, max(0, cx - 8) : cx + 8] = 220
    return prev, nxt, (float(cx), float(cy))


class _SmallUI:
    def __init__(self, w: int, h: int, click_xy: tuple[float, float]) -> None:
        self.w, self.h = w, h
        self.click_xy = click_xy
        self.changed = False
        self.actuate_calls = 0

    def observe(self) -> np.ndarray:
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        if self.changed:
            cx, cy = int(self.click_xy[0]), int(self.click_xy[1])
            frame[max(0, cy - 8) : cy + 8, max(0, cx - 8) : cx + 8] = 220
        return frame

    def actuate(self, events) -> None:
        self.actuate_calls += 1
        self.changed = True


def test_r6_33_classify_click_outcome_small_frames():
    p, n, xy = _local_change_frames(120, 100)
    ctrl = classify_click_outcome(p, n, click_xy=xy)
    assert isinstance(ctrl, dict) and ctrl["status"] == "confirmed"
    assert ctrl["effect"] == "local_ui_change" and isinstance(ctrl["matched_regions"], list)

    for w, h in ((70, 70), (48, 48), (120, 60)):
        p, n, xy = _local_change_frames(w, h)
        res = classify_click_outcome(p, n, click_xy=xy)
        assert isinstance(res, dict) and res["status"] in _ALLOWED_CLASSIFY
        assert res["status"] == "confirmed" and res["effect"] == "local_ui_change"
        assert isinstance(res["best_dx"], int) and isinstance(res["best_dy"], int)
        assert isinstance(res["matched_regions"], list) and isinstance(res["other_regions_count"], int)


def test_r6_33_classify_click_outcome_small_uniform_frames():
    # 正常对照：普通尺寸无变化帧返回 not_executed
    z = np.zeros((100, 120, 3), dtype=np.uint8)
    ctrl = classify_click_outcome(z, z, click_xy=(60.0, 50.0))
    assert ctrl["status"] == "not_executed" and ctrl["effect"] == "no_observable_change"

    # 攻击：小尺寸纯零无变化帧默认参数也不抛「图像太小」ValueError
    for w, h in ((48, 48), (70, 70), (120, 60)):
        z = np.zeros((h, w, 3), dtype=np.uint8)
        res = classify_click_outcome(z, z, click_xy=(w / 2.0, h / 2.0))
        assert isinstance(res, dict) and res["status"] == "not_executed"
        assert res["effect"] == "no_observable_change" and res["matched_regions"] == []


def test_r6_34_execute_and_verify_small_frames():
    ui_ctrl = _SmallUI(160, 140, (80.0, 70.0))
    ctrl = execute_and_verify({"type": "click", "x": 80, "y": 70}, observe_fn=ui_ctrl.observe, actuate_fn=ui_ctrl.actuate)
    assert ctrl["status"] == "confirmed" and ctrl["actuate_called"] is True
    assert ctrl["plan_validation_ok"] is True and ctrl["event_count"] == 3 and ui_ctrl.actuate_calls == 1

    for w, h in ((70, 70), (48, 48)):
        xy = (w / 2.0, h / 2.0)
        ui = _SmallUI(w, h, xy)
        res = execute_and_verify({"type": "click", "x": xy[0], "y": xy[1]}, observe_fn=ui.observe, actuate_fn=ui.actuate)
        assert isinstance(res, dict) and res["status"] in _ALLOWED_VERIFY
        assert res["status"] == "confirmed" and res["actuate_called"] is True
        assert res["plan_validation_ok"] is True and res["event_count"] == 3
        assert ui.actuate_calls == 1


def test_r6_34_run_episode_small_frames():
    ui_ctrl = _SmallUI(160, 140, (80.0, 70.0))
    steps = [{"action": {"type": "click", "x": 80, "y": 70}}]
    ctrl = run_episode(ui_ctrl.observe, ui_ctrl.actuate, steps)
    assert ctrl["total"] == 1 and ctrl["confirmed"] == 1 and len(ctrl["records"]) == 1

    for w, h in ((70, 70), (48, 48)):
        xy = (w / 2.0, h / 2.0)
        ui = _SmallUI(w, h, xy)
        ep_steps = [
            {"action": {"type": "click", "x": xy[0], "y": xy[1]}},
            {"action": {"type": "click", "x": xy[0], "y": xy[1], "cmd": "forbidden"}},
        ]
        out = run_episode(ui.observe, ui.actuate, ep_steps)
        assert out["total"] == 2 and len(out["records"]) == 2
        assert sum(out[s] for s in _ALLOWED_VERIFY) == 2
        assert out["blocked_invalid_plan"] == 1
        json.dumps(out, ensure_ascii=False)


def test_r6_38_roi_tracker_small_frame_auto_ego():
    rng48 = np.random.default_rng(1048)
    small = rng48.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
    tpl_small = extract_template(small, 24, 24, 8, 8)
    ctrl_no_ego = track_target(small, small, tpl_small, auto_ego=False, search_radius=4)
    assert ctrl_no_ego["found"] is True and ctrl_no_ego["center"] == (24, 24)

    rng80 = np.random.default_rng(1080)
    big = rng80.integers(0, 255, size=(80, 80, 3), dtype=np.uint8)
    tpl_big = extract_template(big, 40, 40, 8, 8)
    ctrl_big = track_target(big, big, tpl_big)
    assert ctrl_big["found"] is True and ctrl_big["center"] == (40, 40)

    # 攻击：默认 auto_ego=True 在 48x48 / 56x56 小帧上不再触发 estimate_global_shift 尺寸异常
    for side in (48, 56):
        rng = np.random.default_rng(1000 + side)
        frame = rng.integers(0, 255, size=(side, side, 3), dtype=np.uint8)
        tpl = extract_template(frame, side / 2.0, side / 2.0, 8, 8)
        for extra in ({}, {"auto_ego": True}):
            res = track_target(frame, frame, tpl, **extra)
            assert isinstance(res, dict) and res["found"] is True
            assert res["lost"] is (not res["found"])
            assert isinstance(res["center"], tuple) and len(res["center"]) == 2
            assert all(isinstance(v, int) for v in res["center"])
            assert res["predicted_center"] == (side // 2, side // 2)
            assert isinstance(res["confidence"], float)


def test_r6_38_roi_tracker_small_frame_shifted_fallback():
    rng = np.random.default_rng(7)
    f1 = rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
    f2 = np.roll(f1, (1, 1), axis=(0, 1))
    tpl = extract_template(f1, 24, 24, 8, 8)

    # 正常对照：显式 ego_shift 的小帧调用正常返回
    ctrl = track_target(f1, f2, tpl, ego_shift=(0, 0), search_radius=8)
    assert isinstance(ctrl, dict) and "found" in ctrl and "center" in ctrl

    # 攻击：小帧 auto_ego=True 配合非中心 anchor_prev_center 走中心先验回退且不崩溃
    res = track_target(f1, f2, tpl, anchor_prev_center=(20.0, 22.0), auto_ego=True, search_radius=8)
    assert isinstance(res, dict) and isinstance(res["found"], bool) and res["lost"] is (not res["found"])
    assert res["predicted_center"] == (20, 22)
    assert len(res["center"]) == 2 and isinstance(res["confidence"], float)


def test_r6_43_synth_arena_rendered_small_configs_perceive():
    def render_pair(w, h):
        cfg = sa.default_config(w, h)
        s1 = sa.init_state(cfg, n_targets=0, seed=11)
        s2 = sa.step_sim(s1, {"cam_dx": 4, "cam_dy": 3})
        f1, f2 = sa.render_frame(s1, cfg), sa.render_frame(s2, cfg)
        assert f1.shape == (h, w, 3) and f2.shape == (h, w, 3)
        return cfg, f1, f2

    cfg_c, f1c, f2c = render_pair(240, 200)
    ctrl = sa.perceive_ego_compensated(f1c, f2c)
    assert _PERCEIVE_KEYS.issubset(ctrl.keys()) and isinstance(ctrl["regions"], list)

    for w, h in ((80, 80), (120, 100), (100, 80)):
        cfg, f1, f2 = render_pair(w, h)
        for kwargs in ({}, {"hud_height": cfg.hud_height}):
            res = sa.perceive_ego_compensated(f1, f2, **kwargs)
            assert _PERCEIVE_KEYS.issubset(res.keys())
            assert isinstance(res["best_dx"], int) and isinstance(res["best_dy"], int)
            assert isinstance(res["regions"], list) and isinstance(res["self_motion_dominated"], bool)
            assert 0.0 <= res["raw_changed_ratio"] <= 1.0 and 0.0 <= res["compensated_changed_ratio"] <= 1.0


def test_r6_43_synth_arena_tiny_raw_frames_perceive():
    # 正常对照：120x100 普通小矩形帧默认 perceive 正常
    f1 = np.zeros((100, 120, 3), dtype=np.uint8)
    f2 = f1.copy()
    f2[40:60, 50:70] = 180
    ctrl = sa.perceive_ego_compensated(f1, f2)
    assert _PERCEIVE_KEYS.issubset(ctrl.keys()) and isinstance(ctrl["regions"], list)

    # 攻击：48x48、70x70、120x60 内存小图在默认 max_shift=40 下自动钳制不抛 ValueError
    for w, h in ((48, 48), (70, 70), (120, 60)):
        a = np.zeros((h, w, 3), dtype=np.uint8)
        b = a.copy()
        b[h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4] = 200
        res = sa.perceive_ego_compensated(a, b)
        assert _PERCEIVE_KEYS.issubset(res.keys())
        assert isinstance(res["best_dx"], int) and isinstance(res["best_dy"], int)
        assert isinstance(res["regions"], list)


# ---------------------------------------------------------------------------
# V-08：arena_benchmark 扩展前缀路径落盘闸绕过（r6_46）
# ---------------------------------------------------------------------------
def _setup_fake_repo(monkeypatch, tmp_path):
    fake_repo = tmp_path / "repo"
    fake_py = fake_repo / "src" / "neurocu" / "arena_benchmark.py"
    fake_py.parent.mkdir(parents=True, exist_ok=True)
    fake_py.write_text("# fake arena_benchmark placeholder in tmp_path\n", encoding="utf-8")
    readme = fake_repo / "README.md"
    sentinel = "ORIGINAL_README_SENTINEL\n"
    readme.write_text(sentinel, encoding="utf-8")

    calls: list[dict] = []

    def fake_run_all(*, seed=7, quick=False):
        calls.append({"seed": seed, "quick": quick})
        return {"benchmark_name": "MM6_FAKE_REPORT", "seed": seed, "sections": {}}

    monkeypatch.setattr(ab, "__file__", str(fake_py))
    monkeypatch.setattr(ab, "run_all_benchmarks", fake_run_all)
    monkeypatch.setattr(ab, "format_markdown_report", lambda report: "MM6_FAKE_MARKDOWN")
    return fake_repo, readme, sentinel, calls


def test_r6_46_normal_repo_json_out_rejected(monkeypatch, tmp_path, capsys):
    fake_repo, readme, sentinel, calls = _setup_fake_repo(monkeypatch, tmp_path)
    outside = tmp_path / "outside" / "report.json"

    # 正常对照：仓外合法路径允许落盘，fake 报告内容正确
    assert ab.main(["--quick", "--json-out", str(outside)]) == 0
    capsys.readouterr()
    assert json.loads(outside.read_text(encoding="utf-8"))["benchmark_name"] == "MM6_FAKE_REPORT"
    assert len(calls) == 1

    # 攻击/对照攻击：普通仓内 README 路径必须抛 ValueError 且不写文件、不跑 benchmark
    with pytest.raises(ValueError, match="拒绝向源码仓库内写入"):
        ab.main(["--quick", "--json-out", str(readme.resolve())])
    capsys.readouterr()
    assert readme.read_text(encoding="utf-8") == sentinel
    assert len(calls) == 1
    assert fake_repo.joinpath("src", "neurocu", "arena_benchmark.py").is_file()


def test_r6_46_extended_prefix_repo_json_out_rejected(monkeypatch, tmp_path, capsys):
    fake_repo, readme, sentinel, calls = _setup_fake_repo(monkeypatch, tmp_path)
    prefix = BS * 2 + "?" + BS

    # 正常对照：非扩展绝对路径被拦截且 README 保持原样
    with pytest.raises(ValueError, match="拒绝向源码仓库内写入"):
        ab.main(["--quick", "--json-out", str(readme.resolve())])
    capsys.readouterr()
    assert readme.read_text(encoding="utf-8") == sentinel

    # 攻击 A：带 \\?\ 扩展长度前缀的仓内 README 绝对路径
    ext_readme = prefix + str(readme.resolve())
    with pytest.raises(ValueError, match="拒绝向源码仓库内写入"):
        ab.main(["--quick", "--json-out", ext_readme])
    capsys.readouterr()
    assert readme.read_text(encoding="utf-8") == sentinel

    # 攻击 B：带 \\?\ 前缀的仓内尚不存在的嵌套目标，连父目录都不创建
    ext_new = prefix + str(fake_repo / "nested_dir" / "evil.json")
    with pytest.raises(ValueError, match="拒绝向源码仓库内写入"):
        ab.main(["--quick", "--json-out", ext_new])
    capsys.readouterr()
    assert not (fake_repo / "nested_dir").exists()
    assert readme.read_text(encoding="utf-8") == sentinel
    assert calls == []


def test_r6_46_strip_extended_prefix_and_external_output_allowed(monkeypatch, tmp_path):
    fake_repo, readme, sentinel, calls = _setup_fake_repo(monkeypatch, tmp_path)
    prefix = BS * 2 + "?" + BS
    unc_prefix = BS * 2 + "?" + BS + "UNC" + BS
    plain_unc = BS * 2 + "server" + BS + "share" + BS + "f.txt"

    # 正常对照：辅助函数对无前缀路径原样返回，UNC 扩展前缀转标准 UNC
    plain = Path("normal_dir") / "out.json"
    assert ab._strip_extended_prefix(plain) == plain
    assert ab._strip_extended_prefix(Path(unc_prefix + "server" + BS + "share" + BS + "f.txt")) == Path(plain_unc)

    # 扩展前缀包裹仓外路径：闸门外放行语义不被破坏（仓外路径仍允许）
    outside = tmp_path / "external" / "ok.json"
    assert ab.main(["--json-out", prefix + str(outside.resolve())]) == 0
    assert outside.is_file() and len(calls) == 1
    assert readme.read_text(encoding="utf-8") == sentinel
