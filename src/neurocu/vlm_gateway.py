"""OpenAI 兼容视觉大模型接口壳：本机回环隐私硬闸、纯内存 PNG、动作解析与计划校验。"""

from __future__ import annotations

import base64
import json
import math
import re
import struct
import urllib.parse
import zlib
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from neurocu.fovea_frame import thumbnail_frame
from neurocu.universal_input_plan import plan_and_validate

__all__ = [
    "PrivacyGateError",
    "VLMParseError",
    "VLMTransportError",
    "VLMPolicy",
    "is_local_endpoint",
    "assert_endpoint_allowed",
    "encode_png_rgb_bytes",
    "build_chat_request",
    "redact_secrets",
    "execute_chat",
    "extract_json_payload",
    "parse_and_plan_vlm_actions",
    "plan_from_vlm_response",
]

_LOCAL_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
_ALLOWED_TYPES = frozenset({
    "click",
    "move_abs",
    "move_rel",
    "drag",
    "scroll",
    "key",
    "key_hold",
    "chord",
    "type_text",
})
_PASSTHROUGH_KEYS = (
    "button",
    "clicks",
    "hold_ms",
    "interval_ms",
    "steps",
    "duration_ms",
    "delta",
    "key",
    "keys",
    "text",
)


class PrivacyGateError(Exception):
    """端点未通过隐私策略硬闸。"""


class VLMParseError(Exception):
    """模型输出无法解析为合法 JSON 或动作计划。"""


class VLMTransportError(Exception):
    """HTTP / transport 层失败（信息已脱敏）。"""


@dataclass(frozen=True)
class VLMPolicy:
    allow_cloud: bool = False
    max_image_side: int = 1280
    timeout_s: float = 30.0
    max_tokens: int = 1024
    temperature: float = 0.0


def _parse_url_checked(base_url: str):
    if not isinstance(base_url, str) or not base_url.strip():
        raise PrivacyGateError("endpoint URL must be a non-empty string")
    try:
        parts = urllib.parse.urlsplit(base_url)
        _ = parts.hostname
        _ = parts.port
    except Exception:
        raise PrivacyGateError("invalid endpoint URL") from None
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise PrivacyGateError("only http and https endpoints are allowed")
    if parts.username or parts.password or "@" in parts.netloc:
        raise PrivacyGateError("endpoint userinfo is not allowed")
    return parts, scheme


def is_local_endpoint(base_url: str) -> bool:
    try:
        parts, scheme = _parse_url_checked(base_url)
        if scheme not in ("http", "https"):
            return False
        host = (parts.hostname or "").lower()
        return host in _LOCAL_HOSTNAMES
    except Exception:
        return False


def assert_endpoint_allowed(base_url: str, policy: VLMPolicy) -> None:
    parts, scheme = _parse_url_checked(base_url)
    host = (parts.hostname or "").lower()
    if host in _LOCAL_HOSTNAMES:
        return
    if not policy.allow_cloud:
        raise PrivacyGateError("non-local endpoint blocked by privacy policy (allow_cloud=False)")
    if scheme != "https":
        raise PrivacyGateError("non-local endpoint requires https (plaintext http blocked)")


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_png_rgb_bytes(arr: np.ndarray) -> bytes:
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) RGB array, got shape {a.shape}")
    h, w = int(a.shape[0]), int(a.shape[1])
    if h <= 0 or w <= 0:
        raise ValueError("image height and width must be positive")
    a = np.ascontiguousarray(a)
    raw = bytearray()
    for row in a:
        raw.append(0)
        raw.extend(row.tobytes())
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw)))
        + _png_chunk(b"IEND", b"")
    )


def _normalize_chat_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    return url


def build_chat_request(
    base_url: str,
    model: str,
    prompt: str,
    image_rgb: np.ndarray | None = None,
    *,
    api_key: str | None = None,
    system_prompt: str | None = None,
    policy: VLMPolicy = VLMPolicy(),
    json_mode: bool = True,
) -> dict:
    assert_endpoint_allowed(base_url, policy)
    url = _normalize_chat_url(base_url)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    meta = {
        "orig_width": None,
        "orig_height": None,
        "sent_width": None,
        "sent_height": None,
    }
    if image_rgb is not None:
        img = np.asarray(image_rgb)
        if img.ndim < 2:
            raise ValueError("image_rgb must be a 2D or 3D array")
        oh, ow = int(img.shape[0]), int(img.shape[1])
        thumb, _ = thumbnail_frame(img, policy.max_image_side)
        if thumb.ndim == 2:
            thumb = np.stack([thumb, thumb, thumb], axis=-1)
        th, tw = int(thumb.shape[0]), int(thumb.shape[1])
        png_bytes = encode_png_rgb_bytes(thumb)
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        content: Any = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
        meta.update({
            "orig_width": ow,
            "orig_height": oh,
            "sent_width": tw,
            "sent_height": th,
        })
    else:
        content = prompt

    messages.append({"role": "user", "content": content})
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": policy.max_tokens,
        "temperature": policy.temperature,
        "stream": False,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    return {"url": url, "headers": headers, "payload": payload, "meta": meta}


def redact_secrets(text: str, api_key: str | None = None) -> str:
    s = text if isinstance(text, str) else str(text)
    if api_key and len(api_key) >= 4:
        s = s.replace(api_key, "***REDACTED***")
    s = re.sub(
        r"(?i)data:image/[^\s,;]+(?:;[^\s,;]+)*;\s*base64,(?:[A-Za-z0-9+/=_-]|(?:\r\n|\r|\n)[ \t]*)+",
        "<image_base64_omitted>",
        s,
    )
    s = re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "***REDACTED***", s)
    s = re.sub(r"(?i)Bearer\s+[A-Za-z0-9._\-+/=~]{8,}", "***REDACTED***", s)
    return s


def execute_chat(
    req: dict,
    *,
    policy: VLMPolicy = VLMPolicy(),
    api_key: str | None = None,
    transport: Callable | None = None,
) -> str:
    url = req.get("url") if isinstance(req, dict) else None
    assert_endpoint_allowed(url, policy)
    headers = req.get("headers") or {}
    body = json.dumps(req["payload"], ensure_ascii=False).encode("utf-8")

    try:
        if transport is None:
            import urllib.error
            import urllib.request

            class _NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):
                    raise urllib.error.HTTPError(
                        req.full_url,
                        code,
                        "redirect blocked by privacy policy",
                        headers,
                        fp,
                    )

            http_req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                _NoRedirect(),
            )
            with opener.open(http_req, timeout=policy.timeout_s) as resp:
                status_code = int(resp.getcode())
                resp_bytes = resp.read()
        else:
            status_code, resp_bytes = transport(url, headers, body, policy.timeout_s)
            status_code = int(status_code)
    except Exception as exc:
        msg = redact_secrets(f"{type(exc).__name__}: {exc}", api_key)[:240]
        raise VLMTransportError(msg) from None

    if not (200 <= status_code < 300):
        if isinstance(resp_bytes, (bytes, bytearray)):
            snippet = resp_bytes.decode("utf-8", errors="replace")
        else:
            snippet = str(resp_bytes)
        snippet = redact_secrets(snippet, api_key)[:200]
        raise VLMTransportError(redact_secrets(f"HTTP {status_code}: {snippet}", api_key)[:300])

    try:
        raw_text = resp_bytes.decode("utf-8") if isinstance(resp_bytes, (bytes, bytearray)) else str(resp_bytes)
        data = json.loads(raw_text)
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise TypeError("content is not a string")
        return content
    except Exception as exc:
        detail = redact_secrets(f"invalid chat response structure ({type(exc).__name__})", api_key)[:200]
        raise VLMParseError(detail) from None


def _scan_balanced_json(s: str, start: int) -> str | None:
    stack: list[str] = []
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in ("[", "{"):
            stack.append(ch)
        elif ch in ("]", "}"):
            if not stack:
                return None
            top = stack.pop()
            if (ch == "]" and top != "[") or (ch == "}" and top != "{"):
                return None
            if not stack:
                return s[start:i + 1]
    return None


def extract_json_payload(text: str) -> Any:
    s = text if isinstance(text, str) else str(text)
    n = len(s)
    pos = 0
    while pos < n:
        m = re.search(r"[\[{]", s[pos:])
        if not m:
            break
        start = pos + m.start()
        cand = _scan_balanced_json(s, start)
        if cand is None:
            break  # 外层括号未闭合或错配，不把截断流里的内部片段当合法动作
        try:
            return json.loads(cand)
        except Exception:
            pos = start + 1
    summary = redact_secrets(s, None)[:160]
    raise VLMParseError("no valid JSON payload found: " + summary)


def _is_positive_finite_number(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(v)) and float(v) > 0


def _require_coord_number(v: Any, name: str) -> float:
    if isinstance(v, bool):
        raise ValueError(f"{name} must be numeric, got bool")
    if not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {type(v).__name__}")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite")
    return f


def _summarize_action(raw: Any) -> str:
    try:
        text = json.dumps(raw, ensure_ascii=False, default=str)
    except Exception:
        text = repr(raw)
    return redact_secrets(text, None)[:200]


def parse_and_plan_vlm_actions(
    text: str,
    *,
    orig_width: int,
    orig_height: int,
    sent_width: int | None = None,
    sent_height: int | None = None,
    coord_space: str = "image",
    max_actions: int = 20,
) -> dict:
    if coord_space not in ("image", "norm1000"):
        raise ValueError("coord_space must be 'image' or 'norm1000'")
    if not _is_positive_finite_number(orig_width) or not _is_positive_finite_number(orig_height):
        raise ValueError("orig_width and orig_height must be positive finite numbers")
    sw = sent_width if sent_width is not None and sent_width != 0 else orig_width
    sh = sent_height if sent_height is not None and sent_height != 0 else orig_height
    if not _is_positive_finite_number(sw) or not _is_positive_finite_number(sh):
        raise ValueError("sent_width and sent_height must be positive finite numbers")
    ow, oh = float(orig_width), float(orig_height)
    sw_f, sh_f = float(sw), float(sh)
    max_actions = int(max_actions)

    obj = extract_json_payload(text)
    if isinstance(obj, list):
        raw_actions = obj
    elif isinstance(obj, dict):
        if isinstance(obj.get("actions"), list):
            raw_actions = obj["actions"]
        elif "type" in obj:
            raw_actions = [obj]
        else:
            raise VLMParseError("no actions array found")
    else:
        raise VLMParseError("no actions array found")

    warnings: list[str] = []
    if len(raw_actions) > max_actions:
        warnings.append("truncated_to_max_actions")
    items = raw_actions[:max_actions]

    def map_x(v: Any) -> float:
        f = _require_coord_number(v, "x")
        return f / sw_f * ow if coord_space == "image" else f / 1000.0 * ow

    def map_y(v: Any) -> float:
        f = _require_coord_number(v, "y")
        return f / sh_f * oh if coord_space == "image" else f / 1000.0 * oh

    actions: list[dict] = []
    plans: list[dict] = []
    rejected: list[dict] = []

    for raw in items:
        if not isinstance(raw, dict):
            rejected.append({"action": _summarize_action(raw), "reason": "not_a_dict"})
            continue
        atype = raw.get("type")
        if not isinstance(atype, str) or atype not in _ALLOWED_TYPES:
            rejected.append({"action": _summarize_action(raw), "reason": "unknown_type"})
            continue

        mapped: dict[str, Any] = {"type": atype}
        for k in _PASSTHROUGH_KEYS:
            if k in raw:
                mapped[k] = raw[k]

        try:
            if atype in ("click", "move_abs"):
                if "x" in raw:
                    mapped["x"] = map_x(raw["x"])
                if "y" in raw:
                    mapped["y"] = map_y(raw["y"])
            elif atype == "drag":
                for kx, ky in (("x1", "y1"), ("x2", "y2")):
                    if kx in raw:
                        mapped[kx] = map_x(raw[kx])
                    if ky in raw:
                        mapped[ky] = map_y(raw[ky])
            elif atype == "scroll":
                if raw.get("x") is not None and raw.get("y") is not None:
                    mapped["x"] = map_x(raw["x"])
                    mapped["y"] = map_y(raw["y"])
                else:
                    mapped.pop("x", None)
                    mapped.pop("y", None)
            elif atype == "move_rel":
                sx = ow / sw_f if coord_space == "image" else ow / 1000.0
                sy = oh / sh_f if coord_space == "image" else oh / 1000.0
                if "dx" in raw:
                    mapped["dx"] = _require_coord_number(raw["dx"], "dx") * sx
                if "dy" in raw:
                    mapped["dy"] = _require_coord_number(raw["dy"], "dy") * sy

            res = plan_and_validate(mapped)
            if isinstance(res, dict) and res.get("validation", {}).get("ok") is True:
                actions.append(mapped)
                plans.append(res)
            else:
                errs = res.get("validation", {}).get("errors") if isinstance(res, dict) else None
                reason = redact_secrets(str(errs or "validation_failed"), None)[:120]
                rejected.append({"action": _summarize_action(raw), "reason": reason})
        except Exception as exc:
            reason = redact_secrets(str(exc) or type(exc).__name__, None)[:120]
            rejected.append({"action": _summarize_action(raw), "reason": reason})

    return {"actions": actions, "plans": plans, "rejected": rejected, "warnings": warnings}


def plan_from_vlm_response(
    text: str,
    meta: dict,
    *,
    coord_space: str = "image",
    max_actions: int = 20,
) -> dict:
    ow = meta.get("orig_width") if isinstance(meta, dict) else None
    oh = meta.get("orig_height") if isinstance(meta, dict) else None
    if ow is None or oh is None:
        raise ValueError("meta lacks image dimensions")
    return parse_and_plan_vlm_actions(
        text,
        orig_width=ow,
        orig_height=oh,
        sent_width=meta.get("sent_width"),
        sent_height=meta.get("sent_height"),
        coord_space=coord_space,
        max_actions=max_actions,
    )
