"""NeuroCU 通用实机视觉闭环 CLI：中央凹缩略、隐私闸 VLM、默认 DryRun、双闸真输入。

默认零截图落盘、零真实输入；API Key 仅从指定环境变量读取并全链脱敏。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypedDict

import numpy as np

from neurocu.contracts import ActionType, MotorAction
from neurocu.fovea_frame import thumbnail_frame
from neurocu.universal_input_plan import plan_and_validate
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
    plan_from_vlm_response,
    redact_secrets,
)

__all__ = [
    "LiveVisionConfig",
    "SessionReport",
    "build_system_prompt",
    "action_to_motor_action",
    "run_live_session",
    "main",
]


class SessionReport(TypedDict, total=False):
    completed: bool
    steps_requested: int
    steps_run: int
    real_input_sent: bool
    real_actions_executed: int
    dry_run_actions: int
    debug_images_written: int
    transport_injected: bool
    model: str
    base_url_host: str
    halt_reason: str
    step_records: list[dict[str, Any]]
    errors: list[str]


@dataclass
class LiveVisionConfig:
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen2.5vl:7b"
    goal: str = ""
    coord_space: str = "image"
    steps: int = 1
    max_actions: int = 5
    max_image_side: int = 1280
    thumb_side: int = 768
    timeout_s: float = 30.0
    allow_cloud: bool = False
    allow_real_input: bool = False
    allow_type_text: bool = False
    confirm_title_prefix: str = ""
    api_key_env: str = "NEUROCU_VLM_API_KEY"
    save_debug_dir: str = ""
    report_out: str = ""
    settle_delay_s: float = 0.0

    def __post_init__(self) -> None:
        if self.coord_space not in ("image", "norm1000"):
            raise ValueError("coord_space must be 'image' or 'norm1000'")
        for name, value in (("steps", self.steps), ("max_actions", self.max_actions)):
            if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 20):
                raise ValueError(f"{name} must be an integer in 1..20")
        for name, value in (("max_image_side", self.max_image_side), ("thumb_side", self.thumb_side)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 64:
                raise ValueError(f"{name} must be an integer >= 64")
        try:
            timeout_f = float(self.timeout_s)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("timeout_s must be positive and finite") from None
        if isinstance(self.timeout_s, bool) or not math.isfinite(timeout_f) or timeout_f <= 0:
            raise ValueError("timeout_s must be positive and finite")
        try:
            settle_f = float(self.settle_delay_s)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("settle_delay_s must be non-negative and finite") from None
        if isinstance(self.settle_delay_s, bool) or not math.isfinite(settle_f) or settle_f < 0:
            raise ValueError("settle_delay_s must be non-negative and finite")
        if not isinstance(self.api_key_env, str) or not self.api_key_env.strip():
            raise ValueError("api_key_env must be a non-empty environment variable name")


def build_system_prompt(goal: str, coord_space: str, max_actions: int) -> str:
    if coord_space not in ("image", "norm1000"):
        raise ValueError("coord_space must be 'image' or 'norm1000'")
    coord_rule = (
        "x and y (and dx/dy or drag endpoints) are pixel coordinates in the sent thumbnail image."
        if coord_space == "image"
        else "x and y (and endpoints) are normalized 0..1000 coordinates."
    )
    return (
        "You are a careful computer-use vision planner. Goal: "
        + str(goal or "")
        + "\nReturn ONLY a strict JSON object: "
        '{"thought": "<one short sentence>", "actions": [{"type": "click", "x": 123, "y": 456}]}. '
        f"Output at most {int(max_actions)} actions. {coord_rule} "
        "Allowed action types: click (optional button 'left'/'right', clicks 1 or 2), "
        "move_abs (x,y), move_rel (dx,dy), scroll (delta and optional x,y), "
        "key (key, optional duration_ms), chord (keys array), key_hold (key, duration_ms), "
        "type_text (text; avoid unless user asked to type), drag (x,y,to_x,to_y), done. "
        'To finish the task output {"thought": "<reason>", "done": true, "actions": []} '
        "or include {\"type\": \"done\"}. Never output markdown fences or extra prose."
    )


def build_user_prompt(config: LiveVisionConfig, meta: dict[str, int]) -> str:
    return (
        f"Goal: {config.goal}\n"
        f"Sent thumbnail size: {int(meta['sent_width'])} x {int(meta['sent_height'])} pixels; "
        f"original screen size: {int(meta['orig_width'])} x {int(meta['orig_height'])} pixels.\n"
        f"Coordinate space: {config.coord_space}. "
        + (
            "Use pixel coordinates within the sent thumbnail size."
            if config.coord_space == "image"
            else "Use normalized integer coordinates in [0, 1000]."
        )
        + f" Return strict JSON only, at most {config.max_actions} actions."
    )


def _finite_number(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError("not numeric")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError("not finite")
    return f


def action_to_motor_action(
    action: dict,
    cursor_pos_fn: Callable[[], tuple[float, float]] | None = None,
    allow_type_text: bool = False,
) -> tuple[MotorAction | None, str]:
    """把已校验通用动作映射为 MotorAction；策略拦截或非法输入返回 (None, 原因码)。"""
    try:
        if not isinstance(action, dict):
            return None, "not_a_dict"
        atype = action.get("type")
        if atype == "click":
            if "x" not in action or "y" not in action or action["x"] is None or action["y"] is None:
                return None, "missing_point"
            x = _finite_number(action["x"])
            y = _finite_number(action["y"])
            button_raw = action.get("button")
            if button_raw is None:
                button = "left"
            elif not isinstance(button_raw, str):
                return None, "unsupported_button"
            else:
                button = button_raw.strip().lower()
                if button not in ("left", "right", "middle"):
                    return None, "unsupported_button"
            if button == "middle":
                # MotorAction 无中键类型：绝不静默退化为左键
                return None, "unsupported_button"
            clicks_raw = action.get("clicks", 1)
            if clicks_raw is None:
                n_clicks = 1
            else:
                if isinstance(clicks_raw, bool):
                    return None, "unsupported_click_count"
                clicks_f = _finite_number(clicks_raw)
                n_clicks = min(3, max(1, int(round(clicks_f))))
            if button == "right":
                ma_type = ActionType.RIGHT_CLICK
            elif n_clicks == 2:
                ma_type = ActionType.DOUBLE_CLICK
            elif n_clicks == 1:
                ma_type = ActionType.CLICK
            else:
                # MotorAction 仅支持单击/双击：三击绝不静默降级
                return None, "unsupported_click_count"
            return MotorAction(action_type=ma_type, x=x, y=y), ""

        if atype == "move_abs":
            if "x" not in action or "y" not in action:
                return None, "missing_point"
            return (
                MotorAction(action_type=ActionType.MOVE, x=_finite_number(action["x"]), y=_finite_number(action["y"])),
                "",
            )

        if atype == "move_rel":
            if cursor_pos_fn is None:
                return None, "no_cursor_pos_fn"
            dx = _finite_number(action.get("dx", 0.0))
            dy = _finite_number(action.get("dy", 0.0))
            pos = cursor_pos_fn()
            if not isinstance(pos, (tuple, list)) or len(pos) != 2:
                return None, "invalid_coordinate"
            cx, cy = _finite_number(pos[0]), _finite_number(pos[1])
            nx, ny = cx + dx, cy + dy
            if not (math.isfinite(nx) and math.isfinite(ny)):
                return None, "invalid_coordinate"
            return MotorAction(action_type=ActionType.MOVE, x=nx, y=ny), ""

        if atype == "scroll":
            raw_delta = action.get("delta", action.get("scroll_y", 0))
            delta_f = _finite_number(raw_delta if raw_delta is not None else 0)
            scroll_x_f = _finite_number(action.get("scroll_x", 0) or 0)
            if abs(delta_f) > 10000 or abs(scroll_x_f) > 10000:
                return None, "scroll_delta_out_of_range"
            scroll_x = int(scroll_x_f)
            scroll_y = int(delta_f)
            if scroll_y == 0 and scroll_x == 0:
                return None, "empty_scroll"
            kw: dict[str, Any] = {}
            if action.get("x") is not None and action.get("y") is not None:
                kw["x"] = _finite_number(action["x"])
                kw["y"] = _finite_number(action["y"])
            return MotorAction(action_type=ActionType.SCROLL, scroll_y=scroll_y, scroll_x=scroll_x, **kw), ""

        if atype == "key":
            key = str(action.get("key") or "").strip()
            if not key:
                return None, "missing_key"
            dur = int(_finite_number(action.get("duration_ms") or 10))
            return MotorAction(action_type=ActionType.PRESS_KEY, text=key, duration_ms=min(10000, max(1, dur))), ""

        if atype == "key_hold":
            key = str(action.get("key") or "").strip()
            if not key:
                return None, "missing_key"
            dur = int(_finite_number(action.get("duration_ms") if action.get("duration_ms") is not None else 200))
            return MotorAction(action_type=ActionType.PRESS_KEY, text=key, duration_ms=min(10000, max(10, dur))), ""

        if atype == "chord":
            keys = action.get("keys")
            if not isinstance(keys, (list, tuple)) or not keys:
                return None, "empty_chord"
            parts = [str(k).strip() for k in keys if str(k).strip()]
            if not parts:
                return None, "empty_chord"
            return MotorAction(action_type=ActionType.PRESS_KEY, text="+".join(parts)), ""

        if atype == "type_text":
            if not allow_type_text:
                return None, "type_text_blocked_by_policy"
            if "text" not in action or action["text"] is None:
                return None, "missing_text"
            return MotorAction(action_type=ActionType.TYPE_TEXT, text=str(action["text"])), ""

        if atype == "drag":
            x_val = action.get("x", action.get("x1"))
            y_val = action.get("y", action.get("y1"))
            to_x_val = action.get("to_x", action.get("x2"))
            to_y_val = action.get("to_y", action.get("y2"))
            if None in (x_val, y_val, to_x_val, to_y_val):
                return None, "missing_point"
            return (
                MotorAction(
                    action_type=ActionType.DRAG,
                    x=_finite_number(x_val),
                    y=_finite_number(y_val),
                    to_x=_finite_number(to_x_val),
                    to_y=_finite_number(to_y_val),
                ),
                "",
            )

        return None, "unsupported_type"
    except Exception:
        # 坐标或数值解析失败统一归为 invalid_coordinate，绝不向上抛未捕获异常
        return None, "invalid_coordinate"


def _scrub(text: Any, api_key: str | None) -> str:
    s = "" if text is None else str(text)
    variants: set[str] = set()
    if api_key:
        key = str(api_key)
        variants.add(key)
        try:
            variants.add(json.dumps(key, ensure_ascii=False))
            variants.add(json.dumps(key, ensure_ascii=True))
            variants.add(json.dumps(key, ensure_ascii=False)[1:-1])
            variants.add(json.dumps(key, ensure_ascii=True)[1:-1])
        except Exception:
            pass
        try:
            r = repr(key)
            variants.add(r)
            if len(r) >= 2 and r[0] in "'\"" and r[-1] == r[0]:
                variants.add(r[1:-1])
        except Exception:
            pass
        try:
            variants.add(key.encode("unicode_escape").decode("ascii", errors="ignore"))
        except Exception:
            pass
        for v in sorted((x for x in variants if x), key=len, reverse=True):
            s = s.replace(v, "[REDACTED]")
    s = redact_secrets(s, None)
    if api_key:
        for v in sorted((x for x in variants if x), key=len, reverse=True):
            s = s.replace(v, "[REDACTED]")
    return s


def _safe_summary(value: Any, api_key: str | None, limit: int = 160) -> str:
    try:
        raw = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        raw = repr(value)
    return _scrub(raw, api_key)[:limit]


def _default_frame_provider() -> np.ndarray:
    from neurocu.vision.screen_capture import WinScreenCapture

    captured = WinScreenCapture().capture_screen()
    arr = captured[0] if isinstance(captured, tuple) else captured
    return np.asarray(arr)


def _default_cursor_pos() -> tuple[float, float]:
    from neurocu.vision.screen_capture import get_cursor_pos

    return get_cursor_pos()


def _default_foreground_title() -> str:
    from neurocu.vision.screen_capture import get_foreground_info

    info = get_foreground_info()
    if isinstance(info, tuple) and len(info) >= 2:
        return str(info[1] or "")
    return str(info or "")


def _default_transport() -> Callable | None:
    return None


def _default_real_executor() -> Callable[[MotorAction], Any]:
    from neurocu.drivers.win32_input import Win32InputDriver

    return Win32InputDriver(allow_real_input=True).execute


_RESERVED_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
    | {"COM\u00b9", "COM\u00b2", "COM\u00b3", "LPT\u00b9", "LPT\u00b2", "LPT\u00b3"}
)
_IMAGE_REPORT_SUFFIXES = (
    ".png",
    ".jpg",
    ".jpeg",
    ".jpe",
    ".jfif",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".ico",
    ".heic",
    ".heif",
    ".avif",
    ".svg",
)


def _strip_extended_prefix(path_str: str) -> str:
    s = str(path_str)
    low = s.lower()
    if low.startswith("\\\\?\\unc\\") or low.startswith("//?/unc/"):
        return "\\\\" + s[8:].replace("/", "\\")
    if low.startswith("\\\\?\\") or low.startswith("//?/") or s.startswith("\\\\.\\") or s.startswith("//./"):
        return s[4:].replace("/", "\\")
    return s


def _is_drive_component(part: str) -> bool:
    return len(part) == 2 and part[1] == ":" and part[0].isalpha()


def _path_identity(p: Path | str) -> str:
    resolved = Path(p).expanduser().resolve()
    raw = _strip_extended_prefix(str(resolved))
    norm = os.path.normpath(raw.replace("/", "\\"))
    cleaned = []
    for part in norm.split("\\"):
        cleaned.append(part if _is_drive_component(part) else part.rstrip(" ."))
    return os.path.normcase(os.path.normpath("\\".join(cleaned)))


def _is_within(child_id: str, parent_id: str) -> bool:
    return child_id == parent_id or child_id.startswith(parent_id.rstrip("\\") + "\\")


def _has_non_drive_colon(path_str: str) -> bool:
    s = _strip_extended_prefix(str(path_str)).replace("/", "\\")
    for part in s.split("\\"):
        if not part or _is_drive_component(part):
            continue
        if ":" in part:
            return True
    return False


def _is_reserved_device_leaf(name: str) -> bool:
    leaf = name.rstrip(" .")
    stem = leaf.split(".")[0].rstrip(" .")
    return stem.upper() in _RESERVED_DEVICE_NAMES


def _is_forbidden_debug_dir(resolved: Path) -> bool:
    try:
        if (resolved / ".git").exists():
            return True
    except OSError:
        pass
    if _has_non_drive_colon(str(resolved)) or _is_reserved_device_leaf(resolved.name):
        return True
    res_id = _path_identity(resolved)
    repo_root_id = _path_identity(Path(__file__).resolve().parents[2])
    if _is_within(res_id, repo_root_id):
        # 兼容本仓库 conftest 指定的 pytest 临时目录；发布仓库中该临时目录在仓库外。
        tmp_id = _path_identity(Path(tempfile.gettempdir()).resolve())
        if not _is_within(res_id, tmp_id):
            return True
    return False


def _check_report_out_path(report_out: str) -> Path:
    out = Path(report_out).expanduser().resolve()
    leaf = out.name.rstrip(" .")
    if leaf.lower().endswith(_IMAGE_REPORT_SUFFIXES):
        raise ValueError("report_out_image_suffix_refused")
    if _has_non_drive_colon(str(out)) or ":" in out.name:
        raise ValueError("report_out_ads_colon_refused")
    if _is_reserved_device_leaf(out.name):
        raise ValueError("report_out_reserved_device_refused")
    src_root = Path(__file__).resolve().parents[1]
    if _is_within(_path_identity(out), _path_identity(src_root)):
        raise ValueError("report_out_inside_src_refused")
    return Path(_strip_extended_prefix(str(out)))


def _preprocess_model_text(text: str) -> tuple[str, bool, str]:
    try:
        obj = extract_json_payload(text)
    except Exception:
        return text, False, ""
    if not isinstance(obj, dict):
        return json.dumps(obj, ensure_ascii=False), False, ""
    thought = _scrub(obj.get("thought", ""), None)[:200]
    done = obj.get("done") is True
    cleaned = dict(obj)
    if isinstance(cleaned.get("actions"), list):
        kept = []
        for item in cleaned["actions"]:
            if isinstance(item, dict) and item.get("type") == "done":
                done = True
            else:
                kept.append(item)
        cleaned["actions"] = kept
    elif cleaned.get("type") == "done":
        done = True
        cleaned = {"actions": []}
    return json.dumps(cleaned, ensure_ascii=False), done, thought


def _title_matches(foreground_title_fn: Callable[[], str], prefix: str) -> bool:
    try:
        title = foreground_title_fn()
    except Exception:
        return False
    norm = str(title or "").strip()
    return bool(norm) and bool(prefix.strip()) and norm.startswith(prefix.strip())


def run_live_session(
    config: LiveVisionConfig,
    *,
    frame_provider: Callable[[], np.ndarray] | None = None,
    api_key: str | None = None,
    transport: Callable | None = None,
    dry_driver: Any = None,
    real_executor: Callable[[MotorAction], Any] | None = None,
    foreground_title_fn: Callable[[], str] | None = None,
    cursor_pos_fn: Callable[[], tuple[float, float]] | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
) -> dict[str, Any]:
    if config.allow_real_input and not str(config.confirm_title_prefix or "").strip():
        raise ValueError("title_prefix_required")

    policy = VLMPolicy(
        allow_cloud=config.allow_cloud,
        max_image_side=config.max_image_side,
        timeout_s=config.timeout_s,
    )
    assert_endpoint_allowed(config.base_url, policy)
    resolved_key = api_key if api_key is not None else os.environ.get(config.api_key_env, "")
    resolved_key = resolved_key or ""
    if not is_local_endpoint(config.base_url) and not resolved_key:
        raise ValueError(f"missing API key: set environment variable {config.api_key_env}")

    debug_dir: Path | None = None
    if config.save_debug_dir:
        debug_dir = Path(_strip_extended_prefix(str(Path(config.save_debug_dir).expanduser().resolve())))
        if _is_forbidden_debug_dir(debug_dir):
            raise ValueError("debug_dir_inside_repo_refused")

    if config.report_out:
        _check_report_out_path(config.report_out)

    provider = frame_provider if frame_provider is not None else (lambda: _default_frame_provider())
    cursor_fn = cursor_pos_fn if cursor_pos_fn is not None else _default_cursor_pos
    fg_title_fn = foreground_title_fn if foreground_title_fn is not None else _default_foreground_title
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    host = urllib.parse.urlsplit(config.base_url).hostname or ""
    report: dict[str, Any] = {
        "completed": True,
        "steps_requested": int(config.steps),
        "steps_run": 0,
        "real_input_sent": False,
        "real_actions_executed": 0,
        "dry_run_actions": 0,
        "debug_images_written": 0,
        "transport_injected": transport is not None,
        "model": _scrub(str(config.model), resolved_key),
        "base_url_host": str(host),
        "halt_reason": "",
        "step_records": [],
        "errors": [],
    }

    lazy_dry_driver = dry_driver
    lazy_real_exec = real_executor
    real_driver_created = real_executor is not None
    sys_prompt = build_system_prompt(config.goal, config.coord_space, config.max_actions)

    for step_idx in range(config.steps):
        try:
            frame = provider()
            if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("frame must be (H, W, 3) numpy array")
            if frame.shape[0] <= 0 or frame.shape[1] <= 0:
                raise ValueError("frame must be non-empty")
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
        except Exception as exc:
            report["errors"].append(_scrub(f"{type(exc).__name__}: {exc}", resolved_key)[:240])
            report["halt_reason"] = "capture_failed"
            report["completed"] = False
            break

        thumb, scale = thumbnail_frame(frame, max_side=config.thumb_side)
        orig_h, orig_w = int(frame.shape[0]), int(frame.shape[1])
        meta = {
            "orig_width": orig_w,
            "orig_height": orig_h,
            "sent_width": int(thumb.shape[1]),
            "sent_height": int(thumb.shape[0]),
        }

        if debug_dir is not None:
            try:
                os.makedirs(debug_dir, exist_ok=True)
                png_bytes = encode_png_rgb_bytes(thumb)
                (debug_dir / f"step_{step_idx:02d}_thumb.png").write_bytes(png_bytes)
                report["debug_images_written"] += 1
            except Exception as exc:
                report["errors"].append(_scrub(f"{type(exc).__name__}: {exc}", resolved_key)[:240])
                report["halt_reason"] = "debug_write_failed"
                report["completed"] = False
                break

        try:
            prompt = build_user_prompt(config, meta)
            req = build_chat_request(
                config.base_url,
                config.model,
                prompt,
                thumb,
                api_key=resolved_key or None,
                system_prompt=sys_prompt,
                policy=policy,
                json_mode=True,
            )
            req_meta = req.get("meta") or {}
            if req_meta.get("sent_width") and req_meta.get("sent_height"):
                actual_sw, actual_sh = int(req_meta["sent_width"]), int(req_meta["sent_height"])
                if (actual_sw, actual_sh) != (meta["sent_width"], meta["sent_height"]):
                    meta["sent_width"], meta["sent_height"] = actual_sw, actual_sh
                    prompt = build_user_prompt(config, meta)
                    req = build_chat_request(
                        config.base_url,
                        config.model,
                        prompt,
                        thumb,
                        api_key=resolved_key or None,
                        system_prompt=sys_prompt,
                        policy=policy,
                        json_mode=True,
                    )
            text = execute_chat(req, policy=policy, api_key=resolved_key or None, transport=transport)
        except (PrivacyGateError, VLMParseError, VLMTransportError, ValueError) as exc:
            report["errors"].append(_scrub(f"{type(exc).__name__}: {exc}", resolved_key)[:240])
            report["halt_reason"] = "vlm_error"
            report["completed"] = False
            break
        except Exception as exc:
            report["errors"].append(_scrub(f"{type(exc).__name__}: {exc}", resolved_key)[:240])
            report["halt_reason"] = "vlm_error"
            report["completed"] = False
            break

        cleaned_text, model_done, thought = _preprocess_model_text(text)
        thought = _scrub(thought, resolved_key)[:200]

        step_record: dict[str, Any] = {
            "step": int(step_idx),
            "meta": {**meta, "scale": float(scale)},
            "thought": thought,
            "planned_count": 0,
            "executed_count": 0,
            "skipped_actions": [],
            "rejected_count": 0,
            "verdict": "dry_run" if not config.allow_real_input else "real_input",
        }

        try:
            parsed = plan_from_vlm_response(
                cleaned_text,
                meta,
                coord_space=config.coord_space,
                max_actions=config.max_actions,
            )
        except Exception as exc:
            report["errors"].append(_scrub(f"{type(exc).__name__}: {exc}", resolved_key)[:240])
            report["halt_reason"] = "parse_error"
            report["completed"] = False
            report["step_records"].append(step_record)
            report["steps_run"] = len(report["step_records"])
            break

        actions = parsed.get("actions") or []
        step_record["planned_count"] = len(actions)
        step_record["rejected_count"] = len(parsed.get("rejected") or [])
        report["step_records"].append(step_record)
        report["steps_run"] = len(report["step_records"])

        aborted = False
        for act in actions:
            ma, reason = action_to_motor_action(
                act,
                cursor_pos_fn=cursor_fn,
                allow_type_text=config.allow_type_text,
            )
            if ma is None:
                step_record["skipped_actions"].append({
                    "reason": reason,
                    "action": _safe_summary(act, resolved_key, 160),
                })
                continue

            try:
                plan_res = plan_and_validate(act)
                if not isinstance(plan_res, dict) or plan_res.get("validation", {}).get("ok") is not True:
                    step_record["skipped_actions"].append({
                        "reason": "plan_validation_failed",
                        "action": _safe_summary(act, resolved_key, 160),
                    })
                    continue
            except Exception as exc:
                step_record["skipped_actions"].append({
                    "reason": "plan_validation_failed",
                    "action": _safe_summary(act, resolved_key, 160),
                })
                report["errors"].append(_scrub(str(exc), resolved_key)[:160])
                continue

            if not config.allow_real_input:
                if lazy_dry_driver is None:
                    from neurocu.drivers.dry_run import DryRunDriver

                    lazy_dry_driver = DryRunDriver()
                try:
                    dry_res = lazy_dry_driver.execute(ma)
                    if lazy_dry_driver is not None and hasattr(dry_res, "verdict"):
                        step_record["verdict"] = str(getattr(dry_res, "verdict") or "dry_run")
                except Exception as exc:
                    report["errors"].append(_scrub(f"{type(exc).__name__}: {exc}", resolved_key)[:240])
                    report["halt_reason"] = "dry_run_error"
                    report["completed"] = False
                    aborted = True
                    break
                report["dry_run_actions"] += 1
                step_record["executed_count"] += 1
            else:
                # 每个真实动作发送前都复核前台标题前缀；不匹配立即整局熔断且不发该动作
                if not _title_matches(fg_title_fn, config.confirm_title_prefix):
                    report["halt_reason"] = "foreground_title_mismatch"
                    report["completed"] = False
                    aborted = True
                    break
                if not real_driver_created:
                    lazy_real_exec = lazy_real_exec or _default_real_executor()
                    real_driver_created = True
                if lazy_real_exec is None:
                    lazy_real_exec = real_executor
                try:
                    lazy_real_exec(ma)
                except Exception as exc:
                    report["errors"].append(_scrub(f"{type(exc).__name__}: {exc}", resolved_key)[:240])
                    report["halt_reason"] = "execution_error"
                    report["completed"] = False
                    aborted = True
                    break
                report["real_input_sent"] = True
                report["real_actions_executed"] += 1
                step_record["executed_count"] += 1

        if aborted:
            break
        if model_done:
            break
        if step_idx + 1 < config.steps and config.settle_delay_s > 0:
            try:
                sleeper(float(config.settle_delay_s))
            except Exception as exc:
                report["errors"].append(_scrub(f"{type(exc).__name__}: {exc}", resolved_key)[:240])
                report["halt_reason"] = "sleep_error"
                report["completed"] = False
                break

    return report


def _run_selftest_mock(config: LiveVisionConfig) -> tuple[int, dict[str, Any]]:
    mock_cfg = LiveVisionConfig(
        base_url="http://127.0.0.1:11434/v1",
        model=config.model,
        goal=config.goal or "offline selftest",
        coord_space=config.coord_space,
        steps=config.steps,
        max_actions=config.max_actions,
        max_image_side=config.max_image_side,
        thumb_side=config.thumb_side,
        timeout_s=config.timeout_s,
        allow_cloud=False,
        allow_real_input=False,
        allow_type_text=False,
        save_debug_dir="",
        settle_delay_s=0.0,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :] = (24, 32, 48)
    frame[60:140, 60:220] = (50, 200, 90)
    frame[200:300, 360:520] = (220, 120, 40)
    frame[238:242, :] = (220, 220, 220)
    frame[:, 318:322] = (220, 220, 220)

    calls = {"n": 0}
    replies = [
        {"thought": "点击开始按钮", "actions": [{"type": "click", "x": 100, "y": 80}]},
        {"thought": "完成", "done": True, "actions": []},
    ]

    def fake_transport(url: str, headers: dict, body: bytes, timeout_s: float) -> tuple[int, bytes]:
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
        assert host in ("127.0.0.1", "localhost", "::1"), "selftest transport URL must be loopback"
        idx = min(calls["n"], len(replies) - 1)
        calls["n"] += 1
        payload = {"choices": [{"message": {"content": json.dumps(replies[idx], ensure_ascii=False)}}]}
        return 200, json.dumps(payload, ensure_ascii=False).encode("utf-8")

    report = run_live_session(
        mock_cfg,
        frame_provider=lambda: frame.copy(),
        transport=fake_transport,
        sleep_fn=lambda s: None,
    )
    summary = {
        "selftest": True,
        "completed": bool(report["completed"]) and not report["real_input_sent"] and report["debug_images_written"] == 0,
        "real_input_sent": bool(report["real_input_sent"]),
        "mock_transport_calls": int(calls["n"]),
        "steps_run": int(report["steps_run"]),
        "network_sockets_used": 0,
        "screenshot_files_written": int(report["debug_images_written"]),
    }
    return (0 if summary["completed"] else 1), summary


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # 不回显原始参数内容（防止 --api-key 之类误传值泄漏到终端/日志）
        sys.stderr.write('{"error": "invalid_arguments", "detail": "see --help"}\n')
        raise SystemExit(2)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = _SafeArgumentParser(
        prog="live_vision_cli",
        description="NeuroCU live vision loop (DryRun by default)",
        allow_abbrev=False,
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--model", default="qwen2.5vl:7b")
    parser.add_argument("--goal", default="")
    parser.add_argument("--coord-space", choices=["image", "norm1000"], default="image")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--max-actions", type=int, default=5)
    parser.add_argument("--thumb-side", type=int, default=768)
    parser.add_argument("--max-image-side", type=int, default=1280)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--allow-real-input", action="store_true")
    parser.add_argument("--allow-type-text", action="store_true")
    parser.add_argument("--confirm-title-prefix", default="")
    parser.add_argument("--api-key-env", default="NEUROCU_VLM_API_KEY")
    parser.add_argument("--save-debug-dir", default="")
    parser.add_argument("--report-out", default="")
    parser.add_argument("--selftest-mock", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.allow_real_input and not args.selftest_mock and not str(args.confirm_title_prefix or "").strip():
            raise ValueError("title_prefix_required")
        config = LiveVisionConfig(
            base_url=args.base_url,
            model=args.model,
            goal=args.goal,
            coord_space=args.coord_space,
            steps=args.steps,
            max_actions=args.max_actions,
            max_image_side=args.max_image_side,
            thumb_side=args.thumb_side,
            timeout_s=args.timeout_s,
            allow_cloud=args.allow_cloud,
            allow_real_input=args.allow_real_input,
            allow_type_text=args.allow_type_text,
            confirm_title_prefix=args.confirm_title_prefix,
            api_key_env=args.api_key_env,
            save_debug_dir=args.save_debug_dir,
            report_out=args.report_out,
            settle_delay_s=0.0,
        )
        policy = VLMPolicy(
            allow_cloud=config.allow_cloud,
            max_image_side=config.max_image_side,
            timeout_s=config.timeout_s,
        )
        assert_endpoint_allowed(config.base_url, policy)
        if not args.selftest_mock and not config.goal.strip():
            raise ValueError("goal_required")
        if config.report_out:
            _check_report_out_path(config.report_out)
        if config.save_debug_dir and not args.selftest_mock:
            if _is_forbidden_debug_dir(Path(config.save_debug_dir).expanduser().resolve()):
                raise ValueError("debug_dir_inside_repo_refused")
    except PrivacyGateError as exc:
        print(json.dumps({"error": "privacy_gate_blocked", "detail": redact_secrets(str(exc), None)[:200]}, ensure_ascii=False))
        return 2
    except ValueError as exc:
        print(json.dumps({"error": "config_rejected", "detail": redact_secrets(str(exc), None)[:200]}, ensure_ascii=False))
        return 2

    if args.selftest_mock:
        try:
            rc, summary = _run_selftest_mock(config)
        except Exception as exc:
            summary = {
                "selftest": True,
                "completed": False,
                "real_input_sent": False,
                "error": redact_secrets(type(exc).__name__, None)[:80],
            }
            rc = 1
        print(json.dumps(summary, ensure_ascii=False))
        return rc

    try:
        report = run_live_session(
            config,
            frame_provider=lambda: _default_frame_provider(),
            transport=_default_transport(),
        )
    except PrivacyGateError as exc:
        print(json.dumps({"error": "privacy_gate_blocked", "detail": redact_secrets(str(exc), None)[:200]}, ensure_ascii=False))
        return 2
    except ValueError as exc:
        print(json.dumps({"error": "config_rejected", "detail": redact_secrets(str(exc), None)[:200]}, ensure_ascii=False))
        return 2
    except Exception as exc:
        print(json.dumps({"error": "runtime_error", "detail": redact_secrets(type(exc).__name__, None)[:80]}, ensure_ascii=False))
        return 1

    if config.report_out:
        try:
            out_path = _check_report_out_path(config.report_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
        except ValueError as exc:
            print(json.dumps({"error": "report_out_refused", "detail": str(exc)[:120]}, ensure_ascii=False))
            return 2
        except Exception as exc:
            print(json.dumps({"error": "report_out_write_failed", "detail": type(exc).__name__}, ensure_ascii=False))
            return 1

    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report["completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
