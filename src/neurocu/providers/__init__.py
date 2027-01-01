"""NeuroCU provider adapters - vendor computer-use payloads -> ``neurocu.contracts``.

This package is the concrete, offline-testable implementation of the adapter
layer described in ``model_api_specs_2027/INTEGRATION_GUIDE_EN.md``.  Every
vendor rule implemented here is taken from ``model_api_specs_2027/specs.json``
(verified 2027-01-01), not from older training memory:

=====================  ==================================================  ==============
vendor                 specs.json id                                       coord space
=====================  ==================================================  ==============
Anthropic              ``anthropic_computer_toolset_20260801`` (+ legacy   pixels
                       ``anthropic_computer_20251124`` / ``..._20250124``)
OpenAI Responses       ``openai_responses_computer_tool``                  pixels
Google Gemini          ``google_gemini_computer_use_interactions``         norm999
ByteDance UI-TARS      ``bytedance_ui_tars_1_5_7b``                        norm1000
Alibaba Qwen3-VL       ``alibaba_qwen3_vl_series``                         norm1000 (relative)
Qwen-CUA               ``qwen_cua_xlangai``                                norm999
Qwen2.5-VL (legacy)    ``alibaba_qwen3_vl_series`` (generation note)       pixels (absolute)
=====================  ==================================================  ==============

Public API
----------
``parse_anthropic_tool_use``, ``parse_anthropic_blocks``, ``build_tool_result``
``parse_computer_call``, ``build_computer_call_output``
``parse_gemini_function_call``, ``build_gemini_function_response``
``parse_uitars_text``, ``parse_uitars_actions``, ``parse_qwen_text``, ``parse_qwen_actions``
``normalize_model_action``, ``VENDOR_COORD_SPACES``
``coord_spaces`` module (``norm_range_to_screen``, ``norm1000_to_screen``, ``norm999_to_screen`` ...)
"""
from __future__ import annotations

import json
from typing import Any

# Developer convenience: make the frozen contracts importable even when the
# caller did not export PYTHONPATH.  Tests set it explicitly as well.
from neurocu.contracts import ActionType, MotorAction, TargetRef  # noqa: E402

from . import coord_spaces  # noqa: E402
from .coord_spaces import (  # noqa: E402
    SPACE_NORM_999,
    SPACE_NORM_1000,
    SPACE_PIXELS,
    clamp_to_screen,
    from_screen,
    norm1000_to_screen,
    norm999_to_screen,
    norm_range_to_screen,
    pixels_to_screen,
    round_trip_error,
    screen_to_norm1000,
    screen_to_norm999,
    to_int_pixel,
    to_screen,
)
from .anthropic_adapter import (  # noqa: E402
    build_tool_result,
    check_screenshot_limits,
    image_visual_tokens,
    parse_anthropic_blocks,
    parse_anthropic_tool_use,
)
from .openai_adapter import (  # noqa: E402
    build_computer_call_output,
    collect_pending_check_ids,
    normalize_pending_safety_checks,
    parse_computer_call,
)
from .gemini_adapter import (  # noqa: E402
    build_gemini_function_response,
    parse_gemini_function_call,
)
from .oss_vlm_adapter import (  # noqa: E402
    QWEN_FAMILIES,
    parse_qwen_actions,
    parse_qwen_text,
    parse_uitars_actions,
    parse_uitars_text,
)

#: Coordinate space used by each vendor, per specs.json.
VENDOR_COORD_SPACES: dict[str, str] = {
    "anthropic": SPACE_PIXELS,
    "openai": SPACE_PIXELS,
    "gemini": SPACE_NORM_999,
    "uitars": SPACE_NORM_1000,
    "qwen3_vl": SPACE_NORM_1000,
    "qwen_cua": SPACE_NORM_999,
    "qwen2_5_vl": SPACE_PIXELS,
}

SUPPORTED_VENDORS: tuple[str, ...] = (
    "anthropic", "openai", "gemini", "uitars", "qwen3_vl", "qwen_cua", "qwen2_5_vl",
)

_VENDOR_ALIASES: dict[str, str] = {
    "anthropic": "anthropic", "claude": "anthropic", "claude_computer": "anthropic",
    "openai": "openai", "openai_computer": "openai", "openai_responses": "openai", "responses": "openai",
    "gemini": "gemini", "google": "gemini", "gemini_computer_use": "gemini",
    "uitars": "uitars", "ui_tars": "uitars", "ui-tars": "uitars", "bytedance": "uitars",
    "qwen": "qwen", "qwen3_vl": "qwen3_vl", "qwen_cua": "qwen_cua", "qwen2_5_vl": "qwen2_5_vl",
}


def normalize_model_action(vendor: str, payload: Any, screen_w: int, screen_h: int, **kwargs: Any) -> MotorAction | None:
    """Dispatch one vendor payload to the right adapter and return the first action.

    ``vendor`` is one of ``anthropic``, ``openai``, ``gemini``, ``uitars``,
    ``qwen3_vl``, ``qwen_cua``, ``qwen2_5_vl`` (aliases such as ``claude``,
    ``google``, ``ui-tars`` are accepted).  ``payload`` is the raw protocol
    object (``tool_use`` block, ``computer_call`` item, ``function_call`` step)
    or the raw model text for the open-weights VLM vendors.  For ``openai`` the
    first action of the batch is returned; callers that need the whole batch and
    the pending safety checks must call :func:`parse_computer_call` directly.
    Unknown vendors raise ``ValueError``.
    """
    key = _VENDOR_ALIASES.get(str(vendor or "").strip().lower())
    if key is None:
        raise ValueError(f"unknown vendor {vendor!r}; supported: {SUPPORTED_VENDORS}")

    if key == "anthropic":
        return parse_anthropic_tool_use(payload, screen_w, screen_h)
    if key == "openai":
        actions, _pending = parse_computer_call(payload, screen_w, screen_h)
        return actions[0] if actions else None
    if key == "gemini":
        return parse_gemini_function_call(payload, screen_w, screen_h)
    if key == "uitars":
        if not isinstance(payload, str):
            return None
        return parse_uitars_text(payload, screen_w, screen_h)
    # qwen family
    if key == "qwen":
        family = str(kwargs.get("model_family") or "qwen3_vl")
    else:
        family = key
    if isinstance(payload, dict):
        payload = json.dumps(payload, ensure_ascii=False)
    if not isinstance(payload, str):
        return None
    return parse_qwen_text(payload, screen_w, screen_h, model_family=family)


__all__ = [
    # coord spaces
    "coord_spaces", "SPACE_PIXELS", "SPACE_NORM_1000", "SPACE_NORM_999",
    "clamp_to_screen", "norm_range_to_screen", "norm1000_to_screen", "norm999_to_screen",
    "pixels_to_screen", "screen_to_norm1000", "screen_to_norm999", "to_int_pixel",
    "to_screen", "from_screen", "round_trip_error",
    # anthropic
    "parse_anthropic_tool_use", "parse_anthropic_blocks", "build_tool_result",
    "image_visual_tokens", "check_screenshot_limits",
    # openai
    "parse_computer_call", "build_computer_call_output",
    "normalize_pending_safety_checks", "collect_pending_check_ids",
    # gemini
    "parse_gemini_function_call", "build_gemini_function_response",
    # open weights
    "parse_uitars_text", "parse_uitars_actions", "parse_qwen_text", "parse_qwen_actions", "QWEN_FAMILIES",
    # dispatch
    "normalize_model_action", "VENDOR_COORD_SPACES", "SUPPORTED_VENDORS",
    # re-exports for convenience
    "ActionType", "MotorAction", "TargetRef",
]
