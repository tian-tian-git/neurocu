"""NeuroCU 模型适配与流式首动作早执行层（独立离线代码包）。

导出：
    parse_stream_actions, iter_sse_json_objects, build_text_brain_messages,
    sanitize_action, LocalHeuristicPlanner, OpenAICompatStreamClient
以及冻结契约类型与 prompt 相关辅助函数。
"""
from neurocu.contracts import ActionType, BBox, MotorAction, Point, ScreenPacket, TargetRef, UIElement
from .action_clean import ALLOWED_ACTIONS, parse_stream_actions, sanitize_action
from .client import OpenAICompatStreamClient
from .heuristic_planner import LocalHeuristicPlanner
from .prompt_builder import (
    build_text_brain_messages,
    build_vlm_fovea_messages,
    format_ui_table,
    sanitize_history_no_coords,
)
from .stream_parser import iter_sse_json_objects

__all__ = [
    "parse_stream_actions",
    "iter_sse_json_objects",
    "build_text_brain_messages",
    "build_vlm_fovea_messages",
    "format_ui_table",
    "sanitize_history_no_coords",
    "sanitize_action",
    "LocalHeuristicPlanner",
    "OpenAICompatStreamClient",
    "MotorAction",
    "ActionType",
    "TargetRef",
    "ScreenPacket",
    "UIElement",
    "BBox",
    "Point",
    "ALLOWED_ACTIONS",
]
