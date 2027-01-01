"""skill_distiller — 技能宏蒸馏与参数化零模型回放引擎（NeuroCU 基底神经节「组块化」）。

完全自包含、纯 Python 标准库：不 import 主树模块、不触碰真实输入设备、
不联网、不依赖任何浏览器调试端口。公开入口：

    from neurocu.skill_distiller import (
        ElementSnapshot, TraceStep, LocatorSpec, MacroStep, SkillMacro,
        SkillDistiller, resolve_locator, MacroRunner,
        extract_slots, validate_slot_values,
    )
"""
from .schema import (
    ACTION_TYPES, FALLBACK_MARKER, LOCATOR_KINDS, POSTCONDITION_KINDS,
    SCHEMA_VERSION, SLOT_KINDS, ElementSnapshot, LocatorSpec, MacroStep,
    SkillMacro, TraceStep,
)
from .slots import extract_slots, parameterize_text
from .distiller import SkillDistiller
from .resolver import resolve_locator
from .replay import MacroRunner, validate_slot_values

__version__ = "1.0.0"

__all__ = [
    "SCHEMA_VERSION", "ACTION_TYPES", "SLOT_KINDS", "POSTCONDITION_KINDS",
    "LOCATOR_KINDS", "FALLBACK_MARKER",
    "ElementSnapshot", "TraceStep", "LocatorSpec", "MacroStep", "SkillMacro",
    "extract_slots", "parameterize_text", "SkillDistiller",
    "resolve_locator", "MacroRunner", "validate_slot_values",
]
