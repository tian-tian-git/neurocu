# -*- coding: utf-8 -*-
"""neurocu.chunks_reflex：预测验证、技能组块、反射库与扫视门（只读依赖 neurocu.contracts）。"""
from __future__ import annotations

from .predictor import PredictiveVerifier, VerificationReport  # noqa: E402
from .chunks import SkillChunkLibrary, SkillStep, SkillRecord, SkillMatch  # noqa: E402
from .reflex import ReflexLibrary, ReflexRule  # noqa: E402
from .saccade import SaccadicGate, MotorSignal  # noqa: E402

# 任务书 __init__ 导出清单中的名字；与 SaccadicGate 同一实现。
SaccadicBinder = SaccadicGate

__all__ = [
    "PredictiveVerifier",
    "VerificationReport",
    "SkillChunkLibrary",
    "SkillStep",
    "SkillRecord",
    "SkillMatch",
    "ReflexLibrary",
    "ReflexRule",
    "SaccadicGate",
    "SaccadicBinder",
    "MotorSignal",
]

__version__ = "1.0.0"
