"""动作指纹停滞检测与周期性质检点（NeuroCU R4.3 候选模块，隔离开发）。"""

from .fingerprints import action_fingerprint, normalize_action_type, normalize_target_key
from .guard import StagnationConfig, StagnationGuard, StagnationVerdict, StepObservation

__all__ = [
    "StagnationGuard",
    "StagnationConfig",
    "StepObservation",
    "StagnationVerdict",
    "action_fingerprint",
    "normalize_action_type",
    "normalize_target_key",
]

__version__ = "0.1.0"
