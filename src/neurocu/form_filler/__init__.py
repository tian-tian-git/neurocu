"""form_filler：复杂表单字段智能映射与防错填写计划器（纯标准库、自包含）。

流水线：build_mapping → build_fill_plan → SimulatedFormRunner.run
只输出高置信度原子操作计划并在内存假控件世界验证，绝不自动提交。
"""
from .models import FieldRequest, FormFieldControl, FILLABLE_ROLES
from .matcher import build_mapping, text_similarity, has_qualifier_conflict, MIN_CONFIDENCE
from .formatter import format_value
from .planner import build_fill_plan, SimulatedFormRunner, ALLOWED_OPS

__all__ = [
    "FieldRequest", "FormFieldControl", "FILLABLE_ROLES",
    "build_mapping", "text_similarity", "has_qualifier_conflict", "MIN_CONFIDENCE",
    "format_value", "build_fill_plan", "SimulatedFormRunner", "ALLOWED_OPS",
]