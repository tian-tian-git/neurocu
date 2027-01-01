"""数据模型：模拟界面控件与业务填写请求。

纯标准库、自包含。所有控件/请求都用内存对象描述，绝不触碰真实鼠标键盘、
浏览器或主树。字段定义与任务书 BRIEF_FORM_FILLER.md 对齐。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

# 可填写控件角色（候选）。readonly / text_label / button 一律排除。
FILLABLE_ROLES = ("edit", "combo", "check", "radio", "date", "picker", "spin")
# 纯展示 / 不可填写角色。
NON_FILLABLE_ROLES = ("readonly", "text_label", "button")


@dataclass
class FormFieldControl:
    """模拟界面上的一个控件。"""

    control_id: str
    role: str  # edit/combo/check/radio/date/picker/text_label/button/spin/readonly
    label: str = ""
    placeholder: str = ""
    bbox: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    is_readonly: bool = False
    is_enabled: bool = True
    is_visible: bool = True
    options: Optional[List[str]] = None
    current_value: Union[str, bool, None] = None
    max_length: Optional[int] = None
    required: bool = False
    searchable: bool = False  # combo/picker 是否需先输入过滤词再选（search_select 策略）

    def is_fillable(self) -> bool:
        """候选筛选：可见、可用、非只读、且角色可填写。"""
        return (
            self.is_visible
            and self.is_enabled
            and not self.is_readonly
            and self.role in FILLABLE_ROLES
        )


@dataclass
class FieldRequest:
    """调用方要填的一个业务数据项。"""

    key: str
    label_hint: Union[str, List[str]]
    value: Union[str, int, float, bool, None]
    format_rule: Optional[dict] = None
    required: bool = False

    def hints(self) -> List[str]:
        """统一把 label_hint 归一为同义词列表。"""
        if isinstance(self.label_hint, (list, tuple)):
            return [str(h) for h in self.label_hint if str(h).strip()]
        return [str(self.label_hint)] if str(self.label_hint).strip() else []