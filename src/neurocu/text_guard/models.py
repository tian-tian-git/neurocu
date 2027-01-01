"""数据模型：输入框状态 / 编辑意图 / 原子操作步骤（纯标准库 dataclasses）。

TextBoxState 的 selection_start / selection_end 采用 0..len 闭开区间：
两者相等表示纯光标，不等表示存在选中段（输入会替换选中文字）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Union

VALID_MODES = (
    "replace_all",
    "append",
    "append_newline",
    "insert_at_cursor",
    "replace_substring",
    "clear",
)

VALID_OCCURRENCES = ("first", "last", "all")


@dataclass
class TextBoxState:
    """控件真实状态快照（由调用方在执行前读取，本模块只信这份快照）。"""

    control_id: str
    role: str  # edit/combo/multiline/richtext/search/chat_input/password/readonly 等
    current_value: str
    selection_start: int
    selection_end: int
    is_readonly: bool = False
    is_enabled: bool = True
    max_length: Optional[int] = None
    enter_submits: bool = False  # 聊天框 True：Enter 会直接发送消息

    def __post_init__(self) -> None:
        n = len(self.current_value)
        if not isinstance(self.selection_start, int) or isinstance(self.selection_start, bool):
            raise ValueError("selection_start 必须是 int")
        if not isinstance(self.selection_end, int) or isinstance(self.selection_end, bool):
            raise ValueError("selection_end 必须是 int")
        if not (0 <= self.selection_start <= self.selection_end <= n):
            raise ValueError(
                f"选区越界：需满足 0<=start<=end<=len(current_value)，"
                f"实际 start={self.selection_start}, end={self.selection_end}, len={n}"
            )
        if self.max_length is not None:
            if not isinstance(self.max_length, int) or isinstance(self.max_length, bool) or self.max_length < 0:
                raise ValueError("max_length 必须是非负 int 或 None")

    @property
    def length(self) -> int:
        return len(self.current_value)

    def snapshot(self) -> "TextBoxState":
        """返回独立副本，预演/模拟绝不改动调用方持有的原始状态。"""
        return replace(self)


@dataclass
class EditIntent:
    """期望修改意图。

    confirm_overwrite 默认 False：非空文本框的 replace_all/clear 会被拦截，
    这是防止 AI 误清空用户原稿的最核心闸门。
    expected_final_contains：调用方声明改完后必须仍包含的关键原句，
    预演阶段逐条核验，任何一条会被破坏都直接拦截。
    """

    mode: str
    text: str = ""
    target_substring: Optional[str] = None
    occurrence: str = "first"  # first / last / all（仅 replace_substring 使用）
    expected_final_contains: Optional[list] = None
    confirm_overwrite: bool = False

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"未知编辑模式 {self.mode!r}，合法值：{VALID_MODES}")
        if not isinstance(self.text, str):
            raise ValueError("text 必须是 str")
        if self.occurrence not in VALID_OCCURRENCES:
            raise ValueError(f"occurrence 必须是 {VALID_OCCURRENCES} 之一，实际 {self.occurrence!r}")
        if self.mode == "replace_substring":
            if not isinstance(self.target_substring, str) or self.target_substring == "":
                raise ValueError("replace_substring 必须提供非空 target_substring")
        if self.expected_final_contains is not None:
            if not isinstance(self.expected_final_contains, (list, tuple)):
                raise ValueError("expected_final_contains 必须是 list[str] 或 None")
            for item in self.expected_final_contains:
                if not isinstance(item, str):
                    raise ValueError("expected_final_contains 中的每一项都必须是 str")
        if not isinstance(self.confirm_overwrite, bool):
            raise ValueError("confirm_overwrite 必须是 bool（True 才算显式确认）")


@dataclass(frozen=True)
class AtomicStep:
    """最小原子操作步骤。

    op 取值：
    - focus            聚焦控件（value=None）
    - set_selection    显式设置选区/光标，value={"start": int, "end": int}
    - press_key        单个按键，value 为键名（如 "enter"；聊天框内禁止裸 enter）
    - type_text        逐键输入文本（value=str；聊天框内不得含 \\n/\\r）
    - hotkey           组合键，value 为组合键名（如 "shift+enter"，与裸 Enter 明确区分）
    """

    op: str
    value: Union[str, int, dict, None] = None

    def to_dict(self) -> dict:
        if isinstance(self.value, dict):
            return {"op": self.op, "value": dict(self.value)}
        return {"op": self.op, "value": self.value}