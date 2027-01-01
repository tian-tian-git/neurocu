"""文本编辑防覆盖与增量追加安全守护器（text_edit_guard）。

纯 Python 标准库、完全自包含：
- 不触碰真实鼠标键盘，一切验证都在内存模拟输入框中完成；
- 不 import 主树或其他任务包、不 pip、不联网、不 git；
- 不使用全局剪贴板，避免污染用户剪贴板。

核心安全闸门：
1. 只读/禁用控件零动作拦截；
2. 密码框默认拒绝 append/insert 等增量操作，replace_all 需显式确认且日志打码；
3. 聊天框（enter_submits=True）绝不生成裸 Enter，也绝不把含换行的字符串
   直接 type_text（自动化逐键输入 \\n 会触发发送键，发出半截消息）；
4. 非空文本框 replace_all 必须显式 confirm_overwrite=True 才放行；
5. append/append_newline 先 set_selection(len, len) 取消选区，保护已有文字；
6. max_length 预估拦截 + 计划生成后纯内存预演自校验（simulate），
   结果与期望不符或破坏 expected_final_contains 关键原句时直接拦截。
"""

from .models import AtomicStep, EditIntent, TextBoxState, VALID_MODES
from .engine import TextEditGuard, GuardError, simulate

__all__ = [
    "AtomicStep",
    "EditIntent",
    "TextBoxState",
    "VALID_MODES",
    "TextEditGuard",
    "GuardError",
    "simulate",
]

__version__ = "1.0.0"