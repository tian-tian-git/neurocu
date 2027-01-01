"""测试辅助：构造内存输入框状态（绝不触碰真实控件）。"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from neurocu.text_guard import TextBoxState  # noqa: E402


def make_state(value="", role="edit", selection=None, **kw):
    """selection=(start, end)；缺省光标在末尾。其余关键字透传 TextBoxState。"""
    if selection is None:
        a = b = len(value)
    else:
        a, b = selection
    return TextBoxState(
        control_id=kw.pop("control_id", "tb-test"),
        role=role,
        current_value=value,
        selection_start=a,
        selection_end=b,
        **kw,
    )


def typed_values(plan):
    return [s["value"] for s in plan["steps"] if s["op"] == "type_text"]


def assert_no_bare_enter(test, plan):
    """聊天框计划中绝不允许裸 Enter（press_key enter）。"""
    for s in plan["steps"]:
        if s["op"] == "press_key":
            test.assertNotEqual(s["value"], "enter", "聊天框计划出现裸 Enter，会误发消息！")


def assert_no_newline_in_type_text(test, plan):
    for v in typed_values(plan):
        test.assertNotIn("\n", v, "type_text 含 \\n，聊天框会触发发送！")
        test.assertNotIn("\r", v, "type_text 含 \\r，聊天框会触发发送！")
