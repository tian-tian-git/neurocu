# -*- coding: utf-8 -*-
"""win_adapters.notepad —— 记事本语义适配器（纯计划生成，绝不执行）。

意图白名单：new_document / type_body / find_text / save_as。

固定契约
--------
- ``type_body``：text 必填字符串（允许中文），默认硬上限 20000 字符，可用
  ``max_text_len``（正整数）配置；**超长直接拒绝**（forbidden_blocked=True，
  不截断，warnings 说明），避免静默丢内容。定位角色 ``edit.body``：
  候选规则优先级 ① AutomationId=="15"（Win11 记事本）② Name 含
  "编辑"/"Edit"/"TextArea" 的 Edit/Document 控件。解析到坐标 → 加
  ``click_point``；未解析到 → 记 warning 并用 ``press_key ("tab",)``
  聚焦兜底。随后 ``type_text``（原文）→ ``verify_text``。
- ``find_text``：query 必填非空。固定顺序 ctrl+f → wait 200ms →
  type query → press Enter → press Escape 返回正文。
- ``save_as``：path 必填非空。固定顺序 ctrl+shift+s → wait 500ms →
  文件名框 ``edit.filename``（解析到坐标加 click_point，否则 warning +
  Tab 兜底）→ type path → press Enter → verify_text。
  **安全红线：若目标文件已存在弹出覆盖确认框，只给 warning 提示人工/上层
  确认，绝不生成点击「是(Y)」等确认覆盖按钮的步骤。**
- 白名单外意图 / 危险关键词（删除系统、格式化）一律 fail-closed：
  ``forbidden_blocked=True, steps=[]``。
"""
from __future__ import annotations

from typing import Optional

from .base import BaseAdapter, resolve_role_point
from .types import PlanBundle, PlanStep

#: edit.body 候选规则表（优先级顺序）。
EDIT_BODY_RULES: list[dict] = [
    {"automation_id_in": ["15"], "control_type_in": ["Edit", "Document"]},
    {"name_contains": ["编辑", "Edit", "TextArea"], "control_type_in": ["Edit", "Document"]},
]

#: edit.filename 候选规则表（另存为对话框文件名框）。
EDIT_FILENAME_RULES: list[dict] = [
    {"automation_id_in": ["1001"], "control_type_in": ["Edit", "ComboBox"]},
    {"name_contains": ["文件名", "File name", "FileName"], "control_type_in": ["Edit", "ComboBox"]},
]

DEFAULT_MAX_TEXT_LEN = 20000


class NotepadAdapter(BaseAdapter):
    """记事本适配器。"""

    APP_KEY = "notepad"
    SUPPORTED_INTENTS = frozenset({"new_document", "type_body", "find_text", "save_as"})
    DANGEROUS_KEYWORDS = ("删除系统", "格式化", "delete system", "format c:")

    # ---- new_document ----------------------------------------------------
    def _intent_new_document(self, params: dict, elements: list, allow_risky: bool) -> PlanBundle:
        steps = [
            PlanStep(seq=1, kind="hotkey", target_role="app.window", keys=("ctrl", "n"),
                     expect_hint="新建空白文档"),
            PlanStep(seq=2, kind="wait_ms", text="300", expect_hint="等待新文档就绪"),
            PlanStep(seq=3, kind="verify_text", target_role="edit.body",
                     expect_hint="标题栏显示无标题/新文档且正文为空"),
        ]
        return PlanBundle(
            app_key=self.APP_KEY, intent="new_document",
            goal_summary="在记事本中新建空白文档（Ctrl+N）",
            steps=self._seq_steps(steps),
        )

    # ---- type_body -------------------------------------------------------
    def _intent_type_body(self, params: dict, elements: list, allow_risky: bool) -> PlanBundle:
        # text 必填字符串；允许空串（清空式输入），不做非空约束
        text = params.get("text")
        if not isinstance(text, str):
            raise ValueError("参数 text 必填且必须为字符串")
        max_len = params.get("max_text_len", DEFAULT_MAX_TEXT_LEN)
        if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
            raise ValueError("max_text_len 必须为正整数")
        if len(text) > max_len:
            raise ValueError(f"text 长度 {len(text)} 超过上限 {max_len}，拒绝生成计划（不静默截断）")
        warnings: list[str] = []
        steps: list[PlanStep] = []
        seq = 1
        point, reason = resolve_role_point(elements, EDIT_BODY_RULES, role_label="edit.body")
        if point is not None:
            steps.append(PlanStep(seq=seq, kind="click_point", target_role="edit.body",
                                  point=point, expect_hint="正文编辑区获得焦点"))
            seq += 1
        else:
            warnings.append(f"未解析到正文编辑区（{reason}），改用 Tab 键聚焦兜底")
            steps.append(PlanStep(seq=seq, kind="press_key", target_role="edit.body",
                                  keys=("tab",), expect_hint="焦点移动至正文编辑区"))
            seq += 1
        steps.append(PlanStep(seq=seq, kind="type_text", target_role="edit.body", text=text,
                              expect_hint="正文出现输入文本"))
        seq += 1
        steps.append(PlanStep(seq=seq, kind="verify_text", target_role="edit.body",
                              expect_hint="正文编辑区回读包含刚输入的文本"))
        return PlanBundle(
            app_key=self.APP_KEY, intent="type_body",
            goal_summary="在记事本正文输入指定文本",
            steps=self._seq_steps(steps), warnings=warnings,
            meta={"text_len": len(text), "locator": reason},
        )

    # ---- find_text -------------------------------------------------------
    def _intent_find_text(self, params: dict, elements: list, allow_risky: bool) -> PlanBundle:
        query = self._require_str(params, "query", max_len=500)
        steps = [
            PlanStep(seq=1, kind="hotkey", target_role="app.window", keys=("ctrl", "f"),
                     expect_hint="查找栏打开"),
            PlanStep(seq=2, kind="wait_ms", text="200", expect_hint="等待查找栏就绪"),
            PlanStep(seq=3, kind="type_text", target_role="edit.find", text=query,
                     expect_hint="查找框内出现关键词"),
            PlanStep(seq=4, kind="press_key", target_role="edit.find", keys=("enter",),
                     expect_hint="跳转到首个匹配项"),
            PlanStep(seq=5, kind="press_key", target_role="app.window", keys=("escape",),
                     expect_hint="关闭查找栏返回正文"),
        ]
        return PlanBundle(
            app_key=self.APP_KEY, intent="find_text",
            goal_summary="在记事本中打开查找并定位关键词",
            steps=self._seq_steps(steps),
            meta={"query_len": len(query)},
        )

    # ---- save_as ---------------------------------------------------------
    def _intent_save_as(self, params: dict, elements: list, allow_risky: bool) -> PlanBundle:
        path = self._require_str(params, "path", max_len=240)
        warnings: list[str] = [
            "若目标文件已存在会弹出覆盖确认框：本计划不生成任何点击确认覆盖按钮的步骤，"
            "覆盖与否必须由人工/上层安全审批确认",
        ]
        steps: list[PlanStep] = [
            PlanStep(seq=1, kind="hotkey", target_role="app.window", keys=("ctrl", "shift", "s"),
                     expect_hint="另存为对话框打开", risk_level="medium", requires_approval=True),
            PlanStep(seq=2, kind="wait_ms", text="500", expect_hint="等待另存为对话框就绪",
                     risk_level="medium", requires_approval=True),
        ]
        seq = 3
        point, reason = resolve_role_point(elements, EDIT_FILENAME_RULES, role_label="edit.filename")
        if point is not None:
            steps.append(PlanStep(seq=seq, kind="click_point", target_role="edit.filename",
                                  point=point, expect_hint="文件名输入框获得焦点",
                                  risk_level="medium", requires_approval=True))
        else:
            warnings.append(f"未解析到文件名输入框（{reason}），改用 Tab 键聚焦兜底")
            steps.append(PlanStep(seq=seq, kind="press_key", target_role="edit.filename",
                                  keys=("tab",), expect_hint="焦点移动至文件名输入框",
                                  risk_level="medium", requires_approval=True))
        seq += 1
        steps.append(PlanStep(seq=seq, kind="type_text", target_role="edit.filename", text=path,
                              expect_hint="文件名框内出现目标路径",
                              risk_level="medium", requires_approval=True))
        seq += 1
        steps.append(PlanStep(seq=seq, kind="press_key", target_role="edit.filename", keys=("enter",),
                              expect_hint="提交另存为（若弹覆盖确认框则停在那里等上层确认）",
                              risk_level="medium", requires_approval=True))
        seq += 1
        steps.append(PlanStep(seq=seq, kind="verify_text", target_role="title.bar",
                              expect_hint="标题栏更新为目标文件名且未保存标记消失；若出现覆盖确认框则等待人工确认",
                              risk_level="medium", requires_approval=True))
        return PlanBundle(
            app_key=self.APP_KEY, intent="save_as",
            goal_summary="在记事本中另存为指定路径（覆盖需人工确认）",
            steps=self._seq_steps(steps), warnings=warnings,
            meta={"locator": reason, "overwrite_requires_human": True},
        )