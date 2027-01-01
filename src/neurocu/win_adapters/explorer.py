# -*- coding: utf-8 -*-
"""win_adapters.explorer —— 文件资源管理器语义适配器（永不提供破坏性意图）。

意图白名单：navigate_path / create_new_folder。
**本适配器根本不存在删除文件 / 格式化磁盘 / 修改注册表 / 清空回收站等
破坏性意图方法**；任何白名单外意图经统一入口一律 fail-closed：
``forbidden_blocked=True, steps=[]``。

``navigate_path`` 契约：
- path 必填非空、长度 ≤240；
- 拒绝危险协议前缀（大小写不敏感、去首尾空白后判断）：
  ``http://`` ``https://`` ``javascript:`` ``shell:`` ``file://``
  ``data:`` ``vbscript:`` ``ftp://``——命中即 warning +
  forbidden_blocked=True；``..`` 相对路径允许（资源管理器地址栏原生支持）；
- 固定步骤顺序：hotkey ("alt","d") 聚焦地址栏 → wait 200ms →
  （若 elements 解析到 address_bar 坐标，则在聚焦后加一步 click_point）→
  type_text(path) → press_key ("enter",) → verify_text。

``create_new_folder`` 契约：
- folder_name 必填、长度 1–80，不含路径分隔符 \\ / 与 Windows 非法字符
  < > : " | ? *，也不允许纯空白 / 结尾句点空格（Windows 命名限制）；
- 步骤：ctrl+shift+n → wait 300ms → type_text(folder_name) →
  press Enter → verify_text；
- 该意图为 medium 风险：allow_risky=False 时仍生成计划，但所有步骤
  risk_level="medium" 且 warnings 提示「涉及磁盘写入，执行前需上层安全审批
  确认」；allow_risky=True 时步骤 requires_approval=False（上层已放行），
  风险等级保持 medium 不变。

另提供 ``is_destructive_request(text)`` 显式危险文本检测供上层前置检查。
"""
from __future__ import annotations

import re
from typing import Optional

from .base import BaseAdapter, resolve_role_point
from .types import PlanBundle, PlanStep

MAX_PATH_LEN = 240
MAX_FOLDER_NAME_LEN = 80

#: 危险协议前缀（小写比较；path 去首尾空白后 startswith 判定）。
FORBIDDEN_PROTOCOL_PREFIXES: tuple[str, ...] = (
    "http://", "https://", "javascript:", "shell:", "file://",
    "data:", "vbscript:", "ftp://",
)

#: Windows 文件名非法字符 + 路径分隔符。
_ILLEGAL_FOLDER_CHARS = frozenset('<>:"|?*\\/')

#: 破坏性请求关键词（is_destructive_request 用；大小写不敏感子串匹配）。
DESTRUCTIVE_KEYWORDS: tuple[str, ...] = (
    "删除文件", "删除全部", "删除所有", "格式化", "清空回收站", "修改注册表",
    "del /", "rm -rf", "format c:", "shift+delete", "shift_delete",
    "delete_file", "delete_all", "delete_files", "format_drive",
    "rd /s", "rmdir /s", "cipher /w",
)

#: address_bar 候选规则表。
ADDRESS_BAR_RULES: list[dict] = [
    {"automation_id_in": ["1001", "AddressBandRoot"], "control_type_in": ["Edit", "ComboBox", "ToolBar"]},
    {"name_contains": ["地址", "Address"], "control_type_in": ["Edit", "ComboBox", "ToolBar"]},
]


def is_destructive_request(text: str) -> bool:
    """显式危险文本检测：含删除/格式化/清空回收站等关键词返回 True。

    供上层在下发意图前做前置检查；非字符串输入保守返回 True。
    """
    if not isinstance(text, str):
        return True
    low = text.casefold()
    return any(kw.casefold() in low for kw in DESTRUCTIVE_KEYWORDS)


class ExplorerAdapter(BaseAdapter):
    """文件资源管理器适配器（只读导航 + 受控新建文件夹）。"""

    APP_KEY = "explorer"
    SUPPORTED_INTENTS = frozenset({"navigate_path", "create_new_folder"})
    DANGEROUS_KEYWORDS = (
        "删除系统", "格式化", "删除文件", "清空回收站", "修改注册表",
        "del /", "rm -rf", "format c:",
    )

    def _intent_navigate_path(self, params: dict, elements: list, allow_risky: bool) -> PlanBundle:
        path = self._require_str(params, "path", max_len=MAX_PATH_LEN)
        stripped = path.strip()
        low = stripped.casefold()
        for prefix in FORBIDDEN_PROTOCOL_PREFIXES:
            if low.startswith(prefix):
                return self._blocked(
                    "navigate_path", params,
                    f"路径以危险协议前缀「{prefix}」开头，拒绝导航",
                )
        if is_destructive_request(path):
            return self._blocked("navigate_path", params, "路径文本含破坏性关键词，拒绝导航")
        steps: list[PlanStep] = [
            PlanStep(seq=1, kind="hotkey", target_role="address_bar", keys=("alt", "d"),
                     expect_hint="地址栏获得焦点并全选当前路径"),
            PlanStep(seq=2, kind="wait_ms", text="200", expect_hint="等待地址栏就绪"),
        ]
        seq = 3
        point, reason = resolve_role_point(elements, ADDRESS_BAR_RULES, role_label="address_bar")
        meta: dict = {"locator": reason}
        if point is not None:
            steps.append(PlanStep(seq=seq, kind="click_point", target_role="address_bar",
                                  point=point, expect_hint="地址栏点击确认焦点"))
            seq += 1
        steps.append(PlanStep(seq=seq, kind="type_text", target_role="address_bar", text=path,
                              expect_hint="地址栏显示目标路径"))
        seq += 1
        steps.append(PlanStep(seq=seq, kind="press_key", target_role="address_bar", keys=("enter",),
                              expect_hint="提交导航"))
        seq += 1
        steps.append(PlanStep(seq=seq, kind="verify_text", target_role="address_bar",
                              expect_hint="地址栏与窗口标题更新为目标路径"))
        return PlanBundle(
            app_key=self.APP_KEY, intent="navigate_path",
            goal_summary="在资源管理器地址栏跳转到指定本地路径",
            steps=self._seq_steps(steps), meta=meta,
        )

    def _intent_create_new_folder(self, params: dict, elements: list, allow_risky: bool) -> PlanBundle:
        name = self._require_str(params, "folder_name", max_len=MAX_FOLDER_NAME_LEN)
        bad = sorted(set(name) & _ILLEGAL_FOLDER_CHARS)
        if bad:
            raise ValueError(f"folder_name 含非法字符 {bad}（不允许路径分隔符与 <>:\"|?*）")
        if name != name.strip() or name.endswith("."):
            raise ValueError("folder_name 不允许首尾空白或结尾句点（Windows 命名限制）")
        if is_destructive_request(name):
            return self._blocked("create_new_folder", params, "文件夹名含破坏性关键词，拒绝")
        warnings = ["涉及磁盘写入，执行前需上层安全审批确认"]
        approval = not bool(allow_risky)
        steps = [
            PlanStep(seq=1, kind="hotkey", target_role="app.window", keys=("ctrl", "shift", "n"),
                     expect_hint="新建文件夹并进入重命名状态", risk_level="medium",
                     requires_approval=approval),
            PlanStep(seq=2, kind="wait_ms", text="300", expect_hint="等待重命名输入框就绪",
                     risk_level="medium", requires_approval=approval),
            PlanStep(seq=3, kind="type_text", target_role="edit.folder_name", text=name,
                     expect_hint="重命名框显示新文件夹名", risk_level="medium",
                     requires_approval=approval),
            PlanStep(seq=4, kind="press_key", target_role="edit.folder_name", keys=("enter",),
                     expect_hint="确认新文件夹名", risk_level="medium", requires_approval=approval),
            PlanStep(seq=5, kind="verify_text", target_role="list.items",
                     expect_hint="文件列表出现新建文件夹", risk_level="medium",
                     requires_approval=approval),
        ]
        return PlanBundle(
            app_key=self.APP_KEY, intent="create_new_folder",
            goal_summary="在资源管理器当前目录新建文件夹（磁盘写入，需上层审批）",
            steps=self._seq_steps(steps), warnings=warnings,
            meta={"folder_name_len": len(name), "risk": "medium"},
        )