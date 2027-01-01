"""零模型纯本地基线规划器（离线 Benchmark 免费跑分用）。

给定任务文本与当前 packet.ui_elements，用引号文本 / 核心名词 / 意图关键词匹配
可交互控件，直接产出 ``MotorAction(ActionType.CLICK, target=TargetRef.by_index(...))``。
纯字符串匹配、0 外部调用、0 网络请求；所有坐标定位都交给上层 FireTimeBinder。
"""
from __future__ import annotations

import re
from typing import Any

from neurocu.contracts import ActionType, MotorAction, ScreenPacket, TargetRef

_QUOTED_RE = re.compile(
    r"[\"'`「『《“‘]([^\"'`」』》”’]{1,60})[\"'`」』》”’]"
)
_SPLIT_RE = re.compile(r"[\s，。、：:；;（）()\[\]【】!！?？]+")

_SEMANTIC_GUARD_RE = re.compile(r"(不要|请勿|别点击|别点|别按|禁止|切勿|如果|否则|失败就|万一|除非|若失败)")

INTENT_KEYWORDS = (
    "点击", "打开", "保存", "关闭", "取消", "确定", "确认", "提交", "下一步",
    "发送", "搜索", "登录", "设置", "新建", "删除", "返回", "继续", "开始",
    "选择", "输入", "填写", "切换", "导出", "导入", "上传", "下载", "刷新",
)

INTERACTIVE_TYPE_HINTS = (
    "button", "edit", "combobox", "checkbox", "radiobutton", "menuitem",
    "hyperlink", "tabitem", "listitem", "splitbutton", "toolbar", "text",
    "custom", "treeitem", "datagrid", "scrollbar",
)


class LocalHeuristicPlanner:
    """纯本地字符串匹配基线，输出 TargetRef.by_index 的 CLICK 动作。"""

    def plan(self, task: str, packet: ScreenPacket, history_text: str = "") -> list[MotorAction]:
        task_text = str(task or "")
        # M09 修复：含否定/条件从句的任务 baseline 不猜目标（交慢规划器/人工）
        if _SEMANTIC_GUARD_RE.search(task_text):
            return []
        task_lower = task_text.lower()
        quoted = [m.group(1).strip().lower() for m in _QUOTED_RE.finditer(task_text) if m.group(1).strip()]
        segments = [s.lower() for s in _SPLIT_RE.split(task_text) if 2 <= len(s) <= 12]
        history_lower = str(history_text or "").lower()

        best: Any = None
        best_score = 0.0
        second_score = -1e9
        for el in (getattr(packet, "ui_elements", None) or []):
            if not getattr(el, "is_enabled", True) or getattr(el, "is_offscreen", False):
                continue
            name = str(getattr(el, "name", "") or "").strip()
            if not name:
                continue
            name_lower = name.lower()
            ct_lower = str(getattr(el, "control_type", "") or "").lower()
            semantic = 0.0

            for q in quoted:
                if q == name_lower:
                    semantic += 100.0
                elif q in name_lower:
                    semantic += 60.0
                elif len(name_lower) >= 2 and name_lower in q:
                    semantic += 45.0

            for kw in INTENT_KEYWORDS:
                if kw in task_lower and kw in name_lower:
                    semantic += 20.0

            for seg in segments:
                if seg in name_lower:
                    semantic += 8.0

            # 无任何语义命中时，不因「它是可交互控件」而瞎点
            if semantic <= 0.0:
                continue

            score = semantic
            if any(hint in ct_lower for hint in INTERACTIVE_TYPE_HINTS):
                score += 12.0
            else:
                score -= 8.0

            score -= min(len(name), 60) * 0.05
            # 已在历史中点击过的控件重罚，避免死循环重复点击
            if name_lower in history_lower or f"#{getattr(el, 'index', -1)} " in history_lower:
                score -= 200.0

            if score > best_score:
                second_score = best_score
                best_score = score
                best = el
            elif score > second_score:
                second_score = score

        if best is None or abs(best_score - second_score) < 1e-9:
            # 重名同分候选不静默取 index 0，交上层消歧
            return []
        return [MotorAction(ActionType.CLICK, target=TargetRef.by_index(best.index))]
