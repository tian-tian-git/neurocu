# -*- coding: utf-8 -*-
"""可控的内存 FakeStatefulWorld：模拟字段、窗口、可见文本与延迟/丢回执。"""
from __future__ import annotations

import copy
from typing import Any, Callable, Optional


class FakeStatefulWorld:
    """纯内存界面状态机；所有 execute 调用均被记录，绝不触碰真实 GUI。"""

    def __init__(
        self,
        fields: Optional[dict[str, Any]] = None,
        active_window_title: str = "",
        visible_texts: Optional[list[str]] = None,
    ) -> None:
        self.fields: dict[str, Any] = dict(fields or {})
        self.active_window_title = str(active_window_title)
        self.visible_texts: list[str] = list(visible_texts or [])
        self.focused_field: Optional[str] = None
        self.calls: list[dict[str, Any]] = []
        self.observe_calls = 0
        self.submit_count = 0
        self.block_ops: set[str] = set()
        # 钩子：可注入丢回执、慢刷新、固定失败等
        self.response_hook: Optional[Callable[[Any, dict, dict], dict]] = None
        self.stale_observe_responses: list[dict[str, Any]] = []
        self.stale_at_calls: dict[int, dict[str, Any]] = {}

    def observe(self) -> dict[str, Any]:
        self.observe_calls += 1
        if self.observe_calls in self.stale_at_calls:
            return copy.deepcopy(self.stale_at_calls[self.observe_calls])
        if self.stale_observe_responses:
            return copy.deepcopy(self.stale_observe_responses.pop(0))
        return {
            "active_window_title": self.active_window_title,
            "focused_field_value": (
                self.fields.get(self.focused_field) if self.focused_field is not None else None
            ),
            "visible_texts": list(self.visible_texts),
            "fields": copy.deepcopy(self.fields),
        }

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(copy.deepcopy(action))
        op = str(action.get("op") or "")
        resp: dict[str, Any] = {"ok": True, "error": None, "outputs": {}}
        if op in self.block_ops:
            resp = {"ok": False, "error": f"blocked:{op}", "outputs": {}}
            return self._apply_response_hook(action, resp)
        if op == "type_text":
            field = action.get("field")
            if field is not None:
                self.focused_field = field
                self.fields[field] = str(self.fields.get(field, "")) + str(action.get("value", ""))
                resp["outputs"]["value"] = self.fields[field]
        elif op == "set_field":
            field = action.get("field")
            if field is not None:
                self.focused_field = field
                self.fields[field] = action.get("value")
                resp["outputs"]["value"] = self.fields[field]
        elif op == "clear_field":
            field = action.get("field")
            if field is not None:
                self.fields[field] = ""
                resp["outputs"]["value"] = ""
        elif op == "click":
            if action.get("field") is not None:
                self.focused_field = action["field"]
            if action.get("window_title") is not None:
                self.active_window_title = str(action["window_title"])
            if action.get("visible_text") is not None:
                self.visible_texts.append(str(action["visible_text"]))
        elif op == "press_key":
            if action.get("key") == "ctrl+a" and self.focused_field is not None:
                self.fields[self.focused_field] = ""
        elif op == "submit":
            self.submit_count += 1
            self.visible_texts.append(str(action.get("visible_text") or "已提交"))
            resp["outputs"]["submit_count"] = self.submit_count
        elif op == "wait":
            pass
        else:
            resp = {"ok": False, "error": f"unknown_op:{op}", "outputs": {}}
        return self._apply_response_hook(action, resp)

    def _apply_response_hook(self, action: dict, resp: dict) -> dict:
        if self.response_hook is not None:
            override = self.response_hook(self, action, resp)
            if override is not None:
                return override
        return resp

    def op_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.calls:
            out[str(c.get("op"))] = out.get(str(c.get("op")), 0) + 1
        return out
