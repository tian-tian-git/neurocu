"""skill_distiller.schema — 技能宏蒸馏与回放的数据契约（纯标准库、完全自包含）。

对应 NeuroCU 基底神经节「组块化」：把一次成功的慢轨迹蒸馏成参数化技能宏，
后续同类任务走零模型本地回放。本模块只定义数据结构与校验，不依赖任何
Windows API / 主树模块 / 第三方库，便于离线纯内存测试。

约定：
- ancestors 祖先链按「最近祖先在前」排序，最多 5 层（超出截断）。
- bbox 为 [x, y, w, h]；screen_size 为 [w, h]。
- 槽位引用写作 ${slot_name}，只能出现在 input_value 与 postcondition 文本中，
  绝不允许污染界面锚点文本（按钮名等）。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

SCHEMA_VERSION = 1

ACTION_TYPES = ("click", "type_text", "hotkey", "scroll", "wait", "select")
SLOT_KINDS = ("text", "int", "filename", "date")
POSTCONDITION_KINDS = ("text_present", "window_title_changed", "value_equals")
LOCATOR_KINDS = ("automation_id", "role_and_name", "role_and_path", "relative_text_anchor")
LOCATOR_RANK = {kind: i for i, kind in enumerate(LOCATOR_KINDS)}
OFFSET_DIRS = ("below", "above", "right", "left")

# 坐标兜底定位器的强制标记：只有当前屏幕尺寸与录制一致时才允许使用。
FALLBACK_MARKER = "lowest_priority_fallback"

SLOT_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
SLOT_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DATE_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
DATE_DAY_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")

MAX_ANCESTORS = 5

# 敏感动作词：命中目标锚点文本即自动标记 requires_approval=True。
DEFAULT_SENSITIVE_TERMS = (
    "删除", "清空", "格式化", "支付", "付款", "转账", "提交",
    "delete", "remove", "pay", "submit",
)


def slot_refs(text):
    """提取字符串中全部 ${slot_name} 引用名（去重、保序）。"""
    if not isinstance(text, str):
        return []
    seen = []
    for m in SLOT_REF_RE.finditer(text):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    return seen


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_bbox(bbox, label="bbox"):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or not all(_is_num(v) for v in bbox):
        raise ValueError(f"{label} 必须是 [x,y,w,h] 四个有限数字")
    return list(bbox)


def _check_screen_size(size, label="screen_size"):
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or not all(_is_num(v) and v > 0 for v in size)):
        raise ValueError(f"{label} 必须是 [w,h] 两个正数")
    return list(size)


def _check_ancestor(a):
    if not isinstance(a, dict):
        raise ValueError("ancestors 每项必须是 dict")
    role = a.get("role")
    name = a.get("name", "")
    aid = a.get("automation_id")
    if not isinstance(role, str) or not role.strip():
        raise ValueError("ancestor.role 必须是非空字符串")
    if not isinstance(name, str):
        raise ValueError("ancestor.name 必须是字符串")
    if aid is not None and not isinstance(aid, str):
        raise ValueError("ancestor.automation_id 必须是 str 或 None")
    return {"role": role, "name": name, "automation_id": aid}


def validate_postcondition(cond):
    """校验并规范化后置条件；None 表示该步无后置断言。"""
    if cond is None:
        return None
    if not isinstance(cond, dict):
        raise ValueError("postcondition 必须是 dict 或 None")
    kind = cond.get("kind")
    if kind not in POSTCONDITION_KINDS:
        raise ValueError(f"未知 postcondition.kind: {kind!r}")
    out = {"kind": kind}
    if kind == "text_present":
        text = cond.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("text_present 需要非空 text")
        out["text"] = text
    elif kind == "value_equals":
        expected = cond.get("expected")
        if not isinstance(expected, str):
            raise ValueError("value_equals 需要字符串 expected")
        out["expected"] = expected
    else:  # window_title_changed
        expected = cond.get("expected")
        if expected is not None:
            if not isinstance(expected, str):
                raise ValueError("window_title_changed.expected 必须是 str 或 None")
            out["expected"] = expected
    return out


@dataclass
class ElementSnapshot:
    """某一步观测到的目标元素属性（录制时或回放时的当前控件）。"""

    role: str
    name: str = ""
    automation_id: str | None = None
    bbox: list | None = None
    text_value: str | None = None
    screen_size: list | None = None
    ancestors: list = field(default_factory=list)
    sibling_index: int | None = None
    visible: bool = True

    def __post_init__(self):
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("role 必须是非空字符串")
        if not isinstance(self.name, str):
            raise ValueError("name 必须是字符串（可为空）")
        if self.automation_id is not None and not isinstance(self.automation_id, str):
            raise ValueError("automation_id 必须是 str 或 None")
        if self.bbox is not None:
            self.bbox = _check_bbox(self.bbox)
        if self.text_value is not None and not isinstance(self.text_value, str):
            raise ValueError("text_value 必须是 str 或 None")
        if self.screen_size is not None:
            self.screen_size = _check_screen_size(self.screen_size)
        if not isinstance(self.ancestors, (list, tuple)):
            raise ValueError("ancestors 必须是 list")
        self.ancestors = [_check_ancestor(a) for a in self.ancestors[:MAX_ANCESTORS]]
        if self.sibling_index is not None:
            if isinstance(self.sibling_index, bool) or not isinstance(self.sibling_index, int) or self.sibling_index < 0:
                raise ValueError("sibling_index 必须是 >=0 的整数或 None")
        if not isinstance(self.visible, bool):
            raise ValueError("visible 必须是 bool")

    def to_dict(self):
        return {
            "role": self.role, "name": self.name, "automation_id": self.automation_id,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "text_value": self.text_value,
            "screen_size": list(self.screen_size) if self.screen_size is not None else None,
            "ancestors": [dict(a) for a in self.ancestors],
            "sibling_index": self.sibling_index, "visible": self.visible,
        }

    @classmethod
    def from_dict(cls, d):
        if isinstance(cls, type) and isinstance(d, cls):
            return d
        if not isinstance(d, dict):
            raise ValueError("ElementSnapshot 需要 dict")
        return cls(
            role=d["role"], name=d.get("name", ""), automation_id=d.get("automation_id"),
            bbox=d.get("bbox"), text_value=d.get("text_value"), screen_size=d.get("screen_size"),
            ancestors=list(d.get("ancestors", [])), sibling_index=d.get("sibling_index"),
            visible=d.get("visible", True),
        )


@dataclass
class TraceStep:
    """一次慢轨迹中的单步记录。"""

    step_index: int
    action_type: str
    target: ElementSnapshot | None = None
    input_value: str | None = None
    postcondition: dict | None = None
    success: bool = True
    timestamp_ms: float = 0.0

    def __post_init__(self):
        if isinstance(self.step_index, bool) or not isinstance(self.step_index, int) or self.step_index < 0:
            raise ValueError("step_index 必须是 >=0 的整数")
        if self.action_type not in ACTION_TYPES:
            raise ValueError(f"未知 action_type: {self.action_type!r}")
        if self.target is not None and not isinstance(self.target, ElementSnapshot):
            self.target = ElementSnapshot.from_dict(self.target)
        if self.input_value is not None and not isinstance(self.input_value, str):
            raise ValueError("input_value 必须是 str 或 None")
        self.postcondition = validate_postcondition(self.postcondition)
        if not isinstance(self.success, bool):
            raise ValueError("success 必须是 bool")
        if not _is_num(self.timestamp_ms):
            raise ValueError("timestamp_ms 必须是数字")

    def to_dict(self):
        return {
            "step_index": self.step_index, "action_type": self.action_type,
            "target": self.target.to_dict() if self.target is not None else None,
            "input_value": self.input_value, "postcondition": self.postcondition,
            "success": self.success, "timestamp_ms": self.timestamp_ms,
        }

    @classmethod
    def from_dict(cls, d):
        if isinstance(d, cls):
            return d
        if not isinstance(d, dict):
            raise ValueError("TraceStep 需要 dict")
        return cls(
            step_index=d["step_index"], action_type=d["action_type"], target=d.get("target"),
            input_value=d.get("input_value"), postcondition=d.get("postcondition"),
            success=d.get("success", True), timestamp_ms=d.get("timestamp_ms", 0.0),
        )


def _validate_locator(loc):
    if not isinstance(loc, dict):
        raise ValueError("locator 必须是 dict")
    kind = loc.get("kind")
    if kind not in LOCATOR_KINDS:
        raise ValueError(f"未知 locator.kind: {kind!r}")
    if kind == "automation_id":
        if not isinstance(loc.get("value"), str) or not loc["value"]:
            raise ValueError("automation_id 定位器需要非空 value")
    elif kind == "role_and_name":
        if not isinstance(loc.get("role"), str) or not loc["role"]:
            raise ValueError("role_and_name 需要非空 role")
        if not isinstance(loc.get("name"), str) or not loc["name"]:
            raise ValueError("role_and_name 需要非空 name")
    elif kind == "role_and_path":
        if not isinstance(loc.get("role"), str) or not loc["role"]:
            raise ValueError("role_and_path 需要非空 role")
        if not isinstance(loc.get("name", ""), str):
            raise ValueError("role_and_path.name 必须是字符串")
        path = loc.get("path")
        if not isinstance(path, (list, tuple)) or not path:
            raise ValueError("role_and_path 需要非空 path")
        loc["path"] = [_check_ancestor(a) for a in path[:MAX_ANCESTORS]]
        si = loc.get("sibling_index")
        if si is not None and (isinstance(si, bool) or not isinstance(si, int) or si < 0):
            raise ValueError("role_and_path.sibling_index 必须是 >=0 整数或 None")
    elif kind == "relative_text_anchor":
        if not isinstance(loc.get("anchor"), str) or not loc["anchor"]:
            raise ValueError("relative_text_anchor 需要非空 anchor")
        if loc.get("offset_dir") not in OFFSET_DIRS:
            raise ValueError(f"offset_dir 必须是 {OFFSET_DIRS} 之一")
        if loc.get("role") is not None and not isinstance(loc["role"], str):
            raise ValueError("relative_text_anchor.role 必须是 str 或 None")
    return loc


@dataclass
class LocatorSpec:
    """多策略定位器：locators 按稳定性优先级排列，bbox 坐标永远最后兜底。"""

    locators: list = field(default_factory=list)
    fallback: dict | None = None
    recorded_screen_size: list | None = None

    def __post_init__(self):
        if not isinstance(self.locators, (list, tuple)):
            raise ValueError("locators 必须是 list")
        self.locators = [_validate_locator(dict(loc)) for loc in self.locators]
        ranks = [LOCATOR_RANK[loc["kind"]] for loc in self.locators]
        if ranks != sorted(ranks):
            raise ValueError("locators 必须按稳定性优先级排列：automation_id > role_and_name > role_and_path > relative_text_anchor")
        if self.fallback is not None:
            fb = dict(self.fallback)
            if fb.get("kind") != "bbox":
                raise ValueError("fallback 必须是 kind=bbox 的 dict")
            if fb.get(FALLBACK_MARKER) is not True:
                raise ValueError(f"坐标兜底必须显式标记 {FALLBACK_MARKER}=True")
            fb["bbox"] = _check_bbox(fb.get("bbox"), "fallback.bbox")
            if self.recorded_screen_size is None:
                raise ValueError("使用坐标兜底必须记录 recorded_screen_size")
            self.fallback = fb
        if self.recorded_screen_size is not None:
            self.recorded_screen_size = _check_screen_size(self.recorded_screen_size)

    def to_dict(self):
        return {
            "locators": [dict(loc) for loc in self.locators],
            "fallback": dict(self.fallback) if self.fallback is not None else None,
            "recorded_screen_size": list(self.recorded_screen_size) if self.recorded_screen_size is not None else None,
        }

    @classmethod
    def from_dict(cls, d):
        if isinstance(d, cls):
            return d
        if not isinstance(d, dict):
            raise ValueError("LocatorSpec 需要 dict")
        return cls(
            locators=[dict(loc) for loc in d.get("locators", [])],
            fallback=dict(d["fallback"]) if d.get("fallback") is not None else None,
            recorded_screen_size=d.get("recorded_screen_size"),
        )


@dataclass
class MacroStep:
    """宏中的单步：定位器模板 + 参数绑定 + 前置守卫 + 后置断言。"""

    step_index: int
    action_type: str
    locator_spec: LocatorSpec | None = None
    input_value: str | None = None
    guard: dict | None = None
    postcondition: dict | None = None
    timeout_ms: int = 3000

    def __post_init__(self):
        if isinstance(self.step_index, bool) or not isinstance(self.step_index, int) or self.step_index < 0:
            raise ValueError("step_index 必须是 >=0 的整数")
        if self.action_type not in ACTION_TYPES:
            raise ValueError(f"未知 action_type: {self.action_type!r}")
        if self.locator_spec is not None and not isinstance(self.locator_spec, LocatorSpec):
            self.locator_spec = LocatorSpec.from_dict(self.locator_spec)
        if self.action_type in ("click", "type_text", "select") and self.locator_spec is None:
            raise ValueError(f"{self.action_type} 步骤必须带 locator_spec")
        if self.input_value is not None and not isinstance(self.input_value, str):
            raise ValueError("input_value 必须是 str 或 None")
        if self.guard is not None:
            if not isinstance(self.guard, dict):
                raise ValueError("guard 必须是 dict")
            ft = self.guard.get("forbidden_terms", [])
            if not isinstance(ft, (list, tuple)) or not all(isinstance(t, str) for t in ft):
                raise ValueError("guard.forbidden_terms 必须是字符串列表")
            if "target_visible" in self.guard and not isinstance(self.guard["target_visible"], bool):
                raise ValueError("guard.target_visible 必须是 bool")
        self.postcondition = validate_postcondition(self.postcondition)
        if isinstance(self.timeout_ms, bool) or not isinstance(self.timeout_ms, int) or self.timeout_ms <= 0:
            raise ValueError("timeout_ms 必须是正整数")

    def to_dict(self):
        return {
            "step_index": self.step_index, "action_type": self.action_type,
            "locator_spec": self.locator_spec.to_dict() if self.locator_spec is not None else None,
            "input_value": self.input_value, "guard": self.guard,
            "postcondition": self.postcondition, "timeout_ms": self.timeout_ms,
        }

    @classmethod
    def from_dict(cls, d):
        if isinstance(d, cls):
            return d
        if not isinstance(d, dict):
            raise ValueError("MacroStep 需要 dict")
        return cls(
            step_index=d["step_index"], action_type=d["action_type"],
            locator_spec=d.get("locator_spec"), input_value=d.get("input_value"),
            guard=d.get("guard"), postcondition=d.get("postcondition"),
            timeout_ms=d.get("timeout_ms", 3000),
        )


def _validate_slot_spec(name, spec):
    if not SLOT_NAME_RE.match(name):
        raise ValueError(f"非法槽位名: {name!r}")
    if not isinstance(spec, dict):
        raise ValueError("槽位规格必须是 dict")
    if spec.get("kind") not in SLOT_KINDS:
        raise ValueError(f"槽位 {name} 的 kind 必须是 {SLOT_KINDS} 之一")
    if not isinstance(spec.get("required", True), bool):
        raise ValueError(f"槽位 {name} 的 required 必须是 bool")
    return {"kind": spec["kind"], "default": spec.get("default"), "required": spec.get("required", True)}


@dataclass
class SkillMacro:
    """参数化技能宏：一次蒸馏、多次零模型回放。"""

    macro_id: str
    name: str
    version: int = 1
    slots: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    safety: dict = field(default_factory=lambda: {"forbidden_terms": [], "max_steps": 64, "requires_approval": False})

    def __post_init__(self):
        if not isinstance(self.macro_id, str) or not self.macro_id:
            raise ValueError("macro_id 必须是非空字符串")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name 必须是非空字符串")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("version 必须是 >=1 的整数")
        if not isinstance(self.slots, dict):
            raise ValueError("slots 必须是 dict")
        self.slots = {k: _validate_slot_spec(k, v) for k, v in self.slots.items()}
        if not isinstance(self.steps, (list, tuple)):
            raise ValueError("steps 必须是 list")
        self.steps = [s if isinstance(s, MacroStep) else MacroStep.from_dict(s) for s in self.steps]
        if not isinstance(self.safety, dict):
            raise ValueError("safety 必须是 dict")
        ft = self.safety.get("forbidden_terms", [])
        if not isinstance(ft, (list, tuple)) or not all(isinstance(t, str) for t in ft):
            raise ValueError("safety.forbidden_terms 必须是字符串列表")
        ms = self.safety.get("max_steps", 64)
        if isinstance(ms, bool) or not isinstance(ms, int) or ms <= 0:
            raise ValueError("safety.max_steps 必须是正整数")
        if not isinstance(self.safety.get("requires_approval", False), bool):
            raise ValueError("safety.requires_approval 必须是 bool")
        self.safety = {"forbidden_terms": list(ft), "max_steps": ms,
                       "requires_approval": self.safety.get("requires_approval", False)}

    def to_dict(self):
        return {
            "macro_id": self.macro_id, "name": self.name, "version": self.version,
            "slots": {k: dict(v) for k, v in self.slots.items()},
            "steps": [s.to_dict() for s in self.steps],
            "safety": dict(self.safety),
        }

    @classmethod
    def from_dict(cls, d):
        if isinstance(d, cls):
            return d
        if not isinstance(d, dict):
            raise ValueError("SkillMacro 需要 dict")
        return cls(
            macro_id=d["macro_id"], name=d["name"], version=d.get("version", 1),
            slots={k: dict(v) for k, v in d.get("slots", {}).items()},
            steps=[MacroStep.from_dict(s) for s in d.get("steps", [])],
            safety=dict(d.get("safety", {})),
        )
