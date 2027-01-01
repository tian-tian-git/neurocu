"""skill_distiller.slots — 参数槽位抽取与泛化。

核心边界（本模块最容易出 bug 的地方，有专项测试兜底）：
- 只扫描「操作参数值」：type_text / select 步骤的 input_value。
- postcondition 文本只做「已确认槽位值」的替换，绝不从中自动发现新槽位
  （否则「已保存」这类界面反馈文本会被误泛化）。
- 界面锚点文本（target.name、ancestors 的 name/automation_id）永远不扫描、
  永远不替换：按钮名「保存」「另存为」绝不进槽位。
- 显式 hint 的值必须至少在一个 input_value 中出现才生效；只出现在界面
  锚点或 postcondition 里的 hint 会被拒绝并记入 ignored_hints。
"""
from __future__ import annotations

import re

from .schema import (
    DATE_DAY_RE, DATE_MONTH_RE, TraceStep, slot_refs,
)

# 自动识别模式（只作用于 input_value）。
# 用 ASCII 字母数字环视代替 \b：中文字符在 Unicode 下属于 \w，\b 会在中文相邻处失效。
FILENAME_RE = re.compile(r"[A-Za-z0-9_\-\u4e00-\u9fff][A-Za-z0-9_.\-\u4e00-\u9fff]*\.(?:pdf|xlsx|xls|csv|docx|doc|txt|png|jpg|jpeg|zip|json|md)(?![A-Za-z0-9])", re.IGNORECASE)
ID_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2,}(?:-[A-Za-z0-9]+){2,}(?![A-Za-z0-9])")
INT_RE = re.compile(r"(?<![A-Za-z0-9_.\-])\d+(?![A-Za-z0-9_.\-])")
PURE_INT_RE = re.compile(r"^-?\d+$")
TOKEN_DATE_RE = re.compile(r"(?<![A-Za-z0-9])\d{4}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?(?![0-9\-])")

# 可抽取参数的动作类型（hotkey 的 "ctrl+s" 是固定操作，不是业务参数）。
PARAM_ACTIONS = ("type_text", "select")


def infer_kind(value: str) -> str:
    """按值形态推断槽位类型。"""
    if DATE_MONTH_RE.match(value) or DATE_DAY_RE.match(value):
        return "date"
    if FILENAME_RE.fullmatch(value):
        return "filename"
    if PURE_INT_RE.match(value):
        return "int"
    return "text"


def is_generalized_name(name: str, slot_values=()) -> bool:
    """判断锚点文本是否携带易变业务值（日期/文件名/编号/纯数字/已知槽位值）。

    携带易变值的 name 不适合固化为 role_and_name 锚点。
    """
    if not name:
        return True
    for v in slot_values:
        if v and v in name:
            return True
    stripped = name.strip()
    if (DATE_MONTH_RE.match(stripped) or DATE_DAY_RE.match(stripped)
            or PURE_INT_RE.match(stripped) or FILENAME_RE.fullmatch(stripped)
            or ID_RE.fullmatch(stripped)):
        return True
    if TOKEN_DATE_RE.search(name) or FILENAME_RE.search(name):
        return True
    return False


def _auto_candidates(text: str):
    """从 input_value 中自动发现可泛化值，返回 [(value, kind)]，长值优先、去重叠。"""
    stripped = text.strip()
    whole_kind = None
    if DATE_MONTH_RE.match(stripped) or DATE_DAY_RE.match(stripped):
        whole_kind = "date"
    elif FILENAME_RE.fullmatch(stripped):
        whole_kind = "filename"
    elif PURE_INT_RE.match(stripped):
        whole_kind = "int"
    elif ID_RE.fullmatch(stripped):
        whole_kind = "text"
    if whole_kind is not None:
        return [(stripped, whole_kind)]

    spans = []
    for regex, kind in ((TOKEN_DATE_RE, "date"), (FILENAME_RE, "filename"), (ID_RE, "text"), (INT_RE, "int")):
        for m in regex.finditer(text):
            spans.append((m.start(), m.end(), m.group(0), kind))
    # 长值优先；重叠时保留先占位的（日期/文件名先于裸数字扫描）。
    spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    taken = []
    out = []
    for start, end, value, kind in spans:
        if any(not (end <= a or start >= b) for a, b in taken):
            continue
        taken.append((start, end))
        out.append((value, kind))
    return out


def extract_slots(traces, known_slot_hints=None):
    """从成功轨迹抽取槽位。

    返回:
        {
          "slots": {name: {"kind", "default", "required": True}},
          "values": {name: 原始值},
          "ignored_hints": {name: 值},  # 未在任何 input_value 中出现的 hint
        }
    """
    steps = [t if isinstance(t, TraceStep) else TraceStep.from_dict(t) for t in traces]
    inputs = [s.input_value for s in steps
              if s.action_type in PARAM_ACTIONS and isinstance(s.input_value, str) and s.input_value]

    slots, values, ignored = {}, {}, {}
    hint_items = sorted((known_slot_hints or {}).items(), key=lambda kv: (-len(kv[1]), kv[0]))
    for name, value in hint_items:
        if not isinstance(value, str) or not value:
            ignored[name] = value
            continue
        if any(value in text for text in inputs):
            slots[name] = {"kind": infer_kind(value), "default": value, "required": True}
            values[name] = value
        else:
            # 红线：hint 值不在任何操作参数里（只出现在按钮名/反馈文本中）→ 拒绝。
            ignored[name] = value

    auto_counter = {}
    for text in inputs:
        for value, kind in _auto_candidates(text):
            if value in values.values():
                continue
            overlap = False
            for hv_name, hv in values.items():
                if kind == "int" and slots[hv_name]["kind"] == "int":
                    continue  # 两个独立整数（42 与 424）各自成槽，不因字面包含而吞并。
                if value in hv or hv in value:
                    # 与已有槽位值重叠（如 INV-2027-001 已覆盖 2027-01）→ 不重复建槽。
                    overlap = True
                    break
            if overlap:
                continue
            base = {"date": "date_param", "filename": "file_param", "int": "num_param", "text": "id_param"}[kind]
            auto_counter[base] = auto_counter.get(base, 0) + 1
            name = f"{base}_{auto_counter[base]}"
            while name in slots:
                auto_counter[base] += 1
                name = f"{base}_{auto_counter[base]}"
            slots[name] = {"kind": kind, "default": value, "required": True}
            values[name] = value

    return {"slots": slots, "values": values, "ignored_hints": ignored}


def parameterize_text(text, value_to_slot):
    """把文本中出现的槽位原始值替换为 ${slot_name}；长值优先，避免子串误替换。

    只允许用于 input_value 与 postcondition 文本，调用方负责保证不传入锚点文本。
    """
    if not isinstance(text, str) or not text or not value_to_slot:
        return text
    out = text
    for value in sorted(value_to_slot, key=len, reverse=True):
        if value and value in out:
            out = out.replace(value, "${" + value_to_slot[value] + "}")
    return out


def parameterize_postcondition(cond, value_to_slot):
    """对 postcondition 的文本字段做槽位替换（不新增槽位、不碰 kind）。"""
    if cond is None:
        return None
    out = dict(cond)
    for field in ("text", "expected"):
        if isinstance(out.get(field), str):
            out[field] = parameterize_text(out[field], value_to_slot)
    return out


def bind_text(text, resolved):
    """回放时用实际槽位值回填 ${slot_name}；引用未解析槽位则抛 KeyError。"""
    if not isinstance(text, str):
        return text

    def _sub(m):
        name = m.group(1)
        if name not in resolved:
            raise KeyError(f"未解析的槽位引用: ${{{name}}}")
        return str(resolved[name])

    from .schema import SLOT_REF_RE
    return SLOT_REF_RE.sub(_sub, text)


def bind_postcondition(cond, resolved):
    if cond is None:
        return None
    out = dict(cond)
    for field in ("text", "expected"):
        if isinstance(out.get(field), str):
            out[field] = bind_text(out[field], resolved)
    return out


def macro_slot_refs(macro):
    """收集宏中全部槽位引用名（用于完整性校验）。"""
    refs = []
    for step in macro.steps:
        for name in slot_refs(step.input_value):
            if name not in refs:
                refs.append(name)
        cond = step.postcondition or {}
        for field in ("text", "expected"):
            for name in slot_refs(cond.get(field)):
                if name not in refs:
                    refs.append(name)
    return refs
