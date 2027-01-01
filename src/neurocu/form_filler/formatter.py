"""类型与格式规则校验和转换：非法值一律 ok=False，绝不静默截断/瞎选。

支持 format_rule.type：
  enum        值必须在 allowed / control.options 中，支持 mapping 别名；找不到拒绝。
  date        接受 2027-01-01 / 2027/1/1 / 2027年1月1日 / date 对象，按 pattern 输出；
              非法日期（如 2027-02-30）直接报错。
  currency    Decimal 四舍五入到 decimals（默认 2），负数默认拒绝（allow_negative 可放开），
              thousands=True 输出千分位。
  int_range   整数闭区间 [min, max]，超范围拒绝。
  text_maxlen 超过 rule.max 或 control.max_length 拒绝（不截断）。
无 rule 时按控件角色给安全默认：check 强制布尔、combo/radio/picker 按 options 枚举、
  date 按默认日期格式、spin 必须是数字；文本类仍受 control.max_length 硬约束。
"""
from __future__ import annotations

import datetime as _dt
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Optional, Union

from .models import FormFieldControl

_DATE_PATTERNS = (
    re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$"),
    re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$"),
    re.compile(r"^(\d{4})年(\d{1,2})月(\d{1,2})日$"),
    re.compile(r"^(\d{4})\.(\d{1,2})\.(\d{1,2})$"),
)
_INT_RE = re.compile(r"^[+-]?\d+$")
_NUM_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)$")
_TRUE_WORDS = {"true", "1", "yes", "y", "是", "勾选", "开"}
_FALSE_WORDS = {"false", "0", "no", "n", "否", "取消", "关"}


def _ok(formatted) -> dict:
    return {"ok": True, "formatted": formatted, "error": None}


def _err(msg: str) -> dict:
    return {"ok": False, "formatted": None, "error": msg}


def _parse_date(value) -> Optional[_dt.date]:
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    if not isinstance(value, str):
        return None
    s = value.strip()
    for pat in _DATE_PATTERNS:
        m = pat.match(s)
        if m:
            y, mo, d = (int(g) for g in m.groups())
            try:
                return _dt.date(y, mo, d)
            except ValueError:
                return None  # 2027-02-30 之类非法日期
    return None


def _render_date(d: _dt.date, pattern: str) -> Optional[str]:
    out, i = [], 0
    tokens = {"YYYY": f"{d.year:04d}", "MM": f"{d.month:02d}", "DD": f"{d.day:02d}",
              "M": str(d.month), "D": str(d.day)}
    while i < len(pattern):
        for tok in ("YYYY", "MM", "DD", "M", "D"):
            if pattern.startswith(tok, i):
                out.append(tokens[tok])
                i += len(tok)
                break
        else:
            ch = pattern[i]
            if ch.isalpha():
                return None  # 未知占位符
            out.append(ch)
            i += 1
    return "".join(out)


def _to_bool(value) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        w = value.strip().lower()
        if w in _TRUE_WORDS:
            return True
        if w in _FALSE_WORDS:
            return False
    return None


def _check_maxlen(text: str, control: FormFieldControl, limit: Optional[int]) -> dict:
    if limit is not None and len(text) > limit:
        return _err(
            f"文本长度 {len(text)} 超过上限 {limit}，拒绝填写（不静默截断）"
        )
    return _ok(text)


def _format_enum(value, rule: dict, control: FormFieldControl) -> dict:
    mapping = rule.get("mapping") or {}
    raw = value if isinstance(value, str) else str(value)
    raw = raw.strip()
    resolved = mapping.get(raw, raw)
    allowed = rule.get("allowed")
    allowed_pool = list(allowed) if allowed else []
    options_pool = list(control.options) if control.options else []
    if not allowed_pool and not options_pool:
        return _err("enum 规则缺少 allowed 且控件无 options，拒绝瞎选")
    if allowed_pool and resolved in allowed_pool:
        if options_pool and resolved not in options_pool:
            return _err(f"值「{resolved}」不在控件实际可选项 {options_pool} 中，运行时无法选中")
        return _ok(resolved)
    if options_pool and resolved in options_pool:
        return _ok(resolved)
    pool = allowed_pool or options_pool
    return _err(f"值「{raw}」不在允许选项 {pool} 中（别名映射后仍不匹配，绝不默认选第一项）")


def _format_date(value, rule: dict) -> dict:
    d = _parse_date(value)
    if d is None:
        return _err(f"非法日期或无法解析：{value!r}（如 2027-02-30 一律拒绝）")
    pattern = rule.get("pattern") or "YYYY-MM-DD"
    out = _render_date(d, pattern)
    if out is None:
        return _err(f"不支持的日期 pattern：{pattern!r}（仅支持 YYYY/MM/DD/M/D 占位符）")
    return _ok(out)


def _format_currency(value, rule: dict) -> dict:
    if isinstance(value, bool):
        return _err("currency 不接受布尔值")
    if isinstance(value, (int, float, Decimal)):
        raw = str(value)
    elif isinstance(value, str):
        raw = value.strip().replace(",", "").replace("，", "")
        raw = raw.lstrip("￥¥$").strip()
    else:
        return _err(f"currency 不支持的类型：{type(value).__name__}")
    if not _NUM_RE.match(raw):
        return _err(f"金额无法解析为数字：{value!r}")
    try:
        amount = Decimal(raw)
    except InvalidOperation:
        return _err(f"金额无法解析为数字：{value!r}")
    if not amount.is_finite():
        return _err("金额必须是有限数值")
    if amount < 0 and not rule.get("allow_negative", False):
        return _err(f"负数金额 {amount} 校验失败（默认拒绝，可用 allow_negative 放开）")
    decimals = rule.get("decimals", 2)
    if not isinstance(decimals, int) or isinstance(decimals, bool) or not 0 <= decimals <= 8:
        return _err(f"decimals 必须是 0..8 的整数，收到 {decimals!r}")
    quant = Decimal(1).scaleb(-decimals)
    rounded = amount.quantize(quant, rounding=ROUND_HALF_UP)
    text = f"{rounded:.{decimals}f}"
    if rule.get("thousands", False):
        neg = text.startswith("-")
        body = text.lstrip("-")
        int_part, _, frac = body.partition(".")
        grouped = f"{int(int_part):,}"
        text = ("-" if neg else "") + grouped + (("." + frac) if frac else "")
    return _ok(text)


def _format_int_range(value, rule: dict) -> dict:
    if isinstance(value, bool):
        return _err("int_range 不接受布尔值")
    if isinstance(value, int):
        n = value
    elif isinstance(value, float) and value.is_integer():
        n = int(value)
    elif isinstance(value, str) and _INT_RE.match(value.strip()):
        n = int(value.strip())
    else:
        return _err(f"int_range 需要整数，收到 {value!r}")
    lo, hi = rule.get("min"), rule.get("max")
    if lo is not None and n < lo:
        return _err(f"整数 {n} 小于下限 {lo}，拒绝")
    if hi is not None and n > hi:
        return _err(f"整数 {n} 大于上限 {hi}，拒绝")
    return _ok(str(n))


def format_value(
    req_value, format_rule: Optional[dict], control: FormFieldControl
) -> dict:
    """校验并转换单个值。返回 {"ok", "formatted", "error"}。"""
    if req_value is None:
        return _err("值为空（None），拒绝填写")
    rule = dict(format_rule) if format_rule else {}
    rtype = rule.get("type")

    if rtype == "enum":
        return _format_enum(req_value, rule, control)
    if rtype == "date":
        res = _format_date(req_value, rule)
        if res["ok"]:
            return _check_maxlen(res["formatted"], control, control.max_length)
        return res
    if rtype == "currency":
        res = _format_currency(req_value, rule)
        if res["ok"]:
            return _check_maxlen(res["formatted"], control, control.max_length)
        return res
    if rtype == "int_range":
        res = _format_int_range(req_value, rule)
        if res["ok"]:
            return _check_maxlen(res["formatted"], control, control.max_length)
        return res
    if rtype == "text_maxlen":
        limit = rule.get("max", control.max_length)
        if limit is not None and control.max_length is not None:
            limit = min(limit, control.max_length)
        return _check_maxlen(str(req_value), control, limit)
    if rtype is not None:
        return _err(f"未知格式规则类型：{rtype!r}")

    # —— 无显式规则：按控件角色给安全默认 ——
    if control.role == "check":
        b = _to_bool(req_value)
        if b is None:
            return _err(f"复选框需要布尔值，收到 {req_value!r}")
        return _ok(b)
    if control.role in ("combo", "radio", "picker"):
        if control.options:
            return _format_enum(req_value, {}, control)
        return _check_maxlen(str(req_value), control, control.max_length)
    if control.role == "date":
        res = _format_date(req_value, {})
        if res["ok"]:
            return _check_maxlen(res["formatted"], control, control.max_length)
        return res
    if control.role == "spin":
        if isinstance(req_value, bool):
            return _err("spin 数字控件不接受布尔值")
        if isinstance(req_value, (int, float)):
            return _check_maxlen(str(req_value), control, control.max_length)
        if isinstance(req_value, str) and _NUM_RE.match(req_value.strip()):
            return _check_maxlen(req_value.strip(), control, control.max_length)
        return _err(f"spin 数字控件需要数字，收到 {req_value!r}")
    if isinstance(req_value, bool):
        return _err(f"文本控件不接受布尔值 {req_value!r}")
    return _check_maxlen(str(req_value), control, control.max_length)