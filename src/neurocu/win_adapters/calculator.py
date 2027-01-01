# -*- coding: utf-8 -*-
"""win_adapters.calculator —— 计算器语义适配器（AST 白名单防注入，绝不执行）。

意图白名单：eval_arithmetic / clear。

``eval_arithmetic`` 安全契约（严禁任何运行时求值函数）：
1. expr 必填字符串，长度 ≤120；先把 × → *、÷ → / 清洗为标准运算符；
2. 字符白名单：仅 0-9 . + - * / ( ) % 与空白；任何其他字符（字母、
   下划线、引号、分号、冒号、方括号、花括号、^、! 等）直接整包拒绝；
3. ``ast.parse(expr, mode="eval")`` 后逐节点白名单校验：仅允许
   Expression / BinOp / UnaryOp / Constant(int|float，拒绝 bool) /
   Add / Sub / Mult / Div / Mod / UAdd / USub；出现 Call / Name /
   Attribute / Subscript / Pow / 比较 / 布尔运算等任何其他节点一律拒绝
   （因此 ``1**2`` 乘方被 Pow 节点拦截，``__import__('os')`` 被字符白名单
   与 Call/Name 双重拦截）；
4. 括号配对由 ast.parse 语法层校验，另做显式配对预检（fail-fast）；
5. 求值用本地纯 Python 递归遍历白名单 AST（自写四则运算，无任何动态
   求值内建）；除零 / 非有限结果拒绝；浮点结果 round(..., 8) 去尾零；
6. ``expected_result`` 写入 ``meta``（数值）与 verify_text 的
   ``expect_hint``（"计算结果区应显示数值 " + 格式化字符串）。

步骤固定顺序：type_text(清洗后表达式) → press_key ("enter",) →
verify_text(结果回读)。``clear`` 生成 press_key ("esc",)。
白名单外意图（如 open_standard）一律 fail-closed。
"""
from __future__ import annotations

import ast
import math
from typing import Any, Optional

from .base import BaseAdapter
from .types import PlanBundle, PlanStep

MAX_EXPR_LEN = 120

#: 清洗后允许的字符白名单（空白在解析前剔除）。
_ALLOWED_CHARS = frozenset("0123456789.+-*/()%")

#: AST 节点白名单：节点类型 -> 允许的额外约束在 _validate_node 内。
_ALLOWED_NODE_TYPES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.UAdd, ast.USub,
)


class ArithmeticError_(ValueError):
    """安全算术校验/求值失败（内部使用；对外统一转为 fail-closed 包）。"""


def _clean_expr(expr: str) -> str:
    """× → *、÷ → /，剔除全部空白；返回清洗后表达式。"""
    out = expr.replace("×", "*").replace("÷", "/")
    return "".join(ch for ch in out if not ch.isspace())


def _check_charset(expr: str) -> None:
    for ch in expr:
        if ch not in _ALLOWED_CHARS:
            raise ArithmeticError_(f"表达式含白名单外字符 {ch!r}")


def _check_parens(expr: str) -> None:
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ArithmeticError_("括号不配对：出现多余右括号")
    if depth != 0:
        raise ArithmeticError_("括号不配对：左括号未闭合")


def _validate_node(node: ast.AST) -> None:
    """递归白名单校验：任何白名单外节点立即拒绝。"""
    if not isinstance(node, _ALLOWED_NODE_TYPES):
        raise ArithmeticError_(f"AST 节点 {type(node).__name__} 不在白名单内")
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ArithmeticError_("常量仅允许 int/float（拒绝 bool/str 等）")
        if not math.isfinite(node.value):
            raise ArithmeticError_("常量必须有限")
        if isinstance(node.value, int) and abs(node.value) > 10**15:
            raise ArithmeticError_("整数常量过大")
    for child in ast.iter_child_nodes(node):
        _validate_node(child)


def _eval_node(node: ast.AST) -> float:
    """纯本地四则求值：只处理已通过白名单校验的节点，无任何动态求值。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ArithmeticError_("除数为零")
            return left / right
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ArithmeticError_("取模除数为零")
            return left % right
        raise ArithmeticError_(f"运算符 {type(node.op).__name__} 不在白名单内")
    raise ArithmeticError_(f"节点 {type(node).__name__} 不可求值")


def _format_result(value: float) -> str:
    """round(...,8) 去尾零；整数值输出无小数点形式。"""
    r = round(value, 8)
    if r == int(r) and abs(r) < 1e16:
        return str(int(r))
    s = f"{r:.8f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-") else "0"


def safe_eval_arithmetic(expr: str) -> tuple[str, float, str]:
    """校验并本地求值安全四则表达式。

    返回 (清洗后表达式, expected_result 数值, 格式化字符串)。
    任何不合法输入抛 ArithmeticError_（由适配器转为 fail-closed 包）。
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ArithmeticError_("expr 必填且必须为非空字符串")
    if len(expr) > MAX_EXPR_LEN:
        raise ArithmeticError_(f"expr 长度 {len(expr)} 超过上限 {MAX_EXPR_LEN}")
    cleaned = _clean_expr(expr)
    if not cleaned:
        raise ArithmeticError_("表达式清洗后为空")
    _check_charset(cleaned)
    _check_parens(cleaned)
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ArithmeticError_(f"表达式语法非法：{exc.msg}") from exc
    _validate_node(tree)
    value = _eval_node(tree)
    if not math.isfinite(value):
        raise ArithmeticError_("结果非有限数值")
    value = round(value, 8)  # 去浮点尾差（0.30000000000000004 → 0.3）
    return cleaned, value, _format_result(value)


class CalculatorAdapter(BaseAdapter):
    """计算器适配器。"""

    APP_KEY = "calculator"
    SUPPORTED_INTENTS = frozenset({"eval_arithmetic", "clear"})
    DANGEROUS_KEYWORDS = ("删除系统", "格式化")

    def _intent_eval_arithmetic(self, params: dict, elements: list, allow_risky: bool) -> PlanBundle:
        expr = params.get("expr")
        try:
            cleaned, value, formatted = safe_eval_arithmetic(expr)
        except ArithmeticError_ as exc:
            return self._blocked("eval_arithmetic", params, f"算术表达式安全校验失败：{exc}")
        steps = [
            PlanStep(seq=1, kind="type_text", target_role="edit.expression", text=cleaned,
                     expect_hint="表达式输入区显示 " + cleaned),
            PlanStep(seq=2, kind="press_key", target_role="button.equals", keys=("enter",),
                     expect_hint="触发求值"),
            PlanStep(seq=3, kind="verify_text", target_role="text.result",
                     expect_hint="计算结果区应显示数值 " + formatted),
        ]
        return PlanBundle(
            app_key=self.APP_KEY, intent="eval_arithmetic",
            goal_summary="在计算器中输入安全四则表达式并求值",
            steps=self._seq_steps(steps),
            meta={"expected_result": value, "expected_result_str": formatted,
                  "cleaned_expr": cleaned},
        )

    def _intent_clear(self, params: dict, elements: list, allow_risky: bool) -> PlanBundle:
        steps = [
            PlanStep(seq=1, kind="press_key", target_role="button.clear", keys=("esc",),
                     expect_hint="计算器当前输入清空"),
            PlanStep(seq=2, kind="verify_text", target_role="text.result",
                     expect_hint="显示区归零"),
        ]
        return PlanBundle(
            app_key=self.APP_KEY, intent="clear",
            goal_summary="清空计算器当前输入（Esc）",
            steps=self._seq_steps(steps),
        )