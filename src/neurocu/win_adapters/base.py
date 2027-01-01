# -*- coding: utf-8 -*-
"""win_adapters.base —— 适配器基类、内存元素视图与确定性角色定位纯函数。

主树兼容（只读核对过 neurocu.contracts / proprio.uia_win 真实字段）：
- 主树 ``UIElement`` 字段为 index/name/control_type/bbox(BBox x,y,w,h)/
  automation_id/class_name/is_enabled/is_offscreen/hwnd/runtime_id/
  parent_chain/patterns；本模块用 ``getattr`` 宽松读取，同时支持：
  * dict 模拟元素（键 name/control_type/automation_id/bbox/enabled，
    bbox 为 (left, top, right, bottom) 四元组）；
  * 简单 dataclass 模拟元素（同名字段）；
  * 主树真实 UIElement（bbox 为 BBox 对象，用 x/y/w/h 换算 right/bottom，
    is_enabled 对应 enabled，is_offscreen=True 的元素保守跳过）。
- 不强依赖构造主树 MotorAction；步骤统一用本包 types.PlanStep。

``resolve_role_point`` 确定性契约（100% 可复现）：
1. 仅考虑 enabled=True 且 bbox 宽高均 >0（面积 >0）的元素；
2. 按 role_candidates 列表优先级顺序取第一个有命中的规则；
3. 规则内所有非空过滤条件同时满足才命中：name_contains 子串任一命中
   （大小写不敏感、去空白）、automation_id_in 精确相等、
   control_type_in 精确相等；全空规则视为无效（不命中任何元素）；
4. 命中集合中取 bbox 面积最小者（最精确叶子优先）；面积相等按传入
   列表顺序取先者；
5. 返回 ((left+right)/2.0, (top+bottom)/2.0) 与命中规则说明字符串；
   找不到返回 (None, "unresolved:<role_label>")。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .types import PlanBundle, PlanStep


@dataclass
class WindowElementView:
    """轻量内存元素视图（测试可用 dict / 本 dataclass / 主树 UIElement）。"""

    name: str
    control_type: str
    automation_id: str = ""
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    enabled: bool = True


def _get_field(el: Any, *names: str, default: Any = None) -> Any:
    """dict 键或对象属性宽松读取（依次尝试候选名）。"""
    for n in names:
        if isinstance(el, dict):
            if n in el:
                return el[n]
        else:
            v = getattr(el, n, None)
            if v is not None:
                return v
    return default


def _extract_bbox(el: Any) -> Optional[tuple[float, float, float, float]]:
    """返回 (left, top, right, bottom) 浮点四元组；无法解析返回 None。

    支持：四元组/四元列表 (l,t,r,b)；主树 BBox 对象（x,y,w,h 属性）；
    dict {"left","top","right","bottom"} 或 {"x","y","w","h"}。
    """
    box = _get_field(el, "bbox")
    if box is None:
        return None
    if isinstance(box, (list, tuple)) and len(box) == 4:
        try:
            l, t, r, b = (float(v) for v in box)
        except (TypeError, ValueError):
            return None
        return (l, t, r, b)
    if isinstance(box, dict):
        if all(k in box for k in ("left", "top", "right", "bottom")):
            try:
                return tuple(float(box[k]) for k in ("left", "top", "right", "bottom"))  # type: ignore[return-value]
            except (TypeError, ValueError):
                return None
        if all(k in box for k in ("x", "y", "w", "h")):
            try:
                x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
            except (TypeError, ValueError):
                return None
            return (x, y, x + w, y + h)
        return None
    # 主树 BBox：x/y/w/h 属性
    x = getattr(box, "x", None)
    y = getattr(box, "y", None)
    w = getattr(box, "w", None)
    h = getattr(box, "h", None)
    if x is not None and y is not None and w is not None and h is not None:
        try:
            fx, fy, fw, fh = float(x), float(y), float(w), float(h)
        except (TypeError, ValueError):
            return None
        return (fx, fy, fx + fw, fy + fh)
    return None


def _norm_name(value: Any) -> str:
    """大小写不敏感 + 去全部空白（含全角空格）。"""
    return "".join(str(value or "").split()).casefold()


def _rule_matches(el: Any, rule: dict) -> bool:
    name_f = rule.get("name_contains") or []
    aid_f = rule.get("automation_id_in") or []
    ct_f = rule.get("control_type_in") or []
    if not name_f and not aid_f and not ct_f:
        return False  # 全空规则无效，绝不匹配一切
    if name_f:
        nm = _norm_name(_get_field(el, "name", default=""))
        if not any(_norm_name(k) and _norm_name(k) in nm for k in name_f):
            return False
    if aid_f:
        aid = str(_get_field(el, "automation_id", default="") or "")
        if aid not in [str(a) for a in aid_f]:
            return False
    if ct_f:
        ct = str(_get_field(el, "control_type", default="") or "")
        if ct not in [str(c) for c in ct_f]:
            return False
    return True


def _rule_desc(idx: int, rule: dict) -> str:
    parts: list[str] = []
    if rule.get("name_contains"):
        parts.append("name_contains=" + "|".join(str(x) for x in rule["name_contains"]))
    if rule.get("automation_id_in"):
        parts.append("automation_id_in=" + "|".join(str(x) for x in rule["automation_id_in"]))
    if rule.get("control_type_in"):
        parts.append("control_type_in=" + "|".join(str(x) for x in rule["control_type_in"]))
    return f"rule#{idx + 1}({';'.join(parts)})"


def resolve_role_point(
    elements: Optional[list],
    role_candidates: list[dict],
    role_label: str = "role",
) -> tuple[Optional[tuple[float, float]], str]:
    """在内存元素列表中按候选规则优先级解析角色控件中心坐标。

    返回 (point_or_None, reason)；未命中 reason = "unresolved:<role_label>"。
    命中时 reason 为 "matched:<role_label>:<规则说明>:area=<面积>"。
    """
    els = list(elements or [])
    # 预筛：enabled=True、非 offscreen、bbox 宽高 >0
    usable: list[tuple[int, Any, tuple[float, float, float, float]]] = []
    for i, el in enumerate(els):
        if el is None:
            continue
        enabled = _get_field(el, "enabled", "is_enabled", default=True)
        if not bool(enabled):
            continue
        offscreen = _get_field(el, "is_offscreen", default=False)
        if bool(offscreen):
            continue
        box = _extract_bbox(el)
        if box is None:
            continue
        l, t, r, b = box
        w, h = r - l, b - t
        if w <= 0 or h <= 0:
            continue  # 零/负面积不可点击，直接跳过
        usable.append((i, el, box))
    for idx, rule in enumerate(role_candidates or []):
        if not isinstance(rule, dict):
            continue
        hits = [(i, el, box) for (i, el, box) in usable if _rule_matches(el, rule)]
        if not hits:
            continue
        # 面积最小优先；面积相等按传入顺序取先者（min 稳定）
        best = min(hits, key=lambda t: (t[2][2] - t[2][0]) * (t[2][3] - t[2][1]))
        _, _, (l, t, r, b) = best
        area = (r - l) * (b - t)
        point = ((l + r) / 2.0, (t + b) / 2.0)
        return point, f"matched:{role_label}:{_rule_desc(idx, rule)}:area={area:g}"
    return None, f"unresolved:{role_label}"


class BaseAdapter:
    """适配器基类：白名单意图分发 + fail-closed 安全兜底。

    子类契约：
    - ``APP_KEY``：应用键；``SUPPORTED_INTENTS``：意图白名单（frozenset）；
    - ``DANGEROUS_KEYWORDS``：意图/参数文本中出现即整包拒绝的危险关键词；
    - 每个白名单意图实现 ``_intent_<name>(params, elements, allow_risky)``
      返回 PlanBundle；参数不合法时返回 forbidden_blocked 包（不抛异常）。
    - ``build_plan`` 对任何不在白名单的意图一律返回
      ``forbidden_blocked=True, steps=[]`` 并记 warnings，绝不瞎拼动作。
    """

    APP_KEY: str = ""
    SUPPORTED_INTENTS: frozenset[str] = frozenset()
    DANGEROUS_KEYWORDS: tuple[str, ...] = ("删除系统", "格式化")

    def build_plan(
        self,
        intent: str,
        params: Optional[dict] = None,
        elements: Optional[list] = None,
        allow_risky: bool = False,
    ) -> PlanBundle:
        p = dict(params or {})
        if not isinstance(intent, str) or not intent:
            return self._blocked(str(intent), p, "意图必须为非空字符串")
        # 危险关键词前置检查：intent 与所有字符串参数值
        scan_texts = [intent] + [v for v in p.values() if isinstance(v, str)]
        for text in scan_texts:
            low = text.casefold()
            for kw in self.DANGEROUS_KEYWORDS:
                if kw.casefold() in low:
                    return self._blocked(intent, p, f"意图或参数含危险关键词「{kw}」，整包拒绝")
        if intent not in self.SUPPORTED_INTENTS:
            return self._blocked(
                intent, p,
                f"意图「{intent}」不在 {self.APP_KEY} 支持白名单 {sorted(self.SUPPORTED_INTENTS)} 内，fail-closed 拒绝",
            )
        handler = getattr(self, "_intent_" + intent, None)
        if handler is None:
            return self._blocked(intent, p, f"意图「{intent}」缺少实现，fail-closed 拒绝")
        try:
            bundle = handler(p, list(elements or []), bool(allow_risky))
        except (TypeError, ValueError, KeyError) as exc:
            return self._blocked(intent, p, f"参数校验失败：{exc}")
        if not isinstance(bundle, PlanBundle):
            return self._blocked(intent, p, "内部错误：处理器未返回 PlanBundle")
        return bundle

    def _blocked(self, intent: str, params: dict, reason: str) -> PlanBundle:
        return PlanBundle(
            app_key=self.APP_KEY,
            intent=intent,
            goal_summary=f"拒绝生成计划：{reason}",
            steps=[],
            warnings=[reason],
            forbidden_blocked=True,
            meta={"blocked_reason": reason},
        )

    # ---- 子类共用小工具 -------------------------------------------------
    @staticmethod
    def _require_str(params: dict, key: str, *, max_len: Optional[int] = None,
                     min_len: int = 1) -> str:
        v = params.get(key)
        if not isinstance(v, str):
            raise ValueError(f"参数 {key} 必填且必须为字符串")
        if len(v) < min_len or not v.strip():
            raise ValueError(f"参数 {key} 不能为空/纯空白")
        if max_len is not None and len(v) > max_len:
            raise ValueError(f"参数 {key} 长度 {len(v)} 超过上限 {max_len}")
        return v

    @staticmethod
    def _seq_steps(steps: list[PlanStep]) -> list[PlanStep]:
        """校验 seq 从 1 连续递增（构造辅助断言）。"""
        for i, s in enumerate(steps, start=1):
            if s.seq != i:
                raise ValueError(f"step seq broken at {i}: {s.seq}")
        return steps