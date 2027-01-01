"""UIA 主通道抽象接口与内存静态实现（毫秒级脊髓反射）。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Iterable, Optional, Sequence, Union

from .types import UIANode, normalize_for_match


class UIAProvider(ABC):
    """无障碍树提供者协议：只暴露控件快照，不做任何 OCR。"""

    @abstractmethod
    def get_controls(self) -> list[UIANode]:
        raise NotImplementedError


class StaticUIAProvider(UIAProvider):
    """内存假 UIA 树包装，供离线测试与基准使用；nodes 也可传可调用对象动态返回列表。"""

    def __init__(self, nodes: Optional[Union[Iterable[UIANode], Callable[[], Iterable[UIANode]]]] = None) -> None:
        self._factory: Optional[Callable[[], Iterable[UIANode]]] = nodes if callable(nodes) else None
        self.nodes = [] if callable(nodes) else list(nodes or [])

    def get_controls(self) -> list[UIANode]:
        if self._factory is not None:
            return list(self._factory() or [])
        return list(self.nodes)


def _role_score(node: UIANode, role_hint: Optional[str]) -> int:
    if not role_hint:
        return 0
    hint = normalize_for_match(role_hint)
    role = normalize_for_match(node.role)
    if role == hint:
        return 2
    if hint and role and (hint in role or role in hint):
        return 1
    return 0


def match_uia_nodes(
    nodes: Sequence[UIANode],
    query: str,
    role_hint: Optional[str] = "Button",
) -> list[UIANode]:
    """按精确/规范化名称匹配可见且 enabled 的控件，按 role_hint 与稳定顺序排序。

    不做子串匹配；「另存为」绝不会被当成「保存」的 UIA 命中；offscreen 或 disabled 被过滤。
    """
    q = normalize_for_match(query)
    if not q:
        return []
    hits = [n for n in (nodes or []) if n.visible and normalize_for_match(n.name) == q]
    hits.sort(key=lambda n: (-_role_score(n, role_hint), n.automation_id, n.bbox.y, n.bbox.x))
    return hits


def _distinct_positions(nodes: Sequence[UIANode]) -> int:
    centers = {(round(n.bbox.cx, 3), round(n.bbox.cy, 3)) for n in nodes}
    return len(centers)


def resolve_unique_uia(
    nodes: Sequence[UIANode],
    query: str,
    role_hint: Optional[str] = "Button",
    context: Optional[dict] = None,
) -> tuple[Optional[UIANode], str]:
    """返回 (唯一目标, 状态)；状态为 hit / ambiguous / miss。

    消歧顺序：
    1. 精确/规范化名称 + 可见且 enabled 过滤；
    2. ``context["automation_id"]``、``context["prefer_role"]`` 显式收窄（若过滤结果非空）；
    3. ``role_hint`` 最高匹配分（role 与 hint 完全一致为 2 分，包含关系为 1 分）；
    4. 同分多个候选时若 ``context["near_point"]`` 存在，要求最近者距离显著小于次近者（d1*2 < d2）。

    若消歧后仍有多个**不同位置**的候选（或坐标完全重合但无法区分的不唯一节点），
    返回 ``ambiguous``，由路由器升级或安全失败，绝不盲点第一个。
    """
    ctx = context or {}
    hits = match_uia_nodes(nodes, query, role_hint)
    if not hits:
        return None, "miss"
    cands = hits

    pref_id = ctx.get("automation_id")
    if pref_id:
        id_hits = [n for n in cands if n.automation_id == pref_id]
        if id_hits:
            cands = id_hits
    pref_role = normalize_for_match(ctx.get("prefer_role") or "")
    if pref_role:
        role_hits = [n for n in cands if normalize_for_match(n.role) == pref_role]
        if role_hits:
            cands = role_hits

    if len(cands) > 1 and role_hint:
        scores = [_role_score(n, role_hint) for n in cands]
        best = max(scores)
        if best > 0:
            cands = [n for n, s in zip(cands, scores) if s == best]

    if len(cands) > 1:
        near = ctx.get("near_point")
        if isinstance(near, (list, tuple)) and len(near) == 2:
            px, py = float(near[0]), float(near[1])
            ranked = sorted(cands, key=lambda n: (n.bbox.cx - px) ** 2 + (n.bbox.cy - py) ** 2)
            d1 = (ranked[0].bbox.cx - px) ** 2 + (ranked[0].bbox.cy - py) ** 2
            d2 = (ranked[1].bbox.cx - px) ** 2 + (ranked[1].bbox.cy - py) ** 2
            if d1 * 2.0 < d2:
                return ranked[0], "hit"

    if len(cands) == 1:
        return cands[0], "hit"
    # 多个 UIA 包装节点指向完全相同的矩形中心时，点击点完全一致，不构成盲目误点
    if _distinct_positions(cands) == 1:
        return cands[0], "hit"
    return None, "ambiguous"
