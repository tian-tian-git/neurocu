"""``ContingencyGraph`` - pre-compiled reflex branch graph with late suppression.

A graph is a dictionary of :class:`GraphNode` keyed by ``node_id`` plus an entry
id.  ``run`` walks the graph iteratively (no recursion, so a cycle can never
blow the Python stack) and applies four safety rules on every node:

1. **Depth bound.**  ``depth >= max_depth`` (default 16) stops any cycle
   (``a -> b -> a``) with ``status="max_depth_exceeded"``.
2. **Deadline before guard.**  If ``node.deadline_ms`` is set and
   ``now_ms_fn() > deadline_ms`` the node is suppressed immediately with
   ``status="suppressed_late"``; its action is NOT executed.  This is the
   "the popup has already expired while the model was thinking" rule.
3. **Deadline again after guard.**  ``guard_fn`` can be slow (it may query the
   world); the deadline is re-checked right before the action executes, so a
   guard that crosses the deadline also suppresses the action.
4. **Guard errors fail closed.**  An exception inside ``guard_fn`` returns
   ``status="guard_error"`` without executing anything.

Node semantics: ``guard_fn(context)`` truthy -> execute ``node.action`` (if any)
then, when ``is_terminal`` is False, jump to ``on_true``; falsy -> jump to
``on_false`` without executing the action.  ``is_terminal=True`` finishes with
``status="completed"`` after the action (if any); a terminal leaf
(``action=None, is_terminal=True``) simply records its node id in the context
(``context["terminal_node"]`` and ``context["result"]``).  A ``None`` next id
also ends the walk with ``completed`` (``reason="branch_end:<node>"``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from neurocu.contracts import MotorAction, MotorResult

GRAPH_STATUSES: tuple[str, ...] = (
    "completed", "suppressed_late", "max_depth_exceeded", "missing_node", "guard_error", "action_failed",
)
DEFAULT_MAX_DEPTH = 64  # C04：默认深度提高到 64，避免误杀 17 节点合法无环流程；环仍由 max_depth 截断


@dataclass
class GraphNode:
    node_id: str
    guard_fn: Callable[[dict], bool]
    action: Optional[MotorAction] = None
    on_true: Optional[str] = None
    on_false: Optional[str] = None
    deadline_ms: Optional[float] = None
    is_terminal: bool = False


@dataclass
class GraphResult:
    status: str
    visited_nodes: list[str] = field(default_factory=list)
    executed_count: int = 0
    last_action_result: Optional[MotorResult] = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "visited_nodes": list(self.visited_nodes),
            "executed_count": int(self.executed_count),
            "last_action_result": (
                self.last_action_result.to_summary() if isinstance(self.last_action_result, MotorResult) else None
            ),
            "reason": self.reason,
        }


class ContingencyGraph:
    """Compile once, run many times with injected clock and executor."""

    def __init__(self, max_depth: int = DEFAULT_MAX_DEPTH) -> None:
        if int(max_depth) < 0:
            raise ValueError("max_depth must be >= 0")
        self.max_depth = int(max_depth)
        self.nodes: dict[str, GraphNode] = {}
        self.entry_id: str | None = None

    # ------------------------------------------------------------------ compile
    def compile_graph(self, nodes: list[GraphNode], entry_id: str) -> None:
        """Validate and store ``nodes`` under ``entry_id``.

        Raises ``TypeError`` for non-``GraphNode`` items, ``ValueError`` for
        duplicate ids, a missing entry id, or an obvious self-loop
        (``on_true``/``on_false`` pointing at the node itself).  Longer cycles
        (``a -> b -> a``) are allowed at compile time and bounded at run time by
        ``max_depth``.
        """
        if not isinstance(nodes, (list, tuple)) or not nodes:
            raise ValueError("nodes must be a non-empty list of GraphNode")
        table: dict[str, GraphNode] = {}
        for n in nodes:
            if not isinstance(n, GraphNode):
                raise TypeError(f"expected GraphNode, got {type(n).__name__}")
            nid = str(n.node_id or "")
            if not nid:
                raise ValueError("node_id must be a non-empty string")
            if nid in table:
                raise ValueError(f"duplicate node_id: {nid}")
            if not callable(n.guard_fn):
                raise TypeError(f"node {nid}: guard_fn must be callable")
            table[nid] = n
        if entry_id not in table:
            raise ValueError(f"entry_id {entry_id!r} not found in nodes")
        for nid, n in table.items():
            for nxt in (n.on_true, n.on_false):
                if nxt is not None and nxt == nid:
                    raise ValueError(f"self_loop_detected: {nid} -> {nid}")
        self.nodes = table
        self.entry_id = str(entry_id)

    # ------------------------------------------------------------------ run
    def run(
        self,
        context: dict,
        now_ms_fn: Callable[[], float],
        execute_action_fn: Callable[[MotorAction], MotorResult],
        entry_id: str | None = None,
    ) -> GraphResult:
        """Walk the graph from ``entry_id`` (defaults to the compiled entry)."""
        if context is None:
            context = {}
        start = entry_id if entry_id is not None else self.entry_id
        visited: list[str] = []
        executed = 0
        last_result: MotorResult | None = None

        if start is None or start not in self.nodes:
            return GraphResult("missing_node", visited, executed, last_result, f"entry_not_found:{start}")

        current: str | None = start
        depth = 0
        while current is not None:
            if depth >= self.max_depth:
                return GraphResult("max_depth_exceeded", visited, executed, last_result,
                                   f"depth_limit:{self.max_depth}")
            node = self.nodes.get(current)
            if node is None:
                return GraphResult("missing_node", visited, executed, last_result, f"node_not_found:{current}")

            visited.append(node.node_id)
            depth += 1

            # The clock is consulted on every visited node (audit-friendly, and the
            # deadline below is always evaluated against a fresh reading).
            now = now_ms_fn()

            # Rule 2: deadline before the guard runs.
            if node.deadline_ms is not None and now > node.deadline_ms:
                return GraphResult("suppressed_late", visited, executed, last_result,
                                   f"deadline_expired_before_guard:{node.node_id}")

            # Rule 4: guard errors fail closed.
            try:
                guard_ok = bool(node.guard_fn(context))
            except Exception as exc:  # noqa: BLE001 - fail closed, never execute
                return GraphResult("guard_error", visited, executed, last_result,
                                   f"guard_exception:{node.node_id}:{type(exc).__name__}:{exc}")

            next_id: str | None = node.on_true if guard_ok else node.on_false

            if guard_ok and node.action is not None:
                # Rule 3: deadline re-check after the (possibly slow) guard.
                if node.deadline_ms is not None and now_ms_fn() > node.deadline_ms:
                    return GraphResult("suppressed_late", visited, executed, last_result,
                                       f"deadline_expired_after_guard:{node.node_id}")
                result = execute_action_fn(node.action)
                if result is None or not hasattr(result, "ok"):
                    return GraphResult("action_failed", visited, executed, last_result,
                                       f"invalid_action_result:{node.node_id}")
                last_result = result
                if not result.ok:
                    return GraphResult("action_failed", visited, executed, last_result,
                                       f"action_failed:{node.node_id}:{getattr(result, 'verdict', 'unknown')}")
                executed += 1

            if node.is_terminal:
                context["terminal_node"] = node.node_id
                context["result"] = node.node_id
                return GraphResult("completed", visited, executed, last_result, f"terminal:{node.node_id}")

            if next_id is None:
                return GraphResult("completed", visited, executed, last_result, f"branch_end:{node.node_id}")
            current = next_id

        return GraphResult("completed", visited, executed, last_result, "completed")
