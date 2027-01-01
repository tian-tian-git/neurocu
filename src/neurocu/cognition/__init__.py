"""NeuroCU cognition bus - pure-stdlib decision core (fire-time binder, dual-brain
router, contingency graph, TargetRef resolver).

Public API
----------
``TargetResolution``, ``resolve_target_in_elements``
``FireTimeBinder``, ``BoundAction``
``RouteDecision``, ``DualBrainRouter``
``ContingencyGraph``, ``GraphNode``, ``GraphResult``

Everything imports the frozen ``neurocu.contracts`` types read-only; nothing in
this package performs network I/O or sleeps.
"""
from __future__ import annotations


# Developer convenience: make the frozen contracts importable even when the
# caller did not export PYTHONPATH (tests set it explicitly as well).
from .resolver import (  # noqa: E402
    ALLOWED_TARGET_BY,
    TargetResolution,
    resolve_target_in_elements,
)
from .binder import BoundAction, FireTimeBinder  # noqa: E402
from .router import (  # noqa: E402
    DualBrainRouter,
    RouteDecision,
    count_named_interactive,
    extract_target_words,
    format_candidate_table,
    non_container_ratio,
)
from .contingency import ContingencyGraph, GraphNode, GraphResult  # noqa: E402

__all__ = [
    "TargetResolution", "resolve_target_in_elements", "ALLOWED_TARGET_BY",
    "FireTimeBinder", "BoundAction",
    "RouteDecision", "DualBrainRouter",
    "ContingencyGraph", "GraphNode", "GraphResult",
    "format_candidate_table", "count_named_interactive", "non_container_ratio", "extract_target_words",
]
