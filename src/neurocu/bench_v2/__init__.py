"""NeuroCU simulation sandbox package (WB-AI-R4).

Public API
----------
``SimWorld``, ``SimControl``      in-memory desktop with physical coordinate hit-testing
``SimDriver``                     MotorAction -> SimWorld (coordinate hit, never by intent)
``NeuroRuntimeSim``               closed-loop state machine (observe/route/bind/guard/execute/verify)
``SimScenario``, ``build_builtin_scenarios``   the eight falsifiable built-in tasks
``run_benchmark``                 ITT benchmark runner producing the JSON report dict
``PolicyFn``                      type alias for ``(task, packet, history_text) -> list[MotorAction]``

Only the frozen ``neurocu.contracts`` types are imported from the main tree; the
package is otherwise pure standard library (no numpy, no win32, no network).
"""
from __future__ import annotations

from typing import Any, Callable

# Developer convenience: make the frozen contracts importable without PYTHONPATH.
from neurocu.contracts import MotorAction, ScreenPacket  # noqa: E402

from .world import SimControl, SimWorld  # noqa: E402
from .driver import SimDriver  # noqa: E402
from .runtime import NeuroRuntimeSim, resolve_target_in_elements  # noqa: E402
from .scenarios import (  # noqa: E402
    OracleTargetRefPolicy,
    SimScenario,
    StalePixelBlindPolicy,
    build_builtin_scenarios,
    parse_plan_from_task,
)
from .report import (  # noqa: E402
    PROTOCOL_NAME,
    PROTOCOL_NOTE,
    render_report_markdown,
    run_benchmark,
    summarize,
    write_report,
)

# ---- protocol v2 (24 scenarios + paired arms + statistics) ----
from .stats_tests import (  # noqa: E402
    Z_95,
    compare_paired_runs,
    mcnemar_exact_p,
    wilson_ci,
)
from .scenarios_v2 import (  # noqa: E402
    ARMS,
    SUBSET_DRIFT,
    SUBSET_OTHER,
    SUBSET_STATIC,
    CachedIndexRefPolicy,
    OracleSemanticPolicy,
    StalePixelBlindPolicyV2,
    build_scenarios_v2,
    parse_plan_v2,
    subset_of,
)
from .bench_runner import (  # noqa: E402
    DISCLAIMER as BENCH2_DISCLAIMER,
    PROTOCOL_NAME_V2,
    aggregate,
    default_seeds,
    render_report_markdown as render_bench2_markdown,
    run_bench,
    run_episode,
    write_outputs,
)

#: Policy callable signature: ``(task, packet, history_text) -> list[MotorAction]``
PolicyFn = Callable[[str, ScreenPacket, str], list[MotorAction]]

__all__ = [
    "SimWorld", "SimControl", "SimDriver", "NeuroRuntimeSim",
    "SimScenario", "build_builtin_scenarios", "run_benchmark", "PolicyFn",
    "OracleTargetRefPolicy", "StalePixelBlindPolicy", "parse_plan_from_task",
    "resolve_target_in_elements",
    "summarize", "render_report_markdown", "write_report", "PROTOCOL_NAME", "PROTOCOL_NOTE",
    # v2
    "Z_95", "mcnemar_exact_p", "wilson_ci", "compare_paired_runs",
    "ARMS", "SUBSET_STATIC", "SUBSET_DRIFT", "SUBSET_OTHER",
    "OracleSemanticPolicy", "CachedIndexRefPolicy", "StalePixelBlindPolicyV2",
    "build_scenarios_v2", "parse_plan_v2", "subset_of",
    "PROTOCOL_NAME_V2", "BENCH2_DISCLAIMER",
    "run_bench", "run_episode", "aggregate", "default_seeds",
    "render_bench2_markdown", "write_outputs",
]
