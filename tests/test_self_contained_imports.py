# -*- coding: utf-8 -*-
"""证明 NeuroCU 主树自包含：所有公共模块与类均来自主树 src/neurocu，无外部交付目录残留依赖。"""
from __future__ import annotations

import importlib
import inspect
import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC_NEUROCU = (_ROOT / "src" / "neurocu").resolve()

MODULES_UNDER_TEST = [
    "neurocu",
    "neurocu.contracts",
    "neurocu.chunks_reflex",
    "neurocu.chunks_reflex.predictor",
    "neurocu.chunks_reflex.chunks",
    "neurocu.chunks_reflex.reflex",
    "neurocu.chunks_reflex.saccade",
    "neurocu.model_io",
    "neurocu.model_io.action_clean",
    "neurocu.model_io.client",
    "neurocu.model_io.heuristic_planner",
    "neurocu.model_io.prompt_builder",
    "neurocu.model_io.stream_parser",
    "neurocu.safety",
    "neurocu.stagnation_guard",
    "neurocu.stagnation_guard.guard",
    "neurocu.stagnation_guard.fingerprints",
    "neurocu.working_memory",
    "neurocu.working_memory.types",
    "neurocu.working_memory.store",
    "neurocu.working_memory.retrieval",
    "neurocu.cognitive_loop",
    "neurocu.cognitive_loop.types",
    "neurocu.cognitive_loop.orchestrator",
    "neurocu.cognitive_loop.planners",
    "neurocu.hud_bridge",
    "neurocu.win_adapters",
    "neurocu.win_adapters.types",
    "neurocu.win_adapters.base",
    "neurocu.win_adapters.notepad",
    "neurocu.win_adapters.calculator",
    "neurocu.win_adapters.explorer",
    "neurocu.win_adapters.registry",
    "neurocu.safety.approval",
    "neurocu.safety.forbidden",
    "neurocu.safety.gate",
    "neurocu.safety.injection",
    "neurocu.safety.roi_hash",
    "neurocu.providers",
    "neurocu.providers.anthropic_adapter",
    "neurocu.providers.coord_spaces",
    "neurocu.providers.gemini_adapter",
    "neurocu.providers.openai_adapter",
    "neurocu.providers.oss_vlm_adapter",
    "neurocu.cognition",
    "neurocu.cognition.binder",
    "neurocu.cognition.contingency",
    "neurocu.cognition.resolver",
    "neurocu.cognition.router",
    "neurocu.telemetry",
    "neurocu.telemetry.compressor",
    "neurocu.telemetry.ledger",
    "neurocu.telemetry.recorder",
    "neurocu.telemetry.replay",
    "neurocu.tracking",
    "neurocu.tracking.geometry",
    "neurocu.tracking.hungarian",
    "neurocu.tracking.multimon",
    "neurocu.tracking.tracker",
    "neurocu.proprio",
    "neurocu.drivers",
    "neurocu.vision",
    "neurocu.runtime",
    "neurocu.cli",
    "neurocu.ocr",
    "neurocu.ocr.grounding",
    "neurocu.browser_cdp",
    "neurocu.browser_cdp.ws_client",
    "neurocu.browser_cdp.cdp_client",
    "neurocu.browser_cdp.locator",
    "neurocu.browser_cdp.fusion",
    "neurocu.browser_cdp.browser_session",
    "neurocu.recovery",
    "neurocu.skill_distiller",
    "neurocu.idempotent_exec",
    "neurocu.hybrid_router",
    "neurocu.workspace_layout",
    "neurocu.form_filler",
    "neurocu.text_guard",
    "neurocu.text_guard.models",
    "neurocu.text_guard.engine",
    "neurocu.drivers.adaptive_input",
    "neurocu.pipeline_demo",
    "neurocu.recovery.engine",
    "neurocu.recovery.types",
    "neurocu.idempotent_exec.engine",
    "neurocu.idempotent_exec.types",
    "neurocu.hybrid_router.router",
    "neurocu.hybrid_router.ocr_provider",
    "neurocu.hybrid_router.uia_provider",
    "neurocu.workspace_layout.engine",
    "neurocu.workspace_layout.models",
    "neurocu.form_filler.planner",
    "neurocu.form_filler.matcher",
    "neurocu.form_filler.formatter",
    "neurocu.sim",
    "neurocu.bench_v2",
    "neurocu.bench_v2.run",
    "neurocu.bench_v2.bench_runner",
    "neurocu.dpi",
    "neurocu.process_launch",
]

PUBLIC_SYMBOLS = [
    ("neurocu.chunks_reflex", "PredictiveVerifier"),
    ("neurocu.chunks_reflex", "SkillChunkLibrary"),
    ("neurocu.chunks_reflex", "ReflexLibrary"),
    ("neurocu.chunks_reflex", "SaccadicGate"),
    ("neurocu.model_io", "parse_stream_actions"),
    ("neurocu.model_io", "build_text_brain_messages"),
    ("neurocu.model_io", "LocalHeuristicPlanner"),
    ("neurocu.model_io", "OpenAICompatStreamClient"),
    ("neurocu.safety", "SecurityGate"),
    ("neurocu.cognitive_loop", "CognitiveOrchestrator"),
    ("neurocu.cognitive_loop", "CognitiveConfig"),
    ("neurocu.win_adapters", "build_app_plan"),
    ("neurocu.win_adapters", "safe_eval_arithmetic"),
    ("neurocu.safety", "ApprovalLedger"),
    ("neurocu.safety", "ForbiddenZoneGuard"),
    ("neurocu.safety", "PromptInjectionShield"),
    ("neurocu.providers", "normalize_model_action"),
    ("neurocu.providers", "parse_anthropic_tool_use"),
    ("neurocu.providers", "parse_computer_call"),
    ("neurocu.cognition", "FireTimeBinder"),
    ("neurocu.cognition", "DualBrainRouter"),
    ("neurocu.cognition", "ContingencyGraph"),
    ("neurocu.cognition", "resolve_target_in_elements"),
    ("neurocu.telemetry", "TimeLedger"),
    ("neurocu.telemetry", "SessionRecorder"),
    ("neurocu.telemetry", "TrajectoryToSkillCompressor"),
    ("neurocu.tracking", "linear_sum_assignment_pure"),
    ("neurocu.tracking", "AlphaBetaFilter"),
    ("neurocu.tracking", "associate_tracks"),
    ("neurocu.runtime", "NeuroCU"),
    ("neurocu.runtime", "NeuroRuntime"),
]

OLD_PKG_NAMES = (
    "neurocu_models_pkg", "neurocu_safety_pkg", "neurocu_provider_adapters",
    "neurocu_cognition_pkg", "neurocu_telemetry_pkg", "neurocu_chunks_reflex", "spatial_lite",
)


def _assert_in_main_tree(path_str: str) -> None:
    assert path_str, "module has no __file__"
    p = Path(path_str).resolve()
    assert p.is_relative_to(_SRC_NEUROCU), f"module resolved outside main tree: {p}"
    # Check repo-internal relative path only, so a parent clone folder named
    # e.g. agent_jobs does not cause false positives.
    s = p.relative_to(_SRC_NEUROCU).as_posix()
    for banned in ("agent" + "_jobs", "workbuddy" + "_jobs", "deliveries" + "_kimi_code"):
        assert banned not in s


@pytest.mark.parametrize("mod_name", MODULES_UNDER_TEST)
def test_module_file_inside_main_tree(mod_name):
    mod = importlib.import_module(mod_name)
    _assert_in_main_tree(getattr(mod, "__file__", ""))


@pytest.mark.parametrize("mod_name,sym_name", PUBLIC_SYMBOLS)
def test_public_symbols_defined_in_main_tree(mod_name, sym_name):
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, sym_name)
    mod_of_obj = inspect.getmodule(obj)
    assert mod_of_obj is not None
    _assert_in_main_tree(getattr(mod_of_obj, "__file__", ""))


def test_all_loaded_neurocu_modules_in_sys_modules_come_from_main_tree():
    for m in MODULES_UNDER_TEST:
        importlib.import_module(m)
    for mod_name, mod in list(sys.modules.items()):
        if mod_name == "neurocu" or mod_name.startswith("neurocu."):
            f = getattr(mod, "__file__", None)
            if f is not None:
                _assert_in_main_tree(f)


def test_src_tree_has_no_legacy_imports_external_paths_or_syspath_code():
    files = list(_SRC_NEUROCU.rglob("*.py"))
    assert len(files) >= 50
    legacy_import_re = re.compile(r"(?:from|import)\s+(" + "|".join(OLD_PKG_NAMES) + r")(?:\b|\.)")
    for f in files:
        txt = f.read_text(encoding="utf-8")
        assert not legacy_import_re.search(txt), f"legacy package import in {f}"
        for banned in ("workbuddy" + "_jobs", "agent" + "_jobs", "deliveries" + "_kimi_code", "D:" + "/Desktop", "D:" + "\\Desktop"):
            assert banned not in txt, f"external path marker {banned} in {f}"
        for line in txt.splitlines():
            st = line.strip()
            if st.startswith("#"):
                continue
            assert not st.startswith("sys.path.") and "sys.path.insert" not in st and "sys.path.append" not in st, (
                f"sys.path mutation in main tree code {f}: {st}"
            )


def test_tests_tree_does_not_bootstrap_external_delivery_sys_paths():
    for f in Path(__file__).resolve().parent.glob("*.py"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if "sys.path" in line and not line.strip().startswith("#"):
                for banned in ("workbuddy" + "_jobs", "agent" + "_jobs", "deliveries" + "_kimi_code"):
                    assert banned not in line, f"external sys.path bootstrap in {f}: {line}"


def test_temp_dirs_are_isolated_outside_repo():
    import tempfile
    assert tempfile.tempdir is not None
    tp = Path(tempfile.tempdir).resolve()
    assert tp.name == "neurocu_pytest"
    assert not tp.is_relative_to(_ROOT.resolve())
