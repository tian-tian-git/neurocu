"""pipeline_synth_demo 离线契约测试（纯内存，零子进程、零网络、零真实键鼠）。"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from neurocu import pipeline_synth_demo as mod
from neurocu import vlm_gateway

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "src" / "neurocu" / "pipeline_synth_demo.py"
ALLOWED_IMPORT_ROOTS = {
    "__future__", "json", "math", "typing", "numpy", "neurocu",
}
STAGE_KEYS = [
    "stage1_digest",
    "stage2_vlm_dry_request",
    "stage3_skill_compile",
    "stage4_ui_attribution",
    "stage5_ego_pan_attribution",
    "stage6_target_track",
]


def _image_files() -> set[str]:
    found: set[str] = set()
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        found.update(str(p) for p in REPO_ROOT.rglob(ext))
    return found


@pytest.fixture(scope="module", autouse=True)
def _repo_images_unchanged():
    before = _image_files()
    yield
    after = _image_files()
    assert before == after


@pytest.fixture(scope="module")
def demo() -> dict:
    return mod.run_synth_pipeline_demo()


def test_ast_import_whitelist_and_forbidden_strings():
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in ALLOWED_IMPORT_ROOTS
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            root = node.module.split(".")[0]
            assert root in ALLOWED_IMPORT_ROOTS
            if root == "neurocu":
                assert node.module in {
                    "neurocu.scene_digest",
                    "neurocu.vlm_gateway",
                    "neurocu.intent_skills",
                    "neurocu.universal_input_plan",
                    "neurocu.closed_loop_core",
                    "neurocu.roi_tracker",
                    "neurocu.synth_arena",
                }
    for token in ("subprocess", "socket", "execute_chat", "neurocu.drivers"):
        assert token not in source


def test_constants_and_public_entrypoints():
    assert mod.DEMO_NAME == "NeuroCU-SynthPipeline-Demo-1.0"
    assert callable(mod.run_synth_pipeline_demo)
    assert callable(mod.main)


def test_completed_true(demo):
    assert demo["completed"] is True


def test_global_flags_all_false(demo):
    assert demo["real_input_sent"] is False
    assert demo["network_used"] is False
    assert demo["screenshots_written"] is False


def test_all_six_stage_keys_are_dicts(demo):
    for key in STAGE_KEYS:
        assert key in demo
        assert isinstance(demo[key], dict)


def test_demo_name_and_seed_fields(demo):
    assert demo["demo_name"] == mod.DEMO_NAME
    assert demo["seed"] == 7


def test_stage1_password_not_leaked(demo):
    assert demo["stage1_digest"]["password_leaked"] is False


def test_stage1_budget_and_ratio(demo):
    s1 = demo["stage1_digest"]
    assert s1["digest_chars"] <= 450
    assert s1["budget_chars"] == 450
    assert 0.0 <= s1["char_reduction_ratio"] <= 1.0


def test_stage1_preview_length(demo):
    assert len(demo["stage1_digest"]["digest_preview"]) <= 120


def test_stage2_sent_dimensions(demo):
    s2 = demo["stage2_vlm_dry_request"]
    assert s2["sent_width"] == 240
    assert s2["sent_height"] == 150


def test_stage2_cloud_blocked(demo):
    assert demo["stage2_vlm_dry_request"]["cloud_blocked_by_default"] is True


def test_stage2_parsed_and_mapped(demo):
    s2 = demo["stage2_vlm_dry_request"]
    assert s2["parsed_action_count"] >= 1
    assert s2["rejected_count"] == 0
    assert abs(s2["mapped_x"] - 160.0) <= 2.0
    assert abs(s2["mapped_y"] - 100.0) <= 2.0


def test_stage3_schedule_ok(demo):
    assert demo["stage3_skill_compile"]["schedule_ok"] is True


def test_stage3_counts_and_real_input(demo):
    s3 = demo["stage3_skill_compile"]
    assert s3["sub_action_count"] >= 2
    assert s3["event_count"] > 0
    assert s3["real_input_sent"] is False


def test_stage4_first_click(demo):
    s4 = demo["stage4_ui_attribution"]
    assert s4["first_click_status"] == "confirmed"
    assert s4["first_click_effect"] == "local_ui_change"


def test_stage4_cooldown_and_invalid(demo):
    s4 = demo["stage4_ui_attribution"]
    assert s4["cooldown_click_status"] == "not_executed"
    assert s4["invalid_action_status"] == "blocked_invalid_plan"
    assert s4["callbacks_after_invalid"] == 0


def test_stage5_status_and_effect(demo):
    s5 = demo["stage5_ego_pan_attribution"]
    assert s5["status"] == "confirmed"
    assert s5["effect"] == "ego_viewport_shift"


def test_stage5_ego_compensation(demo):
    s5 = demo["stage5_ego_pan_attribution"]
    assert abs(s5["best_dx"] - (-10)) <= 1
    assert abs(s5["best_dy"] - (-6)) <= 1
    assert s5["compensated_changed_ratio"] < s5["raw_changed_ratio"] * 0.5


def test_stage6_track_found_and_center(demo):
    s6 = demo["stage6_target_track"]
    assert s6["track_found"] is True
    assert abs(s6["track_center"][0] - s6["expected_center"][0]) <= 2
    assert abs(s6["track_center"][1] - s6["expected_center"][1]) <= 2


def test_stage6_confidence(demo):
    assert 0.5 <= demo["stage6_target_track"]["track_confidence"] <= 1.0


def test_determinism_repeated_runs():
    a = mod.run_synth_pipeline_demo(seed=7)
    b = mod.run_synth_pipeline_demo(seed=7)
    assert a == b
    c = mod.run_synth_pipeline_demo(seed=19)
    assert c["completed"] is True
    assert c == mod.run_synth_pipeline_demo(seed=19)


def test_json_serializable(demo):
    text = json.dumps(demo, ensure_ascii=False)
    loaded = json.loads(text)
    assert loaded["completed"] is True


def test_never_invokes_vlm_transport(monkeypatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("network transport must never be called")

    monkeypatch.setattr(vlm_gateway, "execute_chat", _forbidden)
    out = mod.run_synth_pipeline_demo(seed=7)
    assert out["network_used"] is False


def test_cli_main_last_line_compact_json(capsys):
    rc = mod.main()
    assert rc == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    last = json.loads(lines[-1])
    assert last["completed"] is True
    assert last["real_input_sent"] is False
    assert last["demo_name"] == mod.DEMO_NAME
