"""arena_benchmark 测试：全内存合成、AST 白名单、CLI 落盘硬闸与跨分辨率一致性。"""

from __future__ import annotations

import ast
import copy
import json
import os
from pathlib import Path

import pytest

from neurocu import arena_benchmark as ab

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "src" / "neurocu" / "arena_benchmark.py"
ALLOWED_IMPORT_ROOTS = {
    "__future__",
    "argparse",
    "json",
    "math",
    "dataclasses",
    "typing",
    "pathlib",
    "numpy",
    "neurocu",
}
BANNED_IMPORT_ROOTS = {"sys", "os", "subprocess", "socket", "ctypes"}
RES2 = ((640, 360), (480, 800))


def _repo_image_set() -> set[str]:
    found: set[str] = set()
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", ".pytest_cache", "__pycache__")]
        for name in files:
            if name.lower().endswith((".png", ".jpg", ".jpeg")):
                found.add(os.path.relpath(os.path.join(root, name), REPO_ROOT).replace("\\", "/"))
    return found


_IMAGES_AT_IMPORT = _repo_image_set()


@pytest.fixture(scope="module")
def sections() -> dict:
    return {
        "btn": ab.run_button_grounding_trials(RES2, n_per_button=3, seed=101),
        "pan": ab.run_ego_pan_trials(RES2, n_cases=2, seed=202),
        "mov": ab.run_moving_target_under_egomotion(RES2, n_cases=2, seed=303),
        "cross": ab.run_cross_resolution_trials(RES2, seed=404),
    }


@pytest.fixture(scope="module")
def full_report(sections: dict) -> dict:
    return ab.run_all_benchmarks(resolutions=RES2, seed=7, quick=True)


def test_ast_top_level_import_whitelist():
    tree = ast.parse(SRC_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in ALLOWED_IMPORT_ROOTS
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert (node.module or "").split(".")[0] in ALLOWED_IMPORT_ROOTS


def test_ast_any_depth_no_forbidden_modules():
    tree = ast.parse(SRC_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [a.name.split(".")[0] for a in node.names]
            assert all(r in ALLOWED_IMPORT_ROOTS and r not in BANNED_IMPORT_ROOTS for r in roots)
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            assert root in ALLOWED_IMPORT_ROOTS and root not in BANNED_IMPORT_ROOTS
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"__import__", "open", "eval", "exec"}


def test_constants_exact():
    assert ab.BENCHMARK_NAME == "NeuroCU-SynthArena-Internal-1.0"
    assert ab.DISCLAIMER == (
        "NeuroCU 自研合成靶场内部对照基准（纯内存合成图像，非 OSWorld 等第三方官方榜单分数）"
    )
    assert ab.DEFAULT_RESOLUTIONS == ((640, 360), (800, 450), (960, 400), (480, 800))


def test_button_grounding_json_and_schema(sections: dict):
    btn = sections["btn"]
    json.dumps(btn, ensure_ascii=False)
    assert btn["task"] == "button_grounding"
    for key in (
        "naive_in_target_hit_rate",
        "neurocu_in_target_hit_rate",
        "naive_gap_false_trigger_rate",
        "neurocu_gap_false_trigger_rate",
        "neurocu_gap_abstain_rate",
        "trials",
    ):
        assert key in btn
    assert isinstance(btn["trials"], int) and btn["trials"] > 0


def test_button_grounding_expected_rates(sections: dict):
    btn = sections["btn"]
    assert btn["naive_gap_false_trigger_rate"] >= 0.99
    assert btn["neurocu_gap_false_trigger_rate"] == 0.0
    assert btn["neurocu_in_target_hit_rate"] == 1.0
    assert btn["neurocu_gap_abstain_rate"] == 1.0


def test_button_grounding_deterministic_and_json_serializable():
    a = ab.run_button_grounding_trials(((800, 450),), n_per_button=2, seed=9)
    b = ab.run_button_grounding_trials(((800, 450),), n_per_button=2, seed=9)
    json.dumps(a, ensure_ascii=False)
    assert a == b


def test_ego_pan_json_and_schema(sections: dict):
    pan = sections["pan"]
    json.dumps(pan, ensure_ascii=False)
    assert pan["task"] == "ego_pan_rejection"
    for key in (
        "naive_mean_changed_ratio",
        "compensated_mean_changed_ratio",
        "compensation_reduction_factor",
        "shift_recovery_rate",
        "cases",
    ):
        assert key in pan
    assert pan["cases"] == 4


def test_ego_pan_recovery_and_reduction(sections: dict):
    pan = sections["pan"]
    assert pan["shift_recovery_rate"] >= 0.99
    assert pan["compensated_mean_changed_ratio"] < pan["naive_mean_changed_ratio"]
    assert pan["compensation_reduction_factor"] > 3


def test_ego_pan_single_resolution_cases():
    pan = ab.run_ego_pan_trials(((640, 360),), n_cases=1, seed=1)
    assert pan["cases"] == 1
    assert pan["shift_recovery_rate"] == 1.0


def test_moving_target_json_and_schema(sections: dict):
    mov = sections["mov"]
    json.dumps(mov, ensure_ascii=False)
    assert mov["task"] == "moving_target_under_egomotion"
    for key in (
        "naive_mean_error_px",
        "neurocu_mean_error_px",
        "naive_hit_rate",
        "neurocu_hit_rate",
        "cases",
    ):
        assert key in mov
    assert mov["cases"] == 4


def test_moving_target_compensated_more_accurate(sections: dict):
    mov = sections["mov"]
    assert mov["neurocu_mean_error_px"] < mov["naive_mean_error_px"]
    assert mov["neurocu_hit_rate"] > mov["naive_hit_rate"] or mov["neurocu_mean_error_px"] <= 20


def test_moving_target_hit_rates_bounded(sections: dict):
    mov = sections["mov"]
    for key in ("naive_hit_rate", "neurocu_hit_rate"):
        assert 0.0 <= mov[key] <= 1.0
    assert mov["neurocu_mean_error_px"] >= 0.0


def test_cross_resolution_schema_and_order(sections: dict):
    cross = sections["cross"]
    json.dumps(cross, ensure_ascii=False)
    assert cross["task"] == "cross_resolution"
    assert len(cross["per_resolution"]) == len(RES2)
    for row, (w, h) in zip(cross["per_resolution"], RES2):
        assert row["width"] == w and row["height"] == h


def test_cross_resolution_per_resolution_not_mixed(sections: dict):
    single = ab.run_cross_resolution_trials(((640, 360),), seed=404)
    row_single = single["per_resolution"][0]
    row_multi = sections["cross"]["per_resolution"][0]
    assert row_single == row_multi


def test_cross_resolution_all_in_bounds(sections: dict):
    assert sections["cross"]["all_in_bounds"] is True


def test_run_all_benchmarks_structure_and_json(full_report: dict):
    json.dumps(full_report, ensure_ascii=False)
    assert full_report["benchmark_name"] == ab.BENCHMARK_NAME
    assert full_report["seed"] == 7
    assert full_report["resolutions"] == [[640, 360], [480, 800]]
    assert set(full_report["sections"]) == {
        "button_grounding",
        "ego_pan_rejection",
        "moving_target",
        "cross_resolution",
    }


def test_run_all_disclaimer_content(full_report: dict):
    d = full_report["disclaimer"]
    assert d and "合成靶场" in d and "OSWorld" in d


def test_run_all_accepts_list_resolutions():
    r = ab.run_all_benchmarks(resolutions=[[640, 360]], seed=3, quick=True)
    assert r["resolutions"] == [[640, 360]]
    assert len(r["sections"]["cross_resolution"]["per_resolution"]) == 1


def test_format_markdown_first_line_title_and_tables(full_report: dict):
    md = ab.format_markdown_report(full_report)
    lines = md.splitlines()
    assert lines[0] == ab.DISCLAIMER
    assert ab.BENCHMARK_NAME in md
    assert "|---" in md
    for heading in (
        "按钮几何命中",
        "纯镜头平移",
        "运动目标定位",
        "各分辨率",
    ):
        assert heading in md


def test_format_markdown_no_nan_or_none(full_report: dict):
    md = ab.format_markdown_report(full_report)
    assert "nan" not in md
    assert "None" not in md


def test_format_markdown_uses_report_values(full_report: dict):
    modified = copy.deepcopy(full_report)
    modified["sections"]["moving_target"]["neurocu_mean_error_px"] = 12.345
    md = ab.format_markdown_report(modified)
    assert "12.345" in md


def test_cli_quick_stdout(capsys):
    rc = ab.main(["--seed", "5", "--quick"])
    out = capsys.readouterr().out
    assert rc == 0
    assert ab.BENCHMARK_NAME in out
    assert "|---" in out
    assert ab.DISCLAIMER in out


def test_cli_quick_json_out_tmp_path(tmp_path: Path, capsys):
    target = tmp_path / "bench.json"
    if target.resolve().is_relative_to(REPO_ROOT):
        with pytest.raises(ValueError):
            ab.main(["--seed", "5", "--quick", "--json-out", str(target)])
        capsys.readouterr()
        assert not target.exists()
    else:
        rc = ab.main(["--seed", "5", "--quick", "--json-out", str(target)])
        capsys.readouterr()
        assert rc == 0 and target.is_file()
        data = json.loads(target.read_text(encoding="utf-8"))
        assert "sections" in data and data["benchmark_name"] == ab.BENCHMARK_NAME


def test_cli_json_out_outside_repo_write_branch(monkeypatch, capsys):
    outside = (Path(REPO_ROOT.anchor) / "arena_bench_outside_mock.json").resolve()
    assert not outside.is_relative_to(REPO_ROOT)
    written: dict[str, object] = {}

    def fake_mkdir(self: Path, *args, **kwargs) -> None:
        written["mkdir"] = str(self)

    def fake_write_text(self: Path, data: str, *args, **kwargs) -> int:
        written["path"] = str(self)
        written["text"] = data
        written["kwargs"] = dict(kwargs)
        return len(data)

    monkeypatch.setattr(Path, "mkdir", fake_mkdir)
    monkeypatch.setattr(Path, "write_text", fake_write_text)
    rc = ab.main(["--seed", "5", "--quick", "--json-out", str(outside)])
    capsys.readouterr()
    assert rc == 0
    assert written["path"] == str(outside) and written["mkdir"] == str(outside.parent)
    assert written["kwargs"] == {"encoding": "utf-8"}
    data = json.loads(str(written["text"]))
    assert "sections" in data and data["benchmark_name"] == ab.BENCHMARK_NAME
    assert not outside.exists()


def test_cli_json_out_inside_repo_rejected(capsys):
    target = REPO_ROOT / "should_never_be_written_bench.json"
    assert not target.exists()
    with pytest.raises(ValueError):
        ab.main(["--seed", "5", "--quick", "--json-out", str(target)])
    capsys.readouterr()
    assert not target.exists()


def test_cli_json_out_dotdot_into_repo_rejected(capsys):
    target = REPO_ROOT / "src" / ".." / "escape_bench_never.json"
    assert not target.resolve().exists()
    with pytest.raises(ValueError):
        ab.main(["--json-out", str(target), "--quick"])
    capsys.readouterr()
    assert not target.resolve().exists()


def test_no_images_written_to_repo():
    assert _repo_image_set() == _IMAGES_AT_IMPORT
