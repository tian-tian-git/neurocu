# -*- coding: utf-8 -*-
"""NeuroCU 主运行时 runtime.py 与 CLI 的集成级端到端测试（默认全部走 DryRun，不真动键鼠）。"""
from __future__ import annotations

import json
import os
import tempfile
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurocu.contracts import ActionType, BBox, EvidenceLevel, MotorAction, MotorResult, ScreenPacket, TargetRef, UIElement
from neurocu.drivers import DryRunDriver
from neurocu.runtime import NeuroCU, NeuroRuntime

_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(_ROOT / "src")

_COORD_PAIR_RE = re.compile(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)")


def _el(index: int, name: str, x: int, y: int, w: int = 80, h: int = 30, ct: str = "Button") -> UIElement:
    return UIElement(index=index, name=name, control_type=ct, bbox=BBox(x, y, w, h))


class FakeUIA:
    def __init__(self, elements: list[UIElement], hwnd: int = 4321) -> None:
        self.elements = list(elements)
        self.hwnd = hwnd
        self.scan_calls = 0

    def scan(self, hwnd=None, max_nodes=1000, max_depth=12, timeout_s=4.0):
        self.scan_calls += 1
        return list(self.elements), int(hwnd or self.hwnd)

    def foreground_info(self):
        return {
            "hwnd": self.hwnd, "title": "FakeTestWindow", "pid": 123,
            "rect": [0, 0, 1280, 720], "cursor": (0, 0), "focused_name": "", "dpi_scale": 1.0,
        }


def _default_elements() -> list[UIElement]:
    return [
        _el(1, "取消", 50, 50),
        _el(2, "保存", 200, 100),
        _el(3, "输入框", 50, 200, w=200, h=30, ct="Edit"),
    ]


def test_alias_and_default_dry_run_and_observe_packet():
    assert NeuroRuntime is NeuroCU
    uia = FakeUIA(_default_elements())
    rt = NeuroCU(uia=uia)
    assert isinstance(rt.driver, DryRunDriver)
    assert rt.driver.allow_real_input is False
    pkt = rt.observe(want_screenshot=False)
    assert isinstance(pkt, ScreenPacket) and pkt.png_bytes is None
    assert len(pkt.ui_elements) == 3 and rt.world_model.active_hwnd == 4321
    assert rt.safety_gate is not None and rt.ledger is not None and rt.predictor is not None


def test_run_task_click_type_done_closed_loop_and_narrative_no_coords():
    uia = FakeUIA(_default_elements())
    dry = DryRunDriver()
    rt = NeuroCU(driver=dry, uia=uia)
    calls = {"n": 0}
    seen_history = []

    def planner(task, packet, history_text):
        calls["n"] += 1
        seen_history.append(history_text)
        if calls["n"] == 1:
            return [
                MotorAction(ActionType.CLICK, target=TargetRef.by_index(2)),
                MotorAction(ActionType.TYPE_TEXT, text="hello"),
            ]
        return [MotorAction(ActionType.DONE)]

    res = rt.run_task("保存文本", planner)
    assert res["completed"] is True and res["reason"] == "done"
    assert res["steps_executed"] == 2 and len(dry.history) == 2
    assert res["time_summary"]["steps"] == 2
    stages = res["time_summary"]["stages"]
    assert "proprio_ms" in stages and "execute_ms" in stages
    assert isinstance(seen_history[0], str) and seen_history[0] == ""
    assert "第1步" in seen_history[1]
    assert _COORD_PAIR_RE.search(res["history_text"]) is None
    assert _COORD_PAIR_RE.search(seen_history[1]) is None
    assert all(v["verdict"] == "dry_run" for v in res["verdicts"])


def test_planner_single_action_dict_and_empty_return_compatible():
    uia = FakeUIA(_default_elements())
    dry = DryRunDriver()
    rt = NeuroCU(driver=dry, uia=uia)
    outs = iter([
        MotorAction(ActionType.CLICK, target=TargetRef.by_index(1)),
        [{"action_type": "click", "target": {"by": "index", "value": 2}}],
        [],
    ])
    res = rt.run_task("混合格式规划", lambda *args: next(outs))
    assert res["steps_executed"] == 2 and len(dry.history) == 2
    assert res["completed"] is False and res["reason"] == "planner_empty_actions"


def test_binder_blocks_missing_or_null_target_and_never_reaches_driver():
    dry = DryRunDriver()
    rt = NeuroCU(driver=dry, uia=FakeUIA(_default_elements()))
    calls = {"n": 0}

    def planner(*_args):
        calls["n"] += 1
        if calls["n"] == 1:
            return [
                MotorAction(ActionType.CLICK, target=TargetRef.by_index(999)),
                MotorAction(ActionType.CLICK, target=None, x=None, y=None),
            ]
        return [MotorAction(ActionType.DONE)]

    res = rt.run_task("坏目标测试", planner, max_steps=3)
    assert len(dry.history) == 0 and res["steps_executed"] == 0
    assert len(res["verdicts"]) == 2
    assert all(v["verdict"] == "blocked_by_guard" for v in res["verdicts"])
    assert "未下发执行" in res["history_text"]


def test_fire_time_rebinding_uses_latest_snapshot_position():
    els_old = [_el(2, "保存", 200, 100)]
    els_moved = [_el(2, "保存", 500, 300)]

    class MovingUIA(FakeUIA):
        def scan(self, hwnd=None, max_nodes=1000, max_depth=12, timeout_s=4.0):
            self.scan_calls += 1
            # 第 1 次是 planner 前的观测（旧位置），火控 bind 再次扫描时是已移动位置
            return (list(els_old) if self.scan_calls == 1 else list(els_moved)), 4321

    uia = MovingUIA(els_old)
    dry = DryRunDriver()
    rt = NeuroCU(driver=dry, uia=uia)
    seq = iter([[MotorAction(ActionType.CLICK, target=TargetRef.by_index(2))], [MotorAction(ActionType.DONE)]])
    res = rt.run_task("移动目标重绑", lambda *a: next(seq))
    assert res["completed"] is True and len(dry.history) == 1
    bound_act = dry.history[0]
    assert bound_act.x == 540.0 and bound_act.y == 315.0
    assert uia.scan_calls >= 2


def test_forbidden_zone_blocks_and_halts_remaining_batch():
    els = _default_elements()
    dry = DryRunDriver()
    rt = NeuroCU(driver=dry, uia=FakeUIA(els), forbidden_boxes=[BBox(190, 90, 100, 60)])
    planner_called = {"n": 0}

    def planner(*_args):
        planner_called["n"] += 1
        return [
            MotorAction(ActionType.CLICK, target=TargetRef.by_index(2)),  # (240,115) 在禁区内
            MotorAction(ActionType.CLICK, target=TargetRef.by_index(1)),  # 不应继续执行
        ]

    res = rt.run_task("禁区测试", planner, max_steps=5)
    assert res["completed"] is False and res["reason"].startswith("safety_blocked")
    assert res["steps_executed"] == 0 and len(dry.history) == 0
    assert len(res["verdicts"]) == 1 and res["verdicts"][0]["verdict"] == "blocked"
    assert planner_called["n"] == 1


def test_critical_risk_requires_approval_before_driver():
    dry = DryRunDriver()
    rt = NeuroCU(driver=dry, uia=FakeUIA(_default_elements()))
    seq = iter([
        [MotorAction(ActionType.CLICK, target=TargetRef.by_index(2), risk="critical")],
        [MotorAction(ActionType.DONE)],
    ])
    res = rt.run_task("审批闸测试", lambda *a: next(seq), max_steps=3)
    assert len(dry.history) == 0 and res["steps_executed"] == 0
    assert res["completed"] is False and "needs_approval" in res["reason"]


def test_enable_safety_false_and_observe_only_modes():
    dry = DryRunDriver()
    rt = NeuroCU(driver=dry, uia=FakeUIA(_default_elements()), enable_safety=False)
    assert rt.safety_gate is None
    seq = iter([
        [MotorAction(ActionType.CLICK, target=TargetRef.by_index(2), risk="critical")],
        [MotorAction(ActionType.DONE)],
    ])
    res = rt.run_task("关闭安全闸仅DryRun", lambda *a: next(seq), max_steps=3)
    assert res["completed"] is True and len(dry.history) == 1

    dry2 = DryRunDriver()
    rt2 = NeuroCU(driver=dry2, uia=FakeUIA(_default_elements()))
    seq2 = iter([[MotorAction(ActionType.CLICK, target=TargetRef.by_index(2))], [MotorAction(ActionType.DONE)]])
    res2 = rt2.run_task("仅观测", lambda *a: next(seq2), dry_run_observe_only=True)
    assert len(dry2.history) == 0 and res2["steps_executed"] == 0
    assert res2["verdicts"][0]["verdict"] == "observe_only"


def test_record_path_optional_and_session_recorder_real_file():
    base = Path(tempfile.gettempdir()) / "neurocu_pytest"
    base.mkdir(parents=True, exist_ok=True)
    rec_file = base / f"test_session_rec_{os.getpid()}.jsonl"
    if rec_file.exists():
        rec_file.unlink()
    try:
        rt_default = NeuroCU(uia=FakeUIA(_default_elements()))
        assert rt_default.recorder is None and rt_default.record_path is None

        seq = iter([[MotorAction(ActionType.CLICK, target=TargetRef.by_index(2))], [MotorAction(ActionType.DONE)]])
        rt_default.run_task("不写文件", lambda *a: next(seq))
        assert not rec_file.exists()

        rt_rec = NeuroCU(uia=FakeUIA(_default_elements()), record_path=str(rec_file))
        seq2 = iter([[MotorAction(ActionType.CLICK, target=TargetRef.by_index(2))], [MotorAction(ActionType.DONE)]])
        res = rt_rec.run_task("写录制", lambda *a: next(seq2))
        assert res["completed"] is True and rec_file.exists() and rec_file.stat().st_size > 0
        lines = rec_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) >= 3
        for ln in lines:
            json.loads(ln)
    finally:
        if rec_file.exists():
            rec_file.unlink()


def test_predictor_verify_hook_runs_for_non_dry_results(monkeypatch):
    class FakeRealAckDriver(DryRunDriver):
        def execute(self, action, resolved_point=None):
            self.history.append(action)
            return MotorResult(action=action, verdict="reflex_executed", evidence_level=EvidenceLevel.L2_OS_ACK)

    rt = NeuroCU(driver=FakeRealAckDriver(), uia=FakeUIA(_default_elements()))
    called = {"n": 0}

    def fake_verify(action, result, packet_before, observe_fn):
        called["n"] += 1
        return SimpleNamespace(passed=True, evidence_level=EvidenceLevel.L4_LOCAL_POSTCOND, reason="mock_verified")

    monkeypatch.setattr(rt.predictor, "verify", fake_verify)
    seq = iter([[MotorAction(ActionType.CLICK, target=TargetRef.by_index(2))], [MotorAction(ActionType.DONE)]])
    res = rt.run_task("验证器链路", lambda *a: next(seq))
    assert called["n"] == 1 and res["verdicts"][0]["verification"]["passed"] is True


def test_planner_exception_returns_structured_reason():
    rt = NeuroCU(uia=FakeUIA(_default_elements()))
    def bad_planner(*_a):
        raise RuntimeError("planner_boom")
    res = rt.run_task("异常", bad_planner)
    assert res["completed"] is False and res["reason"] == "planner_error:RuntimeError"


# ----------------------------- CLI 测试 -----------------------------

def test_cli_doctor_json_readonly(capsys):
    from neurocu import cli
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["default_driver_is_dry_run"] is True and data["default_driver"] == "DryRunDriver"
    assert data["uia_readonly_ok"] is True and isinstance(data["foreground_element_count"], int)
    assert data["real_input_sent"] is False and data["packages"]["numpy"] is True
    p = Path(data["main_tree_package_dir"]).resolve()
    assert p.is_relative_to((_ROOT / "src" / "neurocu").resolve())


def test_cli_scan_readonly_rows_limit(capsys):
    from neurocu import cli
    assert cli.main(["scan", "--max", "5"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out and "read-only" in out[0]
    assert len(out) - 2 <= 5


def test_cli_dry_demo_json_forces_dry_run(capsys):
    from neurocu import cli
    assert cli.main(["dry-demo", "--task", "保存", "--fixture", "demo-save"]) == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["is_dry_run_driver"] is True and data["driver_class"] == "DryRunDriver"
    assert data["real_input_sent"] is False and data["all_driver_results_dry_run"] is True
    assert data["steps_executed"] == data["dry_run_driver_history_len"] and data["steps_executed"] >= 1
    assert data["completed"] is True and data["fixture"] == "demo-save"
    assert _COORD_PAIR_RE.search(data["history_text"]) is None


def test_cli_module_subprocess_runs_with_sys_executable():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = _SRC + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "neurocu", "dry-demo", "--task", "保存", "--fixture", "demo-save"],
        cwd=str(_ROOT), env=env, capture_output=True, text=True, timeout=30, encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["real_input_sent"] is False and data["is_dry_run_driver"] is True
    assert data["driver_class"] == "DryRunDriver" and data["steps_executed"] >= 1 and data["completed"] is True
