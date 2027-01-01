# -*- coding: utf-8 -*-
"""R4 端到端仿真闭环 pipeline_demo 与 hybrid_router OCR 懒加载/零 PowerShell 残留测试。"""
from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from neurocu.pipeline_demo import run_pipeline_demo

_ROOT = Path(__file__).resolve().parents[1]


def _powershell_pids() -> set[int]:
    """只统计当前测试进程后代树中的 powershell.exe（纯 ctypes 快照，自身零子进程，不受系统其它守护进程干扰）。"""
    if os.name != "nt":
        return set()
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_char * 260),
        ]

    kernel32 = ctypes.windll.kernel32
    snap = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if snap == wintypes.HANDLE(-1).value or snap == 0:
        return set()
    entries = []
    try:
        pe = PROCESSENTRY32()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32)
        ok = kernel32.Process32First(snap, ctypes.byref(pe))
        while ok:
            entries.append((int(pe.th32ProcessID), int(pe.th32ParentProcessID), pe.szExeFile.decode("mbcs", errors="replace").lower()))
            ok = kernel32.Process32Next(snap, ctypes.byref(pe))
    finally:
        kernel32.CloseHandle(snap)

    ppid_map = {pid: ppid for pid, ppid, _ in entries}
    root = os.getpid()
    out: set[int] = set()
    for pid, ppid, name in entries:
        if name != "powershell.exe":
            continue
        cur = ppid
        seen = set()
        while cur and cur not in seen:
            if cur == root:
                out.add(pid)
                break
            seen.add(cur)
            cur = ppid_map.get(cur, 0)
    return out


@pytest.fixture(scope="module")
def demo_result() -> dict:
    return run_pipeline_demo(save_result=True)


def test_pipeline_completes_all_assertions_and_no_real_input(demo_result):
    assert demo_result["completed"] is True
    assert demo_result["real_input_sent"] is False
    assert all(demo_result["assertions"].values()), demo_result["assertions"]


def test_stage1_tier1_uia_zero_ocr_and_lazy_engine_not_created(demo_result):
    s1 = demo_result["stage1_hybrid_locate"]
    assert s1["tier1_hits"] == 3 and s1["tiers"] == ["uia", "uia", "uia"]
    assert s1["ocr_calls_total"] == 0
    assert s1["lazy_ocr_none_before"] is True and s1["lazy_ocr_none_after"] is True


def test_stage2_form_filler_maps_expected_controls_and_no_submit(demo_result):
    s2 = demo_result["stage2_form_plan"]
    assert s2["plan_ok"] is True
    assert s2["mapped_ids"]["amount"] == "c_amount"
    assert s2["mapped_ids"]["invoice_no"] == "c_invoice"
    assert s2["submit_or_button_steps"] == 0 and s2["amount_expected"] == "1200.00"


def test_stage3_amount_timeout_mutation_not_typed_twice_and_submit_once(demo_result):
    s3 = demo_result["stage3_idempotent_tx"]
    assert s3["tx_status"] == "completed"
    assert s3["receipt_lost_recovered"] >= 1
    assert s3["amount_value_after"] == s3["amount_expected"] == "1200.00"
    assert s3["amount_physical_type_calls"] == 1
    assert s3["submit_count"] == 1 and s3["text_precheck_blocked_overwrite"] is True


def test_stage4_recovery_l1_to_l2_escalation_recovers(demo_result):
    s4 = demo_result["stage4_recovery"]
    assert s4["recovered"] is True and s4["reached_l1_and_l2"] is True
    assert 1 in s4["levels"] and max(s4["levels"]) >= 2


def test_stage5_second_replay_new_amount_window_offset_zero_llm(demo_result):
    s5 = demo_result["stage5_macro_replay"]
    assert s5["status"] == "completed" and s5["llm_calls_used"] == 0
    assert s5["new_amount_typed"] is True and s5["old_amount_not_typed"] is True
    assert s5["window_offset"] == [260, 140] and s5["completed_steps"] == s5["total_macro_steps"]
    assert "amount_str" in s5["slot_names"] and "invoice_no" in s5["slot_names"]


def test_stage6_two_column_layout_clean(demo_result):
    s6 = demo_result["stage6_layout"]
    assert s6["ok"] and s6["non_overlap"] and s6["inside_work_area"] and s6["two_column_side_by_side"]
    assert s6["expense_rect"] == [0, 0, 960, 1040] and s6["browser_rect"] == [960, 0, 960, 1040]


def test_result_json_written_on_disk(demo_result):
    p = Path(tempfile.gettempdir()) / "neurocu" / "pipeline_demo_result.json"
    assert p.is_file()
    saved = json.loads(p.read_text(encoding="utf-8"))
    assert saved["completed"] is True and saved["real_input_sent"] is False


def test_hybrid_router_default_ocr_work_dir_uses_tempfile_and_spawns_no_powershell():
    from neurocu.hybrid_router import HybridGroundingRouter
    ps_before = _powershell_pids()
    router = HybridGroundingRouter()
    wd = router.ocr_provider.work_dir
    assert Path(wd).is_relative_to(Path(tempfile.gettempdir()).resolve())
    assert "src" + os.sep + "neurocu" not in wd
    assert router.ocr_provider._engine is None
    # 即使不提供截图直接跑空 UIA 查询也不实例化真实 OCR client（无截图时不进 OCR 引擎调用）
    router.ocr_provider.close()
    router.close()
    ps_after = _powershell_pids()
    assert ps_after - ps_before == set()


def test_pipeline_demo_module_cli_runs_and_prints_clean_json():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "neurocu.pipeline_demo"],
        cwd=str(_ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    last = json.loads(proc.stdout.strip().splitlines()[-1])
    assert last["completed"] is True and last["real_input_sent"] is False
    assert last["stage5_macro_replay"]["llm_calls_used"] == 0
