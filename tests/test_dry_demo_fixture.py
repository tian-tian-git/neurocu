# -*- coding: utf-8 -*-
"""dry-demo --fixture demo-save 离线确定性演示快照测试（纯离线，绝不扫描真实前台窗口）。"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from neurocu import cli
from neurocu.contracts import UIElement

_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(_ROOT / "src")
_PY = r"C:\Python313\python.exe"


def _subprocess_demo(*extra: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = _SRC + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [_PY, "-B", "-m", "neurocu", "dry-demo", "--task", "保存", *extra],
        cwd=str(_ROOT), env=env, capture_output=True, text=True, timeout=60, encoding="utf-8",
    )


def _strip_timing(data: dict) -> dict:
    """去掉耗时字段（verdicts 内的 ms），其余业务字段原样返回供一致性比对。"""
    d = json.loads(json.dumps(data, ensure_ascii=False))
    for row in d.get("verdicts", []):
        row.pop("ms", None)
    return d


def test_fixture_subprocess_three_runs_consistent():
    runs = [_subprocess_demo("--fixture", "demo-save") for _ in range(3)]
    datas = []
    for p in runs:
        assert p.returncode == 0, p.stderr
        data = json.loads(p.stdout)
        assert data["driver_class"] == "DryRunDriver"
        assert data["is_dry_run_driver"] is True
        assert data["real_input_sent"] is False
        assert data["completed"] is True
        assert data["steps_executed"] >= 1
        assert data["fixture"] == "demo-save"
        datas.append(data)
    cores = [
        (d["steps_executed"], [v["type"] for v in d["verdicts"]], [v["verdict"] for v in d["verdicts"]])
        for d in datas
    ]
    assert cores[0] == cores[1] == cores[2]
    assert _strip_timing(datas[0]) == _strip_timing(datas[1]) == _strip_timing(datas[2])


def test_fixture_unknown_cli_value_nonzero_exit():
    p = _subprocess_demo("--fixture", "bad-name")
    assert p.returncode != 0
    assert "demo-save" in p.stderr and "fixture" in p.stderr


def test_fixture_builder_contains_save_button_and_edit():
    els = cli.build_demo_save_fixture_elements()
    assert isinstance(els, list) and len(els) >= 3
    assert all(isinstance(e, UIElement) for e in els)
    saves = [e for e in els if e.control_type == "Button" and "保存" in e.name]
    assert saves, "快照必须包含标题文本含「保存」的按钮控件"
    assert any(e.control_type == "Edit" for e in els)


def test_fixture_builder_bbox_and_ids_valid():
    for e in cli.build_demo_save_fixture_elements():
        b = e.bbox
        assert b.x >= 0 and b.y >= 0 and b.w > 0 and b.h > 0
        assert e.is_enabled and not e.is_offscreen
        assert e.automation_id and e.index >= 1


def test_fixture_builder_fresh_copy_each_call():
    a = cli.build_demo_save_fixture_elements()
    a.pop()
    b = cli.build_demo_save_fixture_elements()
    assert len(b) == 4


def test_fixture_does_not_construct_real_uia(monkeypatch):
    import neurocu.runtime as rt_mod

    def _boom(*args, **kwargs):
        raise AssertionError("fixture 模式不应实例化真实 UIAProprioceptor")

    monkeypatch.setattr(rt_mod, "UIAProprioceptor", _boom)
    res = cli.run_dry_demo("保存", fixture="demo-save")
    assert res["completed"] is True and res["steps_executed"] >= 1
    assert res["fixture"] == "demo-save" and res["real_input_sent"] is False


def test_fixture_cli_main_json_output(capsys):
    assert cli.main(["dry-demo", "--task", "保存", "--fixture", "demo-save"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["all_driver_results_dry_run"] is True
    assert data["dry_run_driver_history_len"] == data["steps_executed"]
    assert data["verdicts"][0]["type"] == "click"
    assert data["verdicts"][0]["point"] == [408.0, 436.0]


def test_fixture_business_fields_stable_in_process():
    a = cli.run_dry_demo("保存", fixture="demo-save")
    b = cli.run_dry_demo("保存", fixture="demo-save")
    assert _strip_timing(a) == _strip_timing(b)


def test_default_run_dry_demo_no_extra_keys_with_mock_uia(monkeypatch):
    import neurocu.runtime as rt_mod

    els = cli.build_demo_save_fixture_elements()

    class _OfflineUia:
        def scan(self, hwnd=None, max_nodes=1000, max_depth=12, timeout_s=4.0):
            return list(els), 10001

        def foreground_info(self):
            return {"hwnd": 10001, "title": "离线Mock", "pid": 1}

    monkeypatch.setattr(rt_mod, "UIAProprioceptor", lambda: _OfflineUia())
    res = cli.run_dry_demo("保存")
    assert "fixture" not in res
    assert set(res.keys()) == {
        "task", "driver_class", "is_dry_run_driver", "real_input_sent",
        "dry_run_driver_history_len", "all_driver_results_dry_run", "completed",
        "steps_executed", "reason", "verdicts", "time_summary_steps", "history_text",
    }


def test_run_dry_demo_rejects_unknown_fixture_direct_call():
    with pytest.raises(ValueError, match="demo-save"):
        cli.run_dry_demo("保存", fixture="not-exist")


def test_parser_fixture_default_and_choice():
    p = cli.build_parser()
    assert p.parse_args(["dry-demo"]).fixture is None
    assert p.parse_args(["dry-demo", "--fixture", "demo-save"]).fixture == "demo-save"


class _CountingOfflineUia:
    """记录构造次数的假 UIAProprioceptor，接口对齐但绝不触真实桌面。"""

    instances: list["_CountingOfflineUia"] = []

    def __init__(self) -> None:
        self.__class__.instances.append(self)
        self.scan_calls = 0
        self._elements = cli.build_demo_save_fixture_elements()

    def scan(self, hwnd=None, max_nodes=1000, max_depth=12, timeout_s=4.0):
        self.scan_calls += 1
        return list(self._elements), 10001

    def foreground_info(self):
        return {"hwnd": 10001, "title": "离线Mock", "pid": 1}


def test_default_dry_demo_constructs_real_uia_proprioceptor(monkeypatch):
    import neurocu.runtime as rt_mod

    _CountingOfflineUia.instances = []
    monkeypatch.setattr(rt_mod, "UIAProprioceptor", _CountingOfflineUia)
    res = cli.run_dry_demo("保存")
    assert len(_CountingOfflineUia.instances) == 1
    assert _CountingOfflineUia.instances[0].scan_calls >= 1
    assert "fixture" not in res
    assert res["is_dry_run_driver"] is True and res["real_input_sent"] is False


def test_fixture_dry_demo_construction_count_zero(monkeypatch):
    import neurocu.runtime as rt_mod

    _CountingOfflineUia.instances = []
    monkeypatch.setattr(rt_mod, "UIAProprioceptor", _CountingOfflineUia)
    res = cli.run_dry_demo("保存", fixture="demo-save")
    assert _CountingOfflineUia.instances == []
    assert res["fixture"] == "demo-save" and res["completed"] is True
    assert res["is_dry_run_driver"] is True and res["real_input_sent"] is False
