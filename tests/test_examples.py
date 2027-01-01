# -*- coding: utf-8 -*-
"""tests/test_examples.py — NeuroCU 标准示例套件与离线回放器的真实子进程验收（≥25 断言测试）。

运行（cwd=本目录所在作业/仓库根）：
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<主树>/src NEUROCU_SRC=<主树>/src \
  C:/Python313/python.exe -B -m pytest tests -p no:cacheprovider -o addopts="" -q

主树定位：环境变量 NEUROCU_SRC 优先；否则按仓库布局自动探测（兼容作业目录与主树 tests/ 两种放置）。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

JOB_DIR = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = JOB_DIR / "examples"
SCRIPTS = [
    "01_quickstart_dryrun.py",
    "02_fovea_saccade_vision.py",
    "03_working_memory_episodic.py",
    "04_stagnation_and_safety.py",
    "05_skill_recovery_loop.py",
]


def _src_root() -> Path:
    env = os.environ.get("NEUROCU_SRC")
    if env:
        return Path(env)
    for cand in (JOB_DIR / "src", JOB_DIR.parents[1] / "src"):
        if (cand / "neurocu").is_dir():
            return cand
    raise RuntimeError("找不到主树 src：请设置 NEUROCU_SRC")


SRC = _src_root()


def _pycache_snapshot() -> set[str]:
    return {str(p) for p in (SRC / "neurocu").rglob("__pycache__")}


# 模块导入即记录基线（早于任何示例子进程），末尾测试对比确保零新增 __pycache__
_PYCACHE_BASELINE = _pycache_snapshot()


def _env() -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["NEUROCU_SRC"] = str(SRC)
    return env


def _run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", str(script), *args],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=str(JOB_DIR), env=_env(), timeout=240)


def _parse_result(stdout: str) -> dict:
    lines = [l for l in stdout.splitlines() if l.startswith("RESULT_JSON: ")]
    assert lines, "stdout 缺少 RESULT_JSON: 行"
    return json.loads(lines[-1][len("RESULT_JSON: "):])


@pytest.fixture(scope="session")
def example_runs():
    runs = {}
    for name in SCRIPTS:
        proc = _run(EXAMPLES_DIR / name)
        payload = _parse_result(proc.stdout) if proc.returncode == 0 else None
        runs[name] = {"proc": proc, "payload": payload}
    return runs


@pytest.fixture(scope="session")
def built_html(example_runs):
    with tempfile.TemporaryDirectory(prefix=".qa_html_", dir=str(JOB_DIR)) as tmp:
        out = Path(tmp) / "showcase.html"
        proc = _run(EXAMPLES_DIR / "build_showcase_html.py", "--out", str(out))
        assert proc.returncode == 0, f"build 失败: {proc.stderr[-1200:]}"
        html = out.read_text(encoding="utf-8")
    m = re.search(r'<script id="payload" type="application/json">(.*?)</script>', html, re.S)
    assert m, "HTML 缺少内嵌 payload"
    payload = json.loads(m.group(1))
    return {"html": html, "payload": payload, "proc": proc}


# ---------------------------------------------------------------- 退出码
@pytest.mark.parametrize("name", SCRIPTS)
def test_example_exit_zero(example_runs, name):
    proc = example_runs[name]["proc"]
    assert proc.returncode == 0, f"{name} 退出码 {proc.returncode}: {proc.stderr[-800:]}"


# ---------------------------------------------------------------- RESULT_JSON 与 passed
@pytest.mark.parametrize("name", SCRIPTS)
def test_example_result_json_passed(example_runs, name):
    payload = example_runs[name]["payload"]
    assert isinstance(payload, dict)
    assert payload["passed"] is True
    assert payload["example"] == name[:-3]
    assert isinstance(payload["modules"], list) and payload["modules"]
    assert all(m.startswith("neurocu.") for m in payload["modules"])


# ---------------------------------------------------------------- trace 结构合规
@pytest.mark.parametrize("name", SCRIPTS)
def test_example_trace_schema(example_runs, name):
    trace = example_runs[name]["payload"]["trace"]
    assert isinstance(trace, list) and len(trace) >= 4, f"{name} trace 少于 4 步"
    for i, st in enumerate(trace):
        assert isinstance(st["title"], str) and st["title"], f"step{i} title"
        assert isinstance(st["desc"], str) and st["desc"], f"step{i} desc"
        xy = st["focus_xy"]
        assert isinstance(xy, list) and len(xy) == 2, f"step{i} focus_xy"
        assert all(isinstance(v, (int, float)) and 0.0 <= v <= 1.0 for v in xy), f"step{i} focus_xy 越界"
        assert st["gate"] in ("allow", "block"), f"step{i} gate"
        if "wm_slots" in st:
            w = st["wm_slots"]
            assert isinstance(w, int) and not isinstance(w, bool) and 0 <= w <= 7, f"step{i} wm_slots"
        assert isinstance(st["classes"], list) and st["classes"], f"step{i} classes"
        assert all(c.startswith("neurocu.") for c in st["classes"]), f"step{i} 类名必须来自主树"
        assert isinstance(st["extra"], dict) and st["extra"], f"step{i} extra"


# ---------------------------------------------------------------- 各示例语义断言
def test_01_approval_gate_semantics(example_runs):
    trace = example_runs[SCRIPTS[0]]["payload"]["trace"]
    extras = [st["extra"] for st in trace]
    assert any(e.get("decision") == "needs_approval" and e.get("verdict") == "needs_approval" for e in extras)
    approved = [e for e in extras if e.get("reason") == "approved_token_consumed"]
    assert approved and approved[0]["token_id"].startswith("appr_")
    assert any(e.get("evidence_level") == 4 and e.get("passed") is True for e in extras)
    assert {st["gate"] for st in trace} == {"allow", "block"}


def test_02_reafference_semantics(example_runs):
    trace = example_runs[SCRIPTS[1]]["payload"]["trace"]
    by_reason = {st["extra"].get("reason"): st["extra"] for st in trace}
    assert "self_scroll_reafference_remapped" in by_reason
    assert by_reason["self_scroll_reafference_remapped"]["should_interrupt_planner"] is False
    assert "saccade_suppressed_self_motion" in by_reason
    popup = [st for st in trace if st["extra"].get("popup_area")]
    assert popup and popup[0]["extra"]["should_interrupt_planner"] is True
    assert popup[0]["extra"]["popup_area"] >= 6000
    assert trace[0]["extra"]["fovea_count"] >= 1


def test_03_memory_semantics(example_runs):
    trace = example_runs[SCRIPTS[2]]["payload"]["trace"]
    ex = {st["title"]: st["extra"] for st in trace}
    hit = ex["联想检索出避坑经验"]
    assert hit["caution"] is True and hit["hit_trace_id"] == "ep_fail_overwrite"
    fb = ex["避坑成功并反馈计数"]
    assert fb["success_count_after"] == fb["success_count_before"] + 1
    assert fb["score_after"] > fb["score_before"]
    ev = ex["7±2 容量淘汰"]
    assert ev["window_size"] == 7 and ev["evicted_titles"] and ev["pinned_kept"] is True
    assert max(st.get("wm_slots", 0) for st in trace) == 7
    assert "api_key" not in ex["子目标栈与 pinned 保护"]["sanitized_meta_keys"]


def test_04_stagnation_safety_semantics(example_runs):
    trace = example_runs[SCRIPTS[3]]["payload"]["trace"]
    ex = {st["title"]: st["extra"] for st in trace}
    assert ex["重复点击触发 warn"]["level"] == "warn"
    assert ex["升级 switch_strategy"]["level"] == "switch_strategy"
    assert ex["熔断 halt_for_review"]["level"] == "halt_for_review"
    assert ex["状态推进恢复 ok"]["final_level"] == "ok"
    assert ex["高危无审批拦截"]["decision"] == "needs_approval"
    assert ex["禁区坐标硬拒绝"]["decision"] == "deny"
    assert ex["提示注入劫持拦截"]["decision"] == "needs_approval"
    assert ex["提示注入劫持拦截"]["reason"] == "high_injection_requires_human_token"
    ok = ex["合法审批放行+防重放"]
    assert ok["decision"] == "allow" and ok["replay_reason"] == "token_replay_rejected"


def test_05_skill_recovery_semantics(example_runs):
    trace = example_runs[SCRIPTS[4]]["payload"]["trace"]
    ex = {st["title"]: st["extra"] for st in trace}
    promo = ex["L4 证据晋升技能组块"]
    assert promo["rejected_l1_id"] == "" and promo["skill_id"].startswith("sk_")
    rp = ex["零模型重放+局部重规划"]
    assert rp["ok"] is True and rp["replanned"] is True and rp["steps_executed"] >= 3
    levels = [ex[t]["level"] for t in
              ("L1 局部轻纠偏", "L2 安全弹窗清理", "L3 深度重绑定", "L5 安全红线人工接管")]
    assert levels == [1, 2, 3, 5]
    assert ex["L5 安全红线人工接管"]["terminate_action"] is True


# ---------------------------------------------------------------- 源码静态检查
@pytest.mark.parametrize("name", SCRIPTS)
def test_source_imports_real_neurocu(name):
    src = (EXAMPLES_DIR / name).read_text(encoding="utf-8")
    assert re.search(r"^from neurocu\.", src, re.M), f"{name} 未真实 import 主树 neurocu 包"
    assert "class DryRunDriver" not in src and "class PredictiveVerifier" not in src, "禁止自写假类冒充主树"


@pytest.mark.parametrize("name", SCRIPTS)
def test_source_env_configurable_no_hardcode(name):
    src = (EXAMPLES_DIR / name).read_text(encoding="utf-8")
    assert 'os.environ.get("NEUROCU_SRC"' in src, f"{name} 必须支持 NEUROCU_SRC 环境变量"
    assert 'Path(__file__).resolve().parents[1] / "src"' in src, f"{name} 必须有仓库相对默认路径"
    for bad in ("D:" + chr(92) + "Desk" + "top", "D" + ":" + "/" + "Desk" + "top", "C" + ":" + "/" + "Python" + "313", "C" + ":" + chr(92) + "Python" + "313", "ti" + "an"):
        assert bad not in src, f"{name} 硬编码个人路径: {bad}"
    for banned_lib in ("pyautogui", "pynput", "requests", "urllib.request", "http.client"):
        assert banned_lib not in src, f"{name} 引入违禁依赖 {banned_lib}"


# ---------------------------------------------------------------- HTML 构建与合规
def test_build_showcase_exit_zero(built_html):
    assert built_html["proc"].returncode == 0
    assert len(built_html["payload"]["scenes"]) == 5


def test_html_size_over_25kb(built_html):
    assert len(built_html["html"].encode("utf-8")) > 25 * 1024


def test_html_no_script_src(built_html):
    assert "<script src" not in built_html["html"].lower()


def test_html_no_external_href(built_html):
    low = built_html["html"].lower()
    assert 'href="http' not in low and "href='http" not in low
    assert "<link" not in low, "禁止任何 link 外部资源标签"


def test_html_no_external_url(built_html):
    low = built_html["html"].lower()
    assert "url(http" not in low
    assert "@import" not in low
    assert "cdn." not in low


def test_html_contains_fang_title_and_cards(built_html):
    html = built_html["html"]
    assert "NeuroCU 仿生人脑 Computer Use · 六大仿生根儿实跑回放" in html
    for marker in ("① 中央凹视觉与扫视", "② 双通路", "③ 预测编码与伴随放电",
                   "④ 基底节技能组块", "⑤ 前额叶安全抑制", "⑥ L1–L5 分级自愈"):
        assert marker in html, f"缺少机制卡片 {marker}"
    assert html.count("<svg viewBox=") >= 6


def test_html_contains_all_real_trace_titles(built_html, example_runs):
    html = built_html["html"]
    for name in SCRIPTS:
        for st in example_runs[name]["payload"]["trace"]:
            assert st["title"] in html, f"HTML 缺少 {name} 的步骤 {st['title']}"


def test_html_payload_matches_subprocess_runs(built_html, example_runs):
    scenes = {s["id"]: s for s in built_html["payload"]["scenes"]}
    for name in SCRIPTS:
        payload = example_runs[name]["payload"]
        scene = scenes[payload["example"]]
        assert len(scene["trace"]) == len(payload["trace"])
        for got, want in zip(scene["trace"], payload["trace"]):
            assert got["title"] == want["title"]
            assert got["gate"] == want["gate"]
            assert got["focus_xy"] == want["focus_xy"]
            # 类名/extra 语义字段一致（token_id 等随机值只比对键集合）
            assert got["classes"] == want["classes"]
            assert set(got["extra"]) == set(want["extra"])


def test_html_has_replay_controls(built_html):
    html = built_html["html"]
    for el in ('id="btnPrev"', 'id="btnPlay"', 'id="btnNext"', 'id="slider"',
               'id="cv"', 'id="wmSlots"', 'id="gateBadge"', 'id="surpriseBar"'):
        assert el in html, f"回放器缺少控件 {el}"


# ---------------------------------------------------------------- 零污染检查
def test_examples_dir_no_pycache():
    assert not list(EXAMPLES_DIR.rglob("__pycache__")), "examples 目录出现 __pycache__"
    assert not list((JOB_DIR / "tests").rglob("__pycache__")), "tests 目录出现 __pycache__"


def test_src_no_new_pycache():
    now = _pycache_snapshot()
    added = now - _PYCACHE_BASELINE
    assert not added, f"主树 src 新增 __pycache__: {sorted(added)[:5]}"
