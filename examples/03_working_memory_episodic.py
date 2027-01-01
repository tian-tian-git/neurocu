# -*- coding: utf-8 -*-
"""03 · 工作记忆与情景联想：WorkingMemory(7±2/pinned/子目标栈) + EpisodicMemory(避坑检索/反馈)。

演示：失败教训入库 → 相似上下文检索出 caution 避坑经验 → 换正确做法成功 →
record_feedback 计数变化影响后续权重；build_context_packet 输出慢脑紧凑上下文。
仓库根目录运行：python examples/03_working_memory_episodic.py（NEUROCU_SRC 可配）
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("NEUROCU_SRC", str(Path(__file__).resolve().parents[1] / "src")))

from neurocu.working_memory import EpisodicMemory, WorkingMemory

WM_XY = [0.28, 0.86]  # 回放画布中工作记忆面板位置（归一化）


def main():
    wm = WorkingMemory(capacity=7, max_depth=5)
    ep = EpisodicMemory(clock=lambda: 1_800_000_000.0)
    trace = []

    def add(title, desc, g, classes, returned, slots):
        trace.append({"title": title, "desc": desc, "focus_xy": WM_XY, "gate": g,
                      "wm_slots": int(slots), "classes": classes, "extra": returned})

    # 1) 子目标栈 + pinned 保护 + 敏感 meta 脱敏
    wm.push_subgoal("导出季度报表", pinned=True, meta={"goal_owner": "财务部", "api_key": "SHOULD_BE_DROPPED"})
    wm.push_subgoal("打开另存为对话框")
    sg = wm.push_subgoal("填写文件名")
    stack = wm.subgoal_stack()
    add("子目标栈与 pinned 保护", "压栈 3 层子目标；根目标 pinned=True 永不被深度淘汰；meta 中 api_key 敏感键在存储层即被剔除。",
        "allow", ["neurocu.working_memory.WorkingMemory"],
        {"stack_titles": [s["title"] for s in stack], "top_seq": sg.seq,
         "root_pinned": stack[0]["pinned"], "sanitized_meta_keys": sorted(stack[0]["meta"].keys())},
        len(stack))

    # 2) 失败教训入库（海马体）
    ep.add_trace("ep_fail_overwrite", context_tags=["另存为", "报表", "excel"],
                 ui_signature="另存为 对话框 文件名 输入框", goal="导出季度报表",
                 outcome="failure", lesson="直接点保存会覆盖同名旧报表；必须先改文件名再保存",
                 created_at=1_799_990_000.0)
    wm.remember_step("click", "点击保存(旧文件名 report_q4.xlsx)", "failure", state_digest="dlg_v1")
    add("失败教训入库", "同名覆盖事故写成 EpisodicTrace(outcome=failure)；失败步骤进入工作记忆环形窗口。",
        "block", ["neurocu.working_memory.EpisodicMemory", "neurocu.working_memory.WorkingMemory"],
        {"trace_id": "ep_fail_overwrite", "outcome": "failure", "episodic_size": len(ep),
         "recent_outcomes": [s["outcome"] for s in wm.recent_steps()]},
        len(wm.recent_steps()))

    # 3) 第二次相似上下文 → 检索出 caution 避坑经验
    hits = ep.retrieve(query_tags=["另存为", "报表", "excel"],
                       query_ui_signature="另存为 对话框 文件名 输入框", goal="导出季度报表", top_k=3)
    top = hits[0]
    add("联想检索出避坑经验", "IDF 标签 + UI token + goal 相似打分：failure 教训命中榜首且 caution=True，lesson 提示先改文件名。",
        "allow", ["neurocu.working_memory.EpisodicMemory"],
        {"hit_trace_id": top.trace_id, "score": round(top.score, 6), "caution": top.caution,
         "lesson": top.lesson, "n_hits": len(hits)},
        len(wm.recent_steps()))

    # 4) 采纳经验：改名另存成功 + record_feedback
    wm.remember_step("type_text", "文件名改为 report_q4_v2.xlsx", "success", state_digest="dlg_v2")
    wm.remember_step("click", "点击保存（新文件名）", "success", state_digest="saved_v2")
    fb = ep.record_feedback("ep_fail_overwrite", success=True)
    hits2 = ep.retrieve(query_tags=["另存为", "报表", "excel"],
                        query_ui_signature="另存为 对话框 文件名 输入框", goal="导出季度报表")
    add("避坑成功并反馈计数", "改文件名后保存成功；record_feedback(success=True) 使教训 success_count 0→1，后续检索权重上调。",
        "allow", ["neurocu.working_memory.EpisodicMemory", "neurocu.working_memory.WorkingMemory"],
        {"success_count_before": 0, "success_count_after": fb.success_count,
         "fail_count": fb.fail_count, "score_before": round(top.score, 6),
         "score_after": round(hits2[0].score, 6), "caution_after": hits2[0].caution},
        len(wm.recent_steps()))

    # 5) 容量淘汰：灌满 7 格触发 LRU 淘汰（pinned 步骤受保护）
    wm.remember_step("click", "锚点步骤(pinned)", "success", state_digest="anchor", pinned=True)
    n_before_fill = len(wm.recent_steps())
    evicted = []
    for i in range(4):
        wm.remember_step("scroll", f"浏览结果页 第{i + 1}屏", "success", state_digest=f"page_{i}")
    events = wm.eviction_events()
    evicted = [e["title"] for e in events if e["kind"] == "step"]
    steps_now = wm.recent_steps()
    add("7±2 容量淘汰", "环形窗口满 7 触发淘汰：最旧非 pinned 步骤先出局，pinned 锚点保留；淘汰事件完整留痕。",
        "allow", ["neurocu.working_memory.WorkingMemory"],
        {"capacity": 7, "window_size": len(steps_now), "wm_before_fill": n_before_fill,
         "evicted_titles": evicted, "pinned_kept": any(s["pinned"] for s in steps_now),
         "eviction_reasons": sorted({e["reason"] for e in events})},
        len(steps_now))

    # 6) 慢脑紧凑上下文包
    ctx = wm.build_context_packet(max_steps=5, max_traces=2, episodic=ep,
                                  current_query_tags=["另存为", "报表"],
                                  current_ui="另存为 对话框 文件名 输入框", goal="导出季度报表")
    add("build_context_packet", "子目标路径 + 最近 5 步摘要 + top2 相关经验打包成 JSON 安全的慢脑上下文，含 caution 与 lesson。",
        "allow", ["neurocu.working_memory.WorkingMemory", "neurocu.working_memory.EpisodicMemory"],
        {"subgoal_path": ctx["subgoal_path"], "n_recent_steps": len(ctx["recent_steps"]),
         "experiences": ctx["experiences"], "json_bytes": len(json.dumps(ctx, ensure_ascii=False))},
        len(wm.recent_steps()))

    passed = (top.caution and top.trace_id == "ep_fail_overwrite"
              and fb.success_count == 1 and hits2[0].score > top.score
              and len(evicted) >= 1 and len(steps_now) == 7
              and stack[0]["pinned"] and "api_key" not in stack[0]["meta"]
              and len(ctx["experiences"]) >= 1 and len(trace) >= 4)
    print("== 03 工作记忆与情景联想 ==")
    for t in trace:
        print(f"  [wm={t.get('wm_slots', '-')}] {t['title']}")
    print(f"  caution 命中={top.trace_id} score={top.score:.4f}，反馈后 score={hits2[0].score:.4f}，淘汰 {len(evicted)} 条")
    print("RESULT_JSON: " + json.dumps(
        {"example": "03_working_memory_episodic", "passed": bool(passed),
         "modules": sorted({c for t in trace for c in t["classes"]}), "trace": trace},
        ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())