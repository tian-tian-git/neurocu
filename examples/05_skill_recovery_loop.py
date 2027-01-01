# -*- coding: utf-8 -*-
"""05 · 技能沉淀与分级自愈：SkillChunkLibrary 晋升/查询/安全重放 + RecoveryEngine L1→L5 轨迹。

演示：L4 已验证轨迹晋升入库（L1 拒绝）→ 零模型重放（局部后缀重规划）→
模拟失败序列驱动 RecoveryEngine 输出 L1 轻纠偏 / L2 弹窗清理 / L3 深度重绑 / L5 人工接管。
技能库 storage_dir 用 examples/ 下的临时子目录（运行完即自动清理），只写本目录树。
仓库根目录运行：python examples/05_skill_recovery_loop.py（NEUROCU_SRC 可配）
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.environ.get("NEUROCU_SRC", str(Path(__file__).resolve().parents[1] / "src")))

from neurocu.contracts import ActionType, EvidenceLevel, MotorAction, MotorResult, TargetRef
from neurocu.chunks_reflex import SkillChunkLibrary, VerificationReport
from neurocu.recovery import FailureKind, FailureObservation, RecoveryEngine, RecoveryLevel

W, H = 1280, 800


def main():
    trace = []

    def add(title, desc, xy, g, classes, returned):
        trace.append({"title": title, "desc": desc,
                      "focus_xy": [round(xy[0] / W, 4), round(xy[1] / H, 4)],
                      "gate": g, "classes": classes, "extra": returned})

    steps = [
        MotorAction(ActionType.CLICK, target=TargetRef.by_name("另存为"), x=300, y=192),
        MotorAction(ActionType.TYPE_TEXT, target=TargetRef.by_name("文件名"), x=560, y=260, text="report_q4.xlsx"),
        MotorAction(ActionType.CLICK, target=TargetRef.by_name("保存"), x=760, y=560),
    ]
    with tempfile.TemporaryDirectory(prefix=".skills_tmp_", dir=str(Path(__file__).resolve().parent)) as tmp:
        lib = SkillChunkLibrary(storage_dir=tmp, min_evidence_to_promote=4)

        # 1) 证据不足拒绝入库，L4 已验证轨迹晋升
        rejected = lib.record_success("导出季度报表并另存为", "app:excel_demo", steps,
                                      evidence_level=int(EvidenceLevel.L1_DISPATCHED))
        skill_id = lib.record_success("导出季度报表并另存为", "app:excel_demo", steps,
                                      evidence_level=int(EvidenceLevel.L4_LOCAL_POSTCOND), tag="报表导出")
        rec = lib.get(skill_id)
        add("L4 证据晋升技能组块", f"L1 未验证轨迹被拒绝（返回空 id）；L4 轨迹晋升为 {skill_id}，canonical sha256 去重 + HMAC 完整性防篡改。",
            (760, 560), "allow", ["neurocu.chunks_reflex.SkillChunkLibrary", "neurocu.contracts.MotorAction"],
            {"rejected_l1_id": rejected, "skill_id": skill_id, "status": rec.status,
             "n_steps": len(rec.steps), "content_sha256_12": rec.content_sha256[:12]})

        # 2) 查询：同应用指纹优先 + Token Jaccard
        matches = lib.query("把季度报表导出另存为一份", "app:excel_demo", k=3)
        m0 = matches[0]
        add("技能查询命中", "query(任务文本, 应用指纹)：同指纹 +0.6，Token Jaccard 相似度加权，命中已入库组块。",
            (300, 192), "allow", ["neurocu.chunks_reflex.SkillChunkLibrary"],
            {"top_skill_id": m0.record.skill_id, "score": m0.score, "app_match": m0.app_match,
             "n_matches": len(matches)})

        # 3) 零模型安全重放：每步当前解析 + 第 2 步失败时局部后缀重规划
        exec_log = []
        fail_once = {"idx2_failed": False}

        def bind_exec(act: MotorAction) -> MotorResult:
            exec_log.append(act.action_type.value)
            return MotorResult(action=act, verdict="dry_run",
                               evidence_level=EvidenceLevel.L1_DISPATCHED,
                               executed_point=act.point_hint(), detail="memory fake executor")

        def verify(act: MotorAction, res: MotorResult) -> VerificationReport:
            if act.action_type == ActionType.TYPE_TEXT and not fail_once["idx2_failed"]:
                fail_once["idx2_failed"] = True
                return VerificationReport(passed=False, evidence_level=1, surprise=0.7,
                                          elapsed_ms=5.0, reason="stale_focus_simulated")
            return VerificationReport(passed=True, evidence_level=4, surprise=0.05,
                                      elapsed_ms=5.0, reason="postcondition_converged")

        def replan(idx, act, rep):
            fixed = MotorAction(ActionType.TYPE_TEXT, target=TargetRef.by_name("文件名"),
                                x=560, y=260, text="report_q4.xlsx",
                                meta={"replanned_from": rep.reason})
            return [fixed] + [s for s in steps[idx + 1:]]

        rp = lib.replay(skill_id, bind_exec, verify, replan_suffix_fn=replan)
        add("零模型重放+局部重规划", "replay 每步走 bind_and_exec_fn 当前解析；第 2 步模拟失败触发 replan_suffix_fn 局部后缀补丁（不整条重来），最终 ok=True。",
            (560, 260), "allow",
            ["neurocu.chunks_reflex.SkillChunkLibrary", "neurocu.chunks_reflex.VerificationReport"],
            {"ok": rp["ok"], "steps_executed": rp["steps_executed"], "replanned": rp["replanned"],
             "status": rp["status"], "exec_actions": exec_log, "reason": rp["reason"]})

    # 4–7) RecoveryEngine：L1 → L2 → L3 → L5 决策轨迹
    eng = RecoveryEngine(seed=20270101)
    task, step = "task_export", "step_save"

    def obs(kind, attempt, **kw):
        return FailureObservation(task_id=task, step_id=step, attempt_index=attempt,
                                  action_type="click", failure_kind=kind,
                                  evidence_level_reached=1, expected_evidence=4, **kw)

    o1 = obs(FailureKind.NO_EFFECT, 0)
    p1 = eng.decide(o1)
    eng.record_outcome(task, step, p1, success=False, obs=o1)
    add("L1 局部轻纠偏", "首次 no_effect：wait 300ms + re_observe，零模型亚毫秒决策，指数退避冷却。",
        (760, 560), "allow", ["neurocu.recovery.RecoveryEngine", "neurocu.recovery.FailureObservation"],
        {"level": p1.level, "strategy": p1.strategy, "cooldown_ms": p1.cooldown_ms,
         "actions": p1.suggested_actions})

    o2 = obs(FailureKind.OCCLUDED_BY_DIALOG, 1)
    p2 = eng.decide(o2)
    eng.record_outcome(task, step, p2, success=False, obs=o2)
    add("L2 安全弹窗清理", "目标被弹窗遮挡：只允许 esc/安全关闭白名单（取消/关闭），严禁盲点「确定/删除」。",
        (640, 300), "allow", ["neurocu.recovery.RecoveryEngine"],
        {"level": p2.level, "strategy": p2.strategy, "actions": p2.suggested_actions,
         "rebind_target": p2.rebind_target})

    o3 = obs(FailureKind.EVIDENCE_MISMATCH, 2)
    p3 = eng.decide(o3)
    eng.record_outcome(task, step, p3, success=False, obs=o3)
    add("L3 深度重绑定", "连续失败 streak≥2：升级 refresh_uia + ocr_locate + template_match 全量重绑（仍为本地确定性路径）。",
        (560, 260), "allow", ["neurocu.recovery.RecoveryEngine"],
        {"level": p3.level, "strategy": p3.strategy, "cooldown_ms": p3.cooldown_ms,
         "actions": [a["op"] for a in p3.suggested_actions]})

    o4 = obs(FailureKind.FORBIDDEN_BLOCKED, 3)
    p4 = eng.decide(o4)
    eng.record_outcome(task, step, p4, success=False, obs=o4)
    stats = eng.stats()
    add("L5 安全红线人工接管", "failure_kind=forbidden_blocked 触发硬红线：terminate_action=True + request_human=True，绝不自动绕过禁区。",
        (1120, 730), "block", ["neurocu.recovery.RecoveryEngine", "neurocu.recovery.RecoveryLevel"],
        {"level": p4.level, "strategy": p4.strategy, "terminate_action": p4.terminate_action,
         "request_human": p4.request_human, "decisions": stats["decisions"],
         "global_consecutive_failures": stats["global_consecutive_failures"]})

    passed = (rejected == "" and skill_id.startswith("sk_") and m0.record.skill_id == skill_id
              and rp["ok"] and rp["replanned"]
              and p1.level == int(RecoveryLevel.L1_LOCAL_CORRECT)
              and p2.level == int(RecoveryLevel.L2_DIALOG_FOCUS)
              and p3.level == int(RecoveryLevel.L3_DEEP_REBIND)
              and p4.level == int(RecoveryLevel.L5_HUMAN_TAKEOVER)
              and p4.terminate_action and len(trace) >= 4)
    print("== 05 技能沉淀与分级自愈 ==")
    for t in trace:
        print(f"  [{t['gate']:5s}] {t['title']}")
    print(f"  skill={skill_id} replay_ok={rp['ok']} replanned={rp['replanned']}，恢复轨迹 L{p1.level}→L{p2.level}→L{p3.level}→L{p4.level}")
    print("RESULT_JSON: " + json.dumps(
        {"example": "05_skill_recovery_loop", "passed": bool(passed),
         "modules": sorted({c for t in trace for c in t["classes"]}), "trace": trace},
        ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())