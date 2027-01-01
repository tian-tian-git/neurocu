# -*- coding: utf-8 -*-
"""01 · 快速上手：DryRunDriver 零真实输入 + SecurityGate 审批闸 + PredictiveVerifier 预测验证。

仓库根目录直接运行：python examples/01_quickstart_dryrun.py
主树定位：环境变量 NEUROCU_SRC 优先，默认相对仓库布局 ../src。
全程内存假屏幕（contracts.ScreenPacket 真实契约），零抓屏、零真实键鼠、零网络。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("NEUROCU_SRC", str(Path(__file__).resolve().parents[1] / "src")))

from neurocu.contracts import ActionType, BBox, MotorAction, ScreenPacket, UIElement
from neurocu.drivers import DryRunDriver
from neurocu.chunks_reflex import PredictiveVerifier
from neurocu.safety import ApprovalLedger, ForbiddenZoneGuard, PromptInjectionShield, SecurityGate

W, H = 1280, 800


def packet(seq, texts=(), fields=None):
    return ScreenPacket(
        width=W, height=H, frame_seq=seq, timestamp_ms=float(seq),
        ui_elements=[
            UIElement(index=1, name="保存", control_type="Button", bbox=BBox(240, 170, 120, 44)),
            UIElement(index=2, name="文件名", control_type="Edit", bbox=BBox(430, 240, 260, 40)),
            UIElement(index=3, name="提交订单", control_type="Button", bbox=BBox(800, 610, 150, 48)),
        ],
        foreground_hwnd=1, foreground_title="NeuroCU 演示窗口",
        signals={"visible_texts": list(texts), "field_values": dict(fields or {})},
    )


def vclock():
    t = [0.0]
    return (lambda: t[0]), (lambda ms: t.__setitem__(0, t[0] + ms))


def main():
    drv = DryRunDriver()
    ledger = ApprovalLedger()
    gate = SecurityGate(ledger, ForbiddenZoneGuard(forbidden_boxes=[BBox(1050, 690, 200, 90)]),
                        PromptInjectionShield())
    ver = PredictiveVerifier()
    before = packet(1)
    trace = []

    def add(title, desc, xy, g, classes, returned):
        trace.append({"title": title, "desc": desc,
                      "focus_xy": [round(xy[0] / W, 4), round(xy[1] / H, 4)],
                      "gate": g, "classes": classes, "extra": returned})

    add("构造内存屏幕契约", "按 contracts.ScreenPacket 真实字段构造最小内存观测：3 个 UIElement + signals，零抓屏零键鼠。",
        (640, 400), "allow", ["neurocu.contracts.ScreenPacket", "neurocu.contracts.UIElement"],
        {"frame_seq": before.frame_seq, "n_elements": len(before.ui_elements), "size": [W, H]})

    results = []
    plans = [
        (MotorAction(ActionType.CLICK, x=300, y=192, expected={"text_present": ["已保存"]}),
         packet(2, texts=["已保存"]), None, "点击「保存」并预测验证"),
        (MotorAction(ActionType.TYPE_TEXT, x=560, y=260, text="report_2027.txt",
                     expected={"target_value": "report_2027.txt"}),
         packet(3, fields={"文件名": "report_2027.txt"}), BBox(430, 240, 260, 40), "输入文件名并验证 target_value"),
    ]
    for act, after, focus_rect, title in plans:
        decision, reason = gate.evaluate(act, resolved_point=(act.x, act.y), active_focus_rect=focus_rect)
        res = drv.execute(act)
        clk, slp = vclock()
        rep = ver.verify(act, res, before, lambda: after, clock_fn=clk, sleep_fn=slp)
        results.append(rep.passed)
        add(title, f"SecurityGate={decision}/{reason}；DryRun verdict={res.verdict}；语义后置条件防抖收敛到 L{rep.evidence_level}。",
            (act.x, act.y), "allow" if decision == "allow" else "block",
            ["neurocu.safety.SecurityGate", "neurocu.drivers.DryRunDriver", "neurocu.chunks_reflex.PredictiveVerifier"],
            {"decision": decision, "reason": reason, "verdict": res.verdict, "passed": rep.passed,
             "evidence_level": rep.evidence_level, "surprise": rep.surprise, "verify_reason": rep.reason})
        before = after

    crit = MotorAction(ActionType.CLICK, x=875, y=634, risk="critical", expected={"text_present": ["订单已提交"]})
    d1, r1 = gate.evaluate(crit, resolved_point=(875, 634))
    blocked = drv.execute(crit)
    add("高危动作无审批被拦截", f"risk=critical：SecurityGate={d1}/{r1}；驱动层同样返回 verdict={blocked.verdict}（L0 未派发）。",
        (875, 634), "block", ["neurocu.safety.SecurityGate", "neurocu.drivers.DryRunDriver"],
        {"decision": d1, "reason": r1, "verdict": blocked.verdict, "evidence_level": int(blocked.evidence_level)})

    tok = ledger.issue_token(crit, (875, 634), roi_hash="0" * 16, context_tag="demo")
    d2, r2 = gate.evaluate(crit, resolved_point=(875, 634), current_roi_hash="0" * 16,
                           context_tag="demo", approval_token=tok)
    crit.meta["approval_token"] = tok.token_id
    res = drv.execute(crit)
    after = packet(4, texts=["订单已提交"])
    clk, slp = vclock()
    rep = ver.verify(crit, res, before, lambda: after, clock_fn=clk, sleep_fn=slp)
    results.append(rep.passed)
    add("人工审批令牌放行", f"HMAC 令牌签发并原子核销：{d2}/{r2}；执行后预测验证 L{rep.evidence_level}，surprise={rep.surprise}。",
        (875, 634), "allow",
        ["neurocu.safety.ApprovalLedger", "neurocu.safety.SecurityGate", "neurocu.chunks_reflex.PredictiveVerifier"],
        {"decision": d2, "reason": r2, "token_id": tok.token_id, "verdict": res.verdict,
         "passed": rep.passed, "evidence_level": rep.evidence_level, "surprise": rep.surprise})

    passed = (d1 == "needs_approval" and blocked.verdict == "needs_approval"
              and d2 == "allow" and all(results) and drv.allow_real_input is False and len(trace) >= 4)
    print("== 01 快速上手：DryRun + 安全审批 + 预测验证 ==")
    for t in trace:
        print(f"  [{t['gate']:5s}] {t['title']}")
    print(f"  驱动 allow_real_input={drv.allow_real_input}，历史动作 {len(drv.history)} 条，全部零真实输入。")
    print("RESULT_JSON: " + json.dumps(
        {"example": "01_quickstart_dryrun", "passed": bool(passed),
         "modules": sorted({c for t in trace for c in t["classes"]}), "trace": trace},
        ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())