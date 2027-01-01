# -*- coding: utf-8 -*-
"""NeuroCU 主运行时：把本体感觉、火控重绑、安全闸、执行驱动、预测验证与时间账本串成闭环。

安全铁律：
- 未显式传入真实驱动时默认 DryRunDriver，绝不自行打开 allow_real_input。
- 安全闸未放行（deny / needs_approval）一律中断该批后续动作（halt-on-blocked）。
- FireTimeBinder 在按下前通过新快照重绑坐标；绑定非 ok 的动作不下发给驱动。
- 默认 recorder=None，只有显式传 record_path 才写录制文件。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Optional

from neurocu.contracts import (
    ActionType, BBox, EvidenceLevel, MotorAction, MotorResult, Point, ScreenPacket, UIElement,
)
from neurocu.chunks_reflex import PredictiveVerifier, SaccadicGate
from neurocu.chunks_reflex.saccade import MotorSignal
from neurocu.cognition import FireTimeBinder
from neurocu.drivers import DryRunDriver
from neurocu.proprio import SpatialWorldModel, UIAProprioceptor
from neurocu.safety import (
    ApprovalLedger, ApprovalToken, ForbiddenZoneGuard, PromptInjectionShield, SecurityGate,
)
from neurocu.telemetry import SessionRecorder, TimeLedger
from neurocu.vision import FovealPacker, build_text_only_packet
from neurocu.vision.screen_capture import WinScreenCapture


def _at_str(action: MotorAction) -> str:
    at = action.action_type
    return at.value if isinstance(at, ActionType) else str(at).lower()


class NeuroCU:
    """主运行时（别名 NeuroRuntime）。"""

    def __init__(
        self,
        driver=None,
        uia=None,
        capture=None,
        enable_safety: bool = True,
        default_timeout_s: float = 60,
        max_steps: int = 30,
        *,
        forbidden_boxes: Optional[list[BBox]] = None,
        record_path: Optional[str] = None,
        verify_after_execute: bool = True,
        safety_gate=None,
        binder=None,
        snapshot_fn: Optional[Callable[[], Any]] = None,
        observe_fn: Optional[Callable[..., ScreenPacket]] = None,
    ) -> None:
        self.driver = driver if driver is not None else DryRunDriver()
        self.uia = uia if uia is not None else UIAProprioceptor()
        self.capture = capture
        self.fovea_packer = FovealPacker()
        self.world_model = SpatialWorldModel()
        self.default_timeout_s = float(default_timeout_s)
        self.max_steps = int(max_steps)
        self.enable_safety = bool(enable_safety)
        self.forbidden_boxes = list(forbidden_boxes or [])
        self.record_path = str(record_path) if record_path else None
        self.verify_after_execute = bool(verify_after_execute)
        self._external_snapshot_fn = snapshot_fn
        self._external_observe_fn = observe_fn

        # 安全闸组合（薄适配在 _evaluate_safety）
        self.safety_ledger = ApprovalLedger() if self.enable_safety else None
        self.forbidden_guard = ForbiddenZoneGuard(forbidden_boxes=self.forbidden_boxes)
        self.shield = PromptInjectionShield() if self.enable_safety else None
        if safety_gate is not None:
            self.safety_gate = safety_gate
        elif self.enable_safety:
            self.safety_gate = SecurityGate(
                self.safety_ledger, self.forbidden_guard, self.shield, allow_normal_auto=True
            )
        else:
            self.safety_gate = None

        # 火控与预测/扫视/时间账本组件
        self.binder = binder if binder is not None else FireTimeBinder(
            forbidden_boxes=self.forbidden_boxes
        )
        self.predictor = PredictiveVerifier()
        self.saccade_gate = SaccadicGate()
        self.ledger = TimeLedger()
        self.recorder: Optional[SessionRecorder] = None
        self.history_text = ""
        self._last_focus_bbox: Optional[BBox] = None
        self._last_screen_wh: tuple[int, int] = (0, 0)

    # ------------------------------------------------------------------ 观测

    def observe(self, hwnd: int | None = None, want_screenshot: bool = False) -> ScreenPacket:
        t0 = time.perf_counter()
        if self._external_observe_fn is not None:
            pkt = self._external_observe_fn(hwnd=hwnd, want_screenshot=want_screenshot)
            if isinstance(pkt, ScreenPacket):
                self.world_model.update(pkt.ui_elements, pkt.foreground_hwnd, time.time() * 1000.0)
                self._last_screen_wh = (pkt.width, pkt.height)
                return pkt

        elements, active_hwnd = self.uia.scan(hwnd=hwnd)
        elements = list(elements or [])
        fg_title = ""
        cursor_pos = None
        if hasattr(self.uia, "foreground_info") and callable(getattr(self.uia, "foreground_info")):
            try:
                info = self.uia.foreground_info() or {}
                info_hwnd = int(info.get("hwnd") or 0)
                if info.get("title") and (info_hwnd == 0 or info_hwnd == active_hwnd):
                    fg_title = str(info.get("title"))
                cur = info.get("cursor")
                if isinstance(cur, (list, tuple)) and len(cur) == 2:
                    cursor_pos = (int(cur[0]), int(cur[1]))
            except Exception:
                fg_title, cursor_pos = "", None

        target_hwnd = int(active_hwnd or (int(hwnd) if hwnd else 0) or 0)
        if want_screenshot:
            if self.capture is None:
                try:
                    self.capture = WinScreenCapture()
                except Exception:
                    self.capture = None
            if self.capture is not None and hasattr(self.capture, "capture_screen"):
                arr, origin = self.capture.capture_screen()
                origin_xy = (0, 0)
                if origin is not None:
                    try:
                        if hasattr(origin, "x") and hasattr(origin, "y"):
                            origin_xy = (int(origin.x), int(origin.y))
                        else:
                            origin_xy = (int(origin[0]), int(origin[1]))
                    except (TypeError, ValueError, IndexError):
                        origin_xy = (0, 0)
                pkt = self.fovea_packer.build_packet(
                    elements=elements,
                    screen_arr=arr,
                    foreground_hwnd=target_hwnd,
                    foreground_title=fg_title,
                    cursor_pos=cursor_pos,
                    frame_seq=self.world_model.update_count + 1,
                    screen_origin=origin_xy,
                )
            else:
                pkt = build_text_only_packet(
                    elements, max_elements=max(40, len(elements)), foreground_title=fg_title,
                    cursor_pos=cursor_pos, frame_seq=self.world_model.update_count + 1,
                    foreground_hwnd=target_hwnd,
                )
        else:
            pkt = build_text_only_packet(
                elements, max_elements=max(40, len(elements)), foreground_title=fg_title,
                cursor_pos=cursor_pos, frame_seq=self.world_model.update_count + 1,
                foreground_hwnd=target_hwnd,
            )
        self.world_model.update(elements, active_hwnd, time.time() * 1000.0)
        self._last_screen_wh = (pkt.width, pkt.height)
        self._last_observe_ms = (time.perf_counter() - t0) * 1000.0
        return pkt

    def _fire_snapshot(self, hwnd: Optional[int]) -> Any:
        if self._external_snapshot_fn is not None:
            return self._external_snapshot_fn()
        # 火控发射前重新读取最新 UIA 元素（不吃上一步旧坐标）
        elements, active_hwnd = self.uia.scan(hwnd=hwnd)
        w, h = self._last_screen_wh
        return (list(elements or []), int(w), int(h))

    # ------------------------------------------------------------------ 安全与工具

    def _evaluate_safety(
        self, action: MotorAction, resolved_pt: Optional[tuple[float, float]], packet: ScreenPacket
    ) -> tuple[str, str]:
        if self.safety_gate is None:
            return "allow", "safety_disabled"
        tok = (action.meta or {}).get("approval_token") if action.meta else None
        approval_tok = tok if isinstance(tok, ApprovalToken) else None
        dec, why = self.safety_gate.evaluate(
            action,
            resolved_point=resolved_pt,
            target_elements=packet.ui_elements,
            active_focus_rect=self._last_focus_bbox,
            approval_token=approval_tok,
        )
        return str(dec), str(why)

    @staticmethod
    def _normalize_actions(planner_out: Any) -> list[MotorAction]:
        if planner_out is None:
            return []
        items = planner_out if isinstance(planner_out, (list, tuple)) else [planner_out]
        out: list[MotorAction] = []
        for it in items:
            if isinstance(it, MotorAction):
                out.append(it)
            elif isinstance(it, dict) and "action_type" in it or isinstance(it, dict) and "action" in it:
                try:
                    out.append(MotorAction.from_dict(it))
                except Exception:
                    continue
        return out

    @staticmethod
    def _label_for(action: MotorAction) -> str:
        if action.target is not None:
            return f"{action.target.by}目标引用"
        if action.text and _at_str(action) != "type_text":
            return f"按键操作"
        return f"{_at_str(action)}动作"

    @staticmethod
    def _summary_for(action: MotorAction, verdict: str, reason: str, evidence: int = 0) -> dict[str, Any]:
        return {
            "type": _at_str(action),
            "verdict": verdict,
            "evidence": int(evidence),
            "ok": verdict in ("verified", "dry_run", "reflex_executed"),
            "reason": str(reason)[:200],
        }

    # ------------------------------------------------------------------ 主循环

    def run_task(
        self,
        task: str,
        planner_callable: Callable[..., Any],
        hwnd: int | None = None,
        max_steps: int | None = None,
        dry_run_observe_only: bool = False,
        record_path: Optional[str] = None,
    ) -> dict[str, Any]:
        limit = int(max_steps if max_steps is not None else self.max_steps)
        self.ledger = TimeLedger()
        self.history_text = ""
        self._last_focus_bbox = None
        verdicts: list[dict[str, Any]] = []
        steps_executed = 0
        completed = False
        reason = "max_steps_reached"
        narrative_items: list[str] = []

        rec: Optional[SessionRecorder] = None
        eff_record = record_path if record_path is not None else self.record_path
        if eff_record:
            Path(eff_record).parent.mkdir(parents=True, exist_ok=True)
            rec = SessionRecorder(output_path=str(eff_record), overwrite=False)
            self.recorder = rec

        try:
            for step_idx in range(1, max(0, limit) + 1):
                t_step0 = time.perf_counter()
                t_obs0 = time.perf_counter()
                packet = self.observe(hwnd=hwnd, want_screenshot=False)
                proprio_ms = (time.perf_counter() - t_obs0) * 1000.0
                self._last_screen_wh = (packet.width, packet.height)
                if rec is not None:
                    rec.record_event("step_start", {"step_index": step_idx, "task": task, "n_elements": len(packet.ui_elements)})

                try:
                    planner_out = planner_callable(task, packet, self.history_text)
                except Exception as exc:  # noqa: BLE001
                    reason = f"planner_error:{type(exc).__name__}"
                    completed = False
                    break

                actions = self._normalize_actions(planner_out)
                if not actions:
                    reason = "planner_empty_actions"
                    completed = False
                    break

                stop_loop = False
                for action in actions:
                    at_val = _at_str(action)
                    if at_val == ActionType.DONE.value:
                        completed = True
                        reason = "done"
                        stop_loop = True
                        break
                    if at_val in (ActionType.FAIL.value, ActionType.ASK_HUMAN.value):
                        completed = False
                        reason = f"planner_terminal:{at_val}"
                        stop_loop = True
                        break

                    if dry_run_observe_only:
                        verdicts.append(self._summary_for(action, "observe_only", "dry_run_observe_only"))
                        narrative_items.append(f"第{step_idx}步：仅观测模式跳过{_at_str(action)}动作，未执行。")
                        self.history_text = "\n".join(narrative_items)
                        continue

                    # 1. 安全闸（拦截则 halt 本批后续动作）
                    t_s0 = time.perf_counter()
                    dec, gate_reason = self._evaluate_safety(action, None, packet)
                    safety_ms = (time.perf_counter() - t_s0) * 1000.0
                    if dec != "allow":
                        verdicts.append(self._summary_for(action, "blocked", f"gate:{dec}:{gate_reason}"))
                        narrative_items.append(f"第{step_idx}步：{at_val}动作被安全闸拦截（{gate_reason}），停止本批后续动作。")
                        self.history_text = "\n".join(narrative_items)
                        if rec is not None:
                            rec.record_event("note", {"blocked": True, "reason": gate_reason})
                        reason = f"safety_blocked:{gate_dec_reason(dec, gate_reason)}"
                        completed = False
                        stop_loop = True
                        break

                    # 2. 发射时刻绑定（重新取最新快照，不拿旧坐标盲点）
                    t_b0 = time.perf_counter()
                    bound = self.binder.bind(action, lambda: self._fire_snapshot(hwnd))
                    bind_ms = (time.perf_counter() - t_b0) * 1000.0
                    if bound.status != "ok":
                        verdicts.append(self._summary_for(
                            action, "blocked_by_guard", f"binder:{bound.status}:{bound.reason}"
                        ))
                        narrative_items.append(
                            f"第{step_idx}步：{at_val}目标未能安全绑定（{bound.status}），未下发执行。"
                        )
                        self.history_text = "\n".join(narrative_items)
                        self.ledger.record_step(len(self.ledger.steps) + 1, {
                            "proprio_ms": proprio_ms, "safety_ms": safety_ms,
                            "bind_ms": bind_ms, "execute_ms": 0.0,
                            "total_ms": (time.perf_counter() - t_step0) * 1000.0,
                        })
                        continue

                    exec_act = bound.action
                    exec_pt = bound.point
                    resolved_pt = (float(exec_pt.x), float(exec_pt.y)) if exec_pt is not None else None
                    self._last_focus_bbox = bound.resolved_bbox

                    # 伴随放电投递给扫视门
                    self.saccade_gate.post_motor(MotorSignal(
                        action_type=at_val,
                        bbox=bound.resolved_bbox,
                        timestamp_ms=time.time() * 1000.0,
                    ))
                    if rec is not None:
                        rec.record_event("action_proposed", {
                            "action_type": at_val, "target": action.target.to_dict() if action.target else None,
                        })

                    # 3. 执行驱动
                    t_e0 = time.perf_counter()
                    result = self.driver.execute(exec_act, resolved_point=exec_pt)
                    execute_ms = (time.perf_counter() - t_e0) * 1000.0
                    steps_executed += 1

                    # 4. 预测后效验证（DryRun 不空等像素收敛；真实执行走 PredictiveVerifier）
                    verif_summary = None
                    if self.verify_after_execute and result.verdict not in ("dry_run",):
                        report = self.predictor.verify(
                            action, result, packet, lambda: self.observe(hwnd=hwnd, want_screenshot=False)
                        )
                        verif_summary = {
                            "passed": bool(report.passed),
                            "evidence_level": int(report.evidence_level),
                            "reason": report.reason,
                        }

                    # 5. 时间账本与叙事
                    total_ms = (time.perf_counter() - t_step0) * 1000.0
                    self.ledger.record_step(len(self.ledger.steps) + 1, {
                        "proprio_ms": proprio_ms,
                        "safety_ms": safety_ms,
                        "bind_ms": bind_ms,
                        "execute_ms": execute_ms,
                        "total_ms": total_ms,
                    })
                    summary_row = result.to_summary() if isinstance(result, MotorResult) else {
                        "verdict": str(getattr(result, "verdict", "unknown")), "ok": bool(getattr(result, "ok", False)),
                    }
                    summary_row["verification"] = verif_summary
                    summary_row["bound_confidence"] = round(float(bound.confidence), 4)
                    verdicts.append(summary_row)
                    if rec is not None:
                        rec.record_event("action_executed", {
                            "action_type": at_val, "verdict": summary_row["verdict"],
                            "evidence_level": int(summary_row.get("evidence", 0)),
                        })
                    narrative_items.append(
                        f"第{step_idx}步：对{self._label_for(action)}执行{at_val}，结果：{summary_row['verdict']}。"
                    )
                    self.history_text = "\n".join(narrative_items)
                if stop_loop:
                    break
            if rec is not None:
                rec.record_event("session_end", {"completed": completed, "reason": reason, "steps_executed": steps_executed})
        finally:
            if rec is not None and not rec.closed:
                rec.close()

        return {
            "completed": bool(completed),
            "steps_executed": int(steps_executed),
            "verdicts": verdicts,
            "time_summary": self.ledger.summary(),
            "reason": reason,
            "history_text": self.history_text,
        }

    def close(self) -> None:
        if self.recorder is not None and not self.recorder.closed:
            self.recorder.close()


def gate_dec_reason(dec: str, gate_reason: str) -> str:
    return f"{dec}:{gate_reason}"[:160]


NeuroRuntime = NeuroCU

__all__ = ["NeuroCU", "NeuroRuntime"]
