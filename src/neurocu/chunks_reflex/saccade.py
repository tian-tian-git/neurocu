"""SaccadicGate — 扫视抑制 + 伴随放电门控 + 中断退避熔断器。

人脑机制 #4（扫视抑制 & 伴随放电）+ #5（注意熔断）：
- 运动皮层发出动作时向视觉区投递副本（MotorSignal），短瞬窗内屏蔽
  「预期内区域 / 自运动重影」的像素变化，但**非动作区域的巨型新弹窗
  绝不盲目吞掉**（面积 >= 6000 px ≈ 屏幕 2%）；
- 自运动空间重映射：页面按预期滚动时，把外感受框平移 (-dx,-dy) 后与
  动作前静态参照框比对，IoU 中位数 >= 0.6 判为 reafference 误报，0 中断；
- 中断退避熔断：4 秒滑动窗内外感受中断达 interrupt_budget（默认 3）次
  → 熔断开启，冷却期内普通变化一律放行让规划器跑完（根治高频广告页
  「25 调 25 断 0 执行」），唯高危前台窗口切换例外仍可中断；
  冷却结束自动复位、计数清空（迟滞恢复，不抖动）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from neurocu.contracts import BBox

GIANT_POPUP_AREA = 6000          # 面积 >= 6000 px 视为巨型新弹窗（约屏幕 2%）
FUSE_GIANT_OVERRIDE_AREA = 50000 # 熔断覆盖阈值：遮罩级巨型弹窗（区别于普通横幅广告，R09 与电路熔断共存）
SUPPRESS_PAD = 60                # 动作 bbox 中心容忍外扩像素
INTERRUPT_WINDOW_MS = 4000.0     # 中断预算滑动窗口
REMAP_IOU_MEDIAN = 0.6           # 自运动重映射 IoU 中位数阈值


@dataclass
class MotorSignal:
    """动作发出前投递给视觉门的伴随放电副本。"""
    action_type: str
    bbox: Optional[BBox]
    timestamp_ms: float
    duration_ms: int = 120
    expected_shift: tuple[int, int] = (0, 0)


@dataclass
class _GateState:
    last_signal: Optional[MotorSignal] = None
    interrupt_times: list[float] = field(default_factory=list)
    fuse_opened_at: Optional[float] = None


def _best_iou(box: BBox, refs: list[BBox]) -> float:
    return max((box.iou(r) for r in refs), default=0.0)


def _median(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


class SaccadicGate:
    def __init__(
        self,
        saccade_suppress_ms: int = 60,
        post_motor_window_ms: int = 350,
        interrupt_budget: int = 3,
        cooldown_after_fuse_ms: int = 8000,
    ):
        self.saccade_suppress_ms = int(saccade_suppress_ms)
        self.post_motor_window_ms = int(post_motor_window_ms)
        self.interrupt_budget = max(1, int(interrupt_budget))
        self.cooldown_after_fuse_ms = int(cooldown_after_fuse_ms)
        self._st = _GateState()

    # ----------------------------- 伴随放电 -----------------------------

    def post_motor(self, signal: MotorSignal) -> None:
        self._st.last_signal = signal

    def viewport_shift_since(self, now_ms: float) -> tuple[int, int]:
        """post-motor 窗口内返回最近动作的预期整体位移，窗口外归零。"""
        sig = self._st.last_signal
        if sig is None:
            return (0, 0)
        age = now_ms - sig.timestamp_ms
        if 0 <= age <= self.post_motor_window_ms:
            return tuple(sig.expected_shift)
        return (0, 0)

    # ----------------------------- 熔断器 -----------------------------

    def is_fuse_active(self, now_ms: float) -> bool:
        opened = self._st.fuse_opened_at
        if opened is None:
            return False
        if now_ms - opened >= self.cooldown_after_fuse_ms:
            # 迟滞恢复：冷却结束自动复位，计数器清空重学。
            self._st.fuse_opened_at = None
            self._st.interrupt_times.clear()
            return False
        return True

    def record_interrupt(self, now_ms: float) -> None:
        times = self._st.interrupt_times
        times.append(float(now_ms))
        cutoff = now_ms - INTERRUPT_WINDOW_MS
        self._st.interrupt_times = [t for t in times if t > cutoff]
        if len(self._st.interrupt_times) >= self.interrupt_budget and self._st.fuse_opened_at is None:
            self._st.fuse_opened_at = float(now_ms)

    # ----------------------------- 自运动重映射 -----------------------------

    def should_interrupt_for_motion(
        self,
        exafference_boxes: list[BBox],
        prev_static_boxes: Optional[list[BBox]],
        active_shift: tuple[int, int],
        now_ms: float,
    ) -> bool:
        """纯滚动 reafference 判定：平移补偿后 IoU 中位数 >= 0.6 → 不中断。"""
        if not exafference_boxes:
            return False
        dx, dy = int(active_shift[0]), int(active_shift[1])
        if (dx, dy) == (0, 0) or not prev_static_boxes:
            return True
        ious = [_best_iou(b.translate(-dx, -dy), prev_static_boxes) for b in exafference_boxes]
        return _median(ious) < REMAP_IOU_MEDIAN

    # ----------------------------- 主分类 -----------------------------

    def classify_frame(
        self,
        exafference_boxes: list[BBox],
        now_ms: float,
        active_viewport_shift: tuple[int, int] = (0, 0),
        critical_window_changed: bool = False,
        prev_static_boxes: Optional[list[BBox]] = None,
    ) -> dict:
        boxes = list(exafference_boxes or [])
        out = {
            "should_interrupt_planner": False,
            "effective_boxes": [],
            "saccade_suppressed": False,
            "reason": "no_exafference",
            "fuse_active": False,
        }

        # 高危例外优先：前台窗口被切走等，熔断期内也必须立即中断。
        if critical_window_changed:
            out.update(
                should_interrupt_planner=True,
                effective_boxes=boxes,
                reason="critical_window_change_overrides_fuse",
                fuse_active=self.is_fuse_active(now_ms),
            )
            if not out["fuse_active"]:
                self.record_interrupt(now_ms)
            return out

        if not boxes:
            out["fuse_active"] = self.is_fuse_active(now_ms)
            return out

        # 1) 自运动空间重映射：逐框平移补偿比对，匹配的 reafference 剔除；
        #    未匹配的独立变化（如滚动中冒出的新弹窗）保留，绝不整体吞掉。
        dx, dy = int(active_viewport_shift[0]), int(active_viewport_shift[1])
        if (dx, dy) != (0, 0) and prev_static_boxes:
            ious = [_best_iou(b.translate(-dx, -dy), prev_static_boxes) for b in boxes]
            boxes = [b for b, v in zip(boxes, ious) if v < REMAP_IOU_MEDIAN]
            if not boxes:
                out.update(reason="self_scroll_reafference_remapped", fuse_active=self.is_fuse_active(now_ms))
                return out

        # 2) 扫视抑制瞬窗：只屏蔽动作相关 / 平移一致的小变化，巨型新弹窗不吞。
        sig = self._st.last_signal
        in_saccade = sig is not None and 0 <= (now_ms - sig.timestamp_ms) <= self.saccade_suppress_ms
        effective: list[BBox] = []
        suppressed_any = False
        for b in boxes:
            action_related = False
            if in_saccade and sig.bbox is not None:
                if b.iou(sig.bbox) > 0 or sig.bbox.expand(SUPPRESS_PAD).contains(b.cx, b.cy):
                    action_related = True
                if (
                    not action_related
                    and tuple(sig.expected_shift) != (0, 0)
                    and (dx, dy) == tuple(sig.expected_shift)
                    and prev_static_boxes
                    and _best_iou(b.translate(-dx, -dy), prev_static_boxes) >= REMAP_IOU_MEDIAN
                ):
                    action_related = True  # 与预期整体平移一致的重影
            giant = b.area >= GIANT_POPUP_AREA
            if in_saccade and (action_related or (not giant)):
                suppressed_any = True
                continue
            effective.append(b)

        out["saccade_suppressed"] = suppressed_any
        out["effective_boxes"] = effective
        if not effective:
            out["reason"] = "saccade_suppressed_self_motion" if suppressed_any else "no_exafference"
            out["fuse_active"] = self.is_fuse_active(now_ms)
            return out

        # 3) 中断退避熔断：冷却期内普通外感受/横幅变化放行；但遮罩级巨型新弹窗（>=5万 px²，如 400x400）绝不放行（R09）
        if self.is_fuse_active(now_ms):
            giants = [b for b in effective if b.area >= FUSE_GIANT_OVERRIDE_AREA]
            if giants:
                out.update(
                    should_interrupt_planner=True,
                    effective_boxes=giants,
                    fuse_active=True,
                    reason="giant_popup_overrides_fuse",
                )
                return out
            out.update(
                should_interrupt_planner=False,
                fuse_active=True,
                reason="circuit_breaker_open_let_planner_finish",
            )
            return out

        out.update(should_interrupt_planner=True, reason="exafference_interrupt", fuse_active=False)
        self.record_interrupt(now_ms)
        out["fuse_active"] = self.is_fuse_active(now_ms)
        return out


__all__ = ["SaccadicGate", "MotorSignal", "GIANT_POPUP_AREA", "INTERRUPT_WINDOW_MS"]
