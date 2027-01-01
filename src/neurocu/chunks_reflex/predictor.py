"""PredictiveVerifier — 预测编码验证器（人脑机制 #5：预测编码误差最小化）。

大脑只把「预测误差（surprise）」上传给前额叶，而不是原始画面：
- 语义后置条件（text_present / text_gone / uia_name_changed_to / target_value）
  全部满足并防抖确认一次 → 低 surprise、高证据等级立即收敛；
- 背景永动区域（不在预期变化框内的时钟/广告）绝不阻塞收敛；
- 平台期（像素假静止）但语义谓词不满足 → 绝不提前判成功，等满 max_settle_ms；
- stable_bboxes 保护区出现大变化 → 误触警报，立即失败并拉高 surprise；
- result.ok=False（驱动失败）→ 立即失败，不空等超时。

像素帧优先取 signals["frame_gray"]（numpy 灰度数组，零编码开销），
其次 full_res_png_bytes / png_bytes（PIL 解码，缺 Pillow 时优雅降级）。
支持虚拟时钟注入 clock_fn / sleep_fn，测试毫秒级跑完。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from neurocu.contracts import (
    BBox,
    EvidenceLevel,
    MotorAction,
    MotorResult,
    ScreenPacket,
    UIElement,
)

CHANGE_DIFF_THRESHOLD = 8.0     # change_bboxes 判定「发生变化」的平均绝对像素差阈值
STABLE_DIFF_THRESHOLD = 25.0    # stable_bboxes 保护区「误触」阈值

_PIXEL_KEYS = ("change_bboxes", "stable_bboxes")
_SEMANTIC_KEYS = ("text_present", "text_gone", "uia_name_changed_to", "target_value")


@dataclass
class VerificationReport:
    passed: bool
    evidence_level: int
    surprise: float
    elapsed_ms: float
    reason: str
    mismatch_boxes: list[BBox] = field(default_factory=list)
    observed_snapshot: dict = field(default_factory=dict)


# ----------------------------- 观测归一化 -----------------------------

def _as_bbox(v: Any) -> Optional[BBox]:
    """接受 BBox / [x1,y1,x2,y2] / (x,y,w,h) dict，归一化为 BBox。"""
    if isinstance(v, BBox):
        return v
    if isinstance(v, dict) and all(k in v for k in ("x", "y", "w", "h")):
        return BBox(int(v["x"]), int(v["y"]), int(v["w"]), int(v["h"]))
    if isinstance(v, (list, tuple)) and len(v) == 4:
        return BBox.from_xyxy(*[float(t) for t in v])
    return None


def _bbox_list(v: Any) -> list[BBox]:
    if not v:
        return []
    out = []
    for item in v:
        b = _as_bbox(item)
        if b is not None:
            out.append(b)
    return out


def visible_texts_of(packet: ScreenPacket) -> list[str]:
    """归一化可见文本：UIA name + signals.visible_texts + signals.field_values 值。"""
    texts: list[str] = []
    for el in packet.ui_elements:
        if el.name:
            texts.append(str(el.name))
    sig = packet.signals or {}
    for t in sig.get("visible_texts") or []:
        texts.append(str(t))
    fv = sig.get("field_values")
    if isinstance(fv, dict):
        texts.extend(str(v) for v in fv.values())
    elif isinstance(fv, (list, tuple)):
        texts.extend(str(v) for v in fv)
    return texts


def _find_target_element(packet: ScreenPacket, action: MotorAction) -> Optional[UIElement]:
    t = action.target
    if t is None:
        return None
    for el in packet.ui_elements:
        if t.by == "index" and el.index == t.value:
            return el
        if t.by == "automation_id" and el.automation_id == str(t.value):
            return el
        if t.by in ("name", "text") and str(t.value).lower() in (el.name or "").lower():
            return el
    return None


def _to_gray_frame(data: Any) -> Optional[Any]:
    """把 signals 帧数组 / PNG bytes 归一化为二维灰度 numpy 数组；失败返回 None。"""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - 目标环境自带 numpy
        return None
    if data is None:
        return None
    if isinstance(data, (bytes, bytearray)):
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(bytes(data))) as im:
                return np.asarray(im.convert("L"), dtype=np.float64)
        except Exception:
            return None
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.ndim != 2:
        return None
    return arr


def frame_of(packet: ScreenPacket) -> Optional[Any]:
    """优先 signals["frame_gray"]，其次全分辨率 PNG，再低清底图。"""
    sig = packet.signals or {}
    frame = _to_gray_frame(sig.get("frame_gray"))
    if frame is not None:
        return frame
    frame = _to_gray_frame(packet.full_res_png_bytes)
    if frame is not None:
        return frame
    return _to_gray_frame(packet.png_bytes)


def _region_mean_abs_diff(before: Any, after: Any, box: BBox) -> Optional[float]:
    """区域平均绝对像素差；两帧同尺寸才可比，越界部分截断。"""
    if before is None or after is None or before.shape != after.shape:
        return None
    h, w = before.shape
    x1, y1 = max(0, box.x), max(0, box.y)
    x2, y2 = min(w, box.x2), min(h, box.y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    import numpy as np
    return float(np.abs(before[y1:y2, x1:x2] - after[y1:y2, x1:x2]).mean())


def _texts_contain_all(haystack_texts: list[str], needles: list[str]) -> list[str]:
    """返回未出现的 needle 列表（子串匹配、大小写不敏感）。"""
    hay = "\n".join(haystack_texts).lower()
    return [n for n in needles if str(n).lower() not in hay]


# ----------------------------- 验证器 -----------------------------

class PredictiveVerifier:
    def __init__(
        self,
        default_min_settle_ms: int = 80,
        default_max_settle_ms: int = 1500,
        poll_interval_ms: int = 50,
        business_proof_fn: Optional[Callable[[MotorAction, ScreenPacket], bool]] = None,
    ):
        self.default_min_settle_ms = int(default_min_settle_ms)
        self.default_max_settle_ms = int(default_max_settle_ms)
        self.poll_interval_ms = max(1, int(poll_interval_ms))
        # R10：只有验证器侧注入的独立业务校验回调通过时才可授 L5，绝不读取模型 meta 自报字段
        self.business_proof_fn = business_proof_fn

    # ---- 单次谓词评估：返回 (全部满足, 未满足谓词名列表, 未满足区域列表, 保护区违规列表) ----
    def _evaluate(
        self,
        action: MotorAction,
        packet_before: ScreenPacket,
        packet: ScreenPacket,
        frame_before: Optional[Any],
        frame_now: Optional[Any],
    ) -> tuple[bool, list[str], list[BBox], list[BBox]]:
        exp = action.expected or {}
        unmet: list[str] = []
        mismatch: list[BBox] = []
        protected_hits: list[BBox] = []
        texts = visible_texts_of(packet)

        needles = exp.get("text_present") or []
        missing = _texts_contain_all(texts, [str(n) for n in needles])
        if missing:
            unmet.append("text_present:" + ",".join(missing))

        gone = [str(n) for n in (exp.get("text_gone") or [])]
        still = [n for n in gone if n.lower() in "\n".join(texts).lower()]
        if still:
            unmet.append("text_gone:" + ",".join(still))

        if "uia_name_changed_to" in exp:
            el = _find_target_element(packet, action)
            want = str(exp["uia_name_changed_to"])
            if el is None or (el.name or "") != want:
                unmet.append("uia_name_changed_to")
                if el is not None:
                    mismatch.append(el.bbox)
                elif action.target is not None and action.target.by == "bbox":
                    b = _as_bbox(action.target.value)
                    if b is not None:
                        mismatch.append(b)

        if "target_value" in exp:
            want_v = str(exp["target_value"]).lower()
            sig = packet.signals or {}
            fv = sig.get("field_values")
            hit = False
            if isinstance(fv, dict):
                hit = any(want_v in str(v).lower() for v in fv.values())
            elif isinstance(fv, (list, tuple)):
                hit = any(want_v in str(v).lower() for v in fv)
            if not hit:
                el = _find_target_element(packet, action)
                if el is not None and want_v in (el.name or "").lower():
                    hit = True
            if not hit:
                hit = any(want_v in t.lower() for t in texts)
            if not hit:
                unmet.append("target_value")

        change_boxes = _bbox_list(exp.get("change_bboxes"))
        if change_boxes:
            for b in change_boxes:
                d = _region_mean_abs_diff(frame_before, frame_now, b)
                if d is None or d <= CHANGE_DIFF_THRESHOLD:
                    unmet.append("change_bboxes")
                    mismatch.append(b)

        for b in _bbox_list(exp.get("stable_bboxes")):
            d = _region_mean_abs_diff(frame_before, frame_now, b)
            if d is not None and d > STABLE_DIFF_THRESHOLD:
                protected_hits.append(b)
                mismatch.append(b)

        return (not unmet and not protected_hits), unmet, mismatch, protected_hits

    # ---- 通用局部效果（expected 为空 {}）----
    def _generic_effect(
        self,
        packet_before: ScreenPacket,
        packet: ScreenPacket,
        frame_before: Optional[Any],
        frame_now: Optional[Any],
    ) -> bool:
        if frame_before is not None and frame_now is not None and frame_before.shape == frame_now.shape:
            import numpy as np
            if float(np.abs(frame_before - frame_now).mean()) > 0.5:
                return True
        before_sig = {(e.index, e.name, e.bbox.to_list().__str__()) for e in packet_before.ui_elements}
        now_sig = {(e.index, e.name, e.bbox.to_list().__str__()) for e in packet.ui_elements}
        return before_sig != now_sig

    def verify(
        self,
        action: MotorAction,
        result: MotorResult,
        packet_before: ScreenPacket,
        observe_fn: Callable[[], ScreenPacket],
        clock_fn: Optional[Callable[[], float]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> VerificationReport:
        clock = clock_fn if clock_fn is not None else (lambda: time.perf_counter() * 1000.0)
        if sleep_fn is not None:
            sleep = sleep_fn
        else:
            sleep = lambda ms: time.sleep(ms / 1000.0)  # noqa: E731

        t0 = clock()
        exp = action.expected or {}

        def snapshot(packet: ScreenPacket, polls: int) -> dict:
            return {
                "frame_seq": packet.frame_seq,
                "foreground_hwnd": packet.foreground_hwnd,
                "foreground_title": packet.foreground_title,
                "n_elements": len(packet.ui_elements),
                "polls": polls,
            }

        # 驱动执行本身失败：立即失败，不空等。
        if not result.ok:
            return VerificationReport(
                passed=False,
                evidence_level=int(EvidenceLevel.L0_NONE),
                surprise=1.0,
                elapsed_ms=max(0.0, clock() - t0),
                reason=f"driver_failed:{result.verdict}:{result.detail}"[:300],
                observed_snapshot={"verdict": result.verdict, "detail": result.detail[:200]},
            )

        min_settle = int(exp.get("min_settle_ms", self.default_min_settle_ms))
        max_settle = int(exp.get("max_settle_ms", self.default_max_settle_ms))
        frame_before = frame_of(packet_before)
        generic = not any(k in exp for k in (*_SEMANTIC_KEYS, *_PIXEL_KEYS))

        first_all_ok_ms: Optional[float] = None
        last_unmet: list[str] = []
        last_mismatch: list[BBox] = []
        polls = 0
        last_packet = packet_before

        while True:
            now = clock()
            elapsed = now - t0
            if elapsed >= max_settle:
                reason = "settle_timeout;unmet=" + ("|".join(last_unmet) if last_unmet else "generic_no_change")
                return VerificationReport(
                    passed=False,
                    evidence_level=int(result.evidence_level) if result.ok else 0,
                    surprise=0.7,
                    elapsed_ms=elapsed,
                    reason=reason[:500],
                    mismatch_boxes=list(last_mismatch),
                    observed_snapshot=snapshot(last_packet, polls),
                )

            packet = observe_fn()
            polls += 1
            last_packet = packet
            frame_now = frame_of(packet)

            all_ok, unmet, mismatch, protected = self._evaluate(
                action, packet_before, packet, frame_before, frame_now
            )
            if protected:
                return VerificationReport(
                    passed=False,
                    evidence_level=int(EvidenceLevel.L1_DISPATCHED),
                    surprise=0.95,
                    elapsed_ms=max(0.0, clock() - t0),
                    reason="protected_region_changed:" + ",".join(str(b.to_list()) for b in protected),
                    mismatch_boxes=list(mismatch),
                    observed_snapshot=snapshot(packet, polls),
                )

            if generic:
                if self._generic_effect(packet_before, packet, frame_before, frame_now):
                    return VerificationReport(
                        passed=True,
                        evidence_level=int(EvidenceLevel.L3_PIXEL_EFFECT),
                        surprise=0.05,
                        elapsed_ms=max(0.0, clock() - t0),
                        reason="generic_local_effect",
                        observed_snapshot=snapshot(packet, polls),
                    )
                last_unmet, last_mismatch = [], []
            else:
                last_unmet, last_mismatch = unmet, mismatch
                if all_ok:
                    if first_all_ok_ms is None:
                        first_all_ok_ms = clock()
                    elif clock() - first_all_ok_ms >= min_settle:
                        # 防抖确认：距首次全满足 >= min_settle 后再次观察仍满足 → 收敛。
                        has_semantic = any(k in exp for k in _SEMANTIC_KEYS)
                        has_pixel = bool(exp.get("change_bboxes"))
                        proof_ok = False
                        if self.business_proof_fn is not None:
                            try:
                                proof_ok = bool(self.business_proof_fn(action, packet))
                            except Exception:
                                proof_ok = False
                        if proof_ok:
                            level = int(EvidenceLevel.L5_BUSINESS_VERIFIED)
                        elif has_semantic:
                            level = int(EvidenceLevel.L4_LOCAL_POSTCOND)
                        elif has_pixel:
                            level = int(EvidenceLevel.L3_PIXEL_EFFECT)
                        else:
                            level = int(EvidenceLevel.L3_PIXEL_EFFECT)
                        return VerificationReport(
                            passed=True,
                            evidence_level=level,
                            surprise=0.05,
                            elapsed_ms=max(0.0, clock() - t0),
                            reason="postcondition_converged",
                            observed_snapshot=snapshot(packet, polls),
                        )
                else:
                    first_all_ok_ms = None  # 谓词回退则重置防抖计时

            sleep(self.poll_interval_ms)


__all__ = [
    "PredictiveVerifier",
    "VerificationReport",
    "visible_texts_of",
    "frame_of",
    "CHANGE_DIFF_THRESHOLD",
    "STABLE_DIFF_THRESHOLD",
]
