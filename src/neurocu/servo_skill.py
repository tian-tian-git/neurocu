"""瞄准-追踪-点击一体化仿生技能 ``servo_skill``（纯计算闭环技能层）。

组合仓库既有三块纯内存能力：
- ``neurocu.visual_servo``：``BiomimeticServo`` 平滑追踪/未对准硬闸与 NCC 模板定位；
- ``neurocu.fovea_frame.estimate_global_shift``：全局自运动平移估计（伴随放电前馈）；
- ``neurocu.universal_input_plan.plan_and_validate``：动作字典安全校验。

本模块绝不抓屏、绝不发送 OS 键鼠、绝不联网：``tick`` 只返回纯 JSON 动作提案，
``run`` 也只通过调用方传入的回调 ``get_frame_fn`` / ``get_reticle_fn`` / ``apply_fn``
交互；点击时间戳只在调用方确认执行后的 ``notify_click_executed`` 中更新。

参数优先级规则（``servo_config`` 与 ``AimSkillConfig`` 冲突时）：
- ``tolerance_px``、``max_iterations``、``max_step_px``、``lost_grace_ticks``
  四项始终以 ``AimSkillConfig`` 为准（``servo_config`` 传入时用 ``dataclasses.replace``
  强制覆盖）；
- 其余伺服内部参数（``mode``、``kp``、``smooth_alpha``、``damping`` 等）在传入
  ``servo_config`` 时沿用其值，未传入时默认 ``mode="reticle"`` 及其余 ``ServoConfig``
  默认值。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np

from neurocu.fovea_frame import estimate_global_shift
from neurocu.universal_input_plan import plan_and_validate
from neurocu.visual_servo import BiomimeticServo, ServoConfig, locate_template_ncc

__all__ = [
    "AimSkillConfig",
    "AimSkillState",
    "AimAndClickSkill",
]

_FAILURE_STATUSES = frozenset({"target_lost", "diverged", "invalid_input", "max_iterations"})
_MOVE_FORBID_STATUSES = frozenset(
    {
        "converged",
        "oscillation_settled",
        "holding_occluded",
        "target_lost",
        "diverged",
        "invalid_input",
        "max_iterations",
    }
)
_NEG_INF_TIME = -1e18
_EGO_CROP_SIDE = 128


def _is_finite_number(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(float(v))
    except (OverflowError, TypeError, ValueError):
        return False


def _is_int_strict(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _as_xy(value: Any) -> tuple[float, float] | None:
    if value is None or isinstance(value, (str, bytes)):
        return None
    try:
        if len(value) != 2:  # type: ignore[arg-type]
            return None
        a, b = value[0], value[1]  # type: ignore[index]
    except Exception:
        return None
    if not _is_finite_number(a) or not _is_finite_number(b):
        return None
    return (float(a), float(b))


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
    except Exception:
        return float(default)
    return f if math.isfinite(f) else float(default)


def _valid_frame(frame_rgb: Any) -> np.ndarray | None:
    if not isinstance(frame_rgb, np.ndarray):
        return None
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        return None
    if frame_rgb.shape[0] < 1 or frame_rgb.shape[1] < 1:
        return None
    if not np.issubdtype(frame_rgb.dtype, np.number):
        return None
    try:
        if not bool(np.isfinite(frame_rgb).all()):
            return None
    except Exception:
        return None
    return frame_rgb


def _gray_u8(arr: np.ndarray) -> np.ndarray:
    f = np.asarray(arr, dtype=np.float64)
    g = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    return np.ascontiguousarray(np.clip(g, 0.0, 255.0), dtype=np.uint8)


def _center_crop(g: np.ndarray, side: int = _EGO_CROP_SIDE) -> np.ndarray:
    h, w = g.shape[:2]
    s = int(min(side, h, w))
    y0 = max(0, (h - s) // 2)
    x0 = max(0, (w - s) // 2)
    return np.ascontiguousarray(g[y0 : y0 + s, x0 : x0 + s], dtype=np.uint8)


def _action_ok(action: dict | None) -> bool:
    if not isinstance(action, dict):
        return False
    try:
        res = plan_and_validate(action)
        return res["validation"]["ok"] is True
    except Exception:
        return False


@dataclass(frozen=True)
class AimSkillConfig:
    """一体化瞄准点击技能配置（不可变，非法参数在构造时抛 ``ValueError``）。"""

    tolerance_px: float = 5.0
    max_iterations: int = 24
    max_step_px: float = 100.0
    cooldown_ms: float = 300.0
    min_ncc_score: float = 0.65
    min_self_motion_conf: float = 0.6
    max_ego_shift_px: float = 80.0
    lost_grace_ticks: int = 5
    search_stride: int = 2
    max_clock_skew_ms: float = 50.0

    def __post_init__(self) -> None:
        if not _is_finite_number(self.tolerance_px) or float(self.tolerance_px) <= 0.0:
            raise ValueError("tolerance_px 必须是 >0 的有限数值")
        if not _is_int_strict(self.max_iterations) or int(self.max_iterations) < 1:
            raise ValueError("max_iterations 必须是 >=1 的整数")
        if not _is_finite_number(self.max_step_px) or float(self.max_step_px) <= 0.0:
            raise ValueError("max_step_px 必须是 >0 的有限数值")
        if not _is_finite_number(self.cooldown_ms) or float(self.cooldown_ms) < 0.0:
            raise ValueError("cooldown_ms 必须是 >=0 的有限数值")
        if not _is_finite_number(self.min_ncc_score) or not (0.0 <= float(self.min_ncc_score) <= 1.0):
            raise ValueError("min_ncc_score 必须位于 [0, 1]")
        if not _is_finite_number(self.min_self_motion_conf) or not (
            0.0 <= float(self.min_self_motion_conf) <= 1.0
        ):
            raise ValueError("min_self_motion_conf 必须位于 [0, 1]")
        if not _is_finite_number(self.max_ego_shift_px) or float(self.max_ego_shift_px) <= 0.0:
            raise ValueError("max_ego_shift_px 必须是 >0 的有限数值")
        if not _is_int_strict(self.lost_grace_ticks) or int(self.lost_grace_ticks) < 0:
            raise ValueError("lost_grace_ticks 必须是 >=0 的整数")
        if not _is_int_strict(self.search_stride) or int(self.search_stride) < 1:
            raise ValueError("search_stride 必须是 >=1 的整数")
        if not _is_finite_number(self.max_clock_skew_ms) or float(self.max_clock_skew_ms) < 0.0:
            raise ValueError("max_clock_skew_ms 必须是 >=0 的有限数值")


@dataclass(frozen=True)
class AimSkillState:
    """技能内部动态状态只读快照（所有字段均可直接 JSON 序列化）。"""

    logical_now_ms: float
    last_click_logical_ms: float
    prev_target_center: list[float] | None
    velocity: list[float]
    speed_ema: float
    clicks_done: int
    moves_issued: int
    ego_comp_used: int
    aborted: int
    target_visible_now: bool


class AimAndClickSkill:
    """定位小目标贴图 → 自运动前馈预测 → 闭环伺服逼近 → 四重硬闸点击的技能。

    安全四重闸（``tick`` 每次提案点击 ``click_action`` 必须同时满足）：
    1. 当前这一拍目标确实被 NCC 检出且 ``score >= min_ncc_score``（遮挡拍绝不点，
       不依赖伺服内部上一拍收敛缓存）；
    2. ``servo.click_when_aligned`` 返回 ``allowed=True`` 且动作通过 ``plan_and_validate``；
    3. 逻辑时钟距上次确认执行点击已过 ``cooldown_ms``；
    4. 伺服本拍状态不在失败/未收敛锁存集合内。
    """

    def __init__(
        self,
        template_rgb: np.ndarray,
        config: AimSkillConfig | None = None,
        servo_config: ServoConfig | None = None,
    ) -> None:
        if not isinstance(template_rgb, np.ndarray):
            raise ValueError("template_rgb 必须是 numpy 数组")
        if template_rgb.ndim != 3 or template_rgb.shape[2] != 3:
            raise ValueError("template_rgb 必须具有形状 (h, w, 3)")
        if template_rgb.shape[0] < 1 or template_rgb.shape[1] < 1:
            raise ValueError("template_rgb 不能为空")
        if not np.issubdtype(template_rgb.dtype, np.number):
            raise ValueError("template_rgb 必须是数值数组")
        try:
            finite_ok = bool(np.isfinite(template_rgb).all())
        except Exception:
            finite_ok = False
        if not finite_ok:
            raise ValueError("template_rgb 不能包含 NaN 或 Inf")

        if config is not None and not isinstance(config, AimSkillConfig):
            raise ValueError("config 必须是 AimSkillConfig 或 None")
        if servo_config is not None and not isinstance(servo_config, ServoConfig):
            raise ValueError("servo_config 必须是 ServoConfig 或 None")
        self.config = config if config is not None else AimSkillConfig()
        cfg = self.config

        tpl = np.array(template_rgb, dtype=np.uint8 if template_rgb.dtype == np.uint8 else np.float64, copy=True)
        tpl.flags.writeable = False
        self.template_rgb = tpl
        self._template = tpl

        derived = ServoConfig(
            mode="reticle",
            tolerance_px=cfg.tolerance_px,
            max_iterations=cfg.max_iterations,
            max_step_px=cfg.max_step_px,
            lost_grace_ticks=cfg.lost_grace_ticks,
        )
        if servo_config is not None:
            derived = replace(
                servo_config,
                tolerance_px=cfg.tolerance_px,
                max_iterations=cfg.max_iterations,
                max_step_px=cfg.max_step_px,
                lost_grace_ticks=cfg.lost_grace_ticks,
            )
        self.servo_config = derived
        self.servo = BiomimeticServo(derived)
        self.reset()

    # ------------------------------------------------------------------
    # 状态管理
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """清空伺服状态、上一帧缓存、点击计数、逻辑时钟与预测速度。"""
        self.servo.reset()
        self._prev_frame: np.ndarray | None = None
        self._prev_frame_small: np.ndarray | None = None
        self._prev_frame_shape: tuple[int, ...] | None = None
        self._prev_target_center: tuple[float, float] | None = None
        self._last_target_center: tuple[float, float] | None = None
        self._last_prior_center: list[float] | None = None
        self._vel: tuple[float, float] = (0.0, 0.0)
        self._speed_ema: float = 0.0
        self._logical_now_ms: float = 0.0
        self._last_now_ms: float | None = None
        self._last_click_logical_ms: float = _NEG_INF_TIME
        self._clicks_done: int = 0
        self._moves_issued: int = 0
        self._ego_comp_used: int = 0
        self._aborted: int = 0
        self._target_visible_now: bool = False

    @property
    def state(self) -> AimSkillState:
        """返回当前内部状态只读快照。"""
        prev_c = (
            [float(self._prev_target_center[0]), float(self._prev_target_center[1])]
            if self._prev_target_center is not None
            else None
        )
        return AimSkillState(
            logical_now_ms=float(self._logical_now_ms),
            last_click_logical_ms=float(self._last_click_logical_ms),
            prev_target_center=prev_c,
            velocity=[float(self._vel[0]), float(self._vel[1])],
            speed_ema=float(self._speed_ema),
            clicks_done=int(self._clicks_done),
            moves_issued=int(self._moves_issued),
            ego_comp_used=int(self._ego_comp_used),
            aborted=int(self._aborted),
            target_visible_now=bool(self._target_visible_now),
        )

    def _advance_clock(self, now_ms: Any) -> float:
        """推进单调不减逻辑时钟，抵御大幅回拨与抖动。"""
        cfg = self.config
        if now_ms is None:
            self._logical_now_ms = float(self._logical_now_ms + 16.0)
            return float(self._logical_now_ms)
        val = float(now_ms)
        if (
            self._last_now_ms is not None
            and val < self._last_now_ms - float(cfg.max_clock_skew_ms)
        ):
            # 大幅回拨视为时钟重置：逻辑时钟按一拍帧间隔继续推进，绝不回退
            self._logical_now_ms = float(self._logical_now_ms + 16.0)
        else:
            self._logical_now_ms = float(max(self._logical_now_ms, val))
        self._last_now_ms = val
        return float(self._logical_now_ms)

    def _make_out(
        self,
        status: str,
        move_action: dict | None,
        click_action: dict | None,
        target_center: list[float] | None,
        ncc_score: float,
        error_norm: float,
        ego_dx: float,
        ego_dy: float,
        cooldown_active: bool,
        converged: bool,
    ) -> dict[str, Any]:
        return {
            "status": str(status),
            "move_action": dict(move_action) if isinstance(move_action, dict) else None,
            "click_action": dict(click_action) if isinstance(click_action, dict) else None,
            "target_center": (
                [float(target_center[0]), float(target_center[1])] if target_center is not None else None
            ),
            "ncc_score": float(_safe_float(ncc_score, 0.0)),
            "error_norm": float(max(0.0, _safe_float(error_norm, 0.0))),
            "ego_shift": [float(_safe_float(ego_dx, 0.0)), float(_safe_float(ego_dy, 0.0))],
            "cooldown_active": bool(cooldown_active),
            "logical_now_ms": float(_safe_float(self._logical_now_ms, 0.0)),
            "converged": bool(converged),
        }

    def _estimate_ego(self, frame: np.ndarray) -> tuple[float, float]:
        """在中心全分辨率灰度裁剪块上估计自运动，返回原图像素位移。"""
        cfg = self.config
        if self._prev_frame is None or self._prev_frame_shape != frame.shape:
            return (0.0, 0.0)
        g = _gray_u8(frame)
        curr_crop = _center_crop(g)
        if curr_crop.shape != self._prev_frame.shape:
            return (0.0, 0.0)
        if np.array_equal(self._prev_frame, curr_crop):
            return (0.0, 0.0)
        cs = int(curr_crop.shape[0])
        max_m = int(min(32.0, float(cfg.max_ego_shift_px)))
        m = min(max(1, max_m), max(0, (cs - 9) // 2))
        if m < 1 or cs <= 2 * m + 8:
            return (0.0, 0.0)
        try:
            res = estimate_global_shift(self._prev_frame, curr_crop, max_shift=int(m), step=1)
            score = float(res.get("self_motion_score", 0.0))
            bdx, bdy = float(res.get("best_dx", 0.0)), float(res.get("best_dy", 0.0))
        except Exception:
            return (0.0, 0.0)
        if (
            math.isfinite(score)
            and math.isfinite(bdx)
            and math.isfinite(bdy)
            and score >= float(cfg.min_self_motion_conf)
            and math.hypot(bdx, bdy) <= float(cfg.max_ego_shift_px)
        ):
            self._ego_comp_used += 1
            return (bdx, bdy)
        return (0.0, 0.0)

    # ------------------------------------------------------------------
    # 单拍决策
    # ------------------------------------------------------------------
    def tick(
        self,
        frame_rgb: Any,
        reticle_xy: Any,
        now_ms: float | None = None,
    ) -> dict[str, Any]:
        """对单帧做一次纯决策（不执行外部动作，也不更新上次点击时间）。"""
        frame = _valid_frame(frame_rgb)
        r_xy = _as_xy(reticle_xy)
        if frame is None or r_xy is None or (now_ms is not None and not _is_finite_number(now_ms)):
            self._target_visible_now = False
            return self._make_out(
                status="invalid_input",
                move_action=None,
                click_action=None,
                target_center=None,
                ncc_score=0.0,
                error_norm=0.0,
                ego_dx=0.0,
                ego_dy=0.0,
                cooldown_active=False,
                converged=False,
            )

        cfg = self.config
        t_now = self._advance_clock(now_ms)
        frame_c = np.ascontiguousarray(frame)
        ego_dx, ego_dy = self._estimate_ego(frame_c)

        # 先验预测点（首拍无历史目标中心则为 None，直接全图搜）
        prior_center: tuple[float, float] | None = None
        self._last_prior_center = None
        if self._prev_target_center is not None:
            dt_factor = 1.0
            px = self._prev_target_center[0] + ego_dx + self._vel[0] * dt_factor
            py = self._prev_target_center[1] + ego_dy + self._vel[1] * dt_factor
            prior_center = (float(px), float(py))
            self._last_prior_center = [float(px), float(py)]

        hit_center: tuple[float, float] | None = None
        ncc_score = 0.0
        fh, fw = int(frame_c.shape[0]), int(frame_c.shape[1])
        th, tw = int(self._template.shape[0]), int(self._template.shape[1])

        if prior_center is not None and fh >= th and fw >= tw:
            pad = max(48.0, 4.0 * float(self._speed_ema) + 24.0)
            roi_box = (
                int(math.floor(prior_center[0] - pad)),
                int(math.floor(prior_center[1] - pad)),
                int(math.ceil(prior_center[0] + pad)),
                int(math.ceil(prior_center[1] + pad)),
            )
            try:
                local_res = locate_template_ncc(
                    frame_c,
                    self._template,
                    roi=roi_box,
                    min_score=cfg.min_ncc_score,
                    search_stride=int(cfg.search_stride),
                )
            except Exception:
                local_res = {"found": False, "score": 0.0, "center": None}
            l_center = _as_xy(local_res.get("center"))
            l_score = _safe_float(local_res.get("score"), 0.0)
            ncc_score = l_score
            if local_res.get("found") and l_score >= cfg.min_ncc_score and l_center is not None:
                hit_center = l_center

        if hit_center is None and fh >= th and fw >= tw:
            try:
                full_res = locate_template_ncc(
                    frame_c,
                    self._template,
                    roi=None,
                    min_score=cfg.min_ncc_score,
                    search_stride=int(cfg.search_stride),
                )
            except Exception:
                full_res = {"found": False, "score": 0.0, "center": None}
            f_center = _as_xy(full_res.get("center"))
            f_score = _safe_float(full_res.get("score"), 0.0)
            if full_res.get("found") and f_score >= cfg.min_ncc_score and f_center is not None:
                hit_center = f_center
                ncc_score = f_score
            elif ncc_score == 0.0:
                ncc_score = f_score

        prev_center = self._prev_target_center
        self._prev_frame = _center_crop(_gray_u8(frame_c))
        self._prev_frame_small = self._prev_frame
        self._prev_frame_shape = frame_c.shape

        if hit_center is not None and ncc_score >= float(cfg.min_ncc_score):
            self._target_visible_now = True
            cx, cy = hit_center
            if prev_center is not None:
                rvx = cx - prev_center[0] - ego_dx
                rvy = cy - prev_center[1] - ego_dy
                self._vel = (0.5 * self._vel[0] + 0.5 * rvx, 0.5 * self._vel[1] + 0.5 * rvy)
            else:
                self._vel = (0.0, 0.0)
            self._speed_ema = 0.5 * float(self._speed_ema) + 0.5 * math.hypot(self._vel[0], self._vel[1])
            self._prev_target_center = (float(cx), float(cy))
            self._last_target_center = (float(cx), float(cy))

            if self.servo_config.mode == "screen":
                obs = {
                    "effector": (float(r_xy[0]), float(r_xy[1])),
                    "target": (float(cx), float(cy)),
                    "target_confident": True,
                    "now_ms": float(t_now),
                }
                err_x, err_y = float(cx) - float(r_xy[0]), float(cy) - float(r_xy[1])
            else:
                obs = {
                    "error_px": (float(cx) - float(r_xy[0]), float(cy) - float(r_xy[1])),
                    "effector": (float(r_xy[0]), float(r_xy[1])),
                    "target": (float(cx), float(cy)),
                    "target_confident": True,
                    "now_ms": float(t_now),
                }
                err_x, err_y = float(cx) - float(r_xy[0]), float(cy) - float(r_xy[1])
            err_norm = float(math.hypot(err_x, err_y))

            s = self.servo.step(obs)
            s_status = str(s.get("status", "tracking"))
            s_converged = bool(s.get("converged", False)) and s_status in ("converged", "oscillation_settled")

            move_action: dict | None = None
            if (
                s.get("action") is not None
                and s_status not in _MOVE_FORBID_STATUSES
            ):
                cand = {"type": "move_rel", "dx": int(s["dx"]), "dy": int(s["dy"])}
                if _action_ok(cand):
                    move_action = cand
                    self._moves_issued += 1

            click_action: dict | None = None
            cooldown_active = False
            click_res: dict[str, Any] = {"allowed": False}
            if s_status not in _FAILURE_STATUSES and s_converged:
                try:
                    click_res = self.servo.click_when_aligned(button="left", clicks=1)
                except Exception:
                    click_res = {"allowed": False}

            if (
                click_res.get("allowed") is True
                and _action_ok(click_res.get("action"))
                and err_norm <= float(cfg.tolerance_px)
            ):
                if float(t_now) - float(self._last_click_logical_ms) >= float(cfg.cooldown_ms):
                    click_action = dict(click_res["action"])
                    status = "ready_to_click"
                    move_action = None
                else:
                    cooldown_active = True
                    status = "cooldown_wait"
                    move_action = None
            else:
                status = s_status

            return self._make_out(
                status=status,
                move_action=move_action,
                click_action=click_action,
                target_center=[float(cx), float(cy)],
                ncc_score=float(ncc_score),
                error_norm=err_norm,
                ego_dx=ego_dx,
                ego_dy=ego_dy,
                cooldown_active=cooldown_active,
                converged=s_converged,
            )

        # 本拍目标不可见：绝不输出 click_action，走伺服遮挡宽限状态机
        self._target_visible_now = False
        s = self.servo.step({"target": None, "target_confident": False, "now_ms": float(t_now)})
        s_status = str(s.get("status", "holding_occluded"))
        if self._prev_target_center is not None:
            self._prev_target_center = (
                float(self._prev_target_center[0] + ego_dx),
                float(self._prev_target_center[1] + ego_dy),
            )
        return self._make_out(
            status=s_status,
            move_action=None,
            click_action=None,
            target_center=None,
            ncc_score=float(ncc_score),
            error_norm=0.0,
            ego_dx=ego_dx,
            ego_dy=ego_dy,
            cooldown_active=False,
            converged=False,
        )

    def notify_click_executed(self, now_ms: float | None = None) -> None:
        """调用方确认已执行点击提案后调用：记录冷却起点并累计点击数。"""
        if now_ms is not None and _is_finite_number(now_ms):
            self._advance_clock(float(now_ms))
        self._last_click_logical_ms = float(self._logical_now_ms)
        self._clicks_done += 1

    # ------------------------------------------------------------------
    # 完整闭环循环
    # ------------------------------------------------------------------
    def run(
        self,
        get_frame_fn: Callable[[], Any],
        get_reticle_fn: Callable[[], Any],
        apply_fn: Callable[[dict], Any] | None = None,
        now_fn: Callable[[], Any] | None = None,
        max_clicks: int = 1,
        max_ticks: int = 200,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> dict[str, Any]:
        """闭环执行直到达到 ``max_clicks`` 或触发安全终止。

        - ``now_fn`` 为 None 时内部维护虚拟时钟，每轮递增 20.0ms（50FPS），无需真实 sleep
          即可推进冷却；
        - 终止失败态：``target_lost``、``diverged``、``invalid_input`` 立即终止；
          ``max_iterations`` 连续出现 3 拍仍不收敛时终止（``aborted_reason`` 如实记录）。
        """
        if not _is_int_strict(max_clicks) or int(max_clicks) < 1:
            raise ValueError("max_clicks 必须是 >=1 的整数")
        if not _is_int_strict(max_ticks) or int(max_ticks) < 1:
            raise ValueError("max_ticks 必须是 >=1 的整数")

        max_clicks_i = int(max_clicks)
        max_ticks_i = int(max_ticks)
        click_events: list[dict[str, Any]] = []
        moves_applied = 0
        virtual_disp = [0.0, 0.0]
        ticks = 0
        virtual_now = 0.0
        max_iter_streak = 0
        aborted_reason = ""
        completed = False

        for _ in range(max_ticks_i):
            now_ms: Any = now_fn() if now_fn is not None else virtual_now
            if now_fn is None:
                virtual_now += 20.0

            out = self.tick(get_frame_fn(), get_reticle_fn(), now_ms)
            ticks += 1
            status = out["status"]

            if status in ("target_lost", "diverged", "invalid_input"):
                aborted_reason = f"terminal_status:{status}"
                self._aborted += 1
                break

            if status == "max_iterations":
                max_iter_streak += 1
                if max_iter_streak >= 3:
                    aborted_reason = "max_iterations"
                    self._aborted += 1
                    break
            else:
                max_iter_streak = 0

            move_act = out["move_action"]
            if move_act is not None:
                if apply_fn is not None:
                    apply_fn(move_act)
                    moves_applied += 1
                else:
                    virtual_disp[0] += float(move_act.get("dx", 0))
                    virtual_disp[1] += float(move_act.get("dy", 0))
                    moves_applied += 1

            click_act = out["click_action"]
            if click_act is not None and apply_fn is not None:
                try:
                    apply_fn(click_act)
                except Exception:
                    # 回调可能已部分发出输入：保守启动冷却/计数后再向上抛出
                    self.notify_click_executed(now_ms)
                    raise
                self.notify_click_executed(now_ms)
                click_events.append(
                    {
                        "index": int(self._clicks_done),
                        "action": dict(click_act),
                        "logical_now_ms": float(self._logical_now_ms),
                    }
                )
                if len(click_events) >= max_clicks_i:
                    completed = True
                    break

            if sleep_fn is not None:
                sleep_fn(0.0)

        if not completed and not aborted_reason:
            aborted_reason = "max_ticks_exceeded"
            self._aborted += 1

        return {
            "completed": bool(completed),
            "aborted_reason": str(aborted_reason),
            "ticks": int(ticks),
            "moves_applied": int(moves_applied),
            "clicks_executed": int(len(click_events)),
            "click_events": click_events,
            "real_input_sent": False,
        }
