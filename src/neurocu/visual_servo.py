"""仿生视觉伺服与平滑追踪模块（Visual Servoing & Smooth Pursuit）。

纯内存 / 纯函数计算：本模块绝不触碰 OS 真实鼠标键盘、抓屏或网络，只根据观测
计算相对位移 ``move_rel``，并在硬闸 ``click_when_aligned`` 确认对准后返回可交给
``plan_and_validate`` 校验的点击动作字典。

支持两种模式：
- ``screen``：常规桌面光标对准，观测给 ``effector`` 与 ``target``，误差为
  ``filtered_target - effector``。
- ``reticle``：FPS 指针锁定（pointer-lock）视角伺服，准星不动，优先使用观测
  ``error_px``（目标相对准星的视觉误差向量），直接输出 ``move_rel`` 视角调整量。

允许的状态集合（``status``）：
``tracking``、``converged``、``oscillation_settled``、``holding_occluded``、
``target_lost``、``diverged``、``invalid_input``、``max_iterations``。

计数约定：``tick`` 每次调用 ``step`` 都加 1；``iteration`` 仅在发出非零移动步
时加 1，纯保持（holding）不消耗 ``max_iterations`` 移动预算。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from neurocu.universal_input_plan import plan_and_validate

__all__ = [
    "ServoConfig",
    "BiomimeticServo",
    "locate_template_ncc",
    "DEFAULT_CONFIG",
]

_ALLOWED_MODES = frozenset({"screen", "reticle"})
_TERMINAL_STATUSES = frozenset({"target_lost", "diverged", "invalid_input", "max_iterations"})
_VALID_CLICK_BUTTONS = frozenset({"left", "right", "middle"})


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
    """把长度 2 的序列安全转换为有限 float 元组；失败返回 None。"""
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


def _half_up(v: float) -> int:
    return math.floor(v + 0.5) if v >= 0.0 else math.ceil(v - 0.5)


def _round_step_clamped(ux: float, uy: float, max_step: float) -> tuple[int, int]:
    """四舍五入为整数位移，并保证欧氏范数不超过 max_step。"""
    dx, dy = _half_up(ux), _half_up(uy)
    for _ in range(4):
        norm = math.hypot(dx, dy)
        if norm <= max_step or norm == 0.0:
            break
        scale = max_step / norm
        dx, dy = _half_up(dx * scale), _half_up(dy * scale)
    # 兜底：若仍超出，按比例继续收缩整数分量
    while math.hypot(dx, dy) > max_step and (dx != 0 or dy != 0):
        if abs(dx) >= abs(dy) and dx != 0:
            dx -= 1 if dx > 0 else -1
        elif dy != 0:
            dy -= 1 if dy > 0 else -1
    return int(dx), int(dy)


@dataclass(frozen=True)
class ServoConfig:
    """视觉伺服参数配置（不可变，构造时校验全部字段合法性）。"""

    mode: str = "screen"
    kp: float = 0.55
    max_step_px: float = 120.0
    min_step_px: float = 1.0
    tolerance_px: float = 4.0
    max_iterations: int = 24
    smooth_alpha: float = 0.65
    damping: float = 0.25
    lost_grace_ticks: int = 4
    max_extrapolation_px: float = 60.0
    diverge_patience: int = 3

    def __post_init__(self) -> None:
        if self.mode not in _ALLOWED_MODES:
            raise ValueError(f"mode 仅允许 'screen' 或 'reticle'，当前为 {self.mode!r}")
        for name in (
            "kp",
            "max_step_px",
            "min_step_px",
            "tolerance_px",
            "smooth_alpha",
            "damping",
            "max_extrapolation_px",
        ):
            v = getattr(self, name)
            if not _is_finite_number(v):
                raise ValueError(f"{name} 必须是有限数值，当前为 {v!r}")
        if not (0.0 < float(self.kp) <= 1.5):
            raise ValueError("kp 必须满足 0 < kp <= 1.5")
        if float(self.max_step_px) <= 0.0:
            raise ValueError("max_step_px 必须 > 0")
        if float(self.min_step_px) < 0.0:
            raise ValueError("min_step_px 必须 >= 0")
        if float(self.tolerance_px) <= 0.0:
            raise ValueError("tolerance_px 必须 > 0")
        if not (0.0 < float(self.smooth_alpha) <= 1.0):
            raise ValueError("smooth_alpha 必须满足 0 < alpha <= 1")
        if not (0.0 <= float(self.damping) < 1.0):
            raise ValueError("damping 必须满足 0 <= damping < 1")
        if float(self.max_extrapolation_px) < 0.0:
            raise ValueError("max_extrapolation_px 必须 >= 0")
        if not _is_int_strict(self.max_iterations) or int(self.max_iterations) < 1:
            raise ValueError("max_iterations 必须是 >=1 的整数")
        if not _is_int_strict(self.lost_grace_ticks) or int(self.lost_grace_ticks) < 0:
            raise ValueError("lost_grace_ticks 必须是 >=0 的整数")
        if not _is_int_strict(self.diverge_patience) or int(self.diverge_patience) < 2:
            raise ValueError("diverge_patience 必须是 >=2 的整数")


DEFAULT_CONFIG = ServoConfig()


class BiomimeticServo:
    """仿生视觉伺服控制器（小脑前庭眼反射/背侧流平滑追踪 + 硬闸点击保护）。

    七大机制落点：
    1. Smooth Pursuit 低通：``screen`` 模式维护 ``filtered_target`` 一阶低通。
    2. Weber-Fechner 增益调度：大偏心（>8*tolerance）增益上浮大步逼近，近目标线性微调。
    3. Efference Copy 自运动补偿：结合上一拍施加位移与目标速度前馈估计误差演化，
       不把自己刚移动产生的误差减小重复累加；``reticle`` 模式下 ``error_px`` 本身
       已是相对准星的手眼误差，天然对视角自运动闭环。
    4. Oscillation Guard：连续两拍误差内积 <0 记一次方向反转；容差内 >=2 次连续反转
       判 ``oscillation_settled``；容差外 2~2.5 倍容差带内反转触发增益 0.5 衰减。
    5. Divergence Guard：发出非零位移后，误差范数相对前拍增长 >5% 记连续增大；
       达到 ``diverge_patience`` 拍先将自适应增益减半，达到 ``diverge_patience+1`` 拍
       立即锁存 ``diverged``（``target_lost`` 同样锁存，均只能由 ``reset()`` 解除）。
    6. Occlusion Hold：目标 None / 不可信 / 坐标非有限时，宽限期内原地保持
       ``holding_occluded``（零位移、不点击、不消耗移动迭代预算，仅可选内部参考外推，
       默认不外推位移），超过 ``lost_grace_ticks`` 锁存 ``target_lost``。
    7. 预算保护：非保持迭代计数 ``iteration`` 达到 ``max_iterations`` 且未收敛时返回
       ``status="max_iterations"``。
    """

    def __init__(
        self,
        config: ServoConfig | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.config = config if config is not None else DEFAULT_CONFIG
        if not isinstance(self.config, ServoConfig):
            raise ValueError("config 必须是 ServoConfig 实例或 None")
        self._sleep_fn = sleep_fn
        self.reset()

    def reset(self) -> None:
        """清空全部动态状态与锁存标记，恢复到刚构造时的初始状态。"""
        self._tick = 0
        self._iteration = 0
        self._filtered_target: tuple[float, float] | None = None
        self._prev_filtered_target: tuple[float, float] | None = None
        self._vel_est = (0.0, 0.0)
        self._prev_nonhold_error: tuple[float, float] | None = None
        self._prev_nonhold_norm: float | None = None
        self._last_move = (0.0, 0.0)
        self._reversals = 0
        self._grow_streak = 0
        self._gain_scale = 1.0
        self._lost_streak = 0
        self._diverged_latch = False
        self._lost_latch = False
        self._last_converged = False
        self._last_status = "tracking"
        self._last_error_vec = (0.0, 0.0)
        self._last_error_norm: float | None = None
        self._last_raw_error_norm: float | None = None
        self._last_effector: tuple[float, float] | None = None
        self._sim_effector: tuple[float, float] | None = None
        self._last_gain = self._effective_base_gain(0.0)
        self._moves_issued = 0
        self._last_now_ms: float | None = None
        self._last_dt_ms = 0.0

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _effective_base_gain(self, error_norm: float) -> float:
        """韦伯-费希纳调度：远球允许适度高增益，近球平滑回落到基础增益附近。"""
        cfg = self.config
        far_threshold = 8.0 * float(cfg.tolerance_px)
        kp = float(cfg.kp)
        if error_norm > far_threshold:
            gain = min(1.5, kp * 1.4)
        else:
            ratio = max(0.0, min(1.0, error_norm / far_threshold)) if far_threshold > 0 else 1.0
            gain = kp * (0.95 + 0.05 * ratio)
        gain *= self._gain_scale
        return float(min(1.5, max(1e-3, gain)))

    def _result(
        self,
        status: str,
        dx: int = 0,
        dy: int = 0,
        converged: bool = False,
        error_vec: tuple[float, float] | None = None,
        gain: float | None = None,
    ) -> dict[str, Any]:
        ev = error_vec if error_vec is not None else self._last_error_vec
        ex, ey = float(ev[0]), float(ev[1])
        if not (math.isfinite(ex) and math.isfinite(ey)):
            ex, ey = 0.0, 0.0
            ev = (0.0, 0.0)
        norm = float(math.hypot(ex, ey))
        g = float(gain if gain is not None else self._last_gain)
        if not math.isfinite(g) or g <= 0.0:
            g = 1e-3
        move = dx != 0 or dy != 0
        action = None
        if move and not converged and status == "tracking":
            cand = {"type": "move_rel", "dx": int(dx), "dy": int(dy)}
            try:
                check = plan_and_validate(cand)
                if check["validation"]["ok"] is True:
                    action = cand
            except Exception:
                action = None
            if action is None:
                dx, dy = 0, 0
        self._last_status = status
        self._last_converged = bool(converged)
        self._last_error_vec = ev
        self._last_error_norm = norm
        self._last_gain = g
        return {
            "dx": int(dx),
            "dy": int(dy),
            "action": action,
            "converged": bool(converged),
            "status": status,
            "error_px": [ex, ey],
            "error_norm": norm,
            "gain": g,
            "iteration": int(self._iteration),
            "tick": int(self._tick),
        }

    def _latch_result(self) -> dict[str, Any] | None:
        if self._diverged_latch:
            return self._result("diverged", converged=False)
        if self._lost_latch:
            return self._result("target_lost", converged=False)
        return None

    def _handle_occluded(self) -> dict[str, Any]:
        self._lost_streak += 1
        self._grow_streak = 0
        self._prev_nonhold_error = None
        self._prev_nonhold_norm = None
        self._last_move = (0.0, 0.0)
        self._last_converged = False
        self._last_raw_error_norm = None
        if self._lost_streak > int(self.config.lost_grace_ticks):
            self._lost_latch = True
            return self._result("target_lost", converged=False)
        return self._result("holding_occluded", converged=False)

    # ------------------------------------------------------------------
    # 单拍决策
    # ------------------------------------------------------------------
    def step(self, observation: dict) -> dict[str, Any]:
        """根据当前观测计算一拍视觉伺服决策（纯计算，绝不调用真实输入或网络）。

        输入异常约定：
        - ``observation`` 非 dict、``effector`` 非有限数对（且非内部模拟位置可用）、
          ``target`` 为不可解析的非序列/错误长度（如 ``"bad"``）等 → ``invalid_input``；
        - ``target=None``、``target_confident=False``、``target`` 数值含 NaN/inf →
          走遮挡宽限 ``holding_occluded``，超宽限锁存 ``target_lost``。
        """
        self._tick += 1
        latched = self._latch_result()
        if latched is not None:
            return latched
        if not isinstance(observation, dict):
            return self._result("invalid_input", converged=False)

        mode = self.config.mode
        target_raw = observation.get("target")
        target_present = "target" in observation and target_raw is not None
        target_xy = _as_xy(target_raw) if target_present else None
        confident = observation.get("target_confident", True)
        if not isinstance(confident, bool):
            return self._result("invalid_input", converged=False)

        raw_err_norm: float | None = None

        # reticle 模式优先使用 error_px
        e_vec: tuple[float, float] | None = None
        if mode == "reticle":
            err_given = "error_px" in observation and observation.get("error_px") is not None
            if err_given:
                err_xy = _as_xy(observation.get("error_px"))
                if err_xy is None:
                    return self._result("invalid_input", converged=False)
                eff_raw = observation.get("effector")
                if eff_raw is not None:
                    eff_xy = _as_xy(eff_raw)
                    if eff_xy is None:
                        return self._result("invalid_input", converged=False)
                    self._last_effector = eff_xy
                if target_present and target_raw is not None and _as_xy(target_raw) is None:
                    # 目标坐标明确为非有限数值（NaN/inf）时按遮挡处理
                    try:
                        if len(target_raw) == 2 and not isinstance(target_raw, (str, bytes)):
                            return self._handle_occluded()
                    except Exception:
                        pass
                if not confident:
                    return self._handle_occluded()
                e_vec = err_xy
                raw_err_norm = float(math.hypot(err_xy[0], err_xy[1]))
            else:
                if not confident:
                    return self._handle_occluded()
                if target_present and target_xy is None:
                    # 非有限目标坐标视为短暂遮挡
                    return self._handle_occluded()
                eff_raw = observation.get("effector")
                eff_xy = _as_xy(eff_raw) if eff_raw is not None else None
                if target_xy is None:
                    return self._handle_occluded()
                if eff_xy is None:
                    return self._result("invalid_input", converged=False)
                self._last_effector = eff_xy
                e_vec = (target_xy[0] - eff_xy[0], target_xy[1] - eff_xy[1])
                raw_err_norm = float(math.hypot(e_vec[0], e_vec[1]))
                if not confident:
                    return self._handle_occluded()
        else:
            # screen 模式
            eff_raw = observation.get("effector")
            eff_xy = _as_xy(eff_raw) if eff_raw is not None else None
            if eff_raw is not None and eff_xy is None:
                return self._result("invalid_input", converged=False)
            if eff_xy is None:
                return self._result("invalid_input", converged=False)
            self._last_effector = eff_xy
            if not confident or target_raw is None:
                return self._handle_occluded()
            if target_present and target_xy is None:
                # 字符串等明显坏类型判 invalid_input；数值序列含 NaN/inf 判遮挡
                if isinstance(target_raw, (str, bytes)) or not hasattr(target_raw, "__len__"):
                    return self._result("invalid_input", converged=False)
                try:
                    if len(target_raw) != 2:
                        return self._result("invalid_input", converged=False)
                except Exception:
                    return self._result("invalid_input", converged=False)
                return self._handle_occluded()
            if target_xy is None:
                return self._handle_occluded()
            # 平滑追踪低通（首拍直接初始化）
            if self._filtered_target is None:
                self._filtered_target = target_xy
            else:
                a = float(self.config.smooth_alpha)
                ft = self._filtered_target
                self._filtered_target = (
                    ft[0] + a * (target_xy[0] - ft[0]),
                    ft[1] + a * (target_xy[1] - ft[1]),
                )
            e_vec = (
                self._filtered_target[0] - eff_xy[0],
                self._filtered_target[1] - eff_xy[1],
            )
            raw_err_norm = float(math.hypot(target_xy[0] - eff_xy[0], target_xy[1] - eff_xy[1]))

        assert e_vec is not None
        if not (math.isfinite(e_vec[0]) and math.isfinite(e_vec[1])):
            return self._result("invalid_input", converged=False)

        # 目标恢复有效观测：清零丢失连击
        self._lost_streak = 0
        err_norm = float(math.hypot(e_vec[0], e_vec[1]))
        self._last_raw_error_norm = float(raw_err_norm if raw_err_norm is not None else err_norm)
        cfg = self.config

        # 速度估计（仅用于内部前馈；非单调/倒退 now_ms 安全忽略）
        if self._prev_filtered_target is not None and mode == "screen":
            vx = self._filtered_target[0] - self._prev_filtered_target[0]  # type: ignore[index]
            vy = self._filtered_target[1] - self._prev_filtered_target[1]  # type: ignore[index]
            self._vel_est = (0.5 * self._vel_est[0] + 0.5 * vx, 0.5 * self._vel_est[1] + 0.5 * vy)
        now_ms = observation.get("now_ms")
        if _is_finite_number(now_ms):
            if self._last_now_ms is not None and float(now_ms) > self._last_now_ms:
                self._last_dt_ms = float(now_ms) - self._last_now_ms
            self._last_now_ms = float(now_ms)

        # 发散保护（仅在发出过非零移动后统计，且必须是连续非保持拍）
        if self._moves_issued > 0 and self._prev_nonhold_norm is not None:
            if err_norm > self._prev_nonhold_norm * 1.05:
                self._grow_streak += 1
            else:
                self._grow_streak = 0
            if self._grow_streak >= int(cfg.diverge_patience) + 1:
                self._diverged_latch = True
                self._prev_nonhold_error = e_vec
                self._prev_nonhold_norm = err_norm
                return self._result("diverged", converged=False, error_vec=e_vec)
            if self._grow_streak >= int(cfg.diverge_patience):
                self._gain_scale = max(0.05, self._gain_scale * 0.5)
        else:
            self._grow_streak = 0

        # 振荡检测：连续两拍误差向量内积 < 0
        reversal_now = False
        if self._prev_nonhold_error is not None:
            dot = e_vec[0] * self._prev_nonhold_error[0] + e_vec[1] * self._prev_nonhold_error[1]
            if dot < 0.0:
                self._reversals += 1
                reversal_now = True
            else:
                self._reversals = 0

        # 收敛判定优先于预算耗尽
        if err_norm <= float(cfg.tolerance_px):
            self._prev_nonhold_error = e_vec
            self._prev_nonhold_norm = err_norm
            if mode == "screen" and self._filtered_target is not None:
                self._prev_filtered_target = self._filtered_target
            status = "oscillation_settled" if self._reversals >= 2 else "converged"
            return self._result(status, converged=True, error_vec=e_vec)

        # 预算耗尽（非保持移动计数）
        if self._iteration >= int(cfg.max_iterations):
            return self._result("max_iterations", converged=False, error_vec=e_vec)

        # 振荡带内增益衰减（2*tolerance 到 2.5*tolerance 附近，新发生反转时衰减）
        if self._reversals >= 2 and err_norm <= 2.5 * float(cfg.tolerance_px) and reversal_now:
            self._gain_scale = max(0.05, self._gain_scale * 0.5)

        gain = self._effective_base_gain(err_norm)
        # Efference copy + 速度前馈 + 阻尼：仅在上一拍位移方向与当前误差反向
        # （即发生过冲）时施加阻尼刹停，正常逼近途中不刹停自运动速度；
        # reticle 的 error_px 本身对视角自运动闭环，screen 叠加目标速度前馈。
        dot_move_err = self._last_move[0] * e_vec[0] + self._last_move[1] * e_vec[1]
        damp_x = float(cfg.damping) * self._last_move[0] if dot_move_err < 0.0 else 0.0
        damp_y = float(cfg.damping) * self._last_move[1] if dot_move_err < 0.0 else 0.0
        if mode == "reticle":
            ux = gain * e_vec[0] - damp_x
            uy = gain * e_vec[1] - damp_y
        else:
            ux = gain * e_vec[0] + 0.6 * self._vel_est[0] - damp_x
            uy = gain * e_vec[1] + 0.6 * self._vel_est[1] - damp_y

        step_norm = math.hypot(ux, uy)
        if step_norm > float(cfg.max_step_px) and step_norm > 0.0:
            scale = float(cfg.max_step_px) / step_norm
            ux, uy = ux * scale, uy * scale
            step_norm = float(cfg.max_step_px)

        dx, dy = _round_step_clamped(ux, uy, float(cfg.max_step_px))
        if (dx == 0 and dy == 0) or step_norm < float(cfg.min_step_px):
            # 步长太小（低于最小有效步长）时保持不抖动，不消耗移动预算
            if (dx != 0 or dy != 0) and math.hypot(dx, dy) < float(cfg.min_step_px):
                dx, dy = 0, 0
            self._last_move = (0.0, 0.0)
            self._prev_nonhold_error = e_vec
            self._prev_nonhold_norm = err_norm
            if mode == "screen" and self._filtered_target is not None:
                self._prev_filtered_target = self._filtered_target
            return self._result("tracking", dx=0, dy=0, converged=False, error_vec=e_vec, gain=gain)

        # 确保非零浮点步长经取整后依然非零（步长足够时）
        if dx == 0 and dy == 0 and step_norm >= max(float(cfg.min_step_px), 1.0):
            if abs(ux) >= abs(uy):
                dx = 1 if ux >= 0 else -1
            else:
                dy = 1 if uy >= 0 else -1

        self._iteration += 1
        self._moves_issued += 1
        self._last_move = (float(dx), float(dy))
        self._prev_nonhold_error = e_vec
        self._prev_nonhold_norm = err_norm
        if mode == "screen" and self._filtered_target is not None:
            self._prev_filtered_target = self._filtered_target
        return self._result("tracking", dx=dx, dy=dy, converged=False, error_vec=e_vec, gain=gain)

    # ------------------------------------------------------------------
    # 闭环循环与点击硬闸
    # ------------------------------------------------------------------
    def run_loop(
        self,
        observe_fn: Callable[[], dict],
        apply_fn: Callable[[dict], Any] | None = None,
        max_iterations: int | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> dict[str, Any]:
        """同步闭环执行 ``observe_fn -> step -> apply_fn``，直到收敛或终止/预算耗尽。

        ``apply_fn`` 为 None 时仅做纯内存自模拟（维护 ``virtual_displacement`` 与内部
        模拟位置 ``_sim_effector``），本模块自身恒不发送 OS 输入（``real_input_sent``
        恒为 False）。终止条件：收敛、锁存/无效状态、``tick`` 达到预算上限或硬顶
        ``max(config.max_iterations * 4, 32)``；holding 拍也计入总 tick 上限。
        """
        cfg = self.config
        hard_cap = max(int(cfg.max_iterations) * 4, 32)
        if max_iterations is not None and _is_finite_number(max_iterations):
            tick_limit = min(int(max_iterations), int(cfg.max_iterations))
        else:
            tick_limit = int(cfg.max_iterations)
        tick_limit = max(1, min(tick_limit, hard_cap))

        sleeper = sleep_fn if sleep_fn is not None else self._sleep_fn
        ticks = 0
        move_steps = 0
        applied_actions = 0
        virtual_displacement = [0.0, 0.0]
        final_status = "max_iterations"
        final_converged = False
        final_error_norm = float(self._last_error_norm or 0.0)
        reason = "tick budget reached"

        while ticks < hard_cap:
            obs = observe_fn()
            if isinstance(obs, dict) and cfg.mode == "screen":
                if self._sim_effector is None:
                    self._sim_effector = _as_xy(obs.get("effector")) or (0.0, 0.0)
                if obs.get("effector") is None:
                    obs = {**obs, "effector": self._sim_effector}

            s = self.step(obs)
            ticks += 1
            can_apply = ticks <= tick_limit

            if can_apply and s["action"] is not None and not s["converged"] and s["status"] == "tracking":
                move_steps += 1
                if apply_fn is not None:
                    apply_fn(s["action"])
                    applied_actions += 1
                else:
                    dx, dy = s["dx"], s["dy"]
                    virtual_displacement[0] += float(dx)
                    virtual_displacement[1] += float(dy)
                    base = self._sim_effector if self._sim_effector is not None else (0.0, 0.0)
                    self._sim_effector = (base[0] + float(dx), base[1] + float(dy))

            final_status = s["status"]
            final_converged = bool(s["converged"])
            final_error_norm = float(s["error_norm"])

            if final_converged:
                reason = "converged within tolerance"
                break
            if final_status in _TERMINAL_STATUSES:
                reason = f"terminal status: {final_status}"
                break
            # holding 拍在预算到点时立即终止；末拍位移允许追加一次只读确认拍（不 apply 新动作）
            if ticks >= tick_limit:
                if not can_apply or s["action"] is None:
                    break
            if sleeper is not None:
                sleeper(0.0)
        else:
            final_status = "max_iterations"
            final_converged = False

        if final_status == "max_iterations" and not final_converged:
            reason = "tick budget reached"
        elif not final_converged and final_status not in _TERMINAL_STATUSES:
            final_status = "max_iterations"
            reason = "tick budget reached"

        if final_converged and final_status not in ("converged", "oscillation_settled"):
            final_status = "converged"
        return {
            "status": final_status,
            "converged": bool(final_converged),
            "ticks": int(ticks),
            "move_steps": int(move_steps),
            "final_error_norm": float(final_error_norm),
            "applied_actions": int(applied_actions),
            "real_input_sent": False,
            "reason": reason,
            "virtual_displacement": [float(virtual_displacement[0]), float(virtual_displacement[1])],
        }

    def click_when_aligned(self, button: str = "left", clicks: int = 1) -> dict[str, Any]:
        """未对准硬闸：仅在最近一次有效观测已收敛且误差在容差内时返回合法 click 动作。"""
        if self._diverged_latch:
            return {"allowed": False, "reason": "diverged latch active", "action": None}
        if self._lost_latch or self._lost_streak > 0:
            return {"allowed": False, "reason": "target lost or occluded", "action": None}
        if button not in _VALID_CLICK_BUTTONS:
            return {"allowed": False, "reason": f"invalid button: {button!r}", "action": None}
        if not _is_int_strict(clicks) or not (1 <= int(clicks) <= 3):
            return {"allowed": False, "reason": "clicks must be integer in 1..3", "action": None}
        if self._last_error_norm is None or self._last_status not in ("converged", "oscillation_settled"):
            return {"allowed": False, "reason": "not converged on latest valid observation", "action": None}
        if not self._last_converged or self._last_error_norm > float(self.config.tolerance_px):
            return {"allowed": False, "reason": "latest error exceeds tolerance", "action": None}
        if self._last_raw_error_norm is None or self._last_raw_error_norm > float(self.config.tolerance_px):
            return {"allowed": False, "reason": "raw target error exceeds tolerance", "action": None}

        if self._last_effector is not None:
            cx, cy = self._last_effector
        else:
            cx, cy = 0.0, 0.0
        action = {
            "type": "click",
            "x": int(_half_up(cx)),
            "y": int(_half_up(cy)),
            "button": button,
            "clicks": int(clicks),
        }
        try:
            check = plan_and_validate(action)
            if check["validation"]["ok"] is not True:
                return {"allowed": False, "reason": "click action failed validation", "action": None}
        except Exception as exc:
            return {"allowed": False, "reason": f"click validation error: {exc}", "action": None}
        return {"allowed": True, "reason": "aligned", "action": action}


def _ncc_invalid(reason: str) -> dict[str, Any]:
    return {"found": False, "center": None, "score": 0.0, "bbox": None, "reason": reason}


def locate_template_ncc(
    frame_rgb: Any,
    template_rgb: Any,
    roi: tuple[int, int, int, int] | None = None,
    min_score: float = 0.65,
    search_stride: int = 1,
) -> dict[str, Any]:
    """纯 numpy 归一化互相关（NCC）模板匹配。

    - ``score`` 范围为 [-1.0, 1.0]（如实返回最高 NCC，未命中也如实报告最高得分）；
    - 命中条件：最高分 >= ``min_score``；命中时 ``bbox`` 为整数 ``[x0, y0, x1, y1]``
      （右下开区间 ``x0+tw, y0+th``），``center`` 统一取像素索引中心
      ``[x0 + (tw-1)/2.0, y0 + (th-1)/2.0]``；未命中 ``center=None, bbox=None``；
    - 零方差模板或零方差窗口安全记为 ``score=0.0``，绝不产生 NaN；
    - 计算全向量化：积分图（summed-area table）求窗口局部平方和，粗搜互相关用
      ``numpy.fft`` 三通道相关计算完整网格（避免步长漏检粗峰）后按 ``search_stride``
      抽样，再用 ``sliding_window_view`` 分块（每次最多 64 行）对 top-3 候选在
      ``±search_stride`` 邻域以 stride=1 做精确互相关精修，无任何逐像素 Python 滑窗。
    """
    try:
        frame = np.asarray(frame_rgb)
        tpl = np.asarray(template_rgb)
    except Exception:
        return _ncc_invalid("frame or template cannot be converted to ndarray")
    if frame.ndim != 3 or frame.shape[2] != 3:
        return _ncc_invalid("frame_rgb must have shape (H, W, 3)")
    if tpl.ndim != 3 or tpl.shape[2] != 3:
        return _ncc_invalid("template_rgb must have shape (h, w, 3)")
    th, tw = int(tpl.shape[0]), int(tpl.shape[1])
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if th < 1 or tw < 1 or fh < 1 or fw < 1:
        return _ncc_invalid("empty frame or template")
    if th > fh or tw > fw:
        return _ncc_invalid("template larger than frame")

    x0, y0, x1, y1 = 0, 0, fw, fh
    if roi is not None:
        try:
            if len(roi) != 4:  # type: ignore[arg-type]
                return _ncc_invalid("roi must be (x0, y0, x1, y1)")
            rx0, ry0, rx1, ry1 = (float(v) for v in roi)
            if not all(math.isfinite(v) for v in (rx0, ry0, rx1, ry1)):
                return _ncc_invalid("roi contains non-finite coordinates")
            x0 = max(0, min(fw, int(math.floor(rx0))))
            y0 = max(0, min(fh, int(math.floor(ry0))))
            x1 = max(0, min(fw, int(math.ceil(rx1))))
            y1 = max(0, min(fh, int(math.ceil(ry1))))
        except Exception:
            return _ncc_invalid("invalid roi")
        if x1 <= x0 or y1 <= y0:
            return _ncc_invalid("roi empty after clipping to image bounds")
        if th > (y1 - y0) or tw > (x1 - x0):
            return _ncc_invalid("template larger than roi")

    try:
        stride = int(search_stride)
    except Exception:
        stride = 1
    stride = max(1, stride)
    try:
        min_s = float(min_score)
        if not math.isfinite(min_s):
            min_s = 0.65
    except Exception:
        min_s = 0.65

    patch = np.asarray(frame[y0:y1, x0:x1, :3], dtype=np.float64)
    t_arr = np.asarray(template_rgb, dtype=np.float64)
    t_zero = t_arr - t_arr.mean(axis=(0, 1), keepdims=True)
    t_norm2 = float((t_zero * t_zero).sum())
    if t_norm2 <= 1e-12:
        return {"found": False, "center": None, "score": 0.0, "bbox": None, "reason": "zero-variance template"}

    ph, pw = patch.shape[0], patch.shape[1]
    max_oy = ph - th  # inclusive max top-left offset relative to patch origin
    max_ox = pw - tw
    out_h, out_w = max_oy + 1, max_ox + 1
    npix = float(th * tw)

    # 积分图（含平方项）计算窗口局部方差：O(1) 每位置，零大滑窗数组
    ii_sum = np.zeros((ph + 1, pw + 1, 3), dtype=np.float64)
    ii_sq = np.zeros((ph + 1, pw + 1, 3), dtype=np.float64)
    ii_sum[1:, 1:, :] = np.cumsum(np.cumsum(patch, axis=0), axis=1)
    ii_sq[1:, 1:, :] = np.cumsum(np.cumsum(patch * patch, axis=0), axis=1)
    ws = ii_sum[th:, tw:] - ii_sum[:-th, tw:] - ii_sum[th:, :-tw] + ii_sum[:-th, :-tw]
    ws2 = ii_sq[th:, tw:] - ii_sq[:-th, tw:] - ii_sq[th:, :-tw] + ii_sq[:-th, :-tw]
    w_dev2 = np.maximum((ws2 - (ws * ws) / npix).sum(axis=2), 0.0)
    mean_sq_total = (ws * ws).sum(axis=2) / (npix * npix)
    # 尺度不变零方差窗口判定（均匀亮度块方差接近 0 时安全记 0 分）
    w_nonzero = w_dev2 > (1e-9 * np.maximum(mean_sq_total, 1e-12) + 1e-12)
    denom = np.sqrt(t_norm2 * w_dev2)

    # 互相关分子：sum((T-mean(T))*W) == sum((T-mean(T))*W_centered)（因 sum(T-mean(T))=0）。
    # 用 numpy.fft 做精确线性相关（模板翻转后卷积切片），三通道求和，再按 stride 抽样粗网格。
    fh, fw = ph + th - 1, pw + tw - 1
    corr = np.zeros((out_h, out_w), dtype=np.float64)
    for c in range(3):
        f_p = np.fft.rfft2(patch[:, :, c], s=(fh, fw))
        f_t = np.fft.rfft2(t_zero[::-1, ::-1, c], s=(fh, fw))
        conv = np.fft.irfft2(f_p * f_t, s=(fh, fw))
        corr += conv[th - 1 : th - 1 + out_h, tw - 1 : tw - 1 + out_w]
    scores_all = np.zeros((out_h, out_w), dtype=np.float64)
    np.divide(corr, denom, out=scores_all, where=w_nonzero & (denom > 1e-12))
    np.clip(scores_all, -1.0, 1.0, out=scores_all)

    # 粗搜：按 search_stride 抽样完整网格（避免步长漏检粗峰）
    coarse = scores_all[::stride, ::stride]
    ny_c, nx_c = coarse.shape
    flat = coarse.reshape(-1)
    k_pool = min(flat.size, 512)
    if k_pool < flat.size:
        pool_idx = np.argpartition(flat, -k_pool)[-k_pool:]
    else:
        pool_idx = np.arange(flat.size)
    pool_idx = pool_idx[np.argsort(flat[pool_idx])[::-1]]
    # 空间去重挑选至多 5 个分离的粗候选，避免 top 全落在同一噪声尖峰邻域
    candidates: list[tuple[int, int]] = []
    for fi in pool_idx:
        iy, ix = divmod(int(fi), nx_c)
        cy_px, cx_px = iy * stride, ix * stride
        if all(abs(cy_px - py) >= max(1, stride // 2) or abs(cx_px - px) >= max(1, stride // 2)
               for py, px in candidates):
            candidates.append((cy_px, cx_px))
        if len(candidates) >= 5:
            break

    # 精修：对 top-3 候选在 ±search_stride 邻域用 sliding_window_view 分块（每次最多 64 行）
    # 直接计算精确 NCC 分子，保证像素级精确命中且不受 FFT 浮点尾差影响。
    from numpy.lib.stride_tricks import sliding_window_view

    win_view = sliding_window_view(patch, (th, tw), axis=(0, 1))  # (Y, X, 3, th, tw)
    t_flat = np.ascontiguousarray(t_zero.transpose(2, 0, 1).reshape(-1), dtype=np.float64)

    def _refine_scores(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        ny, nx = len(ys), len(xs)
        out = np.zeros((ny, nx), dtype=np.float64)
        if ny == 0 or nx == 0:
            return out
        rows_per_chunk = max(1, min(64, 32768 // max(1, nx)))
        for r0 in range(0, ny, rows_per_chunk):
            r1 = min(ny, r0 + rows_per_chunk)
            y_a, y_b = int(ys[r0]), int(ys[r1 - 1]) + 1
            x_a, x_b = int(xs[0]), int(xs[-1]) + 1
            block = win_view[y_a:y_b, x_a:x_b]
            mat = np.asarray(block, dtype=np.float64).reshape(-1, t_flat.size)
            numer = mat @ t_flat
            d_sub = denom[ys[r0:r1][:, None], xs[None, :]]
            sc = np.zeros_like(numer)
            np.divide(numer, d_sub.reshape(-1), out=sc, where=d_sub.reshape(-1) > 1e-12)
            out[r0:r1] = np.clip(sc.reshape(r1 - r0, nx), -1.0, 1.0)
        return out

    best_score = -2.0
    best_xy: tuple[int, int] | None = None
    refine_points = candidates[:5] + [(max_oy, max_ox)]
    for cy, cx in refine_points:
        fy0 = max(0, min(max_oy, cy - stride))
        fy1 = max(0, min(max_oy, cy + stride))
        fx0 = max(0, min(max_ox, cx - stride))
        fx1 = max(0, min(max_ox, cx + stride))
        if fy1 < fy0 or fx1 < fx0:
            continue
        ys_f = np.arange(fy0, fy1 + 1, dtype=np.intp)
        xs_f = np.arange(fx0, fx1 + 1, dtype=np.intp)
        scores_f = _refine_scores(ys_f, xs_f)
        mi = int(np.argmax(scores_f))
        iy, ix = divmod(mi, len(xs_f))
        sc = float(scores_f[iy, ix])
        if sc > best_score:
            best_score = sc
            best_xy = (int(xs_f[ix]), int(ys_f[iy]))

    score_out = float(best_score if best_xy is not None else 0.0)
    score_out = max(-1.0, min(1.0, score_out)) if math.isfinite(score_out) else 0.0
    best_nonzero = bool(
        best_xy is not None
        and 0 <= best_xy[1] < out_h
        and 0 <= best_xy[0] < out_w
        and bool(w_nonzero[best_xy[1], best_xy[0]])
    )
    if best_xy is not None and score_out >= min_s and best_nonzero:
        bx = x0 + int(best_xy[0])
        by = y0 + int(best_xy[1])
        cx_f = bx + (tw - 1) / 2.0
        cy_f = by + (th - 1) / 2.0
        return {
            "found": True,
            "center": [float(cx_f), float(cy_f)],
            "score": score_out,
            "bbox": [int(bx), int(by), int(bx + tw), int(by + th)],
            "reason": "matched",
        }
    if best_xy is not None and not best_nonzero:
        reason_out = "zero-variance window"
    elif best_xy is not None:
        reason_out = "score below min_score"
    else:
        reason_out = "no candidates"
    return {
        "found": False,
        "center": None,
        "score": score_out,
        "bbox": None,
        "reason": reason_out,
    }
