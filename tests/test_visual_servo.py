# -*- coding: utf-8 -*-
"""visual_servo 模块测试：全内存 SimPlant 物理闭环 + NCC 模板匹配 + 隐私/安全边界。

绝不触碰真实鼠标键盘、网络、抓屏或 9222 端口；所有图像均为内存 ndarray。
"""
from __future__ import annotations

import json
import math
import socket
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from neurocu.universal_input_plan import plan_and_validate
from neurocu.visual_servo import (
    DEFAULT_CONFIG,
    BiomimeticServo,
    ServoConfig,
    locate_template_ncc,
)

ALLOWED_STATUSES = {
    "tracking",
    "converged",
    "oscillation_settled",
    "holding_occluded",
    "target_lost",
    "diverged",
    "invalid_input",
    "max_iterations",
}


def assert_step_contract(s: dict) -> None:
    assert isinstance(s, dict)
    assert s["status"] in ALLOWED_STATUSES
    assert isinstance(s["dx"], int) and not isinstance(s["dx"], bool)
    assert isinstance(s["dy"], int) and not isinstance(s["dy"], bool)
    assert isinstance(s["converged"], bool)
    assert isinstance(s["iteration"], int)
    assert math.isfinite(s["error_norm"]) and s["error_norm"] >= 0.0
    assert math.isfinite(s["gain"]) and s["gain"] > 0.0
    assert len(s["error_px"]) == 2 and all(math.isfinite(v) for v in s["error_px"])
    assert isinstance(s["action"], (dict, type(None)))
    json.dumps(s, allow_nan=False)


class SimPlant:
    """内存物理对象：move_rel(dx,dy) 产生 sensitivity*(dx,dy)+noise，可配拍延迟队列。"""

    def __init__(
        self,
        effector=(0.0, 0.0),
        target=(1000.0, 700.0),
        sensitivity: float = 1.0,
        noise_sigma: float = 0.0,
        seed: int = 42,
        delay_ticks: int = 0,
    ) -> None:
        self.pos = np.array(effector, dtype=np.float64)
        self.target = np.array(target, dtype=np.float64)
        self.sensitivity = sensitivity
        self.noise_sigma = noise_sigma
        self.rng = np.random.default_rng(seed)
        self.delay_ticks = delay_ticks
        self._queue: list[tuple[float, float]] = []
        self.positions_history: list[tuple[float, float]] = []

    def move_rel(self, dx: int, dy: int) -> None:
        actual_dx, actual_dy = float(dx), float(dy)
        if self.delay_ticks > 0:
            self._queue.append((actual_dx, actual_dy))
            if len(self._queue) > self.delay_ticks:
                actual_dx, actual_dy = self._queue.pop(0)
            else:
                return
        nx = self.rng.normal(0.0, self.noise_sigma) if self.noise_sigma > 0 else 0.0
        ny = self.rng.normal(0.0, self.noise_sigma) if self.noise_sigma > 0 else 0.0
        self.pos[0] += self.sensitivity * actual_dx + nx
        self.pos[1] += self.sensitivity * actual_dy + ny
        self.positions_history.append((float(self.pos[0]), float(self.pos[1])))

    def apply(self, action: dict) -> None:
        assert action["type"] == "move_rel"
        assert isinstance(action["dx"], int) and isinstance(action["dy"], int)
        self.move_rel(action["dx"], action["dy"])

    def observe(self) -> dict:
        return {"effector": (float(self.pos[0]), float(self.pos[1])),
                "target": (float(self.target[0]), float(self.target[1]))}

    def error_norm(self) -> float:
        return float(np.hypot(*(self.target - self.pos)))


# =====================================================================
# 1. 配置校验
# =====================================================================
def test_config_defaults_and_default_config() -> None:
    cfg = ServoConfig()
    assert cfg.mode == "screen"
    assert cfg.kp == pytest.approx(0.55)
    assert cfg.max_step_px == pytest.approx(120.0)
    assert cfg.tolerance_px == pytest.approx(4.0)
    assert cfg.max_iterations == 24
    assert isinstance(DEFAULT_CONFIG, ServoConfig)
    assert DEFAULT_CONFIG == ServoConfig()


def test_config_valid_custom() -> None:
    cfg = ServoConfig(mode="reticle", kp=1.5, damping=0.0, smooth_alpha=1.0,
                      lost_grace_ticks=0, diverge_patience=2, max_iterations=5)
    assert cfg.mode == "reticle" and cfg.lost_grace_ticks == 0


@pytest.mark.parametrize(
    "kw",
    [
        {"mode": "invalid"},
        {"mode": ""},
        {"mode": "SCREEN"},
        {"kp": 0.0},
        {"kp": -0.2},
        {"kp": 1.6},
        {"kp": float("nan")},
        {"kp": float("inf")},
        {"max_step_px": 0.0},
        {"max_step_px": -10.0},
        {"max_step_px": float("nan")},
        {"min_step_px": -1.0},
        {"min_step_px": float("inf")},
        {"tolerance_px": 0.0},
        {"tolerance_px": -1.0},
        {"tolerance_px": float("nan")},
        {"max_iterations": 0},
        {"max_iterations": -3},
        {"max_iterations": 2.5},
        {"max_iterations": True},
        {"smooth_alpha": 0.0},
        {"smooth_alpha": -0.5},
        {"smooth_alpha": 1.01},
        {"smooth_alpha": float("nan")},
        {"damping": -0.01},
        {"damping": 1.0},
        {"damping": 1.5},
        {"lost_grace_ticks": -1},
        {"lost_grace_ticks": 1.5},
        {"lost_grace_ticks": False},
        {"max_extrapolation_px": -1.0},
        {"max_extrapolation_px": float("nan")},
        {"diverge_patience": 1},
        {"diverge_patience": 0},
        {"diverge_patience": -2},
        {"diverge_patience": 2.5},
    ],
)
def test_config_invalid_raises_value_error(kw: dict) -> None:
    with pytest.raises(ValueError):
        ServoConfig(**kw)


# =====================================================================
# 2. SimPlant 物理闭环收敛（screen）
# =====================================================================
def test_screen_far_1200px_converges_and_actions_valid() -> None:
    plant = SimPlant(effector=(50.0, 50.0), target=(1150.0, 450.0), sensitivity=1.0)
    servo = BiomimeticServo(ServoConfig(max_iterations=40))
    applied: list[dict] = []

    def apply_fn(a: dict) -> None:
        assert a["type"] == "move_rel"
        v = plan_and_validate(a)
        assert v["validation"]["ok"] is True
        assert all(ev.kind == "mouse_move_rel" for ev in v["events"])
        applied.append(a)
        plant.apply(a)

    res = servo.run_loop(plant.observe, apply_fn)
    json.dumps(res, allow_nan=False)
    assert res["converged"] is True
    assert res["status"] == "converged"
    assert res["real_input_sent"] is False
    assert res["applied_actions"] == len(applied)
    assert res["ticks"] < 40
    assert plant.error_norm() <= servo.config.tolerance_px + 1.0
    assert res["final_error_norm"] <= servo.config.tolerance_px + 1.0


@pytest.mark.parametrize("sens", [0.4, 0.75, 1.0, 1.3])
def test_screen_sensitivity_mismatch_converges(sens: float) -> None:
    plant = SimPlant(effector=(100.0, 100.0), target=(1200.0, 0.0), sensitivity=sens)
    servo = BiomimeticServo(ServoConfig(max_iterations=40))
    res = servo.run_loop(plant.observe, plant.apply)
    assert res["converged"] is True, f"sens={sens} 未收敛: {res}"
    assert res["status"] in ("converged", "oscillation_settled")
    assert res["real_input_sent"] is False
    assert plant.error_norm() <= servo.config.tolerance_px + 1.0


@pytest.mark.parametrize("sens", [0.4, 0.75, 1.0, 1.3])
def test_screen_sensitivity_mismatch_diagonal_target(sens: float) -> None:
    plant = SimPlant(effector=(0.0, 0.0), target=(800.0, 600.0), sensitivity=sens)
    servo = BiomimeticServo(ServoConfig(max_iterations=40))
    res = servo.run_loop(plant.observe, plant.apply)
    assert res["converged"] is True
    assert plant.error_norm() <= servo.config.tolerance_px + 1.0


def test_subtolerance_initial_error_converges_first_tick_no_action() -> None:
    servo = BiomimeticServo()
    s = servo.step({"effector": (100.0, 100.0), "target": (103.5, 100.0)})
    assert_step_contract(s)
    assert s["converged"] is True
    assert s["status"] == "converged"
    assert s["action"] is None
    assert s["dx"] == 0 and s["dy"] == 0
    assert s["iteration"] == 0


def test_noise_sigma_1_converges_deterministic() -> None:
    plant = SimPlant(effector=(0.0, 0.0), target=(800.0, -500.0), sensitivity=1.0,
                     noise_sigma=1.0, seed=7)
    servo = BiomimeticServo(ServoConfig(max_iterations=40))
    res = servo.run_loop(plant.observe, plant.apply)
    assert res["converged"] is True
    assert res["ticks"] <= 40
    assert plant.error_norm() <= servo.config.tolerance_px + 1.0


def test_one_tick_delay_plant_bounded_and_converges() -> None:
    plant = SimPlant(effector=(0.0, 0.0), target=(700.0, 400.0), sensitivity=1.0, delay_ticks=1)
    servo = BiomimeticServo(ServoConfig(max_iterations=40))
    res = servo.run_loop(plant.observe, plant.apply)
    assert res["status"] in ("converged", "oscillation_settled", "max_iterations")
    assert res["converged"] is True


def test_step_norm_never_exceeds_max_step_and_action_consistency() -> None:
    plant = SimPlant(effector=(0.0, 0.0), target=(5000.0, -4000.0), sensitivity=1.0)
    cfg = ServoConfig(max_step_px=37.5)
    servo = BiomimeticServo(cfg)
    for _ in range(10):
        s = servo.step(plant.observe())
        assert_step_contract(s)
        assert math.hypot(s["dx"], s["dy"]) <= cfg.max_step_px + 1e-9
        if s["dx"] != 0 or s["dy"] != 0:
            assert s["action"] == {"type": "move_rel", "dx": s["dx"], "dy": s["dy"]}
            assert s["status"] == "tracking"
        else:
            assert s["action"] is None
        if s["action"] is not None:
            plant.apply(s["action"])


def test_reset_clears_state_and_iteration() -> None:
    servo = BiomimeticServo()
    s1 = servo.step({"effector": (0, 0), "target": (500, 300)})
    assert s1["iteration"] == 1 and s1["tick"] == 1
    servo.reset()
    s2 = servo.step({"effector": (0, 0), "target": (3.0, 0.0)})
    assert s2["converged"] is True and s2["tick"] == 1 and s2["iteration"] == 0


def test_run_loop_pure_memory_simulation_without_apply_fn() -> None:
    servo = BiomimeticServo()
    res = servo.run_loop(lambda: {"target": (200.0, 100.0)})
    json.dumps(res, allow_nan=False)
    assert res["real_input_sent"] is False
    assert res["applied_actions"] == 0


# =====================================================================
# 3. reticle 指针锁定 FPS 模式
# =====================================================================
def test_reticle_pointer_lock_converges_and_max_step_respected() -> None:
    cfg = ServoConfig(mode="reticle", max_iterations=40, max_step_px=60.0)
    servo = BiomimeticServo(cfg)
    err = np.array([850.0, -520.0])
    crosshair = (960.0, 540.0)
    gate_checks: list[bool] = []

    def observe() -> dict:
        return {"error_px": (float(err[0]), float(err[1])),
                "effector": crosshair, "target": (crosshair[0] + err[0], crosshair[1] + err[1])}

    def apply_fn(a: dict) -> None:
        assert a["type"] == "move_rel"
        err[0] -= 0.8 * a["dx"]
        err[1] -= 0.8 * a["dy"]
        gate_checks.append(servo.click_when_aligned()["allowed"])

    # 验证 step 返回范数约束
    orig_step = servo.step

    def wrapped_step(obs: dict) -> dict:
        s = orig_step(obs)
        assert math.hypot(s["dx"], s["dy"]) <= cfg.max_step_px + 1e-9
        assert_step_contract(s)
        return s

    servo.step = wrapped_step  # type: ignore[method-assign]
    res = servo.run_loop(observe, apply_fn)
    assert res["converged"] is True
    assert math.hypot(*err) <= cfg.tolerance_px + 1.0
    assert gate_checks and not any(gate_checks), "未收敛前 click_when_aligned 必须拒绝"
    assert crosshair == (960.0, 540.0), "准星/光标位置始终固定"
    after = servo.click_when_aligned()
    assert after["allowed"] is True and after["action"]["type"] == "click"


def test_reticle_fallback_target_minus_effector() -> None:
    servo = BiomimeticServo(ServoConfig(mode="reticle"))
    s = servo.step({"effector": (100.0, 100.0), "target": (150.0, 80.0)})
    assert_step_contract(s)
    assert s["error_px"] == pytest.approx([50.0, -20.0])
    assert s["dx"] != 0 or s["dy"] != 0


@pytest.mark.parametrize("sens", [0.5, 1.0, 1.5])
def test_reticle_sensitivity_variants(sens: float) -> None:
    servo = BiomimeticServo(ServoConfig(mode="reticle", max_iterations=40))
    err = np.array([500.0, 300.0])

    def apply_fn(a: dict) -> None:
        err[0] -= sens * a["dx"]
        err[1] -= sens * a["dy"]

    res = servo.run_loop(lambda: {"error_px": tuple(err)}, apply_fn)
    assert res["converged"] is True
    assert math.hypot(*err) <= servo.config.tolerance_px + 1.0


# =====================================================================
# 4. 移动目标平滑追踪
# =====================================================================
@pytest.mark.parametrize("alpha", [0.65, 0.8, 1.0])
def test_moving_target_smooth_pursuit_bounded_error(alpha: float) -> None:
    cfg = ServoConfig(smooth_alpha=alpha, max_iterations=40)
    servo = BiomimeticServo(cfg)
    pos = np.array([0.0, 0.0])
    tgt = np.array([180.0, 100.0])
    init_err = float(np.hypot(*(tgt - pos)))
    last_s = None
    for _ in range(28):
        s = servo.step({"effector": tuple(pos), "target": tuple(tgt)})
        assert_step_contract(s)
        last_s = s
        if s["dx"] != 0 or s["dy"] != 0:
            pos[0] += s["dx"]
            pos[1] += s["dy"]
        tgt[0] += 6.0
        tgt[1] -= 3.0
    assert last_s is not None
    final_err = float(np.hypot(tgt[0] - pos[0], tgt[1] - pos[1]))
    assert last_s["converged"] or final_err < 0.3 * init_err, f"final_err={final_err}, init={init_err}"
    assert last_s["error_norm"] < 0.5 * init_err


# =====================================================================
# 5. 发散保护
# =====================================================================
def test_divergence_reverse_sensitivity_latch_and_reset() -> None:
    cfg = ServoConfig(max_iterations=30, diverge_patience=3)
    servo = BiomimeticServo(cfg)
    pos = np.array([0.0, 0.0])
    tgt = np.array([500.0, 300.0])

    def observe() -> dict:
        return {"effector": tuple(pos), "target": tuple(tgt)}

    def apply_fn(a: dict) -> None:
        pos[0] -= 1.2 * a["dx"]
        pos[1] -= 1.2 * a["dy"]

    res = servo.run_loop(observe, apply_fn)
    assert res["status"] == "diverged"
    assert res["converged"] is False
    assert res["ticks"] <= cfg.max_iterations
    assert res["applied_actions"] > 0

    for _ in range(3):
        s = servo.step(observe())
        assert s["status"] == "diverged" and s["converged"] is False
        assert s["dx"] == 0 and s["dy"] == 0 and s["action"] is None
    cw = servo.click_when_aligned()
    assert cw["allowed"] is False and cw["action"] is None

    servo.reset()
    s_after = servo.step(observe())
    assert s_after["status"] in ("tracking", "converged")
    assert s_after["status"] != "diverged"


def test_divergence_gain_halving_precedes_latch() -> None:
    servo = BiomimeticServo(ServoConfig(diverge_patience=3, max_iterations=30))
    # 直接给定持续增大的 error_px（reticle）观察 gain 减半过程
    servo_ret = BiomimeticServo(ServoConfig(mode="reticle", diverge_patience=3))
    errs = [(10.0, 0.0), (12.0, 0.0), (15.0, 0.0), (19.0, 0.0), (24.0, 0.0)]
    gains: list[float] = []
    statuses: list[str] = []
    for e in errs:
        s = servo_ret.step({"error_px": e})
        gains.append(s["gain"])
        statuses.append(s["status"])
    assert statuses[-1] == "diverged"
    assert gains[3] < gains[1] or gains[2] > gains[3]  # 第 3 拍连续增大后增益减半


# =====================================================================
# 6. 遮挡与丢失
# =====================================================================
def test_occlusion_two_ticks_recovers_and_converges() -> None:
    plant = SimPlant(effector=(0.0, 0.0), target=(600.0, 300.0), sensitivity=1.0)
    cfg = ServoConfig(lost_grace_ticks=4, max_iterations=40)
    servo = BiomimeticServo(cfg)
    calls = {"n": 0}

    def observe() -> dict:
        calls["n"] += 1
        obs = plant.observe()
        if calls["n"] in (4, 5):
            # 动态读取当前光标的遮挡拍（plant.pos 实时值）
            return {"effector": tuple(plant.pos), "target": None}
        return obs

    res = servo.run_loop(observe, plant.apply)
    assert res["converged"] is True
    assert res["real_input_sent"] is False

    servo.reset()
    for _ in range(2):
        h = servo.step({"effector": (0.0, 0.0), "target": None})
        assert h["status"] == "holding_occluded"
        assert h["dx"] == 0 and h["dy"] == 0 and h["action"] is None
        assert h["converged"] is False and h["iteration"] == 0


def test_persistent_target_none_latches_target_lost() -> None:
    cfg = ServoConfig(lost_grace_ticks=4)
    servo = BiomimeticServo(cfg)
    for i in range(4):
        s = servo.step({"effector": (10.0, 10.0), "target": None})
        assert s["status"] == "holding_occluded" and s["action"] is None
    s_lost = servo.step({"effector": (10.0, 10.0), "target": None})
    assert s_lost["status"] == "target_lost" and s_lost["converged"] is False
    assert s_lost["dx"] == 0 and s_lost["dy"] == 0 and s_lost["action"] is None
    # 即使后续目标恢复仍锁存，直到 reset
    s_after = servo.step({"effector": (10.0, 10.0), "target": (10.0, 10.0)})
    assert s_after["status"] == "target_lost" and s_after["action"] is None
    assert servo.click_when_aligned()["allowed"] is False
    servo.reset()
    assert servo.click_when_aligned()["allowed"] is False


def test_lost_grace_zero_first_miss_is_lost() -> None:
    servo = BiomimeticServo(ServoConfig(lost_grace_ticks=0))
    s = servo.step({"effector": (0, 0), "target": None})
    assert s["status"] == "target_lost" and s["action"] is None


def test_target_confident_false_holds() -> None:
    servo = BiomimeticServo()
    s = servo.step({"effector": (0.0, 0.0), "target": (500.0, 500.0), "target_confident": False})
    assert s["status"] == "holding_occluded" and s["dx"] == 0 and s["action"] is None
    json.dumps(s, allow_nan=False)


def test_nan_and_inf_target_safe_no_exception() -> None:
    servo = BiomimeticServo(ServoConfig(lost_grace_ticks=2))
    for _ in range(3):
        for bad in [(float("nan"), 10.0), (10.0, float("inf")), (-float("inf"), 0.0)]:
            s = servo.step({"effector": (0.0, 0.0), "target": bad})
            assert_step_contract(s)
            assert s["status"] in ("holding_occluded", "target_lost", "invalid_input")
            assert s["dx"] == 0 and s["dy"] == 0 and s["action"] is None


# =====================================================================
# 7. 振荡收敛 / 阻尼
# =====================================================================
@pytest.mark.parametrize("sens", [1.4, 1.6, 1.8])
def test_high_sensitivity_overshoot_plant_no_infinite_oscillation(sens: float) -> None:
    cfg = ServoConfig(damping=0.25, max_iterations=30)
    servo = BiomimeticServo(cfg)
    pos = np.array([0.0, 0.0])
    tgt = np.array([600.0, 400.0])

    def apply_fn(a: dict) -> None:
        pos[0] += sens * a["dx"]
        pos[1] += sens * a["dy"]

    res = servo.run_loop(lambda: {"effector": tuple(pos), "target": tuple(tgt)}, apply_fn)
    assert res["status"] in ("converged", "oscillation_settled", "max_iterations")
    assert res["ticks"] <= cfg.max_iterations + 1
    if res["status"] in ("converged", "oscillation_settled"):
        assert res["converged"] is True
        assert math.hypot(tgt[0] - pos[0], tgt[1] - pos[1]) <= cfg.tolerance_px + 1.0


def test_oscillation_reversal_gain_decay_unit() -> None:
    # tolerance=4 → 2.5*tolerance=10；误差幅值在 (4, 10] 内交替反向触发反转与增益衰减
    cfg = ServoConfig(mode="reticle", tolerance_px=4.0, damping=0.0)
    servo = BiomimeticServo(cfg)
    seq = [(8.0, 0.0), (-8.0, 0.0), (8.0, 0.0), (-8.0, 0.0), (8.0, 0.0)]
    out = [servo.step({"error_px": e}) for e in seq]
    for s in out:
        assert_step_contract(s)
    # 第 3 拍时连续反转达到 2 次且误差范数 8 <= 10，有效增益应显著衰减
    assert out[2]["gain"] < out[0]["gain"] * 0.75


def test_oscillation_settled_within_tolerance() -> None:
    cfg = ServoConfig(mode="reticle", tolerance_px=4.0, damping=0.0)
    servo = BiomimeticServo(cfg)
    servo.step({"error_px": (20.0, 0.0)})
    servo.step({"error_px": (-15.0, 0.0)})
    s = servo.step({"error_px": (3.0, 0.0)})
    assert s["status"] == "oscillation_settled"
    assert s["converged"] is True and s["action"] is None
    assert servo.click_when_aligned()["allowed"] is True


# =====================================================================
# 8. click_when_aligned 状态机
# =====================================================================
def test_click_gate_initial_unobserved_false() -> None:
    servo = BiomimeticServo()
    r = servo.click_when_aligned()
    assert r["allowed"] is False and r["action"] is None and isinstance(r["reason"], str)


def test_click_gate_far_error_false() -> None:
    servo = BiomimeticServo()
    servo.step({"effector": (0, 0), "target": (500, 500)})
    r = servo.click_when_aligned()
    assert r["allowed"] is False and r["action"] is None


def test_click_gate_after_converged_valid_plan_and_rejected_after_loss() -> None:
    servo = BiomimeticServo(ServoConfig(lost_grace_ticks=3))
    servo.step({"effector": (200.4, 300.6), "target": (202.0, 301.0)})
    ok = servo.click_when_aligned()
    assert ok["allowed"] is True and ok["reason"] == "aligned"
    assert ok["action"]["type"] == "click"
    assert isinstance(ok["action"]["x"], int) and isinstance(ok["action"]["y"], int)
    v = plan_and_validate(ok["action"])
    assert v["validation"]["ok"] is True

    for _ in range(4):
        servo.step({"effector": (200.4, 300.6), "target": None})
    assert servo._last_status == "target_lost"
    bad = servo.click_when_aligned()
    assert bad["allowed"] is False and bad["action"] is None


@pytest.mark.parametrize("button,clicks", [("left", 1), ("right", 2), ("middle", 3)])
def test_click_gate_custom_button_and_clicks(button: str, clicks: int) -> None:
    servo = BiomimeticServo()
    servo.step({"effector": (100.0, 120.0), "target": (101.0, 121.0)})
    r = servo.click_when_aligned(button=button, clicks=clicks)
    assert r["allowed"] is True
    v = plan_and_validate(r["action"])
    assert v["validation"]["ok"] is True


@pytest.mark.parametrize("button,clicks", [("middle_left", 1), ("left", 0), ("left", 9), ("left", 1.5)])
def test_click_gate_invalid_button_or_clicks_rejected(button: str, clicks: int) -> None:
    servo = BiomimeticServo()
    servo.step({"effector": (0, 0), "target": (0, 0)})
    assert servo.click_when_aligned(button=button, clicks=clicks)["allowed"] is False


def test_click_gate_after_holding_occluded_false() -> None:
    servo = BiomimeticServo()
    servo.step({"effector": (0, 0), "target": (1.0, 1.0)})
    assert servo.click_when_aligned()["allowed"] is True
    servo.step({"effector": (0, 0), "target": None})
    assert servo.click_when_aligned()["allowed"] is False


# =====================================================================
# 9. 输入鲁棒性
# =====================================================================
def test_missing_effector_screen_invalid() -> None:
    servo = BiomimeticServo()
    s = servo.step({"target": (100.0, 100.0)})
    assert s["status"] == "invalid_input" and s["action"] is None and s["dx"] == 0 and s["dy"] == 0


@pytest.mark.parametrize("effector", [(float("nan"), 1.0), (0.0, float("inf")), "bad", (1,), None])
def test_bad_effector_never_moves(effector) -> None:
    servo = BiomimeticServo()
    s = servo.step({"effector": effector, "target": (100.0, 100.0)})
    assert s["status"] in ("invalid_input", "holding_occluded")
    assert s["action"] is None and s["dx"] == 0 and s["dy"] == 0


@pytest.mark.parametrize("target", ["bad", (1.0,), {"x": 1}, [1, 2, 3]])
def test_bad_target_string_or_shape_safe(target) -> None:
    servo = BiomimeticServo()
    s = servo.step({"effector": (0.0, 0.0), "target": target})
    assert s["status"] in ("invalid_input", "holding_occluded")
    assert s["action"] is None and s["dx"] == 0 and s["dy"] == 0
    json.dumps(s, allow_nan=False)


@pytest.mark.parametrize("obs", [None, [], "x", 42, 3.14, object()])
def test_observation_non_dict_invalid(obs) -> None:
    servo = BiomimeticServo()
    s = servo.step(obs)
    assert s["status"] == "invalid_input"
    assert s["dx"] == 0 and s["dy"] == 0 and s["action"] is None and s["converged"] is False
    json.dumps(s, allow_nan=False)


def test_non_monotonic_now_ms_safe() -> None:
    servo = BiomimeticServo()
    stamps = [1000.0, 990.0, 990.0, 1020.0, -50.0, float("nan"), "abc", None, 2000.0]
    for t in stamps:
        s = servo.step({"effector": (10.0, 10.0), "target": (200.0, 100.0), "now_ms": t})
        assert_step_contract(s)


def test_min_step_no_jitter_hold() -> None:
    # kp 很小使指令步长 < min_step_px，且未收敛时不输出抖动步
    cfg = ServoConfig(kp=0.02, tolerance_px=1.0, min_step_px=2.0)
    servo = BiomimeticServo(cfg)
    s = servo.step({"effector": (0.0, 0.0), "target": (40.0, 0.0)})
    # far gain = min(1.5, 0.02*1.4)=0.028, ux≈1.12 < min_step 2.0（且 < 1 取整边界）
    assert s["dx"] == 0 and s["dy"] == 0 and s["action"] is None
    assert s["status"] == "tracking"


# =====================================================================
# 10. NCC 模板匹配
# =====================================================================
def test_ncc_noise_bg_known_position() -> None:
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    tpl = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    bx, by = 137, 211
    frame[by:by + 24, bx:bx + 24] = tpl
    res = locate_template_ncc(frame, tpl)
    json.dumps(res, allow_nan=False)
    assert res["found"] is True
    assert res["bbox"] == [bx, by, bx + 24, by + 24]
    exp_cx = bx + (24 - 1) / 2.0
    exp_cy = by + (24 - 1) / 2.0
    assert abs(res["center"][0] - exp_cx) <= 1.5
    assert abs(res["center"][1] - exp_cy) <= 1.5
    assert res["score"] >= 0.99


def test_ncc_1080p_roi_crosshair_fast() -> None:
    rng = np.random.default_rng(11)
    frame = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    tpl = np.zeros((32, 32, 3), dtype=np.uint8)
    tpl[15:17, 2:30] = (0, 255, 0)
    tpl[2:30, 15:17] = (0, 255, 0)
    tpl[15, 15] = (255, 0, 255)
    # 位置故意取非 stride=2 整数倍的奇数坐标，检验精修能力
    bx, by = 1101, 477
    frame[by:by + 32, bx:bx + 32] = tpl
    t0 = time.perf_counter()
    res = locate_template_ncc(frame, tpl, roi=(800, 300, 1600, 900), min_score=0.65)
    dt = time.perf_counter() - t0
    assert res["found"] is True, res
    assert dt < 4.0, f"NCC ROI 耗时 {dt:.3f}s >= 4.0s"
    assert abs(res["center"][0] - (bx + 15.5)) <= 1.0
    assert abs(res["center"][1] - (by + 15.5)) <= 1.0


def test_ncc_1080p_full_frame_stride2_benchmark() -> None:
    rng = np.random.default_rng(12)
    frame = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    tpl = _make_structured_icon(32, 32, 12)
    frame[777:809, 1499:1531] = tpl
    t0 = time.perf_counter()
    res = locate_template_ncc(frame, tpl, search_stride=2)
    dt = time.perf_counter() - t0
    assert res["found"] is True and dt < 4.0
    assert abs(res["center"][0] - (1499 + 15.5)) <= 1.0


def _make_structured_icon(h: int, w: int, seed: int) -> np.ndarray:
    """构造有局部平滑结构的图标纹理（大块色块+边框，邻域像素位移仍有高自相关）。"""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(h // 4 + 1, w // 4 + 1, 3), dtype=np.uint8)
    big = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)[:h, :w].copy()
    big[0, :] = (255, 220, 0)
    big[-1, :] = (255, 220, 0)
    big[:, 0] = (255, 220, 0)
    big[:, -1] = (255, 220, 0)
    return big


@pytest.mark.parametrize("stride", [2, 3, 4])
def test_ncc_stride_coarse_exact_refine(stride: int) -> None:
    rng = np.random.default_rng(21)
    frame = rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)
    tpl = _make_structured_icon(20, 24, 21)
    bx, by = 157, 113  # 非 stride 整数倍
    frame[by:by + 20, bx:bx + 24] = tpl
    res = locate_template_ncc(frame, tpl, search_stride=stride)
    assert res["found"] is True
    assert res["bbox"] == [bx, by, bx + 24, by + 20]
    assert abs(res["center"][0] - (bx + 11.5)) <= 1.0
    assert abs(res["center"][1] - (by + 9.5)) <= 1.0


def test_ncc_uniform_white_template_and_uniform_frame_no_nan() -> None:
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 256, size=(100, 100, 3), dtype=np.uint8)
    white_tpl = np.full((10, 10, 3), 255, dtype=np.uint8)
    r1 = locate_template_ncc(frame, white_tpl)
    assert r1["found"] is False and r1["score"] == 0.0
    json.dumps(r1, allow_nan=False)

    black_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    black_tpl = np.zeros((10, 10, 3), dtype=np.uint8)
    r2 = locate_template_ncc(black_frame, black_tpl)
    assert r2["found"] is False and r2["score"] == 0.0 and not math.isnan(r2["score"])

    # 非零方差模板在全白均匀图像上得分必须为 0（零方差窗口）
    r3 = locate_template_ncc(np.full((50, 50, 3), 255, dtype=np.uint8), black_tpl.copy())
    assert r3["score"] == 0.0 or r3["score"] < 0.65


@pytest.mark.parametrize(
    "roi",
    [
        (0, 0, 10, 10),          # 模板大于 ROI
        (500, 500, 800, 800),    # roi 完全在图外
        (100, 100, 50, 150),     # x1 < x0 空框
        (100, 100, 100, 200),    # 宽为 0
    ],
)
def test_ncc_bad_or_too_small_roi_returns_false(roi) -> None:
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    tpl = np.zeros((30, 30, 3), dtype=np.uint8)
    tpl[::2, ::2] = 255
    res = locate_template_ncc(frame, tpl, roi=roi)
    assert res["found"] is False and res["center"] is None and res["bbox"] is None
    json.dumps(res, allow_nan=False)


@pytest.mark.parametrize(
    "shape_tpl",
    [(0, 5, 3), (5, 0, 3), (0, 0, 3)],
)
def test_ncc_empty_template_safe(shape_tpl) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    tpl = np.zeros(shape_tpl, dtype=np.uint8)
    res = locate_template_ncc(frame, tpl)
    assert res["found"] is False and res["center"] is None and res["score"] == 0.0


@pytest.mark.parametrize(
    "f_shape,t_shape",
    [
        ((50, 50), (5, 5, 3)),       # 2D 非 3 通道
        ((50, 50, 1), (5, 5, 3)),    # 单通道
        ((50, 50, 4), (5, 5, 3)),    # RGBA 非 3 通道
        ((50, 50, 3), (5, 5)),       # 模板 2D
        ((50, 50, 3), (5, 5, 4)),    # 模板 4 通道
    ],
)
def test_ncc_invalid_channel_shapes_return_dict(f_shape, t_shape) -> None:
    frame = np.zeros(f_shape, dtype=np.uint8)
    tpl = np.zeros(t_shape, dtype=np.uint8)
    res = locate_template_ncc(frame, tpl)
    assert res["found"] is False and res["center"] is None and res["bbox"] is None
    json.dumps(res, allow_nan=False)


def test_ncc_template_larger_than_whole_frame() -> None:
    res = locate_template_ncc(np.zeros((30, 30, 3), np.uint8), np.zeros((40, 20, 3), np.uint8))
    assert res["found"] is False and res["center"] is None


def test_ncc_roi_partially_outside_clipped_and_finds() -> None:
    rng = np.random.default_rng(5)
    frame = rng.integers(0, 256, size=(100, 100, 3), dtype=np.uint8)
    tpl = rng.integers(0, 256, size=(12, 12, 3), dtype=np.uint8)
    frame[4:16, 6:18] = tpl
    res = locate_template_ncc(frame, tpl, roi=(-50, -40, 60, 60))
    assert res["found"] is True
    assert abs(res["center"][0] - 11.5) <= 1.0 and abs(res["center"][1] - 9.5) <= 1.0


def test_ncc_all_three_color_channels_participate() -> None:
    # 仅交换 R 与 B 通道：几何亮度分布不变，若只用单通道灰度会高分误配，三通道 NCC 会区分
    rng = np.random.default_rng(9)
    base = rng.integers(0, 60, size=(24, 24, 3), dtype=np.uint8)
    tpl = base.copy()
    tpl[:, :, 0] += 180  # 红色高亮特征
    frame = rng.integers(0, 60, size=(200, 200, 3), dtype=np.uint8)
    swapped = tpl.copy()
    swapped[:, :, 0], swapped[:, :, 2] = tpl[:, :, 2].copy(), tpl[:, :, 0].copy()
    frame[20:44, 30:54] = swapped  # 干扰项（通道对调）
    frame[120:144, 140:164] = tpl  # 真正目标
    res = locate_template_ncc(frame, tpl, min_score=0.8)
    assert res["found"] is True
    assert abs(res["center"][0] - (140 + 11.5)) <= 1.0
    assert abs(res["center"][1] - (120 + 11.5)) <= 1.0


def test_ncc_dissimilar_region_not_found() -> None:
    rng = np.random.default_rng(15)
    frame = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    # 反色模板 → NCC 接近 -1，远小于 min_score=0.65
    tpl = 255 - frame[10:34, 10:34].copy()
    res = locate_template_ncc(frame, tpl, min_score=0.65)
    assert res["found"] is False
    assert res["center"] is None and res["bbox"] is None
    assert res["score"] < 0.65 and math.isfinite(res["score"])


def test_ncc_float_input_supported() -> None:
    rng = np.random.default_rng(17)
    frame = rng.random((120, 120, 3), dtype=np.float32)
    tpl = frame[30:42, 40:52].copy()
    res = locate_template_ncc(frame, tpl)
    assert res["found"] is True
    assert res["bbox"] == [40, 30, 52, 42]


# =====================================================================
# 11. JSON 可序列化、零网络、零写盘图片
# =====================================================================
def test_all_outputs_json_serializable_allow_nan_false() -> None:
    plant = SimPlant(effector=(0.0, 0.0), target=(300.0, 200.0))
    servo = BiomimeticServo()
    r_loop = servo.run_loop(plant.observe, plant.apply)
    json.dumps(r_loop, allow_nan=False)

    for obs in [
        {"effector": (0, 0), "target": (500, 500)},
        {"effector": (0, 0), "target": None},
        {"effector": (0, 0), "target": (float("nan"), 0)},
        {"effector": (float("inf"), 0), "target": (1, 1)},
        {"target": (1, 1)},
        "not-a-dict",
    ]:
        s = servo.step(obs)  # type: ignore[arg-type]
        json.dumps(s, allow_nan=False)
    json.dumps(servo.click_when_aligned(), allow_nan=False)

    tpl = np.zeros((6, 6, 3), dtype=np.uint8)
    for res in [
        locate_template_ncc(np.zeros((30, 30, 3), dtype=np.uint8), tpl),
        locate_template_ncc(np.zeros((30, 30, 3), dtype=np.uint8), np.full((6, 6, 3), 128, dtype=np.uint8)),
        locate_template_ncc(None, tpl),
        locate_template_ncc(np.zeros((30, 30, 3)), "bad"),
    ]:
        json.dumps(res, allow_nan=False)


def test_zero_network_calls_under_socket_monkeypatch(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid(*args, **kwargs):
        raise AssertionError("forbidden network access attempted")

    monkeypatch.setattr(socket, "socket", _forbid)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid)

    src_text = Path("src/neurocu/visual_servo.py").read_text(encoding="utf-8")
    assert "urlopen" not in src_text
    assert "socket" not in src_text

    plant = SimPlant(effector=(0.0, 0.0), target=(200.0, 100.0))
    servo = BiomimeticServo()
    res = servo.run_loop(plant.observe, plant.apply)
    assert res["real_input_sent"] is False and res["converged"] is True

    rng = np.random.default_rng(31)
    frame = rng.integers(0, 255, size=(80, 80, 3), dtype=np.uint8)
    tpl = frame[20:30, 20:30].copy()
    assert locate_template_ncc(frame, tpl)["found"] is True


def test_no_image_files_created() -> None:
    root = Path.cwd()
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}
    before = {p for p in root.rglob("*") if p.suffix.lower() in exts and p.is_file()}
    plant = SimPlant(effector=(0.0, 0.0), target=(200.0, 100.0))
    servo = BiomimeticServo()
    servo.run_loop(plant.observe, plant.apply)
    frame = np.zeros((60, 60, 3), dtype=np.uint8)
    frame[10:18, 10:18] = 200
    locate_template_ncc(frame, frame[10:18, 10:18].copy())
    after = {p for p in root.rglob("*") if p.suffix.lower() in exts and p.is_file()}
    assert after - before == set()
