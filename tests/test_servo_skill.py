"""``neurocu.servo_skill`` 纯内存闭环与硬闸测试。

全部场景在合成 numpy 帧与内存闭包 ``GameWorld`` 上运行：零真实抓屏、零 OS 键鼠、
零网络、零仓库文件写入。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import neurocu.servo_skill as servo_skill_mod
from neurocu.servo_skill import AimAndClickSkill, AimSkillConfig, AimSkillState
from neurocu.universal_input_plan import plan_and_validate
from neurocu.visual_servo import ServoConfig

RETICLE = (210.0, 160.0)


def _smooth_texture(h: int, w: int, rng: np.random.Generator, cell: int) -> np.ndarray:
    sh, sw = h // cell + 2, w // cell + 2
    coarse = np.repeat(np.repeat(rng.integers(0, 256, (sh, sw, 3)), cell, axis=0), cell, axis=1)
    return coarse[:h, :w]


class GameWorld:
    """内存合成游戏世界：多尺度空间平滑背景、贴图目标、准星与相机内容偏移。"""

    def __init__(
        self,
        h: int = 320,
        w: int = 420,
        target_xy: tuple[float, float] = (300.0, 100.0),
        reticle: tuple[float, float] = RETICLE,
        template: np.ndarray | None = None,
        sens: float = 1.0,
        seed: int = 1234,
        fixed_reticle: bool = True,
    ) -> None:
        self.h = int(h)
        self.w = int(w)
        rng = np.random.default_rng(seed)
        c4 = _smooth_texture(self.h, self.w, rng, 4).astype(np.float64)
        c2 = _smooth_texture(self.h, self.w, rng, 2).astype(np.float64)
        self.bg = np.clip(0.5 * c4 + 0.5 * c2, 0, 255).astype(np.uint8)
        if template is not None:
            self.template = np.asarray(template, dtype=np.uint8).copy()
        else:
            t_coarse = rng.integers(0, 256, (5, 5, 3))
            self.template = np.repeat(np.repeat(t_coarse, 5, axis=0), 5, axis=1)[:21, :21].astype(np.uint8)
        self.th, self.tw = self.template.shape[:2]
        self.target_world = [float(target_xy[0]), float(target_xy[1])]
        self.reticle = [float(reticle[0]), float(reticle[1])]
        self.content_offset = [0.0, 0.0]
        self.sens = float(sens)
        self.occluded = False
        self.fixed_reticle = fixed_reticle
        self.applied: list[dict] = []
        self.clicks: list[dict] = []

    def screen_target(self) -> tuple[float, float]:
        return (
            float(self.target_world[0] + self.content_offset[0]),
            float(self.target_world[1] + self.content_offset[1]),
        )

    def get_frame(self) -> np.ndarray:
        sx, sy = int(round(self.content_offset[0])), int(round(self.content_offset[1]))
        frame = np.roll(self.bg, (sy, sx), axis=(0, 1))
        tx, ty = self.screen_target()
        x0 = int(round(tx)) - (self.tw - 1) // 2
        y0 = int(round(ty)) - (self.th - 1) // 2
        if not self.occluded:
            iy = (np.arange(self.th) + y0) % self.h
            ix = (np.arange(self.tw) + x0) % self.w
            frame[np.ix_(iy, ix)] = self.template
        else:
            pad = 4
            cw, ch = self.tw + 2 * pad, self.th + 2 * pad
            cx0 = int(round(tx)) - cw // 2
            cy0 = int(round(ty)) - ch // 2
            iy = (np.arange(ch) + cy0) % self.h
            ix = (np.arange(cw) + cx0) % self.w
            frame[np.ix_(iy, ix)] = np.array([137, 137, 137], dtype=np.uint8)
        return frame

    def apply_fn(self, action: dict) -> None:
        self.applied.append(dict(action))
        plan_check = plan_and_validate(action)
        assert plan_check["validation"]["ok"] is True
        atype = action.get("type")
        if atype == "move_rel":
            dx, dy = float(action["dx"]), float(action["dy"])
            if self.fixed_reticle:
                self.content_offset[0] -= dx * self.sens
                self.content_offset[1] -= dy * self.sens
            else:
                self.reticle[0] += dx * self.sens
                self.reticle[1] += dy * self.sens
        elif atype == "click":
            self.clicks.append(dict(action))


def make_skill(world: GameWorld, cfg: AimSkillConfig | None = None, scfg: ServoConfig | None = None) -> AimAndClickSkill:
    return AimAndClickSkill(world.template, config=cfg, servo_config=scfg)


def assert_json_clean(d: dict) -> None:
    s = json.dumps(d, allow_nan=False)
    assert isinstance(s, str)


# ---------------------------------------------------------------------------
# 1. 配置与构造校验
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"tolerance_px": 0.0},
        {"tolerance_px": -1.0},
        {"tolerance_px": float("nan")},
        {"max_iterations": 0},
        {"max_iterations": -3},
        {"max_iterations": 2.5},
        {"max_iterations": True},
        {"max_step_px": 0.0},
        {"max_step_px": -5.0},
        {"cooldown_ms": -0.1},
        {"cooldown_ms": float("inf")},
        {"min_ncc_score": -0.01},
        {"min_ncc_score": 1.01},
        {"min_self_motion_conf": -0.2},
        {"min_self_motion_conf": 1.5},
        {"max_ego_shift_px": 0.0},
        {"max_ego_shift_px": -12.0},
        {"lost_grace_ticks": -1},
        {"lost_grace_ticks": 1.5},
        {"search_stride": 0},
        {"search_stride": 0.5},
        {"max_clock_skew_ms": -1.0},
        {"tolerance_px": float("inf")},
        {"cooldown_ms": float("nan")},
    ],
)
def test_config_invalid_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        AimSkillConfig(**kwargs)


@pytest.mark.parametrize(
    "tpl",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((0, 10, 3), dtype=np.uint8),
        np.zeros((10, 0, 3), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((10, 10, 1), dtype=np.uint8),
        np.full((8, 8, 3), np.nan, dtype=np.float64),
        np.full((8, 8, 3), np.inf, dtype=np.float64),
        np.array([[["a", "b", "c"]]], dtype=object),
        [[1, 2, 3], [4, 5, 6]],
    ],
)
def test_template_invalid_raises_value_error(tpl):
    with pytest.raises(ValueError):
        AimAndClickSkill(tpl)


def test_config_defaults_and_frozen():
    cfg = AimSkillConfig()
    assert cfg.tolerance_px == 5.0 and cfg.cooldown_ms == 300.0
    with pytest.raises(FrozenInstanceError):
        cfg.tolerance_px = 9.0  # type: ignore[misc]


def test_template_copied_readonly():
    w = GameWorld()
    skill = make_skill(w)
    w.template[:] = 0
    assert int(skill.template_rgb.max()) > 0
    assert skill.template_rgb.flags.writeable is False


def test_invalid_config_type_rejected():
    w = GameWorld()
    with pytest.raises(ValueError):
        AimAndClickSkill(w.template, config={"tolerance_px": 5.0})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AimAndClickSkill(w.template, servo_config={"mode": "reticle"})  # type: ignore[arg-type]


def test_servo_config_priority_rule():
    w = GameWorld()
    scfg = ServoConfig(mode="screen", kp=0.7, tolerance_px=1.0, max_step_px=12.0, max_iterations=3, lost_grace_ticks=1)
    acfg = AimSkillConfig(tolerance_px=6.5, max_step_px=55.0, max_iterations=17, lost_grace_ticks=7)
    skill = make_skill(w, acfg, scfg)
    assert skill.servo_config.mode == "screen"
    assert skill.servo_config.kp == 0.7
    assert skill.servo_config.tolerance_px == 6.5
    assert skill.servo_config.max_step_px == 55.0
    assert skill.servo_config.max_iterations == 17
    assert skill.servo_config.lost_grace_ticks == 7


def test_public_all_and_state_snapshot():
    assert {"AimSkillConfig", "AimSkillState", "AimAndClickSkill"} <= set(servo_skill_mod.__all__)
    w = GameWorld()
    skill = make_skill(w)
    snap = skill.state
    assert isinstance(snap, AimSkillState)
    assert_json_clean(json.loads(json.dumps(snap.__dict__)))


# ---------------------------------------------------------------------------
# 2. 静态目标闭环对准并点击
# ---------------------------------------------------------------------------
def test_static_closed_loop_single_click():
    w = GameWorld(target_xy=(390.0, 75.0))  # 距准星 (210,160) 约 202px
    skill = make_skill(w)
    res = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=1, max_ticks=80)
    assert res["completed"] is True
    assert res["clicks_executed"] == 1
    assert res["real_input_sent"] is False
    assert len(w.clicks) == 1
    moves = [a for a in w.applied if a["type"] == "move_rel"]
    assert len(moves) >= 1
    for a in moves:
        assert a["type"] == "move_rel"
        assert plan_and_validate(a)["validation"]["ok"] is True
    assert plan_and_validate(w.clicks[0])["validation"]["ok"] is True
    tx, ty = w.screen_target()
    assert math.hypot(tx - w.reticle[0], ty - w.reticle[1]) <= skill.config.tolerance_px
    assert_json_clean(res)


def test_static_closed_loop_offset_y_and_negative_x():
    w = GameWorld(target_xy=(45.0, 285.0))
    skill = make_skill(w)
    res = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=1)
    assert res["completed"] is True and res["clicks_executed"] == 1
    assert len(w.clicks) == 1


def test_already_aligned_clicks_immediately_without_move():
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w)
    out = skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    assert out["converged"] is True
    assert out["status"] == "ready_to_click"
    assert out["click_action"] is not None and out["move_action"] is None
    assert_json_clean(out)


def test_run_without_apply_fn_pure_observation():
    w = GameWorld(target_xy=(220.0, 160.0))
    skill = make_skill(w)
    res = skill.run(w.get_frame, lambda: tuple(w.reticle), apply_fn=None, max_clicks=1, max_ticks=30)
    # 无 apply_fn 时物理世界不移动；偏离在容差外则安全超拍结束且零真实输入
    assert res["real_input_sent"] is False
    assert len(w.clicks) == 0
    assert_json_clean(res)


def test_screen_mode_closed_loop():
    w = GameWorld(target_xy=(310.0, 230.0), fixed_reticle=False)
    scfg = ServoConfig(mode="screen")
    skill = make_skill(w, scfg=scfg)
    res = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=1, max_ticks=80)
    assert res["completed"] is True and res["clicks_executed"] == 1
    tx, ty = w.screen_target()
    assert math.hypot(tx - w.reticle[0], ty - w.reticle[1]) <= skill.config.tolerance_px


@pytest.mark.parametrize(
    "kw",
    [
        {"max_clicks": 0},
        {"max_clicks": -1},
        {"max_clicks": 1.5},
        {"max_ticks": 0},
        {"max_ticks": -2},
        {"max_ticks": 2.5},
    ],
)
def test_run_invalid_budgets_raise(kw):
    w = GameWorld()
    skill = make_skill(w)
    with pytest.raises(ValueError):
        skill.run(w.get_frame, lambda: tuple(w.reticle), **kw)


def test_run_sleep_fn_called_when_supplied():
    w = GameWorld(target_xy=(275.0, 80.0))
    skill = make_skill(w)
    slept: list[float] = []
    res = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=1, sleep_fn=slept.append)
    assert res["completed"] is True
    assert len(slept) == res["ticks"] - 1


# ---------------------------------------------------------------------------
# 3. 自运动伴随放电补偿
# ---------------------------------------------------------------------------
def test_ego_shift_direct_tick_and_prior_prediction():
    w = GameWorld(target_xy=(230.0, 140.0))
    skill = make_skill(w)
    f0 = w.get_frame()
    out1 = skill.tick(f0, RETICLE, now_ms=0.0)
    assert out1["target_center"] is not None
    prev_c = out1["target_center"]
    assert skill._ego_comp_used == 0  # 首拍无上一帧

    f1 = np.roll(f0, (10, 20), axis=(0, 1))  # 内容移动 (dx=20, dy=10)
    out2 = skill.tick(f1, RETICLE, now_ms=20.0)
    assert abs(out2["ego_shift"][0] - 20.0) <= 2.0
    assert abs(out2["ego_shift"][1] - 10.0) <= 2.0
    assert skill._ego_comp_used >= 1
    # 首拍速度为 0，因此 prior = 上一拍中心 + 自运动位移
    assert skill._last_prior_center is not None
    assert abs(skill._last_prior_center[0] - (prev_c[0] + 20.0)) <= 2.0
    assert abs(skill._last_prior_center[1] - (prev_c[1] + 10.0)) <= 2.0
    assert_json_clean(out2)


def test_ego_shift_odd_shift_compensated():
    w = GameWorld(target_xy=(225.0, 151.0))
    skill = make_skill(w)
    f0 = w.get_frame()
    skill.tick(f0, RETICLE, now_ms=0.0)
    f1 = np.roll(f0, (15, 25), axis=(0, 1))
    out = skill.tick(f1, RETICLE, now_ms=20.0)
    assert abs(out["ego_shift"][0] - 25.0) <= 2.0
    assert abs(out["ego_shift"][1] - 15.0) <= 2.0


def test_ego_shift_static_frames_zero():
    w = GameWorld(target_xy=(230.0, 130.0))
    skill = make_skill(w)
    f0 = w.get_frame()
    skill.tick(f0, RETICLE, now_ms=0.0)
    out = skill.tick(f0, RETICLE, now_ms=20.0)
    assert out["ego_shift"] == [0.0, 0.0]


def test_ego_shift_rejects_excessive_magnitude(monkeypatch):
    w = GameWorld()
    skill = make_skill(w, AimSkillConfig(max_ego_shift_px=30.0))
    skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    monkeypatch.setattr(
        servo_skill_mod,
        "estimate_global_shift",
        lambda *a, **k: {"best_dx": 40, "best_dy": 30, "self_motion_score": 0.99},
    )
    f1 = np.roll(w.get_frame(), (5, 5), axis=(0, 1))
    out = skill.tick(f1, RETICLE, now_ms=20.0)
    assert out["ego_shift"] == [0.0, 0.0]
    assert skill._ego_comp_used == 0


def test_ego_shift_rejects_low_confidence(monkeypatch):
    w = GameWorld()
    skill = make_skill(w)
    skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    monkeypatch.setattr(
        servo_skill_mod,
        "estimate_global_shift",
        lambda *a, **k: {"best_dx": 10, "best_dy": 5, "self_motion_score": 0.2},
    )
    f1 = np.roll(w.get_frame(), (3, 4), axis=(0, 1))
    out = skill.tick(f1, RETICLE, now_ms=20.0)
    assert out["ego_shift"] == [0.0, 0.0]


def test_ego_shift_shape_mismatch_skipped():
    w = GameWorld()
    skill = make_skill(w)
    skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    bigger = np.zeros((340, 460, 3), dtype=np.uint8)
    out = skill.tick(bigger, RETICLE, now_ms=20.0)
    assert out["ego_shift"] == [0.0, 0.0]
    assert_json_clean(out)


def test_closed_loop_with_external_camera_shakes():
    w = GameWorld(target_xy=(335.0, 95.0))
    skill = make_skill(w)
    base_get = w.get_frame
    state = {"i": 0}

    def get_frame_shaky() -> np.ndarray:
        # 瞄准中途多次外部击退/震动：整体平移画面内容 (25, 15)
        if state["i"] in (4, 7, 10):
            w.content_offset[0] += 25.0
            w.content_offset[1] += 15.0
        elif state["i"] in (5, 8):
            w.content_offset[0] -= 12.0
            w.content_offset[1] -= 8.0
        state["i"] += 1
        return base_get()

    res = skill.run(get_frame_shaky, lambda: tuple(w.reticle), w.apply_fn, max_clicks=1, max_ticks=120)
    assert res["completed"] is True and res["clicks_executed"] == 1
    assert skill._ego_comp_used > 0


# ---------------------------------------------------------------------------
# 4. 移动目标追踪点击
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("vel", [(3.0, -2.0), (-3.0, 2.0)])
def test_moving_target_tracking_click(vel):
    vx, vy = vel
    w = GameWorld(target_xy=(265.0, 185.0))
    # 对移动目标提高比例增益 kp，避免低增益下整数步长量化极限环停留在容差外
    skill = make_skill(w, AimSkillConfig(), ServoConfig(mode="reticle", kp=0.7))

    def get_frame() -> np.ndarray:
        w.target_world[0] += vx
        w.target_world[1] += vy
        return w.get_frame()

    res = skill.run(get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=1, max_ticks=120)
    assert res["completed"] is True
    assert res["clicks_executed"] == 1


# ---------------------------------------------------------------------------
# 5. 遮挡绝不点击（核心安全）
# ---------------------------------------------------------------------------
def test_occluded_never_clicks_within_grace():
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w, AimSkillConfig(lost_grace_ticks=4, cooldown_ms=0.0))
    for _ in range(3):
        out = skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    assert out["converged"] is True
    w.occluded = True
    for i in range(4):
        out = skill.tick(w.get_frame(), RETICLE, now_ms=(i + 1) * 20.0)
        assert out["status"] == "holding_occluded"
        assert out["click_action"] is None
        assert out["move_action"] is None
        assert out["converged"] is False
        assert out["target_center"] is None
        assert_json_clean(out)
    assert w.clicks == []


def test_occlusion_beyond_grace_run_aborts_target_lost():
    # 先对准点击一次，随后在 run 全程遮挡：宽限内 holding，超宽限 target_lost 提前终止
    w2 = GameWorld(target_xy=RETICLE)
    skill2 = make_skill(w2, AimSkillConfig(lost_grace_ticks=3, cooldown_ms=0.0))
    skill2.tick(w2.get_frame(), RETICLE, now_ms=0.0)
    skill2.notify_click_executed(now_ms=0.0)
    w2.occluded = True
    res2 = skill2.run(w2.get_frame, lambda: tuple(w2.reticle), w2.apply_fn, max_clicks=3, max_ticks=50)
    assert res2["completed"] is False and "target_lost" in res2["aborted_reason"]
    assert res2["ticks"] <= 6  # lost_grace_ticks=3，第 4 次丢失即锁存退出，远小于 max_ticks
    assert res2["clicks_executed"] == 0
    assert len(w2.clicks) == 0


def test_occlusion_trap_forced_servo_allowed_still_no_click(monkeypatch):
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w, AimSkillConfig(lost_grace_ticks=5, cooldown_ms=0.0))
    for _ in range(3):
        skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    w.occluded = True
    # 陷阱：伺服内部仍是上一拍收敛状态，且强制 click_when_aligned 返回允许
    skill.servo._last_status = "converged"
    skill.servo._last_converged = True
    skill.servo._last_error_norm = 0.5
    monkeypatch.setattr(
        skill.servo,
        "click_when_aligned",
        lambda button="left", clicks=1: {
            "allowed": True,
            "reason": "forced",
            "action": {"type": "click", "x": 0, "y": 0, "button": "left", "clicks": 1},
        },
    )
    for i in range(5):
        out = skill.tick(w.get_frame(), RETICLE, now_ms=100.0 + i * 20.0)
        assert out["click_action"] is None
        assert out["move_action"] is None
        assert out["status"] == "holding_occluded"


@pytest.mark.parametrize("grace", [0, 1, 2, 5])
def test_lost_grace_boundary_exact(grace):
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w, AimSkillConfig(lost_grace_ticks=grace))
    skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    w.occluded = True
    for i in range(grace):
        out = skill.tick(w.get_frame(), RETICLE, now_ms=i * 20.0)
        assert out["status"] == "holding_occluded"
    out_after = skill.tick(w.get_frame(), RETICLE, now_ms=(grace + 1) * 20.0)
    assert out_after["status"] == "target_lost"
    assert out_after["click_action"] is None
    # 锁存后即使目标恢复也保持 target_lost 直至 reset
    w.occluded = False
    out_rec = skill.tick(w.get_frame(), RETICLE, now_ms=500.0)
    assert out_rec["status"] == "target_lost" and out_rec["click_action"] is None


def test_partial_occlusion_low_ncc_score_treated_invisible():
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w, AimSkillConfig(min_ncc_score=0.95, lost_grace_ticks=3))
    skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    # 用错位的背景块覆盖目标大半区域破坏相关性使分数低于 0.95
    f = w.get_frame()
    tx, ty = w.screen_target()
    x0, y0 = int(round(tx)) - 10, int(round(ty)) - 10
    f[y0:y0 + 16, x0:x0 + 21] = w.bg[y0 - 17 : y0 - 1, x0 + 9 : x0 + 30]
    out = skill.tick(f, RETICLE, now_ms=20.0)
    assert out["click_action"] is None
    assert out["status"] in ("holding_occluded", "target_lost")


# ---------------------------------------------------------------------------
# 6. 冷却间隔硬约束（无真实 sleep）
# ---------------------------------------------------------------------------
def test_cooldown_hard_constraint_three_clicks():
    w = GameWorld(target_xy=RETICLE)
    cfg = AimSkillConfig(cooldown_ms=200.0)
    skill = make_skill(w, cfg)
    outs: list[dict] = []
    orig_tick = skill.tick

    def rec_tick(frame, reticle, now_ms=None):
        o = orig_tick(frame, reticle, now_ms)
        outs.append(o)
        return o

    skill.tick = rec_tick  # type: ignore[method-assign]
    res = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=3, max_ticks=200)
    assert res["completed"] is True and res["clicks_executed"] == 3
    assert len(w.clicks) == 3
    times = [ev["logical_now_ms"] for ev in res["click_events"]]
    for a, b in zip(times, times[1:]):
        assert b - a >= 200.0 - 1e-9
    cd_outs = [o for o in outs if o["status"] == "cooldown_wait"]
    # 虚拟时钟每拍 +20ms，200ms 冷却窗口之间恰好 9 拍 cooldown_wait
    assert len(cd_outs) == 18
    for o in cd_outs:
        assert o["move_action"] is None and o["click_action"] is None
        assert o["cooldown_active"] is True


def test_cooldown_zero_allows_back_to_back():
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w, AimSkillConfig(cooldown_ms=0.0))
    res = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=2, max_ticks=20)
    assert res["completed"] is True and res["clicks_executed"] == 2


def test_tick_alone_does_not_advance_last_click_time():
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w, AimSkillConfig(cooldown_ms=100.0))
    skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    o1 = skill.tick(w.get_frame(), RETICLE, now_ms=10.0)
    assert o1["status"] == "ready_to_click" and o1["click_action"] is not None
    o2 = skill.tick(w.get_frame(), RETICLE, now_ms=20.0)  # 未 notify：冷却不应启动
    assert o2["status"] == "ready_to_click" and o2["click_action"] is not None
    skill.notify_click_executed(now_ms=20.0)
    assert skill._clicks_done == 1
    o3 = skill.tick(w.get_frame(), RETICLE, now_ms=30.0)
    assert o3["status"] == "cooldown_wait" and o3["click_action"] is None
    o4 = skill.tick(w.get_frame(), RETICLE, now_ms=120.0)
    assert o4["status"] == "ready_to_click" and o4["click_action"] is not None


def test_notify_click_executed_increments_counter():
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w)
    skill.tick(w.get_frame(), RETICLE, now_ms=50.0)
    skill.notify_click_executed(now_ms=60.0)
    skill.notify_click_executed()
    assert skill._clicks_done == 2
    assert skill.state.clicks_done == 2


# ---------------------------------------------------------------------------
# 7. 时钟回拨防护
# ---------------------------------------------------------------------------
def test_clock_rollback_does_not_bypass_cooldown():
    w = GameWorld(target_xy=RETICLE)
    cfg = AimSkillConfig(cooldown_ms=200.0, max_clock_skew_ms=50.0)
    skill = make_skill(w, cfg)
    skill.tick(w.get_frame(), RETICLE, now_ms=1000.0)
    skill.notify_click_executed(now_ms=1000.0)
    last_click_t = 1000.0
    logical_trace = [1000.0]

    # 从 1000 大幅回拨到 100，并在回拨后的低位时间轴上持续推进
    timestamps = [100.0] + [120.0 + 16.0 * i for i in range(200)]
    click_times = [1000.0]
    for ts in timestamps:
        out = skill.tick(w.get_frame(), RETICLE, now_ms=ts)
        logical_trace.append(out["logical_now_ms"])
        assert out["logical_now_ms"] >= last_click_t
        if out["click_action"] is not None:
            skill.notify_click_executed(now_ms=ts)
            click_times.append(skill._last_click_logical_ms)
            last_click_t = skill._last_click_logical_ms
            if len(click_times) >= 3:
                break
    assert len(click_times) >= 3
    for a, b in zip(logical_trace, logical_trace[1:]):
        assert b >= a  # 逻辑时钟单调不减
    for a, b in zip(click_times, click_times[1:]):
        assert b - a >= 200.0


def test_clock_small_skew_monotonic_non_decreasing():
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w, AimSkillConfig(max_clock_skew_ms=50.0))
    t1 = skill.tick(w.get_frame(), RETICLE, now_ms=500.0)["logical_now_ms"]
    t2 = skill.tick(w.get_frame(), RETICLE, now_ms=480.0)["logical_now_ms"]  # 容差内小幅倒退
    assert t2 >= t1
    t3 = skill.tick(w.get_frame(), RETICLE, now_ms=None)["logical_now_ms"]
    assert t3 > t2  # None 时内部自增


def test_clock_rollback_in_run_loop():
    w = GameWorld(target_xy=RETICLE)
    cfg = AimSkillConfig(cooldown_ms=200.0, max_clock_skew_ms=50.0)
    skill = make_skill(w, cfg)
    vals = iter([0.0, 20.0, 40.0, 60.0, 80.0] + [10.0 + 20.0 * i for i in range(150)])

    def now_fn() -> float:
        return float(next(vals, 9999.0))

    res = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, now_fn=now_fn, max_clicks=2, max_ticks=200)
    assert res["completed"] is True
    ts = [e["logical_now_ms"] for e in res["click_events"]]
    assert ts[1] - ts[0] >= 200.0


# ---------------------------------------------------------------------------
# 8. 畸形输入鲁棒性
# ---------------------------------------------------------------------------
_MALFORMED_CASES = [
    {"frame": None},
    {"frame": [[1, 2, 3]]},
    {"frame": np.zeros((80, 80), dtype=np.uint8)},
    {"frame": np.zeros((0, 0, 3), dtype=np.uint8)},
    {"frame": np.full((60, 60, 3), np.nan, dtype=np.float64)},
    {"frame": np.full((60, 60, 3), np.inf, dtype=np.float64)},
    {"frame": np.zeros((60, 60, 4), dtype=np.uint8)},
    {"frame": "not-an-image"},
    {"reticle": (float("nan"), 1.0)},
    {"reticle": (1.0, float("inf"))},
    {"reticle": None},
    {"reticle": (1.0, 2.0, 3.0)},
    {"reticle": (1.0,)},
    {"reticle": "xy"},
    {"reticle": (True, False)},
    {"now_ms": float("nan")},
    {"now_ms": float("inf")},
    {"now_ms": float("-inf")},
    {"now_ms": "abc"},
]


@pytest.mark.parametrize("case", _MALFORMED_CASES)
def test_malformed_inputs_safe_no_throw(case):
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w)
    frame = case.get("frame", w.get_frame())
    reticle = case.get("reticle", RETICLE)
    now_ms = case.get("now_ms", 10.0)
    out = skill.tick(frame, reticle, now_ms=now_ms)
    assert out["click_action"] is None
    assert out["move_action"] is None
    assert out["status"] == "invalid_input"
    assert out["target_center"] is None
    assert out["converged"] is False
    assert_json_clean(out)


def test_tiny_frame_smaller_than_template_safe():
    w = GameWorld()
    skill = make_skill(w)
    out = skill.tick(np.zeros((1, 1, 3), dtype=np.uint8), RETICLE, now_ms=0.0)
    assert out["click_action"] is None and out["move_action"] is None
    assert out["status"] in ("holding_occluded", "target_lost", "invalid_input")
    assert_json_clean(out)


# ---------------------------------------------------------------------------
# 9. NCC 低分不点击
# ---------------------------------------------------------------------------
def test_noise_template_never_clicks():
    rng = np.random.default_rng(999)
    noise_tpl = rng.integers(0, 256, (23, 23, 3), dtype=np.uint8)
    w = GameWorld(target_xy=(250.0, 150.0), template=None)
    skill = AimAndClickSkill(noise_tpl, config=AimSkillConfig(lost_grace_ticks=6))
    seen: list[dict] = []
    orig_tick = skill.tick

    def rec_tick(frame, reticle, now_ms=None):
        o = orig_tick(frame, reticle, now_ms)
        seen.append(o)
        return o

    skill.tick = rec_tick  # type: ignore[method-assign]
    res = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=1, max_ticks=80)
    assert res["completed"] is False
    assert res["clicks_executed"] == 0
    assert len(w.clicks) == 0
    assert len(seen) >= 1
    for o in seen:
        assert o["click_action"] is None
        assert o["target_center"] is None or o["ncc_score"] < skill.config.min_ncc_score


# ---------------------------------------------------------------------------
# 10. 冷却中重置
# ---------------------------------------------------------------------------
def test_reset_during_cooldown_allows_fresh_cycle():
    w = GameWorld(target_xy=RETICLE)
    cfg = AimSkillConfig(cooldown_ms=1000.0)
    skill = make_skill(w, cfg)
    r1 = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=1)
    assert r1["completed"] is True and r1["clicks_executed"] == 1
    out_cd = skill.tick(w.get_frame(), RETICLE, now_ms=skill._logical_now_ms + 20.0)
    assert out_cd["status"] == "cooldown_wait"

    skill.reset()
    assert skill._clicks_done == 0
    assert skill._ego_comp_used == 0 and skill._moves_issued == 0 and skill._aborted == 0
    assert skill._prev_frame is None and skill._prev_target_center is None
    assert skill._logical_now_ms == 0.0 and skill._vel == (0.0, 0.0)
    assert skill.servo.click_when_aligned()["allowed"] is False

    # reset 后时间从零附近重新开始，也能再次正常对准点击
    r2 = skill.run(w.get_frame, lambda: tuple(w.reticle), w.apply_fn, max_clicks=1, max_ticks=50)
    assert r2["completed"] is True and r2["clicks_executed"] == 1


def test_reset_clears_servo_latch():
    w = GameWorld(target_xy=RETICLE)
    skill = make_skill(w, AimSkillConfig(lost_grace_ticks=1))
    skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    w.occluded = True
    for i in range(3):
        skill.tick(w.get_frame(), RETICLE, now_ms=20.0 * (i + 1))
    assert skill.tick(w.get_frame(), RETICLE, now_ms=100.0)["status"] == "target_lost"
    skill.reset()
    w.occluded = False
    out = skill.tick(w.get_frame(), RETICLE, now_ms=0.0)
    assert out["status"] != "target_lost" and out["target_center"] is not None


# ---------------------------------------------------------------------------
# 11. 性能宽松自检
# ---------------------------------------------------------------------------
def test_perf_640x480_avg_tick_under_half_second():
    rng = np.random.default_rng(77)
    frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    tpl = frame[200:220, 300:320].copy()
    skill = AimAndClickSkill(tpl, config=AimSkillConfig(search_stride=2))
    # 预热一次完成首拍全图定位
    skill.tick(frame, (320.0, 210.0), now_ms=0.0)
    t0 = time.perf_counter()
    for i in range(10):
        out = skill.tick(frame, (320.0, 210.0), now_ms=(i + 1) * 20.0)
    avg = (time.perf_counter() - t0) / 10.0
    assert out["target_center"] is not None
    assert avg < 0.5


# ---------------------------------------------------------------------------
# 12. 零网络零输入源码静态自检
# ---------------------------------------------------------------------------
def test_source_has_no_network_or_os_input_calls():
    src = servo_skill_mod.__file__
    assert src is not None and src.endswith("servo_skill.py")
    with open(src, "r", encoding="utf-8") as fh:
        text = fh.read()
    for bad in (
        "urllib.request.urlopen(",
        "socket.create_connection",
        "pyautogui",
        "SetCursorPos(",
        "mouse_event(",
        "SendInput(",
        "import socket",
        "import requests",
        "import urllib",
    ):
        assert bad not in text


def test_module_importable_via_package():
    import neurocu.servo_skill as mod

    assert mod.AimAndClickSkill is AimAndClickSkill
    assert mod.AimSkillConfig is AimSkillConfig
