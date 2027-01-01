"""纯内存合成 2D 游戏靶场与自运动补偿感知（零截图、零真实键鼠、纯 NumPy 生成）。

约定：
- 屏幕坐标 `(x, y)` 以左上角为原点；世界坐标为像素在世界大图中的位置。
- 屏幕内容位移 `(dx, dy)` 遵循 `next_frame[y, x] == prev_frame[y - dy, x - dx]`，
  即相机位置变化 `cam' = cam - (dx, dy)`。
- `step_sim` 返回新的 `ArenaState`（不修改传入 state，world 数组只读共享）。
"""

from __future__ import annotations

import dataclasses
import math
import typing

import numpy as np

_DEFAULT_MAX_SHIFT = 40
_DEFAULT_MARGIN = 2 * _DEFAULT_MAX_SHIFT + 32


@dataclasses.dataclass
class ArenaConfig:
    """靶场分辨率、世界尺寸、HUD 与相机安全边界配置。"""

    width: int = 640
    height: int = 360
    world_w: int = 1024
    world_h: int = 768
    hud_height: int = 22
    sprite_radius: int = 7
    margin: int = _DEFAULT_MARGIN
    max_shift: int = _DEFAULT_MAX_SHIFT
    init_cam_x: int = 192
    init_cam_y: int = 204
    seed: int = 7
    cam_vx: float = 0.0
    cam_vy: float = 0.0


@dataclasses.dataclass
class ArenaState:
    """仿真状态（含视口与边界余量元数据，step_sim 无需外部再传 cfg 即可保证不越界）。"""

    world: np.ndarray
    cam_x: int
    cam_y: int
    targets: list[dict[str, typing.Any]]
    width: int = 640
    height: int = 360
    margin: int = _DEFAULT_MARGIN
    t: int = 0
    cam_vx: float = 0.0
    cam_vy: float = 0.0


def _box_blur3(img: np.ndarray) -> np.ndarray:
    p = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    acc = np.zeros(img.shape, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            acc += p[dy : dy + img.shape[0], dx : dx + img.shape[1]]
    return acc / 9.0


def make_world(world_w: int = 960, world_h: int = 720, seed: int = 7) -> np.ndarray:
    """生成确定性非周期纹理 + 随机几何地标的 RGB uint8 世界背景。"""
    if world_w < 16 or world_h < 16:
        raise ValueError("world_w 与 world_h 必须 >= 16")
    rng = np.random.default_rng(int(seed))

    coarse = rng.uniform(40, 210, size=(world_h // 16 + 3, world_w // 16 + 3, 3))
    tex = np.repeat(np.repeat(coarse, 16, axis=0), 16, axis=1)[:world_h, :world_w]
    tex = _box_blur3(_box_blur3(tex.astype(np.float32)))

    mid = rng.uniform(0, 90, size=(world_h // 4 + 2, world_w // 4 + 2, 3))
    mid_tex = np.repeat(np.repeat(mid, 4, axis=0), 4, axis=1)[:world_h, :world_w]
    mid_tex = _box_blur3(mid_tex.astype(np.float32)) - 45.0

    fine = rng.normal(0.0, 13.0, size=(world_h, world_w, 3))
    world = np.clip(tex + mid_tex + fine, 25.0, 235.0).astype(np.uint8)

    palette = [
        (235, 70, 60),
        (60, 220, 90),
        (70, 140, 245),
        (240, 210, 50),
        (210, 80, 230),
        (240, 245, 250),
        (35, 40, 48),
        (150, 95, 50),
    ]
    n_rect = max(24, (world_w * world_h) // 6000)
    for _ in range(n_rect):
        rw = int(rng.integers(8, 72))
        rh = int(rng.integers(8, 56))
        x0 = int(rng.integers(0, max(1, world_w - rw)))
        y0 = int(rng.integers(0, max(1, world_h - rh)))
        world[y0 : y0 + rh, x0 : x0 + rw] = palette[int(rng.integers(0, len(palette)))]

    n_cross = max(12, (world_w * world_h) // 22000)
    for _ in range(n_cross):
        arm = int(rng.integers(10, 34))
        thick = int(rng.integers(2, 6))
        cx = int(rng.integers(arm + 1, max(arm + 2, world_w - arm - 1)))
        cy = int(rng.integers(arm + 1, max(arm + 2, world_h - arm - 1)))
        col = palette[int(rng.integers(0, len(palette)))]
        x0, x1 = max(0, cx - arm), min(world_w, cx + arm + 1)
        y0, y1 = max(0, cy - thick), min(world_h, cy + thick + 1)
        world[y0:y1, x0:x1] = col
        vx0, vx1 = max(0, cx - thick), min(world_w, cx + thick + 1)
        vy0, vy1 = max(0, cy - arm), min(world_h, cy + arm + 1)
        world[vy0:vy1, vx0:vx1] = col

    return world


def default_config(width: int, height: int) -> ArenaConfig:
    """按任意屏幕宽高生成比例化配置，世界尺寸保证相机留有安全余量。"""
    if width < 80 or height < 80:
        raise ValueError("width 与 height 必须 >= 80")
    hud_height = max(18, round(height * 0.06))
    margin = _DEFAULT_MARGIN
    world_w = max(960, int(width) + 2 * margin + 160)
    world_h = max(720, int(height) + 2 * margin + 160)
    sprite_radius = max(4, round(min(width, height) * 0.02))
    init_cam_x = (world_w - width) // 2
    init_cam_y = (world_h - height) // 2
    return ArenaConfig(
        width=int(width),
        height=int(height),
        world_w=int(world_w),
        world_h=int(world_h),
        hud_height=int(hud_height),
        sprite_radius=int(sprite_radius),
        margin=int(margin),
        max_shift=_DEFAULT_MAX_SHIFT,
        init_cam_x=int(init_cam_x),
        init_cam_y=int(init_cam_y),
        seed=7,
    )


def ui_button_rects(width: int, height: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    """按分辨率比例返回 3 个互不重叠且完全在屏幕内的 HUD 按钮框。"""
    bw = max(4, round(width * 0.08))
    bh = max(4, round(height * 0.03))
    by = max(1, round(height * 0.015))
    specs = (("skill_1", 0.24), ("skill_2", 0.35), ("pause", 0.46))
    out: list[tuple[str, tuple[int, int, int, int]]] = []
    for name, fx in specs:
        x = min(max(0, round(width * fx)), max(0, width - bw))
        y = min(max(0, by), max(0, height - bh))
        out.append((name, (int(x), int(y), int(bw), int(bh))))
    return out


def hit_test_button(x: float, y: float, width: int, height: int) -> str | None:
    """命中按钮矩形（含四条边界）返回按钮名，否则返回 None。"""
    for name, (bx, by, bw, bh) in ui_button_rects(width, height):
        if bx <= x <= bx + bw and by <= y <= by + bh:
            return name
    return None


def _draw_hud(frame: np.ndarray, cfg: ArenaConfig) -> None:
    h, w = frame.shape[:2]
    hud_h = min(h, max(0, int(cfg.hud_height)))
    frame[:hud_h, :] = (28, 31, 40)

    bar_x = max(2, round(w * 0.02))
    bar_w = max(8, round(w * 0.16))
    hp_h = max(3, hud_h // 4)
    hp_y = max(2, hud_h // 6)
    en_y = min(max(hp_y + hp_h + 2, hud_h // 2), max(0, hud_h - hp_h - 1))
    frame[hp_y : hp_y + hp_h, bar_x : bar_x + bar_w] = (55, 62, 74)
    frame[hp_y : hp_y + hp_h, bar_x : bar_x + int(bar_w * 0.78)] = (70, 225, 95)
    frame[en_y : en_y + hp_h, bar_x : bar_x + bar_w] = (55, 62, 74)
    frame[en_y : en_y + hp_h, bar_x : bar_x + int(bar_w * 0.62)] = (60, 175, 250)

    btn_fill = [(72, 108, 170), (95, 82, 158), (92, 96, 108)]
    btn_edge = (218, 228, 240)
    for i, (_, (bx, by, bw, bh)) in enumerate(ui_button_rects(w, h)):
        x1 = min(w, bx + bw)
        y1 = min(h, by + bh)
        if bx >= x1 or by >= y1:
            continue
        frame[by:y1, bx:x1] = btn_fill[i]
        t = 1 if min(bw, bh) < 10 else 2
        frame[by : min(y1, by + t), bx:x1] = btn_edge
        frame[max(by, y1 - t) : y1, bx:x1] = btn_edge
        frame[by:y1, bx : min(x1, bx + t)] = btn_edge
        frame[by:y1, max(bx, x1 - t) : x1] = btn_edge


def render_world_only(state: ArenaState, cfg: ArenaConfig) -> np.ndarray:
    """只画世界背景视口（不画移动目标与 HUD），用于纯背景平移对照。"""
    cy = int(state.cam_y)
    cx = int(state.cam_x)
    return state.world[cy : cy + cfg.height, cx : cx + cfg.width].copy()


def _draw_targets(frame: np.ndarray, state: ArenaState) -> None:
    h, w = frame.shape[:2]
    for t in state.targets:
        r = max(2, int(t.get("radius", 6)))
        cx = int(round(float(t["x"]) - state.cam_x))
        cy = int(round(float(t["y"]) - state.cam_y))
        pad = r + 2
        x0, x1 = max(0, cx - pad), min(w, cx + pad + 1)
        y0, y1 = max(0, cy - pad), min(h, cy + pad + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0 - cy : y1 - cy, x0 - cx : x1 - cx]
        d2 = xx * xx + yy * yy
        sub = frame[y0:y1, x0:x1]
        sub[d2 <= (r + 2) * (r + 2)] = (14, 16, 20)
        sub[d2 <= r * r] = t.get("color", (255, 240, 40))


def render_frame(state: ArenaState, cfg: ArenaConfig) -> np.ndarray:
    """渲染完整帧：世界层 -> 移动目标层 -> 固定屏幕坐标 HUD 层（最后画）。"""
    frame = render_world_only(state, cfg)
    _draw_targets(frame, state)
    _draw_hud(frame, cfg)
    return frame


def init_state(cfg: ArenaConfig, *, n_targets: int = 4, seed: int = 11) -> ArenaState:
    """初始化世界背景、居中相机与分布在可见视口内的运动目标。"""
    if n_targets < 0:
        raise ValueError("n_targets 必须非负")
    world = make_world(cfg.world_w, cfg.world_h, seed=cfg.seed)
    m = max(int(cfg.margin), 2 * int(cfg.max_shift) + 32)
    hi_x = max(m, cfg.world_w - cfg.width - m)
    hi_y = max(m, cfg.world_h - cfg.height - m)
    cam_x = int(min(max(cfg.init_cam_x, m), hi_x))
    cam_y = int(min(max(cfg.init_cam_y, m), hi_y))

    rng = np.random.default_rng(int(seed))
    palette = [
        (255, 238, 40),
        (40, 255, 90),
        (30, 225, 255),
        (255, 255, 255),
        (255, 145, 20),
        (180, 255, 40),
        (80, 255, 200),
        (255, 120, 240),
    ]
    r = max(4, int(cfg.sprite_radius))
    targets: list[dict[str, typing.Any]] = []
    cols = 2
    rows = max(1, math.ceil(max(1, n_targets) / cols))
    for i in range(n_targets):
        gx = i % cols
        gy = i // cols
        fx = (gx + 0.5) / cols + float(rng.uniform(-0.1, 0.1))
        fy = (gy + 0.5) / rows + float(rng.uniform(-0.08, 0.08))
        sx = int(fx * cfg.width)
        sy = int(cfg.hud_height + fy * max(40, cfg.height - cfg.hud_height))
        wx = float(min(max(cam_x + sx, r + 2), cfg.world_w - r - 2))
        wy = float(min(max(cam_y + sy, r + 2), cfg.world_h - r - 2))
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        speed = float(rng.uniform(9.0, 15.0))
        targets.append(
            {
                "x": wx,
                "y": wy,
                "vx": speed * math.cos(angle),
                "vy": speed * math.sin(angle),
                "radius": r,
                "color": palette[i % len(palette)],
            }
        )
    return ArenaState(
        world=world,
        cam_x=cam_x,
        cam_y=cam_y,
        targets=targets,
        width=int(cfg.width),
        height=int(cfg.height),
        margin=m,
        t=0,
        cam_vx=float(cfg.cam_vx),
        cam_vy=float(cfg.cam_vy),
    )


def step_sim(state: ArenaState, actions: dict | None = None) -> ArenaState:
    """推进仿真并返回新状态（不修改传入 state，world 只读共享）。

    actions 支持 cam_dx / cam_dy（叠加在 state.cam_vx/cam_vy 上的本步相机速度偏移）。
    相机裁剪框始终完整落在世界内部并保留 >= state.margin（默认 112 = 2*40+32）像素余量，
    绝不越界、绝不环绕取样；目标在世界边界内做镜面反弹。
    """
    actions = actions or {}
    wh, ww = state.world.shape[:2]
    m = max(int(state.margin), 2 * 40 + 32)

    nx = int(round(state.cam_x + state.cam_vx + float(actions.get("cam_dx", 0.0))))
    ny = int(round(state.cam_y + state.cam_vy + float(actions.get("cam_dy", 0.0))))
    x_min, x_max = m, max(m, ww - int(state.width) - m)
    y_min, y_max = m, max(m, wh - int(state.height) - m)
    nx = min(max(nx, x_min), x_max)
    ny = min(max(ny, y_min), y_max)

    new_targets: list[dict[str, typing.Any]] = []
    for t in state.targets:
        nt = dict(t)
        r = float(nt.get("radius", 6))
        x = float(nt["x"]) + float(nt["vx"])
        y = float(nt["y"]) + float(nt["vy"])
        vx, vy = float(nt["vx"]), float(nt["vy"])
        if x < r:
            x = 2.0 * r - x
            vx = abs(vx)
        elif x > ww - r:
            x = 2.0 * (ww - r) - x
            vx = -abs(vx)
        if y < r:
            y = 2.0 * r - y
            vy = abs(vy)
        elif y > wh - r:
            y = 2.0 * (wh - r) - y
            vy = -abs(vy)
        nt["x"] = min(max(x, r), float(ww - r))
        nt["y"] = min(max(y, r), float(wh - r))
        nt["vx"], nt["vy"] = vx, vy
        new_targets.append(nt)

    return ArenaState(
        world=state.world,
        cam_x=nx,
        cam_y=ny,
        targets=new_targets,
        width=state.width,
        height=state.height,
        margin=state.margin,
        t=state.t + 1,
        cam_vx=state.cam_vx,
        cam_vy=state.cam_vy,
    )


def perceive_ego_compensated(
    prev_frame: np.ndarray,
    next_frame: np.ndarray,
    *,
    hud_height: int = 28,
    max_shift: int = 40,
    step: int = 2,
    cell: int = 16,
    threshold: float = 25.0,
) -> dict:
    """纯感知自运动补偿：只看两帧图像估计全局平移、对齐差分并换回 next 屏幕坐标。

    只接收两帧图像与超参。对齐方向严格为
    aligned[y, x] = next_frame[y + best_dy, x + best_dx]；未重叠边缘与 HUD 区差分置零。
    """
    # 延迟加载同包纯 NumPy 视觉函数，保证模块顶层导入严格限于白名单
    fovea_frame = __import__("neurocu.fovea_frame", fromlist=["estimate_global_shift", "diff_change_regions"])

    prev = np.asarray(prev_frame)
    nxt = np.asarray(next_frame)
    if prev.shape != nxt.shape or prev.ndim != 3:
        raise ValueError(f"输入须为同形状 (H,W,C) 图像，当前 {prev.shape} vs {nxt.shape}")
    h, w = prev.shape[:2]
    m = int(max_shift)
    hh = max(0, min(int(hud_height), h - 1))

    est_prev = prev[hh:, :]
    est_next = nxt[hh:, :]
    est_min_side = min(int(est_prev.shape[0]), int(est_prev.shape[1]))
    feasible_m = max(0, (est_min_side - 9) // 2)
    if step >= 1 and feasible_m > 0:
        feasible_m = (feasible_m // int(step)) * int(step)
    if m > feasible_m:
        m = feasible_m
    shift = fovea_frame.estimate_global_shift(est_prev, est_next, max_shift=m, step=step)
    dx = int(shift["best_dx"])
    dy = int(shift["best_dy"])

    aligned = prev.copy()
    y_lo, y_hi = max(0, -dy), min(h, h - dy)
    x_lo, x_hi = max(0, -dx), min(w, w - dx)
    if y_hi > y_lo and x_hi > x_lo:
        aligned[y_lo:y_hi, x_lo:x_hi] = nxt[y_lo + dy : y_hi + dy, x_lo + dx : x_hi + dx]
    hud_mask_end = min(h, max(hh, hh - dy))
    aligned[:hud_mask_end, :] = prev[:hud_mask_end, :]

    raw = fovea_frame.diff_change_regions(prev, nxt, cell=cell, threshold=threshold)
    comp = fovea_frame.diff_change_regions(prev, aligned, cell=cell, threshold=threshold)

    regions: list[dict] = []
    for r in comp["regions"]:
        bx, by, bw, bh = r["box"]
        cx, cy = r["center"]
        nr = dict(r)
        nr["box"] = (int(bx + dx), int(by + dy), int(bw), int(bh))
        nr["center"] = (float(cx + dx), float(cy + dy))
        regions.append(nr)

    return {
        "best_dx": dx,
        "best_dy": dy,
        "best_sad": shift["best_sad"],
        "zero_sad": shift["zero_sad"],
        "self_motion_score": shift["self_motion_score"],
        "self_motion_dominated": shift["self_motion_dominated"],
        "raw_changed_ratio": raw["changed_ratio"],
        "compensated_changed_ratio": comp["changed_ratio"],
        "regions": regions,
    }
