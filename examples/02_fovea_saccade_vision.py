# -*- coding: utf-8 -*-
"""02 · 中央凹视觉与扫视：FovealPacker 高清 ROI + SaccadicGate 伴随放电/自运动重映射。

演示：模拟高分辨率中央凹目标 + 外围干扰框；一次页面滚动被识别为 reafference
（自我运动）而不打断规划器；滚动中冒出的巨型新弹窗绝不被盲吞。
仓库根目录运行：python examples/02_fovea_saccade_vision.py（NEUROCU_SRC 可配）
纯内存合成帧（numpy/PIL 为主树 vision 包既有依赖），零抓屏、零真实键鼠。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("NEUROCU_SRC", str(Path(__file__).resolve().parents[1] / "src")))

import numpy as np

from neurocu.contracts import BBox, UIElement
from neurocu.vision import FovealPacker, crop_norm1000_to_screen, rank_ui_candidates
from neurocu.vision.delta_atlas import ChangeAtlasTracker
from neurocu.chunks_reflex import MotorSignal, SaccadicGate

W, H = 1280, 800


def synth_frame(scroll_px=0, popup=False):
    """合成内存屏幕：内容随 scroll_px 上移；popup=True 时在固定屏幕位置画巨型弹窗。"""
    yy, xx = np.mgrid[0:H, 0:W]
    doc_y = yy + scroll_px
    base = 28 + (doc_y // 40 % 2) * 10
    arr = np.stack([base, base + 6, base + 16], axis=2).astype(np.uint8)
    for row in range(6):
        ry = 150 + row * 130 - scroll_px
        if -40 < ry < H:
            arr[max(0, ry):min(H, ry + 26), 120:900] = (150, 190, 235)
    ty = 320 - scroll_px
    if -60 < ty < H:  # 高分辨率中央凹目标：亮色按钮条
        arr[max(0, ty):min(H, ty + 48), 300:640] = (60, 220, 160)
    arr[60:110, 1000:1240] = (200, 90, 60)  # 外围干扰横幅（固定广告位）
    if popup:
        arr[180:580, 760:1160] = (235, 235, 245)  # 400x400 巨型新弹窗
    return arr


def main():
    els = [
        UIElement(index=1, name="立即导出", control_type="Button", bbox=BBox(300, 320, 340, 48)),
        UIElement(index=2, name="促销横幅", control_type="Image", bbox=BBox(1000, 60, 240, 50)),
        UIElement(index=3, name="设置", control_type="Button", bbox=BBox(60, 60, 90, 36)),
    ]
    trace = []

    def add(title, desc, xy, g, classes, returned):
        trace.append({"title": title, "desc": desc,
                      "focus_xy": [round(xy[0] / W, 4), round(xy[1] / H, 4)],
                      "gate": g, "classes": classes, "extra": returned})

    # 1) 预注意排序 + 中央凹证据包
    ranked = rank_ui_candidates(els, query_text="导出")
    packer = FovealPacker()
    frame0 = synth_frame()
    pkt = packer.build_packet(ranked, screen_arr=frame0, foreground_hwnd=7,
                              foreground_title="NeuroCU 演示窗口", cursor_pos=(0, 0), frame_seq=1)
    n_crops = len(pkt.foveal_crops)
    meta0 = pkt.foveal_crops[0]
    sx, sy = crop_norm1000_to_screen(500, 500, meta0)
    add("中央凹证据打包", "rank_ui_candidates 预注意排序 → FovealPacker 生成低清网格底图 + 高清中央凹 ROI；裁剪图 0–1000 坐标可精确映射回屏幕物理像素。",
        (meta0["bbox"].cx, meta0["bbox"].cy), "allow",
        ["neurocu.vision.saliency.rank_ui_candidates", "neurocu.vision.FovealPacker",
         "neurocu.vision.fovea_pack.crop_norm1000_to_screen"],
        {"fovea_count": n_crops, "overview_size": pkt.signals["overview_size"],
         "crop1_bbox": meta0["bbox"].to_list(), "crop1_center_screen_xy": [round(sx, 1), round(sy, 1)],
         "vision_nonce": pkt.vision_nonce})

    # 2) 扫视抑制瞬窗：动作相关小变化被屏蔽
    gate = SaccadicGate()
    t_click = 1000.0
    gate.post_motor(MotorSignal(action_type="click", bbox=BBox(300, 320, 340, 48),
                                timestamp_ms=t_click, duration_ms=120, expected_shift=(0, 0)))
    r_sac = gate.classify_frame([BBox(330, 330, 60, 30)], now_ms=t_click + 30)
    add("扫视抑制瞬窗", "伴随放电副本 post_motor 后 60ms 内，动作区域内的自身引发小变化被抑制，不上传打断规划器。",
        (360, 345), "allow", ["neurocu.chunks_reflex.SaccadicGate", "neurocu.chunks_reflex.MotorSignal"],
        {"should_interrupt_planner": r_sac["should_interrupt_planner"], "reason": r_sac["reason"],
         "saccade_suppressed": r_sac["saccade_suppressed"]})

    # 3) 自运动重映射：整页滚动 120px → reafference，0 中断
    scroll_px = 120
    t_scroll = 5000.0
    gate.post_motor(MotorSignal(action_type="scroll", bbox=None, timestamp_ms=t_scroll,
                                duration_ms=150, expected_shift=(0, -scroll_px)))
    prev_static = [BBox(300, 320, 340, 48), BBox(120, 150, 780, 26), BBox(120, 280, 780, 26)]
    moved = [b.translate(0, -scroll_px) for b in prev_static]
    shift = gate.viewport_shift_since(t_scroll + 100)
    r_scroll = gate.classify_frame(moved, now_ms=t_scroll + 100, active_viewport_shift=shift,
                                   prev_static_boxes=prev_static)
    frame1 = synth_frame(scroll_px=scroll_px)
    atlas = ChangeAtlasTracker()
    atlas.push(frame0)
    changed = atlas.push(frame1)
    add("滚动=再传入自运动", "预期位移 (0,-120) 平移补偿后与静态参照 IoU≥0.6 → 判为 reafference 自我滚动，0 中断；ChangeAtlasTracker 差分仍如实记录像素变化区域。",
        (470, 320 - scroll_px + 24), "allow",
        ["neurocu.chunks_reflex.SaccadicGate", "neurocu.vision.delta_atlas.ChangeAtlasTracker"],
        {"expected_shift": list(shift), "should_interrupt_planner": r_scroll["should_interrupt_planner"],
         "reason": r_scroll["reason"], "atlas_change_boxes": [b.to_list() for b in changed][:4]})

    # 4) 滚动中冒出的巨型新弹窗绝不被吞
    frame2 = synth_frame(scroll_px=scroll_px, popup=True)
    changed2 = atlas.push(frame2)
    popup_box = BBox(760, 180, 400, 400)
    r_pop = gate.classify_frame(moved + [popup_box], now_ms=t_scroll + 200,
                                active_viewport_shift=shift, prev_static_boxes=prev_static)
    add("巨型弹窗打断规划器", "重映射只剔除平移一致的自我运动重影；400×400 巨型新弹窗（面积≥6000px）保留为外感受中断，绝不被盲吞。",
        (popup_box.cx, popup_box.cy), "block",
        ["neurocu.chunks_reflex.SaccadicGate", "neurocu.vision.delta_atlas.ChangeAtlasTracker"],
        {"should_interrupt_planner": r_pop["should_interrupt_planner"], "reason": r_pop["reason"],
         "effective_boxes": [b.to_list() for b in r_pop["effective_boxes"]],
         "popup_area": popup_box.area, "atlas_change_boxes": [b.to_list() for b in changed2][:4]})

    passed = (n_crops >= 1 and r_sac["reason"] == "saccade_suppressed_self_motion"
              and r_scroll["reason"] == "self_scroll_reafference_remapped"
              and not r_scroll["should_interrupt_planner"]
              and r_pop["should_interrupt_planner"] and len(trace) >= 4)
    print("== 02 中央凹视觉与扫视：自运动再传入抑制 ==")
    for t in trace:
        print(f"  [{t['gate']:5s}] {t['title']}")
    print(f"  中央凹 ROI={n_crops}，滚动重映射 reason={r_scroll['reason']}，弹窗中断={r_pop['should_interrupt_planner']}")
    print("RESULT_JSON: " + json.dumps(
        {"example": "02_fovea_saccade_vision", "passed": bool(passed),
         "modules": sorted({c for t in trace for c in t["classes"]}), "trace": trace},
        ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())