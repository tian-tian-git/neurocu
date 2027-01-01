"""原创增量变化图集（Change Atlas）：瓦片背景差分 + 习惯化 + 宽白边双列大图布 + 弹窗残留防误点。"""
from __future__ import annotations

import io
import time
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from neurocu.contracts import BBox, UIElement
from .fovea_pack import _load_font


def _merge_boxes(boxes: list[BBox]) -> list[BBox]:
    merged: list[BBox] = []
    for b in sorted(boxes, key=lambda z: z.area, reverse=True):
        if b.w <= 0 or b.h <= 0:
            continue
        placed = False
        for i, m in enumerate(merged):
            if b.intersects(m.expand(2, 2)) or b.iou(m) > 0.2:
                merged[i] = m.union(b)
                placed = True
                break
        if not placed:
            merged.append(b)
        # 二次归并因本次 union 产生的新重叠
        changed = True
        while changed:
            changed = False
            for i in range(len(merged)):
                for j in range(i + 1, len(merged)):
                    if merged[i].intersects(merged[j].expand(2, 2)):
                        merged[i] = merged[i].union(merged[j])
                        merged.pop(j)
                        changed = True
                        break
                if changed:
                    break
    return merged


def _draw_big_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font) -> None:
    draw.text(xy, text, fill=(20, 20, 20), font=font)


class ChangeAtlasTracker:
    def __init__(
        self,
        tile_size: int = 32,
        threshold: float = 18.0,
        habit_alpha: float = 0.02,
        max_cells: int = 6,
    ) -> None:
        self.tile_size = max(4, int(tile_size))
        self.threshold = float(threshold)
        self.habit_alpha = float(habit_alpha)
        self.max_cells = max(1, int(max_cells))
        self.ttl_ms = 8000.0
        self._baseline: np.ndarray | None = None
        self._prev_frame: np.ndarray | None = None
        self._habit_w: np.ndarray | None = None
        self._streak: np.ndarray | None = None
        self.last_active_crops: dict[str, tuple[np.ndarray, BBox, float]] = {}
        self._crop_closed: dict[str, bool] = {}
        self._crop_closed_at: dict[str, float] = {}
        self._next_snap_id = 1

    @property
    def habit_weights(self) -> np.ndarray:
        return self._habit_w.copy() if self._habit_w is not None else np.zeros((0, 0), dtype=np.float32)

    def commit_change_snapshot(self, box: BBox, arr: np.ndarray, timestamp_ms: float | None = None) -> None:
        h, w = arr.shape[:2]
        x0, y0 = max(0, int(box.x)), max(0, int(box.y))
        x1, y1 = min(w, int(box.x2)), min(h, int(box.y2))
        if x1 <= x0 or y1 <= y0:
            return
        ab = BBox(x0, y0, x1 - x0, y1 - y0)
        if self._baseline is not None and self._baseline.shape[:2] == (h, w):
            # 背景回退保护：当前区域像素已等于基线背景时，禁止覆盖已有活跃快照
            frac_bg = float((np.abs(arr[y0:y1, x0:x1].astype(np.float32) - self._baseline[y0:y1, x0:x1]).max(axis=2) > self.threshold).mean())
            if frac_bg < 0.05:
                return
        crop = np.ascontiguousarray(arr[y0:y1, x0:x1]).copy()
        ts = time.time() * 1000.0 if timestamp_ms is None else float(timestamp_ms)

        key = None
        for k, (_, kb, _) in self.last_active_crops.items():
            if k in self._crop_closed and self._crop_closed[k]:
                continue
            if ab.iou(kb) > 0.25:
                key = k
                break
        if key is None:
            key = f"snap_{self._next_snap_id}"
            self._next_snap_id += 1
        self.last_active_crops[key] = (crop, ab, ts)
        self._crop_closed[key] = False
        self._crop_closed_at.pop(key, None)

    def _expire_closed(self, now_ms: float) -> None:
        dead = [
            k for k, closed in self._crop_closed.items()
            if closed and (now_ms - self._crop_closed_at.get(k, now_ms)) > self.ttl_ms
        ]
        for k in dead:
            self.last_active_crops.pop(k, None)
            self._crop_closed.pop(k, None)
            self._crop_closed_at.pop(k, None)

    def push(self, arr_rgb: np.ndarray) -> list[BBox]:
        arr = np.asarray(arr_rgb)
        h, w = arr.shape[:2]
        ts = self.tile_size
        nby, nbx = (h + ts - 1) // ts, (w + ts - 1) // ts
        now_ms = time.time() * 1000.0
        self._expire_closed(now_ms)

        if self._baseline is None or self._baseline.shape[:2] != (h, w):
            self._baseline = arr.astype(np.float32).copy()
            self._prev_frame = arr.astype(np.float32).copy()
            self._habit_w = np.ones((nby, nbx), dtype=np.float32)
            self._streak = np.zeros((nby, nbx), dtype=np.int32)
            return []

        farr = arr.astype(np.float32)
        diff = np.abs(farr - self._baseline).max(axis=2)
        motion = np.abs(farr - self._prev_frame).max(axis=2)
        self._prev_frame = farr.copy()
        ph, pw = nby * ts, nbx * ts

        def _pool_frac(mask2d: np.ndarray) -> np.ndarray:
            mpad = np.zeros((ph, pw), dtype=np.float32)
            mpad[:h, :w] = mask2d.astype(np.float32)
            return mpad.reshape(nby, ts, nbx, ts).mean(axis=(1, 3)).reshape(nby, nbx)

        dpad = np.zeros((ph, pw), dtype=np.float32)
        dpad[:h, :w] = diff
        blocks = dpad.reshape(nby, ts, nbx, ts)
        frac_changed = (blocks > self.threshold).mean(axis=(1, 3)).reshape(nby, nbx)
        mean_diff = blocks.mean(axis=(1, 3)).reshape(nby, nbx)
        motion_frac = _pool_frac(motion > self.threshold)

        w_hab = self._habit_w
        raw_active = (frac_changed >= 0.03) | (mean_diff >= self.threshold * 0.5)
        scale_boost = 1.0 / np.maximum(w_hab, 0.04)
        eff_frac = np.minimum(0.85, 0.025 * scale_boost)
        eff_mean = (self.threshold * 0.35) * scale_boost
        active = raw_active & ((frac_changed >= eff_frac) | (mean_diff >= eff_mean))

        # 习惯化只衰减“相邻帧持续运动/闪烁”的区域；弹出后静止的新区域保持满敏感度
        moving = motion_frac >= 0.035
        sustained = moving & (self._streak >= 3)
        self._streak[moving] += 1
        self._streak[~moving] = 0
        w_hab[sustained] = np.maximum(0.04, w_hab[sustained] * 0.72)
        not_moving = ~moving
        w_hab[not_moving] = np.minimum(1.0, w_hab[not_moving] + 0.1 * (1.0 - w_hab[not_moving]))

        # 活跃变化瓦片及未关闭活跃快照覆盖瓦片的基线完全冻结（alpha=0），只学习静背景、绝不向弹窗颜色漂移
        protected = active.copy()
        for k, (_, kb, _) in self.last_active_crops.items():
            if self._crop_closed.get(k, False):
                continue
            r0 = max(0, kb.y // ts)
            r1 = min(nby, (kb.y2 + ts - 1) // ts)
            c0 = max(0, kb.x // ts)
            c1 = min(nbx, (kb.x2 + ts - 1) // ts)
            protected[r0:r1, c0:c1] = True
        tile_alpha = np.where(protected, 0.0, self.habit_alpha).astype(np.float32)
        alpha_px = np.repeat(np.repeat(tile_alpha, ts, axis=0), ts, axis=1)[:h, :w, None]
        self._baseline += alpha_px * (farr - self._baseline)

        boxes: list[BBox] = []
        visited = np.zeros((nby, nbx), dtype=bool)
        for r0 in range(nby):
            for c0 in range(nbx):
                if not active[r0, c0] or visited[r0, c0]:
                    continue
                q = deque([(r0, c0)])
                visited[r0, c0] = True
                rs, cs = [], []
                while q:
                    rr, cc = q.popleft()
                    rs.append(rr)
                    cs.append(cc)
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = rr + dr, cc + dc
                            if 0 <= nr < nby and 0 <= nc < nbx and not visited[nr, nc] and active[nr, nc]:
                                visited[nr, nc] = True
                                q.append((nr, nc))
                x0, y0 = min(cs) * ts, min(rs) * ts
                x1 = min(w, (max(cs) + 1) * ts)
                y1 = min(h, (max(rs) + 1) * ts)
                if x1 > x0 and y1 > y0:
                    boxes.append(BBox(x0, y0, x1 - x0, y1 - y0))

        # 先做关闭判定（对照“上一帧留存的最后活跃快照”像素，避免被本帧新快照覆盖），再提交本帧活跃快照
        for k, (snap_arr, kb, _) in list(self.last_active_crops.items()):
            if self._crop_closed.get(k, False):
                continue
            y0, y1 = max(0, kb.y), min(h, kb.y2)
            x0, x1 = max(0, kb.x), min(w, kb.x2)
            if y1 <= y0 or x1 <= x0:
                continue
            cur_crop = farr[y0:y1, x0:x1]
            snap = snap_arr[: y1 - y0, : x1 - x0].astype(np.float32)
            if snap.shape != cur_crop.shape:
                continue
            frac_vs_base = float((diff[y0:y1, x0:x1] > self.threshold).mean())
            frac_vs_snap = float((np.abs(cur_crop - snap).max(axis=2) > self.threshold).mean())
            # 子块扫描：若合并快照内任一子块仍有活跃变化（例如相邻弹窗只关了一个），整片不得标为已关闭
            max_sub_frac = 0.0
            for tr_y in range((y0 // ts) * ts, y1, ts):
                sy0, sy1 = max(y0, tr_y), min(y1, tr_y + ts)
                if sy1 <= sy0:
                    continue
                for tr_x in range((x0 // ts) * ts, x1, ts):
                    sx0, sx1 = max(x0, tr_x), min(x1, tr_x + ts)
                    if sx1 > sx0:
                        sf = float((diff[sy0:sy1, sx0:sx1] > self.threshold).mean())
                        if sf > max_sub_frac:
                            max_sub_frac = sf
            if frac_vs_base < 0.08 and max_sub_frac < 0.08 and frac_vs_snap > 0.03:
                self._crop_closed[k] = True
                self._crop_closed_at[k] = now_ms

        for b in boxes:
            # 双保险：区域像素已回到基线背景时不提交快照，避免覆盖活跃快照
            bf = float((diff[b.y:b.y2, b.x:b.x2] > self.threshold).mean()) if b.w > 0 and b.h > 0 else 0.0
            if bf >= 0.05:
                self.commit_change_snapshot(b, arr, now_ms)

        return boxes

    def _uia_for_box(self, cb: BBox, uia_elements: list[UIElement] | None) -> UIElement | None:
        if not uia_elements:
            return None
        best, best_s = None, 0.0
        for el in uia_elements:
            s = el.bbox.iou(cb)
            if cb.contains(el.bbox.cx, el.bbox.cy):
                s += 1.0
            if el.bbox.contains(cb.cx, cb.cy):
                s += 0.8
            if s > best_s:
                best_s, best = s, el
        return best if best_s > 0.15 else None

    def build_atlas(
        self,
        current_arr: np.ndarray,
        change_boxes: list[BBox],
        uia_elements: list[UIElement] | None = None,
        max_cells: int | None = None,
        cell_w: int = 320,
        cell_h: int = 200,
        padding: int = 24,
        header_h: int = 36,
    ) -> tuple[bytes | None, str, dict]:
        nmax = max(1, int(max_cells if max_cells is not None else self.max_cells))
        pad = max(24, int(padding))
        hh = max(36, int(header_h))
        cw_cell, ch_cell = int(cell_w), int(cell_h)
        H, W = current_arr.shape[:2]

        merged = _merge_boxes(list(change_boxes))
        merged.sort(key=lambda b: b.area, reverse=True)

        live_entries: list[dict] = []
        for b in merged:
            ctx = max(16, pad)
            bw = max(b.w + 2 * ctx, min(200, W))
            bh = max(b.h + 2 * ctx, min(120, H))
            cx, cy = int(round(b.cx)), int(round(b.cy))
            x0 = max(0, min(cx - bw // 2, W - 1))
            y0 = max(0, min(cy - bh // 2, H - 1))
            x1 = min(W, x0 + bw)
            y1 = min(H, y0 + bh)
            if x1 <= x0 or y1 <= y0:
                continue
            cb = BBox(x0, y0, x1 - x0, y1 - y0)
            live_entries.append({
                "crop_box": cb,
                "orig_box": b,
                "pixels": np.ascontiguousarray(current_arr[y0:y1, x0:x1]).copy(),
                "closed": False,
            })

        now_ms = time.time() * 1000.0
        self._expire_closed(now_ms)
        closed_entries: list[dict] = []
        for k, (snap_arr, sb, ts) in self.last_active_crops.items():
            if not self._crop_closed.get(k, False):
                continue
            if any(
                e["orig_box"].iou(sb) > 0.5
                or sb.intersection_area(e["orig_box"]) / float(max(1, sb.area)) > 0.15
                for e in live_entries
            ):
                continue
            closed_entries.append({
                "crop_box": sb,
                "orig_box": sb,
                "pixels": snap_arr,
                "closed": True,
                "ts_ms": ts,
            })

        reserve_closed = min(len(closed_entries), max(1, nmax // 3)) if closed_entries else 0
        chosen_closed = closed_entries[:reserve_closed]
        chosen_live = live_entries[: nmax - len(chosen_closed)]
        entries = chosen_live + chosen_closed

        meta = {
            "cells": {},
            "atlas_w": 0,
            "atlas_h": 0,
            "padding": pad,
            "header_h": hh,
            "cell_w": cw_cell,
            "cell_h": ch_cell,
            "count": len(entries),
        }
        if not entries:
            return None, "", meta

        cols = 2
        rows = (len(entries) + 1) // 2
        atlas_w = cols * cw_cell + (cols + 1) * pad
        atlas_h = rows * (hh + ch_cell) + (rows + 1) * pad
        canvas = Image.new("RGB", (atlas_w, atlas_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        big_font = _load_font(22)
        small_font = _load_font(13)

        text_lines: list[str] = []
        for idx, ent in enumerate(entries):
            label = f"R{idx+1}"
            c, r = idx % 2, idx // 2
            tx = pad + c * (cw_cell + pad)
            ty = pad + r * (hh + ch_cell + pad)
            cb: BBox = ent["crop_box"]
            pix: np.ndarray = ent["pixels"]
            ph_src, pw_src = pix.shape[:2]
            if pw_src < 1 or ph_src < 1:
                continue

            s = min(cw_cell / float(pw_src), ch_cell / float(ph_src))
            pw_out = max(1, int(round(pw_src * s)))
            ph_out = max(1, int(round(ph_src * s)))
            resample = Image.Resampling.NEAREST if s >= 1.0 else Image.Resampling.LANCZOS
            im_crop = Image.fromarray(pix).resize((pw_out, ph_out), resample)

            ix = tx
            iy = ty + hh
            canvas.paste(im_crop, (ix, iy))

            _draw_big_label(draw, (tx + 4, ty + 4), label, big_font)
            if ent["closed"]:
                draw.text((tx + 52, ty + 11), "(closed, DO NOT CLICK)", fill=(200, 0, 0), font=small_font)

            cell_info = {
                "label": label,
                "bbox": [int(cb.x), int(cb.y), int(cb.x2), int(cb.y2)],
                "change_bbox": ent["orig_box"].to_list(),
                "origin_xy": [int(cb.x), int(cb.y)],
                "ix": int(ix),
                "iy": int(iy),
                "pw": int(pw_out),
                "ph": int(ph_out),
                "cell_xy": [int(tx), int(ty)],
                "title_rect": [int(tx), int(ty), int(tx + cw_cell), int(ty + hh)],
                "image_rect": [int(ix), int(iy), int(ix + pw_out), int(iy + ph_out)],
                "scale": float(s),
                "scale_x": float(pw_out / float(pw_src)),
                "scale_y": float(ph_out / float(ph_src)),
                "closed": bool(ent["closed"]),
            }
            meta["cells"][label] = cell_info
            meta[label] = cell_info

            uia = self._uia_for_box(cb, uia_elements)
            line = f"{label}: 屏幕区域[{cb.x},{cb.y},{cb.x2},{cb.y2}] "
            if uia is not None:
                nm = (uia.name or "").replace("\n", " ")
                line += f"关联控件「{nm}」({uia.control_type}) "
            ts_ms = float(ent.get("ts_ms", now_ms))
            line += f"变化时间戳 {ts_ms:.0f}"
            if ent["closed"]:
                line += " (已关闭残留记录, 勿点) —— 该弹窗已关闭，此为其最后活跃快照残留，坐标不可点击！"
            text_lines.append(line)

        meta["atlas_w"] = int(atlas_w)
        meta["atlas_h"] = int(atlas_h)
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        return buf.getvalue(), "\n".join(text_lines), meta

    @staticmethod
    def atlas_point_to_screen(
        nx: float,
        ny: float,
        cell_label: str,
        atlas_meta: dict,
        atlas_w: int,
        atlas_h: int,
        coord_mode: str = "norm1000",
    ) -> tuple[float, float]:
        """把 Atlas 画布坐标精确映射回原屏幕物理像素坐标。

        默认 coord_mode="norm1000"（nx, ny ∈ [0,1000]，与 contracts.from_norm1000 约定一致）；
        若模型输出的是画布像素坐标，传 coord_mode="pixels"。
        """
        if str(coord_mode).lower() in ("pixel", "pixels", "px"):
            ax, ay = float(nx), float(ny)
        else:
            ax = float(nx) * float(atlas_w) / 1000.0
            ay = float(ny) * float(atlas_h) / 1000.0
        return ChangeAtlasTracker.atlas_pixel_to_screen(ax, ay, cell_label, atlas_meta)

    @staticmethod
    def atlas_pixel_to_screen(
        ax: float,
        ay: float,
        cell_label: str,
        atlas_meta: dict,
    ) -> tuple[float, float]:
        """把 Atlas 画布上的【像素坐标】(ax, ay) 精确映射回原屏幕物理像素坐标。"""
        info = (atlas_meta.get("cells") or atlas_meta)[cell_label]
        lx = float(ax) - float(info["ix"])
        ly = float(ay) - float(info["iy"])
        sx = float(info["origin_xy"][0]) + lx / float(info["scale_x"])
        sy = float(info["origin_xy"][1]) + ly / float(info["scale_y"])
        return (sx, sy)


def atlas_point_to_screen(
    nx: float,
    ny: float,
    cell_label: str,
    atlas_meta: dict,
    atlas_w: int,
    atlas_h: int,
    coord_mode: str = "norm1000",
) -> tuple[float, float]:
    return ChangeAtlasTracker.atlas_point_to_screen(nx, ny, cell_label, atlas_meta, atlas_w, atlas_h, coord_mode)


def atlas_pixel_to_screen(ax: float, ay: float, cell_label: str, atlas_meta: dict) -> tuple[float, float]:
    return ChangeAtlasTracker.atlas_pixel_to_screen(ax, ay, cell_label, atlas_meta)
