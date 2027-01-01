"""中央凹证据打包器：全局低清网格底图 + ≤3 个原生高清 ROI + 精确坐标映射 + 纯 UIA 文本包。"""
from __future__ import annotations

import hashlib
import io
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from neurocu.contracts import BBox, ScreenPacket, UIElement
from .saliency import rank_ui_candidates
from .screen_capture import (
    crop_rgb, get_cursor_pos, get_foreground_info, get_window_title,
    set_dpi_awareness, to_png_bytes,
)

_CROP_COLORS = [(235, 64, 52), (0, 165, 110), (225, 140, 0)]
_INTERACTIVE_NAMES = {
    "button", "edit", "combobox", "checkbox", "menuitem", "tabitem", "listitem",
    "hyperlink", "radiobutton", "splitbutton", "treeitem",
}


def _load_font(size: int = 11):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _ct_base(ct: str) -> str:
    s = (ct or "").strip().lower()
    return s[:-7] if s.endswith("control") else s


def format_elements_table(elements: list[UIElement], max_rows: int = 40) -> str:
    """格式化当前帧 UIA 候选表（严禁混入历史坐标）。"""
    lines: list[str] = []
    for el in elements[: max(0, int(max_rows))]:
        nm = (el.name or "").replace("\n", " ").replace("\r", " ").replace('"', "'").strip()
        if len(nm) > 40:
            nm = nm[:39] + "…"
        x1, y1, x2, y2 = el.bbox.to_list()
        lines.append(
            f'#{el.index} [{el.control_type}] "{nm}" bbox=[{x1},{y1},{x2},{y2}] enabled={el.is_enabled}'
        )
    return "\n".join(lines)


def crop_point_to_screen(local_x: float, local_y: float, crop_meta: dict) -> tuple[float, float]:
    """把中央凹裁剪图【图片像素坐标】(0..crop_w_px) 精确映射回屏幕物理像素坐标。

    参数说明：
        local_x, local_y 是该 crop 图片文件本身的像素坐标（不是 0–1000 归一化坐标！）。
        若模型输出的是 0–1000 归一化坐标，请改用 crop_norm1000_to_screen。
    公式：screen_x = origin_x + local_x / scale（非等比缩放时优先用 scale_x / scale_y）。
    """
    ox, oy, sx, sy = _meta_origin_scales(crop_meta)
    return (float(ox) + float(local_x) / sx, float(oy) + float(local_y) / sy)


def _bbox_vals(b) -> tuple[float, float, float, float]:
    if isinstance(b, BBox):
        return float(b.x), float(b.y), float(b.w), float(b.h)
    x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return x1, y1, abs(x2 - x1), abs(y2 - y1)


def _origin_to_xy(origin) -> tuple[int, int]:
    """从 BBox 或 (x, y) 取得屏幕物理原点；None 回退 (0, 0)。"""
    if origin is None:
        return 0, 0
    if hasattr(origin, "x") and hasattr(origin, "y"):
        return int(origin.x), int(origin.y)
    return int(origin[0]), int(origin[1])


def _meta_origin_scales(crop_meta: dict) -> tuple[float, float, float, float]:
    if "origin_xy" in crop_meta and crop_meta["origin_xy"] is not None:
        ox, oy = float(crop_meta["origin_xy"][0]), float(crop_meta["origin_xy"][1])
    elif "bbox" in crop_meta:
        ox, oy, _, _ = _bbox_vals(crop_meta["bbox"])
    else:
        raise KeyError("crop_meta requires 'origin_xy' or 'bbox'")
    s = float(crop_meta.get("scale", 1.0) or 1.0)
    sx = float(crop_meta.get("scale_x", s) or s)
    sy = float(crop_meta.get("scale_y", s) or s)
    return ox, oy, sx, sy


def crop_norm1000_to_screen(nx: float, ny: float, crop_meta: dict) -> tuple[float, float]:
    """把中央凹裁剪图【0–1000 归一化坐标】映射回屏幕物理像素坐标。"""
    ox, oy, sx, sy = _meta_origin_scales(crop_meta)
    if "width" in crop_meta and "height" in crop_meta:
        iw, ih = float(crop_meta["width"]), float(crop_meta["height"])
        return (float(ox) + (float(nx) / 1000.0 * iw) / sx, float(oy) + (float(ny) / 1000.0 * ih) / sy)
    if "bbox" in crop_meta:
        _, _, bw, bh = _bbox_vals(crop_meta["bbox"])
        return (float(ox) + float(nx) * bw / 1000.0, float(oy) + float(ny) * bh / 1000.0)
    raise KeyError("crop_norm1000_to_screen requires 'width/height' or 'bbox' in crop_meta")


def to_prompt_bundle(packet: ScreenPacket) -> dict:
    return {
        "image_png": packet.png_bytes,
        "crops": list(packet.foveal_crops),
        "ui_text_table": packet.atlas_map_text,
    }


def _sp_to_prompt_bundle(self: ScreenPacket) -> dict:
    return to_prompt_bundle(self)


def _sp_crop_point_to_screen(self: ScreenPacket, local_x: float, local_y: float, crop_meta: dict):
    return crop_point_to_screen(local_x, local_y, crop_meta)


def _sp_crop_norm1000_to_screen(self: ScreenPacket, nx: float, ny: float, crop_meta: dict):
    return crop_norm1000_to_screen(nx, ny, crop_meta)


if not hasattr(ScreenPacket, "to_prompt_bundle"):
    ScreenPacket.to_prompt_bundle = _sp_to_prompt_bundle  # type: ignore[attr-defined]
    ScreenPacket.crop_point_to_screen = _sp_crop_point_to_screen  # type: ignore[attr-defined]
    ScreenPacket.crop_norm1000_to_screen = _sp_crop_norm1000_to_screen  # type: ignore[attr-defined]


def _clamp_box(b: BBox, w: int, h: int) -> BBox | None:
    x0 = max(0, min(int(round(b.x)), w))
    y0 = max(0, min(int(round(b.y)), h))
    x1 = max(x0, min(int(round(b.x2)), w))
    y1 = max(y0, min(int(round(b.y2)), h))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return BBox(x0, y0, x1 - x0, y1 - y0)


class FovealPacker:
    def __init__(self, grid_step_pct: int = 10) -> None:
        self.grid_step_pct = max(2, min(50, int(grid_step_pct)))

    def _make_overview(self, screen_arr: np.ndarray) -> tuple[bytes, int, int]:
        h, w = screen_arr.shape[:2]
        tw = min(960, w)
        th = max(1, int(round(h * (tw / float(w)))))
        im = Image.fromarray(screen_arr).resize((tw, th), Image.Resampling.LANCZOS).convert("RGBA")
        overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for pct in range(0, 101, self.grid_step_pct):
            gx = min(tw - 1, int(round(tw * pct / 100.0)))
            gy = min(th - 1, int(round(th * pct / 100.0)))
            od.line([(gx, 0), (gx, th - 1)], fill=(30, 110, 220, 50), width=1)
            od.line([(0, gy), (tw - 1, gy)], fill=(30, 110, 220, 50), width=1)
        im = Image.alpha_composite(im, overlay).convert("RGB")

        d = ImageDraw.Draw(im)
        font = _load_font(11)
        for pct in range(0, 101, self.grid_step_pct):
            lbl = str(pct * 10)
            gx = min(tw - 30, max(0, int(round(tw * pct / 100.0))))
            gy = min(th - 14, max(0, int(round(th * pct / 100.0))))
            d.rectangle((gx, 0, gx + 26, 12), fill=(255, 255, 255))
            d.text((gx + 1, 1), lbl, fill=(20, 70, 160), font=font)
            d.rectangle((0, gy, 26, min(th - 1, gy + 12)), fill=(255, 255, 255))
            d.text((1, gy + 1), lbl, fill=(20, 70, 160), font=font)
        b, _, _ = to_png_bytes(im, fmt="PNG")
        return b, tw, th

    def _pick_rois(
        self,
        screen_arr: np.ndarray,
        elements: list[UIElement],
        focus_rois: list[BBox] | None,
        max_crops: int,
        screen_origin: tuple[int, int] = (0, 0),
    ) -> list[BBox]:
        h, w = screen_arr.shape[:2]
        origin_x, origin_y = int(screen_origin[0]), int(screen_origin[1])
        candidates: list[BBox] = []
        if focus_rois:
            candidates = [
                BBox(int(round(b.x)) - origin_x, int(round(b.y)) - origin_y, int(round(b.w)), int(round(b.h)))
                for b in focus_rois
            ]
        else:
            for el in rank_ui_candidates(elements, max_k=25):
                if _ct_base(el.control_type) not in _INTERACTIVE_NAMES and el.name == "":
                    continue
                cw = max(240, min(780, int(el.bbox.w * 3)))
                ch = max(160, min(780, int(el.bbox.h * 5)))
                cx, cy = int(round(el.bbox.cx)) - origin_x, int(round(el.bbox.cy)) - origin_y
                candidates.append(BBox(cx - cw // 2, cy - ch // 2, cw, ch))

        picked: list[BBox] = []
        for b in candidates:
            cb = _clamp_box(b, w, h)
            if cb is None or cb.w < 8 or cb.h < 8:
                continue
            if any(cb.iou(k) > 0.35 for k in picked):
                continue
            picked.append(cb)
            if len(picked) >= max_crops:
                break
        if not picked and max_crops > 0:
            gy, gx = 2, 3
            tiles = [
                BBox((c * w) // gx, (r * h) // gy, w // gx, h // gy)
                for r in range(gy) for c in range(gx)
            ]
            gray = screen_arr.astype(np.float32).mean(axis=2)
            scored = []
            for i, t in enumerate(tiles):
                patch = gray[t.y:t.y2, t.x:t.x2]
                scored.append((float(patch.std()), -i, t))
            scored.sort(key=lambda z: (-z[0], -z[1]))
            for _, _, t in scored[:max_crops]:
                cb = _clamp_box(t, w, h)
                if cb is not None:
                    picked.append(cb)
        return picked

    def build_packet(
        self,
        elements: list[UIElement],
        screen_arr: np.ndarray | None = None,
        foreground_hwnd: int = 0,
        foreground_title: str = "",
        cursor_pos: tuple[int, int] | None = (0, 0),
        focus_rois: list[BBox] | None = None,
        frame_seq: int = 1,
        max_crops: int = 3,
        screen_origin: tuple[int, int] = (0, 0),
    ) -> ScreenPacket:
        if screen_arr is None:
            return build_text_only_packet(
                elements, max_elements=40, foreground_title=foreground_title,
                cursor_pos=cursor_pos, frame_seq=frame_seq,
                foreground_hwnd=foreground_hwnd,
            )
        h, w = screen_arr.shape[:2]
        if w <= 0 or h <= 0:
            # 零面积画面无可缩放像素，返回纯文本降级包（保留真实 0 宽/高与调用方上下文），不触发除零
            cpos = (int(cursor_pos[0]), int(cursor_pos[1])) if cursor_pos is not None else (0, 0)
            ranked = rank_ui_candidates(elements, max_k=40)
            table = format_elements_table(ranked, max_rows=40)
            return ScreenPacket(
                width=int(w),
                height=int(h),
                frame_seq=int(frame_seq),
                timestamp_ms=time.time() * 1000.0,
                ui_elements=ranked,
                foreground_hwnd=int(foreground_hwnd or 0),
                foreground_title=foreground_title or "",
                cursor_pos=cpos,
                png_bytes=None,
                foveal_crops=[],
                atlas_map_text=table,
                signals={"overview_size": [0, 0], "overview_scale": [0.0, 0.0], "fovea_count": 0, "empty_screen": True},
                vision_nonce=hashlib.sha256(table.encode("utf-8")).hexdigest()[:16],
            )
        overview_bytes, tw, th = self._make_overview(screen_arr)

        hwnd = int(foreground_hwnd or 0)
        title = foreground_title or ""
        if sys.platform == "win32" and (hwnd == 0 or not title):
            g_hwnd, g_title = get_foreground_info()
            if hwnd == 0:
                hwnd = g_hwnd
            if not title:
                title = g_title
        cpos = get_cursor_pos() if cursor_pos is None else cursor_pos
        cpos = (int(cpos[0]), int(cpos[1]))

        ox, oy = _origin_to_xy(screen_origin)
        rois = self._pick_rois(screen_arr, elements, focus_rois, max_crops, screen_origin=(ox, oy))
        crops_meta: list[dict] = []
        base_im = Image.open(io.BytesIO(overview_bytes)).convert("RGB")
        d = ImageDraw.Draw(base_im)
        font = _load_font(12)

        for i, cb in enumerate(rois):
            arr_c = crop_rgb(screen_arr, cb)
            cw, ch = cb.w, cb.h
            s = min(1.0, 800.0 / max(cw, ch))
            if s < 1.0:
                ow_c = max(1, int(round(cw * s)))
                oh_c = max(1, int(round(ch * s)))
                im_c = Image.fromarray(arr_c).resize((ow_c, oh_c), Image.Resampling.LANCZOS)
                sx = ow_c / float(cw)
                sy = oh_c / float(ch)
            else:
                im_c = Image.fromarray(arr_c)
                ow_c, oh_c = cw, ch
                sx = sy = 1.0
            cbytes, _, _ = to_png_bytes(im_c, fmt="PNG")
            physical_box = BBox(int(cb.x) + ox, int(cb.y) + oy, int(cb.w), int(cb.h))
            meta = {
                "name": f"fovea_{i+1}",
                "bbox": physical_box,
                "png_bytes": cbytes,
                "scale": float(s),
                "scale_x": float(sx),
                "scale_y": float(sy),
                "origin_xy": [int(physical_box.x), int(physical_box.y)],
                "width": int(ow_c),
                "height": int(oh_c),
            }
            crops_meta.append(meta)

            ox0 = int(round(cb.x * tw / float(w)))
            oy0 = int(round(cb.y * th / float(h)))
            ox1 = min(tw - 1, max(ox0 + 1, int(round(cb.x2 * tw / float(w)))))
            oy1 = min(th - 1, max(oy0 + 1, int(round(cb.y2 * th / float(h)))))
            col = _CROP_COLORS[i % len(_CROP_COLORS)]
            d.rectangle((ox0, oy0, ox1, oy1), outline=col, width=2)
            tag = f"F{i+1}"
            ty0 = max(0, oy0 - 14)
            d.rectangle((ox0, ty0, ox0 + 24, min(oy0, ty0 + 13)), fill=col)
            d.text((ox0 + 3, ty0), tag, fill=(255, 255, 255), font=font)

        final_png, _, _ = to_png_bytes(base_im, fmt="PNG")
        ranked = rank_ui_candidates(elements, max_k=40)
        table = format_elements_table(ranked, max_rows=40)
        return ScreenPacket(
            width=w,
            height=h,
            frame_seq=int(frame_seq),
            timestamp_ms=time.time() * 1000.0,
            ui_elements=ranked,
            foreground_hwnd=hwnd,
            foreground_title=title,
            cursor_pos=cpos,
            png_bytes=final_png,
            foveal_crops=crops_meta,
            atlas_map_text=table,
            signals={
                "overview_size": [tw, th],
                "overview_scale": [tw / float(w), th / float(h)],
                "fovea_count": len(crops_meta),
            },
            vision_nonce=hashlib.sha256(final_png).hexdigest()[:16],
        )

    @staticmethod
    def crop_point_to_screen(local_x: float, local_y: float, crop_meta: dict) -> tuple[float, float]:
        return crop_point_to_screen(local_x, local_y, crop_meta)

    @staticmethod
    def crop_norm1000_to_screen(nx: float, ny: float, crop_meta: dict) -> tuple[float, float]:
        return crop_norm1000_to_screen(nx, ny, crop_meta)

    @staticmethod
    def to_prompt_bundle(packet: ScreenPacket) -> dict:
        return to_prompt_bundle(packet)


def build_text_only_packet(
    elements: list[UIElement],
    query_text: str = "",
    max_elements: int = 40,
    foreground_title: str = "",
    cursor_pos: tuple[int, int] | None = (0, 0),
    frame_seq: int = 1,
    foreground_hwnd: int = 0,
) -> ScreenPacket:
    ranked = rank_ui_candidates(elements, query_text=query_text, max_k=max_elements)
    table = format_elements_table(ranked, max_rows=max_elements)
    w = h = 0
    hwnd = int(foreground_hwnd or 0)
    title = foreground_title or ""
    if sys.platform == "win32":
        import ctypes
        set_dpi_awareness()
        w = int(ctypes.windll.user32.GetSystemMetrics(0))
        h = int(ctypes.windll.user32.GetSystemMetrics(1))
        if hwnd == 0 or not title:
            g_hwnd, g_title = get_foreground_info()
            if hwnd == 0:
                hwnd = g_hwnd
            if not title:
                title = get_window_title(hwnd) if hwnd else g_title
    cpos = get_cursor_pos() if cursor_pos is None else cursor_pos
    return ScreenPacket(
        width=w,
        height=h,
        frame_seq=int(frame_seq),
        timestamp_ms=time.time() * 1000.0,
        ui_elements=ranked,
        foreground_hwnd=hwnd,
        foreground_title=title,
        cursor_pos=(int(cpos[0]), int(cpos[1])),
        png_bytes=None,
        full_res_png_bytes=None,
        foveal_crops=[],
        atlas_map_text=table,
        vision_nonce=hashlib.sha256(table.encode("utf-8")).hexdigest()[:16],
    )
