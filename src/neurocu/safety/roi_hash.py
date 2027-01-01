"""局部目标区域感知哈希（dHash），纯标准库实现。

审批令牌绑定「目标控件及其邻域上下文框（例如目标 BBox expand 40px）」的 dHash，
而非整屏 SHA256：
- 屏幕远端时钟跳字 → ROI 不变 → dHash 汉明距离 0 → 令牌依然有效；
- 目标按钮文字/颜色布局被局部篡改 → ROI dHash 汉明距离超阈值 → 令牌失效；
- 框外弹窗/前台窗口变化由 SecurityGate 的非像素 ``overlay_guard_hash`` /
  ``context_tag`` 因子兜底，不指望像素哈希解决。

像素格式：支持灰度 "L"（长度 = w*h）与 RGB（长度 = w*h*3）原始字节缓冲；
``mode="auto"`` 按长度推断，长度不符直接抛 ValueError。
"""
from __future__ import annotations

import re

from neurocu.contracts import BBox

_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")



def _luminance(pixels: bytes, idx: int, mode: str) -> int:
    if mode == "L":
        return pixels[idx]
    base = idx * 3
    r, g, b = pixels[base], pixels[base + 1], pixels[base + 2]
    return (299 * r + 587 * g + 114 * b) // 1000


def dhash_region(
    pixels_bytes: bytes,
    width: int,
    height: int,
    roi_bbox: BBox | None = None,
    hash_size: int = 8,
    mode: str = "auto",
) -> str:
    """计算 ROI 的水平差分哈希（默认 8x8 = 64 bit，返回 16 位小写 hex）。

    参数：
        pixels_bytes: 原始灰度或 RGB 字节缓冲。
        width, height: 整幅画布尺寸（正像素）。
        roi_bbox: 目标局部框（BBox(x,y,w,h)），缺省为全图；自动裁剪到画布内。
        hash_size: 每行比特数，采样网格为 (hash_size+1) x hash_size。
        mode: "auto" | "L" | "RGB"，默认按缓冲区长度自动推断。

    返回：
        64 位（hash_size=8 时）十六进制字符串，左起为高位。
    """
    if width <= 0 or height <= 0 or hash_size <= 0:
        raise ValueError("width, height and hash_size must be positive")
    if not isinstance(pixels_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("pixels_bytes must be a bytes-like buffer")
    pixels = bytes(pixels_bytes)

    expected_l = width * height
    expected_rgb = expected_l * 3
    if mode == "auto":
        if len(pixels) == expected_l:
            mode = "L"
        elif len(pixels) == expected_rgb:
            mode = "RGB"
        else:
            raise ValueError("buffer length matches neither L nor RGB canvas size")
    elif mode == "L":
        if len(pixels) != expected_l:
            raise ValueError("L buffer length mismatch")
    elif mode == "RGB":
        if len(pixels) != expected_rgb:
            raise ValueError("RGB buffer length mismatch")
    else:
        raise ValueError("mode must be 'auto', 'L' or 'RGB'")

    if roi_bbox is None:
        x1, y1, x2, y2 = 0, 0, width, height
    else:
        x1 = max(0, min(width, int(roi_bbox.x)))
        y1 = max(0, min(height, int(roi_bbox.y)))
        x2 = max(x1, min(width, int(roi_bbox.x2)))
        y2 = max(y1, min(height, int(roi_bbox.y2)))
    roi_w, roi_h = x2 - x1, y2 - y1
    if roi_w <= 0 or roi_h <= 0:
        raise ValueError("empty roi after clipping")

    sample_w = hash_size + 1
    sample_h = hash_size
    grid: list[list[int]] = []
    for ty in range(sample_h):
        sy = min(y2 - 1, y1 + (ty * roi_h) // sample_h)
        row: list[int] = []
        for tx in range(sample_w):
            sx = min(x2 - 1, x1 + (tx * roi_w) // sample_w)
            row.append(_luminance(pixels, sy * width + sx, mode))
        grid.append(row)

    bits: list[str] = []
    for row in grid:
        for tx in range(hash_size):
            bits.append("1" if row[tx] > row[tx + 1] else "0")
    bit_str = "".join(bits)
    hex_len = (hash_size * hash_size + 3) // 4
    padded = bit_str.ljust(hex_len * 4, "0")
    return format(int(padded, 2), f"0{hex_len}x")


def hamming_distance(h1: str, h2: str) -> int:
    """两个等长 hex 哈希的按位汉明距离；位数不等抛 ValueError（明确不静默降级）。"""
    if not isinstance(h1, str) or not isinstance(h2, str):
        raise ValueError("hash values must be hex strings")
    if len(h1) != len(h2):
        raise ValueError("hash length mismatch")
    if not (_HEX_RE.match(h1) and _HEX_RE.match(h2)):
        raise ValueError("invalid hex hash")
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def exact_roi_hash(
    pixels_bytes: bytes,
    width: int,
    height: int,
    roi_bbox: BBox | None = None,
    mode: str = "auto",
) -> str:
    """ROI 精确灰度像素 SHA-256（防 critical 审批中 dHash 碰撞的文字标签替换）。

    输出与 ROI 宽高绑定的域隔离摘要：同一按钮文字从「保存」改为「支付/删除」时，
    即使 8x8 dHash 距离为 0 bit，其精确像素 SHA-256 也必然不同。
    """
    import hashlib

    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if not isinstance(pixels_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("pixels_bytes must be a bytes-like buffer")
    pixels = bytes(pixels_bytes)
    if mode == "auto":
        if len(pixels) == width * height:
            mode = "L"
        elif len(pixels) == width * height * 3:
            mode = "RGB"
        else:
            raise ValueError("buffer length matches neither L nor RGB canvas size")
    elif mode in ("L", "RGB"):
        need = width * height * (1 if mode == "L" else 3)
        if len(pixels) != need:
            raise ValueError(f"{mode} buffer length mismatch")
    else:
        raise ValueError("mode must be 'auto', 'L' or 'RGB'")

    if roi_bbox is None:
        x1, y1, x2, y2 = 0, 0, width, height
    else:
        x1 = max(0, min(width, int(roi_bbox.x)))
        y1 = max(0, min(height, int(roi_bbox.y)))
        x2 = max(x1, min(width, int(roi_bbox.x2)))
        y2 = max(y1, min(height, int(roi_bbox.y2)))
    roi_w, roi_h = x2 - x1, y2 - y1
    if roi_w <= 0 or roi_h <= 0:
        raise ValueError("empty roi after clipping")

    buf = bytearray(f"L:{roi_w}x{roi_h}:".encode("ascii"))
    for yy in range(y1, y2):
        row_base = yy * width
        for xx in range(x1, x2):
            buf.append(_luminance(pixels, row_base + xx, mode))
    return hashlib.sha256(bytes(buf)).hexdigest()
