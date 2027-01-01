"""自包含三级混合视觉路由器：UIA 快反射 → 整屏粗 OCR → 按需中央凹细看。"""
from .enhance import (
    adaptive_invert_if_dark,
    auto_contrast_stretch,
    crop_and_upscale,
    crop_geometry,
    grid_attention_points,
    is_dark_background,
    map_local_bbox_to_origin,
    mean_brightness,
    otsu_binarize,
    otsu_threshold,
    roi_from_point_approx,
)
from .foveal_fallback import (
    FovealFallback,
    build_roi_candidates,
    find_strict_matches,
    resolve_strict_unique,
    strict_match_in_ocr,
)
from .ocr_provider import OcrEngineProtocol, OcrProvider
from .router import HybridGroundingRouter, _img_box_to_logical
from .types import OcrLineBox, OcrResult, OcrWordBox, Rect, UIANode, adapt_native_ocr, normalize_for_match
from .uia_provider import StaticUIAProvider, UIAProvider, match_uia_nodes, resolve_unique_uia
from .winrt_backend import OcrEngineError, OcrTimeoutError, OcrWorkerCrashedError, WinRtOcrClient

__all__ = [
    "HybridGroundingRouter", "UIAProvider", "StaticUIAProvider",
    "match_uia_nodes", "resolve_unique_uia",
    "OcrProvider", "OcrEngineProtocol", "FovealFallback",
    "strict_match_in_ocr", "find_strict_matches", "resolve_strict_unique",
    "build_roi_candidates", "WinRtOcrClient",
    "OcrEngineError", "OcrTimeoutError", "OcrWorkerCrashedError",
    "UIANode", "Rect", "OcrResult", "OcrLineBox", "OcrWordBox",
    "normalize_for_match", "adapt_native_ocr", "_img_box_to_logical",
    "crop_and_upscale", "crop_geometry", "auto_contrast_stretch",
    "adaptive_invert_if_dark", "is_dark_background", "mean_brightness",
    "otsu_binarize", "otsu_threshold", "roi_from_point_approx",
    "grid_attention_points", "map_local_bbox_to_origin",
]
