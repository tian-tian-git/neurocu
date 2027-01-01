"""NeuroCU 视觉底层（KC2）：GDI 抓屏、预注意显著性、中央凹证据包与原创变化图集。"""
from .screen_capture import WinScreenCapture, crop_rgb, to_png_bytes, set_dpi_awareness
from .saliency import score_change_saliency, top_salient_rois, rank_ui_candidates
from .fovea_pack import (
    FovealPacker,
    build_text_only_packet,
    format_elements_table,
    crop_point_to_screen,
    crop_norm1000_to_screen,
    to_prompt_bundle,
)
from .delta_atlas import ChangeAtlasTracker, atlas_point_to_screen, atlas_pixel_to_screen

__all__ = [
    "WinScreenCapture", "crop_rgb", "to_png_bytes", "set_dpi_awareness",
    "score_change_saliency", "top_salient_rois", "rank_ui_candidates",
    "FovealPacker", "build_text_only_packet", "format_elements_table",
    "crop_point_to_screen", "crop_norm1000_to_screen", "to_prompt_bundle",
    "ChangeAtlasTracker", "atlas_point_to_screen", "atlas_pixel_to_screen",
]
