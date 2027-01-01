"""neurocu.tracking：纯标准库空间映射、匈牙利匹配与 α-β 轨迹预测包。"""

from .geometry import Rect
from .hungarian import linear_sum_assignment_pure
from .multimon import (
    Monitor,
    clamp_rect_to_work_area,
    find_monitor_for_point,
    monitor_local_to_screen,
    remap_rect_between_monitors,
    screen_to_monitor_local,
)
from .tracker import (
    AlphaBetaFilter,
    associate_tracks,
    remap_candidates_on_scroll,
)

__all__ = [
    "Rect",
    "Monitor",
    "find_monitor_for_point",
    "screen_to_monitor_local",
    "monitor_local_to_screen",
    "remap_rect_between_monitors",
    "clamp_rect_to_work_area",
    "linear_sum_assignment_pure",
    "associate_tracks",
    "AlphaBetaFilter",
    "remap_candidates_on_scroll",
]
