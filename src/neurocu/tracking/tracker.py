"""匈牙利关联匹配、α-β 轨迹滤波与滚动候选框重映射。"""

from __future__ import annotations

import copy
import math

from .geometry import Rect
from .hungarian import linear_sum_assignment_pure


def associate_tracks(
    predicted_boxes: list[Rect],
    detected_boxes: list[Rect],
    cost_thresh: float = 0.6,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """以 1 - IoU 为代价做匈牙利关联，并取消超过阈值的匹配。

    返回 (matched_pairs, unmatched_pred_indices, unmatched_det_indices)；
    匹配对按 (pred_idx, det_idx) 升序，未匹配索引各自升序。
    """
    try:
        cost_thresh = float(cost_thresh)
    except (TypeError, ValueError) as exc:
        raise ValueError("cost_thresh must be a finite number") from exc
    if not math.isfinite(cost_thresh):
        raise ValueError("cost_thresh must be finite")

    n_pred = len(predicted_boxes)
    n_det = len(detected_boxes)
    if n_pred == 0:
        return [], [], list(range(n_det))
    if n_det == 0:
        return [], list(range(n_pred)), []

    costs = [
        [1.0 - pred.iou(det) for det in detected_boxes]
        for pred in predicted_boxes
    ]
    row_ind, col_ind = linear_sum_assignment_pure(costs)

    matched_pairs: list[tuple[int, int]] = []
    unmatched_pred = set(range(n_pred))
    unmatched_det = set(range(n_det))

    for pred_idx, det_idx in zip(row_ind, col_ind):
        if costs[pred_idx][det_idx] > cost_thresh:
            continue
        matched_pairs.append((pred_idx, det_idx))
        unmatched_pred.discard(pred_idx)
        unmatched_det.discard(det_idx)

    matched_pairs.sort()
    return matched_pairs, sorted(unmatched_pred), sorted(unmatched_det)


class AlphaBetaFilter:
    """二维恒速 α-β 滤波器。

    构造时状态为 (x0, y0)，初始速度 vx=vy=0，因此初始化后立即外推不会跳变。
    ``dt`` 是相邻两次 update 调用的时间间隔（秒），默认 1.0；可在两次 update
    之间修改该属性以适配不同采样间隔。predict 为纯外推，不修改内部状态。
    """

    def __init__(
        self,
        x0: float,
        y0: float,
        alpha: float = 0.7,
        beta: float = 0.2,
    ) -> None:
        self.x = float(x0)
        self.y = float(y0)
        self.vx = 0.0
        self.vy = 0.0
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.dt = 1.0

    def update(self, zx: float, zy: float) -> tuple[float, float]:
        """用观测位置 (zx, zy) 更新位置与速度，返回滤波后的位置。"""
        dt = float(self.dt)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be positive")

        zx = float(zx)
        zy = float(zy)
        if not (math.isfinite(zx) and math.isfinite(zy)):
            raise ValueError("observation must be finite")

        pred_x = self.x + self.vx * dt
        pred_y = self.y + self.vy * dt
        residual_x = zx - pred_x
        residual_y = zy - pred_y

        self.x = pred_x + self.alpha * residual_x
        self.y = pred_y + self.alpha * residual_y
        self.vx = self.vx + self.beta * residual_x / dt
        self.vy = self.vy + self.beta * residual_y / dt
        return self.x, self.y

    def predict(self, dt_ms: float) -> tuple[float, float]:
        """按当前估计速度外推 dt_ms 毫秒后的位置。"""
        dt_s = float(dt_ms) / 1000.0
        return self.x + self.vx * dt_s, self.y + self.vy * dt_s


def _has_positive_overlap(a: Rect, b: Rect) -> bool:
    return (
        min(a.x2, b.x2) > max(a.x, b.x)
        and min(a.y2, b.y2) > max(a.y, b.y)
    )


def _set_attribute(obj: object, name: str, value: object) -> bool:
    try:
        object.__setattr__(obj, name, value)
        return True
    except (AttributeError, TypeError):
        try:
            setattr(obj, name, value)
            return True
        except (AttributeError, TypeError):
            return False


def remap_candidates_on_scroll(
    elements: list,
    dx: float,
    dy: float,
    visible_bbox: Rect | None = None,
) -> list:
    """按 (dx, dy) 平移元素位置并返回新列表，不修改调用方传入的 Rect。

    - 元素为 Rect：返回平移后的新 Rect。
    - 元素带 ``.bbox``：浅拷贝元素并写入平移后的 bbox。
    - 提供 ``visible_bbox`` 时，在返回项上设置 ``visible`` 与 ``is_visible``：
      平移后的 bbox 与可视区有正面积重叠为 True，否则为 False。
    """
    result: list = []
    for element in elements:
        if isinstance(element, Rect):
            moved_bbox = element.translate(dx, dy)
            new_element: object = moved_bbox
        else:
            bbox = getattr(element, "bbox", None)
            if bbox is None or not callable(getattr(bbox, "translate", None)):
                raise TypeError("element must be a Rect or expose a .bbox with translate()")
            moved_bbox = bbox.translate(dx, dy)
            new_element = copy.copy(element)
            if new_element is element:
                new_element = copy.deepcopy(element)
            if new_element is element:
                raise TypeError("element cannot be copied without mutating the original")
            if not _set_attribute(new_element, "bbox", moved_bbox):
                raise TypeError("copied element does not allow updating .bbox")

        if visible_bbox is not None:
            visible = _has_positive_overlap(moved_bbox, visible_bbox)
            _set_attribute(new_element, "visible", visible)
            _set_attribute(new_element, "is_visible", visible)

        result.append(new_element)
    return result
