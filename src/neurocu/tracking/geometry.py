"""轻量二维矩形几何工具，仅依赖 Python 标准库。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rect:
    """左上角为 (x, y)、宽高为 (w, h) 的二维矩形。

    矩形对象不可变；所有变换方法均返回新的 Rect，不会修改原对象。
    """

    x: float
    y: float
    w: float
    h: float

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> float:
        return self.w * self.h

    def contains(self, px: float, py: float) -> bool:
        """判断点是否位于矩形闭区间边界内。"""
        return self.x <= px <= self.x2 and self.y <= py <= self.y2

    def iou(self, other: "Rect") -> float:
        """计算两个矩形的交并比；并集面积为 0 时返回 0.0。"""
        inter = self.intersect(other)
        inter_area = inter.area
        union_area = self.area + other.area - inter_area
        if union_area <= 0.0:
            return 0.0
        return inter_area / union_area

    def translate(self, dx: float, dy: float) -> "Rect":
        """返回平移后的新矩形。"""
        return Rect(self.x + dx, self.y + dy, self.w, self.h)

    def expand(self, p: float) -> "Rect":
        """向四周各扩展 p，返回新的矩形。"""
        return Rect(self.x - p, self.y - p, self.w + 2.0 * p, self.h + 2.0 * p)

    def intersect(self, other: "Rect") -> "Rect":
        """返回交集；无正面积交集时返回 (0, 0, 0, 0)。"""
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        if x2 <= x1 or y2 <= y1:
            return Rect(0.0, 0.0, 0.0, 0.0)
        return Rect(x1, y1, x2 - x1, y2 - y1)

    def to_list(self) -> list[float]:
        """返回 [x, y, x2, y2]。"""
        return [self.x, self.y, self.x2, self.y2]
