"""NeuroCU（神枢）· 全局冻结接口契约 v1.0（监工唯一维护，其它智能体只读 import、禁止修改本文件）。

坐标系铁律：
1. 契约中所有 Point / BBox / UIElement.bbox 一律使用【目标屏幕物理像素 (screen physical pixels)】，原点在屏幕左上角 (0,0)。
   DPI 缩放换算只能在抓屏源（CaptureSource）与执行驱动（Driver）内部完成，绝不允许把缩放系数泄漏给认知层。
2. 若与外部模型交互使用 0–1000 归一化坐标，必须显式调用本文件的 norm1000() / from_norm1000() 转换，禁止口头约定或混用。

BBox 存储约定：
- 构造参数固定为 BBox(x, y, w, h)，内部保存左上角 x,y 与宽高 w,h。
- to_list() 返回 [x1, y1, x2, y2]（即 [x, y, x+w, y+h]）。
- 若拿到 [x1, y1, x2, y2]，用 BBox.from_xyxy(...) 构造；若拿到 [x, y, w, h]，直接 BBox(x, y, w, h)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from enum import Enum, IntEnum
from typing import Any, Optional


# ----------------------------- 归一化工具 -----------------------------

def norm1000(x: float, y: float, screen_w: int, screen_h: int) -> tuple[int, int]:
    """物理像素 -> 0..1000 整数（四舍五入并截断到 [0,1000]）。"""
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError("screen_w and screen_h must be positive")
    nx = int(round(x * 1000.0 / screen_w))
    ny = int(round(y * 1000.0 / screen_h))
    return max(0, min(1000, nx)), max(0, min(1000, ny))


def from_norm1000(nx: float, ny: float, screen_w: int, screen_h: int) -> tuple[float, float]:
    """0..1000 归一化 -> 物理像素浮点坐标（与 norm1000 对称：输入先裁剪到 [0,1000]）。"""
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError("screen_w and screen_h must be positive")
    try:
        fx = float(nx)
        fy = float(ny)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"normalized coordinates must be numeric: {nx!r}, {ny!r}") from exc
    if not (math.isfinite(fx) and math.isfinite(fy)):
        raise ValueError(f"normalized coordinates must be finite: {nx!r}, {ny!r}")
    fx = max(0.0, min(1000.0, fx))
    fy = max(0.0, min(1000.0, fy))
    return (fx * screen_w / 1000.0, fy * screen_h / 1000.0)


def norm1000_float(x: float, y: float, screen_w: int, screen_h: int) -> tuple[float, float]:
    """【可选高精度扩展】物理像素 -> 0..1000 浮点归一化（不取整）。

    用于超宽屏（如 3840x1080、7680x2160）需要亚像素往返精度的场景；
    与整数协议 norm1000() 并存，不改变既有契约语义。往返误差远小于 0.001px。
    """
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError("screen_w and screen_h must be positive")
    fx, fy = float(x), float(y)
    if not (math.isfinite(fx) and math.isfinite(fy)):
        raise ValueError(f"pixel coordinates must be finite: {x!r}, {y!r}")
    nx = max(0.0, min(1000.0, fx * 1000.0 / screen_w))
    ny = max(0.0, min(1000.0, fy * 1000.0 / screen_h))
    return (nx, ny)


def from_norm1000_float(nx: float, ny: float, screen_w: int, screen_h: int) -> tuple[float, float]:
    """【可选高精度扩展】0..1000 浮点归一化 -> 物理像素坐标（裁剪到 [0,1000]，不取整）。"""
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError("screen_w and screen_h must be positive")
    fx, fy = float(nx), float(ny)
    if not (math.isfinite(fx) and math.isfinite(fy)):
        raise ValueError(f"normalized coordinates must be finite: {nx!r}, {ny!r}")
    fx = max(0.0, min(1000.0, fx))
    fy = max(0.0, min(1000.0, fy))
    return (fx * screen_w / 1000.0, fy * screen_h / 1000.0)


# ----------------------------- 几何原语 -----------------------------

@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def to_list(self) -> list[float]:
        return [self.x, self.y]


@dataclass(frozen=True)
class BBox:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def center(self) -> Point:
        return Point(self.cx, self.cy)

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px < self.x2 and self.y <= py < self.y2

    def intersects(self, other: "BBox") -> bool:
        return not (self.x2 <= other.x or other.x2 <= self.x or self.y2 <= other.y or other.y2 <= self.y)

    def intersection_area(self, other: "BBox") -> int:
        ix = max(0, min(self.x2, other.x2) - max(self.x, other.x))
        iy = max(0, min(self.y2, other.y2) - max(self.y, other.y))
        return ix * iy

    def iou(self, other: "BBox") -> float:
        inter = self.intersection_area(other)
        union = self.area + other.area - inter
        return (inter / union) if union > 0 else 0.0

    def expand(self, pad_x: int, pad_y: Optional[int] = None, width: Optional[int] = None, height: Optional[int] = None) -> "BBox":
        py = pad_x if pad_y is None else pad_y
        # 按扩张后的四条边计算，先求未夹紧的边界，再做非负/画布裁剪，最后用 x2-x1 求宽高。
        # （旧实现先夹 x 再拿未扣减的 nw 与 width-x 取 min，导致左/上贴边时宽度没扣掉溢出量、右/下越界扩张。）
        x1, y1 = self.x - pad_x, self.y - py
        x2, y2 = self.x2 + pad_x, self.y2 + py
        if width is not None:
            x1 = max(0, min(x1, width))
            x2 = max(0, min(x2, width))
        else:
            x1 = max(0, x1)
        if height is not None:
            y1 = max(0, min(y1, height))
            y2 = max(0, min(y2, height))
        else:
            y1 = max(0, y1)
        return BBox(int(x1), int(y1), max(0, int(x2 - x1)), max(0, int(y2 - y1)))

    def translate(self, dx: int, dy: int) -> "BBox":
        return BBox(self.x + int(dx), self.y + int(dy), self.w, self.h)

    def union(self, other: "BBox") -> "BBox":
        nx, ny = min(self.x, other.x), min(self.y, other.y)
        return BBox(nx, ny, max(self.x2, other.x2) - nx, max(self.y2, other.y2) - ny)

    def to_list(self) -> list[int]:
        """返回 [x1, y1, x2, y2]。"""
        return [self.x, self.y, self.x2, self.y2]

    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> "BBox":
        x, y = int(round(min(x1, x2))), int(round(min(y1, y2)))
        return cls(x, y, int(round(abs(x2 - x1))), int(round(abs(y2 - y1))))

    @classmethod
    def from_xywh_list(cls, vals: list[float] | tuple[float, ...]) -> "BBox":
        if len(vals) != 4:
            raise ValueError("BBox needs 4 numbers")
        return cls(int(round(vals[0])), int(round(vals[1])), int(round(vals[2])), int(round(vals[3])))


# ----------------------------- UIA 本体感觉元素 -----------------------------

@dataclass
class UIElement:
    index: int
    name: str
    control_type: str
    bbox: BBox
    automation_id: str = ""
    class_name: str = ""
    is_enabled: bool = True
    is_offscreen: bool = False
    hwnd: int = 0
    runtime_id: tuple = ()
    parent_chain: tuple[str, ...] = ()
    patterns: tuple[str, ...] = ()
    z_order: int = 0

    def center(self) -> Point:
        return self.bbox.center()

    def short_label(self, max_len: int = 40) -> str:
        max_len = max(1, int(max_len))
        nm = (self.name or "").strip().replace("\n", " ")
        ct = self.control_type.replace("Control", "")
        if not nm:
            return ct if len(ct) <= max_len else (ct[: max_len - 1] + "…" if max_len > 1 else ct[:max_len])
        prefix = f"{ct}:"
        budget = max_len - len(prefix)
        if budget <= 0:
            # 控件类型前缀本身就超过/占满预算：截断最终标签，保证总长不超过 max_len。
            full = f"{ct}:{nm}"
            return full[: max_len - 1] + "…" if max_len > 1 else full[:max_len]
        if len(nm) > budget:
            nm = nm[: budget - 1] + "…" if budget > 1 else "…"
        return f"{prefix}{nm}"

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "ct": self.control_type,
            "name": self.name,
            "aid": self.automation_id,
            "bbox": self.bbox.to_list(),
            "enabled": self.is_enabled,
        }


# ----------------------------- 动作类型与目标引用 -----------------------------

class ActionType(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    MOVE = "move"
    TYPE_TEXT = "type_text"
    PRESS_KEY = "press_key"
    SCROLL = "scroll"
    DRAG = "drag"
    WAIT = "wait"
    FOVEATE = "foveate"          # 只请求视觉中央凹聚焦，不发外部动作
    DONE = "done"
    FAIL = "fail"
    ASK_HUMAN = "ask_human"


@dataclass
class TargetRef:
    """目标语义/句柄引用：优先用可重绑定的引用，而非死像素坐标。"""
    by: str                     # "index" | "automation_id" | "name" | "text" | "bbox" | "point" | "runtime_id"
    value: Any
    context_hint: str = ""      # 消歧上下文：如所在面板名、邻近标签（用于孪生按钮）

    @classmethod
    def by_index(cls, index: int) -> "TargetRef":
        return cls("index", int(index))

    @classmethod
    def by_point(cls, x: float, y: float) -> "TargetRef":
        return cls("point", [float(x), float(y)])

    @classmethod
    def by_text(cls, text: str, context_hint: str = "") -> "TargetRef":
        return cls("text", text, context_hint)

    @classmethod
    def by_name(cls, name: str, context_hint: str = "") -> "TargetRef":
        return cls("name", name, context_hint)

    @classmethod
    def by_automation_id(cls, aid: str) -> "TargetRef":
        return cls("automation_id", aid)

    @classmethod
    def by_bbox(cls, x: int, y: int, w: int, h: int, context_hint: str = "") -> "TargetRef":
        return cls("bbox", [int(x), int(y), int(w), int(h)], context_hint)

    def to_dict(self) -> dict[str, Any]:
        return {"by": self.by, "value": self.value, "context_hint": self.context_hint}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TargetRef":
        return cls(str(d["by"]), d.get("value"), str(d.get("context_hint") or ""))


class EvidenceLevel(IntEnum):
    L0_NONE = 0
    L1_DISPATCHED = 1           # 指令已交给执行器
    L2_OS_ACK = 2               # 操作系统/驱动确认接收
    L3_PIXEL_EFFECT = 3         # 预期局部像素发生变化
    L4_LOCAL_POSTCOND = 4       # 预期 UI 状态/局部谓词满足（按钮文本、值改变、弹窗出现/消失等）
    L5_BUSINESS_VERIFIED = 5    # 业务级独立真值核验通过（如保存后文件内容哈希匹配）


@dataclass
class MotorAction:
    action_type: ActionType
    target: Optional[TargetRef] = None
    x: Optional[float] = None
    y: Optional[float] = None
    text: str = ""              # TYPE_TEXT 输入文本，或 PRESS_KEY 的键名（如 "ctrl+s"、"Enter"）
    scroll_y: int = 0           # 正数向下滚（与 KimiCU 约定一致），负数向上
    scroll_x: int = 0
    duration_ms: int = 0        # 拖拽/按键保持/等待时长
    to_x: Optional[float] = None
    to_y: Optional[float] = None
    timeout_ms: int = 5000
    risk: str = "normal"        # "normal" | "caution" | "critical"（critical 必须走人工审批）
    expected: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    # expected 约定可含键：
    #   change_bboxes: [[x1,y1,x2,y2], ...]  预期发生像素变化的区域
    #   stable_bboxes: [[x1,y1,x2,y2], ...]  预期保持不变的区域（反作弊/防误触保护）
    #   text_present: ["..."]                预期屏幕上/UIA 出现的文本
    #   text_gone: ["..."]                   预期消失 的文本
    #   target_value: "..."                  预期目标输入框新值
    #   uia_name_changed_to: "..."           预期目标控件 Name 变为的新值
    #   max_settle_ms: 1500                  预期最长收敛毫秒数
    #   min_settle_ms: 80                    最小观察毫秒数

    def point_hint(self) -> Optional[tuple[float, float]]:
        if self.x is not None and self.y is not None:
            return float(self.x), float(self.y)
        if self.target is not None and self.target.by == "point" and isinstance(self.target.value, (list, tuple)) and len(self.target.value) == 2:
            return float(self.target.value[0]), float(self.target.value[1])
        return None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["action_type"] = self.action_type.value
        if self.target is not None:
            d["target"] = self.target.to_dict()
        return d

    @staticmethod
    def _optional_coord(value: Any, name: str) -> Optional[float]:
        """None -> None；数值必须可转 float 且有限，否则抛 ValueError（拒绝 NaN/Infinity/非数字）。"""
        if value is None:
            return None
        try:
            v = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return v

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MotorAction":
        t = d.get("target")
        target = TargetRef.from_dict(t) if isinstance(t, dict) else None
        at = d.get("action_type", "click")
        action_type = at if isinstance(at, ActionType) else ActionType(str(at).lower())
        raw_to = d.get("timeout_ms")
        if raw_to is None:
            timeout_ms = 5000
        else:
            try:
                timeout_ms = int(raw_to)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"timeout_ms must be an integer, got {raw_to!r}") from exc
            if timeout_ms < 0:
                raise ValueError(f"timeout_ms must be >= 0, got {timeout_ms}")
        return cls(
            action_type=action_type,
            target=target,
            x=cls._optional_coord(d.get("x"), "x"), y=cls._optional_coord(d.get("y"), "y"),
            text=str(d.get("text") or ""),
            scroll_y=int(d.get("scroll_y") or 0), scroll_x=int(d.get("scroll_x") or 0),
            duration_ms=int(d.get("duration_ms") or 0),
            to_x=cls._optional_coord(d.get("to_x"), "to_x"), to_y=cls._optional_coord(d.get("to_y"), "to_y"),
            timeout_ms=timeout_ms,
            risk=str(d.get("risk") or "normal"),
            expected=dict(d.get("expected") or {}),
            meta=dict(d.get("meta") or {}),
        )


# ----------------------------- 感知包与结果 -----------------------------

@dataclass
class ScreenPacket:
    """一次观测给认知层的世界状态包：像素（可选）+ 本体感觉 UI 树（可选）+ 焦点/光标。"""
    width: int
    height: int
    frame_seq: int
    timestamp_ms: float
    ui_elements: list[UIElement] = field(default_factory=list)
    foreground_hwnd: int = 0
    foreground_title: str = ""
    cursor_pos: tuple[int, int] = (0, 0)
    png_bytes: Optional[bytes] = None               # 全局低清底图（带网格标注，JPEG/PNG）
    full_res_png_bytes: Optional[bytes] = None      # 当前全分辨率原图 PNG（本地留存，不默认上传）
    foveal_crops: list[dict[str, Any]] = field(default_factory=list)
    # foveal_crops 每项: {"name": str, "bbox": BBox, "png_bytes": bytes, "scale": float(原图1.0)}
    delta_atlas_png: Optional[bytes] = None
    atlas_map_text: str = ""
    signals: dict[str, Any] = field(default_factory=dict)
    # signals 约定: {"reafference_masked_ratio": float, "exafference_boxes": [[x1,y1,x2,y2]...],
    #               "saccade_active": bool, "suppressed_self_motion": bool, "interruption_fused": bool}
    vision_nonce: str = ""                          # 视觉帧哈希短签名，用于绑定动作与视觉帧


@dataclass
class MotorResult:
    action: MotorAction
    verdict: str                # "verified" | "unverified" | "failed" | "blocked_by_guard" | "needs_approval" | "dry_run" | "reflex_executed"
    evidence_level: int = EvidenceLevel.L1_DISPATCHED
    executed_point: Optional[tuple[float, float]] = None
    rebound_bbox: Optional[BBox] = None
    elapsed_ms: float = 0.0
    detail: str = ""
    timestamp_ms: float = 0.0
    visual_sha256_before: str = ""
    visual_sha256_after: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict in ("verified", "dry_run", "reflex_executed")

    def to_summary(self) -> dict[str, Any]:
        return {
            "type": self.action.action_type.value,
            "verdict": self.verdict,
            "evidence": int(self.evidence_level),
            "ok": self.ok,
            "point": list(self.executed_point) if self.executed_point else None,
            "ms": round(self.elapsed_ms, 1),
            "detail": self.detail[:200],
        }


# ----------------------------- 模块间 Protocol 接口签名约定（文档级） -----------------------------
# 1. 本体感觉源：UIAProprioceptor.scan(hwnd: int | None = None, max_nodes: int = 1200) -> tuple[list[UIElement], int]  # (elements, active_hwnd)
# 2. 空间地图：SpatialWorldModel.update(elements, active_hwnd) -> None; .resolve_target(target: TargetRef, elements: list[UIElement] | None = None) -> TargetResolution
#    TargetResolution 字段约定：found: bool, point: Point | None, bbox: BBox | None, element: UIElement | None,
#                              confidence: float (0..1), ambiguous: bool, candidates: list[UIElement], reason: str
# 3. 绑定器：FireTimeBinder.bind_and_refresh(action: MotorAction, snapshot_fn) -> BoundAction
#    BoundAction 字段约定：action: MotorAction (x,y 已刷新为当前物理像素，或 target 保留给驱动解析), point: Point | None,
#                          confidence: float, ambiguous: bool, status: str ("ok" | "lost" | "ambiguous" | "unsafe"), reason: str, resolved_bbox: BBox | None
# 4. 驱动层：Driver.execute(action: MotorAction, resolved_point: Point | None = None) -> MotorResult  # 默认 DryRunDriver
# 5. 预测验证器：PredictiveVerifier.verify(action: MotorAction, result: MotorResult, packet_before: ScreenPacket, observe_fn) -> VerificationReport
#    VerificationReport 字段约定：passed: bool, evidence_level: int, surprise: float (0..1), elapsed_ms: float, reason: str, mismatch_boxes: list[BBox]
# 6. 技能组块库：SkillChunkLibrary.query(task_text: str, app_fingerprint: str, k: int = 3) -> list[SkillMatch]
#    .record_success(task_text: str, app_fingerprint: str, steps: list[MotorAction], evidence_level: int, tag: str = "") -> str  # 返回 skill_id
# 7. 策略接口（SlowPlanner / FastPolicy）：
#    plan(task: str, packet: ScreenPacket, history_text: str = "", skills_hint: list | None = None) -> list[MotorAction]
#    —— 铁律：plan() 内部禁止只看历史截图给坐标；prompt 中历史只给文字叙事，坐标定位只看当前 packet。
