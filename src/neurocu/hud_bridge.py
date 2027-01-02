# -*- coding: utf-8 -*-
"""NeuroCU hud_bridge — 把「神枢·视网膜光环」叠层非侵入接入认知执行管线。

设计原则
--------
- **不改编排器核心**：通过包装 planner / executor callable 与监听回调接入，
  ``CognitiveOrchestrator`` 的安全闸、执行顺序与返回语义完全不变；
- **生命周期所有权清晰**：外部注入的 ``hud`` 只更新状态，绝不调用其
  ``start()`` / ``stop()``；仅内部自建的 ``HudOverlay`` 由 ``HudBridge`` 负责
  ``__enter__`` 启动、``__exit__``（含异常退出）停止销毁；
- **叠层故障隔离**：所有对 ``hud`` 的方法调用均捕获 ``Exception`` 并记入
  ``last_hud_error``，后续调用继续尝试（自愈），绝不向宿主任务抛叠层异常；
- **默认隐私脱敏与坐标安全**：``redact_text=True`` 时叠层只显示固定中文阶段文案，
  不上屏原始输入文本 / 目标串 / 长目标；只有显式 ``target_xy`` 或动作上
  ``target_xy``/``xy``/``point`` 属性（键）给出合法有限坐标时才显示聚焦环或点击光环，
  绝不解析字符串坐标或编造坐标。
"""

from __future__ import annotations

import functools
import inspect
import math
import numbers
import re
import threading
from dataclasses import dataclass
from typing import Any, Optional

from neurocu.hud_overlay import HudOverlay, HudOverlayConfig

__all__ = [
    "HudBridgeConfig",
    "HudBridge",
    "wrap_planner_with_hud",
    "wrap_executor_with_hud",
]

_CLICK_ACTIONS = frozenset({"click", "double_click", "right_click", "tap"})
_SAFE_GATE_RE = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")
# 脱敏开启时：除 password/secret/token/api_key 外，常见密钥前缀与凭据词同样禁止上屏
_SENSITIVE_GATE_RE = re.compile(
    r"pass(?:word|wd|phrase|code)|pwd|secret|token|api[_-]?key|apikey|"
    r"private[_-]?key|bearer|authorization|auth[_-]?key|credential|cookie|"
    r"session[_-]?id|sk[_-](?:live|test|proj)|gh[pous]_|xox[baprs][_-]|"
    r"akia[0-9a-z]{8,}",
    re.I,
)
_PLAN_LABELS = {
    "click": "定位并点击",
    "double_click": "定位并点击",
    "right_click": "定位并点击",
    "tap": "定位并点击",
    "mouse_click": "定位并点击",
    "type": "输入文本（已脱敏）",
    "input_text": "输入文本（已脱敏）",
    "type_text": "输入文本（已脱敏）",
    "key": "按键操作",
    "press_key": "按键操作",
    "press": "按键操作",
    "hotkey": "按键操作",
    "keypress": "按键操作",
    "scroll": "滚动页面",
    "wait": "等待观察",
    "sleep": "等待观察",
}


def _safe_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    try:
        return str(value)
    except Exception:
        return default


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


def _safe_dict_get(obj: dict, key: str, default: Any = None) -> Any:
    try:
        return dict.get(obj, key, default)
    except Exception:
        return default


def _close_awaitable(obj: Any) -> None:
    close = _safe_getattr(obj, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def _valid_xy(value: Any) -> Optional[tuple[float, float]]:
    """仅接受二元 tuple/list 且两元素均为有限实数（拒绝 bool / nan / inf）。"""
    try:
        if isinstance(value, (tuple, list)) and len(value) == 2:
            x, y = value[0], value[1]
            if _is_finite_real(x) and _is_finite_real(y):
                return (float(x), float(y))
    except Exception:
        return None
    return None


def _extract_action_type(action_or_info: Any) -> str:
    if action_or_info is None:
        return ""
    if isinstance(action_or_info, str):
        return _safe_str(action_or_info).strip().lower()
    if isinstance(action_or_info, dict):
        for key in ("action_type", "type"):
            val = _safe_dict_get(action_or_info, key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
        inner = _safe_dict_get(action_or_info, "action")
        if inner is not None and not isinstance(inner, str):
            return _extract_action_type(inner)
        if isinstance(inner, str) and inner.strip():
            return inner.strip().lower()
        return ""
    val = _safe_getattr(action_or_info, "action_type", None)
    if isinstance(val, str) and val.strip():
        return val.strip().lower()
    return ""


def _extract_target_key(action_or_info: Any) -> str:
    if isinstance(action_or_info, dict):
        val = _safe_dict_get(action_or_info, "target_key")
        return val if isinstance(val, str) else ""
    val = _safe_getattr(action_or_info, "target_key", None)
    return val if isinstance(val, str) else ""


def _extract_target_xy(action_or_info: Any) -> Optional[tuple[float, float]]:
    """仅从显式 ``target_xy`` / ``xy`` / ``point`` 属性或键提取合法坐标，绝不瞎猜。"""
    if action_or_info is None or isinstance(action_or_info, (str, bytes)):
        return None
    for key in ("target_xy", "xy", "point"):
        if isinstance(action_or_info, dict):
            raw = _safe_dict_get(action_or_info, key)
        else:
            raw = _safe_getattr(action_or_info, key, None)
        xy = _valid_xy(raw)
        if xy is not None:
            return xy
    meta = _safe_dict_get(action_or_info, "meta") if isinstance(action_or_info, dict) else _safe_getattr(action_or_info, "meta", None)
    if isinstance(meta, dict):
        for key in ("target_xy", "xy", "point"):
            xy = _valid_xy(_safe_dict_get(meta, key))
            if xy is not None:
                return xy
    return None


def _coerce_step_index(value: Any, fallback: int) -> int:
    if _is_strict_int(value):
        return max(0, int(value))
    return max(0, fallback)


@dataclass(frozen=True)
class HudBridgeConfig:
    """叠层桥接配置（校验风格对齐 ``HudOverlayConfig``：非法值抛 ``ValueError``）。"""

    enabled: bool = True
    redact_text: bool = True
    max_label_chars: int = 24
    show_click_pulse: bool = True
    start_label: str = "NeuroCU 认知执行中"

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be a bool, got {self.enabled!r}")
        if not isinstance(self.redact_text, bool):
            raise ValueError(f"redact_text must be a bool, got {self.redact_text!r}")
        if not _is_strict_int(self.max_label_chars) or not (6 <= self.max_label_chars <= 60):
            raise ValueError(
                f"max_label_chars must be an int in 6..60 (not bool), got {self.max_label_chars!r}"
            )
        if not isinstance(self.show_click_pulse, bool):
            raise ValueError(f"show_click_pulse must be a bool, got {self.show_click_pulse!r}")
        if not isinstance(self.start_label, str) or not self.start_label.strip():
            raise ValueError(f"start_label must be a non-empty str, got {self.start_label!r}")


class HudBridge:
    """非侵入叠层桥接器：上下文管理器 + 规划/执行/拦截/结束阶段回调。"""

    def __init__(
        self,
        hud_config: Optional[HudOverlayConfig] = None,
        *,
        hud: Any = None,
        bridge_config: Optional[HudBridgeConfig] = None,
    ) -> None:
        if hud_config is not None and not isinstance(hud_config, HudOverlayConfig):
            raise TypeError(f"hud_config must be HudOverlayConfig or None, got {type(hud_config).__name__}")
        if bridge_config is None:
            bridge_config = HudBridgeConfig()
        if not isinstance(bridge_config, HudBridgeConfig):
            raise TypeError(f"bridge_config must be HudBridgeConfig or None, got {type(bridge_config).__name__}")
        bridge_config.validate()

        self.bridge_config = bridge_config
        self._enabled = bridge_config.enabled
        self.hud_config = hud_config
        self.last_hud_error: Optional[str] = None
        self._owns_hud = hud is None
        self._entered = False
        self._lock_step_plan = 0
        self._redact_override: Optional[bool] = None
        self._redact_local = threading.local()
        self._last_label = self._truncate(bridge_config.start_label)
        self._last_stage = self._truncate(bridge_config.start_label)

        if not self._enabled:
            # 完全旁路：外部 hud 仅留引用绝不调用；内部即便构造 HudOverlay 也不 start、不创建任何 OS 窗口。
            if self._owns_hud:
                cfg = hud_config if hud_config is not None else HudOverlayConfig()
                self.hud = HudOverlay(cfg)
            else:
                self.hud = hud
        elif not self._owns_hud:
            self.hud = hud
        else:
            cfg = hud_config if hud_config is not None else HudOverlayConfig()
            self.hud = HudOverlay(cfg)
            self.hud.config.validate()

    # -- 生命周期 ------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self.bridge_config.enabled

    def __enter__(self) -> "HudBridge":
        self._entered = True
        if self._enabled and self._owns_hud and self.hud is not None:
            self._safe_call("start")
            self._update(self.bridge_config.start_label, self.bridge_config.start_label)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._enabled and self._owns_hud and self.hud is not None:
            self._safe_call("stop")
        self._entered = False
        return False

    def close(self) -> None:
        """显式释放内部自建叠层（幂等；外部注入 hud 不动）。"""
        if self._enabled and self._owns_hud and self.hud is not None:
            self._safe_call("stop")

    # -- 内部安全调用与文本处理 ----------------------------------------------
    def _safe_call(self, method: str, *args: Any, **kwargs: Any) -> None:
        if not self._enabled or self.hud is None:
            return
        try:
            fn = getattr(self.hud, method, None)
            if not callable(fn):
                raise AttributeError(f"hud object has no callable method {method!r}")
            fn(*args, **kwargs)
        except Exception as exc:
            self.last_hud_error = f"{method}: {type(exc).__name__}: {exc}"

    def _truncate(self, text: Any) -> str:
        s = str(text) if text is not None else ""
        s = s.replace("\n", " ").replace("\r", " ").strip()
        limit = int(self.bridge_config.max_label_chars)
        if len(s) <= limit:
            return s
        return s[: max(1, limit - 1)] + "…"

    def _update(
        self,
        stage: str,
        label: str,
        target_xy: Optional[tuple[float, float]] = None,
        progress: Optional[float] = None,
    ) -> None:
        stage_text = str(stage) if stage is not None else ""
        # 固定中文阶段文案本身极短（≤12 字）直接保留原样，长动态阶段串才按标签上限截断
        stage_s = stage_text if len(stage_text) <= max(12, int(self.bridge_config.max_label_chars)) else self._truncate(stage_text)
        label_s = self._truncate(label)
        self._last_stage = stage_s
        self._last_label = label_s
        self._safe_call(
            "update_status",
            stage_s,
            label=label_s,
            target_xy=target_xy if _valid_xy(target_xy) is not None else None,
            progress=progress,
        )

    def _effective_redact(self) -> bool:
        # 每线程独立覆盖位：包装器并发调用（redact_text=True/False 混用）互不串扰
        override = getattr(self._redact_local, "override", None)
        if override is not None:
            return override
        if self._redact_override is not None:
            return self._redact_override
        return self.bridge_config.redact_text

    def _base_label_for(self, action_or_info: Any) -> str:
        at = _extract_action_type(action_or_info)
        base = _PLAN_LABELS.get(at)
        if base is not None:
            if base == "输入文本（已脱敏）" and not self._effective_redact():
                return "输入文本"
            return base
        return "执行动作"

    def _pseudo_progress(self, step_index: float) -> float:
        try:
            s = float(step_index)
        except Exception:
            s = 0.0
        if not math.isfinite(s):
            s = 0.0
        s = max(0.0, s)
        p = 0.85 * (1.0 - math.exp(-(s + 1.0) / 4.0))
        return min(0.85, max(0.05, p))

    # -- 公开回调接口 --------------------------------------------------------
    def on_planning(self, step_index: int, max_steps: Optional[int] = None) -> None:
        """进入规划阶段：显示「规划下一步」并给出 0..1 进度。"""
        if not self._enabled:
            return
        if _is_strict_int(max_steps) and max_steps > 0:
            try:
                si = float(step_index) if _is_finite_real(step_index) else 0.0
            except Exception:
                si = 0.0
            prog = min(1.0, max(0.0, si / float(max_steps)))
        else:
            prog = self._pseudo_progress(step_index)
        text = "规划下一步"
        self._update(stage=text, label=text, target_xy=None, progress=prog)

    def on_plan_ready(self, action_or_info: Any, step_index: int = 0) -> None:
        """规划完成：按动作类型显示简短中文阶段标签（默认脱敏）。"""
        if not self._enabled:
            return
        base = self._base_label_for(action_or_info)
        label = base
        if not self._effective_redact():
            tk = _extract_target_key(action_or_info).strip()
            if tk:
                label = self._truncate(f"{base} · {tk}")
        self._update(stage=base, label=label, target_xy=None, progress=self._pseudo_progress(step_index))

    def on_executing(
        self,
        action_or_info: Any,
        step_index: int = 0,
        target_xy: Optional[tuple[float, float]] = None,
    ) -> None:
        """执行前：更新阶段标签、合法 ``target_xy``（非法一律视为 None 隐藏环）与进度。"""
        if not self._enabled:
            return
        if target_xy is not None:
            tx = _valid_xy(target_xy)
        else:
            tx = _extract_target_xy(action_or_info)
        base = self._base_label_for(action_or_info)
        self._update(
            stage=base,
            label=base,
            target_xy=tx,
            progress=self._pseudo_progress(step_index),
        )

    def on_executed(
        self,
        action_or_info: Any,
        result_or_ok: Any = None,
        target_xy: Optional[tuple[float, float]] = None,
    ) -> None:
        """执行后：成功且为点击类且开启脉冲且坐标合法时触发 ``pulse_click``。"""
        if not self._enabled:
            return
        ok = True
        try:
            if isinstance(result_or_ok, bool):
                ok = result_or_ok
            elif isinstance(result_or_ok, (tuple, list)) and len(result_or_ok) >= 1:
                ok = bool(result_or_ok[0])
            elif result_or_ok is not None and not isinstance(result_or_ok, (str, bytes)):
                if isinstance(result_or_ok, dict):
                    ok = bool(_safe_dict_get(result_or_ok, "ok", _safe_dict_get(result_or_ok, "success", True)))
                else:
                    ok = bool(result_or_ok)
        except Exception:
            ok = False

        at = _extract_action_type(action_or_info)
        if target_xy is not None:
            tx = _valid_xy(target_xy)
        else:
            tx = _extract_target_xy(action_or_info)

        base = self._base_label_for(action_or_info)
        done_stage = "已执行" if ok else "执行未成功"
        self._update(
            stage=done_stage,
            label=self._truncate(f"{done_stage} · {base}"),
            target_xy=tx if ok else None,
            progress=None,
        )
        if (
            ok
            and at in _CLICK_ACTIONS
            and self.bridge_config.show_click_pulse
            and tx is not None
        ):
            self._safe_call("pulse_click", tx[0], tx[1], kind=at)

    def on_blocked(self, gate_name: str) -> None:
        """安全门拦截 / 规划异常抑制：显示「安全抑制 · 未执行」并区分来源。"""
        if not self._enabled:
            return
        gate_s = _safe_str(gate_name) if gate_name is not None else ""
        gate_s = gate_s.replace("\n", " ").replace("\r", " ").strip()
        stage = "安全抑制 · 未执行"
        show_gate = bool(gate_s)
        if show_gate and self._effective_redact():
            # 脱敏开启时只展示规整的 gate 标识，拒绝任何含 = 或敏感键名/密钥前缀的原始串上屏
            if not _SAFE_GATE_RE.match(gate_s) or _SENSITIVE_GATE_RE.search(gate_s):
                show_gate = False
        label = self._truncate(f"安全抑制 · {gate_s}") if show_gate else stage
        self._update(stage=stage, label=label, target_xy=None, progress=None)

    def on_error(self, message: str = "") -> None:
        """执行器抛异常时的错误状态展示（不改变宿主异常传播）。"""
        if not self._enabled:
            return
        detail = _safe_str(message) if message else ""
        detail = detail.replace("\n", " ").replace("\r", " ").strip()
        if detail and self._effective_redact():
            # 脱敏开启时仅允许形如异常类名的安全标识上屏，其余细节一律隐藏
            if not _SAFE_GATE_RE.match(detail) or _SENSITIVE_GATE_RE.search(detail):
                detail = ""
        label = self._truncate(f"执行异常 · {detail}") if detail else "执行异常"
        self._update(stage="执行异常", label=label, target_xy=None, progress=None)

    def on_finished(self, status: str) -> None:
        """整幕结束：映射为「任务完成」/「已安全停机复核」/「已结束」。"""
        if not self._enabled:
            return
        st = _safe_str(status or "").strip().lower()
        if st in ("completed", "success", "done", "succeeded"):
            text, prog = "任务完成", 1.0
        elif st in ("halted_for_review", "halted", "needs_review", "safety_stop"):
            text, prog = "已安全停机复核", None
        else:
            text, prog = "已结束", None
        self._update(stage=text, label=text, target_xy=None, progress=prog)


def _extract_context_step_and_max(args: tuple, kwargs: dict) -> tuple[Optional[int], Optional[int], dict]:
    """从 planner / executor 参数里提取 (step_index, max_steps, context_dict)。"""
    ctx: dict = {}
    for cand in list(kwargs.values()) + list(args):
        if isinstance(cand, dict) and ("step_index" in cand or "last_gate_decision" in cand or "goal" in cand):
            ctx = cand
            break
    step_idx: Optional[int] = None
    max_steps: Optional[int] = None
    if isinstance(kwargs.get("step_index"), int) and not isinstance(kwargs.get("step_index"), bool):
        step_idx = kwargs["step_index"]
    elif ctx and isinstance(ctx.get("step_index"), int) and not isinstance(ctx.get("step_index"), bool):
        step_idx = ctx["step_index"]
    elif args and isinstance(args[0], int) and not isinstance(args[0], bool):
        step_idx = args[0]

    raw_max = ctx.get("max_steps") if ctx else kwargs.get("max_steps")
    if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0:
        max_steps = raw_max
    return step_idx, max_steps, ctx


def wrap_planner_with_hud(planner: Any, bridge: HudBridge, *, redact_text: Optional[bool] = None):
    """包装 planner：先 ``on_planning``，返回后 ``on_plan_ready``，原样透传返回值与异常。

    planner 抛异常时先 ``bridge.on_blocked("planner_error")`` 再裸 ``raise`` 原异常。
    若上下文里携带上一轮安全门拦截决策（``last_gate_decision``），同步触发 ``on_blocked``。
    仅支持同步 callable：``async def`` planner 会直接抛 ``TypeError``，同步 callable
    返回 awaitable（协程）也会被关闭并抛 ``TypeError``，避免未 await 协程静默流入编排器。
    """
    if not callable(planner):
        raise TypeError(f"planner must be callable, got {type(planner).__name__}")
    if inspect.iscoroutinefunction(planner):
        raise TypeError("planner must be a synchronous callable; async def planners are not supported")
    for meth in ("on_planning", "on_plan_ready"):
        if not callable(getattr(bridge, meth, None)):
            raise TypeError(f"bridge must provide callable {meth}(), got {type(bridge).__name__}")
    if redact_text is not None and not isinstance(redact_text, bool):
        raise TypeError(f"redact_text must be a bool or None, got {redact_text!r}")

    state = {"call_no": 0}

    @functools.wraps(planner)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        step_idx, max_steps, ctx = _extract_context_step_and_max(args, kwargs)
        if step_idx is None:
            step_idx = state["call_no"]
        state["call_no"] += 1

        prev_override = (
            getattr(bridge._redact_local, "override", None)
            if isinstance(bridge, HudBridge) else None
        )
        if redact_text is not None and isinstance(bridge, HudBridge):
            bridge._redact_local.override = redact_text
        try:
            _call_bridge_variants(
                bridge, "on_planning",
                [((step_idx,), {"max_steps": max_steps}), ((step_idx,), {})],
            )
            gate = str(ctx.get("last_gate_decision") or "").strip() if ctx else ""
            if gate and (gate.startswith("blocked_") or gate in ("needs_approval", "halted")):
                _call_bridge_variants(bridge, "on_blocked", [((gate,), {})])
            try:
                result = planner(*args, **kwargs)
                if inspect.isawaitable(result):
                    _close_awaitable(result)
                    raise TypeError("planner must be synchronous; got an awaitable result")
            except Exception:
                _call_bridge_variants(bridge, "on_blocked", [(("planner_error",), {})])
                raise
            _call_bridge_variants(
                bridge, "on_plan_ready",
                [((result,), {"step_index": step_idx}), ((result,), {})],
            )
            return result
        finally:
            if redact_text is not None and isinstance(bridge, HudBridge):
                bridge._redact_local.override = prev_override

    return wrapped


def wrap_executor_with_hud(executor: Any, bridge: HudBridge):
    """包装 executor：执行前 ``on_executing``、执行后 ``on_executed``，异常时提示错误并原样抛出。

    原封不动转发 ``*args, **kwargs``，兼容 ``executor(proposal)`` 与 ``executor(proposal, ctx)``，
    返回值对象身份与调用顺序与未包装时完全一致。仅支持同步 callable：``async def`` executor
    会直接抛 ``TypeError``，同步 callable 返回 awaitable（协程）也会被关闭并抛 ``TypeError``，
    避免未 await 协程被编排器误记为已执行。
    """
    if not callable(executor):
        raise TypeError(f"executor must be callable, got {type(executor).__name__}")
    if inspect.iscoroutinefunction(executor):
        raise TypeError("executor must be a synchronous callable; async def executors are not supported")
    for meth in ("on_executing", "on_executed"):
        if not callable(getattr(bridge, meth, None)):
            raise TypeError(f"bridge must provide callable {meth}(), got {type(bridge).__name__}")

    state = {"call_no": 0}

    @functools.wraps(executor)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        action = args[0] if args else kwargs.get("proposal", kwargs.get("action"))
        step_idx, _max, _ctx = _extract_context_step_and_max(args[1:], kwargs)
        if step_idx is None:
            step_idx = state["call_no"]
        state["call_no"] += 1

        tx = _extract_target_xy(action)
        _call_bridge_variants(
            bridge, "on_executing",
            [
                ((action,), {"step_index": step_idx, "target_xy": tx}),
                ((action,), {"target_xy": tx}),
                ((action,), {}),
            ],
        )
        try:
            result = executor(*args, **kwargs)
            if inspect.isawaitable(result):
                _close_awaitable(result)
                raise TypeError("executor must be synchronous; got an awaitable result")
        except Exception as exc:
            _call_bridge_variants(bridge, "on_error", [((type(exc).__name__,), {})])
            if not callable(getattr(bridge, "on_error", None)):
                _call_bridge_variants(bridge, "on_blocked", [(("executor_error",), {})])
            raise
        _call_bridge_variants(
            bridge, "on_executed",
            [((action, result), {"target_xy": tx}), ((action, result), {}), ((action,), {})],
        )
        return result

    return wrapped


def _call_bridge_variants(bridge: Any, method: str, variants: list) -> None:
    """以多种候选参数形态尝试调用 bridge 回调，任何回调异常都不影响宿主任务。

    首选参数形态因 FakeBridge 形参较窄触发 ``TypeError`` 时尝试下一形态；
    其它异常（如模拟叠层内部崩溃）直接吞掉不重试。
    """
    fn = getattr(bridge, method, None)
    if not callable(fn):
        return
    for idx, (pos, kw) in enumerate(variants):
        try:
            fn(*pos, **kw)
            return
        except TypeError:
            if idx + 1 >= len(variants):
                return
            continue
        except Exception:
            return
