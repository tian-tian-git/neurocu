"""SessionReplayer：JSONL 证据完整性校验、回放统计与中文 Markdown 复盘报告。

seq 铁律：从 1 开始严格连续递增；缺号、跳号、重复号或坏 JSON 均抛带行号的
ValueError，防止录制证据被删改。from_jsonl 同时要求 ts_ms 为有限数值；
直接构造的内存事件在 summary/报告层跳过非法时间戳与非 dict 字段，不泄漏底层异常。
"""
from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any, Optional

from .ledger import TimeLedger

SUCCESS_VERDICTS = frozenset({"verified", "dry_run", "reflex_executed"})


class SessionReplayer:
    """从 JSONL events 回放统计与生成报告。"""

    def __init__(self, events: list[dict], path: str = "") -> None:
        self.events: list[dict] = list(events)
        self.path = path

    @staticmethod
    def _finite_ts(value: Any) -> Optional[float]:
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            ts = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return ts if math.isfinite(ts) else None

    @classmethod
    def from_jsonl(cls, path: str) -> "SessionReplayer":
        """逐行读取 JSONL 并校验 seq 严格从 1 连续递增、ts_ms 存在且为有限数值。"""
        events: list[dict] = []
        expected_seq = 1
        with open(path, "r", encoding="utf-8") as fp:
            for line_no, raw in enumerate(fp, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except (json.JSONDecodeError, RecursionError) as exc:
                    raise ValueError(f"line {line_no}: invalid JSON: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"line {line_no}: event must be a JSON object")
                seq = obj.get("seq")
                if type(seq) is not int or seq != expected_seq:
                    raise ValueError(
                        f"line {line_no}: seq integrity broken, expected {expected_seq}, got {seq}"
                    )
                if cls._finite_ts(obj.get("ts_ms")) is None:
                    raise ValueError(f"line {line_no}: ts_ms must be a finite number")
                expected_seq += 1
                events.append(obj)
        return cls(events, path=str(path))

    @staticmethod
    def _verdict_of(data: dict) -> Optional[str]:
        if not isinstance(data, dict):
            return None
        result = data.get("result")
        if isinstance(result, dict) and result.get("verdict"):
            return str(result["verdict"])
        if data.get("verdict"):
            return str(data["verdict"])
        return None

    @staticmethod
    def _is_success(data: dict) -> bool:
        verdict = SessionReplayer._verdict_of(data)
        if verdict in SUCCESS_VERDICTS:
            return True
        if data.get("ok") is True:
            return True
        result = data.get("result")
        return isinstance(result, dict) and result.get("ok") is True

    def summary(self) -> dict:
        """统计事件总数、类型分布、动作结果分布、成功率与会话时长。

        构造器直接传入的事件若缺失或非有限 ts_ms，统计时跳过其时间值，保证统计量有限。
        """
        type_counts = Counter()
        verdict_counts = Counter()
        verdict_total = 0
        success_total = 0
        executed_actions = 0
        ts_values: list[float] = []
        for event in self.events:
            if not isinstance(event, dict):
                continue
            ts = self._finite_ts(event.get("ts_ms"))
            if ts is not None:
                ts_values.append(ts)
            data = event.get("data") or {}
            if not isinstance(data, dict):
                data = {}
            etype = str(event.get("type") or "")
            type_counts[etype] += 1
            if etype == "action_executed":
                executed_actions += 1
            verdict = self._verdict_of(data)
            if verdict is not None:
                verdict_counts[verdict] += 1
                verdict_total += 1
                if self._is_success(data):
                    success_total += 1

        first_ts = ts_values[0] if ts_values else 0.0
        last_ts = ts_values[-1] if ts_values else 0.0
        delta = last_ts - first_ts
        duration = max(0.0, delta) if math.isfinite(delta) else 0.0
        return {
            "events_total": len(self.events),
            "type_counts": dict(type_counts),
            "executed_actions": executed_actions,
            "verdict_counts": dict(verdict_counts),
            "success_rate": (success_total / verdict_total) if verdict_total else 0.0,
            "first_ts_ms": first_ts,
            "last_ts_ms": last_ts,
            "duration_ms": duration,
        }

    def build_time_ledger(self) -> TimeLedger:
        """把 action_executed 事件附带的合法 durations 按序灌入 TimeLedger（畸形耗时跳过）。"""
        ledger = TimeLedger()
        for event in self.events:
            if not isinstance(event, dict) or event.get("type") != "action_executed":
                continue
            data = event.get("data") or {}
            durations = data.get("durations") if isinstance(data, dict) else None
            if isinstance(durations, dict):
                raw_seq = event.get("seq", len(ledger.steps) + 1)
                step_index = int(raw_seq) if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) else len(ledger.steps) + 1
                try:
                    ledger.record_step(step_index, durations)
                except ValueError:
                    continue
        return ledger

    @staticmethod
    def _cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    def to_markdown_report(self) -> str:
        """生成中文 Markdown 复盘报告（总览、结果分布、Top3 耗时阶段、时间线前 20 条）。"""
        s = self.summary()
        try:
            ledger_summary = self.build_time_ledger().summary()
        except ValueError:
            # 多条合法单步总耗时累加溢出时不让报告崩溃，账本段以空汇总展示（绝不输出 inf）
            ledger_summary = {"steps": 0, "total_wall_ms": 0.0, "stages": {}}
        stages = ledger_summary["stages"]
        top3 = sorted(stages.items(), key=lambda kv: kv[1]["mean_ms"], reverse=True)[:3]

        lines: list[str] = [
            "# NeuroCU 会话复盘报告",
            "",
            f"- 总事件数：{s['events_total']}",
            f"- 执行动作数：{s['executed_actions']}",
            f"- 会话时长：{s['duration_ms']:.1f} ms（首事件 {s['first_ts_ms']:.1f} ms，末事件 {s['last_ts_ms']:.1f} ms）",
            f"- 动作成功率：{s['success_rate'] * 100:.1f}%",
            f"- 时间账本步数：{ledger_summary['steps']}，累计耗时：{ledger_summary['total_wall_ms']:.1f} ms",
            "",
            "## 事件类型分布",
            "",
            "| 类型 | 次数 |",
            "|---|---:|",
        ]
        for etype, count in sorted(s["type_counts"].items()):
            lines.append(f"| {self._cell(etype)} | {count} |")
        if not s["type_counts"]:
            lines.append("| (无) | 0 |")

        lines += [
            "",
            "## 动作结果分布",
            "",
            "| verdict | 次数 |",
            "|---|---:|",
        ]
        for verdict, count in sorted(s["verdict_counts"].items()):
            lines.append(f"| {self._cell(verdict)} | {count} |")
        if not s["verdict_counts"]:
            lines.append("| (无) | 0 |")

        lines += [
            "",
            "## 最耗时阶段 Top3（按平均耗时）",
            "",
            "| 阶段 | 均值 ms | p50 ms | p95 ms | max ms |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, stat in top3:
            lines.append(
                f"| {self._cell(name)} | {stat['mean_ms']:.1f} | {stat['p50_ms']:.1f} "
                f"| {stat['p95_ms']:.1f} | {stat['max_ms']:.1f} |"
            )
        if not top3:
            lines.append("| (无) | 0.0 | 0.0 | 0.0 | 0.0 |")

        lines += [
            "",
            "## 动作执行时间线（前 20 条）",
            "",
            "| seq | ts_ms | action | target | text | verdict | risk |",
            "|---:|---:|---|---|---|---|---|",
        ]
        executed = [
            e for e in self.events if isinstance(e, dict) and e.get("type") == "action_executed"
        ]
        for event in executed[:20]:
            data = event.get("data") or {}
            if not isinstance(data, dict):
                data = {}
            action = data.get("action") or {}
            if not isinstance(action, dict):
                action = {}
            target = action.get("target") or {}
            target_str = f"{target.get('by')}:{target.get('value')}" if isinstance(target, dict) else "-"
            text_str = str(action.get("text") or "-")
            ts_val = self._finite_ts(event.get("ts_ms"))
            ts_text = f"{ts_val:.1f}" if ts_val is not None else "-"
            lines.append(
                f"| {event.get('seq', '-')} | {ts_text} "
                f"| {self._cell(action.get('action_type', '-'))} "
                f"| {self._cell(target_str)} "
                f"| {self._cell(text_str)} "
                f"| {self._cell(self._verdict_of(data) or '-')} "
                f"| {self._cell(action.get('risk', '-'))} |"
            )
        if not executed:
            lines.append("| - | - | - | - | - | - | - |")
        lines.append("")
        return "\n".join(lines)
