# -*- coding: utf-8 -*-
"""working_memory.store —— 前额叶工作记忆 WorkingMemory（纯标准库、线程安全）。

容量语义（7±2 人类工作记忆）
---------------------------
- ``capacity`` 默认 7，可配 2..12；同时约束「最近动作-观察环形窗口」与
  「子目标栈深度」两个窗口的总条数上限。
- ``max_depth`` 默认 5：子目标栈嵌套深度上限（<= capacity）。
- 栈深超限淘汰规则（按需求）：优先淘汰**最旧的非栈顶、非 pinned** 项；
  若栈内除栈顶外全部 pinned，则按 LRU 淘汰最旧 pinned（栈顶永不淘汰），
  两种情况都写入 ``eviction_events`` 事件记录。
- 环形窗口淘汰规则：优先淘汰最旧的非 pinned 条目；若满员且全部 pinned，
  按 LRU 淘汰最旧 pinned 并记录事件（reason='capacity_pinned_lru'）。
- 「最近」以内部单调 ``seq`` 为准，``created_at`` 时钟回拨不影响任何顺序。

敏感信息
--------
- meta 键名含 password/token/api_key/secret（可配 markers）整键剔除，
  存储层即丢弃：snapshot / 上下文包 / 事件记录都不含敏感原文。
- ``state_digest`` 约定为调用方提供的哈希/摘要，模块原样保留不做解释。

线程安全：所有读写持 ``threading.RLock``；返回值为冻结 dataclass 或深拷贝 dict。
持久化：``snapshot()`` / ``restore()`` —— restore 先对副本做白名单结构与类型
校验（坏数据抛 ValueError），全部通过后才原子替换内部状态，失败不破坏原状态。
"""
from __future__ import annotations

import copy
import threading
import time
from collections import deque
from typing import Any, Mapping, Sequence

from .types import (
    DEFAULT_SENSITIVE_MARKERS,
    DEFAULT_SUMMARY_LIMIT,
    EvictionEvent,
    StepRecord,
    Subgoal,
    find_sensitive_key,
    is_sensitive_key,
    norm_tags,
    req_bool,
    req_finite,
    req_int,
    req_json_value,
    req_str,
    sanitize_meta,
    truncate_summary,
)

__all__ = ["WorkingMemory", "SNAPSHOT_VERSION"]

SNAPSHOT_VERSION = 1
_MAX_EVENTS = 256          # 淘汰事件环形上限（防无限增长）
_MAX_TITLE = 512
_MAX_DIGEST = 512
_MAX_TAG_LEN = 128
_MAX_QUERY_TAGS = 64
_OUTCOMES = ("success", "failure", "partial")


class WorkingMemory:
    """容量受限的前额叶工作记忆：子目标栈 + 动作-观察环形窗口 + 淘汰事件。"""

    def __init__(
        self,
        capacity: int = 7,
        max_depth: int = 5,
        sensitive_keys: Sequence[str] = DEFAULT_SENSITIVE_MARKERS,
        summary_limit: int = DEFAULT_SUMMARY_LIMIT,
    ) -> None:
        self._lock = threading.RLock()
        self._capacity = req_int(capacity, "capacity", 2, 12)
        self._max_depth = req_int(max_depth, "max_depth", 1, self._capacity)
        self._summary_limit = req_int(summary_limit, "summary_limit", 1, 4096)
        self._markers = self._norm_markers(sensitive_keys)
        self._reset_state()

    # ------------------------------------------------------------------
    # 内部状态
    # ------------------------------------------------------------------
    def _reset_state(self) -> None:
        self._subgoals: list[Subgoal] = []          # 栈底→栈顶
        self._steps: deque[StepRecord] = deque()    # 旧→新
        self._events: deque[EvictionEvent] = deque(maxlen=_MAX_EVENTS)
        self._seq = 0                               # 单调序号（子目标+步骤共用）

    @staticmethod
    def _norm_markers(markers: Any) -> tuple[str, ...]:
        if isinstance(markers, (str, bytes)) or not isinstance(markers, Sequence):
            raise ValueError("sensitive_keys must be a sequence of str")
        out: list[str] = []
        for m in markers:
            if not isinstance(m, str) or not m:
                raise ValueError("sensitive_keys items must be non-empty str")
            norm = m.lower()
            if norm not in out:
                out.append(norm)
        return tuple(out)

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _record_event(self, kind: str, reason: str, title: str, seq: int, pinned: bool) -> None:
        self._events.append(
            EvictionEvent(kind=kind, reason=reason, title=title, seq=seq,
                          at=time.time(), pinned=pinned)
        )

    # ------------------------------------------------------------------
    # 子目标栈
    # ------------------------------------------------------------------
    def push_subgoal(self, title: str, meta: Mapping[str, Any] | None = None,
                     pinned: bool = False) -> Subgoal:
        """压栈。超出 max_depth 时按「最旧非栈顶非 pinned → 最旧 pinned」淘汰。"""
        req_str(title, "title", _MAX_TITLE)
        req_bool(pinned, "pinned")
        clean_meta = sanitize_meta(meta, self._markers)
        with self._lock:
            if len(self._subgoals) >= self._max_depth:
                # 候选 = 除栈顶外的全部栈条目，seq 升序（最旧在前）
                candidates = sorted(self._subgoals[:-1], key=lambda s: s.seq)
                victim = next((s for s in candidates if not s.pinned), None)
                if victim is not None:
                    reason = "depth_nonpinned"
                else:
                    victim = candidates[0]  # 全 pinned：LRU 淘汰最旧 pinned
                    reason = "depth_pinned_lru"
                self._subgoals.remove(victim)
                self._record_event("subgoal", reason, victim.title, victim.seq, victim.pinned)
            sg = Subgoal(title=title, meta=clean_meta, seq=self._next_seq(),
                         pinned=pinned, created_at=time.time())
            self._subgoals.append(sg)
            return self._copy_subgoal(sg)

    def pop_subgoal(self) -> Subgoal | None:
        """弹出栈顶；空栈返回 None。"""
        with self._lock:
            if not self._subgoals:
                return None
            return self._copy_subgoal(self._subgoals.pop())

    def current_subgoal(self) -> Subgoal | None:
        with self._lock:
            if not self._subgoals:
                return None
            return self._copy_subgoal(self._subgoals[-1])

    def subgoal_stack(self) -> list[dict[str, Any]]:
        """栈底→栈顶的脱敏快照列表。"""
        with self._lock:
            return [self._subgoal_dict(s) for s in self._subgoals]

    def _copy_subgoal(self, sg: Subgoal) -> Subgoal:
        return Subgoal(title=sg.title, meta=copy.deepcopy(sg.meta), seq=sg.seq,
                       pinned=sg.pinned, created_at=sg.created_at)

    def _subgoal_dict(self, sg: Subgoal) -> dict[str, Any]:
        return {"title": sg.title, "meta": copy.deepcopy(sg.meta), "seq": sg.seq,
                "pinned": sg.pinned, "created_at": sg.created_at}

    # ------------------------------------------------------------------
    # 动作-观察环形窗口
    # ------------------------------------------------------------------
    def remember_step(self, action_type: str, target_summary: str, outcome: str,
                      state_digest: str | None = None, pinned: bool = False) -> StepRecord:
        """记录一步动作-观察。摘要入库即截断（<= summary_limit），满员触发淘汰。"""
        req_str(action_type, "action_type", _MAX_TITLE)
        req_str(target_summary, "target_summary", 1_000_000, allow_empty=True)
        req_str(outcome, "outcome", 64, allow_empty=True)
        req_bool(pinned, "pinned")
        if state_digest is not None:
            req_str(state_digest, "state_digest", _MAX_DIGEST, allow_empty=True)
        clipped = truncate_summary(target_summary, self._summary_limit)
        with self._lock:
            if len(self._steps) >= self._capacity:
                oldest_unpinned = next((s for s in self._steps if not s.pinned), None)
                if oldest_unpinned is not None:
                    victim, reason = oldest_unpinned, "capacity_nonpinned"
                else:
                    victim, reason = self._steps[0], "capacity_pinned_lru"
                self._steps.remove(victim)
                self._record_event("step", reason, victim.target_summary,
                                   victim.seq, victim.pinned)
            rec = StepRecord(action_type=action_type, target_summary=clipped,
                             outcome=outcome, state_digest=state_digest,
                             pinned=pinned, seq=self._next_seq(), created_at=time.time())
            self._steps.append(rec)
            return rec

    def recent_steps(self, n: int | None = None) -> list[dict[str, Any]]:
        """最近 n 步（旧→新）；n=None 取全部窗口。"""
        if n is not None:
            req_int(n, "n", 0, self._capacity)
        with self._lock:
            items = list(self._steps) if n is None else list(self._steps)[-n:] if n else []
            return [self._step_dict(s) for s in items]

    def eviction_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"kind": e.kind, "reason": e.reason, "title": e.title,
                 "seq": e.seq, "at": e.at, "pinned": e.pinned}
                for e in self._events
            ]

    @staticmethod
    def _step_dict(s: StepRecord) -> dict[str, Any]:
        return {"action_type": s.action_type, "target_summary": s.target_summary,
                "outcome": s.outcome, "state_digest": s.state_digest,
                "pinned": s.pinned, "seq": s.seq, "created_at": s.created_at}

    # ------------------------------------------------------------------
    # 慢脑上下文包（极简、紧凑、JSON 可序列化、零外部调用）
    # ------------------------------------------------------------------
    def build_context_packet(
        self,
        max_steps: int = 5,
        max_traces: int = 3,
        episodic: Any = None,
        current_query_tags: Sequence[str] | None = None,
        current_ui: str = "",
        goal: str = "",
        min_score: float = 0.15,
    ) -> dict[str, Any]:
        """打包给慢脑模型看的上下文：子目标栈路径 + 最近 N 步摘要 + 相关经验 top_k。

        - 每条 step.summary 截断 <= min(120, summary_limit)，防 token 爆炸；
        - episodic 为同包 EpisodicMemory（或兼容 retrieve 的对象）时检索经验，
          每条含 lesson / caution / score；
        - 输出保证 ``json.dumps`` 可序列化且不含敏感 meta 键值。
        """
        req_int(max_steps, "max_steps", 0, self._capacity)
        req_int(max_traces, "max_traces", 0, 1000)
        req_str(current_ui, "current_ui", 1_000_000, allow_empty=True)
        req_str(goal, "goal", 1_000_000, allow_empty=True)
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) \
                or not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be a number in [0, 1]")
        tags = list(norm_tags(current_query_tags, "current_query_tags")) \
            if current_query_tags is not None else []
        if len(tags) > _MAX_QUERY_TAGS:
            raise ValueError("too many query tags")
        limit = min(DEFAULT_SUMMARY_LIMIT, self._summary_limit)
        with self._lock:
            stack_path = [s.title for s in self._subgoals]
            steps = [
                {"action_type": s.action_type,
                 "summary": truncate_summary(s.target_summary, limit),
                 "outcome": s.outcome, "pinned": s.pinned}
                for s in (list(self._steps)[-max_steps:] if max_steps else [])
            ]
        experiences: list[dict[str, Any]] = []
        if episodic is not None and max_traces > 0:
            hits = episodic.retrieve(query_tags=tags, query_ui_signature=current_ui,
                                     goal=goal, top_k=max_traces, min_score=min_score)
            for h in hits:
                experiences.append({
                    "trace_id": h.trace_id,
                    "score": round(float(h.score), 6),
                    "caution": bool(h.caution),
                    "lesson": truncate_summary(h.lesson, limit),
                    "outcome": h.outcome,
                })
        return {"subgoal_path": stack_path, "recent_steps": steps,
                "experiences": experiences}

    # ------------------------------------------------------------------
    # 持久化快照：snapshot / restore（先校验副本，再原子替换）
    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """完整状态快照（JSON 可序列化）。恢复后统计字段与窗口内容严格一致。"""
        with self._lock:
            return {
                "version": SNAPSHOT_VERSION,
                "capacity": self._capacity,
                "max_depth": self._max_depth,
                "summary_limit": self._summary_limit,
                "sensitive_keys": list(self._markers),
                "seq": self._seq,
                "subgoals": [self._subgoal_dict(s) for s in self._subgoals],
                "steps": [self._step_dict(s) for s in self._steps],
                "eviction_events": self.eviction_events(),
            }

    def restore(self, data: dict[str, Any]) -> None:
        """白名单校验后原子替换。任何坏数据抛 ValueError，原状态保持不变。"""
        parsed = self._validate_snapshot(data)  # 只读入参，构建全新对象
        with self._lock:
            (self._capacity, self._max_depth, self._summary_limit, self._markers,
             self._seq, subgoals, steps, events) = parsed
            self._subgoals = subgoals
            self._steps = steps
            self._events = events

    def _validate_snapshot(self, data: Any):
        if not isinstance(data, dict):
            raise ValueError("snapshot must be a dict")
        allowed = {"version", "capacity", "max_depth", "summary_limit", "sensitive_keys",
                   "seq", "subgoals", "steps", "eviction_events"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown snapshot keys: {sorted(unknown)}")
        required = allowed - {"eviction_events"}
        missing = required - set(data)
        if missing:
            raise ValueError(f"missing snapshot keys: {sorted(missing)}")
        if req_int(data["version"], "version", 1, SNAPSHOT_VERSION) != SNAPSHOT_VERSION:
            raise ValueError("unsupported snapshot version")
        capacity = req_int(data["capacity"], "capacity", 2, 12)
        max_depth = req_int(data["max_depth"], "max_depth", 1, capacity)
        summary_limit = req_int(data["summary_limit"], "summary_limit", 1, 4096)
        markers = self._norm_markers(data["sensitive_keys"])
        seq = req_int(data["seq"], "seq", 0, 10**15)

        subgoals = self._parse_subgoals(data["subgoals"], capacity, max_depth, seq, markers)
        steps = self._parse_steps(data["steps"], capacity, summary_limit, seq)
        events = self._parse_events(data.get("eviction_events", []), seq)
        all_seqs = [s.seq for s in subgoals] + [s.seq for s in steps] + [e.seq for e in events]
        if len(set(all_seqs)) != len(all_seqs):
            raise ValueError("duplicate seq across snapshot records")
        return capacity, max_depth, summary_limit, markers, seq, subgoals, steps, events

    def _parse_subgoals(self, raw: Any, capacity: int, max_depth: int,
                        seq_max: int, markers: tuple[str, ...]) -> list[Subgoal]:
        if not isinstance(raw, list) or len(raw) > max_depth:
            raise ValueError("subgoals must be a list within max_depth")
        out: list[Subgoal] = []
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("subgoal item must be dict")
            allowed = {"title", "meta", "seq", "pinned", "created_at"}
            if set(item) - allowed or allowed - set(item):
                raise ValueError("subgoal keys must be exactly " + str(sorted(allowed)))
            title = req_str(item["title"], "subgoal.title", _MAX_TITLE)
            if not isinstance(item["meta"], dict):
                raise ValueError("subgoal.meta must be dict")
            meta: dict[str, Any] = {}
            for k, v in item["meta"].items():
                req_str(k, "subgoal.meta key", _MAX_TITLE)
                if is_sensitive_key(k, markers):
                    raise ValueError(f"sensitive meta key in snapshot: {k!r}")
                nested_hit = find_sensitive_key(v, markers)
                if nested_hit is not None:
                    raise ValueError(f"sensitive nested meta key in snapshot: {nested_hit!r}")
                meta[k] = req_json_value(v, f"subgoal.meta[{k!r}]")
            out.append(Subgoal(title=title, meta=meta,
                               seq=req_int(item["seq"], "subgoal.seq", 1, seq_max),
                               pinned=req_bool(item["pinned"], "subgoal.pinned"),
                               created_at=req_finite(item["created_at"], "subgoal.created_at")))
        seqs = [s.seq for s in out]
        if seqs != sorted(seqs):
            raise ValueError("subgoal seq must be strictly increasing (bottom->top)")
        return out

    def _parse_steps(self, raw: Any, capacity: int, summary_limit: int,
                     seq_max: int) -> deque[StepRecord]:
        if not isinstance(raw, list) or len(raw) > capacity:
            raise ValueError("steps must be a list within capacity")
        out: deque[StepRecord] = deque()
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("step item must be dict")
            allowed = {"action_type", "target_summary", "outcome", "state_digest",
                       "pinned", "seq", "created_at"}
            if set(item) - allowed or allowed - set(item):
                raise ValueError("step keys must be exactly " + str(sorted(allowed)))
            digest = item["state_digest"]
            if digest is not None:
                digest = req_str(digest, "step.state_digest", _MAX_DIGEST, allow_empty=True)
            summary = req_str(item["target_summary"], "step.target_summary",
                              summary_limit, allow_empty=True)
            out.append(StepRecord(
                action_type=req_str(item["action_type"], "step.action_type", _MAX_TITLE),
                target_summary=summary,
                outcome=req_str(item["outcome"], "step.outcome", 64, allow_empty=True),
                state_digest=digest,
                pinned=req_bool(item["pinned"], "step.pinned"),
                seq=req_int(item["seq"], "step.seq", 1, seq_max),
                created_at=req_finite(item["created_at"], "step.created_at")))
        seqs = [s.seq for s in out]
        if seqs != sorted(seqs):
            raise ValueError("step seq must be strictly increasing (old->new)")
        return out

    def _parse_events(self, raw: Any, seq_max: int) -> deque[EvictionEvent]:
        if not isinstance(raw, list) or len(raw) > _MAX_EVENTS:
            raise ValueError("eviction_events must be a list within limit")
        out: deque[EvictionEvent] = deque(maxlen=_MAX_EVENTS)
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("event item must be dict")
            allowed = {"kind", "reason", "title", "seq", "at", "pinned"}
            if set(item) - allowed or allowed - set(item):
                raise ValueError("event keys must be exactly " + str(sorted(allowed)))
            kind = req_str(item["kind"], "event.kind", 16)
            if kind not in ("step", "subgoal"):
                raise ValueError("event.kind must be 'step' or 'subgoal'")
            reason = req_str(item["reason"], "event.reason", 64)
            if reason not in ("capacity_nonpinned", "capacity_pinned_lru",
                              "depth_nonpinned", "depth_pinned_lru"):
                raise ValueError("unknown event.reason")
            out.append(EvictionEvent(
                kind=kind, reason=reason,
                title=req_str(item["title"], "event.title", 1_000_000, allow_empty=True),
                seq=req_int(item["seq"], "event.seq", 1, seq_max),
                at=req_finite(item["at"], "event.at"),
                pinned=req_bool(item["pinned"], "event.pinned")))
        return out
