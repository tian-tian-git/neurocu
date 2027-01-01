# -*- coding: utf-8 -*-
"""working_memory.retrieval —— 海马体式情景经验 EpisodicMemory（确定性检索）。

打分公式（全部确定性、无随机、无外部调用；最终 score ∈ [0, 1]）
----------------------------------------------------------------
设查询标签集合 Q（规范化去重）、经验标签集合 T：

1) 标签项 tag_score（IDF 风格加权重合度，权重和为 1）::

       idf(t)   = ln(1 + N / (1 + df(t)))          # N=库内经验数, df=含 t 的经验数
       tag_score = Σ_{t∈Q∩T} idf(t) / Σ_{t∈Q} idf(t)

   查询标签全不在库中（分母 0）时 tag_score = 0。常见标签权重低、罕见标签权重高，
   是 IDF 风格的加权 Jaccard（覆盖率形式，避免库规模稀释）。

2) 界面项 ui_score：query_ui_signature 与 trace.ui_signature 的 token 重合
   （tokenize：ASCII 词 + 中文 bigram），并叠加子串包含加成::

       ui_score = min(1.0, |Q∩U| / |Q| + 0.25 * [q_ui 是 u_ui 的子串或反之])

   任一侧为空则 ui_score = 0。

3) 目标项 goal_score = |tokens(q_goal) ∩ tokens(t_goal)| / |tokens(q_goal)|，
   查询 goal 为空则 0。

4) 基础相似度 base = 0.50*tag_score + 0.30*ui_score + 0.20*goal_score ∈ [0,1]。

5) 成败调制 outcome_mod（sat(n) = n/(n+2) ∈ [0,1) 饱和函数）::

       success: 1.00 + 0.10*sat(success_count) - 0.50*sat(fail_count)   ∈ [0.50, 1.10]
       partial: 0.90 + 0.05*sat(success_count) - 0.10*sat(fail_count)   ∈ [0.80, 0.95]
       failure: 0.75 + 0.25*sat(success_count) - 0.20*sat(fail_count)   ∈ [0.55, 1.00]

   成功验证越多权重越高；复用失败越多权重越低——成功经验若反复复用失败
   （约 3 次起），权重会沉到新鲜 failure 教训基线 0.75 之下（坑如实下沉）；
   failure 教训后来被反复验证有效也会回升（最高可追平未验证的 success）。

6) 时间轻微衰减 recency = 0.95 + 0.05 * exp(-age_days / 30)，
   age_days = max(0, (now - created_at) / 86400)。时钟回拨（now < created_at）
   按 age=0 处理，保证非单调时间戳安全；now 由可注入的 clock 提供，默认 time.time。

最终::

    score = clamp(base * outcome_mod * recency, 0.0, 1.0)

caution 标志：outcome == 'failure' 或 fail_count > success_count 时为 True，
提示调用方 lesson 是「避坑教训」而非成功路径。

排序稳定性：score 降序（round 到 1e-9 后比较），同分按 trace id 字典序升序，
再按内部插入序兜底 —— 同输入重复运行结果 100% 一致。

record_feedback(trace_id, success)：success_count/fail_count 动态累加，
直接影响后续检索的 outcome_mod 与 caution（失败多的坑排序如实下沉）。
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Iterable, Sequence

from .types import (
    EpisodicTrace,
    RetrievedExperience,
    norm_tags,
    req_bool,
    req_finite,
    req_int,
    req_json_value,
    req_str,
    tokenize,
    truncate_summary,
)

__all__ = ["EpisodicMemory", "EPISODIC_SNAPSHOT_VERSION"]

EPISODIC_SNAPSHOT_VERSION = 1
_MAX_TRACES = 10_000
_MAX_ID = 256
_MAX_TEXT = 4096
_MAX_SIG = 4096
_MAX_TAGS = 64
_MAX_TAG_LEN = 128
_OUTCOMES = ("success", "failure", "partial")

_W_TAG, _W_UI, _W_GOAL = 0.50, 0.30, 0.20
_UI_SUBSTR_BONUS = 0.25
_RECENCY_FLOOR, _RECENCY_SPAN, _HALF_LIFE_DAYS = 0.95, 0.05, 30.0
_SAT_K = 2.0


def _sat(n: int) -> float:
    """饱和函数 n/(n+2)：计数越多边际影响越小，恒 ∈ [0,1)。"""
    return n / (n + _SAT_K)


class EpisodicMemory:
    """情景经验库：add_trace / retrieve / record_feedback / snapshot / restore。"""

    def __init__(self, clock: Callable[[], float] | None = None,
                 lesson_limit: int = 120) -> None:
        if clock is not None and not callable(clock):
            raise ValueError("clock must be callable or None")
        self._clock = clock if clock is not None else time.time
        self._lesson_limit = req_int(lesson_limit, "lesson_limit", 1, 4096)
        self._lock = threading.RLock()
        self._traces: dict[str, EpisodicTrace] = {}
        self._order: dict[str, int] = {}   # id -> 插入序（最终兜底排序键）
        self._insert_seq = 0

    # ------------------------------------------------------------------
    def add_trace(
        self,
        trace_id: str,
        context_tags: Iterable[str],
        ui_signature: str = "",
        goal: str = "",
        outcome: str = "success",
        lesson: str = "",
        created_at: float | None = None,
        success_count: int = 0,
        fail_count: int = 0,
    ) -> EpisodicTrace:
        """录入一条情景经验。id 重复抛 ValueError（不覆盖已有经验）。"""
        req_str(trace_id, "trace_id", _MAX_ID)
        req_str(ui_signature, "ui_signature", _MAX_SIG, allow_empty=True)
        req_str(goal, "goal", _MAX_TEXT, allow_empty=True)
        req_str(lesson, "lesson", _MAX_TEXT, allow_empty=True)
        if outcome not in _OUTCOMES:
            raise ValueError(f"outcome must be one of {_OUTCOMES}")
        tags = norm_tags(context_tags)
        if len(tags) > _MAX_TAGS or any(len(t) > _MAX_TAG_LEN for t in tags):
            raise ValueError("too many/too long context_tags")
        ts = req_finite(created_at if created_at is not None else self._clock(),
                        "created_at")
        sc = req_int(success_count, "success_count", 0, 10**9)
        fc = req_int(fail_count, "fail_count", 0, 10**9)
        with self._lock:
            if trace_id in self._traces:
                raise ValueError(f"duplicate trace id: {trace_id!r}")
            if len(self._traces) >= _MAX_TRACES:
                raise ValueError("episodic memory full")
            trace = EpisodicTrace(id=trace_id, context_tags=tags,
                                  ui_signature=ui_signature, goal=goal,
                                  outcome=outcome, lesson=lesson, created_at=ts,
                                  success_count=sc, fail_count=fc)
            self._traces[trace_id] = trace
            self._order[trace_id] = self._insert_seq
            self._insert_seq += 1
            return trace

    def get_trace(self, trace_id: str) -> EpisodicTrace | None:
        with self._lock:
            return self._traces.get(trace_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._traces)

    # ------------------------------------------------------------------
    def record_feedback(self, trace_id: str, success: bool) -> EpisodicTrace:
        """复用反馈：成功 +success_count，失败 +fail_count；影响后续排序与 caution。"""
        req_bool(success, "success")
        with self._lock:
            old = self._traces.get(trace_id)
            if old is None:
                raise KeyError(f"unknown trace id: {trace_id!r}")
            new = EpisodicTrace(
                id=old.id, context_tags=old.context_tags, ui_signature=old.ui_signature,
                goal=old.goal, outcome=old.outcome, lesson=old.lesson,
                created_at=old.created_at,
                success_count=old.success_count + (1 if success else 0),
                fail_count=old.fail_count + (0 if success else 1))
            self._traces[trace_id] = new
            return new

    # ------------------------------------------------------------------
    def retrieve(
        self,
        query_tags: Sequence[str],
        query_ui_signature: str = "",
        goal: str = "",
        top_k: int = 3,
        min_score: float = 0.15,
    ) -> list[RetrievedExperience]:
        """确定性打分检索（公式见模块 docstring）。同分按 id 字典序稳定排序。"""
        q_tags = norm_tags(query_tags, "query_tags")
        if len(q_tags) > _MAX_TAGS:
            raise ValueError("too many query tags")
        req_str(query_ui_signature, "query_ui_signature", _MAX_SIG, allow_empty=True)
        req_str(goal, "goal", _MAX_TEXT, allow_empty=True)
        req_int(top_k, "top_k", 0, 1000)
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) \
                or not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be a number in [0, 1]")
        if top_k == 0:
            return []
        q_ui_tokens = tokenize(query_ui_signature) if query_ui_signature else set()
        q_goal_tokens = tokenize(goal) if goal else set()
        now = req_finite(self._clock(), "clock()")
        with self._lock:
            traces = list(self._traces.values())
            n = len(traces)
            df: dict[str, int] = {}
            for tr in traces:
                for t in set(tr.context_tags):
                    df[t] = df.get(t, 0) + 1
            idf = {t: math.log(1.0 + n / (1.0 + c)) for t, c in df.items()}
            q_weight_sum = sum(idf.get(t, math.log(1.0 + n)) for t in q_tags)
            scored: list[tuple[float, str, int, EpisodicTrace, bool]] = []
            for tr in traces:
                # 1) IDF 风格标签覆盖率
                if q_tags and q_weight_sum > 0.0:
                    hit_w = sum(idf[t] for t in q_tags if t in tr.context_tags)
                    tag_score = hit_w / q_weight_sum
                else:
                    tag_score = 0.0
                # 2) UI token 重合 + 子串加成
                if q_ui_tokens and tr.ui_signature:
                    u_tokens = tokenize(tr.ui_signature)
                    overlap = len(q_ui_tokens & u_tokens) / len(q_ui_tokens)
                    substr = (query_ui_signature in tr.ui_signature
                              or tr.ui_signature in query_ui_signature)
                    ui_score = min(1.0, overlap + (_UI_SUBSTR_BONUS if substr else 0.0))
                else:
                    ui_score = 0.0
                # 3) goal token 覆盖率
                if q_goal_tokens and tr.goal:
                    goal_score = len(q_goal_tokens & tokenize(tr.goal)) / len(q_goal_tokens)
                else:
                    goal_score = 0.0
                base = _W_TAG * tag_score + _W_UI * ui_score + _W_GOAL * goal_score
                # 4) 成败调制（计数双向生效；反复复用失败可击穿新鲜教训基线，见 docstring）
                if tr.outcome == "success":
                    outcome_mod = 1.0 + 0.10 * _sat(tr.success_count) - 0.50 * _sat(tr.fail_count)
                elif tr.outcome == "partial":
                    outcome_mod = 0.90 + 0.05 * _sat(tr.success_count) - 0.10 * _sat(tr.fail_count)
                else:  # failure
                    outcome_mod = 0.75 + 0.25 * _sat(tr.success_count) - 0.20 * _sat(tr.fail_count)
                # 5) 轻微时间衰减（时钟回拨按 age=0）
                age_days = max(0.0, (now - tr.created_at) / 86400.0)
                recency = _RECENCY_FLOOR + _RECENCY_SPAN * math.exp(-age_days / _HALF_LIFE_DAYS)
                score = max(0.0, min(1.0, base * outcome_mod * recency))
                caution = tr.outcome == "failure" or tr.fail_count > tr.success_count
                if score >= min_score:
                    scored.append((round(score, 9), tr.id, self._order[tr.id], tr, caution))
            # 稳定排序：score 降序 → id 字典序升序 → 插入序（id 唯一，实际到 id 即定）
            scored.sort(key=lambda x: (-x[0], x[1], x[2]))
            return [
                RetrievedExperience(
                    trace_id=tr.id, score=sc, caution=caution,
                    lesson=truncate_summary(tr.lesson, self._lesson_limit),
                    outcome=tr.outcome, goal=tr.goal, context_tags=tr.context_tags,
                    ui_signature=tr.ui_signature,
                    success_count=tr.success_count, fail_count=tr.fail_count)
                for sc, _tid, _ins, tr, caution in scored[:top_k]
            ]

    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": EPISODIC_SNAPSHOT_VERSION,
                "lesson_limit": self._lesson_limit,
                "insert_seq": self._insert_seq,
                "traces": [
                    {"id": tr.id, "context_tags": list(tr.context_tags),
                     "ui_signature": tr.ui_signature, "goal": tr.goal,
                     "outcome": tr.outcome, "lesson": tr.lesson,
                     "created_at": tr.created_at,
                     "success_count": tr.success_count, "fail_count": tr.fail_count}
                    for tr in sorted(self._traces.values(),
                                     key=lambda t: self._order[t.id])
                ],
            }

    def restore(self, data: dict[str, Any]) -> None:
        """白名单校验后原子替换；坏数据抛 ValueError 且原状态不变。"""
        parsed = self._validate(data)
        with self._lock:
            self._lesson_limit, self._insert_seq, traces, order = parsed
            self._traces = traces
            self._order = order

    def _validate(self, data: Any):
        if not isinstance(data, dict):
            raise ValueError("episodic snapshot must be a dict")
        allowed = {"version", "lesson_limit", "insert_seq", "traces"}
        if set(data) - allowed or allowed - set(data):
            raise ValueError("episodic snapshot keys mismatch")
        if req_int(data["version"], "version", 1, EPISODIC_SNAPSHOT_VERSION) \
                != EPISODIC_SNAPSHOT_VERSION:
            raise ValueError("unsupported episodic snapshot version")
        lesson_limit = req_int(data["lesson_limit"], "lesson_limit", 1, 4096)
        raw = data["traces"]
        if not isinstance(raw, list) or len(raw) > _MAX_TRACES:
            raise ValueError("traces must be a list within limit")
        insert_seq = req_int(data["insert_seq"], "insert_seq", len(raw), 10**15)
        traces: dict[str, EpisodicTrace] = {}
        order: dict[str, int] = {}
        fields = {"id", "context_tags", "ui_signature", "goal", "outcome", "lesson",
                  "created_at", "success_count", "fail_count"}
        for i, item in enumerate(raw):
            if not isinstance(item, dict) or set(item) - fields or fields - set(item):
                raise ValueError(f"trace[{i}] keys mismatch")
            tid = req_str(item["id"], "trace.id", _MAX_ID)
            if tid in traces:
                raise ValueError(f"duplicate trace id in snapshot: {tid!r}")
            tags_raw = item["context_tags"]
            if not isinstance(tags_raw, list) or len(tags_raw) > _MAX_TAGS:
                raise ValueError("trace.context_tags must be a bounded list")
            tags = norm_tags(tags_raw, "trace.context_tags")
            if any(len(t) > _MAX_TAG_LEN for t in tags) or list(tags_raw) != list(tags):
                raise ValueError("trace.context_tags must be pre-normalized and unique")
            outcome = req_str(item["outcome"], "trace.outcome", 16)
            if outcome not in _OUTCOMES:
                raise ValueError("invalid trace.outcome")
            traces[tid] = EpisodicTrace(
                id=tid, context_tags=tags,
                ui_signature=req_str(item["ui_signature"], "trace.ui_signature",
                                     _MAX_SIG, allow_empty=True),
                goal=req_str(item["goal"], "trace.goal", _MAX_TEXT, allow_empty=True),
                outcome=outcome,
                lesson=req_str(item["lesson"], "trace.lesson", _MAX_TEXT, allow_empty=True),
                created_at=req_finite(item["created_at"], "trace.created_at"),
                success_count=req_int(item["success_count"], "trace.success_count", 0, 10**9),
                fail_count=req_int(item["fail_count"], "trace.fail_count", 0, 10**9))
            order[tid] = i
        return lesson_limit, insert_seq, traces, order
