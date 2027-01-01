# -*- coding: utf-8 -*-
"""working_memory —— NeuroCU R4.4 候选模块：前额叶工作记忆与情景经验检索。

仿生定位（与主树模块互补，不重复造轮子）：
- WorkingMemory：前额叶——容量受限（7±2）的当前子目标栈 + 最近动作-观察
  环形窗口 + 淘汰事件；输出慢脑用的紧凑上下文包。
- EpisodicMemory：海马体——按上下文相似度检索历史情景经验（成功路径 /
  避坑教训），record_feedback 让复用成败动态改变后续检索权重。

纯 Python 3.10+ 标准库；确定性；零网络 / 零外部模型调用；threading.RLock 线程安全。
"""
from __future__ import annotations

from .types import (
    DEFAULT_SENSITIVE_MARKERS,
    DEFAULT_SUMMARY_LIMIT,
    EpisodicTrace,
    EvictionEvent,
    RetrievedExperience,
    StepRecord,
    Subgoal,
    sanitize_meta,
    tokenize,
    truncate_summary,
)
from .store import WorkingMemory
from .retrieval import EpisodicMemory

__all__ = [
    "WorkingMemory",
    "EpisodicMemory",
    "Subgoal",
    "StepRecord",
    "EvictionEvent",
    "EpisodicTrace",
    "RetrievedExperience",
    "DEFAULT_SENSITIVE_MARKERS",
    "DEFAULT_SUMMARY_LIMIT",
    "sanitize_meta",
    "tokenize",
    "truncate_summary",
]

__version__ = "0.1.0"
