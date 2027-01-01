# -*- coding: utf-8 -*-
"""可断点续跑的幂等 GUI 步骤事务执行器（纯标准库、自包含）。"""
from .engine import IdempotentExecutorWrapper, IdempotentTransactionRunner, MemoKey, ProbeError
from .executor_protocol import ExecutorProtocol
from .types import (
    CheckpointError,
    SlotResolutionError,
    StepSpec,
    TxContext,
    canonical_json,
    make_idempotency_key,
    resolve_slots,
)

__all__ = [
    "IdempotentTransactionRunner",
    "IdempotentExecutorWrapper",
    "ExecutorProtocol",
    "StepSpec",
    "TxContext",
    "MemoKey",
    "make_idempotency_key",
    "resolve_slots",
    "canonical_json",
    "SlotResolutionError",
    "CheckpointError",
    "ProbeError",
]
