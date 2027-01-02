"""Offline deterministic budget and rate guard with two-phase reservations.

Core rules:
- Reserve before sending a request; commit real usage or release on failure.
- Admission budget check counts committed spend plus all non-expired active
  reservation estimates plus the incoming estimate, so concurrent threads
  cannot overspend the same remaining budget.
- Sliding 60-second windows (``now - t < 60.0``) count both committed requests
  and active reservations for RPM, and their token totals for TPM (conservative
  against concurrent bursts). Failed HTTP calls without usage are released
  without charging spend or tokens.
- Money math uses ``decimal.Decimal`` exclusively (via ``Decimal(str(v))``).
- Optional JSON persistence uses an atomic ``.tmp`` + ``os.replace`` write and a
  SHA-256 checksum over canonical payload JSON; any mismatch raises
  ``LedgerCorruptionError`` rather than resetting user spend to zero.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal, DecimalException, InvalidOperation, localcontext
from typing import Any, Callable, Iterator

__all__ = [
    "BudgetGuardError",
    "BudgetExceededError",
    "RateLimitExceededError",
    "LedgerCorruptionError",
    "BudgetGuardConfig",
    "BudgetGuard",
    "compute_cost_cny",
]

_COST_QUANT = Decimal("0.00000001")
_MILLION = Decimal(1_000_000)
_WINDOW_S = 60.0
_MAX_MONEY_DIGITS = 1000


def _digits_of(value: Decimal) -> int:
    return len(value.as_tuple().digits)


def _compute_cost_exact(
    input_tokens: int, output_tokens: int, input_price_per_m: Decimal, output_price_per_m: Decimal
) -> Decimal:
    """Exact (unquantized) cost with enough working precision for finite inputs."""
    digit_terms = [28]
    if input_price_per_m != 0 and input_tokens:
        digit_terms.append(len(str(input_tokens)) + _digits_of(input_price_per_m) + 8)
    if output_price_per_m != 0 and output_tokens:
        digit_terms.append(len(str(output_tokens)) + _digits_of(output_price_per_m) + 8)
    prec_needed = max(digit_terms)
    if prec_needed > _MAX_MONEY_DIGITS:
        raise ValueError("cost operands exceed supported magnitude/precision")
    with localcontext() as ctx:
        ctx.prec = prec_needed
        try:
            return (
                Decimal(input_tokens) * input_price_per_m
                + Decimal(output_tokens) * output_price_per_m
            ) / _MILLION
        except DecimalException as exc:
            raise ValueError(f"cost computation failed: {exc}") from None


def _quantize_cost(value: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError("cost must be a finite Decimal")
    if value == 0:
        return Decimal("0").quantize(_COST_QUANT)
    adjusted = value.adjusted()
    if adjusted > _MAX_MONEY_DIGITS or adjusted < -_MAX_MONEY_DIGITS * 4:
        raise ValueError("cost exceeds supported magnitude")
    prec = max(28, adjusted + 16, _digits_of(value) + 16)
    if prec > _MAX_MONEY_DIGITS:
        raise ValueError("cost exceeds supported magnitude")
    with localcontext() as ctx:
        ctx.prec = prec
        try:
            return value.quantize(_COST_QUANT)
        except DecimalException as exc:
            raise ValueError(f"cost out of supported range: {exc}") from None


def _add_exact(left: Decimal, right: Decimal) -> Decimal:
    if not right:
        return left
    if not left:
        return right
    top = max(left.adjusted(), right.adjusted())
    bottom = min(left.as_tuple().exponent, right.as_tuple().exponent)
    prec = max(28, _digits_of(left) + _digits_of(right) + 8)
    span = top - bottom + 8
    if span > _MAX_MONEY_DIGITS:
        prec = max(prec, _MAX_MONEY_DIGITS)
    else:
        prec = max(prec, span)
    if prec > _MAX_MONEY_DIGITS:
        prec = _MAX_MONEY_DIGITS
    with localcontext() as ctx:
        ctx.prec = prec
        try:
            return left + right
        except DecimalException as exc:
            raise ValueError(f"cost accumulation failed: {exc}") from None


class BudgetGuardError(Exception):
    """Base exception for budget guard failures."""


class BudgetExceededError(BudgetGuardError):
    """Raised when hard budget or token caps are exceeded (or latched tripped)."""

    def __init__(
        self,
        reason: str = "budget_exceeded",
        current_spend: str = "0",
        limit: str = "0",
    ) -> None:
        self.reason = str(reason)
        self.current_spend = str(current_spend)
        self.limit = str(limit)
        super().__init__(
            f"budget exceeded: reason={self.reason} "
            f"current_spend={self.current_spend} limit={self.limit}"
        )


class RateLimitExceededError(BudgetGuardError):
    """Raised when RPM, TPM, or in-flight concurrency limits are exceeded."""

    def __init__(
        self,
        window: str = "rpm",
        retry_after_s: float = 0.0,
        message: str | None = None,
    ) -> None:
        self.window = str(window)
        self.retry_after_s = float(retry_after_s)
        super().__init__(message or f"rate limit exceeded: window={self.window} retry_after_s={self.retry_after_s:.6f}")


class LedgerCorruptionError(BudgetGuardError):
    """Raised when the persisted ledger is malformed or its checksum mismatches."""


def _to_decimal(value: Any, name: str) -> Decimal:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a non-bool finite number")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise ValueError(f"{name} must be finite")
        try:
            dec = Decimal(str(value).strip())
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"{name} is not a valid decimal: {value!r}") from exc
    else:
        raise ValueError(f"{name} must be int, float, str, or Decimal")
    if not dec.is_finite():
        raise ValueError(f"{name} must be finite (no NaN/Infinity)")
    return dec


def _non_negative_price(value: Any, name: str) -> Decimal:
    dec = _to_decimal(value, name)
    if dec < 0:
        raise ValueError(f"{name} must be >= 0")
    return dec


def _validate_token_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (not bool)")
    return value


def compute_cost_cny(
    input_tokens: int,
    output_tokens: int,
    input_price_per_m: float | str | Decimal,
    output_price_per_m: float | str | Decimal,
) -> Decimal:
    """Compute cost in CNY quantized to 8 decimal places using Decimal math."""
    in_tok = _validate_token_count(input_tokens, "input_tokens")
    out_tok = _validate_token_count(output_tokens, "output_tokens")
    in_price = _non_negative_price(input_price_per_m, "input_price_per_m")
    out_price = _non_negative_price(output_price_per_m, "output_price_per_m")
    return _quantize_cost(_compute_cost_exact(in_tok, out_tok, in_price, out_price))


@dataclass(frozen=True)
class BudgetGuardConfig:
    """Immutable validated configuration for :class:`BudgetGuard`."""

    max_spend_cny: float | str | Decimal | None = 5.0
    max_total_tokens: int | None = None
    max_requests: int | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    max_in_flight: int = 4
    input_price_per_m: float | str | Decimal = 0
    output_price_per_m: float | str | Decimal = 0
    persist_path: str | None = None
    max_reservation_ttl_s: float = 300.0

    def __post_init__(self) -> None:
        if self.max_spend_cny is not None:
            object.__setattr__(
                self, "max_spend_cny", _non_negative_price(self.max_spend_cny, "max_spend_cny")
            )
        for field_name in ("max_total_tokens", "max_requests"):
            value = getattr(self, field_name)
            if value is not None:
                _validate_token_count(value, field_name)
        for field_name in ("rpm_limit", "tpm_limit"):
            value = getattr(self, field_name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{field_name} must be an integer >= 1 or None")
        if isinstance(self.max_in_flight, bool) or not isinstance(self.max_in_flight, int) or self.max_in_flight < 1:
            raise ValueError("max_in_flight must be an integer >= 1")
        object.__setattr__(
            self, "input_price_per_m", _non_negative_price(self.input_price_per_m, "input_price_per_m")
        )
        object.__setattr__(
            self, "output_price_per_m", _non_negative_price(self.output_price_per_m, "output_price_per_m")
        )
        if self.persist_path is not None:
            if not isinstance(self.persist_path, (str, os.PathLike)):
                raise ValueError("persist_path must be str or None")
            object.__setattr__(self, "persist_path", os.fspath(self.persist_path))
        if isinstance(self.max_reservation_ttl_s, bool):
            raise ValueError("max_reservation_ttl_s must be > 0 and finite")
        try:
            ttl = float(self.max_reservation_ttl_s)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_reservation_ttl_s must be numeric") from exc
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("max_reservation_ttl_s must be > 0 and finite")
        object.__setattr__(self, "max_reservation_ttl_s", ttl)


class BudgetGuard:
    """Thread-safe two-phase budget and rate limiter with RLock and persistence."""

    def __init__(
        self,
        config: BudgetGuardConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
        **config_kwargs: Any,
    ) -> None:
        if config is None:
            config = BudgetGuardConfig(**config_kwargs)
        elif not isinstance(config, BudgetGuardConfig):
            raise TypeError("config must be a BudgetGuardConfig instance")
        if config.persist_path is not None and (
            not isinstance(config.persist_path, str) or not config.persist_path.strip()
        ):
            raise ValueError("persist_path must be a non-empty path when provided")
        self.config = config
        self._clock = clock if clock is not None else time.time
        self._lock = threading.RLock()
        self._committed_spent = Decimal("0")
        self._spent_exact = Decimal("0")
        self._committed_tokens = 0
        self._committed_requests = 0
        self._tripped = False
        self._trip_reason = ""
        self._cooldown_until_s = 0.0
        self._expired_reservations = 0
        self._reservations: dict[str, dict[str, Any]] = {}
        self._window: list[tuple[float, int]] = []
        if config.persist_path is not None and os.path.exists(config.persist_path):
            self._load_from_disk()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _payload(self) -> dict[str, Any]:
        return {
            "version": 1,
            "committed_spent_cny": str(self._committed_spent),
            "committed_spent_exact_cny": str(self._spent_exact),
            "committed_tokens": self._committed_tokens,
            "committed_requests": self._committed_requests,
            "tripped": self._tripped,
            "trip_reason": self._trip_reason,
            "cooldown_until_s": self._cooldown_until_s,
            "expired_reservations": self._expired_reservations,
            "active_reservations": self._reservations,
            "window": [[t, tok] for (t, tok) in self._window],
        }

    @staticmethod
    def _digest(payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _persist(self) -> None:
        path = self.config.persist_path
        if path is None:
            return
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        payload = self._payload()
        doc = {"payload": payload, "sha256": self._digest(payload)}
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, allow_nan=False)
        os.replace(tmp_path, path)

    def _load_from_disk(self) -> None:
        path = self.config.persist_path
        assert path is not None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            if not isinstance(doc, dict) or not isinstance(doc.get("payload"), dict):
                raise LedgerCorruptionError("invalid ledger structure")
            payload = doc["payload"]
            digest = doc.get("sha256")
            if not isinstance(digest, str) or digest != self._digest(payload):
                raise LedgerCorruptionError("ledger checksum mismatch")
            if payload.get("version") != 1:
                raise LedgerCorruptionError("unsupported ledger version")
            spent = Decimal(str(payload["committed_spent_cny"]))
            if not spent.is_finite() or spent < 0:
                raise LedgerCorruptionError("invalid committed spend in ledger")
            exact_raw = payload.get("committed_spent_exact_cny", payload["committed_spent_cny"])
            exact_spent = Decimal(str(exact_raw))
            if not exact_spent.is_finite() or exact_spent < 0:
                raise LedgerCorruptionError("invalid committed exact spend in ledger")
            tokens = payload["committed_tokens"]
            requests = payload["committed_requests"]
            if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
                raise LedgerCorruptionError("invalid committed tokens in ledger")
            if isinstance(requests, bool) or not isinstance(requests, int) or requests < 0:
                raise LedgerCorruptionError("invalid committed requests in ledger")
            reservations = payload["active_reservations"]
            if not isinstance(reservations, dict):
                raise LedgerCorruptionError("invalid reservations in ledger")
            for rid, rec in reservations.items():
                if not isinstance(rid, str) or not isinstance(rec, dict):
                    raise LedgerCorruptionError("invalid reservation entry")
                Decimal(str(rec["est_cost_cny"]))
                float(rec["created_at"])
                int(rec["est_input_tokens"])
                int(rec["est_output_tokens"])
            window = payload["window"]
            if not isinstance(window, list):
                raise LedgerCorruptionError("invalid window list")
            parsed_window = [(float(t), int(tok)) for (t, tok) in window]
            tripped = payload["tripped"]
            if not isinstance(tripped, bool):
                raise LedgerCorruptionError("invalid tripped flag")
        except LedgerCorruptionError:
            raise
        except Exception as exc:
            raise LedgerCorruptionError(f"failed to load ledger: {exc}") from exc

        self._committed_spent = spent
        self._spent_exact = exact_spent
        self._committed_tokens = tokens
        self._committed_requests = requests
        self._tripped = tripped
        self._trip_reason = str(payload.get("trip_reason", ""))
        self._cooldown_until_s = float(payload.get("cooldown_until_s", 0.0))
        self._expired_reservations = int(payload.get("expired_reservations", 0))
        self._reservations = {rid: dict(rec) for rid, rec in reservations.items()}
        self._window = parsed_window

    # ------------------------------------------------------------------
    # Internal helpers (caller must hold self._lock)
    # ------------------------------------------------------------------
    def _now(self, now_s: float | None = None) -> float:
        if now_s is not None:
            if isinstance(now_s, bool):
                raise ValueError("now_s must be a finite number, not bool")
            try:
                v = float(now_s)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"now_s is not a finite number: {now_s!r}") from exc
            if not math.isfinite(v):
                raise ValueError("now_s must be finite (no NaN/Inf)")
            return v
        v = float(self._clock())
        if not math.isfinite(v):
            raise ValueError("clock returned non-finite now")
        return v

    def _cleanup(self, now: float, keep_id: str | None = None) -> bool:
        dirty = False
        kept_window = [(t, tok) for (t, tok) in self._window if (now - t) < _WINDOW_S]
        if len(kept_window) != len(self._window):
            self._window = kept_window
            dirty = True
        ttl = self.config.max_reservation_ttl_s
        expired_ids = [
            rid
            for rid, rec in self._reservations.items()
            if rid != keep_id and (now - float(rec["created_at"])) > ttl
        ]
        for rid in expired_ids:
            del self._reservations[rid]
            self._expired_reservations += 1
            dirty = True
        return dirty

    def _window_usage(self, now: float) -> tuple[int, int]:
        rpm_used = len(self._window)
        tpm_used = sum(tok for (_, tok) in self._window)
        for rec in self._reservations.values():
            if (now - float(rec["created_at"])) < _WINDOW_S:
                rpm_used += 1
                tpm_used += int(rec["est_input_tokens"]) + int(rec["est_output_tokens"])
        return rpm_used, tpm_used

    def _window_retry_after(self, now: float) -> float:
        timestamps = [t for (t, _) in self._window if (now - t) < _WINDOW_S]
        timestamps.extend(
            float(rec["created_at"])
            for rec in self._reservations.values()
            if (now - float(rec["created_at"])) < _WINDOW_S
        )
        if not timestamps:
            return 0.0
        return max(0.0, _WINDOW_S - (now - min(timestamps)))

    def _active_est_cost(self) -> Decimal:
        active_est = Decimal("0")
        for r in self._reservations.values():
            active_est = _add_exact(active_est, Decimal(str(r["est_cost_cny"])))
        return active_est

    def _remaining_decimal(self) -> Decimal | None:
        if self.config.max_spend_cny is None:
            return None
        rem = _add_exact(self.config.max_spend_cny, -self._spent_exact)
        rem = _add_exact(rem, -self._active_est_cost())
        return rem if rem >= 0 else Decimal("0")

    def _admission_failure(
        self, now: float, est_in: int, est_out: int, est_cost: Decimal, max_cost_cny: Any = None
    ) -> tuple[str, str] | None:
        """Return (kind, detail) if admission fails, else None.

        kind is one of 'budget', 'rpm', 'tpm', 'in_flight'.
        """
        cfg = self.config
        if self._tripped:
            limit_s = str(cfg.max_spend_cny) if cfg.max_spend_cny is not None else "unlimited"
            return ("budget", f"tripped:{self._trip_reason or 'budget'}|{self._committed_spent}|{limit_s}")

        active_est_cost = self._active_est_cost()
        projected_spend = _add_exact(_add_exact(self._spent_exact, active_est_cost), est_cost)
        if cfg.max_spend_cny is not None and projected_spend > cfg.max_spend_cny:
            return ("budget", f"max_spend_cny|{projected_spend}|{cfg.max_spend_cny}")

        active_tokens = sum(
            int(r["est_input_tokens"]) + int(r["est_output_tokens"]) for r in self._reservations.values()
        )
        projected_tokens = self._committed_tokens + active_tokens + est_in + est_out
        if cfg.max_total_tokens is not None and projected_tokens > cfg.max_total_tokens:
            return ("budget_tokens", f"max_total_tokens|{projected_tokens}|{cfg.max_total_tokens}")

        if max_cost_cny is not None:
            cap = max_cost_cny if isinstance(max_cost_cny, Decimal) else _non_negative_price(max_cost_cny, "max_cost_cny")
            if est_cost > cap:
                return ("budget", f"max_cost_cny|{est_cost}|{cap}")

        if cfg.max_requests is not None:
            active_count = len(self._reservations)
            if self._committed_requests + active_count + 1 > cfg.max_requests:
                return ("budget_tokens", f"max_requests|{self._committed_requests + active_count + 1}|{cfg.max_requests}")

        if len(self._reservations) >= cfg.max_in_flight:
            return ("in_flight", "0.5")

        rpm_used, tpm_used = self._window_usage(now)
        if cfg.rpm_limit is not None and rpm_used + 1 > cfg.rpm_limit:
            return ("rpm", str(self._window_retry_after(now)))
        if cfg.tpm_limit is not None and tpm_used + est_in + est_out > cfg.tpm_limit:
            return ("tpm", str(self._window_retry_after(now)))
        return None

    @staticmethod
    def _raise_for_failure(failure: tuple[str, str]) -> None:
        kind, detail = failure
        parts = detail.split("|")
        if kind == "in_flight":
            raise RateLimitExceededError(window="in_flight", retry_after_s=0.5)
        if kind == "rpm":
            raise RateLimitExceededError(window="rpm", retry_after_s=float(parts[0]))
        if kind == "tpm":
            raise RateLimitExceededError(window="tpm", retry_after_s=float(parts[0]))
        raise BudgetExceededError(reason=parts[0], current_spend=parts[1], limit=parts[2])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reserve(
        self,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        tag: str = "",
        *,
        now_s: float | None = None,
    ) -> str:
        est_in = _validate_token_count(estimated_input_tokens, "estimated_input_tokens")
        est_out = _validate_token_count(estimated_output_tokens, "estimated_output_tokens")
        with self._lock:
            now = self._now(now_s)
            expired_dirty = self._cleanup(now)
            est_cost = _compute_cost_exact(
                est_in, est_out, self.config.input_price_per_m, self.config.output_price_per_m
            )
            failure = self._admission_failure(now, est_in, est_out, est_cost)
            if failure is not None:
                if expired_dirty:
                    self._persist()
                self._raise_for_failure(failure)
            rid = uuid.uuid4().hex
            self._reservations[rid] = {
                "reservation_id": rid,
                "created_at": now,
                "est_input_tokens": est_in,
                "est_output_tokens": est_out,
                "est_cost_cny": str(est_cost),
                "tag": str(tag or ""),
            }
            try:
                self._persist()
            except BaseException:
                self._reservations.pop(rid, None)
                raise
            return rid

    def commit(
        self,
        reservation_id: str,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_cny: float | str | Decimal | None = None,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            now = self._now(now_s)
            rec = self._reservations.get(reservation_id)
            if rec is None:
                raise BudgetGuardError("unknown_or_closed_reservation")
            estimated_usage = input_tokens is None or output_tokens is None
            in_tok = int(rec["est_input_tokens"]) if input_tokens is None else _validate_token_count(input_tokens, "input_tokens")
            out_tok = int(rec["est_output_tokens"]) if output_tokens is None else _validate_token_count(output_tokens, "output_tokens")
            if cost_cny is not None:
                raw_cost = _non_negative_price(cost_cny, "cost_cny")
                cost = _quantize_cost(raw_cost)
            else:
                raw_cost = _compute_cost_exact(
                    in_tok, out_tok, self.config.input_price_per_m, self.config.output_price_per_m
                )
                cost = _quantize_cost(raw_cost)
            new_spent_exact = _add_exact(self._spent_exact, raw_cost)
            new_spent_display = _quantize_cost(new_spent_exact)

            self._cleanup(now, keep_id=reservation_id)
            del self._reservations[reservation_id]

            self._spent_exact = new_spent_exact
            self._committed_spent = new_spent_display
            self._committed_tokens += in_tok + out_tok
            self._committed_requests += 1
            self._window.append((now, in_tok + out_tok))

            cfg = self.config
            if cfg.max_spend_cny is not None and self._spent_exact > cfg.max_spend_cny:
                self._tripped = True
                self._trip_reason = "max_spend_cny"
                self._cooldown_until_s = now
            if cfg.max_total_tokens is not None and self._committed_tokens > cfg.max_total_tokens:
                self._tripped = True
                self._trip_reason = self._trip_reason or "max_total_tokens"
                self._cooldown_until_s = now
            if cfg.max_requests is not None and self._committed_requests > cfg.max_requests:
                self._tripped = True
                self._trip_reason = self._trip_reason or "max_requests"
                self._cooldown_until_s = now

            self._persist()
            remaining = self._remaining_decimal()
            return {
                "reservation_id": reservation_id,
                "cost_cny": float(cost),
                "cost_cny_exact": f"{cost:.8f}",
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
                "usage_source": "estimated_reservation" if estimated_usage else "actual",
                "total_spent_cny": float(self._committed_spent),
                "total_spent_cny_exact": str(self._committed_spent),
                "remaining_cny": float(remaining) if remaining is not None else None,
                "committed_tokens": self._committed_tokens,
                "committed_requests": self._committed_requests,
                "tripped": self._tripped,
            }

    def release(self, reservation_id: str, *, reason: str = "") -> bool:
        """Release a reservation without charging spend/tokens. False if unknown."""
        del reason  # documented reason hook; release never bills
        with self._lock:
            now = self._now()
            dirty = self._cleanup(now, keep_id=reservation_id)
            rec = self._reservations.pop(reservation_id, None)
            if rec is None:
                if dirty:
                    self._persist()
                return False
            self._persist()
            return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self._now()
            if self._cleanup(now):
                self._persist()
            rpm_used, tpm_used = self._window_usage(now)
            remaining = self._remaining_decimal()
            spent_str = str(self._committed_spent)
            return {
                "committed_spent_cny": spent_str,
                "committed_spent_cny_float": float(self._committed_spent),
                "committed_tokens": self._committed_tokens,
                "committed_requests": self._committed_requests,
                "active_reservations": len(self._reservations),
                "rpm_used": rpm_used,
                "tpm_used": tpm_used,
                "tripped": self._tripped,
                "trip_reason": self._trip_reason,
                "cooldown_until_s": float(self._cooldown_until_s),
                "expired_reservations": self._expired_reservations,
                "max_spend_cny": str(self.config.max_spend_cny) if self.config.max_spend_cny is not None else None,
                "remaining_cny": float(remaining) if remaining is not None else None,
            }

    def can_afford(
        self,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        max_cost_cny: float | str | Decimal | None = None,
    ) -> dict[str, Any]:
        est_in = _validate_token_count(estimated_input_tokens, "estimated_input_tokens")
        est_out = _validate_token_count(estimated_output_tokens, "estimated_output_tokens")
        cap = None if max_cost_cny is None else _non_negative_price(max_cost_cny, "max_cost_cny")
        with self._lock:
            now = self._now()
            dirty = self._cleanup(now)
            est_exact = _compute_cost_exact(
                est_in, est_out, self.config.input_price_per_m, self.config.output_price_per_m
            )
            est_display = _quantize_cost(est_exact)
            failure = self._admission_failure(now, est_in, est_out, est_exact, max_cost_cny=cap)
            if dirty:
                self._persist()
            if failure is None:
                return {"allowed": True, "reason": "ok", "estimated_cost_cny": str(est_display)}
            kind, detail = failure
            reason = detail.split("|")[0] if kind == "budget" else (kind if kind != "budget_tokens" else detail.split("|")[0])
            if kind in ("rpm", "tpm", "in_flight"):
                reason = f"{kind}_limit"
            return {"allowed": False, "reason": reason, "estimated_cost_cny": str(est_display)}

    def reset_session(self) -> None:
        with self._lock:
            self._committed_spent = Decimal("0")
            self._spent_exact = Decimal("0")
            self._committed_tokens = 0
            self._committed_requests = 0
            self._tripped = False
            self._trip_reason = ""
            self._cooldown_until_s = 0.0
            self._expired_reservations = 0
            self._reservations.clear()
            self._window.clear()
            self._persist()

    @contextlib.contextmanager
    def track(
        self,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        tag: str = "",
    ) -> Iterator[dict[str, Any]]:
        rid = self.reserve(estimated_input_tokens, estimated_output_tokens, tag=tag)
        handle: dict[str, Any] = {
            "reservation_id": rid,
            "input_tokens": None,
            "output_tokens": None,
            "cost_cny": None,
            "commit_result": None,
        }
        try:
            yield handle
        except BaseException:
            self.release(rid, reason="exception_in_track")
            raise
        try:
            handle["commit_result"] = self.commit(
                rid,
                input_tokens=handle.get("input_tokens"),
                output_tokens=handle.get("output_tokens"),
                cost_cny=handle.get("cost_cny"),
            )
        except BaseException:
            self.release(rid, reason="commit_error_in_track")
            raise
