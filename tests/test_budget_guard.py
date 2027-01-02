"""Deterministic offline tests for neurocu.budget_guard."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import pytest

from neurocu.budget_guard import (
    BudgetExceededError,
    BudgetGuard,
    BudgetGuardConfig,
    BudgetGuardError,
    LedgerCorruptionError,
    RateLimitExceededError,
    compute_cost_cny,
)


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)


def make_guard(**kwargs) -> BudgetGuard:
    clock = kwargs.pop("clock", None)
    return BudgetGuard(BudgetGuardConfig(**kwargs), clock=clock)


# ---------------------------------------------------------------------------
# 1. Configuration validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_spend_cny": -1},
        {"max_spend_cny": -0.0001},
        {"max_spend_cny": True},
        {"max_spend_cny": False},
        {"max_spend_cny": float("nan")},
        {"max_spend_cny": float("inf")},
        {"max_spend_cny": "-inf"},
        {"max_spend_cny": "not-a-number"},
        {"max_total_tokens": -1},
        {"max_total_tokens": True},
        {"max_total_tokens": 1.5},
        {"max_requests": -1},
        {"max_requests": False},
        {"rpm_limit": 0},
        {"rpm_limit": -3},
        {"rpm_limit": True},
        {"tpm_limit": 0},
        {"tpm_limit": -10},
        {"tpm_limit": False},
        {"max_in_flight": 0},
        {"max_in_flight": -2},
        {"max_in_flight": True},
        {"input_price_per_m": -0.01},
        {"input_price_per_m": float("nan")},
        {"input_price_per_m": float("inf")},
        {"input_price_per_m": True},
        {"output_price_per_m": -1},
        {"output_price_per_m": float("nan")},
        {"output_price_per_m": "NaN"},
        {"max_reservation_ttl_s": 0},
        {"max_reservation_ttl_s": -5.0},
        {"max_reservation_ttl_s": float("inf")},
        {"max_reservation_ttl_s": float("nan")},
        {"max_reservation_ttl_s": True},
    ],
)
def test_config_invalid_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        BudgetGuardConfig(**kwargs)


def test_config_defaults_and_valid_boundaries():
    cfg = BudgetGuardConfig(max_spend_cny=0, max_total_tokens=0, max_requests=0, rpm_limit=1, tpm_limit=1)
    assert cfg.max_spend_cny == Decimal("0")
    assert cfg.input_price_per_m == Decimal("0")
    assert cfg.max_in_flight == 4
    none_cfg = BudgetGuardConfig(max_spend_cny=None, max_total_tokens=None, rpm_limit=None)
    assert none_cfg.max_spend_cny is None


def test_config_is_frozen():
    cfg = BudgetGuardConfig()
    with pytest.raises(Exception):
        cfg.max_spend_cny = Decimal("10")


# ---------------------------------------------------------------------------
# 2. Exact decimal cost computation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "in_tok,out_tok,in_p,out_p,expected",
    [
        (1_000_000, 0, "4.4", "17.6", "4.40000000"),
        (0, 1_000_000, "4.4", "17.6", "17.60000000"),
        (500_000, 250_000, "4.4", "17.6", "6.60000000"),
        (1, 1, "4.4", "17.6", "0.00002200"),
        (0, 0, "4.4", "17.6", "0E-8"),
    ],
)
def test_compute_cost_cny_exact(in_tok, out_tok, in_p, out_p, expected):
    assert compute_cost_cny(in_tok, out_tok, in_p, out_p) == Decimal(expected)


def test_compute_cost_cny_avoids_float_pollution():
    # 0.1 + 0.2 style float representation artifacts must not pollute cost
    c = compute_cost_cny(1_000_000, 1_000_000, 0.1, 0.2)
    assert c == Decimal("0.30000000")
    # 3 tokens at 0.1 per million -> exact decimal 0.0000003 (7 dp) -> 8 dp quantize
    c2 = compute_cost_cny(3, 0, 0.1, 0)
    assert c2 == Decimal("0.00000030")


def test_100_accumulations_no_float_drift():
    guard = make_guard(
        max_spend_cny=None,
        input_price_per_m="4.4",
        output_price_per_m="17.6",
        max_in_flight=10,
    )
    expected_total = Decimal("0")
    unit = compute_cost_cny(1234, 567, "4.4", "17.6")
    for _ in range(100):
        rid = guard.reserve(1234, 567)
        res = guard.commit(rid, input_tokens=1234, output_tokens=567)
        expected_total += unit
        assert res["total_spent_cny_exact"] == str(expected_total)
    snap = guard.snapshot()
    assert snap["committed_spent_cny"] == str(expected_total)
    # float accumulation for comparison drifts away from exact decimal string
    float_sum = 0.0
    for _ in range(100):
        float_sum += float(unit)
    assert Decimal(str(float_sum)) != expected_total


@pytest.mark.parametrize(
    "args",
    [
        (-1, 0, 4.4, 17.6),
        (0, -1, 4.4, 17.6),
        (True, 0, 4.4, 17.6),
        (0, 0, -1, 4.4),
        (0, 0, 4.4, float("nan")),
    ],
)
def test_compute_cost_cny_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        compute_cost_cny(*args)


# ---------------------------------------------------------------------------
# 3. Reserve -> commit / release lifecycle
# ---------------------------------------------------------------------------
def test_release_does_not_charge_and_repeat_release_false():
    g = make_guard(max_spend_cny=10, input_price_per_m=10, output_price_per_m=20)
    rid = g.reserve(1000, 1000)
    assert g.release(rid, reason="http_500") is True
    assert g.release(rid, reason="again") is False
    s = g.snapshot()
    assert s["committed_requests"] == 0
    assert s["committed_tokens"] == 0
    assert Decimal(s["committed_spent_cny"]) == Decimal("0")
    assert s["active_reservations"] == 0


def test_double_commit_raises_without_double_billing():
    g = make_guard(max_spend_cny=10, input_price_per_m="4.4", output_price_per_m="17.6")
    rid = g.reserve(100, 100)
    r1 = g.commit(rid, input_tokens=100, output_tokens=100)
    with pytest.raises(BudgetGuardError, match="unknown_or_closed_reservation"):
        g.commit(rid, input_tokens=100, output_tokens=100)
    assert g.snapshot()["committed_requests"] == 1
    assert g.snapshot()["committed_spent_cny"] == r1["total_spent_cny_exact"]


def test_unknown_reservation_raises_or_returns_false():
    g = make_guard()
    with pytest.raises(BudgetGuardError, match="unknown_or_closed_reservation"):
        g.commit("nonexistent-rid")
    assert g.release("nonexistent-rid") is False


def test_commit_uses_estimated_tokens_when_omitted():
    g = make_guard(input_price_per_m="4.4", output_price_per_m="17.6")
    rid = g.reserve(2000, 3000)
    res = g.commit(rid)
    assert res["usage_source"] == "estimated_reservation"
    assert res["input_tokens"] == 2000 and res["output_tokens"] == 3000
    assert res["cost_cny_exact"] == f"{compute_cost_cny(2000, 3000, '4.4', '17.6'):.8f}"


def test_commit_explicit_cost_overrides_formula_and_supports_higher_actual():
    g = make_guard(input_price_per_m=1, output_price_per_m=1, max_spend_cny=1)
    rid = g.reserve(1000, 1000)
    res = g.commit(rid, input_tokens=5000, output_tokens=5000, cost_cny="0.123456789")
    assert res["cost_cny_exact"] == "0.12345679"  # quantized to 8 dp
    assert res["input_tokens"] == 5000
    assert isinstance(res["cost_cny"], float)


@pytest.mark.parametrize(
    "kwargs",
    [{"input_tokens": -1}, {"output_tokens": True}, {"cost_cny": -0.1}, {"cost_cny": float("inf")}],
)
def test_commit_rejects_invalid_usage_args(kwargs):
    g = make_guard()
    rid = g.reserve(10, 10)
    with pytest.raises(ValueError):
        g.commit(rid, **kwargs)


def test_zero_budget_free_local_model_allowed_paid_rejected():
    free = make_guard(max_spend_cny=0, input_price_per_m=0, output_price_per_m=0)
    rid = free.reserve(1000, 1000)
    res = free.commit(rid, input_tokens=1000, output_tokens=1000)
    assert res["tripped"] is False and res["total_spent_cny"] == 0.0

    paid = make_guard(max_spend_cny=0, input_price_per_m=1, output_price_per_m=1)
    with pytest.raises(BudgetExceededError):
        paid.reserve(1000, 0)


# ---------------------------------------------------------------------------
# 4. Budget admission, tripping latch, reset_session
# ---------------------------------------------------------------------------
def test_exact_limit_passes_and_exceeding_by_tiny_amount_rejected():
    price = "1"  # 1000 tokens at 1 CNY per million = 0.001 CNY
    g = make_guard(max_spend_cny="0.01", input_price_per_m=price, output_price_per_m=price)
    r1 = g.reserve(1000, 0)
    g.commit(r1, input_tokens=1000, output_tokens=0)
    r2 = g.reserve(9000, 0)  # total 0.01 exact
    res = g.commit(r2, input_tokens=9000, output_tokens=0)
    assert Decimal(res["total_spent_cny_exact"]) == Decimal("0.01")
    assert res["tripped"] is False
    with pytest.raises(BudgetExceededError) as ei:
        g.reserve(1, 0)  # exceeds by tiny cost
    assert isinstance(ei.value.reason, str)
    assert isinstance(ei.value.current_spend, str)
    assert isinstance(ei.value.limit, str)
    assert ei.value.limit == "0.01"


def test_overrun_on_commit_records_real_spend_and_latches_trip():
    # Pre-commit estimate uses default price 0 unless configured; configure tiny price,
    # then commit with an explicit higher real cost_cny to simulate unestimated billing.
    g = make_guard(max_spend_cny="0.01", input_price_per_m=0, output_price_per_m=0)
    rid = g.reserve(100, 100)
    res = g.commit(rid, input_tokens=100, output_tokens=100, cost_cny="0.05")
    assert res["tripped"] is True
    assert res["total_spent_cny_exact"].startswith("0.05")
    snap = g.snapshot()
    assert snap["tripped"] is True and snap["trip_reason"] == "max_spend_cny"
    # Even a 0-cost free estimate is blocked after trip latches
    for _ in range(3):
        with pytest.raises(BudgetExceededError) as ei:
            g.reserve(0, 0)
        assert "tripped" in ei.value.reason
    afford = g.can_afford(0, 0)
    assert afford["allowed"] is False
    # Release and unrelated operations still work while tripped
    assert g.reset_session() is None
    s2 = g.snapshot()
    assert s2["tripped"] is False and s2["committed_requests"] == 0
    assert Decimal(s2["committed_spent_cny"]) == Decimal("0")
    rid2 = g.reserve(0, 0)
    assert g.release(rid2) is True


def test_active_reservations_count_toward_budget_before_commit():
    g = make_guard(max_spend_cny="0.003", input_price_per_m=1, output_price_per_m=0)
    r1 = g.reserve(1000, 0)  # 0.001 held
    r2 = g.reserve(1000, 0)  # 0.002 held
    with pytest.raises(BudgetExceededError):
        g.reserve(2000, 0)  # 0.001 + 0.002 + 0.002 = 0.005 > 0.003
    g.release(r2)
    assert g.can_afford(2000, 0)["allowed"] is True
    g.release(r1)


def test_max_total_tokens_and_max_requests_enforced():
    gt = make_guard(max_spend_cny=None, max_total_tokens=1500, input_price_per_m=0, output_price_per_m=0)
    r1 = gt.reserve(1000, 0)
    with pytest.raises(BudgetExceededError) as e1:
        gt.reserve(600, 0)
    assert e1.value.reason == "max_total_tokens"
    gt.commit(r1, input_tokens=1000, output_tokens=600)
    assert gt.snapshot()["tripped"] is True

    gr = make_guard(max_requests=2, max_spend_cny=None)
    a = gr.reserve(1, 1)
    b = gr.reserve(1, 1)
    with pytest.raises(BudgetExceededError):
        gr.reserve(1, 1)
    gr.commit(a)
    gr.commit(b)
    assert gr.snapshot()["committed_requests"] == 2


def test_can_afford_pure_check_no_reservation_created():
    g = make_guard(max_spend_cny="0.001", input_price_per_m=1, output_price_per_m=1)
    before = g.snapshot()
    ok = g.can_afford(500, 500)
    assert ok["allowed"] is True and ok["estimated_cost_cny"] == "0.00100000"
    assert g.snapshot()["active_reservations"] == before["active_reservations"] == 0
    no = g.can_afford(600, 600)
    assert no["allowed"] is False and no["reason"]


# ---------------------------------------------------------------------------
# 5. Concurrency race safety
# ---------------------------------------------------------------------------
def test_concurrent_reserve_never_overspends_30_of_100():
    # 1000 input tokens at 1 CNY per million -> 0.001 CNY each; budget = 0.030
    cfg = BudgetGuardConfig(
        max_spend_cny="0.030",
        input_price_per_m="1",
        output_price_per_m="0",
        max_in_flight=100,
    )
    g = BudgetGuard(cfg)
    results = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(g.reserve, 1000, 0, "job") for _ in range(100)]
        for fut in futures:
            try:
                results.append(("ok", fut.result()))
            except BudgetExceededError as exc:
                results.append(("budget_err", exc))

    ok_ids = [rid for kind, rid in results if kind == "ok"]
    err_objs = [e for kind, e in results if kind == "budget_err"]
    assert len(ok_ids) == 30
    assert len(err_objs) == 70
    assert len(set(ok_ids)) == 30
    for err in err_objs:
        assert isinstance(err, BudgetExceededError)

    with ThreadPoolExecutor(max_workers=16) as pool:
        commits = list(pool.map(lambda rid: g.commit(rid, input_tokens=1000, output_tokens=0), ok_ids))
    assert g.snapshot()["committed_requests"] == 30
    assert Decimal(g.snapshot()["committed_spent_cny"]) == Decimal("0.03000000")
    assert sum(Decimal(c["cost_cny_exact"]) for c in commits) == Decimal("0.03")
    assert g.snapshot()["tripped"] is False  # exactly at limit, not over


def test_max_in_flight_enforced_under_concurrency():
    g = make_guard(max_spend_cny=None, max_in_flight=5, input_price_per_m=0, output_price_per_m=0)
    held = [g.reserve(10, 10) for _ in range(5)]
    with pytest.raises(RateLimitExceededError) as ei:
        g.reserve(10, 10)
    assert ei.value.window == "in_flight"
    assert ei.value.retry_after_s == pytest.approx(0.5)
    for rid in held:
        g.release(rid)
    rid_new = g.reserve(10, 10)
    assert g.release(rid_new)


def test_concurrent_track_commits_consistent():
    g = make_guard(max_spend_cny="10", input_price_per_m="1", output_price_per_m="1", max_in_flight=32)
    with ThreadPoolExecutor(max_workers=16) as pool:
        def work(_):
            with g.track(100, 100) as h:
                h["input_tokens"] = 100
                h["output_tokens"] = 50
            return True
        out = list(pool.map(work, range(200)))
    assert all(out)
    s = g.snapshot()
    assert s["committed_requests"] == 200
    assert s["committed_tokens"] == 30000
    assert Decimal(s["committed_spent_cny"]) == Decimal("0.03000000")


# ---------------------------------------------------------------------------
# 6. RPM sliding window
# ---------------------------------------------------------------------------
def test_rpm_limit_and_retry_after_and_60s_boundary():
    clock = FakeClock(5000.0)
    g = BudgetGuard(BudgetGuardConfig(rpm_limit=3, max_spend_cny=None), clock=clock)
    for i in range(3):
        rid = g.reserve(10, 10)
        g.commit(rid)
        clock.advance(1.0)  # now = 5003.0, timestamps at 5000, 5001, 5002

    with pytest.raises(RateLimitExceededError) as ei:
        g.reserve(10, 10)
    assert ei.value.window == "rpm"
    assert 0 < ei.value.retry_after_s <= 60.0
    assert ei.value.retry_after_s == pytest.approx(57.0)  # oldest at 5000 expires at 5060

    clock.advance(56.9)  # 59.9s since oldest -> still blocked
    assert g.snapshot()["rpm_used"] == 3
    with pytest.raises(RateLimitExceededError):
        g.reserve(10, 10)

    clock.advance(0.11)  # just past 60.0s since oldest -> expired (t - now < 60)
    assert g.snapshot()["rpm_used"] == 2
    rid_new = g.reserve(10, 10)
    g.commit(rid_new)
    assert g.snapshot()["rpm_used"] == 3


def test_rpm_counts_active_reservations_conservatively():
    clock = FakeClock(100.0)
    g = BudgetGuard(BudgetGuardConfig(rpm_limit=2, max_spend_cny=None), clock=clock)
    r1 = g.reserve(10, 10)
    r2 = g.reserve(10, 10)
    with pytest.raises(RateLimitExceededError) as ei:
        g.reserve(10, 10)
    assert ei.value.window == "rpm"
    # Releasing an uncommitted reservation frees the slot without committing
    assert g.release(r2) is True
    r3 = g.reserve(10, 10)
    assert g.release(r1) and g.release(r3)


# ---------------------------------------------------------------------------
# 7. TPM sliding window (reservations included, real usage replaces estimate)
# ---------------------------------------------------------------------------
def test_tpm_conservative_with_reservations_and_commit_replacement():
    clock = FakeClock(2000.0)
    g = BudgetGuard(BudgetGuardConfig(tpm_limit=1000, max_spend_cny=None), clock=clock)
    rid = g.reserve(600, 300)  # 900 est tokens active
    assert g.snapshot()["tpm_used"] == 900
    with pytest.raises(RateLimitExceededError) as ei:
        g.reserve(200, 0)  # 900 + 200 > 1000 even before commit
    assert ei.value.window == "tpm"
    assert 0 < ei.value.retry_after_s <= 60.0

    # Real usage is smaller than reservation estimate -> replaces reserved tokens
    res = g.commit(rid, input_tokens=100, output_tokens=100)
    assert res["total_tokens"] == 200
    assert g.snapshot()["tpm_used"] == 200

    rid2 = g.reserve(400, 400)  # 200 + 800 = 1000 exact allowed
    assert g.snapshot()["tpm_used"] == 1000
    with pytest.raises(RateLimitExceededError):
        g.reserve(1, 0)
    g.release(rid2)
    assert g.snapshot()["tpm_used"] == 200
    clock.advance(60.0)  # committed entry from t=2000 expires at exactly 60s
    assert g.snapshot()["tpm_used"] == 0


# ---------------------------------------------------------------------------
# 8. Zombie reservation TTL auto-recovery
# ---------------------------------------------------------------------------
def test_zombie_reservation_ttl_expiry_recovers_budget_and_in_flight():
    clock = FakeClock(10000.0)
    cfg = BudgetGuardConfig(
        max_spend_cny="0.01",
        input_price_per_m=1,
        output_price_per_m=0,
        max_in_flight=2,
        max_reservation_ttl_s=30.0,
    )
    g = BudgetGuard(cfg, clock=clock)
    z1 = g.reserve(5000, 0)  # 0.005 est
    z2 = g.reserve(5000, 0)  # 0.005 est -> budget and in_flight both saturated
    assert g.snapshot()["active_reservations"] == 2

    with pytest.raises(BudgetGuardError):
        g.reserve(1, 0)  # budget (and in_flight) saturated by active zombies

    clock.advance(31.0)  # > 30s TTL -> zombies reaped
    rid_new = g.reserve(5000, 0)
    s = g.snapshot()
    assert s["expired_reservations"] == 2
    assert s["active_reservations"] == 1
    # Expired zombie can no longer be committed (already reaped)
    with pytest.raises(BudgetGuardError, match="unknown_or_closed_reservation"):
        g.commit(z1)
    assert z2 != z1 and rid_new not in (z1, z2)
    g.commit(rid_new, input_tokens=5000, output_tokens=0)
    assert Decimal(g.snapshot()["committed_spent_cny"]) == Decimal("0.00500000")


# ---------------------------------------------------------------------------
# 9. track context manager
# ---------------------------------------------------------------------------
def test_track_normal_commit_with_handle_values():
    g = make_guard(max_spend_cny=1, input_price_per_m="4.4", output_price_per_m="17.6")
    with g.track(1000, 1000, tag="ctx") as handle:
        handle["input_tokens"] = 2000
        handle["output_tokens"] = 500
    res = handle["commit_result"]
    assert res is not None and res["usage_source"] == "actual"
    assert res["input_tokens"] == 2000 and res["output_tokens"] == 500
    assert g.snapshot()["committed_requests"] == 1
    assert g.snapshot()["active_reservations"] == 0


def test_track_normal_defaults_to_estimated_usage():
    g = make_guard(input_price_per_m="4.4", output_price_per_m="17.6")
    with g.track(123, 456, tag="est") as handle:
        pass
    assert handle["commit_result"]["usage_source"] == "estimated_reservation"
    assert handle["commit_result"]["input_tokens"] == 123


def test_track_exception_releases_reservation_and_reraises_original():
    g = make_guard(max_spend_cny=1, input_price_per_m=10, output_price_per_m=10)
    sentinel = ValueError("boom-custom-message")
    with pytest.raises(ValueError) as ei:
        with g.track(1000, 1000, tag="boom"):
            raise sentinel
    assert ei.value is sentinel
    s = g.snapshot()
    assert s["committed_requests"] == 0
    assert s["active_reservations"] == 0
    assert Decimal(s["committed_spent_cny"]) == Decimal("0")
    assert s["rpm_used"] == 0 and s["tpm_used"] == 0
    # Budget fully available after release
    assert g.can_afford(1000, 1000)["allowed"] is True


# ---------------------------------------------------------------------------
# 10. Persistence, tamper detection, JSON serializability
# ---------------------------------------------------------------------------
def test_persistence_reload_restores_spend_and_tripped(tmp_path):
    p = tmp_path / "ledger_a.json"
    clock = FakeClock(700.0)
    cfg = BudgetGuardConfig(
        max_spend_cny="0.01",
        input_price_per_m=0,
        output_price_per_m=0,
        persist_path=str(p),
    )
    g1 = BudgetGuard(cfg, clock=clock)
    r1 = g1.reserve(100, 50, tag="persisted-open")
    r2 = g1.reserve(200, 50)
    g1.commit(r2, input_tokens=200, output_tokens=50, cost_cny="0.02")
    assert g1.snapshot()["tripped"] is True
    assert p.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    g2 = BudgetGuard(cfg, clock=clock)
    s = g2.snapshot()
    assert s["tripped"] is True
    assert s["committed_requests"] == 1
    assert Decimal(s["committed_spent_cny"]) == Decimal("0.02")
    assert s["active_reservations"] == 1
    with pytest.raises(BudgetExceededError):
        g2.reserve(1, 1)
    # Open reservation survived reload and can be settled
    res = g2.commit(r1, input_tokens=100, output_tokens=50, cost_cny="0.001")
    assert res["committed_requests"] == 2

    g2.reset_session()
    g3 = BudgetGuard(cfg, clock=clock)
    assert g3.snapshot()["tripped"] is False
    assert g3.snapshot()["committed_requests"] == 0
    assert g3.snapshot()["active_reservations"] == 0


def test_persistence_tamper_byte_or_number_raises_and_preserves_file(tmp_path):
    p = tmp_path / "ledger_tamper.json"
    cfg = BudgetGuardConfig(max_spend_cny=5.0, input_price_per_m=1, persist_path=str(p))
    g = BudgetGuard(cfg)
    rid = g.reserve(1000, 0)
    g.commit(rid, input_tokens=1000, output_tokens=0)
    original = p.read_bytes()
    text = original.decode("utf-8")
    assert '"0.00100000"' in text

    # Tamper one digit in the JSON payload
    tampered = text.replace('"0.00100000"', '"0.00900000"', 1).encode("utf-8")
    p.write_bytes(tampered)
    with pytest.raises(LedgerCorruptionError):
        BudgetGuard(cfg)
    assert p.read_bytes() == tampered  # never silently cleared/overwritten

    # Tamper structural JSON validity
    p.write_bytes(b"{broken json")
    with pytest.raises(LedgerCorruptionError):
        BudgetGuard(cfg)

    # Tamper sha256 field only
    doc = json.loads(original.decode("utf-8"))
    doc["sha256"] = "0" * 64
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(LedgerCorruptionError):
        BudgetGuard(cfg)


def test_snapshot_and_commit_json_serializable_strict():
    g = make_guard(max_spend_cny=None, max_total_tokens=None)
    rid = g.reserve(10, 20)
    json.dumps(g.snapshot(), allow_nan=False)
    res = g.commit(rid)
    json.dumps(res, allow_nan=False)
    json.dumps(g.can_afford(10, 20), allow_nan=False)
    json.dumps(g.snapshot(), allow_nan=False)

    g2 = make_guard(max_spend_cny=1)
    json.dumps(g2.snapshot(), allow_nan=False)


# ---------------------------------------------------------------------------
# Additional boundary, lifecycle, and persistence coverage
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"persist_path": 123},
        {"persist_path": ""},
    ],
)
def test_config_persist_path_type_validation(kwargs):
    if kwargs["persist_path"] == "":
        # empty string is a str, accepted by type check
        assert BudgetGuardConfig(persist_path="").persist_path == ""
    else:
        with pytest.raises(ValueError):
            BudgetGuardConfig(**kwargs)


def test_config_accepts_str_prices_and_pathlike_persist(tmp_path):
    p = tmp_path / "ledger_pathlike.json"
    cfg = BudgetGuardConfig(input_price_per_m="4.4", output_price_per_m="17.6", persist_path=p)  # type: ignore[arg-type]
    assert cfg.input_price_per_m == Decimal("4.4")
    assert cfg.persist_path == str(p)


@pytest.mark.parametrize(
    "in_tok,out_tok,in_p,out_p,expected",
    [
        (333_333_333, 0, "1", "1", "333.33333300"),
        (1, 0, "4.4", "0", "0.00000440"),
        (7, 13, "0.33", "0.77", "0.00001232"),
    ],
)
def test_compute_cost_cny_quantization_and_small_amounts(in_tok, out_tok, in_p, out_p, expected):
    assert compute_cost_cny(in_tok, out_tok, in_p, out_p) == Decimal(expected)


def test_commit_after_release_raises_and_reservation_never_billed():
    g = make_guard(input_price_per_m=1, output_price_per_m=1)
    rid = g.reserve(500, 500)
    assert g.release(rid) is True
    with pytest.raises(BudgetGuardError, match="unknown_or_closed_reservation"):
        g.commit(rid, input_tokens=500, output_tokens=500)
    assert g.snapshot()["committed_spent_cny"] == "0"


@pytest.mark.parametrize(
    "args",
    [(-1, 10), (10, -1), (True, 10), (10, False), (1.5, 2)],
)
def test_reserve_rejects_invalid_token_estimates(args):
    g = make_guard()
    with pytest.raises(ValueError):
        g.reserve(*args)


def test_commit_partial_tokens_marks_estimated_usage_source():
    g = make_guard(input_price_per_m=1, output_price_per_m=2)
    rid = g.reserve(100, 200)
    res = g.commit(rid, input_tokens=50)  # output falls back to estimate 200
    assert res["input_tokens"] == 50 and res["output_tokens"] == 200
    assert res["usage_source"] == "estimated_reservation"


def test_late_commit_of_self_allowed_while_other_zombies_reaped():
    clock = FakeClock(3000.0)
    g = BudgetGuard(
        BudgetGuardConfig(max_spend_cny=None, max_reservation_ttl_s=10.0), clock=clock
    )
    old_zombie = g.reserve(100, 100)
    clock.advance(20.0)
    target = g.reserve(50, 50)  # triggers cleanup of old_zombie; keep target
    assert g.snapshot()["expired_reservations"] == 1
    res = g.commit(target, input_tokens=50, output_tokens=50)
    assert res["committed_requests"] == 1
    assert g.release(old_zombie) is False


def test_can_afford_with_max_cost_cny_cap():
    g = make_guard(max_spend_cny=100, input_price_per_m=10, output_price_per_m=10)
    # 10000 tokens * 10 / 1e6 = 0.1 CNY
    ok = g.can_afford(10_000, 0, max_cost_cny="0.2")
    assert ok["allowed"] is True
    capped = g.can_afford(10_000, 0, max_cost_cny="0.05")
    assert capped["allowed"] is False and capped["reason"] == "max_cost_cny"
    with pytest.raises(ValueError):
        g.can_afford(10, 10, max_cost_cny=-1)


def test_unlimited_budget_never_trips_on_spend_and_reset_clears_reservations():
    g = make_guard(max_spend_cny=None, input_price_per_m=1000, output_price_per_m=1000)
    rid = g.reserve(1_000_000, 1_000_000)
    res = g.commit(rid, input_tokens=1_000_000, output_tokens=1_000_000)
    assert res["tripped"] is False
    assert res["remaining_cny"] is None
    assert res["total_spent_cny_exact"] == "2000.00000000"
    g.reserve(10, 10)
    g.reset_session()
    assert g.snapshot()["active_reservations"] == 0
    assert g.snapshot()["committed_requests"] == 0


def test_sliding_window_partial_expiry_oldest_first():
    clock = FakeClock(4000.0)
    g = BudgetGuard(BudgetGuardConfig(rpm_limit=2, max_spend_cny=None), clock=clock)
    r1 = g.reserve(10, 10)
    g.commit(r1)  # t = 4000
    clock.advance(30.0)
    r2 = g.reserve(10, 10)
    g.commit(r2)  # t = 4030
    clock.advance(30.0)  # t = 4060 -> entry at 4000 expires, entry at 4030 still active
    assert g.snapshot()["rpm_used"] == 1
    rid3 = g.reserve(10, 10)
    g.commit(rid3)
    with pytest.raises(RateLimitExceededError) as ei:
        g.reserve(10, 10)
    assert ei.value.window == "rpm"
    # Oldest remaining timestamp is 4030 -> retry after ~30s
    assert ei.value.retry_after_s == pytest.approx(30.0, abs=1e-6)


def test_tpm_window_recovers_after_60s():
    clock = FakeClock(800.0)
    g = BudgetGuard(BudgetGuardConfig(tpm_limit=500, max_spend_cny=None), clock=clock)
    rid = g.reserve(100, 100)
    g.commit(rid, input_tokens=250, output_tokens=250)
    with pytest.raises(RateLimitExceededError):
        g.reserve(10, 10)
    clock.advance(61.0)
    rid2 = g.reserve(200, 200)
    assert g.release(rid2)


def test_exception_fields_and_rate_limit_str():
    e = BudgetExceededError("max_spend_cny", "1.23", "1.0")
    assert (e.reason, e.current_spend, e.limit) == ("max_spend_cny", "1.23", "1.0")
    r = RateLimitExceededError(window="tpm", retry_after_s=12.5)
    assert r.window == "tpm" and r.retry_after_s == 12.5
    assert isinstance(r, BudgetGuardError)


def test_persisted_file_payload_and_sha256_format(tmp_path):
    import hashlib

    p = tmp_path / "ledger_hash.json"
    g = BudgetGuard(BudgetGuardConfig(max_spend_cny=5, persist_path=str(p)))
    rid = g.reserve(10, 10, tag="中文标签")
    g.commit(rid)
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert set(doc.keys()) >= {"payload", "sha256"}
    expected = hashlib.sha256(
        json.dumps(doc["payload"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert doc["sha256"] == expected


def test_persistence_restores_active_reservations_and_enforces_in_flight(tmp_path):
    p = tmp_path / "ledger_active.json"
    cfg = BudgetGuardConfig(
        max_spend_cny=None, max_in_flight=1, persist_path=str(p), max_reservation_ttl_s=9999.0
    )
    clock = FakeClock(900.0)
    g1 = BudgetGuard(cfg, clock=clock)
    rid = g1.reserve(10, 10)
    g2 = BudgetGuard(cfg, clock=clock)
    with pytest.raises(RateLimitExceededError) as ei:
        g2.reserve(10, 10)
    assert ei.value.window == "in_flight"
    assert g2.release(rid) is True
    assert g2.snapshot()["active_reservations"] == 0


def test_persistence_empty_or_non_dict_file_raises_corruption(tmp_path):
    p = tmp_path / "ledger_empty.json"
    p.write_bytes(b"")
    with pytest.raises(LedgerCorruptionError):
        BudgetGuard(BudgetGuardConfig(persist_path=str(p)))
    p.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(LedgerCorruptionError):
        BudgetGuard(BudgetGuardConfig(persist_path=str(p)))


def test_persistence_tampered_extra_field_without_hash_update_fails(tmp_path):
    p = tmp_path / "ledger_extra.json"
    cfg = BudgetGuardConfig(max_spend_cny=5, persist_path=str(p))
    BudgetGuard(cfg).reset_session()
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["payload"]["committed_tokens"] = 999999
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(LedgerCorruptionError):
        BudgetGuard(cfg)


def test_memory_only_instances_are_independent():
    a = make_guard(max_spend_cny=1)
    b = make_guard(max_spend_cny=1)
    rid = a.reserve(10, 10)
    a.commit(rid, cost_cny="0.5")
    assert b.snapshot()["committed_spent_cny"] == "0"
    assert a.snapshot()["committed_spent_cny"] != b.snapshot()["committed_spent_cny"]


def test_track_explicit_cost_cny_and_budget_trip_visible_in_handle():
    g = make_guard(max_spend_cny="0.01", input_price_per_m=0, output_price_per_m=0)
    with g.track(100, 100, tag="explicit-cost") as handle:
        handle["input_tokens"] = 100
        handle["output_tokens"] = 100
        handle["cost_cny"] = "0.02"
    res = handle["commit_result"]
    assert res is not None and res["tripped"] is True
    assert res["total_spent_cny_exact"].startswith("0.02")
    with pytest.raises(BudgetExceededError):
        with g.track(1, 1):
            pass
