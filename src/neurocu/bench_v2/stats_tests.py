"""Pure-stdlib statistical tests: exact McNemar (two-sided binomial) + Wilson score CI.

No numpy / scipy / network.  All formulas are implemented with Python big
integers so that n up to several hundred (e.g. 600 discordant pairs) never
overflows: the binomial tail is summed as an exact int and divided once.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Sequence

Z_95 = 1.959963984540054


def mcnemar_exact_p(b_only: int, c_only: int) -> float:
    """Exact two-sided McNemar test p-value (exact binomial test on discordant pairs).

    ``b_only`` = pairs where A succeeded and B failed; ``c_only`` = pairs where
    B succeeded and A failed.  With ``n = b + c`` and ``m = min(b, c)``::

        p = 2 * sum_{k=0..m} C(n, k) / 2**n        (capped at 1.0)

    ``n == 0`` returns 1.0 (no discordant pairs -> no evidence of a difference).
    The sum is computed with exact Python integers and divided once, so n = 600
    (where ``2**600`` would overflow a float) is safe.
    """
    b = int(b_only)
    c = int(c_only)
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    tail = sum(math.comb(n, k) for k in range(0, m + 1))   # exact big int
    p = (2 * tail) / (2 ** n)                               # int / int -> correctly rounded float
    return float(min(1.0, p))


def wilson_ci(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion.

    ``center = (p + z^2 / (2n)) / (1 + z^2 / n)``
    ``half   = z * sqrt(p(1-p)/n + z^2 / (4 n^2)) / (1 + z^2 / n)``
    returns ``(max(0, center - half), min(1, center + half))``; ``n == 0`` -> ``(0.0, 1.0)``.
    """
    n = int(n)
    k = int(successes)
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"successes must be in [0, n], got {k}/{n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    if k == 0:
        lo = 0.0          # exact closed form: 0/(1+z^2/n) minus half == 0
    if k == n:
        hi = 1.0
    return (float(lo), float(hi))


def _index_runs(runs: Iterable[dict], key_fn: Callable[[dict], Any]) -> dict[Any, bool]:
    out: dict[Any, bool] = {}
    for r in runs:
        k = key_fn(r)
        if k in out:
            raise ValueError(f"duplicate pairing key: {k!r}")
        out[k] = bool(r.get("success"))
    return out


def compare_paired_runs(
    runs_a: Sequence[dict],
    runs_b: Sequence[dict],
    key_fn: Callable[[dict], Any] = lambda r: (r["seed"], r["scenario_id"]),
) -> dict[str, Any]:
    """Align two run lists by pairing key and run an exact McNemar test on success.

    The key sets of the two lists must be IDENTICAL: if either side is missing a
    key or has extra keys a ``ValueError`` is raised (no silent sample swapping).
    """
    a = _index_runs(runs_a, key_fn)
    b = _index_runs(runs_b, key_fn)
    keys_a, keys_b = set(a), set(b)
    if keys_a != keys_b:
        only_a = sorted(map(str, keys_a - keys_b))[:5]
        only_b = sorted(map(str, keys_b - keys_a))[:5]
        raise ValueError(f"pairing key mismatch: only_in_a={only_a} only_in_b={only_b}")
    n = len(keys_a)
    both_pass = a_only = b_only = both_fail = 0
    for k in keys_a:
        sa, sb = a[k], b[k]
        if sa and sb:
            both_pass += 1
        elif sa and not sb:
            a_only += 1
        elif sb and not sa:
            b_only += 1
        else:
            both_fail += 1
    succ_a = both_pass + a_only
    succ_b = both_pass + b_only
    p = mcnemar_exact_p(a_only, b_only)
    lo_a, hi_a = wilson_ci(succ_a, n)
    lo_b, hi_b = wilson_ci(succ_b, n)
    return {
        "n_pairs": n,
        "a_successes": succ_a,
        "b_successes": succ_b,
        "a_success_rate": round(succ_a / n, 4) if n else 0.0,
        "b_success_rate": round(succ_b / n, 4) if n else 0.0,
        "a_wilson_ci": [round(lo_a, 6), round(hi_a, 6)],
        "b_wilson_ci": [round(lo_b, 6), round(hi_b, 6)],
        "both_pass": both_pass,
        "a_only_pass": a_only,
        "b_only_pass": b_only,
        "both_fail": both_fail,
        "b": a_only,
        "c": b_only,
        "p_value": p,
        "significant_at_0.05": bool(p < 0.05),
    }
