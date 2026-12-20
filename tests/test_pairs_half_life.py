"""The pair half-life must come out of the regression with an intercept (2026-12-20).

Without it, a spread with a non-zero mean gave a slope near zero, so the weekend scan
reported half-lives of 700 to 26,000 days for pairs that pass the cointegration test,
and ranked pairs on that.
"""
import numpy as np
import pandas as pd

from src.analysis.pairs_trading import PairsTradingStrategy


def _pair_with_half_life(half_life, n=252, level=40.0, seed=7):
    rng = np.random.default_rng(seed)
    phi = 0.5 ** (1.0 / half_life)                  # AR(1) coefficient for that half-life
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = phi * spread[t - 1] + rng.normal(0, 1.0)
    p2 = 100 + np.cumsum(rng.normal(0, 1.0, n))
    p1 = level + 1.5 * p2 + spread                  # spread p1 - 1.5 * p2 has mean `level`
    idx = pd.date_range("2026-01-01", periods=n, freq="B")
    return pd.DataFrame({"AAA": p1, "BBB": p2}, index=idx)


def test_half_life_is_recovered_for_a_spread_with_a_non_zero_mean():
    pair = PairsTradingStrategy(lookback_window=252).find_cointegrated_pairs(
        _pair_with_half_life(5.0), pvalue_threshold=1.01)[0]
    assert pair.cointegration_pvalue < 0.05
    assert 2.5 < pair.half_life < 10.0               # before: hundreds of days or more
