"""Statistics shared by every loop's evaluator. Inputs are per-period net P&L series.

  sharpe                   annualised mean / std
  stationary_bootstrap_ci  Politis & Romano (1994) block bootstrap CI for the Sharpe ratio
  psr                      probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012), skew/kurtosis aware
  deflated_sharpe          PSR against the best Sharpe expected from N noise trials
                           (Bailey & Lopez de Prado 2014); N = every evaluation the ledger recorded
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649


def sharpe(x: np.ndarray, periods: int = 252) -> float:
    x = np.asarray(x, dtype=float)
    s = np.std(x, ddof=1) if len(x) > 1 else 0.0
    return float(np.mean(x) / s * math.sqrt(periods)) if s > 0 else float("nan")


def stationary_bootstrap_ci(x: np.ndarray, n_boot: int = 2000, mean_block: float = 5.0,
                            alpha: float = 0.05, seed: int = 0, periods: int = 252):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 10:
        return float("nan"), float("nan")
    k = np.arange(n)
    new = rng.random((n_boot, n)) < 1.0 / mean_block
    new[:, 0] = True
    last = np.maximum.accumulate(np.where(new, k, 0), axis=1)          # where the current block began
    starts = rng.integers(n, size=(n_boot, n))
    idx = (np.take_along_axis(starts, last, axis=1) + k - last) % n
    xs = x[idx]
    sd = xs.std(axis=1, ddof=1)
    out = np.where(sd > 0, xs.mean(axis=1) / np.where(sd > 0, sd, 1) * math.sqrt(periods), np.nan)
    out = out[np.isfinite(out)]
    return float(np.quantile(out, alpha / 2)), float(np.quantile(out, 1 - alpha / 2))


def psr(x: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe > benchmark), benchmark in per-period units."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    s = np.std(x, ddof=1) if n > 1 else 0.0
    if n < 3 or s == 0:
        return float("nan")
    sr = np.mean(x) / s
    g3 = stats.skew(x)
    g4 = stats.kurtosis(x, fisher=False)
    denom = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr * sr))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Best per-period Sharpe expected from n_trials of pure noise."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_sr) * ((1 - EULER) * z1 + EULER * z2)


def deflated_sharpe(x: np.ndarray, n_trials: int, trial_srs: Optional[Sequence[float]] = None) -> float:
    """DSR. The variance of trial Sharpes is floored at 1/n (the noise of one estimate), so a
    short or highly correlated trial history cannot shrink the deflation."""
    n = len(x)
    var_sr = 1.0 / max(n, 1)
    if trial_srs is not None and len(trial_srs) > 1:
        var_sr = max(var_sr, float(np.var(trial_srs, ddof=1)))
    return psr(x, expected_max_sharpe(n_trials, var_sr))


def max_drawdown(x: np.ndarray) -> float:
    eq = np.cumsum(np.asarray(x, dtype=float))
    return float((eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]).min()) if len(eq) else 0.0


def summarize_series(days: Sequence[str], net: np.ndarray, n_trials: int = 1,
                     trial_srs: Optional[Sequence[float]] = None, periods: int = 252,
                     unit: str = "usd") -> Dict:
    """The common block of every loop's observation. `unit` is usd (dollars) or pct (percent of capital)."""
    net = np.asarray(net, dtype=float)
    days = np.asarray(days).astype(str)
    sd = np.std(net, ddof=1) if len(net) > 1 else 0.0
    lo, hi = stationary_bootstrap_ci(net, periods=periods)
    def _sr(g):                                      # None, not NaN, for a year with no variance (no trades)
        v = sharpe(g.to_numpy(), periods)
        return None if math.isnan(v) else round(v, 2)
    by_year = {y: {"net": round(float(g.sum()), 2), "sharpe": _sr(g)}
               for y, g in pd.Series(net, index=pd.Index(days).str[:4]).groupby(level=0)}
    key = "net_usd" if unit == "usd" else "net_return_pct"
    return {
        "days": int(len(net)), "first": str(days[0]) if len(days) else None,
        "last": str(days[-1]) if len(days) else None,
        key: round(float(net.sum()), 2),
        "sharpe": round(sharpe(net, periods), 3),
        "sharpe_ci95": [round(lo, 2), round(hi, 2)],
        "psr": round(psr(net), 3),
        "dsr": round(deflated_sharpe(net, n_trials, trial_srs), 3),
        "n_trials": int(n_trials),
        "daily_sr": round(float(np.mean(net) / sd), 5) if sd > 0 else 0.0,
        ("max_dd_usd" if unit == "usd" else "max_dd_pct"): round(max_drawdown(net), 2),
        "by_year": by_year,
    }
