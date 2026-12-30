"""The evaluator: the loop's ground truth, kept out of reach of the optimizer.

Every number is net dollars for one MNQ contract, with the position rounded to
{-1, 0, +1} (as in Deng et al., tanh during training approximates the three
states) unless a function says otherwise. Statistics:

  * annualised Sharpe of daily P&L (sqrt(252)), with a stationary-bootstrap CI
  * probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012), using skew and kurtosis
  * deflated Sharpe ratio (Bailey & Lopez de Prado 2014): the PSR against the best
    Sharpe expected from N trials of pure noise, where N is every evaluation the
    ledger has recorded on the same split
  * a day-shuffle test: positions from one day paired with price moves from another.
    Time-of-day effects survive the shuffle, so a low p-value means day-specific skill.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats

from . import data as D

EULER = 0.5772156649
EVALUATOR_VERSION = 2   # v2: every evolve attempt scored on the same days (from 2020-07-01)


# Temporary impact charged when a position is more than one contract:
#   points per contract = IMPACT_ETA0 * one-minute volatility * (contracts / minute volume)^IMPACT_BETA
# Almgren, Thum, Hauptmann and Li (2005) estimate 0.142 daily volatilities and an exponent of 0.6 for
# large US stocks; 0.142 * sqrt(390) restates it in one-minute volatilities. It is NOT calibrated to
# MNQ: that needs our own fills. A training Config cannot change these numbers.
IMPACT_ETA0 = 0.142 * math.sqrt(390)
IMPACT_BETA = 0.6


def discrete(delta: np.ndarray, contracts: int = 1) -> np.ndarray:
    """Positions rounded to whole contracts, as a fraction of `contracts`."""
    pos = np.clip(np.round(delta * contracts) / contracts, -1, 1)
    pos[:, -1] = 0.0
    return pos


def day_pnl(pos: np.ndarray, price: np.ndarray, slip_ticks: float = 1.0, contracts: int = 1,
            volume: Optional[np.ndarray] = None, sigma: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Per-day dollars for positions held over (t, t+1]. pos[:, -1] must be 0 (flat at 15:45).

    pos is a fraction of `contracts`. Above one contract, temporary impact is charged on the
    volume (n, T) that really traded and the day's one-minute volatility sigma (n,) in bps. One
    contract fills at the quote, so the tick of slippage covers it."""
    assert np.all(pos[:, -1] == 0), "positions must be flat at the last step"
    moves = np.diff(price, axis=1)                                   # (n, T-1)
    gross_pts = (pos[:, :-1] * moves).sum(axis=1)
    prev = np.concatenate([np.zeros((pos.shape[0], 1)), pos[:, :-1]], axis=1)
    trades = np.abs(pos - prev) * contracts                          # contracts traded, open and close
    traded = trades.sum(axis=1)
    cost_usd = traded * (D.COMMISSION + slip_ticks * D.TICK * D.POINT_VALUE)
    gross_usd = gross_pts * D.POINT_VALUE * contracts
    out = {}
    if contracts > 1:
        if volume is None or sigma is None or np.isnan(volume).any():
            raise ValueError("more than one contract needs volume and sigma to charge impact")
        pts = IMPACT_ETA0 * sigma[:, None] / 1e4 * price * (trades / np.maximum(volume, 1.0)) ** IMPACT_BETA
        out["impact"] = (trades * pts).sum(axis=1) * D.POINT_VALUE
        cost_usd = cost_usd + out["impact"]
    return pd.DataFrame({"gross": gross_usd, "cost": cost_usd, "net": gross_usd - cost_usd,
                         "contracts": traded,
                         "exposure": np.abs(pos[:, :-1]).mean(axis=1), **out})


def sharpe(x: np.ndarray) -> float:
    s = np.std(x, ddof=1)
    return float(np.mean(x) / s * math.sqrt(252)) if s > 0 and len(x) > 1 else float("nan")


def stationary_bootstrap_ci(x: np.ndarray, n_boot: int = 2000, mean_block: float = 5.0,
                            alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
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
    out = np.where(sd > 0, xs.mean(axis=1) / np.where(sd > 0, sd, 1) * math.sqrt(252), np.nan)
    out = out[np.isfinite(out)]
    return float(np.quantile(out, alpha / 2)), float(np.quantile(out, 1 - alpha / 2))


def psr(x: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """P(true daily Sharpe > benchmark), benchmark in daily units."""
    n = len(x)
    s = np.std(x, ddof=1)
    if n < 3 or s == 0:
        return float("nan")
    sr = np.mean(x) / s
    g3 = stats.skew(x)
    g4 = stats.kurtosis(x, fisher=False)
    denom = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr * sr))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Best daily Sharpe expected from n_trials of pure noise."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_sr) * ((1 - EULER) * z1 + EULER * z2)


def deflated_sharpe(x: np.ndarray, n_trials: int, trial_daily_srs=None) -> float:
    """DSR. The variance of trial Sharpes is floored at 1/n (the noise of one estimate), so a
    short or highly correlated trial history cannot shrink the deflation."""
    n = len(x)
    var_sr = 1.0 / max(n, 1)
    if trial_daily_srs is not None and len(trial_daily_srs) > 1:
        var_sr = max(var_sr, float(np.var(trial_daily_srs, ddof=1)))
    return psr(x, expected_max_sharpe(n_trials, var_sr))


def shuffle_pvalue(pos: np.ndarray, price: np.ndarray, n_perm: int = 2000, seed: int = 0) -> float:
    """One-sided p-value of mean gross P&L against day-shuffled pairings (costs are unchanged)."""
    rng = np.random.default_rng(seed)
    moves = np.diff(price, axis=1)
    G = pos[:, :-1] @ moves.T                     # G[i, j]: day i's positions against day j's moves
    n = len(G)
    obs = np.trace(G) / n
    rows = np.arange(n)
    hits = sum(G[rows, rng.permutation(n)].mean() >= obs for _ in range(n_perm))
    return (1 + hits) / (1 + n_perm)


def one_way_days_pct(pos: np.ndarray) -> float:
    """Output collapse: share of days held on one side for at least 90% of the session, never the other.
    Diagnostic only; it does not enter selection."""
    p = pos[:, :-1]
    long_ = (p > 0).mean(axis=1); short = (p < 0).mean(axis=1)
    one_way = ((long_ >= 0.9) & (short == 0)) | ((short >= 0.9) & (long_ == 0))
    return round(float(one_way.mean() * 100), 1)


def max_drawdown(x: np.ndarray) -> float:
    eq = np.cumsum(x)
    return float((eq - np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]).min()) if len(x) else 0.0


def summarize(days: np.ndarray, delta: np.ndarray, price: np.ndarray, slip_ticks: float = 1.0,
              n_trials: int = 1, trial_daily_srs=None, n_perm: int = 2000,
              size: Optional[Dict] = None) -> Dict:
    """size: day_pnl's contracts, volume and sigma; None is one contract."""
    size = size or {}
    pos = discrete(delta, size.get("contracts", 1))
    pnl = day_pnl(pos, price, slip_ticks, **size)
    net = pnl["net"].to_numpy()
    cont = delta.copy(); cont[:, -1] = 0.0
    cont_net = day_pnl(cont, price, slip_ticks, **size)["net"].to_numpy()
    lo, hi = stationary_bootstrap_ci(net)
    sd = np.std(net, ddof=1)
    years = pd.Series(net, index=pd.Index(days).str[:4])
    by_year = {y: {"net": round(float(g.sum()), 0), "sharpe": round(sharpe(g.to_numpy()), 2)}
               for y, g in years.groupby(level=0)}
    traded = pnl["contracts"] > 0
    return {
        "evaluator": EVALUATOR_VERSION,
        "days": int(len(net)), "first": str(days[0]), "last": str(days[-1]),
        "net_usd": round(float(net.sum()), 0),
        "gross_usd": round(float(pnl["gross"].sum()), 0),
        "cost_usd": round(float(pnl["cost"].sum()), 0),
        "sharpe": round(sharpe(net), 3),
        "sharpe_ci95": [round(lo, 2), round(hi, 2)],
        "psr": round(psr(net), 3),
        "dsr": round(deflated_sharpe(net, n_trials, trial_daily_srs), 3),
        "n_trials": int(n_trials),
        "daily_sr": round(float(np.mean(net) / sd), 5) if sd > 0 else 0.0,
        "shuffle_p": round(shuffle_pvalue(pos, price, n_perm), 4),
        "max_dd_usd": round(max_drawdown(net), 0),
        "contracts_per_day": round(float(pnl["contracts"].mean()), 2),
        "days_traded_pct": round(float(traded.mean() * 100), 1),
        "hit_rate_traded_days": round(float((net[traded] > 0).mean() * 100), 1) if traded.any() else None,
        "exposure_pct": round(float(pnl["exposure"].mean() * 100), 1),
        "one_way_days_pct": one_way_days_pct(pos),
        "continuous_sharpe": round(sharpe(cont_net), 3),
        "by_year": by_year,
        **({"contracts": size["contracts"], "impact_usd": round(float(pnl["impact"].sum()), 0)}
           if "impact" in pnl else {}),
    }


def capacity(delta: np.ndarray, price: np.ndarray, volume: np.ndarray, sigma: np.ndarray,
             sizes, slip_ticks: float = 1.0) -> pd.DataFrame:
    """The same positions repriced at larger sizes: how fast impact eats the profit."""
    rows = []
    for m in sizes:
        pnl = day_pnl(discrete(delta, 1), price, slip_ticks, int(m), volume, sigma)
        rows.append({"contracts": int(m), "gross": pnl["gross"].sum(), "cost": pnl["cost"].sum(),
                     "impact": pnl["impact"].sum() if "impact" in pnl else 0.0, "net": pnl["net"].sum(),
                     "sharpe": sharpe(pnl["net"].to_numpy())})
    return pd.DataFrame(rows)


def benchmarks(days: np.ndarray, price: np.ndarray, slip_ticks: float = 1.0,
               orb_daily: Optional[pd.Series] = None, orb_pos: Optional[np.ndarray] = None) -> Dict:
    """Reference rows on the same days: flat, long the whole session, and the ORB strategy."""
    long_all = np.ones_like(price); long_all[:, -1] = 0.0
    net = day_pnl(long_all, price, slip_ticks)["net"].to_numpy()
    out = {"long_0930_1545": {"net_usd": round(float(net.sum()), 0), "sharpe": round(sharpe(net), 3)}}
    if orb_pos is not None:                       # the ORB's own position, filled at bar closes like the policy
        p = orb_pos.astype(float).copy(); p[:, -1] = 0.0
        n2 = day_pnl(p, price, slip_ticks)["net"].to_numpy()
        out["orb_at_close"] = {"net_usd": round(float(n2.sum()), 0), "sharpe": round(sharpe(n2), 3)}
    if orb_daily is not None:
        o = orb_daily.reindex(days, fill_value=0.0).to_numpy()
        out["orb_rth"] = {"net_usd": round(float(o.sum()), 0), "sharpe": round(sharpe(o), 3)}
    return out
