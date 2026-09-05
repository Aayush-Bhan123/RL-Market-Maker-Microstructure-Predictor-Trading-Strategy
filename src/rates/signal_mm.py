"""
Signal-gated, passive-fill market-making backtest with walk-forward evaluation.

Honest design choices (each one is a lever discussed with the user):

1. PASSIVE FILLS. We rest limit orders and fill only when the *next* bar's range
   trades through our price: a resting bid at (fair - half_spread) fills if the
   next bar's low <= bid; a resting ask fills if the next bar's high >= ask. This
   models earning the spread as a maker instead of paying it as a taker. Bars
   cannot model queue position, so a full-range bar that spans both quotes books
   a round-trip spread capture -- optimistic but defensible on 1-min bars.

2. SIGNAL GATING. We only quote the side the signal favors. The signal is a
   blend of short-horizon mean reversion (z-score of price vs a rolling mean)
   and a bar-derived order-flow-imbalance proxy (tick-rule signed volume). When
   oversold we post the bid (accumulate long into reversion); when overbought we
   post the ask. This avoids quoting into a trend that runs the inventory over.

3. NO LOOKAHEAD. All signal inputs at bar t use data up to and including t; fills
   and marks realize on bar t+1.

4. WALK-FORWARD. The z-threshold is selected on each train window (small grid,
   max train Sharpe) and applied to the immediately following test window. Only
   concatenated out-of-sample P&L is scored. No peeking, no whole-sample fit.

5. REAL COSTS. Every fill pays `cost_ticks` of cost (commission + slippage).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------------
# Signals (all causal: index t uses data <= t)
# ----------------------------------------------------------------------------
def reversion_zscore(close: np.ndarray, lookback: int) -> np.ndarray:
    """Rolling z-score of price vs its trailing mean. Positive = overbought."""
    n = len(close)
    z = np.zeros(n)
    if n < lookback + 1:
        return z
    csum = np.cumsum(close)
    csum2 = np.cumsum(close * close)
    for t in range(lookback, n):
        s = csum[t] - csum[t - lookback]
        s2 = csum2[t] - csum2[t - lookback]
        mean = s / lookback
        var = max(s2 / lookback - mean * mean, 1e-12)
        z[t] = (close[t] - mean) / np.sqrt(var)
    return z


def flow_imbalance(close: np.ndarray, volume: np.ndarray, lookback: int) -> np.ndarray:
    """
    Bar-derived order-flow imbalance: tick-rule signed volume smoothed and
    normalized to roughly [-1, 1]. Positive = net buying pressure.

    This is a proxy from bars, not true tick delta; the trades files would give
    the exact signed volume. Honest approximation for a bar-only backtest.
    """
    n = len(close)
    signed = np.zeros(n)
    signed[1:] = np.sign(np.diff(close)) * volume[1:]
    out = np.zeros(n)
    if n < lookback + 1:
        return out
    csig = np.cumsum(signed)
    cvol = np.cumsum(np.abs(volume))
    for t in range(lookback, n):
        num = csig[t] - csig[t - lookback]
        den = cvol[t] - cvol[t - lookback]
        out[t] = num / den if den > 0 else 0.0
    return out


# ----------------------------------------------------------------------------
# Core single-pass simulation
# ----------------------------------------------------------------------------
@dataclass
class SimParams:
    lookback: int = 30
    z_threshold: float = 1.0
    half_spread_ticks: float = 1.0
    flow_veto: float = 0.6          # block a side if flow strongly opposes it
    max_inventory: int = 20
    cost_ticks: float = 0.5
    exit_z: float = 0.25            # flatten toward this |z| band (take profit)


def simulate(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    point_value: float,
    tick_size: float,
    params: SimParams,
) -> np.ndarray:
    """
    Run the signal-gated passive-fill MM. Returns the per-bar cumulative $ P&L
    series (length == len(close)). Decisions at bar t; fills/marks at t+1.
    """
    n = len(close)
    pnl = np.zeros(n)
    if n < params.lookback + 2:
        return pnl

    z = reversion_zscore(close, params.lookback)
    flow = flow_imbalance(close, volume, params.lookback)
    half = params.half_spread_ticks * tick_size
    cost_dollars = params.cost_ticks * tick_size * point_value

    inventory = 0
    cash = 0.0
    costs = 0.0

    for t in range(params.lookback, n - 1):
        fair = close[t]
        zt = z[t]
        ft = flow[t]

        # Decide which sides to post based on the signal.
        # Oversold (z<0) -> want to BUY (post bid). Overbought (z>0) -> SELL (post ask).
        post_bid = (zt <= -params.z_threshold) and (ft > -params.flow_veto)
        post_ask = (zt >= params.z_threshold) and (ft < params.flow_veto)

        # Inventory management: always allow the reducing side to rest so we can
        # flatten as price mean-reverts back through the band.
        if inventory > 0 and zt >= -params.exit_z:
            post_ask = True
        if inventory < 0 and zt <= params.exit_z:
            post_bid = True

        bid = fair - half
        ask = fair + half

        nxt_hi = high[t + 1]
        nxt_lo = low[t + 1]
        nxt_close = close[t + 1]

        # Passive fills against next bar's range.
        if post_bid and inventory < params.max_inventory and nxt_lo <= bid:
            inventory += 1
            cash -= bid * point_value
            costs += cost_dollars
        if post_ask and inventory > -params.max_inventory and nxt_hi >= ask:
            inventory -= 1
            cash += ask * point_value
            costs += cost_dollars

        pnl[t + 1] = cash + inventory * nxt_close * point_value - costs

    # Carry the final mark forward over any trailing untouched bars.
    for t in range(1, n):
        if pnl[t] == 0.0 and pnl[t - 1] != 0.0:
            pnl[t] = pnl[t - 1]
    return pnl


def sharpe_of(pnl: np.ndarray, ann_factor: float = 252 * 390) -> float:
    step = np.diff(pnl)
    sd = step.std(ddof=1) if len(step) > 1 else 0.0
    if sd < 1e-12:
        return 0.0
    return float(step.mean() / sd * np.sqrt(ann_factor))


# ----------------------------------------------------------------------------
# Walk-forward
# ----------------------------------------------------------------------------
@dataclass
class WalkForwardResult:
    symbol: str
    oos_pnl: np.ndarray = field(repr=False)
    oos_sharpe: float = 0.0
    total_pnl: float = 0.0
    n_folds: int = 0
    chosen_thresholds: List[float] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{self.symbol}: OOS Sharpe {self.oos_sharpe:.2f} | "
            f"P&L ${self.total_pnl:,.0f} | folds {self.n_folds}"
        )


def walk_forward(
    series,
    train_bars: int = 40_000,
    test_bars: int = 20_000,
    z_grid: Optional[List[float]] = None,
    base: Optional[SimParams] = None,
) -> WalkForwardResult:
    """
    Roll train/test windows. On each train window pick the z-threshold (from
    z_grid) that maximizes train Sharpe; apply it to the next test window.
    Concatenate test-window P&L increments into one out-of-sample curve.
    """
    z_grid = z_grid or [0.5, 0.75, 1.0, 1.5, 2.0]
    base = base or SimParams()

    hi, lo, cl, vol = series.high, series.low, series.close, series.volume
    pv, tick = series.point_value, series.tick_size
    n = len(cl)

    oos_increments: List[np.ndarray] = []
    chosen: List[float] = []
    folds = 0

    start = 0
    while start + train_bars + test_bars <= n:
        tr = slice(start, start + train_bars)
        te = slice(start + train_bars, start + train_bars + test_bars)

        best_z, best_s = z_grid[0], -1e18
        for zt in z_grid:
            p = SimParams(**{**base.__dict__, "z_threshold": zt})
            tr_pnl = simulate(hi[tr], lo[tr], cl[tr], vol[tr], pv, tick, p)
            s = sharpe_of(tr_pnl)
            if s > best_s:
                best_s, best_z = s, zt

        p = SimParams(**{**base.__dict__, "z_threshold": best_z})
        te_pnl = simulate(hi[te], lo[te], cl[te], vol[te], pv, tick, p)
        oos_increments.append(np.diff(te_pnl))
        chosen.append(best_z)
        folds += 1
        start += test_bars

    if not oos_increments:
        return WalkForwardResult(series.symbol, np.zeros(1), 0.0, 0.0, 0, [])

    inc = np.concatenate(oos_increments)
    curve = np.concatenate([[0.0], np.cumsum(inc)])
    return WalkForwardResult(
        symbol=series.symbol,
        oos_pnl=curve,
        oos_sharpe=sharpe_of(curve),
        total_pnl=float(curve[-1]),
        n_folds=folds,
        chosen_thresholds=chosen,
    )


def portfolio_sharpe(results: List[WalkForwardResult]) -> Tuple[float, float]:
    """
    Net the out-of-sample P&L increments across symbols (equal contract weight)
    and return (portfolio_sharpe, portfolio_total_pnl). Aligns on the shortest
    OOS curve so all legs cover the same folds.
    """
    curves = [r.oos_pnl for r in results if len(r.oos_pnl) > 1]
    if not curves:
        return 0.0, 0.0
    m = min(len(c) for c in curves)
    incs = [np.diff(c[:m]) for c in curves]
    net = np.sum(incs, axis=0)
    curve = np.concatenate([[0.0], np.cumsum(net)])
    return sharpe_of(curve), float(curve[-1])
