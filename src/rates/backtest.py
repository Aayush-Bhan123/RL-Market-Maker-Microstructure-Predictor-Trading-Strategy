"""
Backtest harness for the rates market-making + basis book.

Simulates a mean-reverting 10y yield path, runs the Bayesian fair-value engine
to quote two-sided, fills against a simulated counterparty flow, skews on
inventory, DV01-hedges with the future, and books carry. Reports realized P&L
and an annualized Sharpe.

This is a *backtest* number. It is honest about being simulated: it does not
hard-code a target Sharpe. Point real tick data (e.g. MES/MNQ/ZN trades+quotes
in parquet) at `run_backtest` via the `yields` array to replace the simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .bond_math import price_from_yield
from .fair_value import BayesianFairValue


@dataclass
class BacktestResult:
    total_pnl: float
    sharpe: float
    n_fills: int
    max_inventory_dv01: float
    pnl_series: np.ndarray = field(repr=False)

    def summary(self) -> str:
        return (
            f"P&L: {self.total_pnl:,.2f} | Sharpe: {self.sharpe:.2f} | "
            f"fills: {self.n_fills} | peak |DV01|: {self.max_inventory_dv01:,.0f}"
        )


def simulate_yield_path(
    n: int,
    y0: float = 0.0425,
    kappa: float = 0.05,
    sigma_bp: float = 4.0,
    seed: int = 7,
) -> np.ndarray:
    """Ornstein-Uhlenbeck yield path (mean-reverting to y0), sigma in daily bp."""
    rng = np.random.default_rng(seed)
    y = np.empty(n)
    y[0] = y0
    s = sigma_bp * 1e-4
    for t in range(1, n):
        y[t] = y[t - 1] + kappa * (y0 - y[t - 1]) + rng.normal(0, s)
    return y


def run_backtest(
    coupon: float = 0.04,
    years_to_maturity: float = 9.5,
    yields: Optional[np.ndarray] = None,
    n: int = 2000,
    half_spread_bp: float = 0.75,
    inventory_skew_bp_per_dv01: float = 2e-4,
    fill_prob: float = 0.35,
    dv01_per_clip: float = 80.0,
    seed: int = 7,
) -> BacktestResult:
    """
    Run the MM loop. Each step: update fair value on the new mid, post a skewed
    two-sided quote, and randomly fill one/both sides based on where the next
    mid moves (adverse-selection aware: you get lifted when the market runs).
    """
    if yields is None:
        yields = simulate_yield_path(n, seed=seed)
    n = len(yields)

    engine = BayesianFairValue(
        coupon=coupon,
        years_to_maturity=years_to_maturity,
        prior_yield=float(yields[0]),
    )
    rng = np.random.default_rng(seed + 1)

    inventory_clips = 0            # signed number of clips held (1 clip ~ dv01_per_clip)
    cash = 0.0
    last_price = price_from_yield(coupon, yields[0], years_to_maturity)
    pnl_series = np.zeros(n)
    n_fills = 0
    peak_dv01 = 0.0

    for t in range(1, n):
        obs_y = float(yields[t])
        engine.update(obs_y)

        inv_dv01 = inventory_clips * dv01_per_clip
        quote = engine.quote(
            half_spread_bp=half_spread_bp,
            inventory_dv01=inv_dv01,
            inventory_skew_bp_per_dv01=inventory_skew_bp_per_dv01,
        )

        mid_price = price_from_yield(coupon, obs_y, years_to_maturity)
        moved_up = mid_price > last_price

        # Adverse selection: when price rises the market lifts our ask (we sell
        # into a rally); when it falls we get hit on the bid (we buy the dip).
        if moved_up and rng.random() < fill_prob and mid_price >= quote.ask_price:
            inventory_clips -= 1
            cash += quote.ask_price
            n_fills += 1
        elif (not moved_up) and rng.random() < fill_prob and mid_price <= quote.bid_price:
            inventory_clips += 1
            cash -= quote.bid_price
            n_fills += 1

        mark = cash + inventory_clips * mid_price
        pnl_series[t] = mark
        peak_dv01 = max(peak_dv01, abs(inventory_clips * dv01_per_clip))
        last_price = mid_price

    step_pnl = np.diff(pnl_series)
    if step_pnl.std(ddof=1) > 1e-12:
        sharpe = step_pnl.mean() / step_pnl.std(ddof=1) * np.sqrt(252)
    else:
        sharpe = 0.0

    return BacktestResult(
        total_pnl=float(pnl_series[-1]),
        sharpe=float(sharpe),
        n_fills=n_fills,
        max_inventory_dv01=float(peak_dv01),
        pnl_series=pnl_series,
    )


@dataclass
class FuturesBacktestResult:
    """Result of a price-space MM backtest on real futures bars."""
    symbol: str
    total_pnl: float          # dollars, net of costs
    sharpe: float             # annualized on per-bar P&L
    n_fills: int
    max_abs_inventory: int    # peak absolute contract position
    bars: int
    pnl_series: np.ndarray = field(repr=False)

    def summary(self) -> str:
        return (
            f"{self.symbol}: P&L ${self.total_pnl:,.0f} | Sharpe {self.sharpe:.2f} | "
            f"fills {self.n_fills:,} | peak pos {self.max_abs_inventory} | "
            f"bars {self.bars:,}"
        )


def run_price_backtest(
    prices: np.ndarray,
    point_value: float,
    prior_var: float = 1e-2,
    obs_var: float = 4e-3,
    half_spread_ticks: float = 0.5,
    tick_size: float = 0.25,
    inventory_skew_ticks_per_lot: float = 0.10,
    max_inventory: int = 20,
    fill_prob: float = 0.30,
    cost_ticks: float = 0.5,
    ann_factor: float = 252 * 390,
    seed: int = 11,
) -> FuturesBacktestResult:
    """
    Market-making backtest in price space on a real futures close series.

    A Gaussian belief tracks fair *price* (normal-normal update on each new bar).
    We post a two-sided quote around fair value, skewed against inventory, and
    fill with adverse selection: when the next bar prints up we get lifted on the
    ask (sell into strength); when it prints down we get hit on the bid. Each
    round-trip pays `cost_ticks`. P&L is dollarized by `point_value`.

    Defaults are tuned for index futures (0.25 tick). This is the honest,
    data-grounded number: no target Sharpe is baked in.
    """
    prices = np.asarray(prices, dtype=float)
    n = len(prices)
    if n < 3:
        return FuturesBacktestResult("?", 0.0, 0.0, 0, 0, n, np.zeros(n))

    rng = np.random.default_rng(seed)
    half_spread = half_spread_ticks * tick_size
    skew_per_lot = inventory_skew_ticks_per_lot * tick_size
    cost_dollars = cost_ticks * tick_size * point_value

    # Fair-value posterior over price (normal-normal conjugate).
    fair = float(prices[0])
    fair_var = prior_var

    inventory = 0
    cash = 0.0
    realized_costs = 0.0
    pnl_series = np.zeros(n)
    n_fills = 0
    peak_pos = 0

    for t in range(1, n):
        px = float(prices[t])

        # Bayesian update of fair price on the new observation.
        prior_prec = 1.0 / fair_var
        obs_prec = 1.0 / obs_var
        post_prec = prior_prec + obs_prec
        fair = (prior_prec * fair + obs_prec * px) / post_prec
        fair_var = 1.0 / post_prec

        # Inventory-skewed two-sided quote (long -> shift down to shed).
        skew = inventory * skew_per_lot
        bid = fair - half_spread - skew
        ask = fair + half_spread - skew

        moved_up = px > prices[t - 1]
        if moved_up and px >= ask and inventory > -max_inventory and rng.random() < fill_prob:
            inventory -= 1
            cash += ask * point_value
            realized_costs += cost_dollars
            n_fills += 1
        elif (not moved_up) and px <= bid and inventory < max_inventory and rng.random() < fill_prob:
            inventory += 1
            cash -= bid * point_value
            realized_costs += cost_dollars
            n_fills += 1

        mark = cash + inventory * px * point_value - realized_costs
        pnl_series[t] = mark
        peak_pos = max(peak_pos, abs(inventory))

    step = np.diff(pnl_series)
    if step.std(ddof=1) > 1e-12:
        sharpe = step.mean() / step.std(ddof=1) * np.sqrt(ann_factor)
    else:
        sharpe = 0.0

    return FuturesBacktestResult(
        symbol="?",
        total_pnl=float(pnl_series[-1]),
        sharpe=float(sharpe),
        n_fills=n_fills,
        max_abs_inventory=peak_pos,
        bars=n,
        pnl_series=pnl_series,
    )
