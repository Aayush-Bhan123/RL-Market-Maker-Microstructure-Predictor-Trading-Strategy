#!/usr/bin/env python3
"""Risk & sizing analysis for the Nasdaq RTH ORB signal — the "is it tradeable?" test.

Sharpe ~0.7 tells you almost nothing about whether a small account can survive
this. What matters for a negative-median, positive-skew signal that can go flat
for years:

  * max drawdown (in $/contract) and how long it took to recover,
  * longest stretch underwater in CALENDAR days (not trade count),
  * worst losing streaks,
  * the distribution of rolling 1-year P&L -- how often does a full year lose?
  * what account size makes the historical worst case survivable.

Sizing rule used here: pick the contract count such that the historical max
drawdown consumes no more than a chosen fraction of the account. That is
deliberately backward-looking and therefore OPTIMISTIC -- the future drawdown
is very likely worse than the worst one we happened to observe. We report a
2x-worst-case column for that reason.

Usage:
    python scripts/research/futures_orb_risk.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]

REP = REPO / "reports"
TRADES = os.path.join(REP, "futures_orb_vwap_trades.csv")
COL = "net_usd_realistic"

# Day-trade margin per contract (broker-dependent; typical retail intraday).
MARGIN = {"MNQ": 100.0, "NQ": 1000.0, "MES": 40.0, "ES": 400.0}


def drawdown_stats(daily: pd.Series) -> dict:
    """daily: net P&L indexed by calendar date (0 on non-trading days already excluded)."""
    eq = daily.cumsum()
    peak = eq.cummax()
    dd = eq - peak
    max_dd = dd.min()
    trough_i = dd.idxmin()
    # recovery: first date after trough where equity regains the prior peak
    peak_at_trough = peak.loc[trough_i]
    after = eq.loc[trough_i:]
    rec = after[after >= peak_at_trough]
    recovered = rec.index[0] if len(rec) else None
    # start of that drawdown = last date before trough at the peak
    before = eq.loc[:trough_i]
    dd_start = before[before >= peak_at_trough].index[-1]

    # longest underwater stretch in calendar days
    under = dd < -1e-9
    longest, cur_start, longest_span = 0, None, (None, None)
    for d, u in under.items():
        if u and cur_start is None:
            cur_start = d
        elif not u and cur_start is not None:
            span = (pd.Timestamp(d) - pd.Timestamp(cur_start)).days
            if span > longest:
                longest, longest_span = span, (cur_start, d)
            cur_start = None
    if cur_start is not None:  # still underwater at the end
        span = (pd.Timestamp(under.index[-1]) - pd.Timestamp(cur_start)).days
        if span > longest:
            longest, longest_span = span, (cur_start, under.index[-1])

    return dict(
        max_dd=max_dd,
        dd_start=dd_start,
        dd_trough=trough_i,
        dd_recovered=recovered,
        dd_days=(pd.Timestamp(recovered) - pd.Timestamp(dd_start)).days
        if recovered is not None
        else None,
        longest_underwater=longest,
        longest_span=longest_span,
        final=eq.iloc[-1],
    )


def streaks(daily: pd.Series) -> dict:
    sign = np.sign(daily.values)
    worst_loss_streak = cur = 0
    for s in sign:
        if s < 0:
            cur += 1
            worst_loss_streak = max(worst_loss_streak, cur)
        elif s > 0:
            cur = 0
    return dict(worst_losing_days=worst_loss_streak)


def rolling_year(daily: pd.Series) -> dict:
    """Distribution of rolling 252-trading-day P&L."""
    r = daily.rolling(252).sum().dropna()
    return dict(
        roll_mean=r.mean(),
        roll_med=r.median(),
        roll_min=r.min(),
        roll_max=r.max(),
        pct_neg=(r < 0).mean() * 100,
        n_windows=len(r),
    )


def report(symbol: str, tdf: pd.DataFrame) -> dict:
    t = tdf[(tdf.symbol == symbol) & (tdf.strategy == "rth_orb")].copy()
    daily = t.groupby("day")[COL].sum()
    daily.index = pd.to_datetime(daily.index)
    daily = daily.sort_index()

    d = drawdown_stats(daily)
    s = streaks(daily)
    r = rolling_year(daily)
    total = daily.sum()
    yrs = (daily.index[-1] - daily.index[0]).days / 365.25
    ann = total / yrs

    print(
        f"\n{'=' * 70}\n{symbol} RTH ORB — risk profile (1 contract, realistic costs)\n{'=' * 70}"
    )
    print(f"  Period: {daily.index[0].date()} .. {daily.index[-1].date()}  ({yrs:.1f} yrs)")
    print(f"  Total net:        ${total:>+10,.0f}   (${ann:>+,.0f}/yr per contract)")
    print("\n  --- drawdown ---")
    print(f"  Max drawdown:     ${d['max_dd']:>+10,.0f}")
    print(
        f"    from {pd.Timestamp(d['dd_start']).date()} -> trough "
        f"{pd.Timestamp(d['dd_trough']).date()}"
        + (
            f" -> recovered {pd.Timestamp(d['dd_recovered']).date()}"
            if d["dd_recovered"] is not None
            else "  -> NEVER RECOVERED"
        )
    )
    if d["dd_days"]:
        print(
            f"    peak-to-recovery: {d['dd_days']} calendar days ({d['dd_days'] / 365.25:.1f} yrs)"
        )
    print(
        f"  Longest underwater stretch: {d['longest_underwater']} calendar days "
        f"({d['longest_underwater'] / 365.25:.1f} yrs)"
    )
    print(
        f"    {pd.Timestamp(d['longest_span'][0]).date()} .. "
        f"{pd.Timestamp(d['longest_span'][1]).date()}"
    )
    print(
        f"  Max DD / annual profit:  {abs(d['max_dd']) / ann:.2f}x"
        f"   (how many good years one bad drawdown costs)"
    )
    print(f"  Worst losing streak: {s['worst_losing_days']} consecutive losing days")
    print(f"\n  --- rolling 1-year P&L ({r['n_windows']} windows) ---")
    print(f"  mean ${r['roll_mean']:>+9,.0f}   median ${r['roll_med']:>+9,.0f}")
    print(f"  worst ${r['roll_min']:>+9,.0f}   best   ${r['roll_max']:>+9,.0f}")
    print(f"  % of rolling years NEGATIVE: {r['pct_neg']:.0f}%")

    # sizing
    print("\n  --- account sizing (1 contract) ---")
    mgn = MARGIN[symbol]
    print(f"  Assumed day-trade margin: ${mgn:,.0f}/contract")
    for tol, lbl in [(0.20, "20% of account"), (0.33, "33% of account")]:
        need_hist = abs(d["max_dd"]) / tol
        need_2x = abs(d["max_dd"]) * 2 / tol
        print(f"  To keep max DD <= {lbl}:")
        print(f"     account >= ${need_hist:>9,.0f}  (historical worst DD)")
        print(
            f"     account >= ${need_2x:>9,.0f}  (2x worst DD — prudent, future DD is "
            f"usually worse)"
        )
    return dict(
        symbol=symbol,
        total=total,
        ann=ann,
        max_dd=d["max_dd"],
        dd_days=d["dd_days"],
        underwater=d["longest_underwater"],
        pct_neg_years=r["pct_neg"],
        worst_roll=r["roll_min"],
        worst_streak=s["worst_losing_days"],
    )


def main() -> int:
    tdf = pd.read_csv(TRADES)
    rows = [report(s, tdf) for s in ["NQ", "MNQ"]]
    out = pd.DataFrame(rows)
    p = os.path.join(REP, "futures_orb_risk.csv")
    out.to_csv(p, index=False)
    print(f"\n\nWrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
