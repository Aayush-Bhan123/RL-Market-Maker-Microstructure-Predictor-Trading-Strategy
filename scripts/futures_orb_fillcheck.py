#!/usr/bin/env python3
"""How optimistic is our entry-fill assumption?

The backtest enters at exactly the opening-range level (or_high for longs).
The per-side tick slippage in the cost model covers a normal crossing fill.
What it does NOT cover: bars that GAP straight through the level. If the
breakout minute OPENS above or_high, a stop order fills at the open, not at
or_high -- potentially many ticks worse.

This re-runs the signal with a gap-aware fill: entry = max(or_high, bar_open)
for longs, min(or_low, bar_open) for shorts, on top of the usual cost model.

Usage:
    python scripts/futures_orb_fillcheck.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import futures_orb_vwap_backtest as fb  # noqa: E402

COL = "net_usd_realistic"


def orb_gapaware(
    df: pd.DataFrame, or_minutes: int, exit_sm: int, stop_pct: float, tp_r: float, gap_aware: bool
) -> list:
    """Same as fb.backtest_orb but optionally fills at the bar open on gaps."""
    open_sm, or_end = fb.RTH_OPEN, fb.RTH_OPEN + or_minutes
    trades, gaps = [], []
    for day, day_df in df.groupby("session_day"):
        day_df = day_df.reset_index(drop=True)
        or_bars = day_df[(day_df.sess_min >= open_sm) & (day_df.sess_min < or_end)]
        if len(or_bars) < 3:
            continue
        or_high, or_low = or_bars.high.max(), or_bars.low.min()
        post = day_df[(day_df.sess_min >= or_end) & (day_df.sess_min < exit_sm)]
        for _, bar in post.iterrows():
            side = entry = None
            if bar.high >= or_high:
                side, entry = "long", or_high
                if gap_aware and bar.open > or_high:
                    entry = bar.open
                gaps.append(max(0.0, bar.open - or_high))
            elif bar.low <= or_low:
                side, entry = "short", or_low
                if gap_aware and bar.open < or_low:
                    entry = bar.open
                gaps.append(max(0.0, or_low - bar.open))
            if side is None:
                continue
            i = day_df.index[day_df.sess_min == bar.sess_min][0]
            if side == "long":
                stop, tgt = entry * (1 - stop_pct), entry * (1 + stop_pct * tp_r)
            else:
                stop, tgt = entry * (1 + stop_pct), entry * (1 - stop_pct * tp_r)
            ex_sm, ex_px, reason = fb._simulate_exit(day_df, i, side, entry, stop, tgt, exit_sm)
            trades.append(
                fb.Trade(
                    day,
                    "rth_orb",
                    side,
                    int(bar.sess_min),
                    float(entry),
                    ex_sm,
                    float(ex_px),
                    reason,
                    fb._signed_points(side, entry, ex_px),
                )
            )
            break
    return trades, np.array(gaps)


def main() -> int:
    for sym in ["NQ", "MNQ"]:
        df = fb._load_bars(sym)
        all_days = pd.Index(sorted(df.session_day.unique()))
        spec = fb.SPECS[sym]
        print(f"\n{'=' * 70}\n{sym} — entry-fill realism\n{'=' * 70}")
        res = {}
        for label, ga in [
            ("idealized (fill at OR level)", False),
            ("gap-aware (fill at bar open on gaps)", True),
        ]:
            tr, gaps = orb_gapaware(df, 15, fb.CASH_CLOSE - 15, 0.004, 1.5, ga)
            tdf = fb.trades_to_frame(tr, sym)
            nbd = tdf.groupby("day")[COL].sum()
            sh = fb._daily_sharpe(nbd, all_days)
            res[label] = (len(tdf), tdf[COL].mean(), sh, tdf[COL].sum())
            print(
                f"  {label:<38} n={len(tdf):>5}  avg=${tdf[COL].mean():>7.1f}  "
                f"Sharpe={sh:>5.2f}  total=${tdf[COL].sum():>+10,.0f}"
            )
            if ga:
                g = gaps[gaps > 0]
                pts = spec["tick"]
                print(
                    f"    gap-through frequency: {len(g)}/{len(gaps)} "
                    f"({len(g) / len(gaps) * 100:.0f}% of entries)"
                )
                if len(g):
                    print(
                        f"    gap size when it happens: median {np.median(g):.2f} pts "
                        f"({np.median(g) / pts:.0f} ticks), "
                        f"p90 {np.percentile(g, 90):.2f} pts, max {g.max():.2f} pts"
                    )
        a = res["idealized (fill at OR level)"]
        b = res["gap-aware (fill at bar open on gaps)"]
        print(
            f"  --> Sharpe {a[2]:.2f} -> {b[2]:.2f}   "
            f"avg/trade ${a[1]:.1f} -> ${b[1]:.1f}  "
            f"({(b[1] - a[1]) / abs(a[1]) * 100:+.0f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
