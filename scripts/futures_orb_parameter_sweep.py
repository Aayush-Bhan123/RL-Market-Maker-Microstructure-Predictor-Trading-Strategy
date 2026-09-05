#!/usr/bin/env python3
"""Robustness sweep for the Nasdaq RTH opening-range breakout."""
from __future__ import annotations

import argparse
import itertools
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import futures_orb_vwap_backtest as fb  # noqa: E402

OUT = os.path.join(
    os.path.dirname(__file__), "..", "reports", "futures_orb_parameter_sweep.csv"
)


def run_symbol(symbol: str) -> list[dict]:
    bars = fb._load_bars(symbol)
    all_days = pd.Index(sorted(bars["session_day"].unique()))
    rows = []
    grid = itertools.product(
        (5, 15, 30),
        (0.002, 0.004, 0.006),
        (1.0, 1.5, 2.0),
    )
    for or_minutes, stop_pct, tp_r in grid:
        trades = fb.backtest_orb(
            bars,
            fb.RTH_OPEN,
            or_minutes,
            fb.CASH_CLOSE - 15,
            stop_pct,
            tp_r,
            "rth_orb",
        )
        frame = fb.trades_to_frame(trades, symbol)
        daily_pnl = frame.groupby("day")["net_usd_realistic"].sum()
        sharpe = fb._daily_sharpe(daily_pnl, all_days)
        rows.append(
            {
                "symbol": symbol,
                "or_minutes": or_minutes,
                "stop_pct": stop_pct,
                "tp_r": tp_r,
                "n": len(frame),
                "avg_net": frame["net_usd_realistic"].mean(),
                "total_net": frame["net_usd_realistic"].sum(),
                "sharpe": sharpe,
                "positive": sharpe > 0,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="*", default=["NQ", "MNQ"])
    args = parser.parse_args()

    result = pd.DataFrame(
        row for symbol in args.symbols for row in run_symbol(symbol.upper())
    )
    result.to_csv(OUT, index=False)

    counts = result.groupby("symbol")["positive"].agg(["sum", "count"])
    print(counts.to_string())
    if {"NQ", "MNQ"}.issubset(result["symbol"].unique()):
        paired = result.pivot_table(
            index=["or_minutes", "stop_pct", "tp_r"],
            columns="symbol",
            values="sharpe",
        )
        both = int(((paired["NQ"] > 0) & (paired["MNQ"] > 0)).sum())
        print(f"positive in both: {both} of {len(paired)}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())