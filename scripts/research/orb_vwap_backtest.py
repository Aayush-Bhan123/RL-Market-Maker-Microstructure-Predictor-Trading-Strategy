#!/usr/bin/env python3
"""Step-1 feasibility backtest: Opening-Range Breakout + VWAP reclaim on the underlying.

This is the HONEST first-pass test before spending a dollar (or a day) on 0DTE
option data. The 0DTE trade would be an option, but the *signal* fires off the
underlying (SPY/QQQ). If the directional signal isn't predictive net of costs on
the underlying, no option structure can save it — so we test the signal alone
first.

Two signals, evaluated independently:

1. Opening-Range Breakout (ORB / "opening drive"):
   - Mark the high/low of the first ``or_minutes`` of RTH.
   - LONG when price breaks above the range high; SHORT when it breaks below.
   - One trade per day (first break only), stop at the opposite side of the
     range (or a fixed %), take-profit at R multiple, force-exit at ``exit_min``.

2. VWAP reclaim/reject:
   - Track session VWAP (cumulative price*vol / cumulative vol).
   - LONG when price closes back above VWAP after being below (reclaim).
   - SHORT when price closes back below VWAP after being above (reject).
   - Same stop/target/EOD exit machinery.

Costs: every round trip pays ``cost_bps`` (models crossing the spread on entry
AND exit + fees). This is the number DanveerS was right about — "exit crosses
kill profit." We report gross AND net so the cost drag is explicit.

Usage:
    python scripts/research/orb_vwap_backtest.py --symbol SPY
    python scripts/research/orb_vwap_backtest.py --symbol SPY --or-minutes 30 --cost-bps 3
    python scripts/research/orb_vwap_backtest.py --symbol QQQ --stop-pct 0.003 --tp-r 1.5
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]

DATA_DIR = REPO / "data"


@dataclass
class Trade:
    day: str
    signal: str  # "ORB" or "VWAP"
    side: str  # "long" or "short"
    entry_time: str
    entry_px: float
    exit_time: str
    exit_px: float
    exit_reason: str  # "target" | "stop" | "eod"
    gross_ret: float  # signed return in the trade's favor, before costs
    net_ret: float  # after cost_bps round trip


def _load_bars(symbol: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{symbol}_1min.csv.gz")
    if not os.path.exists(path):
        raise SystemExit(f"No data file: {path}")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["day"] = df["date"].dt.strftime("%Y-%m-%d")
    df["minute"] = df["date"].dt.hour * 60 + df["date"].dt.minute
    return df


def _session_vwap(day_df: pd.DataFrame) -> pd.Series:
    typical = (day_df["high"] + day_df["low"] + day_df["close"]) / 3.0
    cum_pv = (typical * day_df["volume"]).cumsum()
    cum_v = day_df["volume"].cumsum().replace(0, np.nan)
    return cum_pv / cum_v


def _simulate_exit(
    day_df: pd.DataFrame,
    start_idx: int,
    side: str,
    entry_px: float,
    stop_px: float,
    target_px: float,
    exit_minute: int,
) -> tuple:
    """Walk forward bar-by-bar from entry; return (exit_time, exit_px, reason)."""
    for j in range(start_idx + 1, len(day_df)):
        bar = day_df.iloc[j]
        # Conservative intrabar ordering: assume stop can hit before target.
        if side == "long":
            if bar["low"] <= stop_px:
                return bar["date"], stop_px, "stop"
            if bar["high"] >= target_px:
                return bar["date"], target_px, "target"
        else:
            if bar["high"] >= stop_px:
                return bar["date"], stop_px, "stop"
            if bar["low"] <= target_px:
                return bar["date"], target_px, "target"
        if bar["minute"] >= exit_minute:
            return bar["date"], bar["close"], "eod"
    last = day_df.iloc[-1]
    return last["date"], last["close"], "eod"


def _signed_return(side: str, entry_px: float, exit_px: float) -> float:
    raw = (exit_px - entry_px) / entry_px
    return raw if side == "long" else -raw


def backtest_orb(
    df: pd.DataFrame, or_minutes: int, stop_pct: float, tp_r: float, exit_min: int, cost_bps: float
) -> List[Trade]:
    trades: List[Trade] = []
    open_min = 9 * 60 + 30
    or_end = open_min + or_minutes
    for day, day_df in df.groupby("day"):
        day_df = day_df.reset_index(drop=True)
        or_bars = day_df[(day_df["minute"] >= open_min) & (day_df["minute"] < or_end)]
        if len(or_bars) < max(2, or_minutes // 2):
            continue
        or_high = or_bars["high"].max()
        or_low = or_bars["low"].min()
        post = day_df[day_df["minute"] >= or_end]
        for i in range(len(post)):
            bar = post.iloc[i]
            side = None
            if bar["high"] >= or_high:
                side, entry_px = "long", or_high
            elif bar["low"] <= or_low:
                side, entry_px = "short", or_low
            if side is None:
                continue
            start_idx = day_df.index[day_df["date"] == bar["date"]][0]
            if side == "long":
                stop_px = entry_px * (1 - stop_pct)
                target_px = entry_px * (1 + stop_pct * tp_r)
            else:
                stop_px = entry_px * (1 + stop_pct)
                target_px = entry_px * (1 - stop_pct * tp_r)
            ex_time, ex_px, reason = _simulate_exit(
                day_df, start_idx, side, entry_px, stop_px, target_px, exit_min
            )
            gross = _signed_return(side, entry_px, ex_px)
            net = gross - cost_bps / 1e4
            trades.append(
                Trade(
                    day,
                    "ORB",
                    side,
                    str(bar["date"]),
                    entry_px,
                    str(ex_time),
                    ex_px,
                    reason,
                    gross,
                    net,
                )
            )
            break  # one ORB trade per day (first break)
    return trades


def backtest_vwap(
    df: pd.DataFrame,
    stop_pct: float,
    tp_r: float,
    exit_min: int,
    cost_bps: float,
    warmup_min: int = 15,
) -> List[Trade]:
    trades: List[Trade] = []
    open_min = 9 * 60 + 30
    for day, day_df in df.groupby("day"):
        day_df = day_df.reset_index(drop=True)
        if len(day_df) < 30:
            continue
        vwap = _session_vwap(day_df)
        prev_above = None
        traded = False
        for i in range(len(day_df)):
            bar = day_df.iloc[i]
            if bar["minute"] < open_min + warmup_min:
                prev_above = bar["close"] > vwap.iloc[i]
                continue
            if traded or bar["minute"] >= exit_min:
                continue
            above = bar["close"] > vwap.iloc[i]
            side = None
            if prev_above is not None and above and not prev_above:
                side, entry_px = "long", bar["close"]  # reclaim
            elif prev_above is not None and not above and prev_above:
                side, entry_px = "short", bar["close"]  # reject
            prev_above = above
            if side is None:
                continue
            if side == "long":
                stop_px = entry_px * (1 - stop_pct)
                target_px = entry_px * (1 + stop_pct * tp_r)
            else:
                stop_px = entry_px * (1 + stop_pct)
                target_px = entry_px * (1 - stop_pct * tp_r)
            ex_time, ex_px, reason = _simulate_exit(
                day_df, i, side, entry_px, stop_px, target_px, exit_min
            )
            gross = _signed_return(side, entry_px, ex_px)
            net = gross - cost_bps / 1e4
            trades.append(
                Trade(
                    day,
                    "VWAP",
                    side,
                    str(bar["date"]),
                    entry_px,
                    str(ex_time),
                    ex_px,
                    reason,
                    gross,
                    net,
                )
            )
            traded = True  # one VWAP trade per day
    return trades


def _report(name: str, trades: List[Trade]) -> None:
    if not trades:
        print(f"\n{name}: no trades generated.")
        return
    g = np.array([t.gross_ret for t in trades])
    n = np.array([t.net_ret for t in trades])
    wins = n > 0
    reasons = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
    print(f"\n{'=' * 62}\n{name}  ({len(trades)} trades)\n{'=' * 62}")
    print(f"  Hit rate (net):     {wins.mean() * 100:5.1f}%")
    print(f"  Avg gross/trade:    {g.mean() * 1e4:+7.2f} bps")
    print(f"  Avg net/trade:      {n.mean() * 1e4:+7.2f} bps")
    print(f"  Median net/trade:   {np.median(n) * 1e4:+7.2f} bps")
    print(f"  Total net (sum):    {n.sum() * 1e4:+7.1f} bps  ({n.sum() * 100:+.2f}%)")
    if n.std() > 0:
        sharpe = n.mean() / n.std() * np.sqrt(252)
        print(f"  Sharpe (ann, ~1/day): {sharpe:+.2f}")
    gp = g[g > 0].sum()
    gl = -g[g < 0].sum()
    print(f"  Profit factor (gross): {gp / gl:.2f}" if gl > 0 else "  Profit factor: inf")
    print(f"  Exit mix: {reasons}")
    best = max(trades, key=lambda t: t.net_ret)
    worst = min(trades, key=lambda t: t.net_ret)
    print(f"  Best:  {best.day} {best.side} {best.net_ret * 1e4:+.0f}bps ({best.exit_reason})")
    print(f"  Worst: {worst.day} {worst.side} {worst.net_ret * 1e4:+.0f}bps ({worst.exit_reason})")


def main() -> int:
    p = argparse.ArgumentParser(description="ORB + VWAP feasibility backtest (underlying)")
    p.add_argument("--symbol", default="SPY")
    p.add_argument("--or-minutes", type=int, default=15, help="opening range length (min)")
    p.add_argument("--stop-pct", type=float, default=0.004, help="stop distance as frac of price")
    p.add_argument("--tp-r", type=float, default=1.5, help="take-profit as multiple of stop")
    p.add_argument(
        "--exit-min",
        type=int,
        default=15 * 60 + 45,
        help="force-exit minute-of-day (default 15:45)",
    )
    p.add_argument(
        "--cost-bps", type=float, default=2.0, help="round-trip cost in bps (spread cross + fees)"
    )
    args = p.parse_args()

    df = _load_bars(args.symbol)
    n_days = df["day"].nunique()
    print(
        f"Loaded {args.symbol}: {len(df)} bars over {n_days} trading days "
        f"({df['day'].min()} -> {df['day'].max()})"
    )
    print(
        f"Params: OR={args.or_minutes}min stop={args.stop_pct * 100:.2f}% "
        f"tp={args.tp_r}R exit={args.exit_min // 60}:{args.exit_min % 60:02d} "
        f"cost={args.cost_bps}bps round-trip"
    )

    orb = backtest_orb(df, args.or_minutes, args.stop_pct, args.tp_r, args.exit_min, args.cost_bps)
    vwap = backtest_vwap(df, args.stop_pct, args.tp_r, args.exit_min, args.cost_bps)
    _report(f"Opening-Range Breakout ({args.symbol})", orb)
    _report(f"VWAP reclaim/reject ({args.symbol})", vwap)

    print(f"\n{'-' * 62}")
    print("HONEST READ: a signal needs positive AVG NET/trade and a Sharpe")
    print("that survives costs to be worth pursuing with real 0DTE option data.")
    print("Negative net = the signal doesn't beat the spread cross. Stop here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
