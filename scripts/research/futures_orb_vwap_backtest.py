#!/usr/bin/env python3
"""Futures-aware ORB + VWAP-reclaim backtest on real MES/ES/MNQ/NQ tick bars.

Runs the SAME signal logic as scripts/research/orb_vwap_backtest.py (the equities feasibility
test) but on real CME futures 1-min bars built by scripts/research/futures_build_bars.py, with:

  * correct point values / tick sizes / commissions per contract,
  * P&L in POINTS -> dollars (not equity bps), reported under 3 cost models,
  * two opening ranges: RTH (09:30 ET) and Globex (18:00 ET overnight),
  * honest diagnostics: mean vs median, outlier-day concentration, per-year
    walk-forward, and a train/test out-of-sample split.

We trade the FUTURE outright, 1 contract. This is the signal test: if the
directional futures signal isn't predictive net of futures costs, no 0DTE option
structure downstream can rescue it.

Usage:
    python scripts/research/futures_orb_vwap_backtest.py                       # full matrix
    python scripts/research/futures_orb_vwap_backtest.py --symbols MES --strategies rth_orb
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]

BARS_DIR = REPO / "data" / "futures_bars"
OUT_DIR = REPO / "reports"

# Contract specs. tick_size confirmed from reference/contracts.parquet (0.25 all).
# point_value from reference/products.parquet unit_of_measure_qty.
# commission = per-side all-in (commission + exchange + NFA), typical retail.
SPECS = {
    "MES": dict(point_value=5.0, tick=0.25, commission=0.62),
    "ES": dict(point_value=50.0, tick=0.25, commission=2.25),
    "MNQ": dict(point_value=2.0, tick=0.25, commission=0.62),
    "NQ": dict(point_value=20.0, tick=0.25, commission=2.25),
}

# Cost models: slippage in TICKS per side (crossing the book on entry AND exit).
COST_MODELS = {
    "optimistic": 0,  # commission only, passive/limit fills
    "realistic": 1,  # 1 tick slip per side
    "pessimistic": 2,  # 2 ticks slip per side
}

# sess_min landmarks (minutes since 18:00 ET Globex open):
RTH_OPEN = 930  # 09:30 ET
CASH_CLOSE = 1320  # 16:00 ET
GLOBEX_OPEN = 0  # 18:00 ET


@dataclass
class Trade:
    day: str
    strategy: str
    side: str  # "long"/"short"
    entry_sm: int
    entry_px: float
    exit_sm: int
    exit_px: float
    exit_reason: str  # target | stop | eod
    gross_points: float  # signed points in trade's favor, pre-cost


def _load_bars(symbol: str) -> pd.DataFrame:
    path = os.path.join(BARS_DIR, f"{symbol}_1min.parquet")
    if not os.path.exists(path):
        raise SystemExit(f"No bars: {path}  (run futures_build_bars.py first)")
    df = pd.read_parquet(path)
    return df.sort_values(["session_day", "sess_min"]).reset_index(drop=True)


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
    exit_sm: int,
) -> tuple:
    """Walk forward bar-by-bar. Conservative: stop is checked before target."""
    sm = day_df["sess_min"].values
    hi = day_df["high"].values
    lo = day_df["low"].values
    cl = day_df["close"].values
    for j in range(start_idx + 1, len(day_df)):
        if side == "long":
            if lo[j] <= stop_px:
                return int(sm[j]), stop_px, "stop"
            if hi[j] >= target_px:
                return int(sm[j]), target_px, "target"
        else:
            if hi[j] >= stop_px:
                return int(sm[j]), stop_px, "stop"
            if lo[j] <= target_px:
                return int(sm[j]), target_px, "target"
        if sm[j] >= exit_sm:
            return int(sm[j]), cl[j], "eod"
    return int(sm[-1]), cl[-1], "eod"


def _signed_points(side: str, entry_px: float, exit_px: float) -> float:
    d = exit_px - entry_px
    return d if side == "long" else -d


def backtest_orb(
    df: pd.DataFrame,
    open_sm: int,
    or_minutes: int,
    exit_sm: int,
    stop_pct: float,
    tp_r: float,
    strategy: str,
    min_or_bars: int = 3,
) -> List[Trade]:
    """First-break opening-range breakout. open_sm = OR window start (sess_min)."""
    or_end = open_sm + or_minutes
    trades: List[Trade] = []
    for day, day_df in df.groupby("session_day"):
        day_df = day_df.reset_index(drop=True)
        or_bars = day_df[(day_df["sess_min"] >= open_sm) & (day_df["sess_min"] < or_end)]
        if len(or_bars) < min_or_bars:
            continue
        or_high = or_bars["high"].max()
        or_low = or_bars["low"].min()
        post = day_df[(day_df["sess_min"] >= or_end) & (day_df["sess_min"] < exit_sm)]
        for _, bar in post.iterrows():
            side = entry_px = None
            if bar["high"] >= or_high:
                side, entry_px = "long", or_high
            elif bar["low"] <= or_low:
                side, entry_px = "short", or_low
            if side is None:
                continue
            start_idx = day_df.index[day_df["sess_min"] == bar["sess_min"]][0]
            if side == "long":
                stop_px, target_px = entry_px * (1 - stop_pct), entry_px * (1 + stop_pct * tp_r)
            else:
                stop_px, target_px = entry_px * (1 + stop_pct), entry_px * (1 - stop_pct * tp_r)
            ex_sm, ex_px, reason = _simulate_exit(
                day_df, start_idx, side, entry_px, stop_px, target_px, exit_sm
            )
            trades.append(
                Trade(
                    day,
                    strategy,
                    side,
                    int(bar["sess_min"]),
                    float(entry_px),
                    ex_sm,
                    float(ex_px),
                    reason,
                    _signed_points(side, entry_px, ex_px),
                )
            )
            break  # one ORB trade per day (first break)
    return trades


def backtest_vwap(
    df: pd.DataFrame,
    exit_sm: int,
    stop_pct: float,
    tp_r: float,
    warmup_min: int = 15,
    strategy: str = "rth_vwap",
) -> List[Trade]:
    """RTH VWAP reclaim/reject; VWAP anchored at RTH open."""
    trades: List[Trade] = []
    for day, full in df.groupby("session_day"):
        day_df = full[(full["sess_min"] >= RTH_OPEN) & (full["sess_min"] < exit_sm)].reset_index(
            drop=True
        )
        if len(day_df) < 30:
            continue
        vwap = _session_vwap(day_df)
        prev_above: Optional[bool] = None
        traded = False
        for i in range(len(day_df)):
            bar = day_df.iloc[i]
            if bar["sess_min"] < RTH_OPEN + warmup_min:
                prev_above = bar["close"] > vwap.iloc[i]
                continue
            if traded:
                break
            above = bar["close"] > vwap.iloc[i]
            side = entry_px = None
            if prev_above is not None and above and not prev_above:
                side, entry_px = "long", bar["close"]
            elif prev_above is not None and not above and prev_above:
                side, entry_px = "short", bar["close"]
            prev_above = above
            if side is None:
                continue
            if side == "long":
                stop_px, target_px = entry_px * (1 - stop_pct), entry_px * (1 + stop_pct * tp_r)
            else:
                stop_px, target_px = entry_px * (1 + stop_pct), entry_px * (1 - stop_pct * tp_r)
            ex_sm, ex_px, reason = _simulate_exit(
                day_df, i, side, entry_px, stop_px, target_px, exit_sm
            )
            trades.append(
                Trade(
                    day,
                    strategy,
                    side,
                    int(bar["sess_min"]),
                    float(entry_px),
                    ex_sm,
                    float(ex_px),
                    reason,
                    _signed_points(side, entry_px, ex_px),
                )
            )
            traded = True
    return trades


def trades_to_frame(trades: List[Trade], symbol: str) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    df = pd.DataFrame([t.__dict__ for t in trades])
    spec = SPECS[symbol]
    df["symbol"] = symbol
    df["notional"] = df["entry_px"] * spec["point_value"]
    df["gross_usd"] = df["gross_points"] * spec["point_value"]
    df["gross_bps"] = df["gross_points"] / df["entry_px"] * 1e4
    for cm, slip_ticks in COST_MODELS.items():
        rt_cost = 2 * spec["commission"] + 2 * slip_ticks * spec["tick"] * spec["point_value"]
        df[f"net_usd_{cm}"] = df["gross_usd"] - rt_cost
    return df


def _daily_sharpe(net_by_day: pd.Series, all_days: pd.Index) -> float:
    """Account Sharpe: reindex to every session (0 on no-trade days), annualize."""
    s = net_by_day.reindex(all_days, fill_value=0.0)
    if s.std(ddof=1) == 0 or len(s) < 2:
        return float("nan")
    return s.mean() / s.std(ddof=1) * np.sqrt(252)


def report_strategy(
    name: str, tdf: pd.DataFrame, all_days: pd.Index, cost: str = "realistic"
) -> dict:
    if tdf.empty:
        print(f"\n{name}: no trades.")
        return {}
    col = f"net_usd_{cost}"
    net = tdf[col].values
    gross = tdf["gross_usd"].values
    net_by_day = tdf.groupby("day")[col].sum()
    wins = net > 0
    reasons = tdf["exit_reason"].value_counts().to_dict()
    total = net.sum()
    # outlier concentration: share of total from top-5 P&L days
    day_pnl = net_by_day.sort_values(ascending=False)
    top5 = day_pnl.head(5).sum()
    net_ex_top5_by_day = net_by_day.copy()
    net_ex_top5_by_day[day_pnl.head(5).index] = 0.0
    sharpe = _daily_sharpe(net_by_day, all_days)
    sharpe_ex5 = _daily_sharpe(net_ex_top5_by_day, all_days)
    gp = gross[gross > 0].sum()
    gl = -gross[gross < 0].sum()
    pf = gp / gl if gl > 0 else float("inf")
    print(f"\n{'=' * 68}\n{name}   [{cost} costs]  ({len(tdf)} trades)\n{'=' * 68}")
    print(f"  Hit rate (net):        {wins.mean() * 100:5.1f}%")
    print(
        f"  Avg net / trade:       ${net.mean():+8.2f}   ({tdf['gross_bps'].mean():+.2f} gross bps)"
    )
    print(f"  Median net / trade:    ${np.median(net):+8.2f}")
    print(f"  Total net:             ${total:+10.2f}  over {tdf['day'].nunique()} trade-days")
    print(f"  Account Sharpe (ann):  {sharpe:+.2f}")
    print(f"  Profit factor (gross): {pf:.2f}")
    print(f"  Exit mix: {reasons}")
    print("  --- overfit / concentration checks ---")
    print(
        f"  Top-5 days = {top5 / total * 100 if total else 0:5.1f}% of total net "
        f"(${top5:+.0f} of ${total:+.0f})"
    )
    print(
        f"  Sharpe excl. top-5 days: {sharpe_ex5:+.2f}"
        f"   {'<-- edge is outlier-driven' if sharpe > 0 and sharpe_ex5 < 0.5 else ''}"
    )
    # per-year walk-forward
    tdf = tdf.copy()
    tdf["year"] = pd.to_datetime(tdf["day"]).dt.year
    yr = tdf.groupby("year").agg(
        n=("day", "size"),
        net=(col, "sum"),
        avg=(col, "mean"),
        hit=(col, lambda s: (s > 0).mean() * 100),
    )
    print("  --- per-year (walk-forward) ---")
    for y, r in yr.iterrows():
        print(
            f"    {int(y)}: n={int(r['n']):4d}  net=${r['net']:+9.0f}  "
            f"avg=${r['avg']:+7.2f}  hit={r['hit']:4.0f}%"
        )
    # train/test OOS split (chronological 60/40)
    tdf_sorted = tdf.sort_values("day")
    cut = int(len(tdf_sorted) * 0.6)
    tr, te = tdf_sorted.iloc[:cut], tdf_sorted.iloc[cut:]
    print("  --- OOS split (chrono 60/40) ---")
    print(
        f"    TRAIN {tr['day'].min()}..{tr['day'].max()}  avg=${tr[col].mean():+7.2f}  "
        f"hit={(tr[col] > 0).mean() * 100:4.0f}%  total=${tr[col].sum():+8.0f}"
    )
    print(
        f"    TEST  {te['day'].min()}..{te['day'].max()}  avg=${te[col].mean():+7.2f}  "
        f"hit={(te[col] > 0).mean() * 100:4.0f}%  total=${te[col].sum():+8.0f}"
        f"   {'<-- OOS avg negative' if te[col].mean() < 0 else ''}"
    )
    return dict(
        strategy=name,
        cost=cost,
        n=len(tdf),
        hit=wins.mean() * 100,
        avg_net=net.mean(),
        med_net=float(np.median(net)),
        total=total,
        sharpe=sharpe,
        sharpe_ex5=sharpe_ex5,
        pf=pf,
        top5_share=top5 / total * 100 if total else 0,
        test_avg=te[col].mean(),
        test_total=te[col].sum(),
    )


def run_symbol(
    symbol: str,
    strategies: List[str],
    or_minutes: int,
    glob_or_minutes: int,
    stop_pct: float,
    tp_r: float,
    costs: List[str],
    all_trades: list,
    summary: list,
) -> None:
    df = _load_bars(symbol)
    all_days = pd.Index(sorted(df["session_day"].unique()))
    print(
        f"\n\n#################### {symbol}  "
        f"({df['session_day'].nunique()} sessions "
        f"{all_days.min()}..{all_days.max()}) ####################"
    )
    builders = {}
    if "rth_orb" in strategies:
        builders["rth_orb"] = backtest_orb(
            df, RTH_OPEN, or_minutes, CASH_CLOSE - 15, stop_pct, tp_r, "rth_orb"
        )
    if "globex_orb" in strategies:
        # overnight ORB: break the 18:00 ET range, force-flat at RTH open (pure overnight)
        builders["globex_orb"] = backtest_orb(
            df, GLOBEX_OPEN, glob_or_minutes, RTH_OPEN, stop_pct, tp_r, "globex_orb"
        )
    if "rth_vwap" in strategies:
        builders["rth_vwap"] = backtest_vwap(
            df, CASH_CLOSE - 15, stop_pct, tp_r, strategy="rth_vwap"
        )
    for strat, trades in builders.items():
        tdf = trades_to_frame(trades, symbol)
        if not tdf.empty:
            all_trades.append(tdf)
        for cost in costs:
            row = report_strategy(f"{symbol} {strat}", tdf, all_days, cost)
            if row:
                row["symbol"] = symbol
                summary.append(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=list(SPECS))
    ap.add_argument("--strategies", nargs="*", default=["rth_orb", "globex_orb", "rth_vwap"])
    ap.add_argument("--costs", nargs="*", default=list(COST_MODELS))
    ap.add_argument("--or-minutes", type=int, default=15)
    ap.add_argument("--globex-or-minutes", type=int, default=15)
    ap.add_argument("--stop-pct", type=float, default=0.004)
    ap.add_argument("--tp-r", type=float, default=1.5)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    all_trades: list = []
    summary: list = []
    for sym in args.symbols:
        run_symbol(
            sym,
            args.strategies,
            args.or_minutes,
            args.globex_or_minutes,
            args.stop_pct,
            args.tp_r,
            args.costs,
            all_trades,
            summary,
        )

    if all_trades:
        alltr = pd.concat(all_trades, ignore_index=True)
        tpath = os.path.join(OUT_DIR, "futures_orb_vwap_trades.csv")
        alltr.to_csv(tpath, index=False)
        print(f"\n\nWrote {len(alltr)} trades -> {tpath}")
    if summary:
        sdf = pd.DataFrame(summary)
        spath = os.path.join(OUT_DIR, "futures_orb_vwap_summary.csv")
        sdf.to_csv(spath, index=False)
        print(f"Wrote summary -> {spath}")
        print("\n" + "=" * 68 + "\nMASTER SUMMARY (realistic costs)\n" + "=" * 68)
        r = sdf[sdf["cost"] == "realistic"][
            [
                "symbol",
                "strategy",
                "n",
                "hit",
                "avg_net",
                "med_net",
                "sharpe",
                "sharpe_ex5",
                "top5_share",
                "test_avg",
            ]
        ]
        with pd.option_context("display.float_format", lambda v: f"{v:.2f}", "display.width", 200):
            print(r.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
