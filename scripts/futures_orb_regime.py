#!/usr/bin/env python3
"""Does a volatility-regime filter rescue the Nasdaq ORB signal's flat years?

The full-sample result: NQ/MNQ RTH ORB has Sharpe ~0.71-0.73, but P&L is
concentrated in 2021 and 2024 while 2022-2023 were flat/negative. Question:
is that a *conditionable* regime (i.e. can we tell ex-ante which days are
worth trading), or is it just luck we can't time?

Two candidate regime variables, both strictly lookahead-free:

  1. trail_vol  -- trailing 20-session realized vol of RTH close-to-close
                   log returns, SHIFTED so day t uses only days t-20..t-1.
  2. or_width   -- the opening-range width as a fraction of price. Known at
                   09:45 ET, i.e. BEFORE the breakout entry. This is the
                   practical one: you can actually observe it live.

We bucket trades by quintile of each and report per-bucket performance, then
test gated variants (skip the dead buckets) and check the gate holds in BOTH
the train and test halves -- a filter that only works in-sample is just a
second layer of overfitting.

Usage:
    python scripts/futures_orb_regime.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import futures_orb_vwap_backtest as fb  # noqa: E402

COL = "net_usd_realistic"
OUT = os.path.join(os.path.dirname(__file__), "..", "reports")


def session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-session regime features. All strictly backward-looking at entry time."""
    rth = df[(df.sess_min >= fb.RTH_OPEN) & (df.sess_min <= fb.CASH_CLOSE)]
    daily = (
        rth.groupby("session_day")
        .agg(
            rth_close=("close", "last"),
            rth_high=("high", "max"),
            rth_low=("low", "min"),
        )
        .reset_index()
    )
    daily["ret"] = np.log(daily.rth_close / daily.rth_close.shift(1))
    # trailing 20d realized vol, SHIFTED: day t sees only t-20..t-1
    daily["trail_vol"] = daily["ret"].rolling(20).std().shift(1) * np.sqrt(252)
    # trailing avg RTH range as % of close (same shift discipline)
    daily["rng_pct"] = (daily.rth_high - daily.rth_low) / daily.rth_close
    daily["trail_rng"] = daily["rng_pct"].rolling(20).mean().shift(1)

    # opening-range width: known at 09:45 ET, before entry -> same-day legal
    orb_win = df[(df.sess_min >= fb.RTH_OPEN) & (df.sess_min < fb.RTH_OPEN + 15)]
    orw = (
        orb_win.groupby("session_day")
        .agg(or_hi=("high", "max"), or_lo=("low", "min"), or_px=("close", "last"))
        .reset_index()
    )
    orw["or_width"] = (orw.or_hi - orw.or_lo) / orw.or_px
    return daily.merge(orw[["session_day", "or_width"]], on="session_day", how="left")


def bucket_report(tdf: pd.DataFrame, all_days: pd.Index, var: str, label: str) -> None:
    t = tdf.dropna(subset=[var]).copy()
    if t.empty:
        print(f"  {label}: no data")
        return
    t["q"] = pd.qcut(t[var], 5, labels=[f"Q{i}" for i in range(1, 6)])
    print(f"\n  --- by {label} quintile (Q1=lowest) ---")
    print(f"  {'bucket':>7} {'n':>5} {'avg$':>9} {'med$':>9} {'hit%':>6} {'Sharpe':>7}")
    for q, g in t.groupby("q", observed=True):
        nbd = g.groupby("day")[COL].sum()
        sh = fb._daily_sharpe(nbd, all_days)
        print(
            f"  {str(q):>7} {len(g):>5} {g[COL].mean():>9.1f} {g[COL].median():>9.1f} "
            f"{(g[COL] > 0).mean() * 100:>5.0f}% {sh:>7.2f}"
        )


def gate_test(tdf: pd.DataFrame, all_days: pd.Index, mask: pd.Series, name: str) -> dict:
    """Evaluate a gated variant; report full / train / test so we can see if the
    gate is real or just in-sample decoration."""
    g = tdf[mask]
    if g.empty:
        return {}
    nbd = g.groupby("day")[COL].sum()
    sh = fb._daily_sharpe(nbd, all_days)
    ts = tdf.sort_values("day")
    cut_day = ts.iloc[int(len(ts) * 0.6)]["day"]
    tr = g[g.day < cut_day]
    te = g[g.day >= cut_day]
    tr_days = pd.Index([d for d in all_days if d < cut_day])
    te_days = pd.Index([d for d in all_days if d >= cut_day])
    sh_tr = fb._daily_sharpe(tr.groupby("day")[COL].sum(), tr_days) if len(tr) else np.nan
    sh_te = fb._daily_sharpe(te.groupby("day")[COL].sum(), te_days) if len(te) else np.nan
    print(
        f"  {name:<34} n={len(g):>5}  avg=${g[COL].mean():>7.1f}  "
        f"Sharpe={sh:>5.2f}  (train {sh_tr:>5.2f} / test {sh_te:>5.2f})"
    )
    return dict(
        gate=name, n=len(g), avg=g[COL].mean(), sharpe=sh, sharpe_train=sh_tr, sharpe_test=sh_te
    )


def per_year(tdf: pd.DataFrame, mask: pd.Series, label: str) -> None:
    g = tdf[mask].copy()
    g["yr"] = pd.to_datetime(g.day).dt.year
    yr = g.groupby("yr")[COL].agg(["size", "sum", "mean"])
    print(f"\n  --- per-year: {label} ---")
    for y, r in yr.iterrows():
        flag = "  <-- was flat/neg unfiltered" if y in (2022, 2023) else ""
        print(
            f"    {int(y)}: n={int(r['size']):>4}  net=${r['sum']:>+9.0f}  "
            f"avg=${r['mean']:>+7.1f}{flag}"
        )


def run(symbol: str) -> None:
    print(f"\n{'#' * 72}\n# {symbol}  RTH ORB — volatility regime analysis\n{'#' * 72}")
    df = fb._load_bars(symbol)
    all_days = pd.Index(sorted(df.session_day.unique()))
    feats = session_features(df)

    trades = fb.backtest_orb(df, fb.RTH_OPEN, 15, fb.CASH_CLOSE - 15, 0.004, 1.5, "rth_orb")
    tdf = fb.trades_to_frame(trades, symbol)
    tdf = tdf.merge(
        feats[["session_day", "trail_vol", "trail_rng", "or_width"]],
        left_on="day",
        right_on="session_day",
        how="left",
    )

    base_nbd = tdf.groupby("day")[COL].sum()
    print(
        f"\n  BASELINE: n={len(tdf)}  avg=${tdf[COL].mean():.1f}  "
        f"Sharpe={fb._daily_sharpe(base_nbd, all_days):.2f}"
    )

    for var, label in [
        ("trail_vol", "trailing 20d realized vol"),
        ("or_width", "opening-range width (live-observable)"),
    ]:
        bucket_report(tdf, all_days, var, label)

    print(f"\n  --- gated variants (train = first 60%, test = last 40%) ---")
    rows = []
    tv = tdf["trail_vol"]
    ow = tdf["or_width"]
    rows.append(gate_test(tdf, all_days, tv.notna(), "baseline (all days w/ vol)"))
    for qq, nm in [(0.2, "20th"), (0.4, "40th")]:
        rows.append(gate_test(tdf, all_days, tv > tv.quantile(qq), f"skip vol < {nm} pctile"))
    rows.append(gate_test(tdf, all_days, tv > tv.quantile(0.6), "top-40% vol only"))
    rows.append(gate_test(tdf, all_days, ow > ow.quantile(0.4), "skip narrow OR (<40th pct)"))
    rows.append(gate_test(tdf, all_days, ow < ow.quantile(0.8), "skip widest OR (>80th pct)"))
    rows.append(
        gate_test(
            tdf, all_days, (tv > tv.quantile(0.4)) & (ow > ow.quantile(0.4)), "vol>40th AND OR>40th"
        )
    )

    # per-year for baseline vs the strongest simple vol gate
    per_year(tdf, tv.notna(), "baseline")
    per_year(tdf, tv > tv.quantile(0.4), "vol > 40th pctile")

    out = pd.DataFrame([r for r in rows if r])
    out["symbol"] = symbol
    return out


def main() -> int:
    frames = []
    for sym in ["NQ", "MNQ"]:
        frames.append(run(sym))
    res = pd.concat(frames, ignore_index=True)
    p = os.path.join(OUT, "futures_orb_regime_gates.csv")
    res.to_csv(p, index=False)
    print(f"\n\nWrote {p}")
    print("\n" + "=" * 72)
    print("HONEST READ: a gate is only real if it improves Sharpe in the TEST half")
    print("too. We tried ~6 gates; if only one works and only in-sample, that is")
    print("multiple-testing noise, not a regime filter.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
