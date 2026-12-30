#!/usr/bin/env python3
"""Does the day's direction carry into the last half hour of MNQ? Rules written before any result.

Registered 2026-12-30, from the research plan (after Gao, Han, Li and Zhou 2018 and Baltussen, Da,
Lammers and Martens 2021):

  signal   sign of the move from the previous 16:00 close to 15:30 ET (close of the 15:29 bar)
  trade    one contract: in at the open of the 15:30 bar, out at the close of the 15:59 bar
  cost     $4 a round trip
  days     full sessions only (at least 385 of 390 regular minutes). Contract-roll days are skipped,
           because the jump between contracts is not a price move: in March, June, September and
           December, the day from the 8th to the 21st with the largest jump from the previous 17:00
           close to the 18:00 open.
  split    fit 2019-2023, held out 2024 to July 2026

Three variants, no others:
  all        every day
  big_move   only if the move is larger than its median over the previous 60 days
  high_vol   only if realized volatility 09:30-15:30 is above its median over the previous 60 days

The variant with the best net t on the fit period goes to the held-out period, along with "all" for
reference. It passes only if, held out, net of cost: t >= 2.5; every calendar year positive; at least
250 trades; deflated Sharpe >= 0.95 counting all three variants. Any miss is a fail, with no tuning.

    python scripts/research/last_half_hour.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.research.drl_mnq import evaluate as E  # noqa: E402

BARS = REPO / "data" / "futures_bars" / "MNQ_1min.parquet"
OUT = REPO / "reports" / "last_half_hour"
OPEN, DECIDE, CLOSE = 930, 1290, 1319  # minutes since 18:00 ET: 09:30, 15:30, 15:59
COST, POINT, LOOKBACK, SPLIT = 4.0, 2.0, 60, "2024-01-01"
VARIANTS = ("all", "big_move", "high_vol")


def roll_days(gap: pd.Series) -> list:
    """The day with the largest overnight contract jump in each roll window."""
    d = pd.to_datetime(gap.index)
    win = gap[d.month.isin([3, 6, 9, 12]) & (d.day >= 8) & (d.day <= 21)].abs()
    if win.empty:
        return []
    return list(win.groupby(win.index.str[:7]).idxmax())


def build(df: pd.DataFrame) -> pd.DataFrame:
    """One row per tradable day: the signal, the filters (earlier days only) and dollars."""
    df = df.sort_values(["session_day", "sess_min"])
    first = df.groupby("session_day")["open"].first()
    last = df.groupby("session_day")["close"].last()
    gap = np.log(first / last.shift(1)).dropna()
    rth = df[(df["sess_min"] >= OPEN) & (df["sess_min"] <= CLOSE)]
    c = rth.pivot(index="session_day", columns="sess_min", values="close")
    c = c.reindex(columns=range(OPEN, CLOSE + 1))
    o = rth[rth["sess_min"] == DECIDE].set_index("session_day")["open"].reindex(c.index)
    n = c.notna().sum(axis=1)
    f = c.ffill(axis=1)
    out = pd.DataFrame(index=c.index)
    out["move"] = np.log(f[DECIDE - 1] / f[CLOSE].shift(1)) * 1e4
    out["vol"] = np.log(f.loc[:, OPEN : DECIDE - 1]).diff(axis=1).std(axis=1) * 1e4
    out["entry"], out["exit"] = o, c[CLOSE]
    out["late_entry"] = c[DECIDE]  # one minute later, as a check only
    ok = (n >= 385) & out["entry"].notna() & out["exit"].notna() & out["move"].notna()
    out = out[ok & ~out.index.isin(roll_days(gap))]

    def med(s):
        return s.shift(1).rolling(LOOKBACK, min_periods=LOOKBACK).median()

    out["all"] = True
    out["big_move"] = out["move"].abs() > med(out["move"].abs())
    out["high_vol"] = out["vol"] > med(out["vol"])
    out = out[med(out["vol"]).notna()]  # the same days for every variant
    out["side"] = np.sign(out["move"])
    out["gross"] = out["side"] * (out["exit"] - out["entry"]) * POINT
    out["net"] = out["gross"] - COST * out["side"].abs()
    return out


def score(d: pd.DataFrame, variant: str, srs=None) -> dict:
    on = d[variant] & (d["side"] != 0)
    daily = d["net"].where(on, 0.0).to_numpy()
    x = d.loc[on, "net"]
    lo, hi = E.stationary_bootstrap_ci(daily)
    return {
        "variant": variant,
        "trades": len(x),
        "gross_per_trade": d.loc[on, "gross"].mean(),
        "net_per_trade": x.mean(),
        "net_usd": x.sum(),
        "t": x.mean() / x.std(ddof=1) * np.sqrt(len(x)),
        "hit": (x > 0).mean(),
        "sharpe": E.sharpe(daily),
        "sharpe_lo": lo,
        "sharpe_hi": hi,
        "dsr": E.deflated_sharpe(daily, len(VARIANTS), srs),
        "daily_sr": daily.mean() / daily.std(ddof=1),
        "max_dd": E.max_drawdown(daily),
        "by_year": x.groupby(x.index.str[:4]).sum().round(0).to_dict(),
    }


def main() -> int:
    df = pd.read_parquet(BARS, columns=["session_day", "sess_min", "open", "close"])
    d = build(df)
    fit, held = d[d.index < SPLIT], d[d.index >= SPLIT]
    f = pd.DataFrame([score(fit, v) for v in VARIANTS]).set_index("variant")
    best = f["t"].idxmax()
    names = list(dict.fromkeys(["all", best]))
    h = pd.DataFrame([score(held, v, f["daily_sr"].to_numpy()) for v in names]).set_index("variant")
    pd.set_option("display.width", 200, "display.max_columns", 30)
    for title, t in (("Fit 2019-2023", f), ("Held out 2024 to July 2026", h)):
        print(f"\n{title}\n{t.drop(columns=['by_year', 'daily_sr']).round(3).to_string()}")
        for v, r in t.iterrows():
            print(f"  {v} by year: {r['by_year']}")
    r = h.loc[best]
    checks = {
        "t >= 2.5": r["t"] >= 2.5,
        "every year positive": all(v > 0 for v in r["by_year"].values()),
        ">= 250 trades": r["trades"] >= 250,
        "deflated Sharpe >= 0.95": r["dsr"] >= 0.95,
    }
    print(f"\nChosen on the fit period: {best}")
    for k, v in checks.items():
        print(f"  {'pass' if v else 'MISS'}  {k}")
    print("RESULT:", "PASS" if all(checks.values()) else "FAIL")
    OUT.mkdir(parents=True, exist_ok=True)
    both = pd.concat({"fit": f, "held_out": h}, names=["period"]).drop(columns="daily_sr")
    both.round(4).to_csv(OUT / "summary.csv")
    d[["side", *VARIANTS, "gross", "net"]].round(2).to_csv(OUT / "daily.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
