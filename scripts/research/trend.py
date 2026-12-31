#!/usr/bin/env python3
"""Trend following: buy what has gone up, sell what has gone down. Does it make money after costs?

It has the longest record of all the ideas in the research (Moskowitz, Ooi and Pedersen 2012; Hurst,
Ooi and Pedersen 2017). This is that rule, with nothing tuned, on funds the bot's account can trade.

Registered 2026-12-30, before any result:

  funds    16, four each for stocks, bonds, commodities and currencies, with Alpaca's daily prices
           from 2016 to 2026-07-24. The days after that stay sealed. The first year is only used to
           look back on.
  signal   The average of three signs: is the fund up or down over the last 21, 63 and 252 days,
           after what cash earned (BIL, a fund of Treasury bills)?
  size     The same risk for each: the signal divided by the volatility of the last 63 days. The whole
           is scaled to a predicted volatility of 10% a year, at most twice the account.
  trading  Decided once a week after the last close, traded at the close of the next day.
  costs    3 basis points a side. What is sold short pays 0.5% a year and earns no interest.
  marks    On the t of the weekly result above cash. 1.65 or more: CONFIRMED, it goes on the paper
           account. Zero or less: CONTRADICTED. Between them: OPEN.

Shown beside it, deciding nothing: the same rule without selling short, with the account's own money
only; the same funds always held, sized the same way; and SPY.

The same rule is to run on Databento's daily futures prices since 2010, once they arrive.

    python scripts/research/alpaca_history.py --timeframes 1Day \\
        --symbols SPY,IWM,EFA,EEM,IEF,TLT,LQD,HYG,GLD,SLV,USO,DBA,FXE,FXY,FXB,FXA,BIL
    python scripts/research/trend.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PRICES = REPO / "data" / "alpaca_history" / "1Day"
END = "2026-07-24"
FUNDS = "SPY IWM EFA EEM IEF TLT LQD HYG GLD SLV USO DBA FXE FXY FXB FXA".split()
CASH = "BIL"
LOOKBACKS = (21, 63, 252)
TARGET = 0.10
COST = 3e-4
SHORT_FEE = 0.005


def daily_returns(symbols: List[str], folder: Path = PRICES) -> pd.DataFrame:
    """Total returns by day, up to END."""
    closes = {
        s: pd.read_csv(folder / f"{s}.csv.gz", index_col="time")["close"].loc[:END] for s in symbols
    }
    return pd.DataFrame(closes).pct_change(fill_method=None).iloc[1:]


def signals(excess: pd.DataFrame) -> pd.DataFrame:
    """The average sign of the last 21, 63 and 252 days' returns above cash; NaN before day 252."""
    log = np.log1p(excess)
    return sum(np.sign(log.rolling(n).sum()) for n in LOOKBACKS) / len(LOOKBACKS)


def positions(excess: pd.DataFrame, signal: pd.DataFrame, limit: float) -> pd.DataFrame:
    """What to hold, as a share of the account, decided on the last day of every week."""
    raw = signal / (excess.rolling(63).std() * np.sqrt(252))
    week = pd.to_datetime(excess.index.to_series()).dt.to_period("W-SUN")
    out = {}
    for d in np.flatnonzero((week != week.shift(-1)).to_numpy()):
        w = raw.iloc[d].fillna(0.0)
        if d < max(LOOKBACKS) or not w.any():
            continue
        predicted = (excess.iloc[d - 251 : d + 1].fillna(0.0) @ w).std() * np.sqrt(252)
        w = w * TARGET / predicted
        out[excess.index[d]] = w * min(1.0, limit / w.abs().sum())
    return pd.DataFrame(out).T


def result(excess: pd.DataFrame, cash: pd.Series, held: pd.DataFrame) -> pd.Series:
    """Daily result above cash. Decided on day d, traded at the close of d+1, earning from d+2."""
    w = held.reindex(excess.index).ffill().shift(2).fillna(0.0)
    trading = w.diff().abs().sum(axis=1) * COST
    short = w.clip(upper=0).abs().sum(axis=1) * (cash + SHORT_FEE / 252)
    x = (w * excess.fillna(0.0)).sum(axis=1) - trading - short
    return x[x.index > held.index[0]].iloc[1:]


def score(x: pd.Series) -> Dict[str, float]:
    week = pd.to_datetime(x.index.to_series()).dt.to_period("W-SUN")
    weekly = x.groupby(week).sum()
    value = (1 + x).cumprod()
    return {
        "pct_a_year": x.mean() * 252 * 100,
        "volatility": x.std() * np.sqrt(252) * 100,
        "sharpe": x.mean() / x.std() * np.sqrt(252),
        "t": weekly.mean() / weekly.std() * np.sqrt(len(weekly)),
        "worst_fall_pct": (value / value.cummax().clip(lower=1) - 1).min() * 100,
    }


def verdict(t: float) -> str:
    return "CONFIRMED" if t >= 1.65 else "CONTRADICTED" if t <= 0 else "OPEN"


def main() -> int:
    r = daily_returns([*FUNDS, CASH])
    cash = r[CASH].fillna(0.0)
    excess = r[FUNDS].sub(cash, axis=0)
    s = signals(excess)
    runs = {
        "trend": result(excess, cash, positions(excess, s, 2.0)),
        "trend, buying only": result(excess, cash, positions(excess, s.clip(lower=0), 1.0)),
        "always held": result(excess, cash, positions(excess, s.notna().astype(float), 1.0)),
    }
    days = runs["trend"].index
    runs["SPY"] = excess["SPY"].reindex(days)
    table = pd.DataFrame({name: score(x) for name, x in runs.items()}).T
    print(f"{len(days)} days, {days[0]} to {days[-1]}. All above cash, which made", end=" ")
    print(f"{cash.reindex(days).mean() * 25200:.1f}% a year.\n{table.round(2).to_string()}")
    print(f"\ntrend: {verdict(table.loc['trend', 't'])}")
    years = pd.DataFrame({name: x.groupby(x.index.str[:4]).sum() * 100 for name, x in runs.items()})
    print(f"\nPercent by year\n{years.T.round(1).to_string()}")
    w = positions(excess, s, 2.0).reindex(excess.index).ffill().shift(2)
    each = (w * excess).sum() * 100
    print(f"\nPercent by fund, before costs\n{each.round(1).to_frame().T.to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
