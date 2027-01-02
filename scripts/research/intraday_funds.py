#!/usr/bin/env python3
"""Going along with unusual moves within the day, with the fund the paper account can trade.

futures_flows.py found that this rule meets its marks on the S&P 500 future, but that nearly all of the
gain came from 2018 to 2024. The paper account has no futures, so it would trade the fund SPY.

Registered 2027-01-01, before any result on a fund:

  fund     SPY decides. QQQ, for the Nasdaq-100, is shown beside it.
  rule     As in futures_flows.py, with the account's own money only: the size aims at a volatility of
           2% a day and is at most the account.
  prices   Alpaca's one-minute prices from all exchanges, from January 2016 to 2026-07-24. The days
           after that stay sealed. Full sessions only.
  costs    One cent a share for a side, twice what it takes to cross the usual gap.
  marks    The t of the weekly result: with 1.65 or more and a gain after costs, it goes on the paper
           account as a trial, which its owner agreed to on 2027-01-01. Otherwise it does not.
  trial    With money that is not in other trades. It stops by itself when it has lost 5% of what the
           account had at the start, and it is judged after June 30, 2027.

SPY follows the index of the future, in years the future was tested on. So a pass says that the prices and
costs of the fund are good enough. It says nothing new about the rule; only the trial does.

    python scripts/research/alpaca_history.py --timeframes 1Min --symbols SPY,QQQ
    python scripts/research/intraday_funds.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import futures_flows as W  # noqa: E402
from scripts.research import trend as T  # noqa: E402

FUNDS = ["SPY", "QQQ"]
PRICES = REPO / "data" / "alpaca_history" / "1Min"
RECORD = W.REPORT / "funds.csv"  # the trading desk's screen shows it
CENT = 0.01


def sessions(bars: pd.DataFrame) -> Tuple[pd.Index, np.ndarray]:
    """One-minute prices -> days, and day x minute x open, high, low, close, volume"""
    day = bars.time.str[:10]
    minute = bars.time.str[11:13].astype(int) * 60 + bars.time.str[14:16].astype(int) - 570
    days = pd.Index(sorted(day.unique()))
    x = np.full((len(days), W.MINUTES, 5), np.nan)
    columns = ["open", "high", "low", "close", "volume"]
    x[days.get_indexer(day), minute] = bars[columns].to_numpy(dtype=float)
    return days, x


def result(bars: pd.DataFrame, limit: float = 1.0) -> pd.DataFrame:
    """Every full session: what the rule earned and paid, the sides it traded, and what the fund did
    from 10:00 to 16:00."""
    days, x = sessions(bars[bars.time.str[:10] <= T.END])
    last = pd.DataFrame(x[:, :, 3]).ffill(axis=1).iloc[:, -1]
    before = last.shift(1).to_numpy()
    usual_day = last.pct_change(fill_method=None).rolling(W.LOOK_BACK).std().shift(1).to_numpy()
    good = W.full_sessions(x) & np.isfinite(before) & np.isfinite(usual_day)
    x = W.no_trade_no_change(x[good])
    r = W.intraday(x, before[good], usual_day[good], CENT, limit)
    out = pd.DataFrame(r, index=days[good], columns=["earned", "paid", "sides"])
    out["fund"] = x[:, -1, 3] / x[:, W.MARKS[0], 0] - 1
    return out.iloc[W.LOOK_BACK :]


def row(fund: str, r: pd.DataFrame) -> Dict:
    net = r.earned - r.paid
    s, traded = T.score(net), net[r.sides > 0]
    return {
        "fund": fund,
        "days": len(net),
        "traded": len(traded),
        "won": (traded > 0).mean() * 100,
        "day": traded.mean() * 1e4,  # hundredths of a percent on a day with a trade
        "holding": r.fund.mean() * 1e4,  # and of the fund itself, from 10:00 to 16:00
        "paid_a_year": r.paid.mean() * 25200,
        "a_year": s["pct_a_year"],
        "sharpe": s["sharpe"],
        "t": s["t"],
        "worst_fall": s["worst_fall_pct"],
        "worst_day": net.min() * 100,
        "since_may_2024": net[net.index >= W.NEW_FROM["intraday"]].mean() * 25200,
        "passed": int(s["t"] >= 1.65 and net.mean() > 0),
    }


def main() -> int:
    rows = []
    for fund in FUNDS:
        r = result(pd.read_csv(PRICES / f"{fund}.csv.gz"))
        net = r.earned - r.paid
        rows.append(row(fund, r))
        years = (net.groupby(net.index.str[:4]).sum() * 100).round(1)
        print(f"{fund}, {net.index[0]} to {net.index[-1]}, percent by year, after costs:")
        print("  ", ", ".join(f"{y} {v:+}" for y, v in years.items()))
    table = pd.DataFrame(rows).round(2)
    print(f"\n{table.T.to_string(header=False)}")
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RECORD, index=False)
    good = table.passed[0] == 1
    print("\nVERDICT:", "it goes on the paper account as a trial" if good else "it does not trade")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
