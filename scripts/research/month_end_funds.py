#!/usr/bin/env python3
"""Bonds at the end of the month, with the funds the paper account can buy.

futures_classics.py found that holding 10-year Treasury futures for the last three trading days of every
month still makes money. The paper account has no futures, so it would buy a fund.

Registered 2027-01-01, before any result on a fund:

  fund     TLT, bonds of 20 years and more, decides: the account buys with its own money, and longer
           bonds make more of the same move. IEF, 7 to 10 years, is shown beside it.
  rule     Bought at the close before the last three trading days of a month, sold at the month's last
           close.
  prices   Alpaca's daily closes with dividends, from January 2016 to 2026-07-24. The days after that
           stay sealed. The first and the last month are not complete and are left out.
  costs    3 basis points a side, as for the other funds here (trend.py). Gains are above cash (BIL).
  marks    As in futures_classics.py: every month, the average day held after costs minus the average of
           the month's other days, and the t of these differences. 1.65 or more, with a gain after costs:
           it goes on the paper account, which its owner agreed to on 2027-01-01. Otherwise it does not.

    python scripts/research/alpaca_history.py --timeframes 1Day --symbols TLT,IEF,BIL
    python scripts/research/month_end_funds.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import futures_classics as C  # noqa: E402
from scripts.research import trend as T  # noqa: E402

FUNDS = ["TLT", "IEF"]
DAYS = C.WINDOW["bonds"][0]
RECORD = C.REPORT / "funds.csv"  # the trading desk's screen shows it


def by_month(excess: pd.Series) -> pd.DataFrame:
    """What the rule made each month on one fund, from its daily returns above cash."""
    cost = pd.Series(T.COST, excess.index)
    return C.months(excess, cost, cost * 0, DAYS, 0)


def main() -> int:
    r = T.daily_returns([*FUNDS, T.CASH])
    excess = r[FUNDS].sub(r[T.CASH].fillna(0.0), axis=0)
    print(f"{r.index[0]} to {r.index[-1]}, above cash, after costs")
    rows = []
    for fund in FUNDS:
        x = by_month(excess[fund])
        place = excess.groupby(excess.index.str[:7]).cumcount(ascending=False)
        held = excess.loc[(place < DAYS) & (excess.index < r.index[-1][:7]), fund]
        t = C.t_value(x.better)
        rows.append(
            {
                "fund": fund,
                "months": len(x),
                "won": (x.net > 0).mean() * 100,
                "average": x.net.mean() * 100,  # percent a month
                "day": x.net.mean() / DAYS * 1e4,  # hundredths of a percent a day held
                "holding": (x.net / DAYS - x.better).mean() * 1e4,  # and on the other days
                "a_year": x.net.mean() * 1200,
                "sharpe": x.net.mean() / x.net.std() * np.sqrt(12),
                "t": t,
                "worst_month": x.net.min() * 100,
                "worst_day": held.min() * 100,
                "passed": int(t >= 1.65 and x.net.mean() > 0),
            }
        )
        years = (x.net.groupby(x.index.year).sum() * 100).round(1)
        print(f"{fund} by year, percent:", ", ".join(f"{y} {v:+}" for y, v in years.items()))
    table = pd.DataFrame(rows).round(2)
    print(f"\n{table.to_string(index=False)}")
    table.to_csv(RECORD, index=False)
    good = table.passed[0] == 1
    print("\nVERDICT:", "it goes on the paper account" if good else "it does not trade")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
