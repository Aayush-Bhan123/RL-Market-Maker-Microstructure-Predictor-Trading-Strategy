#!/usr/bin/env python3
"""The two rules that passed, on one account. What did they make together, and how evenly?

  bonds     TLT for the last three trading days of every month, with 90% of the account
            (month_end_funds.py)
  intraday  SPY, going along with unusual moves within the day, with the account's own money
            (intraday_funds.py). It waits on the days when the money is in bonds.

Nothing new is tested here: both had passed before. Their years are the years they were chosen on, so the
future should be expected to be worse. Everything is above cash and after costs, from 2016 to 2026-07-24.
The Sharpe ratio is the yearly gain divided by how much it swings; that of the S&P 500 is beside it.

    python scripts/research/together.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import intraday_funds as I  # noqa: E402
from scripts.research import trend as T  # noqa: E402

SHARE = 0.9


def bonds(excess: pd.Series) -> pd.DataFrame:
    """What the bond rule made on each day, and whether it held them. The last month is not complete."""
    month = excess.index.str[:7]
    place = excess.groupby(month).cumcount(ascending=False)
    held = (place < 3) & (month < month[-1])
    side = held.astype(float).diff().abs().fillna(0.0)
    return pd.DataFrame({"net": SHARE * (held * excess - side * T.COST), "held": held})


def main() -> int:
    r = T.daily_returns(["TLT", "SPY", "QQQ", T.CASH])
    cash = r[T.CASH].fillna(0.0)
    bond = bonds(r.TLT - cash)
    day = {f: I.result(pd.read_csv(I.PRICES / f"{f}.csv.gz")) for f in I.FUNDS}
    net = {f: (x.earned - x.paid).reindex(r.index).fillna(0.0) for f, x in day.items()}
    waits = ~bond.held
    runs = {
        "bonds": bond.net,
        "intraday, SPY": net["SPY"] * waits,
        "both": bond.net + net["SPY"] * waits,
        "both, half of the day trades in QQQ": bond.net + (net["SPY"] + net["QQQ"]) / 2 * waits,
        "S&P 500 held": r.SPY - cash,
    }
    start = day["SPY"].index[0]
    runs = {name: x[x.index >= start] for name, x in runs.items()}
    table = pd.DataFrame({name: T.score(x) for name, x in runs.items()}).T.round(2)
    late = {name: T.score(x[x.index >= "2025"]) for name, x in runs.items()}
    table["sharpe_since_2025"] = pd.Series({k: v["sharpe"] for k, v in late.items()}).round(2)
    print(f"{start} to {r.index[-1]}, above cash, after costs\n{table.to_string()}")
    years = pd.DataFrame({k: x.groupby(x.index.str[:4]).sum() * 100 for k, x in runs.items()})
    print(f"\nPercent by year\n{years.round(1).T.to_string()}")
    c = np.corrcoef(runs["bonds"], runs["intraday, SPY"])[0, 1]
    print(f"\nThe two rules move together by {c:.2f},", end=" ")
    print(f"both with the S&P 500 by {runs['both'].corr(runs['S&P 500 held']):.2f}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
