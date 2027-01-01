#!/usr/bin/env python3
"""Trend following on 41 futures since 2010: buy what has gone up, sell what has gone down.

The rule is the one in trend.py. It was registered on 2026-12-30 for funds and for futures, and its
code is used here as it stands. On 16 funds it lost 2.5% a year. Futures are its home: selling short
costs nothing extra, and there are more of them.

Registered 2027-01-01, before any result on futures:

  futures   41: stocks 6, bonds 6, currencies 8, energy 5, metals 5, crops 6, animals 3, crypto 2.
            One for each thing traded. Left out: small copies of the same, and overnight interest
            rates, which hardly move. They come from a list of today's busiest, so futures that
            died are missing. One price a day at 14:00 New York, from June 2010 to 2026-07-24; the
            days after that stay sealed. A future joins after its first year.
  contract  The one that traded most in the last three days, with five trading days or more to go.
  signal    As in trend.py: the average of three signs, up or down over the last 21, 63 and 252
            days. What a future earns is already above cash.
  size      As in trend.py: the same risk for each, and a predicted volatility of 10% a year for the
            whole. No limit on the total: a future needs a deposit, not its full price.
  trading   As in trend.py: decided once a week after the last day, traded a day later.
  costs     A side costs the whole usual gap between bid and ask in 2026 (gaps.csv), twice what it
            takes to cross it, because it was wider in the early years. Plus $3 a contract. Moving
            to the next contract is two sides.
  marks     As in trend.py, on the t of the weekly result. 1.65 or more: CONFIRMED, it goes on a
            paper account that has futures. Zero or less: CONTRADICTED. Between them: OPEN. Only
            CONFIRMED is traded.

Shown beside it, deciding nothing: the same rule without selling short; the same futures always held,
sized the same way; the S&P 500 future; the years, the groups and the costs.

    python scripts/research/futures_daily.py prices ~/Downloads/glbx-mdp3-*.ohlcv-1m.dbn.zst
    python scripts/research/trend_futures.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import futures_daily as F  # noqa: E402
from scripts.research import trend as T  # noqa: E402

REPORT = F.GAPS.parent
FEE = 3.0
# What a price move of 1 is worth in dollars, for one contract.
DOLLARS = {
    **{"ES": 50, "NQ": 20, "YM": 5, "RTY": 50, "EMD": 100, "NKD": 5},
    **{"ZT": 2000, "ZF": 1000, "ZN": 1000, "TN": 1000, "ZB": 1000, "UB": 1000},
    **{"6A": 100_000, "6B": 62_500, "6C": 100_000, "6E": 125_000},
    **{"6J": 12_500_000, "6M": 500_000, "6N": 100_000, "6S": 125_000},
    **{"CL": 1000, "BZ": 1000, "HO": 42_000, "RB": 42_000, "NG": 10_000},
    **{"GC": 100, "SI": 5000, "HG": 25_000, "PL": 50, "PA": 100},
    **{"ZC": 50, "ZS": 50, "ZW": 50, "KE": 50, "ZM": 100, "ZL": 600},
    **{"LE": 400, "HE": 400, "GF": 500, "BTC": 5, "ETH": 50},
}


def series(daily: pd.DataFrame, gaps: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """day x market: the change since the day before of the contract held, and what one side cost the
    day before, with two more sides for a day on which the contract was swapped."""
    held = F.held_contracts(daily)
    change, side, swap = {}, {}, {}
    for m in held:
        h = held[m].dropna().astype(int)
        p = daily[daily.market == m].pivot(index="day", columns="contract", values="price")
        p = p.reindex(h.index).ffill()
        column, row = p.columns.get_indexer(h), np.arange(len(h))
        bought = p.to_numpy()[row, column]
        later = p.to_numpy()[row[1:], column[:-1]]
        change[m] = pd.Series(later / bought[:-1] - 1, index=h.index[1:])
        side[m] = pd.Series((gaps[m] + FEE / DOLLARS[m]) / bought[:-1], index=h.index[1:])
        new = np.r_[False, h.to_numpy()[1:-1] != h.to_numpy()[:-2]]
        swap[m] = 2 * side[m] * new
    change, side, swap = (pd.DataFrame(x).reindex(held.index) for x in (change, side, swap))
    return change, pd.concat({"side": side, "swap": swap}, axis=1)


def result(change: pd.DataFrame, cost: pd.DataFrame, weights: pd.DataFrame) -> Dict:
    """Daily result by future, before and after costs, as a share of the account. Decided on day d,
    traded at the price of d+1, earning from d+2."""
    w = weights.reindex(change.index).ffill().shift(2).fillna(0.0)
    earned = w * change.fillna(0.0)
    paid = (w.diff().abs() * cost["side"] + w.abs() * cost["swap"]).fillna(0.0)
    first = change.index.get_loc(weights.index[0]) + 2
    return {"earned": earned.iloc[first:], "paid": paid.iloc[first:], "weights": w.iloc[first:]}


def main() -> int:
    gaps = pd.read_csv(F.GAPS, index_col="market")["gap"]
    change, cost = series(pd.read_csv(F.PRICES), gaps)
    s = T.signals(change)
    runs = {
        "trend": result(change, cost, T.positions(change, s, np.inf)),
        "trend, buying only": result(change, cost, T.positions(change, s.clip(lower=0), np.inf)),
        "always held": result(change, cost, T.positions(change, s.notna() * 1.0, np.inf)),
    }
    net = {name: (r["earned"] - r["paid"]).sum(axis=1) for name, r in runs.items()}
    days = net["trend"].index
    net["S&P 500 future"] = change["ES"].reindex(days)
    net["trend, before costs"] = runs["trend"]["earned"].sum(axis=1)
    table = pd.DataFrame({name: T.score(x) for name, x in net.items()}).T.round(2)
    print(f"{len(days)} days, {days[0]} to {days[-1]}, above cash\n{table.to_string()}")
    print(f"\ntrend: {T.verdict(table.loc['trend', 't'])}")

    trend = runs["trend"]
    years = pd.DataFrame({name: x.groupby(x.index.str[:4]).sum() * 100 for name, x in net.items()})
    print(f"\nPercent by year\n{years.round(1).to_string()}")
    a_year = 25200 / len(days)
    by = pd.DataFrame({k: trend[k].sum() * a_year for k in ("earned", "paid")})
    by.insert(0, "group", by.index.map(F.MARKETS))
    by["net"] = by.earned - by.paid
    groups = by.groupby("group")[["earned", "paid", "net"]].sum()
    print(f"\nPercent a year by group\n{groups.round(2).to_string()}")
    size = trend["weights"].abs().sum(axis=1)
    print(f"\nPositions add up to {size.mean():.1f} times the account, at most {size.max():.1f}.")
    print(f"It moves with the S&P 500 future by {net['trend'].corr(net['S&P 500 future']):.2f}.")
    table.to_csv(REPORT / "summary.csv")
    years.round(2).rename_axis("year").to_csv(REPORT / "by_year.csv")
    by.round(3).rename_axis("market").to_csv(REPORT / "by_market.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
