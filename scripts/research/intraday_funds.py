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

Added after the result, for the trial: the desk only sees the trades of one exchange, IEX, as they happen,
and it has to be out at 15:55, before it buys bonds. Does it decide the same, and what is left?

    python scripts/research/alpaca_history.py --timeframes 1Min --symbols SPY --feed iex
    python scripts/research/intraday_funds.py live

Added 2027-01-02, before QQQ's check on IEX. The account's owner asked for the trial's money to go half
to SPY and half to QQQ. That was chosen after seeing that QQQ did better on these old days, so its numbers
count for less than SPY's, which alone had to pass. QQQ joins only if, decided on IEX and out at 15:55,
it makes the same decision as on all prices in at least 95% of the half hours, still gains after costs and
keeps at least half of that gain. It stays one trial: it stops when the two together have lost 5%, and is
judged after June 30, 2027.

The row "both" of the record is half the money in each, which is what the trial does since then.

    python scripts/research/alpaca_history.py --timeframes 1Min --symbols QQQ --feed iex
    python scripts/research/intraday_funds.py live QQQ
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
from src.strategies.unusual_moves import by_day  # noqa: E402

FUNDS = ["SPY", "QQQ"]
SECOND = "QQQ"  # joins the trial if it meets the mark of 2027-01-02
PRICES = REPO / "data" / "alpaca_history" / "1Min"
RECORD = W.REPORT / "funds.csv"  # the trading desk's screen shows it
CENT = 0.01


def full_days(bars: pd.DataFrame) -> Tuple[pd.Index, np.ndarray, np.ndarray, np.ndarray]:
    """Full sessions, their minutes, the price at 16:00 on the day before, the volatility of a day"""
    days, x = by_day(bars[bars.time.str[:10] <= T.END])
    last = pd.DataFrame(x[:, :, 3]).ffill(axis=1).iloc[:, -1]
    before = last.shift(1).to_numpy()
    usual_day = last.pct_change(fill_method=None).rolling(W.LOOK_BACK).std().shift(1).to_numpy()
    good = W.full_sessions(x) & np.isfinite(before) & np.isfinite(usual_day)
    return days[good], W.no_trade_no_change(x[good]), before[good], usual_day[good]


def result(bars: pd.DataFrame, limit: float = 1.0) -> pd.DataFrame:
    """Every full session: what the rule earned and paid, the sides it traded, and what the fund did
    from 10:00 to 16:00."""
    days, x, before, usual_day = full_days(bars)
    r = W.intraday(x, before, usual_day, CENT, limit)
    out = pd.DataFrame(r, index=days, columns=["earned", "paid", "sides"])
    out["fund"] = x[:, -1, 3] / x[:, W.MARKS[0], 0] - 1
    return out.iloc[W.LOOK_BACK :]


def live(bars: pd.DataFrame, iex: pd.DataFrame, out_at: int = 385) -> Dict[str, pd.Series]:
    """Decided on the prices of IEX, traded at those of all exchanges, out at 15:55: the result by
    day, beside the one decided on all prices, and the share of half hours with the same decision."""
    days, x, before, usual_day = full_days(bars)
    some, y, before_iex, _ = full_days(iex)
    both = days.intersection(some)
    every, one = days.get_indexer(both), some.get_indexer(both)
    hold = {"all": W.places(x, before)[every], "iex": W.places(y, before_iex)[one]}
    x, start, size = x[every], x[every, 0, 0], np.minimum(1.0, 0.02 / usual_day[every])
    at = np.column_stack([x[:, W.MARKS, 0], x[:, out_at, 0]])
    out = {"same": pd.Series((hold["all"] == hold["iex"]).mean(axis=1), both)}
    for name, h in hold.items():
        sides = np.abs(np.diff(h, axis=1, prepend=0.0, append=0.0)).sum(axis=1)
        net = size * ((h * np.diff(at, axis=1)).sum(axis=1) - sides * CENT) / start
        out[name] = pd.Series(net, both)
    return {name: z.iloc[W.LOOK_BACK :] for name, z in out.items()}


def joins(r: Dict[str, pd.Series]) -> bool:
    """Is what the desk would do near enough to what was tested? r is what live() gives."""
    same, seen, every = (r[name].mean() for name in ("same", "iex", "all"))
    return bool(same >= 0.95 and seen > 0 and seen >= 0.5 * every)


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


def halves(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Half the money in each of two results, on the days that both have. It trades when either does."""
    days = a.index.intersection(b.index)
    return (a.loc[days] + b.loc[days]) / 2


def main() -> int:
    if sys.argv[1:2] == ["live"]:
        fund = sys.argv[2] if len(sys.argv) > 2 else FUNDS[0]
        files = (PRICES, PRICES.with_name("1Min_iex"))
        r = live(*(pd.read_csv(folder / f"{fund}.csv.gz") for folder in files))
        print(f"{fund}, {r['same'].index[0]} to {r['same'].index[-1]}, out at 15:55")
        print(f"the same decision in {r['same'].mean() * 100:.1f}% of the half hours")
        for name in ("all", "iex"):
            s = {k: round(v, 2) for k, v in T.score(r[name]).items()}
            print(f"decided on {name}:", s)
        if fund == SECOND:
            print("VERDICT:", f"{fund} joins the trial" if joins(r) else f"{fund} stays out")
        return 0
    rows, results = [], []
    for fund in FUNDS:
        r = result(pd.read_csv(PRICES / f"{fund}.csv.gz"))
        net = r.earned - r.paid
        rows.append(row(fund, r))
        results.append(r)
        years = (net.groupby(net.index.str[:4]).sum() * 100).round(1)
        print(f"{fund}, {net.index[0]} to {net.index[-1]}, percent by year, after costs:")
        print("  ", ", ".join(f"{y} {v:+}" for y, v in years.items()))
    rows.append(row("both", halves(*results)))
    table = pd.DataFrame(rows).round(2)
    print(f"\n{table.T.to_string(header=False)}")
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RECORD, index=False)
    good = table.passed[0] == 1
    print("\nVERDICT:", "it goes on the paper account as a trial" if good else "it does not trade")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
