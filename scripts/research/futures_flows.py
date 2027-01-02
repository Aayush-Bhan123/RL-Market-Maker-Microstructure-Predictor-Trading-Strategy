#!/usr/bin/env python3
"""Three rules that go ahead of people who have to trade. Do they work, after costs?

Registered 2027-01-01, before any result here. Each comes from a paper:

  rebalance  A fund with 60% in stocks and 40% in bonds has to sell stocks and buy bonds after stocks
             did better, and the other way round (Harvey, Mazzoleni and Melone 2025, prices of 1997 to
             March 2023). The rule holds the S&P 500 future against the 10-year note future. One half
             looks at 26 model funds that go back to 60% when they are off by 0, 0.1, ... 2.5 points:
             it stands against their average distance, sized to have carried the same risk so far as
             the other half. That one looks at a model fund that goes back at the end of every month:
             it stands against its distance on the last four trading days of a month, and the other
             way round on the first day of the next, by the distance five days before.
  reversal   Since index funds and futures are big, a stock index tends to turn back after a move
             (Baltussen, van Bekkum and Da 2019, to 2016). The rule stands against the last four days
             of the S&P 500 future, the latest counting 4, the others 3, 2 and 1: a position of the
             whole account when that sum is ten usual days (the volatility of 252 days).
  intraday   Dealers in options have to buy when the market rises and sell when it falls, so a move
             that is unusual for the hour tends to go on until the close (Zarattini, Aziz and Barbon
             2024, to April 2024). At 10:00 and every half hour until 15:30, the rule buys the S&P 500
             future if it is above the higher of today's open and yesterday's close by more than the
             usual move from the open up to that minute (14 days), and above the day's average price
             by volume. It sells short in the mirror case and is out otherwise, and at 16:00. Its size
             aims at a volatility of 2% a day by the last 14 days, at most four times the account.

  prices  June 2010 to 2026-07-24; the days after that stay sealed. The first two are decided and
          traded at 16:00 New York, when the futures go on trading. The third is traded at the first
          price of the next minute, on full sessions only.
  limit   The first two never hold more than the account. The papers have no limit, but a small
          account has one, and a few wild days should not decide.
  costs   The first two as in trend_futures.py: a side costs the whole usual gap plus $3. The third
          trades about four sides a day, which the account would do in the fund SPY: one cent a share
          for a side, twice what it takes to cross the gap. SPY costs a tenth of the index.
  marks   The t of the weekly result. These are tries five to seven on these prices, and one has
          passed, so the best needs 2.39, the second 2.33 and the third 2.24 (Holm, 5% in all seven);
          when one fails, those below it fail. The result must also be above zero after the paper's
          own years: from April 2023, 2017 and May 2024. Then it is CONFIRMED: it is tested again on
          funds, and goes on the paper account if it passes there and the owner agrees. Zero or less:
          CONTRADICTED. Anything else: OPEN.

Left out: stocks before meetings of the Fed, because it stopped working after 2015 (Kurov, Wolfe and
Gilbert 2021), and bonds around Treasury auctions, because the move has halved since 2015 (Fleming, Liu
and Nguyen 2026) and would not pay its costs. Known beforehand: the first paper says that the years to
2025 made its result stronger, and the third shows its rule on futures to September 2024. So these tests
check, they do not discover. Shown beside them, deciding nothing: the halves, other futures, no limit.

    python scripts/research/futures_daily.py prices --end 16 ~/Downloads/glbx-mdp3-*.ohlcv-1m.dbn.zst
    python scripts/research/futures_flows.py minutes ~/Downloads/glbx-mdp3-*-20260724.ohlcv-1m.dbn.zst
    python scripts/research/futures_flows.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import futures_daily as F  # noqa: E402
from scripts.research import trend as T  # noqa: E402
from scripts.research import trend_futures as Q  # noqa: E402

REPORT = REPO / "reports" / "futures_flows"
SESSIONS = F.FOLDER / "sessions.npz"
BARS = (2.39, 2.33, 2.24)
NEW_FROM = {"rebalance": "2023-04", "reversal": "2017", "intraday": "2024-05"}
TARGET = 0.6  # of a model fund in stocks
THRESHOLDS = np.arange(26) / 1000
YEAR = 252
MINUTES = 390  # from 9:30 to 16:00
MARKS = np.arange(30, MINUTES, 30)  # 10:00 to 15:30
LOOK_BACK = 14
# One cent on the fund that follows each index, in points of the index
CENT = {"ES": 0.1, "NQ": 0.4, "YM": 1.0, "RTY": 0.1}


def earlier(x: np.ndarray, n: int) -> np.ndarray:
    """What it was n days before; 0 on the first days"""
    return np.r_[np.zeros(n), x[:-n]]


# ---------------------------------------------------------------- rebalance


def distances(stocks: np.ndarray, bonds: np.ndarray, month_ends: np.ndarray) -> np.ndarray:
    """How far the model funds are from 60% in stocks at the end of every day: the average of those
    with a threshold, and the one that goes back at the end of the month."""
    off = np.zeros(len(THRESHOLDS) + 1)
    out = np.empty((len(stocks), 2))
    for i in range(len(stocks)):
        goes_back = np.append(np.abs(off[:-1]) >= THRESHOLDS, i > 0 and month_ends[i - 1])
        share = np.where(goes_back, 0.0, off) + TARGET
        up = share * (1 + stocks[i])
        off = up / (up + (1 - share) * (1 + bonds[i])) - TARGET
        out[i] = off[:-1].mean(), off[-1]
    return out


def rebalance(stocks: pd.Series, bonds: pd.Series) -> pd.DataFrame:
    """The two halves of the position held on each day, in stocks; the same in bonds the other way."""
    days = stocks.index
    month = days.str[:7]
    first = month != np.r_[[""], month[:-1]]
    ends = np.r_[first[1:], False]  # the last month may not be complete
    last_four = np.zeros(len(days), bool)
    for i in np.flatnonzero(ends):
        last_four[max(0, i - 3) : i + 1] = True
    off = distances(stocks.to_numpy(), bonds.to_numpy(), ends)
    calendar = -np.sign(earlier(off[:, 1], 1)) * last_four
    calendar = np.where(first, np.sign(earlier(off[:, 1], 5)), calendar)
    threshold = -earlier(off[:, 0], 1)
    risk = [np.cumsum((x * (stocks - bonds).to_numpy()) ** 2) for x in (calendar, threshold)]
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = earlier(np.sqrt(risk[0] / risk[1]), 1)
    halves = pd.DataFrame({"threshold": threshold * scale, "calendar": calendar}, index=days) / 2
    return halves.iloc[YEAR + 1 :]


# ---------------------------------------------------------------- reversal


def reversal(change: pd.Series) -> pd.Series:
    """The position held on each day."""
    pull = sum(weight * change.shift(lag) for lag, weight in enumerate((4, 3, 2, 1)))
    return (-pull / (10 * change.rolling(YEAR).std())).shift(1).dropna()


def daily_result(w: pd.DataFrame, change: pd.DataFrame, cost: pd.DataFrame) -> pd.DataFrame:
    """Held from one 16:00 to the next: what it earned and what it paid, as a share of the account."""
    turn = w.diff().abs().fillna(w.abs())
    side, swap = (cost[k].reindex(w.index)[w.columns] for k in ("side", "swap"))
    return pd.DataFrame(
        {
            "earned": (w * change.reindex(w.index)[w.columns]).sum(axis=1),
            "paid": (turn * side + w.abs() * swap).sum(axis=1),
        }
    )


# ---------------------------------------------------------------- intraday


def held_today(daily: pd.DataFrame) -> pd.DataFrame:
    """day x index -> the contract held since 16:00 on the day before"""
    return F.held_contracts(daily[daily.market.isin(list(CENT))]).shift(1)


def minutes(paths: List[Path]) -> None:
    """Databento's files -> sessions.npz: for every index and day, the 390 minutes of its contract"""
    import databento as db  # only this step needs it

    held = held_today(pd.read_csv(F.PRICES_16))
    numbers = np.array([F.day_number(d) for d in held.index])
    out = {m: np.full((len(held), MINUTES, 5), np.nan) for m in CENT}
    clock = F.Clock(16)
    for path in paths:
        store = db.DBNStore.from_file(path)
        c = F.contracts(store.metadata.mappings, list(CENT))
        for bars in store.to_ndarray(count=4_000_000):
            put_minutes(bars, c, clock, held, numbers, out)
    np.savez_compressed(SESSIONS, day=held.index.to_numpy(dtype=str), **out)
    for m, x in out.items():
        print(m, int((np.isfinite(x[:, :, 3]).sum(axis=1) > 0).sum()), "days")


def put_minutes(bars, c: pd.DataFrame, clock: F.Clock, held: pd.DataFrame, numbers, out) -> None:
    bars = bars[np.isin(bars["instrument_id"], c.number.unique())]
    ns = bars["ts_event"].astype(np.int64)
    day, left = clock(ns)
    row = F.find_contract(bars["instrument_id"].astype(np.int64), ns // 86_400_000_000_000, c)
    at = np.searchsorted(numbers, day)
    keep = (left <= MINUTES) & (row >= 0) & (at < len(numbers))
    keep[keep] = numbers[at[keep]] == day[keep]
    bars, left, row, at = bars[keep], left[keep], row[keep], at[keep]
    market, contract = c.market.to_numpy()[row], c.contract.to_numpy()[row]
    for m in out:
        mine = (market == m) & (contract == held[m].to_numpy()[at])
        x = bars[mine]
        prices = [x[k] / 1e9 for k in ("open", "high", "low", "close")]
        out[m][at[mine], MINUTES - left[mine]] = np.column_stack([*prices, x["volume"]])


def full_sessions(x: np.ndarray) -> np.ndarray:
    """Not the days with an early close or with a hole in the data"""
    seen = np.isfinite(x[:, :, 3])
    return (seen.sum(axis=1) >= 360) & seen[:, :5].any(axis=1) & seen[:, -5:].any(axis=1)


def no_trade_no_change(x: np.ndarray) -> np.ndarray:
    """A minute without a trade keeps the last price."""
    out = []
    for day in x:
        d = pd.DataFrame(day, columns=list("ohlcv"))
        close = d.c.ffill().fillna(d.o.bfill())
        d["c"], d["v"] = close, d.v.fillna(0.0)
        for k in "ohl":
            d[k] = d[k].fillna(close)
        out.append(d.to_numpy())
    return np.array(out)


def places(x: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Full sessions in order (day x minute x open, high, low, close, volume) and the price at 16:00 on
    the day before -> session x half hour: 1 to hold it, -1 to be short, 0 to be out."""
    start, close = x[:, 0, 0], x[:, :, 3]
    move = np.abs(close / start[:, None] - 1)
    usual = np.full_like(move, np.nan)
    for i in range(LOOK_BACK, len(x)):
        usual[i] = move[i - LOOK_BACK : i].mean(axis=0)
    worth = (x[:, :, 1] + x[:, :, 2] + close) / 3 * x[:, :, 4]
    average = (np.cumsum(worth, axis=1) / np.cumsum(x[:, :, 4], axis=1))[:, MARKS - 1]
    price, usual = close[:, MARKS - 1], usual[:, MARKS - 1]
    top = np.maximum(start, before)[:, None] * (1 + usual)
    low = np.minimum(start, before)[:, None] * (1 - usual)
    return ((price > top) & (price > average)) * 1.0 - ((price < low) & (price < average)) * 1.0


def intraday(x: np.ndarray, before: np.ndarray, usual_day: np.ndarray, cent: float, limit=4.0):
    """The same, with the volatility of a day -> earned, paid and the sides traded, by session."""
    start, hold = x[:, 0, 0], places(x, before)
    traded_at = np.column_stack([x[:, MARKS, 0], x[:, -1, 3]])
    size = np.minimum(limit, 0.02 / usual_day)
    sides = np.abs(np.diff(hold, axis=1, prepend=0.0, append=0.0)).sum(axis=1)
    earned = size * (hold * np.diff(traded_at, axis=1)).sum(axis=1) / start
    return np.column_stack([earned, size * sides * cent / start, sides])


def intraday_result(m: str, daily: pd.DataFrame, change: pd.Series, limit=4.0) -> pd.DataFrame:
    with np.load(SESSIONS) as f:
        days, x = pd.Index(f["day"]), f[m]
    held = held_today(daily)[m]
    price = daily[daily.market == m].pivot(index="day", columns="contract", values="price")
    price = price.reindex(held.index).ffill().shift(1)
    at = price.columns.get_indexer(held)
    before = pd.Series(price.to_numpy()[np.arange(len(held)), at], held.index).where(at >= 0)
    before = before.reindex(days)
    usual_day = change.rolling(LOOK_BACK).std().shift(1).reindex(days)
    good = full_sessions(x) & before.notna().to_numpy() & usual_day.notna().to_numpy()
    x = no_trade_no_change(x[good])
    r = intraday(x, before[good].to_numpy(), usual_day[good].to_numpy(), CENT[m], limit)
    return pd.DataFrame(r, index=days[good], columns=["earned", "paid", "sides"]).iloc[LOOK_BACK:]


# ---------------------------------------------------------------- the marks


def verdicts(t: Dict[str, float], new: Dict[str, float]) -> Dict[str, str]:
    """Holm's rule for several tries, and the years after the paper."""
    out, passing = {}, True
    for bar, name in zip(BARS, sorted(t, key=t.get, reverse=True)):
        passing = passing and t[name] >= bar
        good = passing and new[name] > 0
        out[name] = "CONFIRMED" if good else "CONTRADICTED" if t[name] <= 0 else "OPEN"
    return out


def line(name: str, r: pd.DataFrame, rule: str) -> Dict:
    net = r.earned - r.paid
    late = net[net.index >= NEW_FROM[rule]]
    s = T.score(net)
    return {
        "rule": name,
        "days": len(net),
        "earned_a_year": r.earned.mean() * YEAR * 100,
        "paid_a_year": r.paid.mean() * YEAR * 100,
        "net_a_year": s["pct_a_year"],
        "volatility": s["volatility"],
        "sharpe": s["sharpe"],
        "t": s["t"],
        "worst_fall": s["worst_fall_pct"],
        "new_years_net": late.mean() * YEAR * 100,
        "new_years_t": T.score(late)["t"],
    }


def main() -> int:
    if sys.argv[1:2] == ["minutes"]:
        minutes([Path(p) for p in sys.argv[2:]])
        return 0
    gaps = pd.read_csv(F.GAPS, index_col="market")["gap"]
    daily = pd.read_csv(F.PRICES_16)
    daily = daily[daily.market.isin([*CENT, "ZN", "ZB", "UB"])]
    change, cost = Q.series(daily, gaps)
    change, cost = change.iloc[1:], cost.iloc[1:]

    def against(stock: str, bond: str, parts=("threshold", "calendar"), limit=1.0) -> pd.DataFrame:
        both = change[[stock, bond]].dropna()
        w = rebalance(both[stock], both[bond])[list(parts)].sum(axis=1).clip(-limit, limit)
        return daily_result(pd.DataFrame({stock: w, bond: -w}), change, cost)

    def back(m: str, limit=1.0) -> pd.DataFrame:
        w = reversal(change[m].dropna()).clip(-limit, limit)
        return daily_result(w.to_frame(m), change, cost)

    rules = {
        "rebalance": against("ES", "ZN"),
        "reversal": back("ES"),
        "intraday": intraday_result("ES", daily, change["ES"]),
    }
    rows = [line(name, r, name) for name, r in rules.items()]
    t = {row["rule"]: row["t"] for row in rows}
    new = {row["rule"]: row["new_years_net"] for row in rows}
    beside = {
        "rebalance, threshold half": against("ES", "ZN", ["threshold"]),
        "rebalance, calendar half": against("ES", "ZN", ["calendar"]),
        "rebalance, no limit": against("ES", "ZN", limit=np.inf),
        "rebalance, Nasdaq": against("NQ", "ZN"),
        "rebalance, longest bonds": against("ES", "UB"),
        "reversal, no limit": back("ES", np.inf),
        **{f"reversal, {m}": back(m) for m in ("NQ", "YM", "RTY")},
        "intraday, at most the account": intraday_result("ES", daily, change["ES"], 1.0),
        **{f"intraday, {m}": intraday_result(m, daily, change[m]) for m in ("NQ", "YM", "RTY")},
    }
    rows += [line(name, r, name.split(",")[0]) for name, r in beside.items()]
    table = pd.DataFrame(rows).round(2)
    net = {name: r.earned - r.paid for name, r in rules.items()}
    years = pd.DataFrame({k: x.groupby(x.index.str[:4]).sum() * 100 for k, x in net.items()})
    print(f"Percent a year of the account, above cash\n{table.to_string(index=False)}")
    print(f"\nPercent by year, after costs\n{years.round(1).to_string()}\n")
    for name, word in verdicts(t, new).items():
        print(f"{name}: {word}")
    REPORT.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORT / "summary.csv", index=False)
    years.round(2).rename_axis("year").to_csv(REPORT / "by_year.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
