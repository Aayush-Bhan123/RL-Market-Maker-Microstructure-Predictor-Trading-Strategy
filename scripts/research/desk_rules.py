#!/usr/bin/env python3
"""Do the trading desk's five buy rules beat simply holding the same stocks?

The rules are in src/strategies/desk_rules.py: breakout, pullback, mean reversion, liquidity sweep and
long term, after the descriptions in quant-os, a free AI trading desk that shows no results of its own.

Registered 2026-12-31, before any result:

  prices   Alpaca's daily prices, adjusted for splits and dividends: 113 stocks of the bot's list and 31
           funds. The rules need a year of prices, so trades run from January 2017 to July 24, 2026.
           Later days stay sealed.
  trading  A signal at the close buys at the next open. One trade a rule and stock at a time.
  costs    A side: 5 basis points for a stock, 2 for a fund.
  score    A rule's result of a day is the average of its open trades, in equal parts, less what holding
           all stocks (for a stock) or all funds (for a fund) made in the same hours.
  marks    A rule gets a seat on the desk only if all three hold:
           1 money       It beats holding them all, allowing for how strongly its trades move with them.
                         t of 2.5 or more, as five rules are tested at once.
           2 skill       Its stocks do better, against the others, on the days it holds them than on
                         their average day, t of 1.65 or more. Otherwise it just holds the stocks that
                         are known today to have done well.
           3 no luck of the survivors   That skill is above zero on the funds alone. Companies that
                         failed since 2016 are not on the list, which flatters rules that buy after a
                         fall. Funds do not have that problem.
  after    No tuning. A rule that fails gets no seat.

Tried first on 40 made-up markets with nothing to find, their stocks picked as survivors: no rule got a
seat in any of them. Also reported, and deciding nothing: how often a rule wins, its average trade, the
years, and SPY.

    python scripts/research/alpaca_history.py --timeframes 1Day
    python scripts/research/alpaca_history.py --timeframes 1Day --symbols IWM,EFA,EEM,USO,DBA,FXE,FXY,FXB,FXA
    python scripts/research/desk_rules.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import alpaca_history as A  # noqa: E402
from src.strategies import desk_rules as R  # noqa: E402

START, END = "2017-01-03", "2026-07-24"
FUNDS = """SPY QQQ IWM EFA EEM XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY XOP KRE GLD SLV USO DBA TLT IEF
AGG LQD HYG FXE FXY FXB FXA""".split()
NOT_BOUGHT = {"VXX", "SHY", "BIL", "BND"}  # falls by design, cash, cash, and a copy of AGG
COST = {"stocks": 5e-4, "funds": 2e-4}
MONEY_T, SKILL_T = 2.5, 1.65
OUT = REPO / "reports" / "desk_rules"


def read(symbol: str) -> pd.DataFrame:
    return pd.read_csv(A.folder("1Day") / f"{symbol}.csv.gz", index_col="time").loc[:END]


def groups() -> Dict[str, List[str]]:
    stocks = [s for s in sorted(A.bot_symbols()) if s not in NOT_BOUGHT and s not in FUNDS]
    return {"stocks": stocks, "funds": FUNDS}


def parts(b: pd.DataFrame) -> pd.DataFrame:
    """Each day's return as a whole, from the open to the close, and overnight to the open."""
    before = b["close"].shift(1)
    return pd.DataFrame(
        {
            "day": b["close"] / before - 1,
            "from_open": b["close"] / b["open"] - 1,
            "night": b["open"] / before - 1,
        }
    )


def average(bars: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The same three, of holding all of them in equal parts."""
    return pd.concat([parts(b) for b in bars.values()]).groupby(level=0).mean()


HOURS = ["day", "from_open", "night"]


def day_by_day(b: pd.DataFrame, trades: List[R.Trade], market: pd.DataFrame, cost: float):
    """A row for each day of a stock: what it made on top of the market in each kind of hours; and, on
    the days of a trade, its hours, what it made after costs, and what the market made in them."""
    close, days = b["close"].to_numpy(), b.index
    m = market.reindex(days)
    rows = (parts(b) - m).assign(hours=None, made=np.nan)
    hours, made = rows["hours"].to_numpy(object).copy(), rows["made"].to_numpy().copy()
    for t in trades:
        for d in range(t.entry, t.exit + 1):
            start = t.paid if d == t.entry else close[d - 1]
            end = t.got if d == t.exit else close[d]
            made[d] = end / start - 1 - cost * ((d == t.entry) + (d == t.exit))
            hours[d] = (
                "from_open" if d == t.entry else "night" if d == t.exit and t.at_open else "day"
            )
    rows["hours"], rows["made"], rows["market"] = hours, made, np.nan
    for h in HOURS:
        rows.loc[hours == h, "market"] = m.loc[hours == h, h]
    return rows[days >= START]


def score(rows: pd.DataFrame) -> pd.DataFrame:
    """By day: the average of the open trades (made), of the market in their hours, and the skill. The
    skill holds a stock more than usual on the rule's days and less than usual on all others, so what
    the stock makes on an average day drops out."""
    day = rows.index
    trading = rows["made"].notna().to_numpy()
    share = 1 / rows["made"].groupby(day).transform("count").clip(lower=1)
    skill = ((rows["made"] - rows["market"]) * share).fillna(0)
    for h in HOURS:
        held = share * (rows["hours"] == h)
        usual = held.groupby(rows["stock"].to_numpy()).transform("mean")
        skill = skill - (usual * rows[h]).fillna(0)
    book = rows.loc[trading, ["made", "market"]].groupby(day[trading]).mean()
    return pd.DataFrame({"skill": skill.groupby(day).sum()}).join(book)


def after_beta(y: np.ndarray, market: np.ndarray) -> tuple:
    """(what is left of y after beta times the market, its t, beta). The t allows for days that swing
    more than others (White)."""
    X = np.column_stack([np.ones(len(market)), market])
    inverse = np.linalg.inv(X.T @ X)
    b = inverse @ X.T @ y
    e = (y - X @ b)[:, None] * X
    variance = inverse @ (e.T @ e) @ inverse * len(y) / (len(y) - 2)
    return b[0], b[0] / np.sqrt(variance[0, 0]), b[1]


def test(rule: str, bars, market, which=("stocks", "funds")) -> tuple:
    """(one line of results, the rule's result by day)"""
    rows, results, held = [], [], []
    for group in which:
        for stock, b in bars[group].items():
            trades = [t for t in R.trades(b, rule) if b.index[t.entry] >= START]
            if trades:
                rows.append(day_by_day(b, trades, market[group], COST[group]).assign(stock=stock))
                results += [t.got / t.paid - 1 - 2 * COST[group] for t in trades]
                held += [t.exit - t.entry + 1 for t in trades]
    if not rows:
        return {"trades": 0}, pd.DataFrame(columns=["skill", "made", "market"])
    days = score(pd.concat(rows))
    book = days.dropna()
    x, skill = np.array(results), days["skill"]
    money, money_t, beta = after_beta(book["made"].to_numpy(), book["market"].to_numpy())
    return {
        "trades": len(x),
        "wins, percent": (x > 0).mean() * 100,
        "average trade, percent": x.mean() * 100,
        "days held": np.mean(held),
        "days with a trade": len(book),
        "bps a day": book["made"].mean() * 1e4,
        "holding them all": book["market"].mean() * 1e4,
        "beta": beta,
        "money, bps a day": money * 1e4,
        "money t": money_t,
        "skill, bps a day": skill.sum() / len(book) * 1e4,
        "skill t": skill.mean() / skill.std() * np.sqrt(len(skill)),
    }, days


def seat(everything: dict, funds: dict) -> bool:
    return bool(
        everything.get("money t", 0) >= MONEY_T
        and everything["skill t"] >= SKILL_T
        and funds.get("skill, bps a day", 0) > 0
    )


def main() -> int:
    bars = {g: {s: read(s) for s in symbols} for g, symbols in groups().items()}
    market = {g: average(b) for g, b in bars.items()}
    table, funds, years = {}, {}, {}
    for rule in R.RULES:
        table[rule], book = test(rule, bars, market)
        funds[rule], _ = test(rule, bars, market, ("funds",))
        by_year = book.groupby(book.index.str[:4])
        years[rule] = by_year["skill"].sum() / by_year["made"].count() * 1e4
    s, f, y = pd.DataFrame(table).T, pd.DataFrame(funds).T, pd.DataFrame(years).T
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"{len(bars['stocks'])} stocks and {len(bars['funds'])} funds, {START} to {END}\n")
    print(f"All\n{s.round(2).to_string()}\n\nFunds alone\n{f.round(2).to_string()}\n")
    print(f"Skill by year, basis points a day\n{y.round(1).to_string()}\n")
    spy = bars["funds"]["SPY"]["close"].loc[START:]
    print(f"Holding SPY: {(spy.iloc[-1] / spy.iloc[0]) ** (252 / len(spy)) - 1:.1%} a year\n")
    s["funds: skill, bps a day"], s["funds: skill t"] = f["skill, bps a day"], f["skill t"]
    s["seat"] = [int(seat(table[rule], funds[rule])) for rule in s.index]
    for rule, r in s.iterrows():
        print(
            f"{'SEAT   ' if r['seat'] else 'NO SEAT'} {rule}: money t {r['money t']:.2f}, skill t "
            f"{r['skill t']:.2f}, skill on funds {r['funds: skill, bps a day']:+.2f} bps a day"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    s.round(2).to_csv(OUT / "summary.csv", index_label="rule")
    y.round(2).to_csv(OUT / "by_year.csv", index_label="rule")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
