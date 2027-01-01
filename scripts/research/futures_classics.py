#!/usr/bin/env python3
"""Three well-known patterns in futures. Do they still work, after costs?

Registered 2027-01-01, before any result here. Each is taken from its paper as it stands:

  bonds   Treasuries earn most of their extra return in the last days of the month, when funds have
          to buy (Hartley and Schwarz 2019, with prices of 1990 to 2018). The rule holds the 10-year
          note future for the last three trading days of every month.
  stocks  They earn most of theirs around the turn of the month (McConnell and Xu 2008, 1926 to
          2005). The rule holds the S&P 500 future from the last trading day of a month to the third
          of the next.
  carry   A future that is cheaper for later delivery earns something if prices stand still, and a
          dearer one costs something (Koijen, Moskowitz, Pedersen and Vrugt 2018, to 2012). The rule
          ranks 19 commodities and 8 currencies by that gap, averaged over a year because of the
          seasons. It buys the top half of each and sells the bottom half short, the more the further
          from the middle. Once a month; each group at a predicted volatility of 10% a year, half
          each, and the whole again at 10%.

  prices  June 2010 to 2026-07-24; the days after that stay sealed. At 16:00 New York for bonds and
          stocks, at 14:00 for carry, which is traded a day after it is decided.
  costs   As in trend_futures.py: a side costs the whole usual gap between bid and ask plus $3.
  marks   For bonds and stocks, every month: the average day held, after the costs of getting in and
          out, minus the average of the month's other days. The t of these differences. For carry, the
          t of the weekly result. Three tries need a higher bar (Holm, 5% in all): 2.13 for the best
          t, 1.96 for the second, 1.65 for the third, and when one fails, those below it fail. The
          result must also be above zero after the paper's own years: bonds from 2019, carry from
          2013. Then it is CONFIRMED and goes on the paper account if the owner agrees. Zero or less:
          CONTRADICTED. Anything else: OPEN.

Left out: holding stocks only overnight. Those who found it wrote in July 2026 that it is gone. Known
beforehand: blogs report that the bond pattern still worked lately, so that test does not discover it,
it checks it on these prices and costs. Shown beside the three, deciding nothing: the other bonds and
stock indexes, and the years.

    python scripts/research/futures_daily.py prices ~/Downloads/glbx-mdp3-*.ohlcv-1m.dbn.zst
    python scripts/research/futures_daily.py prices --end 16 ~/Downloads/glbx-mdp3-*.ohlcv-1m.dbn.zst
    python scripts/research/futures_classics.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import futures_daily as F  # noqa: E402
from scripts.research import trend as T  # noqa: E402
from scripts.research import trend_futures as Q  # noqa: E402

REPORT = REPO / "reports" / "futures_classics"
BARS = (2.13, 1.96, 1.65)
# days held at the end of a month and at the start of the next
WINDOW = {"bonds": (3, 0), "stocks": (1, 3)}
SHOWN = {"bonds": "ZN ZT ZF TN ZB UB".split(), "stocks": "ES NQ YM RTY".split()}
NEW_FROM = {"bonds": "2019", "stocks": "2010", "carry": "2013"}
GROUPS = ("energy metals crops animals".split(), ["currencies"])


def months(change: pd.Series, side: pd.Series, swap: pd.Series, before: int, after: int):
    """The rule month by month. A month runs from the day after one stay to the last day of the next.

    `change` is a day's move, `side` what one side cost the day before, `swap` the same for moving to
    the next contract. Returns what the stay earned after costs, and how much better its average day
    was than the other days'."""
    d = pd.DataFrame({"change": change, "side": side, "swap": swap}).dropna()
    d["leave"] = d.side.shift(-1)  # what it costs to get out at the end of the day
    month = pd.PeriodIndex(d.index, freq="M")
    first = d.groupby(month).cumcount() + 1
    last = d.groupby(month).cumcount(ascending=False) + 1
    d["month"] = month - (first <= after).astype(int).to_numpy()
    d["held"] = (last <= before) | (first <= after)
    d = d[(d.month > month[0]) & (d.month < month[-1])]
    stay, rest = d[d.held].groupby("month"), d[~d.held].groupby("month")
    paid = stay.side.first() + stay.leave.last() + stay.swap.sum() - stay.swap.first()
    out = pd.DataFrame({"earned": stay.change.sum(), "paid": paid})
    out["net"] = out.earned - out.paid
    out["better"] = out.net / stay.size() - rest.change.mean()
    return out


def t_value(x: pd.Series) -> float:
    return x.mean() / x.std() * np.sqrt(len(x))


def carry(daily: pd.DataFrame) -> pd.DataFrame:
    """day x market: what the contract held gains on the next one in a year if prices stand still,
    averaged over the last 252 days."""
    held = F.held_contracts(daily)
    out = {}
    for m in (m for m in held if F.MARKETS[m] in sum(GROUPS, [])):
        d = daily[daily.market == m]
        recent = F.recent_volume(d, held.index)
        near, names = held.loc[recent.index, m].astype(int), recent.columns.to_numpy()
        later = recent.where(names[None, :] > near.to_numpy()[:, None], -1.0)
        far = later.idxmax(axis=1)
        price = d.pivot(index="day", columns="contract", values="price")
        price = price.reindex(recent.index).ffill().to_numpy()
        row = np.arange(len(recent))
        gap = np.log(
            price[row, recent.columns.get_indexer(near)]
            / price[row, recent.columns.get_indexer(far)]
        )
        apart = (far // 100 - near // 100) * 12 + far % 100 - near % 100
        out[m] = (gap * 12 / apart).where(later.max(axis=1) > 0)
    return pd.DataFrame(out).reindex(held.index).rolling(252, min_periods=200).mean()


def carry_positions(change: pd.DataFrame, gap: pd.DataFrame) -> pd.DataFrame:
    """What to hold, as a share of the account, decided on the last day of every month."""

    def at_ten_percent(w: pd.Series, d: int) -> pd.Series:
        past = change[w.index].iloc[d - 251 : d + 1].fillna(0.0)
        return w * T.TARGET / ((past @ w).std() * np.sqrt(252))

    month = change.index.str[:7].to_numpy()
    out = {}
    for d in np.flatnonzero(month[:-1] != month[1:]):
        if d < 252:
            continue
        halves = []
        for group in GROUPS:
            rank = gap.loc[gap.index[d], [m for m in gap if F.MARKETS[m] in group]].dropna().rank()
            halves.append(at_ten_percent(rank - rank.mean(), d) / 2)
        out[change.index[d]] = at_ten_percent(pd.concat(halves), d)
    return pd.DataFrame(out).T.reindex(columns=change.columns).fillna(0.0)


def verdicts(t: Dict[str, float], new: Dict[str, float]) -> Dict[str, str]:
    """Holm's rule for several tries, and the years after the paper."""
    out, passing = {}, True
    for bar, name in zip(BARS, sorted(t, key=t.get, reverse=True)):
        passing = passing and t[name] >= bar
        good = passing and new[name] > 0
        out[name] = "CONFIRMED" if good else "CONTRADICTED" if t[name] <= 0 else "OPEN"
    return out


def main() -> int:
    gaps = pd.read_csv(F.GAPS, index_col="market")["gap"]
    at_16 = pd.read_csv(F.PRICES_16)
    change, cost = Q.series(at_16[at_16.market.isin(sum(SHOWN.values(), []))], gaps)
    rows, t, new, years = [], {}, {}, {}
    for name, markets in SHOWN.items():
        for m in markets:
            x = months(change[m], cost["side"][m], cost["swap"][m], *WINDOW[name])
            late = x[x.index >= pd.Period(NEW_FROM[name], "M")]
            rows.append(
                {
                    "rule": name,
                    "future": m,
                    "months": len(x),
                    "earned_a_year": x.earned.mean() * 1200,
                    "paid_a_year": x.paid.mean() * 1200,
                    "net_a_year": x.net.mean() * 1200,
                    "sharpe": x.net.mean() / x.net.std() * np.sqrt(12),
                    "t": t_value(x.better),
                    "new_years_net": late.net.mean() * 1200,
                    "new_years_t": t_value(late.better),
                }
            )
            if m == markets[0]:
                t[name], new[name] = rows[-1]["t"], late.better.mean()
                years[name] = x.net.groupby(x.index.year).sum() * 100

    daily = pd.read_csv(F.PRICES)
    change, cost = Q.series(daily, gaps)
    r = Q.result(change, cost, carry_positions(change, carry(daily)))
    net = (r["earned"] - r["paid"]).sum(axis=1)
    s, late = T.score(net), net[net.index >= NEW_FROM["carry"]]
    t["carry"], new["carry"] = s["t"], late.mean()
    years["carry"] = net.groupby(net.index.str[:4].astype(int)).sum() * 100
    rows.append(
        {
            "rule": "carry",
            "future": "27",
            "months": round(len(net) / 21),
            "earned_a_year": r["earned"].sum(axis=1).mean() * 25200,
            "paid_a_year": r["paid"].sum(axis=1).mean() * 25200,
            "net_a_year": s["pct_a_year"],
            "sharpe": s["sharpe"],
            "t": s["t"],
            "new_years_net": late.mean() * 25200,
            "new_years_t": T.score(late)["t"],
        }
    )
    for name, group in zip(("carry, commodities", "carry, currencies"), GROUPS):
        part = (r["earned"] - r["paid"])[[m for m in change if F.MARKETS[m] in group]].sum(axis=1)
        years[name] = part.groupby(part.index.str[:4].astype(int)).sum() * 100

    table = pd.DataFrame(rows).round(2)
    print(table.to_string(index=False))
    print(f"\nPercent by year, after costs\n{pd.DataFrame(years).round(1).to_string()}\n")
    for name, word in verdicts(t, new).items():
        print(f"{name}: {word}")
    table.to_csv(REPORT / "summary.csv", index=False)
    pd.DataFrame(years).round(2).rename_axis("year").to_csv(REPORT / "by_year.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
