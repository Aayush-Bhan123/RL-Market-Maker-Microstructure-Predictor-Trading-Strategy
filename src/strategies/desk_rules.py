"""The trading desk's five buy rules, on daily prices.

The ideas are the one-line descriptions in quant-os, a free AI trading desk for Claude Code
(github.com/Jakeschincariol/quant-os). This is not its code. The numbers are the usual textbook ones,
chosen before any test and never tuned.

A rule looks at a day after its close and buys at the next day's open. It sells at a stop below or a
target above the price it paid, or when its time is up. `scripts/research/desk_rules.py` tests the rules
on ten years of prices. Only a rule that passes may trade.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rule:
    says: str  # in one plain sentence
    days: int = 20  # sold at the close of this day, if nothing else happened
    stop: float = 2.0  # average daily ranges below the price paid
    target: Optional[float] = 4.0  # the same above it
    stop_percent: Optional[float] = None  # instead of `stop`
    back_to_average: bool = False  # sold the morning after it closes above its 20-day average


RULES = {
    "breakout": Rule("It closed above its highest price of the last 20 days, on heavy trading."),
    "pullback": Rule("It is in an uptrend, dipped to its 20-day average and turned up again."),
    "mean_reversion": Rule(
        "It is in an uptrend, but fell unusually far below its 20-day average.",
        target=None,
        back_to_average=True,
    ),
    "liquidity_sweep": Rule(
        "It dipped under its lowest price of the last 20 days, snapped back and jumped up."
    ),
    "long_term": Rule(
        "It had fallen 20% or more from its yearly high and now closed above its 200-day average.",
        days=252,
        target=None,
        stop_percent=25.0,
    ),
}


def measures(bars: pd.DataFrame) -> pd.DataFrame:
    """The averages the rules look at. bars: open, high, low, close and volume, one row a day."""
    c, h, low = bars["close"], bars["high"], bars["low"]
    before = c.shift(1)
    span = pd.concat([h - low, (h - before).abs(), (low - before).abs()], axis=1).max(axis=1)
    return pd.DataFrame(
        {
            "average20": c.rolling(20).mean(),
            "spread20": c.rolling(20).std(),
            "average50": c.rolling(50).mean(),
            "average200": c.rolling(200).mean(),
            "range20": span.rolling(20).mean(),
            "high20": h.rolling(20).max().shift(1),  # of the 20 days before
            "low20": low.rolling(20).min().shift(1),
            "volume20": bars["volume"].rolling(20).mean().shift(1),
            "high252": h.rolling(252).max(),
        }
    )


def signals(bars: pd.DataFrame, m: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One column a rule: True on the days whose close says buy."""
    m = measures(bars) if m is None else m
    c, h, low, v = bars["close"], bars["high"], bars["low"], bars["volume"]
    uptrend = (c > m["average200"]) & (m["average50"] > m["average200"])
    fallen = (c / m["high252"] - 1 <= -0.20).rolling(60).max().fillna(0).astype(bool)
    swept = (low < m["low20"]) & (c > m["low20"])  # under the old low, but closed above it
    lately = swept.shift(1).rolling(5, min_periods=1).max().fillna(0).astype(bool)
    s = pd.DataFrame(
        {
            "breakout": (c > m["high20"]) & (v >= 1.5 * m["volume20"]),
            "pullback": uptrend
            & (c.shift(2) > m["average20"].shift(2))
            & (low.shift(1) <= m["average20"].shift(1))
            & (c > h.shift(1)),
            "mean_reversion": (c > m["average200"]) & (c < m["average20"] - 2 * m["spread20"]),
            "liquidity_sweep": lately & (low > h.shift(2)),
            "long_term": fallen & (c > m["average200"]) & (c.shift(1) <= m["average200"].shift(1)),
        }
    )
    return s.where(m["high252"].notna(), False)  # every rule starts after a year of prices


def levels(rule: Rule, price: float, daily_range: float) -> tuple:
    """(stop, target) for a purchase at this price; the target may be None."""
    below = price * rule.stop_percent / 100 if rule.stop_percent else rule.stop * daily_range
    return price - below, price + rule.target * daily_range if rule.target else None


@dataclass
class Trade:
    signal: int  # the row whose close said buy
    entry: int
    exit: int
    paid: float
    got: float
    why: str
    at_open: bool = False  # sold at the open of the exit day


def play(bars: pd.DataFrame, m: pd.DataFrame, t: int, rule: Rule) -> Optional[Trade]:
    """The trade that a signal on row t leads to. On a day that touches both the stop and the target,
    the stop counts. None if there is no next day."""
    o, h, low, c = (bars[k].to_numpy() for k in ("open", "high", "low", "close"))
    e, last = t + 1, len(bars) - 1
    if e > last:
        return None
    paid = o[e]
    stop, target = levels(rule, paid, m["range20"].iat[t])
    average = m["average20"].to_numpy()
    for d in range(e, min(e + rule.days, len(bars))):
        if d > e and o[d] <= stop:
            return Trade(t, e, d, paid, o[d], "stop", True)
        if low[d] <= stop:
            return Trade(t, e, d, paid, stop, "stop")
        if target and d > e and o[d] >= target:
            return Trade(t, e, d, paid, o[d], "target", True)
        if target and h[d] >= target:
            return Trade(t, e, d, paid, target, "target")
        if rule.back_to_average and c[d] >= average[d] and d < last:
            return Trade(t, e, d + 1, paid, o[d + 1], "back to average", True)
    return Trade(t, e, d, paid, c[d], "time" if d == e + rule.days - 1 else "end of prices")


def trades(bars: pd.DataFrame, name: str, m=None, s=None) -> List[Trade]:
    """All trades of one rule on one stock, one at a time."""
    m = measures(bars) if m is None else m
    s = signals(bars, m) if s is None else s
    found, free = [], 0
    for t in np.flatnonzero(s[name].to_numpy()):
        if t >= free:
            trade = play(bars, m, t, RULES[name])
            if trade is None:
                break
            found.append(trade)
            free = trade.exit
    return found
