"""Going along with a move that is unusual for the hour: what to hold after each half hour of a day.

The rule of Zarattini, Aziz and Barbon (2024). scripts/research/futures_flows.py and intraday_funds.py test
it, and the trading desk has it on trial (src/live/desk_trial.py). Both use the functions here.

A day is an array of 390 minutes, 9:30 to 15:59 in New York, by open, high, low, close and volume.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

MINUTES = 390
MARKS = np.arange(30, MINUTES, 30)  # 10:00 to 15:30
LOOK_BACK = 14
VOLATILITY = 0.02  # of a day, which the size aims at


def by_day(bars: pd.DataFrame) -> Tuple[pd.Index, np.ndarray]:
    """One-minute prices ("2027-01-04 09:30", open, high, low, close, volume) -> days, their minutes"""
    day = bars.time.str[:10]
    minute = bars.time.str[11:13].astype(int) * 60 + bars.time.str[14:16].astype(int) - 570
    days = pd.Index(sorted(day.unique()))
    x = np.full((len(days), MINUTES, 5), np.nan)
    columns = ["open", "high", "low", "close", "volume"]
    x[days.get_indexer(day), minute] = bars[columns].to_numpy(dtype=float)
    return days, x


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
    """Full sessions in order and the price at 16:00 on the day before -> session x half hour: 1 to hold
    it, -1 to be short, 0 to be out.

    Long if the price is above the higher of today's open and yesterday's close by more than the usual
    move from the open up to that minute (the average of 14 sessions), and above the day's average price
    by volume. Short in the mirror case."""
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
