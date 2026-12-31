"""What the rooms of the trading desk work out, on daily prices. No orders and no network here.

Scanning: on which stocks do the rules say buy after today's close? Testing: 10,000 ways each trade could
go, and how the rules do since the desk opened. Risk: how much to buy. `scripts/live/desk.py` runs it.
"""

from __future__ import annotations

import base64
import gzip
import json
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.strategies import desk_rules as R

RISK = 0.01  # of the account, lost if a trade ends at its stop
SLOTS = 5  # trades open at once, so a trade gets at most a fifth of the account
PATHS = 10_000
YEARS_OF_DAYS = 504  # the outcomes are made of the stock's own days of the last two years
RUN = 5  # taken in runs of this many days, so that calm and wild stretches stay together
BARS = 24  # in the picture of the outcomes
ENOUGH = 312  # days of prices the rules look back on

Bars = Dict[str, pd.DataFrame]


# ---------------------------------------------------------------- scanning


def ideas(bars: Bars, day: str) -> List[dict]:
    """What the rules want to buy at the next open, judged on the close of `day`. A stock is skipped if it
    did not trade that day, or if the rule is still in an earlier trade of it."""
    found = []
    for symbol, b in bars.items():
        if len(b) < ENOUGH or b.index[-1] != day:
            continue
        m = R.measures(b)
        s = R.signals(b, m)
        for name, rule in R.RULES.items():
            if not s[name].iat[-1]:
                continue
            earlier = R.trades(b, name, m, s)
            if earlier and earlier[-1].why == "end of prices":
                continue
            price, daily_range = b["close"].iat[-1], m["range20"].iat[-1]
            stop, target = R.levels(rule, price, daily_range)
            found.append(
                {
                    "id": f"{day}-{symbol}-{name}",
                    "symbol": symbol,
                    "rule": name,
                    "price": float(price),
                    "range": float(daily_range),
                    "stop": float(stop),
                    "target": None if target is None else float(target),
                    "traded": float((b["close"] * b["volume"]).iloc[-20:].mean()),
                }
            )
    return found


# ---------------------------------------------------------------- testing


def outcomes(bars: pd.DataFrame, rule: R.Rule, cost: float, paths: int = PATHS, seed: int = 0):
    """How the trade ends in each of 10,000 made-up futures, as a part of the price paid, after costs; and
    how: 0 stop, 1 target, 2 back at its average, 3 out of time.

    A future is put together from the stock's own days of the last two years. They are scaled to how much
    it moves now, and its average rise is taken out, because nobody knows whether that goes on."""
    m = R.measures(bars)
    price, daily_range = bars["close"].iat[-1], m["range20"].iat[-1]
    b = bars.iloc[-YEARS_OF_DAYS - 1 :]
    before = b["close"].shift(1)
    steps = np.log(b[["open", "high", "low", "close"]].div(before, axis=0)).iloc[1:].to_numpy()
    spans = np.maximum(steps[:, 1], 0) - np.minimum(steps[:, 2], 0)
    steps = steps * (daily_range / price) / spans.mean()
    steps = steps - np.log(np.exp(steps[:, 3]).mean())

    rng = np.random.default_rng(seed)
    close = np.full(paths, price)
    last20 = np.tile(bars["close"].to_numpy()[-20:], (paths, 1)) if rule.back_to_average else None
    got, how = np.full(paths, np.nan), np.full(paths, 3)
    leaving = np.zeros(paths, bool)
    paid = stop = target = start = None

    def leave(who, at, why):
        who = who & np.isnan(got)
        got[who], how[who] = np.broadcast_to(at, paths)[who], why

    for d in range(rule.days):
        if d % RUN == 0:
            start = rng.integers(0, len(steps), paths)
        day = close[:, None] * np.exp(steps[(start + d % RUN) % len(steps)])
        opened, high, low, close = day.T
        if d == 0:
            paid = opened
            stop, target = R.levels(rule, paid, daily_range)
        else:
            leave(leaving, opened, 2)
            leave(opened <= stop, opened, 0)
        leave(low <= stop, stop, 0)
        if target is not None:
            if d > 0:
                leave(opened >= target, opened, 1)
            leave(high >= target, target, 1)
        if last20 is not None:
            last20[:, d % 20] = close
            leaving = close >= last20.mean(axis=1)
        if not np.isnan(got).any():
            break
    leave(np.ones(paths, bool), close, 3)
    return got / paid - 1 - 2 * cost, how


def summary(results: np.ndarray, how: np.ndarray) -> dict:
    """The outcomes in a few numbers, in percent, and as bars for a picture."""
    low, high = np.percentile(results, [0.5, 99.5]) * 100
    counts, edges = np.histogram(np.clip(results * 100, low, high), BARS, (low, high))
    p5, p50, p95 = np.percentile(results, [5, 50, 95]) * 100
    return {
        "wins": round((results > 0).mean() * 100, 1),
        "average": round(results.mean() * 100, 2),
        "bad": round(p5, 2),
        "middle": round(p50, 2),
        "good": round(p95, 2),
        "stop": round((how == 0).mean() * 100, 1),
        "target": round((how == 1).mean() * 100, 1),
        "from": round(edges[0], 2),
        "to": round(edges[-1], 2),
        "bars": counts.tolist(),
    }


def holding(bars: Bars) -> pd.DataFrame:
    """What a dollar in all of them, in equal parts, is worth at each open and close."""
    close = pd.DataFrame({s: b["close"] for s, b in bars.items()})
    open_ = pd.DataFrame({s: b["open"] for s, b in bars.items()})
    before = close.shift(1)
    at_close = (close / before).mean(axis=1).fillna(1).cumprod()
    at_open = at_close.shift(1).fillna(1) * (open_ / before).mean(axis=1).fillna(1)
    return pd.DataFrame({"open": at_open, "close": at_close})


def record(groups: Dict[str, Bars], costs: Dict[str, float], since: str) -> Dict[str, dict]:
    """How each rule does on the trades it began on or after `since`, against holding all of them for the
    same time. In percent, after costs. Trades that are still open count at the last price."""
    found = {name: [] for name in R.RULES}
    for group, bars in groups.items():
        all_of_them = holding(bars)
        for b in bars.values():
            if len(b) < ENOUGH or b.index[-1] < since:
                continue
            m = R.measures(b)
            s = R.signals(b, m)
            for name in R.RULES:
                for t in R.trades(b, name, m, s):
                    if b.index[t.entry] < since:
                        continue
                    begin, end = all_of_them.loc[b.index[t.entry]], all_of_them.loc[b.index[t.exit]]
                    held = (end["open"] if t.at_open else end["close"]) / begin["open"] - 1
                    made = t.got / t.paid - 1 - 2 * costs[group]
                    found[name].append((made, held, t.why == "end of prices"))
    out = {}
    for name, rows in found.items():
        x = np.array(rows, float).reshape(-1, 3)
        done = x[x[:, 2] == 0]
        out[name] = {
            "open": int(x[:, 2].sum()),
            "done": len(done),
            "won": int((done[:, 0] > 0).sum()),
            "average": round(x[:, 0].mean() * 100, 2) if len(x) else None,
            "holding": round(x[:, 1].mean() * 100, 2) if len(x) else None,
        }
    return out


# ---------------------------------------------------------------- risk


def size(price: float, stop: float, equity: float) -> dict:
    """How many shares, so that the stop costs 1% of the account, and the trade a fifth of it at most.

    `money` is what the desk would spend if it could buy parts of a share."""
    money = min(equity * RISK * price / (price - stop), equity / SLOTS)
    shares = int(money / price)
    return {"money": round(money, 2), "shares": shares}


# ---------------------------------------------------------------- the message to the screen


def pack(state: dict) -> str:
    """The state as short text: a message may have 4,096 bytes at most."""
    raw = json.dumps(state, separators=(",", ":"), ensure_ascii=False).encode()
    return base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()


def unpack(text: str) -> dict:
    return json.loads(gzip.decompress(base64.b64decode(text)))


def rounded(x: Optional[float], digits: int = 2) -> Optional[float]:
    return None if x is None else round(float(x), digits)
