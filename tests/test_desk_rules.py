"""The desk's five rules and their ten-year test, on made-up prices."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import desk_rules as D
from src.strategies import desk_rules as R

DAYS = pd.bdate_range("2016-01-04", "2026-07-24").strftime("%Y-%m-%d")


def prices(seed, days=700, drift=0.0003, move=0.012, start=0):
    """A random walk with 30 steps a day."""
    rng = np.random.default_rng(seed)
    night = rng.normal(drift / 3, move / 2, days)
    path = np.cumsum(rng.normal(drift / 45, move / 6.5, (days, 30)), axis=1)
    base = np.log(50) + np.r_[0, np.cumsum(night + path[:, -1])[:-1]] + night
    return pd.DataFrame(
        {
            "open": np.exp(base),
            "high": np.exp(base + np.maximum(path.max(1), 0)),
            "low": np.exp(base + np.minimum(path.min(1), 0)),
            "close": np.exp(base + path[:, -1]),
            "volume": 1e6 * np.exp(rng.normal(0, 0.4, days)),
        },
        index=DAYS[start : start + days],
    )


def calm(days=300, slope=0.05):
    """A slow, even rise: a day opens at the last close, and its range is 1."""
    c = 100 + slope * np.arange(days)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame(
        {"open": o, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1e6}, index=DAYS[:days]
    )


def fired(b, name):
    return list(np.flatnonzero(R.signals(b)[name]))


def test_breakout_needs_a_new_high_and_heavy_trading():
    b = calm(slope=0)
    b.iloc[280, [1, 3]] = 103.0
    assert fired(b, "breakout") == []
    b.iloc[280, 4] = 1.6e6
    assert fired(b, "breakout") == [280]


def test_pullback_dips_to_the_average_and_turns_up():
    b = calm()
    b.iloc[280, [2, 3]] -= 1.0  # to its average, still in the uptrend
    assert fired(b, "pullback") == []
    b.iloc[281, [1, 3]] = b["high"].iat[280] + 0.2
    assert fired(b, "pullback") == [281]


def test_mean_reversion_buys_a_deep_fall_in_an_uptrend_only():
    b = calm()
    b.iloc[280, [2, 3]] -= 3.0
    assert fired(b, "mean_reversion") == [280]
    down = calm(slope=-0.05)
    down.iloc[280, [2, 3]] -= 3.0
    assert fired(down, "mean_reversion") == []


def test_liquidity_sweep_is_a_dip_under_the_low_then_a_jump():
    b = calm(slope=0)
    b.iloc[280, 2] = 98.0  # under the old low of 99.5, closes above it
    assert fired(b, "liquidity_sweep") == []
    b.iloc[282:, [0, 1, 2, 3]] += 1.5  # from 282 on, every low is above the high of 281
    assert fired(b, "liquidity_sweep") == [282, 283]
    late = calm(slope=0)
    late.iloc[280, 2] = 98.0
    late.iloc[288:, [0, 1, 2, 3]] += 1.5
    assert fired(late, "liquidity_sweep") == []


def test_long_term_waits_for_the_recovery():
    c = np.r_[np.linspace(100, 130, 252), np.linspace(130, 95, 40), np.linspace(95, 125, 60)]
    b = calm(len(c)).assign(open=c, high=c + 0.5, low=c - 0.5, close=c)
    days = fired(b, "long_term")
    average = b["close"].rolling(200).mean()
    assert len(days) == 1 and days[0] > 292
    assert c[days[0]] > average.iat[days[0]] and c[days[0] - 1] <= average.iat[days[0] - 1]


def path(rows):
    """300 calm days at 100 with a range of 1, then these days (open, high, low, close)."""
    b = calm(300 + len(rows), slope=0)
    b.iloc[300:, :4] = rows
    return b


@pytest.mark.parametrize(
    "rows, exit, got, why",
    [
        ([(100, 101, 97.9, 99)], 300, 98, "stop"),  # two ranges below the 100 paid
        ([(100, 101, 99, 99), (97, 98, 96, 97)], 301, 97, "stop"),  # opens under the stop
        ([(100, 104.5, 99, 103)], 300, 104, "target"),
        ([(100, 101, 99, 101), (105, 106, 104, 105)], 301, 105, "target"),  # opens above it
        ([(100, 104.5, 97.5, 103)], 300, 98, "stop"),  # both on one day: the worse one
        ([(100, 101, 99, 100.5)] * 25, 319, 100.5, "time"),
        ([(100, 101, 99, 100.5)] * 5, 304, 100.5, "end of prices"),
    ],
)
def test_how_a_trade_ends(rows, exit, got, why):
    b = path(rows)
    t = R.play(b, R.measures(b), 299, R.RULES["breakout"])
    assert (t.entry, t.exit, t.paid, t.why) == (300, exit, 100, why)
    assert t.got == pytest.approx(got)


def test_mean_reversion_sells_the_morning_after_it_is_back():
    b = path([(98, 99, 97, 98), (98, 101, 98, 100.5), (100.2, 101, 100, 100)])
    t = R.play(b, R.measures(b), 299, R.RULES["mean_reversion"])
    assert (t.exit, t.got, t.why, t.at_open) == (302, 100.2, "back to average", True)


def test_nothing_looks_ahead():
    b = prices(3)
    whole, m = R.signals(b), R.measures(b)
    for cut in (300, 431, 602):
        assert R.signals(b.iloc[:cut]).equals(whole.iloc[:cut])
        pd.testing.assert_frame_equal(R.measures(b.iloc[:cut]), m.iloc[:cut])


# The same test again, written separately and one step at a time.


def slow_signal(b, t, name):
    o, h, l, c, v = (b[k].tolist() for k in ("open", "high", "low", "close", "volume"))
    if t < 251:
        return False

    def mean(x, n, at=t):
        return sum(x[at - n + 1 : at + 1]) / n

    if name == "breakout":
        return c[t] > max(h[t - 20 : t]) and v[t] >= 1.5 * mean(v, 20, t - 1)
    if name == "pullback":
        up = c[t] > mean(c, 200) < mean(c, 50)
        return (
            up
            and c[t - 2] > mean(c, 20, t - 2)
            and l[t - 1] <= mean(c, 20, t - 1)
            and c[t] > h[t - 1]
        )
    if name == "mean_reversion":
        spread = float(np.std(c[t - 19 : t + 1], ddof=1))
        return c[t] > mean(c, 200) and c[t] < mean(c, 20) - 2 * spread
    if name == "liquidity_sweep":
        swept = any(l[k] < min(l[k - 20 : k]) < c[k] for k in range(t - 5, t))
        return swept and l[t] > h[t - 2]
    low = any(k >= 251 and c[k] / max(h[k - 251 : k + 1]) <= 0.8 for k in range(t - 59, t + 1))
    return low and c[t] > mean(c, 200) and c[t - 1] <= mean(c, 200, t - 1)


def slow_trades(b, name):
    o, h, l, c = (b[k].tolist() for k in ("open", "high", "low", "close"))
    out, t = [], 0
    while t < len(b) - 1:
        if not slow_signal(b, t, name):
            t += 1
            continue
        paid, e = o[t + 1], t + 1
        spans = [max(h[k], c[k - 1]) - min(l[k], c[k - 1]) for k in range(t - 19, t + 1)]
        size = sum(spans) / 20
        stop = paid * 0.75 if name == "long_term" else paid - 2 * size
        target = paid + 4 * size if name not in ("long_term", "mean_reversion") else float("inf")
        d, limit = e, e + (252 if name == "long_term" else 20) - 1
        while True:
            opened = d > e
            if opened and o[d] <= stop or l[d] <= stop:
                got, at_open = (o[d], True) if opened and o[d] <= stop else (stop, False)
                break
            if opened and o[d] >= target or h[d] >= target:
                got, at_open = (o[d], True) if opened and o[d] >= target else (target, False)
                break
            last = d == len(b) - 1
            if name == "mean_reversion" and not last and c[d] >= sum(c[d - 19 : d + 1]) / 20:
                d, got, at_open = d + 1, o[d + 1], True
                break
            if d == limit or last:
                got, at_open = c[d], False
                break
            d += 1
        out.append((t, e, d, paid, got, at_open))
        t = d
    return out


@pytest.mark.parametrize("name", list(R.RULES))
def test_a_second_version_finds_the_same_trades(name):
    found = 0
    for seed in range(3):
        b = prices(seed, days=600, move=0.02)
        mine = [(t.signal, t.entry, t.exit, t.paid, t.got, t.at_open) for t in R.trades(b, name)]
        assert np.allclose(np.array(mine, float), np.array(slow_trades(b, name), float))
        found += len(mine)
    assert found


def test_a_second_version_gets_the_same_score():
    b = {f"S{k}": prices(k, days=800, start=100, move=0.02) for k in range(4)}
    line, book = D.test("breakout", {"stocks": b}, {"stocks": D.average(b)}, ("stocks",))
    days = list(b["S0"].index)
    n = len(days)
    first = next(k for k in range(n) if days[k] >= D.START)
    kinds = ("day", "from_open", "night")
    own = {}
    for s, x in b.items():
        o, c = x["open"].tolist(), x["close"].tolist()
        own[s] = {
            "day": [0] + [c[k] / c[k - 1] - 1 for k in range(1, n)],
            "from_open": [c[k] / o[k] - 1 for k in range(n)],
            "night": [0] + [o[k] / c[k - 1] - 1 for k in range(1, n)],
        }
    market = {h: [sum(own[s][h][k] for s in b) / len(b) for k in range(n)] for h in kinds}
    held = [[] for _ in days]  # each day: (stock, kind of hours, what the trade made)
    for s, x in b.items():
        c = x["close"].tolist()
        for _, e, out, paid, got, at_open in slow_trades(x, "breakout"):
            for k in range(e, out + 1) if e >= first else ():
                r = (got if k == out else c[k]) / (paid if k == e else c[k - 1]) - 1
                r -= 0.0005 * ((k == e) + (k == out))
                held[k].append(
                    (s, "from_open" if k == e else "night" if k == out and at_open else "day", r)
                )
    usual = {(s, h): 0.0 for s in b for h in kinds}
    for day in held[first:]:
        for s, h, _ in day:
            usual[s, h] += 1 / len(day) / (n - first)
    skill = []
    for k in range(first, n):
        x = sum(r - market[h][k] for _, h, r in held[k]) / max(len(held[k]), 1)
        skill.append(x - sum(w * (own[s][h][k] - market[h][k]) for (s, h), w in usual.items()))
    assert np.allclose(book["skill"], skill)
    assert line["skill t"] == pytest.approx(
        np.mean(skill) / np.std(skill, ddof=1) * len(skill) ** 0.5
    )
    y = np.array([np.mean([r for *_, r in day]) for day in held[first:] if day])
    x = np.array(
        [np.mean([market[h][k] for _, h, _ in held[k]]) for k in range(first, n) if held[k]]
    )
    beta = np.cov(x, y, bias=True)[0, 1] / x.var()
    alpha = y.mean() - beta * x.mean()
    weight = (x.var() - x.mean() * (x - x.mean())) / (len(x) * x.var())  # of each day in alpha
    e = y - alpha - beta * x
    t = alpha / np.sqrt((weight**2 * e**2).sum() * len(x) / (len(x) - 2))
    assert (line["money, bps a day"], line["money t"]) == pytest.approx((alpha * 1e4, t))
    assert line["skill, bps a day"] == pytest.approx(sum(skill) / len(y) * 1e4)


def test_a_real_edge_gets_a_seat_and_luck_does_not():
    def market(edge):
        out = {}
        for group, first in (("stocks", 0), ("funds", 100)):
            out[group] = {}
            for k in range(8):
                b = prices(first + k, days=1600, move=0.012)
                push = np.zeros(len(b))
                for t in np.flatnonzero(R.signals(b)["mean_reversion"]):
                    push[t + 1 : t + 6] += edge
                rise = np.exp(np.cumsum(push))
                out[group][k] = b.assign(
                    **{c: b[c] * rise for c in ("open", "high", "low", "close")}
                )
        return out

    seats = []
    for edge in (0.0, 0.01):
        bars = market(edge)
        average = {g: D.average(b) for g, b in bars.items()}
        both, funds = (
            D.test("mean_reversion", bars, average, w)[0] for w in (("stocks", "funds"), ("funds",))
        )
        seats.append(D.seat(both, funds))
    assert seats == [False, True]


def test_a_rule_without_trades_gets_no_seat():
    assert D.seat({"trades": 0}, {"trades": 0}) is False
