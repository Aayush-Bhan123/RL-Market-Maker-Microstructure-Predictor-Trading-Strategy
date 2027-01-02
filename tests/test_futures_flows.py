"""Tests for the three rules that go ahead of forced trades, on made-up prices."""

import math
import statistics

import numpy as np
import pandas as pd
import pytest

from scripts.research import futures_daily as F
from scripts.research import futures_flows as W


def made_up(n=620, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-02", periods=n).strftime("%Y-%m-%d")
    stocks = pd.Series(rng.normal(0.0003, 0.01, n), days)
    return stocks, pd.Series(rng.normal(0.0001, 0.004, n), days)


def halves_by_hand(stocks, bonds):
    days, s, b = list(stocks.index), list(stocks), list(bonds)

    def fund(goes_back):
        share, out = 0.6, []
        for i in range(len(s)):
            if i and goes_back(i, out[-1]):
                share = 0.6
            up, down = share * (1 + s[i]), (1 - share) * (1 + b[i])
            share = up / (up + down)
            out.append(share - 0.6)
        return out

    def last_of_month(i):
        return i + 1 < len(days) and days[i][:7] != days[i + 1][:7]

    funds = [fund(lambda i, off, k=k: abs(off) >= k / 1000) for k in range(26)]
    average = [sum(f[i] for f in funds) / 26 for i in range(len(s))]
    monthly = fund(lambda i, off: last_of_month(i - 1))
    ends = np.array([last_of_month(i) for i in range(len(s))])
    fast = W.distances(stocks.to_numpy(), bonds.to_numpy(), ends)
    assert fast == pytest.approx(np.column_stack([average, monthly]), abs=1e-12)

    def sign(x):
        return (x > 0) - (x < 0)

    calendar, threshold = [], []
    for j in range(len(s)):
        x = 0
        if j >= 5 and last_of_month(j - 1):
            x = sign(monthly[j - 5])
        elif any(last_of_month(k) for k in range(j, j + 4) if k < len(s)) and j:
            x = -sign(monthly[j - 1])
        calendar.append(x)
        threshold.append(-average[j - 1] if j else 0)
    out = []
    for j in range(253, len(s)):
        risk = [sum((x[k] * (s[k] - b[k])) ** 2 for k in range(j)) for x in (calendar, threshold)]
        scale = math.sqrt(risk[0] / risk[1])
        out.append((threshold[j] * scale / 2, calendar[j] / 2))
    return out


def test_rebalance_by_hand():
    stocks, bonds = made_up()
    month = stocks.index.str[:7]
    for end in np.flatnonzero(month[1:] != month[:-1])[::2]:
        stocks.iloc[end - 4] = 0.06  # a distance that turns around in the last four days
        stocks.iloc[end - 3] = -0.15
    fast, slow = W.rebalance(stocks, bonds), halves_by_hand(stocks, bonds)
    assert len(fast) == len(slow) == len(stocks) - 253
    assert fast.to_numpy() == pytest.approx(np.array(slow), abs=1e-12)
    assert 0.15 < (fast.calendar != 0).mean() < 0.3  # five days of a month
    # the last month is not complete, so nobody knows its last four days
    assert not fast.calendar[-3:].any()


def test_rebalance_sells_what_did_better():
    stocks, bonds = made_up()
    stocks.iloc[400] = 0.08
    w = W.rebalance(stocks, bonds)
    assert w.threshold[stocks.index[401]] < -0.5


@pytest.mark.parametrize("day", [300, 450])
def test_nothing_looks_ahead(day):
    stocks, bonds = made_up()
    other = stocks.copy()
    other.iloc[day:] = 0.02
    today = stocks.index[day]
    pd.testing.assert_frame_equal(
        W.rebalance(stocks, bonds)[:today], W.rebalance(other, bonds)[:today]
    )
    pd.testing.assert_series_equal(W.reversal(stocks)[:today], W.reversal(other)[:today])


def test_reversal_by_hand():
    stocks, _ = made_up()
    w, r = W.reversal(stocks), list(stocks)
    assert len(w) == len(r) - 252
    for j in range(252, len(r)):
        pull = 4 * r[j - 1] + 3 * r[j - 2] + 2 * r[j - 3] + r[j - 4]
        usual = statistics.stdev(r[j - 252 : j])
        assert w[stocks.index[j]] == pytest.approx(-pull / (10 * usual))


def test_daily_result_by_hand():
    days = ["2020-01-02", "2020-01-03", "2020-01-06"]
    w = pd.DataFrame({"ES": [0.5, -0.25, -0.25]}, days)
    change = pd.DataFrame({"ES": [0.01, 0.02, -0.03]}, days)
    side = pd.DataFrame({"ES": [0.001, 0.002, 0.003]}, days)
    swap = pd.DataFrame({"ES": [0.0, 0.0, 0.006]}, days)
    r = W.daily_result(w, change, pd.concat({"side": side, "swap": swap}, axis=1))
    assert r.earned.tolist() == pytest.approx([0.005, -0.005, 0.0075])
    assert r.paid.tolist() == pytest.approx([0.0005, 0.0015, 0.0015])


def sessions(wild, n=34, seed=5):
    """Days that trend, so that the rule has something to do; if wild, half of them in a strange way"""
    rng = np.random.default_rng(seed)
    x, price = np.empty((n, 390, 5)), 3000.0
    before, usual_day = [], rng.uniform(0.004, 0.02, n)
    for d in range(n):
        before.append(price)
        price *= 1 + rng.normal(0, 0.003)
        drift = rng.normal(0, 0.00004)
        for m in range(390):
            if wild and d % 4 == 0:  # up fast, then slowly back: high, but under the day's average
                drift = 0.001 if m < 45 else -0.00006
            if wild and d % 4 == 1:  # up fast, and one wild minute right after 11:00
                drift = 0.004 if m < 10 else 0.1 if m == 90 else -0.0909 if m == 91 else 0.0
            start = price * (1 + rng.normal(0, 0.00002))
            price = start * (1 + drift + rng.normal(0, 0.0003))
            high = max(start, price) * (1 + rng.uniform(0, 0.0001))
            low = min(start, price) * (1 - rng.uniform(0, 0.0001))
            # most of the trading is in the minute after each half hour
            x[d, m] = start, high, low, price, rng.integers(1, 5000) * (1 if m % 30 else 3000)
    return x, np.array(before), usual_day


def session_by_hand(x, before, usual_day, d, limit):
    start = x[d][0][0]
    places = []
    for m in range(30, 390, 30):
        moves = [abs(x[k][m - 1][3] / x[k][0][0] - 1) for k in range(d - 14, d)]
        usual = sum(moves) / 14
        worth = sum((h + low + c) / 3 * v for _, h, low, c, v in x[d][:m])
        average = worth / sum(row[4] for row in x[d][:m])
        price = x[d][m - 1][3]
        if price > max(start, before[d]) * (1 + usual) and price > average:
            places.append(1)
        elif price < min(start, before[d]) * (1 - usual) and price < average:
            places.append(-1)
        else:
            places.append(0)
    points, sides, place = 0.0, 0, 0
    for k, new in enumerate(places):
        sides += abs(new - place)
        place = new
        m = 30 * (k + 1)
        leave = x[d][m + 30][0] if m + 30 < 390 else x[d][389][3]
        points += place * (leave - x[d][m][0])
    sides += abs(place)
    size = min(limit, 0.02 / usual_day[d])
    return size * points / start, size * sides * 0.1 / start, sides


@pytest.mark.parametrize("wild, limit", [(True, 4.0), (False, 4.0), (False, 1.0)])
def test_intraday_by_hand(wild, limit):
    x, before, usual_day = sessions(wild)
    r = W.intraday(x, before, usual_day, 0.1, limit)
    assert {0, 2, 4} <= set(r[14:, 2])  # in and out, or two such trips
    for d in range(14, len(x)):
        assert r[d] == pytest.approx(session_by_hand(x, before, usual_day, d, limit))


def test_a_minute_without_a_trade_keeps_the_last_price():
    x = np.full((1, 390, 5), np.nan)
    x[0, 1] = 10, 12, 9, 11, 5
    x[0, 3] = 13, 14, 12, 12, 7
    got = W.no_trade_no_change(x)[0]
    assert got[:5].tolist() == [
        [10, 10, 10, 10, 0],
        [10, 12, 9, 11, 5],
        [11, 11, 11, 11, 0],
        [13, 14, 12, 12, 7],
        [12, 12, 12, 12, 0],
    ]


def test_only_full_sessions():
    x = np.ones((4, 390, 5))
    x[1, 225:] = np.nan  # closed at 13:15
    x[2, 100:140] = np.nan  # a hole of 40 minutes
    x[3, 100:115] = np.nan  # the exchange stopped for 15
    assert W.full_sessions(x).tolist() == [True, False, False, True]


def test_minutes_go_to_their_place():
    ns = lambda text: pd.Timestamp(text, tz="America/New_York").value  # noqa: E731
    kinds = [("instrument_id", "u4"), ("ts_event", "u8"), ("volume", "u8")]
    kinds += [(k, "i8") for k in ("open", "high", "low", "close")]
    rows = [
        (1, "2024-01-10 09:29", 100),  # before the session
        (1, "2024-01-10 09:30", 101),
        (2, "2024-01-10 09:30", 999),  # a contract that is not held
        (1, "2024-01-10 15:59", 102),
        (1, "2024-01-10 16:00", 103),  # after it
        (1, "2024-07-10 09:30", 104),  # in summer time
        (1, "2024-07-11 10:00", 105),  # not a day of the list
    ]
    bars = np.array(
        [(i, ns(t), 7, *[int(p * 1e9)] * 4) for i, t, p in rows],
        dtype=kinds,
    )
    c = pd.DataFrame(
        [(1, 0, 99_999, "ES", 202409), (2, 0, 99_999, "ES", 202412)],
        columns=["number", "start", "end", "market", "contract"],
    )
    held = pd.DataFrame({"ES": [202409.0, 202409.0]}, ["2024-01-10", "2024-07-10"])
    numbers = np.array([F.day_number(d) for d in held.index])
    out = {"ES": np.full((2, 390, 5), np.nan)}
    W.put_minutes(bars, c, F.Clock(16), held, numbers, out)
    filled = np.argwhere(np.isfinite(out["ES"][:, :, 3])).tolist()
    assert filled == [[0, 0], [0, 389], [1, 0]]
    assert out["ES"][0, 0].tolist() == [101, 101, 101, 101, 7]
    assert out["ES"][1, 0, 3] == 104


def test_seven_tries_need_a_higher_bar():
    new = {"a": 1.0, "b": 1.0, "c": 1.0}
    yes, no, maybe = "CONFIRMED", "CONTRADICTED", "OPEN"
    assert W.verdicts({"a": 2.25, "b": 2.34, "c": 2.4}, new) == {"a": yes, "b": yes, "c": yes}
    assert W.verdicts({"a": 2.25, "b": 2.3, "c": 2.4}, new) == {"a": maybe, "b": maybe, "c": yes}
    assert W.verdicts({"a": 2.3, "b": 2.3, "c": -0.1}, new) == {"a": maybe, "b": maybe, "c": no}
    assert W.verdicts({"a": 3.0, "b": 0.5, "c": 0.0}, {**new, "a": -1.0})["a"] == maybe
    tail = [0.5 * math.erfc(bar / math.sqrt(2)) for bar in W.BARS]
    assert [round(0.05 / p) for p in tail] == [6, 5, 4]  # one of the seven has passed already
