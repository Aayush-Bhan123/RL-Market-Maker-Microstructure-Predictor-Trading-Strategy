"""Tests for trend following on futures, on made-up prices."""

import math
import statistics

import numpy as np
import pandas as pd
import pytest

from scripts.research import futures_daily as F
from scripts.research import trend as T
from scripts.research import trend_futures as Q


def slowly(daily, gaps):
    """The whole test again with plain loops: day -> what it earned and what it paid."""
    days = sorted(set(daily.day))
    place = {d: i for i, d in enumerate(days)}
    price = {(r.market, r.contract, r.day): r.price for r in daily.itertuples()}
    volume = {(r.market, r.contract, r.day): r.volume for r in daily.itertuples()}
    last = {}
    for m, c, d in price:
        last[m, c] = max(last.get((m, c), -1), place[d])
    markets = sorted({m for m, _ in last})

    def at(m, c, i):
        while (m, c, days[i]) not in price:
            i -= 1
        return price[m, c, days[i]]

    hold, r, side, first = {}, {}, {}, {}
    for m in markets:
        contracts = sorted(c for mm, c in last if mm == m)
        for i, d in enumerate(days):
            if m not in first and not any((m, c, d) in price for c in contracts):
                continue
            first.setdefault(m, i)
            best, most = None, -1
            for c in contracts:
                if last[m, c] < len(days) - 5 and last[m, c] - i < 5:
                    continue
                traded = sum(volume.get((m, c, x), 0) for x in days[max(0, i - 2) : i + 1])
                if traded > most:
                    best, most = c, traded
            hold[m, i] = max(best, hold.get((m, i - 1), 0))
            side[m, i] = (gaps[m] + 3 / Q.DOLLARS[m]) / at(m, hold[m, i], i)
            if i > first[m]:
                c = hold[m, i - 1]
                r[m, i] = at(m, c, i) / at(m, c, i - 1) - 1

    week = [pd.Timestamp(d).isocalendar()[:2] for d in days]
    weights, decided = {m: 0.0 for m in markets}, {}
    for i in range(252, len(days)):
        if i + 1 < len(days) and week[i] == week[i + 1]:
            continue
        w = {}
        for m in markets:
            if i - first[m] < 252:
                continue
            past = [r[m, j] for j in range(i - 251, i + 1)]
            signs = [np.sign(sum(math.log(1 + x) for x in past[-n:])) for n in (21, 63, 252)]
            w[m] = sum(signs) / 3 / (statistics.stdev(past[-63:]) * math.sqrt(252))
        whole = [sum(w[m] * r.get((m, j), 0) for m in w) for j in range(i - 251, i + 1)]
        scale = 0.10 / (statistics.stdev(whole) * math.sqrt(252))
        decided[i + 2] = {m: w.get(m, 0.0) * scale for m in markets}

    out = {}
    for i in range(min(decided), len(days)):
        before, weights = weights, decided.get(i, weights)
        earned = sum(weights[m] * r.get((m, i), 0) for m in markets)
        paid = 0.0
        for m in markets:
            if (m, i - 1) in side:
                paid += abs(weights[m] - before[m]) * side[m, i - 1]
                if hold[m, i - 1] != hold.get((m, i - 2), hold[m, i - 1]):
                    paid += 2 * abs(weights[m]) * side[m, i - 1]
        out[days[i]] = (earned, paid)
    return pd.DataFrame(out, index=["earned", "paid"]).T


def made_up(seed=1, n=330):
    """Three futures whose contracts take over from each other, with a missing day and a late start."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-04", periods=n).strftime("%Y-%m-%d")
    rows = []
    for m, level, risk, start in (
        ("CL", 50, 0.02, 0),
        ("ES", 2000, 0.01, 0),
        ("ZN", 130, 0.004, 40),
    ):
        walk = level * np.exp(np.cumsum(rng.normal(0.0005, risk, n)))
        for k in range(8):
            for i in range(max(start, 45 * k - 60), min(n, 45 * k + 30)):
                if i != 100 or m != "ES":
                    busy = max(1, 1000 - 30 * abs(i - 45 * k - 2)) + int(rng.integers(0, 60))
                    rows.append((m, 201601 + k, days[i], walk[i] * (1 + 0.01 * k), 0, busy))
    return pd.DataFrame(rows, columns=["market", "contract", "day", "price", "age", "volume"])


def test_a_second_version_with_plain_loops_gives_the_same():
    gaps = pd.Series({"CL": 0.02, "ES": 0.25, "ZN": 0.015625})
    for seed in (1, 2):
        daily = made_up(seed)
        change, cost = Q.series(daily, gaps)
        fast = Q.result(change, cost, T.positions(change, T.signals(change), np.inf))
        slow = slowly(daily, gaps)
        assert len(slow) > 60 and fast["earned"].index.tolist() == slow.index.tolist()
        for part in ("earned", "paid"):
            np.testing.assert_allclose(fast[part].sum(axis=1), slow[part], rtol=1e-9, atol=1e-15)
        assert (fast["weights"] != 0).any().all()


def test_a_swap_earns_nothing_by_itself_and_costs_two_sides():
    days = pd.bdate_range("2016-03-01", periods=4).strftime("%Y-%m-%d")
    near = pd.DataFrame(
        {"contract": 201603, "price": [100.0, 101, 102, 103], "volume": [9, 1, 0, 0]}
    )
    far = pd.DataFrame(
        {"contract": 201606, "price": [200.0, 202, 204, 206], "volume": [1, 99, 9, 9]}
    )
    daily = pd.concat([near.assign(day=days), far.assign(day=days)]).assign(market="CL", age=0)
    change, cost = Q.series(daily, pd.Series({"CL": 0.097}))  # 0.1 a side with the fee
    assert change["CL"].tolist()[1:] == pytest.approx([1 / 100, 2 / 202, 2 / 204])
    assert cost["side"]["CL"].tolist()[1:] == pytest.approx([0.1 / 100, 0.1 / 202, 0.1 / 204])
    assert cost["swap"]["CL"].tolist()[1:] == pytest.approx([0, 0.2 / 202, 0])
    weights = pd.DataFrame({"CL": [-2.0]}, index=days[:1])
    got = Q.result(change, cost, weights)
    assert got["earned"]["CL"].tolist() == pytest.approx([-4 / 202, -4 / 204])
    assert got["paid"]["CL"].tolist() == pytest.approx([2 * 0.3 / 202, 0])


def test_every_future_has_its_group_size_and_gap():
    gaps = pd.read_csv(F.GAPS, index_col="market")["gap"]
    assert set(Q.DOLLARS) == set(F.MARKETS) == set(gaps.index) and len(F.MARKETS) == 41
    assert (gaps > 0).all()
