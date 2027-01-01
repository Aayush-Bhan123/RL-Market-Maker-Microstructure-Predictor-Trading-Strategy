"""Tests for the three classics in futures, on made-up prices."""

import math
import statistics

import numpy as np
import pandas as pd
import pytest

from scripts.research import futures_classics as C
from scripts.research import futures_daily as F
from scripts.research import trend_futures as Q

MARKETS = ["CL", "GC", "ZC", "6E", "6J"]


def made_up(n=420, seed=3):
    """Five futures with a contract every 30 days. Each has its own slope from one to the next."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-04", periods=n).strftime("%Y-%m-%d")
    rows = []
    for j, m in enumerate(MARKETS):
        walk = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        for k in range(16):
            for i in range(max(0, 30 * k - 70), min(n, 30 * k + 20)):
                busy = max(1, 1000 - 30 * abs(i - 30 * k)) + int(rng.integers(0, 60))
                price = walk[i] * (1 + 0.002 * (j - 2) * k + 0.001 * rng.normal())
                rows.append((m, 201601 + k + 88 * (k > 11), days[i], price, 0, busy))
    return pd.DataFrame(rows, columns=["market", "contract", "day", "price", "age", "volume"])


def carry_by_hand(daily):
    """day, market -> the yearly gap to the next contract, averaged over 252 days."""
    days = sorted(set(daily.day))
    price = {(r.market, r.contract, r.day): r.price for r in daily.itertuples()}
    volume = {(r.market, r.contract, r.day): r.volume for r in daily.itertuples()}
    out = {}
    for m in MARKETS:
        seen = {}
        for mm, c, d in price:
            if mm == m:
                seen.setdefault(c, []).append(days.index(d))
        hold, gaps = 0, []
        for i in range(len(days)):
            traded = {}
            for c, when in seen.items():
                if max(when) >= len(days) - 5 or max(when) - i >= 5:
                    traded[c] = sum(volume.get((m, c, x), 0) for x in days[max(0, i - 2) : i + 1])
            hold = max(hold, max(sorted(traded), key=traded.get))
            later = {c: v for c, v in traded.items() if c > hold and v > 0}
            gap = None
            if later:
                far = max(sorted(later), key=later.get)
                near_price, far_price = (
                    price[m, c, days[max(j for j in seen[c] if j <= i)]] for c in (hold, far)
                )
                apart = (far // 100 - hold // 100) * 12 + far % 100 - hold % 100
                gap = math.log(near_price / far_price) * 12 / apart
            gaps.append(gap)
            past = [g for g in gaps[-252:] if g is not None]
            if len(past) >= 200:
                out[days[i], m] = sum(past) / len(past)
    return out


def positions_by_hand(change, gap):
    days, out = list(change.index), {}

    def scaled(w, d):
        past = [
            sum(w[m] * (0 if math.isnan(change[m].iloc[j]) else change[m].iloc[j]) for m in w)
            for j in range(d - 251, d + 1)
        ]
        size = 0.10 / (statistics.stdev(past) * math.sqrt(252))
        return {m: x * size for m, x in w.items()}

    for d in range(252, len(days) - 1):
        if days[d][:7] == days[d + 1][:7]:
            continue
        whole = {}
        for group in (["CL", "GC", "ZC"], ["6E", "6J"]):
            order = sorted(group, key=lambda m: gap[days[d], m])
            middle = (len(group) - 1) / 2
            part = scaled({m: k - middle for k, m in enumerate(order)}, d)
            whole.update({m: x / 2 for m, x in part.items()})
        out[days[d]] = scaled(whole, d)
    return out


def test_carry_by_hand():
    daily = made_up()
    fast, slow = C.carry(daily), carry_by_hand(daily)
    assert fast.notna().sum().sum() == len(slow) > 900
    for (day, m), x in slow.items():
        assert fast.loc[day, m] == pytest.approx(x, rel=1e-9)
    assert fast.iloc[-1].sort_values().index.tolist()[0] == "6J"  # dearer and dearer for later

    gaps = pd.Series(0.01, index=MARKETS)
    change, _ = Q.series(daily, gaps)
    got, want = C.carry_positions(change, fast), positions_by_hand(change, slow)
    assert got.index.tolist() == list(want) and len(want) >= 7
    for day, w in want.items():
        for m, x in w.items():
            assert got.loc[day, m] == pytest.approx(x, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("before, after", [(3, 0), (1, 3)])
def test_months_by_hand(before, after):
    days = pd.bdate_range("2016-01-11", "2016-06-20").strftime("%Y-%m-%d")
    rng = np.random.default_rng(0)
    change = pd.Series(rng.normal(0, 0.01, len(days)), days)
    change.iloc[0] = np.nan
    side = pd.Series(rng.uniform(0.0001, 0.0003, len(days)), days)
    swap = pd.Series(rng.uniform(0.0001, 0.0003, len(days)), days)
    got = C.months(change, side, swap, before, after)
    assert got.index.astype(str).tolist() == ["2016-02", "2016-03", "2016-04", "2016-05"]
    place = {
        m: [i for i, d in enumerate(days) if d[:7] == m] for m in sorted({d[:7] for d in days})
    }
    names = list(place)
    for m, row in zip(names[1:-1], got.itertuples()):
        here, following = place[m], place[names[names.index(m) + 1]]
        rest = here[after : len(here) - before]
        stay = here[len(here) - before :] + following[:after]
        earned = sum(change.iloc[i] for i in stay)
        paid = side.iloc[stay[0]] + side.iloc[stay[-1] + 1] + sum(swap.iloc[i] for i in stay[1:])
        other = sum(change.iloc[i] for i in rest) / len(rest)
        assert row.earned == pytest.approx(earned) and row.paid == pytest.approx(paid)
        assert row.better == pytest.approx((earned - paid) / len(stay) - other)


def test_three_tries_need_a_higher_bar():
    new = {"a": 1.0, "b": 1.0, "c": 1.0}
    yes, no, maybe = "CONFIRMED", "CONTRADICTED", "OPEN"
    assert C.verdicts({"a": 1.70, "b": 2.0, "c": 2.2}, new) == {"a": yes, "b": yes, "c": yes}
    assert C.verdicts({"a": 1.70, "b": 2.1, "c": -0.1}, new) == {"a": maybe, "b": maybe, "c": no}
    assert C.verdicts({"a": 3.0, "b": 0.5, "c": 0.0}, {**new, "a": -1.0})["a"] == maybe


def test_the_groups_are_those_of_the_registration():
    size = [sum(g in group for g in F.MARKETS.values()) for group in C.GROUPS]
    assert size == [19, 8]
