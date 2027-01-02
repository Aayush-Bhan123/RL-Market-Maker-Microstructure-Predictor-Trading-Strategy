"""Tests for the rule within the day on funds, on made-up prices."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import futures_flows as W
from scripts.research import intraday_funds as I


def made_up(n=40, half=(20,), seed=2):
    """Minutes like Alpaca's: trends within the days, one day with an early close, a few holes"""
    rng = np.random.default_rng(seed)
    rows, price = [], 400.0
    for d, day in enumerate(pd.bdate_range("2020-02-03", periods=n).strftime("%Y-%m-%d")):
        drift = rng.normal(0, 0.00005)
        for m in range(210 if d in half else 390):
            start = price
            price *= 1 + drift + rng.normal(0, 0.0003)
            if rng.random() < 0.01 and m not in (0, 389):
                continue
            clock = f"{day} {(570 + m) // 60:02d}:{(570 + m) % 60:02d}"
            high, low = max(start, price) * 1.0001, min(start, price) * 0.9999
            rows.append((clock, start, high, low, price, int(rng.integers(100, 9000))))
    return pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])


def test_the_days_go_to_the_rule_as_they_are():
    bars = made_up()
    r = I.result(bars)
    days = sorted(bars.time.str[:10].unique())
    full = [d for k, d in enumerate(days) if k != 20]
    # 14 changes from day to day are needed first, and then 14 sessions
    assert r.index.tolist() == full[15 + 14 :]

    last = {d: g.close.iloc[-1] for d, g in bars.groupby(bars.time.str[:10])}
    closes = pd.Series([last[d] for d in days], days)
    changes = closes / closes.shift(1) - 1
    x = W.no_trade_no_change(I.by_day(bars)[1][[days.index(d) for d in full]])
    before = np.array([closes.iloc[max(0, days.index(d) - 1)] for d in full])
    usual = [changes.iloc[max(0, days.index(d) - 14) : days.index(d)].std() for d in full]
    want = W.intraday(x, before, np.array(usual), 0.01, 1.0)
    assert r[["earned", "paid", "sides"]].to_numpy() == pytest.approx(want[29:])
    assert (r.sides > 0).any()
    for d in r.index:
        day = bars[bars.time.between(f"{d} 10:00", f"{d} 16:00")]
        if day.time.iloc[0].endswith("10:00"):
            assert r.fund[d] == pytest.approx(day.close.iloc[-1] / day.open.iloc[0] - 1)


def test_nothing_after_the_sealed_day():
    bars = made_up(n=45)
    days = sorted(bars.time.str[:10].unique())
    with pytest.MonkeyPatch.context() as m:
        m.setattr(I.T, "END", days[-4])
        assert I.result(bars).index[-1] == days[-4]


def test_the_row_of_the_record():
    days = pd.bdate_range("2024-04-22", periods=40).strftime("%Y-%m-%d")
    r = pd.DataFrame({"earned": 0.002, "paid": 0.0005, "sides": 2.0, "fund": 0.001}, days)
    r.loc[days[::2], ["earned", "paid", "sides"]] = 0.0
    r.loc[days[1], "earned"] = -0.01
    x = I.row("SPY", r)
    assert (x["days"], x["traded"], x["won"]) == (40, 20, 95.0)
    assert x["day"] == pytest.approx((19 * 15 - 105) / 20) and x["holding"] == pytest.approx(10)
    assert x["worst_day"] == pytest.approx(-1.05) and x["passed"] == int(x["t"] >= 1.65)
    assert x["since_may_2024"] > x["a_year"] > 0  # the bad day was in April


def test_live_decides_on_one_exchange_and_trades_on_all():
    bars = made_up()
    r = I.live(bars, bars)
    assert (r["same"] == 1).all() and r["all"].tolist() == r["iex"].tolist()
    wrong = bars.copy()
    late = wrong.time.str[11:] >= "12:00"
    wrong.loc[late, ["open", "high", "low", "close"]] *= 1.05  # IEX sees a jump that was not there
    r = I.live(bars, wrong)
    assert 0.2 < r["same"].mean() < 0.9 and r["all"].tolist() != r["iex"].tolist()

    # out at 15:55: what is held at 15:30 is sold at the first price of 15:55
    days, x, before, usual_day = I.full_days(bars)
    hold = W.places(x, before)
    k = next(k for k in range(14, len(days)) if hold[k].any())
    at = [*x[k, W.MARKS, 0], x[k, 385, 0]]
    made, sides, place = 0.0, 0, 0
    for i, h in enumerate(hold[k]):
        made += h * (at[i + 1] - at[i])
        sides, place = sides + abs(h - place), h
    want = min(1, 0.02 / usual_day[k]) * (made - (sides + abs(place)) * 0.01) / x[k, 0, 0]
    assert I.live(bars, bars)["all"][days[k]] == pytest.approx(want)


@pytest.mark.parametrize(
    "same, seen, every, joins",
    [
        (0.98, 0.0003, 0.0004, True),
        (0.94, 0.0003, 0.0004, False),  # it decides too differently
        (0.98, -0.0001, -0.0001, False),  # it loses
        (0.98, 0.0001, 0.0004, False),  # most of the gain is gone
    ],
)
def test_the_mark_for_the_second_fund(same, seen, every, joins):
    day = ["2027-01-04", "2027-01-05"]
    r = {k: pd.Series(v, day) for k, v in (("same", same), ("iex", seen), ("all", every))}
    assert I.joins(r) is joins


def test_half_the_money_in_each():
    a = pd.DataFrame({"earned": [0.02, 0.0], "sides": [2.0, 0.0]}, index=["a", "b"])
    b = pd.DataFrame(
        {"earned": [-0.01, 0.04, 0.5], "sides": [0.0, 2.0, 2.0]}, index=["a", "b", "c"]
    )
    both = I.halves(a, b)
    assert list(both.index) == ["a", "b"]  # the days that both have
    assert list(both.earned) == pytest.approx([0.005, 0.02]) and all(both.sides > 0)
