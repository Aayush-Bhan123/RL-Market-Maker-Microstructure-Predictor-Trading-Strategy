"""Tests for the daily futures prices, on made-up trades."""

import numpy as np
import pandas as pd

from scripts.research import futures_daily as F

CLOCK = F.Clock()


def span(number, start, end):
    return {"symbol": str(number), "start_date": start, "end_date": end}


NAMES = F.contracts(
    {
        "CLF6": [span(7, "2010-06-06", "2015-12-22")],
        "CLF6-CLG6": [span(8, "2010-06-06", "2015-12-22")],
        "ESTH6": [span(9, "2016-01-01", "2016-03-18")],
        "ESH6": [span(1, "2014-12-19", "2016-03-19")],
        "ESM6": [span(2, "2015-03-20", "2016-06-18")],
        "ESZ26": [span(7, "2016-01-04", "2026-12-19")],  # number 7 again
    }
)


def bars(*rows):
    """(number, New York time, price, contracts) in order of time."""
    kind = [("instrument_id", "u4"), ("ts_event", "u8"), ("close", "i8"), ("volume", "u8")]
    out = np.zeros(len(rows), kind)
    for i, (number, when, price, volume) in enumerate(rows):
        ns = pd.Timestamp(when, tz="America/New_York").value
        out[i] = (number, ns, round(price * 1e9), volume)
    return out


def test_names_and_reused_numbers():
    got = list(NAMES[["number", "market", "contract"]].itertuples(index=False, name=None))
    assert got == [(1, "ES", 201603), (2, "ES", 201606), (7, "CL", 201601), (7, "ES", 202612)]
    days = np.array([F.day_number(d) for d in ("2015-12-21", "2015-12-22", "2016-01-04")])
    assert F.find_contract(np.array([7, 7, 7]), days, NAMES).tolist() == [2, -1, 3]
    assert F.find_contract(np.array([0, 99]), days[:2], NAMES).tolist() == [-1, -1]


def test_a_day_ends_at_two_in_new_york_in_winter_and_summer():
    when = ["2016-01-05 13:59", "2016-01-05 14:00", "2016-07-05 13:59", "2016-07-05 14:00"]
    ns = np.array([pd.Timestamp(t, tz="America/New_York").value for t in when])
    day, left = CLOCK(ns)
    days = ["2016-01-05", "2016-01-06", "2016-07-05", "2016-07-06"]
    assert F.day_names(day).tolist() == days
    assert left.tolist() == [1, 1440, 1, 1440]
    day, left = F.Clock(16)(ns)
    assert F.day_names(day).tolist() == [days[0]] * 2 + [days[2]] * 2
    assert left.tolist() == [121, 120, 121, 120]


def test_last_trade_of_the_day_with_a_holiday_and_two_files(monkeypatch):
    first = bars(
        (1, "2016-01-14 13:58", 1900, 5),
        (2, "2016-01-14 13:58", 1890, 1),
        (1, "2016-01-14 13:59", 1901, 7),
        (1, "2016-01-14 14:00", 1902, 2),
        (1, "2016-01-15 13:30", 1903, 1),
        (8, "2016-01-15 13:30", 1, 1),
    )
    # Monday the 18th is a holiday
    second = bars((1, "2016-01-18 12:59", 1850, 4), (1, "2016-01-19 13:59", 1860, 6))
    parts = [F.reduce_bars(x, NAMES, CLOCK) for x in (first, second)]
    got = F.tidy(parts)
    assert got.values.tolist() == [
        ["ES", 201603, "2016-01-14", 1901.0, 0, 12],
        ["ES", 201606, "2016-01-14", 1890.0, 1, 1],
        ["ES", 201603, "2016-01-15", 1903.0, 29, 3],
        ["ES", 201603, "2016-01-19", 1860.0, 0, 10],
    ]
    monkeypatch.setattr(F, "LAST_DAY", "2016-01-15")
    assert F.tidy(parts).day.max() == "2016-01-15"
    monkeypatch.setitem(F.FIRST_DAY, "ES", "2016-01-15")
    assert F.tidy(parts).day.unique().tolist() == ["2016-01-15"]


def volumes(**contracts):
    d = pd.DataFrame(contracts, index=pd.bdate_range("2016-03-01", periods=12).strftime("%Y-%m-%d"))
    d = d.rename_axis("day").reset_index()
    d = d.melt("day", var_name="contract", value_name="volume").dropna()
    return d.assign(market="ES", contract=d.contract.str[1:].astype(int))


def test_the_contract_held_follows_the_volume_and_never_goes_back():
    d = volumes(m201603=[9, 9, 9, 1, 0, 9] + [99] * 6, m201606=[1, 1, 8, 9, 9, 9] + [1] * 6)
    # sums of three days: 27 to 10, 19 to 18, 10 to 26, then the later one stays
    assert F.held_contracts(d)["ES"].tolist() == [201603] * 4 + [201606] * 8


def test_a_contract_is_left_five_days_before_it_ends():
    d = volumes(m201603=[9] * 6 + [None] * 6, m201606=[1] * 12)
    assert F.held_contracts(d)["ES"].tolist() == [201603] + [201606] * 11


def test_gap_between_bid_and_ask_at_two():
    kind = [("instrument_id", "u4"), ("ts_recv", "u8"), ("bid_px_00", "i8"), ("ask_px_00", "i8")]
    rows = [
        (1, "2016-01-14 13:44", 100.0, 109.0),  # too early
        (1, "2016-01-14 13:50", 100.0, 105.0),
        (1, "2016-01-14 14:00", 100.0, 100.5),
        (1, "2016-01-14 14:01", 100.0, 107.0),
        (2, "2016-01-14 13:59", 100.0, None),  # nobody is selling
    ]
    q = np.zeros(len(rows), kind)
    for i, (number, when, bid, ask) in enumerate(rows):
        ns = pd.Timestamp(when, tz="America/New_York").value
        q[i] = (number, ns, bid * 1e9, 2**63 - 1 if ask is None else ask * 1e9)
    assert F.day_gaps(q, NAMES, CLOCK).values.tolist() == [["ES", 201603, "2016-01-14", 0.5]]
