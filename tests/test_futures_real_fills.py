"""Tests for the breakout with real quotes, and for the script that prepares the Databento files."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import futures_from_databento as F
from scripts.research import futures_orb_real_fills as R

HIGH, LOW = 20010.0, 19990.0


def quotes(moves=(), day="2026-01-05"):
    """A day at 20,000 with the bid one tick below the last trade and the ask one above.
    moves: (second, price) pairs; the price holds until the next one."""
    last = np.full(23_400, 20000.0)
    for sec, px in moves:
        last[sec - 1 :] = px
    q = pd.DataFrame({"session_day": day, "sec": np.arange(1, 23_401), "last": last})
    return q.assign(bid=last - 0.25, ask=last + 0.25, traded=True)


def trade(moves, delay=0, **changes):
    q = quotes(moves).assign(**changes)
    return R.one_trade(R.grid(q), HIGH, LOW, delay)


def test_long_target_is_paid_at_its_limit_price():
    # Target 20010 * 1.006 = 20130.06, so the limit order goes one tick up, at 20130.25.
    t = trade([(1000, 20010.5), (2000, 20130.25), (3000, 20130.75)])
    assert (t["side"], t["exit_reason"]) == ("long", "target")
    assert (t["entry_sec"], t["exit_sec"]) == (1000, 3000)  # touching the price is not enough
    assert t["entry_ticks"] == pytest.approx(3)  # 20010.75 against 20010
    assert t["exit_ticks"] == pytest.approx(-0.76)
    assert t["gross_points"] == pytest.approx(20130.25 - 20010.75)


def test_long_stop_sells_at_the_bid():
    # Stop 20010 * 0.996 = 19929.96
    t = trade([(1000, 20010.0), (2000, 19929.0)])
    assert t["exit_reason"] == "stop" and t["exit_sec"] == 2000
    assert t["exit_ticks"] == pytest.approx((19929.96 - 19928.75) / 0.25)
    assert t["gross_points"] == pytest.approx(19928.75 - 20010.25)


def test_short_buys_back_at_the_ask_at_the_end_of_the_day():
    t = trade([(1000, 19990.0), (20000, 19950.0)])
    assert (t["side"], t["exit_reason"], t["exit_sec"]) == ("short", "eod", R.FLAT)
    assert t["entry_ticks"] == pytest.approx(1) and t["exit_ticks"] == pytest.approx(1)
    assert t["gross_points"] == pytest.approx(19989.75 - 19950.25)


def test_one_second_late_pays_the_next_quote():
    t = trade([(1000, 20010.0), (1001, 20014.0), (2000, 19929.0), (2001, 19920.0)], delay=1)
    assert t["entry_sec"] == 1000 and t["entry_ticks"] == pytest.approx(17)
    assert t["gross_points"] == pytest.approx(19919.75 - 20014.25)


def test_breaks_before_0945_or_without_a_trade_do_not_count():
    assert trade([(900, 20010.0), (901, 20000.0)]) is None
    q = quotes([(1000, 20010.0), (1001, 20000.0)])
    q.loc[q["sec"] == 1000, "traded"] = False
    assert R.one_trade(R.grid(q), HIGH, LOW, 0) is None
    assert trade([(R.ENTRY_END + 1, 20010.0)]) is None


@pytest.mark.parametrize("delay", [0, 1])
def test_nothing_after_the_exit_matters(delay):
    moves = [(1000, 20010.0), (2000, 19929.0)]
    a, b = trade(moves, delay), trade([*moves, (2002, 21000.0)], delay)
    assert a == b


def bars(days):
    m = np.arange(930, 1320)
    one = pd.DataFrame({"sess_min": m, "open": 20000.0, "high": 20000.0, "low": 20000.0})
    one["close"] = 20000.0
    one.loc[one["sess_min"] == 935, ["high", "low"]] = [HIGH, LOW]
    one.loc[one["sess_min"] >= 946, ["open", "high", "low", "close"]] = 20010.0
    return pd.concat([one.assign(session_day=d) for d in days], ignore_index=True)


def test_run_leaves_out_short_days_and_the_sealed_ones():
    days = ["2025-12-26", "2026-01-05", "2026-01-06", "2026-01-07", "2026-07-27"]
    b = bars(days)
    b = b[~((b["session_day"] == "2026-01-06") & (b["sess_min"] > 1140))]
    d, covered = R.run(b, pd.concat([quotes([(1000, 20010.0)], day) for day in days]))
    assert list(d.index) == ["2026-01-05", "2026-01-07"] and covered == 1
    assert (d["july_side"] == "long").all() and (d["same_second.side"] == "long").all()
    assert (d["july_points"] == 0).all()  # in and out at 20010, no cost yet
    c = R.cost(d, "same_second")
    assert c["trades"] == 2 and c["a_side"] == pytest.approx(1)
    assert c["net_usd"] == pytest.approx(R.dollars(d["july_points"], 1)) == 2 * (-1 - 1.24)


def test_verdict_marks():
    assert [R.verdict(x) for x in (4.0, 4.01, 7.99, 8.0)] == ["HOLDS", "THIN", "THIN", "DEAD"]


def test_quotes_keep_regular_hours_of_the_days_contract():
    when = ["2026-01-05 14:30:00", "2026-01-05 14:30:01", "2026-01-05 14:30:02"]  # 09:30 in winter
    when += ["2026-07-06 13:30:01", "2026-07-06 20:00:00", "2026-07-06 20:00:01"]  # and in summer
    when += ["2026-07-27 14:00:00"]
    ts = pd.DatetimeIndex(when).as_unit("ns").asi8
    names = "instrument_id ts_event price ts_recv bid_px_00 ask_px_00 bid_sz_00 ask_sz_00".split()
    rec = np.zeros(len(ts) * 2, dtype=[(n, "<i8") for n in names])
    rec["ts_recv"] = np.repeat(ts, 2)
    rec["instrument_id"] = np.tile([7, 8], len(ts))
    rec["ts_event"] = rec["ts_recv"] - 400_000_000
    rec["ts_event"][4:6] -= 10**9  # the last trade was in the second before
    rec["price"], rec["bid_px_00"], rec["ask_px_00"] = 5 * 10**9, F.UNDEFINED, 6 * 10**9
    out = F.tidy_quotes(rec, {"2026-01-05": 7, "2026-07-06": 8, "2026-07-27": 8})
    assert out["session_day"].tolist() == ["2026-01-05"] * 2 + ["2026-07-06"] * 2
    assert out["sec"].tolist() == [1, 2, 1, 23_400]
    assert out["traded"].tolist() == [True, False, True, True]
    assert out["bid"].isna().all() and (out["ask"] == 6).all() and (out["last"] == 5).all()


def test_bars_roll_on_the_day_after_the_volume_moved():
    volume = {  # 2026-03-20 is the March contract's last day
        "2026-03-16": {"MNQH6": 90, "MNQM6": 10},
        "2026-03-17": {"MNQH6": 40, "MNQM6": 60},
        "2026-03-18": {"MNQH6": 70, "MNQM6": 30},
        "2026-03-19": {"MNQH6": 10, "MNQM6": 90},
        "2026-07-27": {"MNQU6": 50},
    }
    rows = []
    for day, by in volume.items():
        for hour in ("18:00", "10:31"):  # the evening before, and the morning
            at = pd.Timestamp(f"{day} {hour}", tz="America/New_York")
            at -= pd.Timedelta(days=1 if hour == "18:00" else 0)
            for name, v in by.items():
                px = 1.0 if name == "MNQH6" else 2.0
                rows.append({"at": at, "symbol": name, "volume": v, "open": px, "high": px})
                rows.append({**rows[-1], "symbol": "MNQH6-MNQM6"})  # a spread, not a contract
    raw = pd.DataFrame(rows).assign(low=0.0, close=0.0).set_index("at").tz_convert("UTC")
    out, held = F.build_bars(raw)
    assert held["symbol"].tolist() == ["MNQH6", "MNQH6", "MNQM6", "MNQM6"]  # never rolls back
    assert held["session_day"].tolist() == list(volume)[:4]  # the sealed day is left out
    assert out["sess_min"].tolist() == [0, 991] * 4
    assert out["open"].tolist() == [1.0] * 4 + [2.0] * 4


def test_contract_letters_and_years():
    day = pd.Timestamp("2026-03-16")
    assert [F.expiry(s, day) for s in ("MNQH6", "MNQZ6", "MNQH7")] == [202603, 202612, 202703]
    assert F.expiry("MNQH0", pd.Timestamp("2019-12-20")) == 202003
