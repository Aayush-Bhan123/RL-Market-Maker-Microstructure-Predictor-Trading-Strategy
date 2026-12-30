"""Tests for the breakout with stop orders, on made-up tapes: fills by hand, no lookahead."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import futures_orb_stop_orders as S

HIGH, LOW = 20010.0, 19990.0  # so a long stops at 19930 and takes profit at 20130


def tape(moves=()):
    """A trade every half second at 20,000, buyers and sellers in turn.
    moves: (second, price) pairs; the price holds until the next one."""
    t = np.arange(0, S.END, 0.5)
    px = np.full(len(t), 20000.0)
    for at, price in moves:
        px[t >= at] = price
    return t, px, np.where(np.arange(len(t)) % 2 == 0, 1, -1)  # whole seconds are buyers


def trade(moves, delay=0.0, live=S.BOT_LIVE):
    return S.one_trade(*tape(moves), HIGH, LOW, delay, live)


def test_entry_pays_what_the_next_buyer_pays():
    moves = [(100, 20010.0), (101, 20011.0), (102, 20013.0)]
    r = trade(moves)
    assert (r["side"], r["entry_sec"], r["entry_ticks"]) == ("long", 100, 4)
    assert trade(moves, delay=1.1)["entry_ticks"] == 12  # there at 101.1, the next buyer is at 102


def test_stop_gets_what_the_next_seller_gets():
    r = trade([(100, 20010.0), (200, 19930.0), (200.5, 19929.0)])
    assert (r["exit_reason"], r["exit_sec"], r["exit_ticks"]) == ("stop", 200, 4)
    assert r["gross_points"] == 19929.0 - 20010.0


def test_target_needs_a_trade_past_its_price():
    r = trade([(100, 20010.0), (200, 20130.0), (300, 20130.25)])
    assert (r["exit_reason"], r["exit_sec"], r["exit_ticks"]) == ("target", 300, 0)
    assert r["gross_points"] == 120


def test_short_is_closed_at_1545():
    r = trade([(100, 19990.0), (300, 19950.0), (S.FLAT, 19951.0)])
    assert (r["side"], r["exit_reason"], r["exit_ticks"]) == ("short", "eod", 4)
    assert r["gross_points"] == 19990 - 19951


def test_bot_skips_the_day_if_the_break_comes_before_its_orders():
    moves = [(3, 20010.0), (4, 20000.0), (100, 20010.0)]
    assert trade(moves) == {"skipped": True}
    assert trade(moves, live=0.0)["entry_sec"] == 3
    assert trade([]) is None and trade([(S.FLAT, 20010.0)]) is None


@pytest.mark.parametrize("delay", S.DELAYS)
def test_nothing_after_the_exit_fills_matters(delay):
    moves = [(100, 20010.0), (200, 19920.0)]
    assert trade(moves, delay) == trade([*moves, (202, 25000.0)], delay)


def test_tapes_split_days_and_keep_one_contract():
    winter, summer = "2026-01-05", "2026-07-06"
    when = ["2026-01-05 14:44:59", "2026-01-05 14:45:00", "2026-01-05 20:45:59.5"]
    when += ["2026-01-05 20:46:00", "2026-07-06 13:45:01", "2026-07-06 13:45:02"]
    ts = pd.DatetimeIndex(when).as_unit("ns").asi8
    rec = np.zeros(
        len(ts) * 2,
        dtype=[("ts_event", "<u8"), ("instrument_id", "<u4"), ("price", "<i8"), ("side", "S1")],
    )
    rec["ts_event"] = np.repeat(ts, 2)
    rec["instrument_id"] = np.tile([7, 8], len(ts))
    rec["price"] = np.arange(len(rec)) * 10**9
    rec["side"] = np.tile([b"B", b"A"], len(ts))
    got = list(S.tapes([rec[:3], rec[3:9], rec[9:]], {winter: 7, summer: 8}))
    assert [g[0] for g in got] == [winter, summer]
    assert got[0][1].tolist() == [0, 21659.5] and got[1][1].tolist() == [1, 2]
    assert got[0][2].tolist() == [2, 4] and got[1][2].tolist() == [9, 11]
    assert got[0][3].tolist() == [1, 1] and got[1][3].tolist() == [-1, -1]


def test_prices_match_the_bot():
    pytest.importorskip("ib_insync")
    from scripts.run_orb_live_paper import OrbParams, compute_levels

    p = OrbParams()
    assert (p.stop_pct, p.target_r) == (S.R.STOP_PCT, S.R.TARGET_R)
    for high in np.arange(20000, 20100, 0.75):
        bot = compute_levels(high, high - 50, p.stop_pct, p.target_r, S.TICK)
        assert bot["long_stop"] == S.to_tick(high * (1 - 0.004))
        assert bot["short_target"] == S.to_tick((high - 50) * (1 - 0.006))
