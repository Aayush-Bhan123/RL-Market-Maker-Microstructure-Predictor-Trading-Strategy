"""Tests for the last-half-hour study: no lookahead, dollars by hand, roll days left out."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import last_half_hour as S


def bars(n=90, seed=0):
    rng = np.random.default_rng(seed)
    rows, px = [], 15000.0
    for d in pd.bdate_range("2022-01-03", periods=n):
        m = np.r_[0, np.arange(930, 1320), 1379]
        c = px + np.cumsum(rng.normal(0, 4, len(m)))
        rows.append(
            pd.DataFrame(
                {
                    "session_day": d.strftime("%Y-%m-%d"),
                    "sess_min": m,
                    "open": np.r_[px, c[:-1]],
                    "close": c,
                }
            )
        )
        px = c[-1]
    return pd.concat(rows, ignore_index=True)


def test_signal_and_filters_ignore_everything_after_1530():
    df = bars()
    a = S.build(df)
    day = a.index[-5]
    later = (df["session_day"] > day) | ((df["session_day"] == day) & (df["sess_min"] >= S.DECIDE))
    df.loc[later, ["open", "close"]] *= 1.03
    b = S.build(df)
    cols = ["move", "vol", "side", "all", "big_move", "high_vol"]
    pd.testing.assert_frame_equal(a.loc[:day, cols], b.loc[:day, cols])


def test_dollars_by_hand():
    df = bars()
    d = S.build(df)
    day = d.index[3]
    one = df[df["session_day"] == day].set_index("sess_min")
    prev = df[df["session_day"] < day]["session_day"].max()
    before = df[(df["session_day"] == prev) & (df["sess_min"] == 1319)]["close"].item()
    side = np.sign(one.loc[1289, "close"] - before)
    want = side * (one.loc[1319, "close"] - one.loc[1290, "open"]) * 2 - 4
    assert d.loc[day, "net"] == pytest.approx(want)


def test_roll_jump_day_and_short_days_are_left_out():
    df = bars(160)
    roll, short = "2022-06-15", "2022-07-20"
    df.loc[df["session_day"] >= roll, ["open", "close"]] += 200.0
    df = df[~((df["session_day"] == short) & (df["sess_min"] > 1140))]
    d = S.build(df)
    assert roll not in d.index and short not in d.index and "2022-06-16" in d.index
