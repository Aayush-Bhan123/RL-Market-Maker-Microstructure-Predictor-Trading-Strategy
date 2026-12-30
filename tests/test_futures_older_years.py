"""Tests for the older-years study: basis points by hand, and prices times a constant change nothing."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import futures_older_years as O
from src.research.drl_mnq import data as D


def day(name, after):
    """Flat at 2000 with a range of 1998-2002; from 09:50 on the price is `after`."""
    m = np.arange(930, 1320)
    b = pd.DataFrame({"session_day": name, "sess_min": m, "close": 2000.0})
    b["high"], b["low"] = 2000.0, 2000.0
    b.loc[b["sess_min"] == 935, ["high", "low"]] = [2002.0, 1998.0]
    b.loc[b["sess_min"] >= 950, ["high", "low", "close"]] = after
    return b


def test_basis_points_by_hand():
    up, flat, down = (
        day("2015-01-05", 2003.0),
        day("2015-01-06", 2000.0),
        day("2015-01-07", 1997.0),
    )
    short_day = day("2015-01-08", 2003.0).query("sess_min < 1140")
    d = O.breakout_days(pd.concat([up, flat, down, short_day]), "NQ")
    assert list(d.index) == ["2015-01-05", "2015-01-06", "2015-01-07"]
    assert d["gross"].iloc[0] == pytest.approx(1 / 2002 * 1e4)  # in at 2002, out at 2003
    assert np.isnan(d["gross"].iloc[1])
    assert d["gross"].iloc[2] == pytest.approx(1 / 1998 * 1e4)  # sold at 1998, back at 1997
    then = 2 * (0.25 + 2.25 / 20) / 2002 * 1e4
    assert d["then"].iloc[0] == pytest.approx(d["gross"].iloc[0] - then)
    assert d["today"].iloc[0] == pytest.approx(d["gross"].iloc[0] - O.TODAY_BPS)


def test_todays_cost_is_the_measured_one():
    dollars = 2 * (3.87 * 0.5 + 0.62)
    assert O.TODAY_BPS == pytest.approx(dollars / (27_044 * 2) * 1e4)


def test_the_policy_sees_the_same_inputs_at_any_price_level():
    rng = np.random.default_rng(0)
    price = 2000 * np.exp(np.cumsum(rng.normal(0, 2e-4, (30, D.T)), axis=1))
    a = D.build_features(price, price[:, 0], price * 1.0001, price * 0.9999)
    k = 4.2
    b = D.build_features(price * k, price[:, 0] * k, price * k * 1.0001, price * k * 0.9999)
    np.testing.assert_allclose(a[2], b[2], atol=1e-5)


def test_verdict_marks():
    assert [O.verdict(t) for t in (1.65, 1.64, 0.01, 0.0)] == [
        "CONFIRMED",
        "OPEN",
        "OPEN",
        "CONTRADICTED",
    ]


def test_new_years_end_before_julys_data_begins():
    assert O.NEW_UNTIL < "2017-04-03"
