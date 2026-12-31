"""Tests for the trend-following study, on made-up prices."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import trend as T


def table(n=400, **columns):
    days = pd.bdate_range("2016-01-04", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame(columns, index=days)


def test_signal_is_the_average_of_three_signs():
    x = np.full(400, 0.001)
    x[-30:] = -0.004  # down over 21 and 63 days, still up over 252
    s = T.signals(table(A=x))
    assert s["A"].iloc[:251].isna().all()
    assert s["A"].iloc[300] == 1
    assert s["A"].iloc[-1] == pytest.approx(-1 / 3)


def test_positions_are_weekly_and_scaled():
    rng = np.random.default_rng(0)
    x = table(A=rng.normal(0, 0.01, 400), B=rng.normal(0, 0.02, 400))
    ones = x * 0 + 1.0
    held = T.positions(x, ones, 10.0)
    assert set(pd.to_datetime(held.index).weekday) == {4} and held.index[0] == x.index[254]
    last = held.iloc[-1]
    d = x.index.get_loc(held.index[-1])
    assert (x.iloc[d - 251 : d + 1] @ last).std() * np.sqrt(252) == pytest.approx(0.10)
    assert last["A"] > last["B"] > 0
    assert T.positions(x, ones, 0.5).abs().sum(axis=1).max() == pytest.approx(0.5)


def test_a_position_earns_from_the_second_day_after_the_decision():
    x = table(10, A=np.arange(10) / 1000)
    cash = pd.Series(0.0002, index=x.index)
    held = pd.DataFrame({"A": [-1.0]}, index=[x.index[4]])
    got = T.result(x, cash, held)
    assert got.index.tolist() == x.index[6:].tolist()
    fee = 0.0002 + T.SHORT_FEE / 252
    assert got.iloc[0] == pytest.approx(-0.006 - T.COST - fee)
    assert got.iloc[1] == pytest.approx(-0.007 - fee)


def test_sealed_days_are_not_read(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "END", "2016-01-06")
    d = table(6, close=np.arange(1.0, 7.0))
    d.rename_axis("time").to_csv(tmp_path / "A.csv.gz")
    r = T.daily_returns(["A"], tmp_path)
    assert r["A"].tolist() == [1.0, 0.5]


def test_score_and_marks():
    s = T.score(table(10, x=[0.1, -0.5, 0.1, 0.1, 0.1, 0, 0, 0, 0, 0.1])["x"])
    assert s["worst_fall_pct"] == pytest.approx(-50)
    assert [T.verdict(t) for t in (1.65, 1.6, 0.0)] == ["CONFIRMED", "OPEN", "CONTRADICTED"]
