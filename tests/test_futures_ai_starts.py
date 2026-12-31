"""The test of many starting days: the price level changes no input, and each begun run has one vote."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import futures_ai_starts as S
from src.research.drl_mnq import data as D


def test_a_run_begins_every_120_days_while_120_are_left():
    assert S.starts(250 + 119) == []
    assert S.starts(250 + 120) == [250]
    assert S.starts(250 + 359) == [250, 370]
    assert S.starts(250 + 360) == [250, 370, 490]


def test_the_price_level_of_a_day_changes_no_input():
    rng = np.random.default_rng(0)
    days, minutes = pd.bdate_range("2026-01-05", periods=30), np.arange(D.OPEN_SM, D.FLAT_SM + 1)
    close = 2000 * np.exp(np.cumsum(rng.normal(0, 3e-4, (30, D.T)).ravel())).reshape(30, D.T)
    raw = pd.DataFrame({"close": close.ravel(), "volume": 1.0, "source": "x"})
    raw["session_day"] = np.repeat(days.strftime("%Y-%m-%d"), D.T)
    raw["sess_min"] = np.tile(minutes, 30)
    raw["open"] = raw["close"].shift(fill_value=2000.0)
    raw["high"] = raw[["open", "close"]].max(axis=1) + 0.5
    raw["low"] = raw[["open", "close"]].min(axis=1) - 0.5
    level = D.level_days(raw.sample(frac=1, random_state=0), 14_800.0)  # in any order
    a, b = D.from_bars(raw), D.from_bars(level)
    np.testing.assert_allclose(a.X, b.X, atol=2e-5)
    np.testing.assert_allclose(b.open_px, 14_800.0)
    assert (a.days == b.days).all()


def test_only_runs_that_have_begun_vote(tmp_path, monkeypatch, capsys):
    days = ["2010-12-31", "2011-07-01", "2017-04-03", "2020-07-01", "2025-01-02", "2026-07-24"]
    price = np.full((6, D.T), S.LEVEL)
    price[:, 100:] += np.array([0, 100, 200, 100, 200, 100])[:, None]
    dd = D.DayData(np.array(days), price, price[:, 0], None, None, None, [], None)
    monkeypatch.setattr(S, "load_arrays", lambda folder: dd)
    monkeypatch.setattr(S, "starts", lambda n: [1, 3])
    for name, value in (("CACHE", tmp_path), ("OUT", tmp_path), ("SEEDS", 1)):
        monkeypatch.setattr(S, name, value)

    def score(first_side, second_side):
        for j, (first, side) in enumerate(((1, first_side), (3, second_side))):
            delta = np.zeros((6 - first, D.T), dtype=np.float32)
            delta[:, 50:300] = side  # in at 10:20, out at 14:30
            np.savez(tmp_path / f"start{j}_seed0.npz", delta=delta)
        assert S.score() == 0
        out = capsys.readouterr().out.splitlines()
        s = pd.read_csv(tmp_path / "summary.csv", index_col="period")
        return s["after costs"], [ln[:4] for ln in out if ln[:4] in ("PASS", "FAIL")], out[-1]

    point, cost = 1e4 / S.LEVEL, 2 * 0.56 * 1e4 / S.LEVEL
    net, marks, verdict = score(0.8, 0.8)
    assert net["older: Jul 2011 to Mar 2017"] == pytest.approx(100 * point - cost, abs=0.006)
    assert net["new: Apr 2017 to Jun 2020"] == pytest.approx(200 * point - cost, abs=0.006)
    assert marks == ["PASS", "PASS"] and verdict == "VERDICT: PAPER TRADE IT"

    net, marks, verdict = score(0.8, -0.8)  # the second run takes the other side when it begins
    assert net["new: Apr 2017 to Jun 2020"] == pytest.approx(200 * point - cost, abs=0.006)
    assert net["chosen on: Jul 2020 to 2024"] == pytest.approx(-cost, abs=0.006)
    assert marks == ["PASS", "FAIL"] and verdict == "VERDICT: DO NOT"
    assert score(-0.8, 0.8)[1][0] == "FAIL"
