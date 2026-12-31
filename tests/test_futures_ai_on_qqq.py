"""The QQQ check of the futures AI: which bars it reads, its arithmetic by hand, and its four marks."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import alpaca_history as A
from scripts.research import futures_ai_on_qqq as Q
from src.research.drl_mnq import data as D


def test_it_reads_index_points_from_0930_to_1545_and_no_sealed_day(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "OUT", tmp_path)
    times = ["2026-07-24 09:29", "2026-07-24 09:30", "2026-07-24 15:45", "2026-07-24 15:46"]
    d = pd.DataFrame({"time": [*times, "2026-07-27 09:30"], "volume": 7})
    for i, c in enumerate(("open", "high", "low", "close")):
        d[c] = 100.0 + i
    for feed, folder in (("sip", "1Min"), ("iex", "1Min_iex")):
        (tmp_path / folder).mkdir()
        d.to_csv(tmp_path / folder / "QQQ.csv.gz", index=False)
        got = Q.read_bars(feed)
        assert got["session_day"].to_list() == ["2026-07-24"] * 2
        assert got["sess_min"].to_list() == [D.OPEN_SM, D.FLAT_SM]
        assert got["close"].to_list() == [103.0 * 41] * 2 and set(got["volume"]) == {7}


def test_a_day_by_hand():
    price = np.full((1, D.T), 200.0)
    price[0, 5:] = 201.0  # up a dollar in the sixth minute
    pos = np.zeros((1, D.T))
    pos[0, 4:10] = 1.0  # bought at 200.00, before the jump
    pos[0, 10:20] = -1.0  # turned round at 201.00: two shares
    before, after, traded = Q.day_results(pos, price, np.array([200.0]))
    assert traded[0] == 4 and before[0] == pytest.approx(1 / 200 * 1e4)
    assert after[0] == pytest.approx((1 - 0.04) / 200 * 1e4)
    before, after, traded = Q.day_results(pos, price, np.array([200.0]), late=1)
    assert traded[0] == 4 and before[0] == 0  # a minute late: bought at 201.00


def test_the_names_of_the_inputs_are_the_ones_the_ai_builds(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "CACHE", tmp_path)
    price = 4100 + np.cumsum(np.random.default_rng(0).normal(size=(25, D.T)), axis=1)
    ret, sigma, X, names, _ = D.build_features(price, price[:, 0])
    (tmp_path / "sip").mkdir()
    kept = dict(days=np.arange(25).astype(str), price=price, open_px=price[:, 0], ret_bps=ret)
    for name, a in {**kept, "sigma": sigma, "X": X}.items():
        np.save(tmp_path / "sip" / f"{name}.npy", a)
    assert Q.load("sip").feature_names == names


def test_the_four_marks(tmp_path, monkeypatch, capsys):
    """Two runs on six days, in all three periods. Live prices exist from the third day on."""
    monkeypatch.setattr(Q, "OUT", tmp_path)
    monkeypatch.setattr(Q, "CACHE", tmp_path)
    monkeypatch.setattr(Q, "RUNS", 2)
    monkeypatch.setattr(Q, "SEEDS", 1)
    days = ["2017-04-03", "2020-06-30", "2020-07-01", "2024-12-31", "2025-01-02", "2026-07-24"]
    price = np.full((6, D.T), 200.0 * Q.INDEX)
    price[:, 100:] += np.array([1, 2, 1, 2, 1, 2])[:, None] * Q.INDEX  # up a dollar or two at 11:10
    dd = D.DayData(np.array(days), price, price[:, 0], None, None, None, [], None)
    monkeypatch.setattr(Q, "load", lambda feed: dd)
    delta = np.zeros((6, D.T), dtype=np.float32)
    delta[:, 50:300] = 0.8  # holds one share from 10:20 to 14:30
    live = delta.copy()
    live[:2] = np.nan

    def verdict(position, live):
        for r in range(2):
            np.savez(tmp_path / f"run{r}_seed0.npz", days=days, delta=delta, live=live)
        np.savez(tmp_path / "futures_positions.npz", days=days[2:], position=position)
        assert Q.score() == 0
        lines = capsys.readouterr().out.splitlines()
        return [ln[:4] for ln in lines if ln[:4] in ("PASS", "FAIL")], lines[-1]

    same = np.round(np.stack([delta[2:], delta[2:]])).astype(np.int8)
    assert verdict(same, live) == (["PASS"] * 4, "VERDICT: PAPER TRADE IT")
    s = pd.read_csv(tmp_path / "summary.csv", index_col="period")
    assert s.loc["all", "after costs"] == pytest.approx((1.5 - 0.02) / 200 * 1e4)
    assert s.loc["days with live prices, IEX only", "days"] == 4
    assert verdict(-same, live) == (["FAIL", "PASS", "PASS", "PASS"], "VERDICT: DO NOT")
    assert verdict(same, -live)[0] == ["PASS", "PASS", "PASS", "FAIL"]
    delta = -delta  # now it bets on a fall
    assert verdict(-same, -live)[0] == ["PASS", "FAIL", "FAIL", "FAIL"]
