"""The last-chance test: runs stop after their time, days without a run do not count, and the marks."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import futures_ai_other_markets as O
from src.research.drl_mnq import data as D


def test_runs_stop_in_time_and_markets_are_averaged(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(O.S, "CACHE", tmp_path / "starts")
    monkeypatch.setattr(O.S, "SEEDS", 1)
    monkeypatch.setattr(O, "OUT", tmp_path)
    monkeypatch.setattr(O, "OLDEST", 2)  # a run trades for two days
    monkeypatch.setattr(O.S, "starts", lambda n: [1, 3] if n == 6 else [1])
    days = {"ES": pd.bdate_range("2020-01-01", periods=6).strftime("%Y-%m-%d").to_numpy()}
    days["YM"], days["NQ"], days["RTY"] = days["ES"], days["ES"], days["ES"][3:]
    moves = {"ES": [0, 10, 20, 30, 40, 50], "YM": [0, -10, 20, 30, 40, 50], "RTY": [0, 100, 50]}
    moves["NQ"] = moves["ES"]

    def load(folder):
        root = folder.name.split("_")[1] if "_" in folder.name else "NQ"
        price = np.full((len(days[root]), D.T), O.S.LEVEL)
        price[:, 100:] += np.array(moves[root])[:, None]
        return D.DayData(days[root], price, price[:, 0], None, None, None, [], None)

    monkeypatch.setattr(O, "load_arrays", load)
    for root in ("ES", "YM", "RTY", "NQ"):
        O.cache(root).mkdir()
        for j, first in enumerate([1, 3] if root != "RTY" else [1]):
            delta = np.zeros((min(5, len(days[root]) - first), D.T), dtype=np.float32)
            delta[:, 50:300] = 0.9
            np.savez(O.cache(root) / f"start{j}_seed0.npz", delta=delta)

    point, cost = 1e4 / O.S.LEVEL, 2 * 0.56 * 1e4 / O.S.LEVEL
    es = O.market("ES")["after costs"]
    assert es.index.tolist() == days["ES"][1:].tolist()
    # the first run trades days 1 and 2, the second days 3 and 4; nobody trades day 5
    np.testing.assert_allclose(es[:4], np.array([10, 20, 30, 40]) * point - cost)
    assert np.isnan(es.iloc[4])
    assert O.score() == 0
    said = capsys.readouterr().out
    s = pd.read_csv(tmp_path / "summary.csv", index_col="market")
    rty = O.market("RTY")["after costs"]
    np.testing.assert_allclose(rty, np.array([100, 50]) * point - cost)
    days_together = [0, 20, 30, (40 + 40 + 100) / 3, 50]  # day 5 has the Russell alone
    assert s.loc["the three together", "days"] == 5
    assert s.loc["the three together", "bps a day"] == pytest.approx(
        np.mean(days_together) * point - cost, abs=0.006
    )
    assert "3 of 3 markets made money" in said and said.rstrip().endswith("GO ON WITH THE FUNDS")


def test_the_marks(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(O, "OUT", tmp_path)
    rng = np.random.default_rng(0)

    def verdict(means):
        noise = {r: rng.normal(0, 60, 2500) for r in ("ES", "YM", "RTY", "NQ")}
        index = pd.bdate_range("2012-01-02", periods=2500).strftime("%Y-%m-%d")
        tables = {
            r: pd.DataFrame(
                {"after costs": x - x.mean() + m, "bps a day before costs": 1.0, "bought or sold a day": 4.0},
                index,
            )
            for (r, x), m in zip(noise.items(), (*means, 0.0))
        }  # fmt: skip
        monkeypatch.setattr(O, "market", lambda root: tables[root])
        O.score()
        out = capsys.readouterr().out.splitlines()
        return [ln[:4] for ln in out if ln[:4] in ("PASS", "FAIL")], out[-1]

    assert verdict((3, 3, 3)) == (["PASS", "PASS"], "VERDICT: GO ON WITH THE FUNDS")
    assert verdict((0.2, 0.2, 0.2)) == (["FAIL", "PASS"], "VERDICT: FINISHED")
    assert verdict((12, -1, -1)) == (["PASS", "FAIL"], "VERDICT: FINISHED")
