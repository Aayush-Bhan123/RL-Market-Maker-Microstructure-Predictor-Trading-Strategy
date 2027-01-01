"""Tests for the month-end rule on funds, on made-up prices."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import month_end_funds as M
from scripts.research import trend as T


def test_the_rule_earns_the_last_three_days_of_full_months():
    days = pd.bdate_range("2016-01-11", "2016-04-20").strftime("%Y-%m-%d")
    excess = pd.Series(0.0, days)
    excess["2016-02-25":"2016-02-29"] = [0.01, -0.02, 0.03]  # Thursday, Friday, Monday
    excess["2016-03-29":"2016-03-31"] = 0.005
    excess["2016-03-10"] = 0.5
    got = M.by_month(excess)
    assert got.index.astype(str).tolist() == ["2016-02", "2016-03"]
    assert got.net.tolist() == pytest.approx([0.02 - 2 * T.COST, 0.015 - 2 * T.COST])
    others = len([d for d in days if d[:7] == "2016-03"]) - 3
    assert got.better.iloc[1] == pytest.approx((0.015 - 2 * T.COST) / 3 - 0.5 / others)


def test_the_whole_script_on_made_up_funds(tmp_path, monkeypatch, capsys):
    days = pd.bdate_range("2016-01-04", "2026-09-30").strftime("%Y-%m-%d")
    month = pd.Series(days, days).str[:7]
    last = month.groupby(month).cumcount(ascending=False) < 3
    rng = np.random.default_rng(0)
    for fund, lift in (("TLT", 0.003), ("IEF", 0.0), ("BIL", 0.0)):
        move = rng.normal(0, 0.0001 if fund == "BIL" else 0.006, len(days)) + lift * last.to_numpy()
        close = pd.DataFrame({"close": 100 * np.cumprod(1 + move)}, index=days)
        close.rename_axis("time").to_csv(tmp_path / f"{fund}.csv.gz")
    monkeypatch.setattr(T.daily_returns, "__defaults__", (tmp_path,))
    monkeypatch.setattr(M, "RECORD", tmp_path / "funds.csv")
    assert M.main() == 0
    said = capsys.readouterr().out
    assert "to 2026-07-24" in said and "VERDICT: it goes on the paper account" in said
    tlt, ief = pd.read_csv(M.RECORD).to_dict("records")
    assert (tlt["fund"], tlt["months"], tlt["passed"]) == ("TLT", 125, 1) and ief["passed"] == 0
    assert tlt["day"] == pytest.approx(30 - 2, abs=6) and abs(tlt["holding"]) < 4
