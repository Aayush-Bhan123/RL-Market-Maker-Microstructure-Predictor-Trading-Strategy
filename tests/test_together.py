"""The bond rule day by day, as it is added to the other one"""

import numpy as np
import pandas as pd
import pytest

from scripts.research import month_end_funds as M
from scripts.research import together as G


def test_bonds_by_day_add_up_to_the_months_of_their_test():
    days = pd.bdate_range("2020-01-02", "2020-06-17").strftime("%Y-%m-%d")
    excess = pd.Series(np.random.default_rng(4).normal(0, 0.008, len(days)), days)
    b = G.bonds(excess)
    assert b.held.groupby(days.str[:7]).sum().tolist() == [3, 3, 3, 3, 3, 0]
    months = M.by_month(excess).net  # without the first and the last month
    by_day = b.net["2020-02-04":"2020-06-02"].sum()  # January's are sold on paper on February 3
    assert by_day == pytest.approx(0.9 * months.sum(), abs=1e-12)


def test_hedge_funds_are_compared_on_the_same_months_and_above_cash():
    days = pd.bdate_range("2021-01-04", "2026-07-24").strftime("%Y-%m-%d")
    made = pd.Series(np.random.default_rng(5).normal(0.0003, 0.005, len(days)), days)
    cash = pd.Series(1.035 ** (1 / 252) - 1, days)
    table = G.beside_hedge_funds({"ours": made}, cash)
    assert table.loc["funds with many strategies"].tolist() == pytest.approx([4.3 / 6.7, 8.6 / 6.2])
    assert table.loc["all hedge funds"].tolist() == pytest.approx([4.3 / 11.8, 3.5 / 11.3])
    for name, start in (("five years", "2021-07-01"), ("twelve months", "2025-07-01")):
        x = made[start:"2026-06-30"]
        assert table.loc["ours", name] == pytest.approx(x.mean() / x.std() * 252**0.5, rel=1e-3)
