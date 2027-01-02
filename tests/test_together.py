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
