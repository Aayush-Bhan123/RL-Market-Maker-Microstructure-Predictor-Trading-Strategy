"""The rules that the research scripts compare their RL agents with."""

import pandas as pd
import pytest

from src.research.microstructure import (
    build_features,
    load_1min,
    run_baselines,
    run_symmetric_mm,
    split_by_symbol,
)


@pytest.fixture(scope="module")
def bars():
    return build_features(load_1min("KO").head(800))


def test_the_market_maker_buys_the_dip_at_its_quote_and_earns_the_way_back():
    flat = {"spread_proxy": 0.0, "vol_15": 0.0}  # so it quotes the minimum: 3 bps from mid
    frame = pd.DataFrame(
        [
            {"mid": 100.0, "low": 100.0, "high": 100.0, "close": 100.0, **flat},
            {"mid": 100.0, "low": 99.9, "high": 100.0, "close": 100.0, **flat},
        ]
    )
    bar = run_symmetric_mm(frame).iloc[0]
    assert (bar["buy_fill"], bar["sell_fill"], bar["inventory"]) == (1, 0, 1.0)
    assert bar["pnl"] == pytest.approx(0.0003)  # bought at 99.97, worth 100

    charged = run_symmetric_mm(frame, transaction_cost_bps=1.0, slippage_bps=1.0).iloc[0]
    assert charged["pnl"] == pytest.approx(0.0003 - 0.0002, abs=1e-7)


def test_costs_change_the_pnl_but_not_the_trades(bars):
    free, charged = run_symmetric_mm(bars), run_symmetric_mm(bars, transaction_cost_bps=1.0)
    trades = ["buy_fill", "sell_fill", "inventory"]
    assert free[trades].equals(charged[trades])
    assert charged["pnl"].sum() < free["pnl"].sum()


def test_every_baseline_is_summed_up_from_its_own_bars(bars):
    rows, pnl = run_baselines(bars, "KO")
    totals = pnl.groupby("baseline")["pnl"].sum()
    assert [row["baseline"] for row in rows] == [
        "always_flat",
        "momentum_rule",
        "ofi_threshold_rule",
        "symmetric_market_maker",
    ]
    for row in rows:
        assert row["total_pnl"] == pytest.approx(totals[row["baseline"]])
    assert rows[0]["total_pnl"] == 0.0
    assert rows[3]["fill_rate"] > 0


def test_symbols_with_too_few_bars_are_left_out(bars):
    both = pd.concat([bars.assign(symbol="KO"), bars.head(100).assign(symbol="PEP")])
    assert set(split_by_symbol(both, min_rows=128)) == {"KO"}
    assert set(split_by_symbol(both, min_rows=100)) == {"KO", "PEP"}
