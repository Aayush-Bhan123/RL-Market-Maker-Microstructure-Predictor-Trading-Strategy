#!/usr/bin/env python3
"""
Does the pairs stat-arb simulator pay quotes that have no skill?

run_pairs_statarb_rl.py reported +$845 for its RL agent over 8 pair-months (March and April
2026). This replays the same months with constant quotes, no signal and no training, under
two fill rules:

  as shipped    a quote on the spread fills if leg 2's low against leg 1's high reaches it.
                Those two prices rarely happen at the same moment.
  same moment   both legs are priced at the bar's close.

The gap between the two is what the fill rule gives away. It is $565 to $3,425 here, so an
$845 profit in this simulator is not evidence of an edge.

Usage: python3 scripts/research/check_pairs_fill_model.py     (a few minutes; uses data/*_1min.csv.gz)
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research.run_microstructure_pivot import build_features, load_1min
from src.rl.pairs_statarb_env import PairsStatArbEnv

PAIRS = [("SPY", "IVV"), ("XOM", "CVX"), ("QQQ", "SPY"), ("JPM", "BAC")]
TEST_MONTHS = ["2026-03", "2026-04"]
WIDTHS = [0.5, 1.0, 2.0]  # half-width of the constant quote, in standard deviations of the spread


def replay(leg1, leg2, hedge_ratio, width):
    """Dollar P&L on $1,000 and the share of bars in which the quoter both bought and sold"""
    env = PairsStatArbEnv(leg1, leg2, feature_cols=[], hedge_ratio=hedge_ratio, train_mode=False)
    env.reset()
    action = np.array([width, 0.0, 1.0], dtype=np.float32)
    done, pnl, both_sides, bars = False, 0.0, 0, 0
    while not done:
        _, _, done, _, info = env.step(action)
        pnl += info["dollar_delta_pnl"]
        both_sides += info["fills"] == 2
        bars += 1
    return pnl, both_sides / bars


def main():
    bars = {}
    for symbol in sorted({s for pair in PAIRS for s in pair}):
        df = build_features(load_1min(symbol))[["date", "mid", "low", "high", "close"]]
        bars[symbol] = df.assign(month=df["date"].dt.strftime("%Y-%m"))

    print(
        f"{'constant quotes, no learning':32s}{'total P&L':>11s}{'profitable':>12s}{'bought and sold in the same bar':>33s}"
    )
    for rule in ("as shipped", "same moment"):
        for width in WIDTHS:
            results = []
            for symbol1, symbol2 in PAIRS:
                for month in TEST_MONTHS:
                    # hedge ratio from the earlier months, as in run_pairs_statarb_rl.py
                    train = bars[symbol1].merge(bars[symbol2], on="date", suffixes=("_1", "_2"))
                    train = train[train["month_1"] < month]
                    hedge_ratio = np.polyfit(train["mid_1"], train["mid_2"], 1)[0]
                    legs = [bars[s][bars[s]["month"] == month] for s in (symbol1, symbol2)]
                    if rule == "same moment":
                        legs = [leg.assign(low=leg["close"], high=leg["close"]) for leg in legs]
                    results.append(replay(*legs, hedge_ratio, width))
            pnl, both = np.array(results).T
            print(
                f"{rule + f', {width} sd wide':32s}{pnl.sum():+11.2f}{(pnl > 0).sum():9d}/{len(pnl)}{both.mean():33.0%}"
            )


if __name__ == "__main__":
    main()
