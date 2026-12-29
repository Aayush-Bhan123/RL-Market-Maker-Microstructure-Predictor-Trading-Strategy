"""
Walk-forward, signal-gated market-making backtest on real futures bars.

Reports OUT-OF-SAMPLE Sharpe per symbol (threshold selected on train, scored on
the next test window) and the netted portfolio Sharpe. No whole-sample fitting,
no lookahead, costs modeled per fill.

Usage:
  python scripts/research/rates_walkforward.py
  python scripts/research/rates_walkforward.py --symbols MES MNQ --train 40000 --test 20000
  python scripts/research/rates_walkforward.py --all-hours --half-spread-ticks 1.0 --cost-ticks 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.rates import available_symbols, load_futures
from src.rates.signal_mm import (
    SimParams,
    WalkForwardResult,
    portfolio_sharpe,
    walk_forward,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=None)
    ap.add_argument("--train", type=int, default=40_000)
    ap.add_argument("--test", type=int, default=20_000)
    ap.add_argument(
        "--max-bars",
        type=int,
        default=None,
        help="Cap bars per symbol (most recent) for a quick run.",
    )
    ap.add_argument("--all-hours", action="store_true")
    ap.add_argument("--lookback", type=int, default=30)
    ap.add_argument("--half-spread-ticks", type=float, default=1.0)
    ap.add_argument("--cost-ticks", type=float, default=0.5)
    args = ap.parse_args()

    symbols = args.symbols or available_symbols()
    if not symbols:
        print("No futures parquet found under data/futures_bars/.")
        return

    base = SimParams(
        lookback=args.lookback,
        half_spread_ticks=args.half_spread_ticks,
        cost_ticks=args.cost_ticks,
    )

    print(
        f"train={args.train:,} test={args.test:,} lookback={args.lookback} "
        f"half_spread={args.half_spread_ticks}t cost={args.cost_ticks}t "
        f"{'ALL-HOURS' if args.all_hours else 'RTH'}"
    )
    print(f"{'sym':<5}{'OOS Sharpe':>12}{'OOS P&L $':>16}{'folds':>7}  thresholds")
    print("-" * 64)

    results: list[WalkForwardResult] = []
    for sym in symbols:
        series = load_futures(sym, rth_only=not args.all_hours, max_bars=args.max_bars)
        res = walk_forward(series, train_bars=args.train, test_bars=args.test, base=base)
        results.append(res)
        thr = ",".join(f"{z:g}" for z in res.chosen_thresholds)
        print(f"{sym:<5}{res.oos_sharpe:>12.2f}{res.total_pnl:>16,.0f}{res.n_folds:>7}  [{thr}]")

    p_sharpe, p_pnl = portfolio_sharpe(results)
    print("-" * 64)
    print(f"{'PORT':<5}{p_sharpe:>12.2f}{p_pnl:>16,.0f}   (equal-contract netted)")
    print("\nOut-of-sample only. Threshold chosen on train, scored on test.")
    print("Passive-fill maker model, bar-derived flow proxy, costs per fill.")


if __name__ == "__main__":
    main()
