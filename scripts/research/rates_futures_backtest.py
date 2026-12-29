"""
Run the price-space market-making backtest on real futures bars and report a
genuine, annualized Sharpe per symbol.

Usage:
  python scripts/research/rates_futures_backtest.py                 # all symbols, RTH
  python scripts/research/rates_futures_backtest.py --symbols MES MNQ
  python scripts/research/rates_futures_backtest.py --max-bars 200000 --all-hours
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.rates import available_symbols, load_futures, run_price_backtest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--symbols", nargs="*", default=None, help="Subset of symbols (default: all available)."
    )
    ap.add_argument("--start", default=None, help="Start session_day YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="End session_day YYYY-MM-DD")
    ap.add_argument(
        "--max-bars", type=int, default=None, help="Cap bars (most recent) for a quick run."
    )
    ap.add_argument(
        "--all-hours", action="store_true", help="Include full globex session, not just RTH."
    )
    ap.add_argument("--half-spread-ticks", type=float, default=0.5)
    ap.add_argument("--cost-ticks", type=float, default=0.5)
    args = ap.parse_args()

    symbols = args.symbols or available_symbols()
    if not symbols:
        print("No futures parquet found under data/futures_bars/.")
        return

    print(f"{'sym':<5}{'bars':>12}{'fills':>10}{'P&L $':>16}{'Sharpe':>10}{'peak':>7}")
    print("-" * 60)
    for sym in symbols:
        series = load_futures(
            sym,
            rth_only=not args.all_hours,
            start=args.start,
            end=args.end,
            max_bars=args.max_bars,
        )
        res = run_price_backtest(
            series.close,
            point_value=series.point_value,
            half_spread_ticks=args.half_spread_ticks,
            cost_ticks=args.cost_ticks,
        )
        res.symbol = sym
        print(
            f"{sym:<5}{res.bars:>12,}{res.n_fills:>10,}"
            f"{res.total_pnl:>16,.0f}{res.sharpe:>10.2f}{res.max_abs_inventory:>7}"
        )

    print("\nNote: index-futures MM in price space on real 1-min bars.")
    print("Sharpe is annualized on per-bar P&L, net of modeled round-trip cost.")


if __name__ == "__main__":
    main()
