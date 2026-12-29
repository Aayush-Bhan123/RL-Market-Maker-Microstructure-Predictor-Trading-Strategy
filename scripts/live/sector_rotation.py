#!/usr/bin/env python3
"""Weekly sector ETF momentum rotation.

Strategy: rank 11 SPDR sector ETFs by trailing 20-day return, go LONG the
top N (default 2), SHORT the bottom N (default 2). Rebalance every Monday
(or after N trading days since last rebalance).

Strategy state lives in Alpaca itself: we tag orders with
``client_order_id`` prefix ``rotation-`` and identify current rotation
positions by symbol membership in ``SECTORS``.

Quick start
-----------
    source .venv/bin/activate
    python3 scripts/live/sector_rotation.py --dry-run
    python3 scripts/live/sector_rotation.py --notional 300 --top 2 --bottom 2
"""

from __future__ import annotations

import argparse
import os
import sys
import time as _time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient
from src.live.market_hours import wait_for_open

# 11 SPDR sector ETFs covering full S&P 500 universe.
SECTORS: List[str] = [
    "XLF",  # Financials
    "XLK",  # Technology
    "XLE",  # Energy
    "XLV",  # Health Care
    "XLI",  # Industrials
    "XLY",  # Consumer Discretionary
    "XLP",  # Consumer Staples
    "XLU",  # Utilities
    "XLB",  # Materials
    "XLRE",  # Real Estate
    "XLC",  # Communication Services
]

ET = "America/New_York"


# ----------------------------------------------------------------- helpers
def is_monday_et() -> bool:
    return pd.Timestamp.now(tz=ET).weekday() == 0


def rank_sectors(client: AlpacaRestClient, lookback: int) -> List[Tuple[str, float]]:
    """Return [(symbol, lookback-day return)] sorted descending."""
    rows = []
    for sym in SECTORS:
        try:
            bars = client.fetch_recent_bars(sym, limit=lookback + 5, timeframe="1Day")
        except Exception as exc:
            print(f"  [{sym}] fetch failed: {exc}")
            continue
        if bars is None or "close" not in bars or len(bars) < lookback + 1:
            continue
        closes = bars["close"].astype(float).values
        ret = float((closes[-1] - closes[-1 - lookback]) / closes[-1 - lookback])
        rows.append((sym, ret))
    rows.sort(key=lambda x: -x[1])
    return rows


def current_rotation_positions(client: AlpacaRestClient) -> Dict[str, Tuple[int, str]]:
    """Return {symbol: (qty, side)} for sector ETFs currently held."""
    try:
        positions = client.get_positions()
    except Exception as exc:
        print(f"  ! cannot read positions: {exc}")
        return {}
    out = {}
    for p in positions:
        sym = p.get("symbol")
        if sym in SECTORS:
            qty = int(float(p.get("qty", 0) or 0))
            side = "long" if qty > 0 else ("short" if qty < 0 else "flat")
            out[sym] = (qty, side)
    return out


def _mid_price(client: AlpacaRestClient, sym: str) -> Optional[float]:
    q = client.fetch_latest_quote(sym)
    if not q:
        return None
    mid = (q["bid"] + q["ask"]) / 2.0
    return mid if mid > 0 else None


# ----------------------------------------------------------------- main
def rebalance(
    client: AlpacaRestClient,
    top_n: int,
    bottom_n: int,
    notional_per_leg: float,
    lookback: int,
    dry_run: bool,
) -> None:
    ranked = rank_sectors(client, lookback)
    if not ranked:
        print("No sector data — aborting rebalance.")
        return
    print(f"Sector {lookback}-day momentum ranking:")
    for i, (sym, ret) in enumerate(ranked, 1):
        print(f"  {i:>2}. {sym}: {ret * 100:+.2f}%")

    new_longs = {sym for sym, _ in ranked[:top_n]}
    new_shorts = {sym for sym, _ in ranked[-bottom_n:]}
    print(f"\nTarget: LONG {sorted(new_longs)} | SHORT {sorted(new_shorts)}")

    existing = current_rotation_positions(client)
    if existing:
        print("Current rotation positions:")
        for sym, (qty, side) in existing.items():
            print(f"  {sym}: {side} qty={qty}")

    # --- Close positions that are no longer in the target set ---
    for sym, (qty, side) in existing.items():
        want_long = sym in new_longs
        want_short = sym in new_shorts
        flip = (side == "long" and not want_long) or (side == "short" and not want_short)
        if not flip:
            continue
        close_side = "sell" if side == "long" else "buy"
        print(f"  CLOSE {sym} {side} qty={abs(qty)}")
        if dry_run:
            print("    DRY RUN: order not sent")
        else:
            try:
                client.submit_order(
                    sym,
                    close_side,
                    abs(qty),
                    client_order_id=f"rotation-close-{int(_time.time())}-{sym}",
                )
            except Exception as exc:
                print(f"    ! close failed: {exc}")

    # Recompute existing after closes (only matters in non-dry-run)
    existing_long = {s for s, (_, sd) in existing.items() if sd == "long"}
    existing_short = {s for s, (_, sd) in existing.items() if sd == "short"}

    # --- Open new positions for symbols not already held in correct direction ---
    for sym in sorted(new_longs - existing_long):
        price = _mid_price(client, sym)
        if price is None:
            print(f"  [{sym}] no quote, skipping long entry")
            continue
        qty = max(1, int(notional_per_leg / price))
        print(f"  OPEN LONG  {sym} x{qty} @ ${price:.2f} (~${qty * price:,.0f})")
        if dry_run:
            print("    DRY RUN: order not sent")
        else:
            try:
                client.submit_order(
                    sym,
                    "buy",
                    qty,
                    client_order_id=f"rotation-{int(_time.time())}-{sym}",
                )
            except Exception as exc:
                print(f"    ! open failed: {exc}")

    for sym in sorted(new_shorts - existing_short):
        price = _mid_price(client, sym)
        if price is None:
            print(f"  [{sym}] no quote, skipping short entry")
            continue
        qty = max(1, int(notional_per_leg / price))
        print(f"  OPEN SHORT {sym} x{qty} @ ${price:.2f} (~${qty * price:,.0f})")
        if dry_run:
            print("    DRY RUN: order not sent")
        else:
            try:
                client.submit_order(
                    sym,
                    "sell",
                    qty,
                    client_order_id=f"rotation-{int(_time.time())}-{sym}",
                )
            except Exception as exc:
                print(f"    ! open failed: {exc}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Weekly sector ETF momentum rotation")
    p.add_argument(
        "--top", type=int, default=2, help="Number of top-momentum ETFs to go long (default 2)"
    )
    p.add_argument(
        "--bottom", type=int, default=2, help="Number of bottom ETFs to short (default 2)"
    )
    p.add_argument("--notional", type=float, default=300.0, help="$ per leg (default 300)")
    p.add_argument(
        "--lookback", type=int, default=20, help="Momentum lookback in trading days (default 20)"
    )
    p.add_argument("--force", action="store_true", help="Rebalance regardless of day-of-week")
    p.add_argument("--dry-run", action="store_true", help="Print plan, don't submit orders")
    p.add_argument("--no-wait", action="store_true", help="Skip market-open check")
    p.add_argument(
        "--open-delay",
        type=float,
        default=60.0,
        help="If started before the open, wait until this many seconds after it (default 60)",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.force and not is_monday_et():
        today = pd.Timestamp.now(tz=ET).strftime("%A")
        print(
            f"Today is {today}; sector rotation only rebalances Mondays. Skipping (use --force to override)."
        )
        return 0

    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed="iex",
    )
    if "paper" not in cfg.base_url.lower():
        raise SystemExit("REFUSING to run rotation on non-paper account.")
    client = AlpacaRestClient(cfg)

    # The autorun starts this before 09:30 ET; wait for the open instead of exiting for the day.
    if not args.no_wait and not wait_for_open(client, settle_seconds=args.open_delay):
        print("Market closed today; sector rotation needs live quotes. Exiting.")
        return 0

    print(
        f"Sector rotation @ {datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S')}: "
        f"top={args.top} bottom={args.bottom} notional=${args.notional}/leg lookback={args.lookback}d dry_run={args.dry_run}"
    )
    rebalance(client, args.top, args.bottom, args.notional, args.lookback, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
