#!/usr/bin/env python3
"""Volatility mean-reversion via VXX.

VIX-tracking ETN VXX tends to mean-revert sharply after panic spikes. The
strategy: when VXX trades >=30% above its 20-day moving average, SHORT
VXX. Cover when VXX returns to/below the 20-day MA, or stop-out at
-10% adverse move (VXX up another 10% from entry).

Runs ONCE per day (called from autorun at session start). Manages a
single open VXX short at a time. State is implicit — we read current
position via the broker.

Quick start
-----------
    source .venv/bin/activate
    python3 scripts/live/vol_meanrev.py --dry-run
    python3 scripts/live/vol_meanrev.py --notional 300
"""

from __future__ import annotations

import argparse
import os
import sys
import time as _time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient
from src.live.market_hours import wait_for_open

SYMBOL = "VXX"


# ----------------------------------------------------------------- helpers
def vxx_signal(
    client: AlpacaRestClient, lookback: int
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return (current_price, ma_lookback, spike_pct). spike_pct = (price - ma) / ma."""
    try:
        bars = client.fetch_recent_bars(SYMBOL, limit=lookback + 5, timeframe="1Day")
    except Exception as exc:
        print(f"  ! VXX bars fetch failed: {exc}")
        return None, None, None
    if bars is None or "close" not in bars or len(bars) < lookback + 1:
        return None, None, None
    closes = bars["close"].astype(float).values
    # 20-day MA EXCLUDING today's bar (avoid lookahead — use prior 20 sessions).
    ma = float(closes[-lookback - 1 : -1].mean())
    # Prefer live mid-quote when market is open; otherwise use last close.
    q = client.fetch_latest_quote(SYMBOL)
    if q and q["bid"] > 0 and q["ask"] > 0:
        current = (q["bid"] + q["ask"]) / 2.0
    else:
        current = float(closes[-1])
    spike = (current - ma) / ma if ma else 0.0
    return current, ma, spike


def get_vxx_position(client: AlpacaRestClient) -> Optional[dict]:
    pos = client.get_position(SYMBOL)
    if not pos:
        return None
    qty = int(float(pos.get("qty", 0) or 0))
    if qty == 0:
        return None
    return pos


def manage(
    client: AlpacaRestClient,
    notional: float,
    spike_pct: float,
    stop_loss_pct: float,
    max_hold_days: int,
    dry_run: bool,
) -> None:
    current, ma, spike = vxx_signal(client, lookback=20)
    if current is None:
        print("VXX: insufficient data, skipping.")
        return

    print(
        f"VXX: ${current:.2f} | 20d MA ${ma:.2f} | spike {spike * 100:+.1f}% (signal at +{spike_pct * 100:.0f}%)"
    )

    pos = get_vxx_position(client)
    if pos and int(float(pos["qty"])) < 0:
        # We're short VXX — manage exit
        qty_held = abs(int(float(pos["qty"])))
        entry_price = float(pos.get("avg_entry_price") or 0)
        upl = float(pos.get("unrealized_pl") or 0)
        adverse = (current - entry_price) / entry_price if entry_price else 0.0
        print(
            f"  SHORT held: qty={qty_held} entry=${entry_price:.2f} upl=${upl:+.2f} "
            f"adverse_move={adverse * 100:+.2f}%"
        )

        # Stop loss: VXX rose ≥ stop_loss_pct from entry
        if adverse >= stop_loss_pct:
            print(f"  STOP-LOSS: VXX up {adverse * 100:.1f}% from entry — COVERING")
            _cover(client, qty_held, dry_run, tag="vol-stop")
            return
        # Target: VXX back to or below 20-day MA
        if current <= ma:
            print(f"  MEAN-REVERTED: VXX ${current:.2f} <= MA ${ma:.2f} — COVERING")
            _cover(client, qty_held, dry_run, tag="vol-target")
            return
        # No exit triggered
        print("  HOLD short.")
        return

    # No position — check entry signal
    if spike >= spike_pct:
        qty = max(1, int(notional / current))
        print(
            f"  ENTRY signal: SHORTING VXX qty={qty} @ ~${current:.2f} (~${qty * current:,.0f} gross)"
        )
        if dry_run:
            print("    DRY RUN: order not sent")
            return
        try:
            client.submit_order(
                SYMBOL,
                "sell",
                qty,
                client_order_id=f"vol-entry-{int(_time.time())}",
            )
        except Exception as exc:
            print(f"    ! short order failed: {exc}")
    else:
        print(f"  NO SIGNAL — VXX is {spike * 100:+.1f}% from MA, need >+{spike_pct * 100:.0f}%")


def _cover(client: AlpacaRestClient, qty: int, dry_run: bool, tag: str) -> None:
    if dry_run:
        print(f"    DRY RUN: would BUY {qty} VXX to cover")
        return
    try:
        client.submit_order(
            SYMBOL,
            "buy",
            qty,
            client_order_id=f"{tag}-{int(_time.time())}",
        )
    except Exception as exc:
        print(f"    ! cover failed: {exc}")


# ----------------------------------------------------------------- main
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VXX mean-reversion vol-selling")
    p.add_argument("--notional", type=float, default=300.0, help="$ short notional (default 300)")
    p.add_argument(
        "--spike-pct",
        type=float,
        default=0.30,
        help="VXX must be this fraction above its 20d MA to enter (default 0.30 = 30%%)",
    )
    p.add_argument(
        "--stop-loss-pct",
        type=float,
        default=0.10,
        help="Cover if VXX rises this fraction from entry (default 0.10 = 10%%)",
    )
    p.add_argument(
        "--max-hold-days",
        type=int,
        default=10,
        help="Force-cover after this many days (currently advisory, manual cover via cron)",
    )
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
    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed="iex",
    )
    if "paper" not in cfg.base_url.lower():
        raise SystemExit("REFUSING to run vol_meanrev on non-paper account.")
    client = AlpacaRestClient(cfg)

    # The autorun starts this before 09:30 ET; wait for the open instead of exiting for the day.
    if not args.no_wait and not wait_for_open(client, settle_seconds=args.open_delay):
        print("Market closed today; vol_meanrev needs a live VXX quote. Exiting.")
        return 0

    print(
        f"VXX vol-meanrev @ {datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S')}: "
        f"notional=${args.notional} spike>={args.spike_pct * 100:.0f}% "
        f"stop_loss={args.stop_loss_pct * 100:.0f}% dry_run={args.dry_run}"
    )
    manage(
        client, args.notional, args.spike_pct, args.stop_loss_pct, args.max_hold_days, args.dry_run
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
