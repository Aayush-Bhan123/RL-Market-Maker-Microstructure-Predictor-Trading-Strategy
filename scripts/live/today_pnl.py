#!/usr/bin/env python3
"""Print today's paper-trading P&L from Alpaca."""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.live.alpaca_client import (
    AlpacaHTTPError,
    AlpacaRestClient,
    config_from_env,
    load_env,
)


def main() -> int:
    load_env()
    client = AlpacaRestClient(config_from_env())

    now_et = datetime.now(ZoneInfo("America/New_York"))
    today = now_et.date().isoformat()

    acct = client.get_account()
    equity = float(acct["equity"])
    last_equity = float(acct["last_equity"])
    cash = float(acct["cash"])
    day_pnl = equity - last_equity
    day_pct = (day_pnl / last_equity * 100) if last_equity else 0.0
    sign = "+" if day_pnl >= 0 else ""

    try:
        hist = client.get(
            "/v2/account/portfolio/history", period="1D", timeframe="1Min", extended_hours="false"
        )
        eq_series = [e for e in hist.get("equity", []) if e]
        high = max(eq_series) if eq_series else None
        low = min(eq_series) if eq_series else None
    except Exception:
        high = low = None

    since = now_et.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    orders = client.get("/v2/orders", status="all", after=since, limit=500)
    filled = [o for o in orders if o.get("filled_at")]
    buys = [o for o in filled if o["side"] == "buy"]
    sells = [o for o in filled if o["side"] == "sell"]

    positions = client.get_positions()
    unrealized = sum(float(p["unrealized_pl"]) for p in positions)
    unrealized_intraday = sum(float(p["unrealized_intraday_pl"]) for p in positions)

    clock = client.get_clock()

    print("=" * 60)
    print(f"Today: {today}  ({now_et.strftime('%a %H:%M ET')})")
    market = "OPEN" if clock.get("is_open") else "CLOSED"
    next_close = (clock.get("next_close") or "")[:16]
    print(f"Market: {market}   next_close={next_close}")
    print("=" * 60)
    print(f"Equity now:        ${equity:>12,.2f}")
    print(f"Equity at open:    ${last_equity:>12,.2f}")
    print(f"TODAY'S P&L:       {sign}${day_pnl:>11,.2f}   ({sign}{day_pct:.3f}%)")
    print(f"Cash:              ${cash:>12,.2f}")
    if high and low:
        print(
            f"Equity high/low:   ${high:>12,.2f} / ${low:,.2f}  (intraday swing ${high - low:,.2f})"
        )
    print()
    print(
        f"Open positions:    {len(positions)}  "
        f"(unrealized P&L: ${unrealized:+,.2f}, intraday: ${unrealized_intraday:+,.2f})"
    )
    print(f"Orders filled today: {len(filled)}  ({len(buys)} buys / {len(sells)} sells)")

    if filled:
        print()
        print("Top fills today (by notional):")
        fills_sorted = sorted(
            filled,
            key=lambda o: float(o.get("filled_qty") or 0) * float(o.get("filled_avg_price") or 0),
            reverse=True,
        )[:10]
        for o in fills_sorted:
            qty = float(o.get("filled_qty") or 0)
            px = float(o.get("filled_avg_price") or 0)
            notional = qty * px
            ft = (o.get("filled_at") or "")[11:16]
            coid = (o.get("client_order_id") or "")[:32]
            print(
                f"  {ft}  {o['side']:<4} {o['symbol']:<6} x{qty:>6.1f} "
                f"@ ${px:>8.2f}  =${notional:>9,.2f}  [{coid}]"
            )

        # Each strategy starts its client_order_ids with its own word
        prefixes = {
            "scalp": "scalp",
            "rotation": "sector-rotation",
            "vol-": "vol-meanrev",
            "gap-": "gap-fade",
            "flow-": "order-flow",
            "factor": "factor-model",
        }
        by_strat = defaultdict(lambda: {"n": 0, "notional": 0.0})
        for o in filled:
            order_id = o.get("client_order_id") or ""
            tag = next((t for p, t in prefixes.items() if order_id.startswith(p)), "pairs/main")
            by_strat[tag]["n"] += 1
            by_strat[tag]["notional"] += float(o.get("filled_qty") or 0) * float(
                o.get("filled_avg_price") or 0
            )
        print()
        print("Fills by strategy:")
        for tag, st in sorted(by_strat.items(), key=lambda kv: -kv[1]["notional"]):
            print(f"  {tag:<18} {st['n']:>3} fills   ${st['notional']:>10,.2f} notional")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AlpacaHTTPError, OSError) as exc:
        sys.exit(f"Could not read the account from Alpaca: {exc}")
