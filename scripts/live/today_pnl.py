#!/usr/bin/env python3
"""Print today's paper-trading P&L from Alpaca."""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
import zoneinfo
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load_env() -> None:
    env_path = REPO / ".env"
    if not os.path.exists(env_path):
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def main() -> int:
    _load_env()

    base = os.environ["ALPACA_BASE_URL"].rstrip("/")
    headers = {
        "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
        "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"],
    }

    def get(path: str, params: dict | None = None):
        url = f"{base}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())

    ET = zoneinfo.ZoneInfo("America/New_York")
    now_et = datetime.now(ET)
    today = now_et.date().isoformat()

    acct = get("/v2/account")
    equity = float(acct["equity"])
    last_equity = float(acct["last_equity"])
    cash = float(acct["cash"])
    day_pnl = equity - last_equity
    day_pct = (day_pnl / last_equity * 100) if last_equity else 0.0
    sign = "+" if day_pnl >= 0 else ""

    try:
        hist = get(
            "/v2/account/portfolio/history",
            {"period": "1D", "timeframe": "1Min", "extended_hours": "false"},
        )
        eq_series = [e for e in hist.get("equity", []) if e]
        high = max(eq_series) if eq_series else None
        low = min(eq_series) if eq_series else None
    except Exception:
        high = low = None

    since = now_et.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    orders = get("/v2/orders", {"status": "all", "after": since, "limit": 500})
    filled = [o for o in orders if o.get("filled_at")]
    buys = [o for o in filled if o["side"] == "buy"]
    sells = [o for o in filled if o["side"] == "sell"]

    positions = get("/v2/positions")
    unrealized = sum(float(p["unrealized_pl"]) for p in positions)
    unrealized_intraday = sum(float(p["unrealized_intraday_pl"]) for p in positions)

    clock = get("/v2/clock")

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

        # Tag by strategy via client_order_id prefix
        by_strat = defaultdict(lambda: {"n": 0, "notional": 0.0})
        for o in filled:
            coid = o.get("client_order_id") or ""
            if coid.startswith("scalp"):
                tag = "scalp"
            elif coid.startswith("rotation"):
                tag = "sector-rotation"
            elif coid.startswith("vol-"):
                tag = "vol-meanrev"
            elif coid.startswith("gap-"):
                tag = "gap-fade"
            elif coid.startswith("flow-"):
                tag = "order-flow"
            elif coid.startswith("factor"):
                tag = "factor-model"
            else:
                tag = "pairs/main"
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
    sys.exit(main())
