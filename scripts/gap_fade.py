#!/usr/bin/env python3
"""Overnight-gap fade strategy.

Strategy: at market open, scan a watchlist of liquid names for stocks
that gapped >=5% overnight (open vs. prior close). Fade the gap — short
the gap-up, long the gap-down — and hold for partial reversion.

Academic basis: large overnight gaps in single names partially revert
~60% of the time within 2-3 trading days. This script captures that edge
without needing an earnings calendar (works for any large gap regardless
of cause — earnings, news, macro events).

Exit conditions:
  * 50% gap fill (take profit)
  * -3% adverse move from entry (stop loss)
  * Held >= max-hold-days (default 3 trading days)

Prices are the last IEX trade, for entries and exits. Quotes are not used: IEX's
bid and ask are often several percent apart when the real market is not.

State is persisted to ``data/strategy_state/gap_fade.json`` so multi-day
holds survive restarts. It also lists the symbols traded today: one fade per
symbol per day.

Quick start
-----------
    source .venv/bin/activate
    python3 scripts/gap_fade.py --dry-run --no-wait --cycles 1
    python3 scripts/gap_fade.py --notional 200 --gap-threshold 0.05
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time as _time
from dataclasses import dataclass, field, asdict, replace
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient
from src.live import halt_flag
from src.live.market_hours import trading_day, wait_for_open

ET = "America/New_York"

# Liquid mega-caps disjoint from pair-trading universe (NVDA/AMD/JPM/BAC/etc.
# are managed by the main pairs bot; avoid double-trading the same names).
DEFAULT_WATCHLIST: List[str] = [
    "AAPL", "MSFT", "AMZN", "TSLA", "NFLX", "DIS",
    "V", "MA", "HD", "MCD", "PYPL", "SQ",
    "COIN", "PLTR", "SOFI", "SHOP",
    "F", "GM", "RIVN", "LCID",
    "UBER", "LYFT", "ABNB", "DASH",
    "SNAP", "PINS", "ROKU", "ZM",
]  # fmt: skip

MAX_TRADE_AGE_S = 300  # an older last trade is not the current price

STATE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "strategy_state")
STATE_PATH = os.path.join(STATE_DIR, "gap_fade.json")


# ----------------------------------------------------------------- state
@dataclass
class GapTrade:
    symbol: str
    side: str  # "short" (faded gap-up) or "long" (faded gap-down)
    qty: int
    entry_date: str  # ISO YYYY-MM-DD ET
    entry_time: str  # ISO UTC
    entry_price: float
    gap_pct: float  # original gap (signed)
    prev_close: float  # close used to compute gap


def _load_state() -> List[GapTrade]:
    if not os.path.exists(STATE_PATH):
        return []
    try:
        with open(STATE_PATH, "r") as f:
            data = json.load(f)
        return [GapTrade(**t) for t in data.get("trades", [])]
    except Exception as exc:
        print(f"  ! could not load state: {exc} -- starting empty")
        return []


def _load_traded_today() -> set:
    """Symbols already faded today (entered or closed); they are not faded again today."""
    try:
        with open(STATE_PATH, "r") as f:
            entry = json.load(f).get("traded_today") or {}
    except Exception:
        return set()
    return set(entry.get("symbols", [])) if entry.get("date") == today_et_str() else set()


def _save_state(trades: List[GapTrade], traded_today: Optional[set] = None) -> None:
    if traded_today is None:  # keep the day's list
        traded_today = _load_traded_today()
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(STATE_PATH, "w") as f:
        json.dump(
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "trades": [asdict(t) for t in trades],
                "traded_today": {"date": today_et_str(), "symbols": sorted(traded_today)},
            },
            f,
            indent=2,
        )


# ----------------------------------------------------------------- time
def today_et_str() -> str:
    return pd.Timestamp.now(tz=ET).strftime("%Y-%m-%d")


def trading_days_since(date_str: str) -> int:
    """Approximate trading days elapsed (counts weekdays only)."""
    try:
        d0 = pd.Timestamp(date_str, tz=ET)
    except Exception:
        return 0
    today = pd.Timestamp.now(tz=ET).normalize()
    days = 0
    cur = d0.normalize()
    while cur < today:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            days += 1
    return days


# ----------------------------------------------------------------- gap detection
def _last_price(client: AlpacaRestClient, sym: str) -> Optional[float]:
    """Price of the last actual trade, or None when there is none from the last 5 minutes.

    The quote midpoint used before was a median 2.2% away from the fills (Jun-Dec 2026):
    IEX's own bid and ask are often several percent apart."""
    trade = client.fetch_latest_trade(sym)
    if not trade:
        return None
    age = (datetime.now(timezone.utc) - trade["time"]).total_seconds()
    return trade["price"] if age <= MAX_TRADE_AGE_S else None


def detect_gaps(
    client: AlpacaRestClient,
    watchlist: List[str],
    threshold: float,
    max_gap: float = 0.30,
) -> List[Tuple[str, float, float, float]]:
    """Return [(symbol, gap_pct, prev_close, current_price)] for gaps in [threshold, max_gap].

    Gaps above ``max_gap`` are almost always corporate actions (splits,
    spinoffs) and are silently dropped.
    """
    gaps = []
    for sym in watchlist:
        try:
            bars = client.fetch_recent_bars(sym, limit=3, timeframe="1Day")
        except Exception:
            continue
        if bars is None or "close" not in bars or len(bars) < 2:
            continue
        prev_close = float(bars["close"].iloc[-2])
        current = _last_price(client, sym)
        if current is None or prev_close <= 0:
            continue
        gap = (current - prev_close) / prev_close
        if not (threshold <= abs(gap) <= max_gap):
            continue
        gaps.append((sym, gap, prev_close, current))
    return gaps


# ----------------------------------------------------------------- trading
def _enter_fade(
    client: AlpacaRestClient,
    sym: str,
    gap: float,
    prev_close: float,
    current: float,
    notional: float,
    dry_run: bool,
) -> Optional[GapTrade]:
    # Gap UP -> SHORT (fade higher); Gap DOWN -> LONG (fade lower).
    side = "short" if gap > 0 else "long"
    order_side = "sell" if side == "short" else "buy"
    qty = max(1, int(notional / current))
    print(
        f"  [{sym}] FADE {side}: gap={gap * 100:+.2f}% prev=${prev_close:.2f} -> ${current:.2f} "
        f"qty={qty} (~${qty * current:,.0f})"
    )
    if dry_run:
        print("    DRY RUN: order not sent")
    else:
        try:
            client.submit_order(
                sym,
                order_side,
                qty,
                client_order_id=f"gap-entry-{int(_time.time())}-{sym}",
            )
        except Exception as exc:
            print(f"    ! order failed: {exc}")
            return None
    return GapTrade(
        symbol=sym,
        side=side,
        qty=qty,
        entry_date=today_et_str(),
        entry_time=datetime.now(timezone.utc).isoformat(),
        entry_price=current,
        gap_pct=gap,
        prev_close=prev_close,
    )


# ----------------------------------------------------------------- broker reconciliation
def broker_positions(client: AlpacaRestClient) -> Optional[Dict[str, float]]:
    """Signed share counts at the broker (short < 0), or None when the lookup fails.

    A failed lookup means "unknown", never "flat"."""
    try:
        rows = client.get_positions()
    except Exception as exc:
        print(f"  ! position lookup failed: {exc}")
        return None
    held: Dict[str, float] = {}
    for p in rows or []:
        qty = float(p.get("qty", 0) or 0)
        if str(p.get("side", "")).lower() == "short" and qty > 0:
            qty = -qty
        held[str(p.get("symbol", "")).upper()] = qty
    return held


def reconcile_with_broker(trades: List[GapTrade], held: Dict[str, float]) -> List[GapTrade]:
    """Keep only the fades the broker still holds, capped at the shares it holds.

    Other processes close gap-fade positions too (the session's 15:50 sleeve flatten, the
    kill switch, manual closes). A state entry with no position behind it used to send an
    "exit" order that opened a reverse position, or failed every cycle on names that cannot
    be shorted (LCID from 2026-07-22)."""
    kept: List[GapTrade] = []
    for t in trades:
        q = held.get(t.symbol.upper(), 0.0)
        same_side = q > 0 if t.side == "long" else q < 0
        if not same_side or int(abs(q)) == 0:
            print(
                f"  [{t.symbol}] state says {t.side} {t.qty} but the broker holds {q:+g}: "
                f"closed outside gap-fade, dropping it from state (no order sent)"
            )
            continue
        if abs(q) < t.qty:
            print(
                f"  [{t.symbol}] broker holds {abs(q):g} of the {t.qty} shares in state; tracking {int(abs(q))}"
            )
            t = replace(t, qty=int(abs(q)))
        kept.append(t)
    return kept


def _exit_fade(client: AlpacaRestClient, trade: GapTrade, reason: str, dry_run: bool) -> bool:
    """Close one fade; True when the trade should leave the state file.

    Live orders are sized from the broker's position, never from state alone."""
    if not dry_run:
        held = broker_positions(client)
        if held is None:
            print(f"  [{trade.symbol}] position not confirmed; no exit sent this cycle")
            return False
        live = reconcile_with_broker([trade], held)
        if not live:
            return True
        trade = live[0]
    order_side = "buy" if trade.side == "short" else "sell"
    print(f"  [{trade.symbol}] CLOSE {trade.side} ({reason}) qty={trade.qty}")
    if dry_run:
        print("    DRY RUN: order not sent")
        return True
    try:
        client.submit_order(
            trade.symbol,
            order_side,
            trade.qty,
            client_order_id=f"gap-exit-{int(_time.time())}-{trade.symbol}",
        )
        return True
    except Exception as exc:
        print(f"    ! exit failed: {exc}")
        return False


def manage_existing(
    client: AlpacaRestClient,
    trades: List[GapTrade],
    stop_loss_pct: float,
    take_profit_fill: float,
    max_hold_days: int,
    dry_run: bool,
) -> List[GapTrade]:
    """Process exits; return updated trade list (closed trades dropped)."""
    remaining: List[GapTrade] = []
    for t in trades:
        current = _last_price(client, t.symbol)
        if current is None:
            print(f"  [{t.symbol}] no recent trade — keeping open")
            remaining.append(t)
            continue
        # For a SHORT fade: profit when price falls back toward prev_close.
        # For a LONG  fade: profit when price rises back toward prev_close.
        if t.side == "short":
            adverse = (current - t.entry_price) / t.entry_price  # +ve = bad
            gap_remaining = (current - t.prev_close) / t.prev_close  # toward 0 = good
        else:
            adverse = (t.entry_price - current) / t.entry_price  # +ve = bad
            gap_remaining = (current - t.prev_close) / t.prev_close  # toward 0 = good

        original_gap_size = abs(t.gap_pct)
        remaining_gap_size = abs(gap_remaining)
        filled_fraction = (
            1.0 - (remaining_gap_size / original_gap_size) if original_gap_size else 0.0
        )
        age_days = trading_days_since(t.entry_date)

        print(
            f"  [{t.symbol}] {t.side} entry=${t.entry_price:.2f} now=${current:.2f} "
            f"adverse={adverse * 100:+.2f}% fill={filled_fraction * 100:.0f}% age={age_days}d"
        )

        # Stop loss
        if adverse >= stop_loss_pct:
            if _exit_fade(client, t, f"stop-loss adverse {adverse * 100:+.1f}%", dry_run):
                continue
        # Take profit on partial gap fill
        if filled_fraction >= take_profit_fill:
            if _exit_fade(client, t, f"take-profit fill {filled_fraction * 100:.0f}%", dry_run):
                continue
        # Max hold
        if age_days >= max_hold_days:
            if _exit_fade(client, t, f"max-hold {age_days}d", dry_run):
                continue
        remaining.append(t)
    return remaining


def open_new_fades(
    client: AlpacaRestClient,
    existing: List[GapTrade],
    watchlist: List[str],
    gap_threshold: float,
    notional: float,
    max_concurrent: int,
    dry_run: bool,
    close_shift_minutes: int = 0,
    skip_symbols: Optional[set] = None,
) -> List[GapTrade]:
    # Late-day cutoff: gap-fade holds for DAYS by design (max_hold_days), so a
    # trade opened near the close will definitely carry naked overnight. Refuse
    # new entries after the shared sleeve cutoff (moved earlier with an early
    # close: 12:00 on Dec 24). Existing fades still exit.
    if halt_flag.late_entry_blocked(close_shift_minutes=close_shift_minutes):
        print("  Late-day cutoff: not opening new gap fades.")
        return existing
    held_syms = {t.symbol for t in existing}
    skip_symbols = set(skip_symbols or ())
    if len(existing) >= max_concurrent:
        print(f"  Max concurrent ({max_concurrent}) reached, no new entries.")
        return existing
    gaps = detect_gaps(client, watchlist, gap_threshold)
    if not gaps:
        print(f"  No gaps >= {gap_threshold * 100:.1f}% detected in {len(watchlist)} symbols.")
        return existing
    print(f"  Detected {len(gaps)} gap(s):")
    # Rank by absolute gap size (take biggest first)
    gaps.sort(key=lambda g: -abs(g[1]))
    for sym, gap, _, _ in gaps:
        print(f"    {sym}: {gap * 100:+.2f}%")
    new = list(existing)
    for sym, gap, prev_close, current in gaps:
        if sym in held_syms:
            continue
        if sym in skip_symbols:
            # On Dec 21 GM was closed for profit and shorted again seconds later.
            print(f"  [{sym}] already traded today; no second fade")
            continue
        if len(new) >= max_concurrent:
            print(f"  Hit max concurrent ({max_concurrent}), stopping new entries.")
            break
        trade = _enter_fade(client, sym, gap, prev_close, current, notional, dry_run)
        if trade is not None:
            new.append(trade)
            held_syms.add(sym)
    return new


# ----------------------------------------------------------------- main
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Overnight gap fade strategy")
    p.add_argument("--notional", type=float, default=200.0, help="$ per trade (default 200)")
    p.add_argument(
        "--gap-threshold",
        type=float,
        default=0.05,
        help="Minimum |gap| to fade (default 0.05 = 5%%)",
    )
    p.add_argument(
        "--stop-loss-pct",
        type=float,
        default=0.03,
        help="Exit on adverse move >= this (default 0.03 = 3%%)",
    )
    p.add_argument(
        "--take-profit-fill",
        type=float,
        default=0.50,
        help="Exit when this fraction of gap has filled (default 0.50)",
    )
    p.add_argument(
        "--max-hold-days",
        type=int,
        default=3,
        help="Force-close after this many trading days (default 3)",
    )
    p.add_argument(
        "--max-concurrent",
        type=int,
        default=5,
        help="Max simultaneous open fade trades (default 5)",
    )
    p.add_argument(
        "--watchlist", type=str, default="", help="Comma list of symbols (overrides default)"
    )
    p.add_argument(
        "--poll-seconds", type=int, default=900, help="Seconds between polls (default 900 = 15min)"
    )
    p.add_argument(
        "--cycles", type=int, default=0, help="Stop after N cycles (0 = run until close)"
    )
    p.add_argument("--dry-run", action="store_true", help="Print plan, don't submit orders")
    p.add_argument("--no-wait", action="store_true", help="Run even if market closed")
    p.add_argument(
        "--open-delay",
        type=float,
        default=60.0,
        help="If started before the open, wait until this many seconds after it (default 60)",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    if args.watchlist:
        watchlist = [s.strip().upper() for s in args.watchlist.split(",") if s.strip()]
    else:
        watchlist = DEFAULT_WATCHLIST

    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed="iex",
    )
    if "paper" not in cfg.base_url.lower():
        raise SystemExit("REFUSING to run gap_fade on non-paper account.")
    client = AlpacaRestClient(cfg)

    print(
        f"Gap-fade config: watchlist={len(watchlist)} gap>={args.gap_threshold * 100:.1f}% "
        f"notional=${args.notional} max_concurrent={args.max_concurrent} "
        f"stop={args.stop_loss_pct * 100:.0f}% TP=fill {args.take_profit_fill * 100:.0f}% "
        f"max_hold={args.max_hold_days}d poll={args.poll_seconds}s dry_run={args.dry_run}"
    )

    # Today's hours from Alpaca's calendar, so a holiday is skipped and an early close
    # (13:00 on Dec 24) ends the loop; the fixed 09:30-16:00 window ran into the evening.
    day = trading_day(client, attempts=3, retry_wait=20)
    if day is None and not args.no_wait:
        print("Market closed today (weekend or holiday); gap-fade exiting.")
        return 0
    if day is not None:
        print(f"Trading day: {day.describe()}")
    # The autorun starts this around 09:16 ET; wait for the open instead of exiting for the day.
    if not args.no_wait and not wait_for_open(client, settle_seconds=args.open_delay):
        print("Market closed today; gap-fade exiting.")
        return 0

    cycle = 0
    while True:
        if not args.no_wait and not day.is_open():
            print(f"Market closed ({day.close:%H:%M} ET close); gap-fade exiting.")
            break

        # Book-wide kill switch: if the main session breached the daily loss
        # limit, flatten open fades and stop opening new ones for the day.
        halt = halt_flag.read_halt()
        if halt is not None:
            print(
                f"\n=== BOOK-WIDE HALT ({halt.get('reason', 'kill-switch')}); "
                f"flattening gap fades and stopping for the day ==="
            )
            trades = _load_state()
            for t in list(trades):
                _exit_fade(client, t, "book-wide-halt", args.dry_run)
            _save_state([])
            break

        print(
            f"\n=== gap-fade cycle @ {datetime.now(timezone.utc).astimezone().strftime('%H:%M:%S')} ==="
        )
        trades = _load_state()
        traded = _load_traded_today()
        # 0) Drop or shrink fades that something else already closed (see reconcile_with_broker)
        if trades and not args.dry_run:
            held = broker_positions(client)
            if held is not None:
                kept = reconcile_with_broker(trades, held)
                # Only today's: a position flattened last evening may gap again this morning.
                traded |= {t.symbol for t in trades if t.entry_date == today_et_str()} - {
                    t.symbol for t in kept
                }
                trades = kept
        # 1) Manage existing positions (exits)
        if trades:
            print(f"Managing {len(trades)} open fade(s):")
            remaining = manage_existing(
                client,
                trades,
                stop_loss_pct=args.stop_loss_pct,
                take_profit_fill=args.take_profit_fill,
                max_hold_days=args.max_hold_days,
                dry_run=args.dry_run,
            )
            traded |= {t.symbol for t in trades} - {t.symbol for t in remaining}
            trades = remaining
        # 2) Look for new entries
        print("Scanning for new gaps:")
        trades = open_new_fades(
            client,
            trades,
            watchlist,
            gap_threshold=args.gap_threshold,
            notional=args.notional,
            max_concurrent=args.max_concurrent,
            dry_run=args.dry_run,
            close_shift_minutes=day.close_shift_minutes if day is not None else 0,
            skip_symbols=traded,
        )
        traded |= {t.symbol for t in trades if t.entry_date == today_et_str()}
        _save_state(trades, traded)
        cycle += 1
        if args.cycles and cycle >= args.cycles:
            break
        _time.sleep(args.poll_seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
