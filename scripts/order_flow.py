#!/usr/bin/env python3
"""Order-flow / tape-reading strategy (Tier-3, WebSocket).

Streams the live trade + quote tape from Alpaca's market-data WebSocket
(IEX feed on the free tier), classifies each print as buyer- or
seller-initiated (Lee-Ready rule), and detects institutional BLOCK trades
(unusually large prints). When a large buyer lifts the offer, we follow
LONG for a short window; when a large seller hits the bid, we follow
SHORT. Positions are flattened after ``--hold-seconds`` (1-5 min).

Architecture note
-----------------
This is the project's first WebSocket-driven strategy. Market data flows
over an async websocket; order submission goes through the existing REST
client (run in a thread executor so it never blocks the stream).

Quick start
-----------
    source .venv/bin/activate
    python3 scripts/order_flow.py --dry-run --symbols AAPL,MSFT,TSLA --run-seconds 60
    python3 scripts/order_flow.py --notional 150 --hold-seconds 120
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Deque, Dict, List, Optional, Tuple

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import websockets
except ImportError:  # pragma: no cover
    print("ERROR: `websockets` not installed. Run: pip install websockets")
    sys.exit(1)

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient
from src.live import halt_flag

ET = "America/New_York"

# Default liquid mega-caps (high IEX print volume so blocks are detectable).
DEFAULT_SYMBOLS: List[str] = [
    "AAPL", "MSFT", "AMZN", "TSLA", "NVDA", "META", "GOOGL", "AMD", "NFLX",
]  # fmt: skip


# ----------------------------------------------------------------- state
@dataclass
class FollowPosition:
    symbol: str
    side: str  # "long" (followed a buyer) / "short" (followed a seller)
    qty: int
    entry_price: float
    entry_ts: float  # epoch seconds
    exit_ts: float  # epoch seconds (entry + hold window)
    trigger_notional: float


@dataclass
class SymbolTape:
    """Rolling per-symbol state for block detection + quote tracking."""

    bid: float = 0.0
    ask: float = 0.0
    recent_sizes: Deque[int] = field(default_factory=lambda: deque(maxlen=200))
    last_follow_ts: float = 0.0  # for cooldown


# ----------------------------------------------------------------- helpers
def market_is_open() -> bool:
    et = pd.Timestamp.now(tz=ET)
    if et.weekday() >= 5:
        return False
    open_t = et.replace(hour=9, minute=30, second=0, microsecond=0)
    close_t = et.replace(hour=16, minute=0, second=0, microsecond=0)
    return open_t <= et <= close_t


def near_close(buffer_minutes: int = 10) -> bool:
    et = pd.Timestamp.now(tz=ET)
    close_t = et.replace(hour=16, minute=0, second=0, microsecond=0)
    return et >= (close_t - pd.Timedelta(minutes=buffer_minutes))


def classify_trade(price: float, bid: float, ask: float) -> str:
    """Lee-Ready trade-sign classification. Returns 'buy'|'sell'|'neutral'."""
    if bid <= 0 or ask <= 0 or ask < bid:
        return "neutral"
    mid = (bid + ask) / 2.0
    if price >= ask:
        return "buy"
    if price <= bid:
        return "sell"
    if price > mid:
        return "buy"
    if price < mid:
        return "sell"
    return "neutral"


# ----------------------------------------------------------------- bot
class OrderFlowBot:
    def __init__(
        self,
        symbols: List[str],
        client: AlpacaRestClient,
        feed: str = "iex",
        notional: float = 150.0,
        hold_seconds: int = 120,
        min_block_notional: float = 25_000.0,
        size_percentile_mult: float = 3.0,
        cooldown_seconds: int = 60,
        max_concurrent: int = 4,
        max_trades_per_day: int = 40,
        stop_loss_pct: float = 0.01,
        take_profit_pct: float = 0.015,
        dry_run: bool = False,
    ):
        self.symbols = symbols
        self.client = client
        self.feed = feed
        self.notional = float(notional)
        self.hold_seconds = int(hold_seconds)
        self.min_block_notional = float(min_block_notional)
        self.size_percentile_mult = float(size_percentile_mult)
        self.cooldown_seconds = int(cooldown_seconds)
        self.max_concurrent = int(max_concurrent)
        self.max_trades_per_day = int(max_trades_per_day)
        self.stop_loss_pct = float(stop_loss_pct)
        self.take_profit_pct = float(take_profit_pct)
        self.dry_run = bool(dry_run)

        self.tape: Dict[str, SymbolTape] = {s: SymbolTape() for s in symbols}
        self.open_follows: Dict[str, FollowPosition] = {}
        self.trades_today = 0
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop = False

    # --------------------------------------------------- block detection
    def _is_block(self, sym: str, size: int, price: float) -> bool:
        notional = size * price
        if notional < self.min_block_notional:
            return False
        tp = self.tape[sym]
        sizes = tp.recent_sizes
        if len(sizes) >= 30:
            arr = sorted(sizes)
            p90 = arr[int(len(arr) * 0.90)]
            baseline = max(p90, 1)
            if size < baseline * self.size_percentile_mult:
                return False
        return True

    # --------------------------------------------------- order helpers
    def _submit(self, symbol: str, side: str, qty: int, tag: str) -> bool:
        if self.dry_run:
            print(f"    DRY RUN: {side} {qty} {symbol}")
            return True
        try:
            self.client.submit_order(
                symbol,
                side,
                qty,
                client_order_id=f"{tag}-{int(time.time() * 1000)}",
            )
            return True
        except Exception as exc:
            print(f"    ! order failed ({symbol} {side} {qty}): {exc}")
            return False

    async def _submit_async(self, symbol: str, side: str, qty: int, tag: str) -> bool:
        return await self._loop.run_in_executor(None, self._submit, symbol, side, qty, tag)

    # --------------------------------------------------- entry / exit
    async def _maybe_follow(self, sym: str, sign: str, price: float, size: int) -> None:
        now = time.time()
        tp = self.tape[sym]
        if sign not in ("buy", "sell"):
            return
        # Book-wide kill switch: stop opening new follows once the main session
        # has breached the daily loss limit (shared halt flag).
        if halt_flag.is_halted():
            return
        # Late-day cutoff: order-flow follows are single-name directional bets
        # with no hedge — don't open them close to the bell.
        if halt_flag.late_entry_blocked():
            return
        if sym in self.open_follows:
            return  # already following this symbol
        if now - tp.last_follow_ts < self.cooldown_seconds:
            return
        if len(self.open_follows) >= self.max_concurrent:
            return
        if self.trades_today >= self.max_trades_per_day:
            return
        if price <= 0:
            return

        side = "long" if sign == "buy" else "short"
        order_side = "buy" if side == "long" else "sell"
        qty = max(1, int(self.notional / price))
        notional = size * price
        print(
            f"  [{sym}] BLOCK {sign.upper()} {size}@${price:.2f} (${notional:,.0f}) "
            f"-> FOLLOW {side} x{qty}"
        )
        ok = await self._submit_async(sym, order_side, qty, tag=f"flow-{side}")
        if not ok:
            return
        tp.last_follow_ts = now
        self.trades_today += 1
        self.open_follows[sym] = FollowPosition(
            symbol=sym,
            side=side,
            qty=qty,
            entry_price=price,
            entry_ts=now,
            exit_ts=now + self.hold_seconds,
            trigger_notional=notional,
        )

    async def _close_follow(self, pos: FollowPosition, reason: str) -> None:
        order_side = "sell" if pos.side == "long" else "buy"
        print(f"  [{pos.symbol}] EXIT {pos.side} x{pos.qty} ({reason})")
        await self._submit_async(pos.symbol, order_side, pos.qty, tag=f"flow-exit")
        self.open_follows.pop(pos.symbol, None)

    async def _manage_exits(self) -> None:
        """Background task: time/stop/profit exits + EOD flatten."""
        while not self._stop:
            now = time.time()
            for sym in list(self.open_follows.keys()):
                pos = self.open_follows.get(sym)
                if pos is None:
                    continue
                tp = self.tape[sym]
                mid = (tp.bid + tp.ask) / 2.0 if (tp.bid > 0 and tp.ask > 0) else pos.entry_price
                # P&L fraction in the position's favor
                if pos.side == "long":
                    pnl_frac = (mid - pos.entry_price) / pos.entry_price
                else:
                    pnl_frac = (pos.entry_price - mid) / pos.entry_price

                if pnl_frac <= -self.stop_loss_pct:
                    await self._close_follow(pos, f"stop {pnl_frac * 100:+.2f}%")
                elif pnl_frac >= self.take_profit_pct:
                    await self._close_follow(pos, f"take-profit {pnl_frac * 100:+.2f}%")
                elif now >= pos.exit_ts:
                    await self._close_follow(pos, f"time {self.hold_seconds}s")

            if near_close(buffer_minutes=5) and self.open_follows:
                print("  [EOD] flattening all order-flow follows")
                for sym in list(self.open_follows.keys()):
                    await self._close_follow(self.open_follows[sym], "EOD")

            # Book-wide kill switch: flatten and shut the stream down for the day.
            if halt_flag.is_halted():
                reason = halt_flag.halt_reason() or "kill-switch"
                print(
                    f"  [HALT] book-wide halt ({reason}); flattening order-flow follows and stopping"
                )
                for sym in list(self.open_follows.keys()):
                    await self._close_follow(self.open_follows[sym], "book-wide-halt")
                self._stop = True
                break
            await asyncio.sleep(1.0)

    # --------------------------------------------------- message handling
    async def _handle_message(self, msg: dict) -> None:
        mtype = msg.get("T")
        sym = msg.get("S")
        if sym not in self.tape:
            return
        if mtype == "q":  # quote
            bid = float(msg.get("bp", 0) or 0)
            ask = float(msg.get("ap", 0) or 0)
            if bid > 0:
                self.tape[sym].bid = bid
            if ask > 0:
                self.tape[sym].ask = ask
        elif mtype == "t":  # trade
            price = float(msg.get("p", 0) or 0)
            size = int(msg.get("s", 0) or 0)
            if price <= 0 or size <= 0:
                return
            tp = self.tape[sym]
            tp.recent_sizes.append(size)
            if self._is_block(sym, size, price):
                sign = classify_trade(price, tp.bid, tp.ask)
                await self._maybe_follow(sym, sign, price, size)

    # --------------------------------------------------- run loop
    async def run(self, run_seconds: int = 0) -> None:
        self._loop = asyncio.get_event_loop()
        url = f"wss://stream.data.alpaca.markets/v2/{self.feed}"
        start = time.time()
        exit_task = asyncio.create_task(self._manage_exits())
        try:
            while not self._stop:
                try:
                    async with websockets.connect(url, ping_interval=20, max_size=2**22) as ws:
                        # Auth
                        await ws.send(
                            json.dumps(
                                {
                                    "action": "auth",
                                    "key": self.client.config.api_key,
                                    "secret": self.client.config.api_secret,
                                }
                            )
                        )
                        # Subscribe to trades + quotes
                        await ws.send(
                            json.dumps(
                                {
                                    "action": "subscribe",
                                    "trades": self.symbols,
                                    "quotes": self.symbols,
                                }
                            )
                        )
                        print(f"Connected to {url}; streaming {len(self.symbols)} symbols.")
                        async for raw in ws:
                            for msg in json.loads(raw):
                                await self._handle_message(msg)
                            if run_seconds and (time.time() - start) >= run_seconds:
                                print("Run window elapsed; shutting down.")
                                self._stop = True
                                break
                            if not market_is_open() and not run_seconds:
                                print("Market closed; shutting down stream.")
                                self._stop = True
                                break
                except (websockets.ConnectionClosed, OSError) as exc:
                    if self._stop:
                        break
                    print(f"  stream disconnected ({exc}); reconnecting in 3s...")
                    await asyncio.sleep(3)
        finally:
            self._stop = True
            # Flatten anything still open
            for sym in list(self.open_follows.keys()):
                await self._close_follow(self.open_follows[sym], "shutdown")
            exit_task.cancel()
            try:
                await exit_task
            except asyncio.CancelledError:
                pass
            print(f"Order-flow session done. Trades taken today: {self.trades_today}")


# ----------------------------------------------------------------- main
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WebSocket order-flow / tape-reading strategy")
    p.add_argument("--symbols", type=str, default="", help="Comma list (default 9 mega-caps)")
    p.add_argument("--notional", type=float, default=150.0, help="$ per follow (default 150)")
    p.add_argument("--hold-seconds", type=int, default=120, help="Follow hold window (default 120)")
    p.add_argument(
        "--min-block-notional",
        type=float,
        default=25_000.0,
        help="Min $ notional for a print to count as a block (default 25k)",
    )
    p.add_argument(
        "--size-mult",
        type=float,
        default=3.0,
        help="Block size must exceed this * 90th-pct recent size (default 3.0)",
    )
    p.add_argument("--cooldown-seconds", type=int, default=60, help="Per-symbol re-entry cooldown")
    p.add_argument("--max-concurrent", type=int, default=4, help="Max simultaneous follows")
    p.add_argument("--max-trades-per-day", type=int, default=40)
    p.add_argument("--stop-loss-pct", type=float, default=0.01, help="Adverse stop (default 1%%)")
    p.add_argument(
        "--take-profit-pct", type=float, default=0.015, help="Profit target (default 1.5%%)"
    )
    p.add_argument(
        "--run-seconds",
        type=int,
        default=0,
        help="Stop after N seconds (0 = until market close); useful for testing",
    )
    p.add_argument("--dry-run", action="store_true", help="Log signals, don't submit orders")
    p.add_argument("--no-wait", action="store_true", help="Run even if market closed (test)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    symbols = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else DEFAULT_SYMBOLS
    )

    if not args.no_wait and not args.run_seconds and not market_is_open():
        print("Market closed; order-flow needs a live tape. Exiting.")
        return 0

    feed = os.environ.get("ALPACA_FEED", "iex")
    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed=feed,
    )
    if "paper" not in cfg.base_url.lower():
        raise SystemExit("REFUSING to run order-flow on non-paper account.")
    client = AlpacaRestClient(cfg)

    print(
        f"Order-flow config: symbols={len(symbols)} feed={feed} notional=${args.notional} "
        f"hold={args.hold_seconds}s block>=${args.min_block_notional:,.0f} "
        f"size_mult={args.size_mult} max_concurrent={args.max_concurrent} dry_run={args.dry_run}"
    )

    bot = OrderFlowBot(
        symbols=symbols,
        client=client,
        feed=feed,
        notional=args.notional,
        hold_seconds=args.hold_seconds,
        min_block_notional=args.min_block_notional,
        size_percentile_mult=args.size_mult,
        cooldown_seconds=args.cooldown_seconds,
        max_concurrent=args.max_concurrent,
        max_trades_per_day=args.max_trades_per_day,
        stop_loss_pct=args.stop_loss_pct,
        take_profit_pct=args.take_profit_pct,
        dry_run=args.dry_run,
    )
    try:
        asyncio.run(bot.run(run_seconds=args.run_seconds))
    except KeyboardInterrupt:
        print("\nInterrupted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
