#!/usr/bin/env python3
"""Intraday 5-min mean-reversion scalp loop.

Runs ALONGSIDE the main daily-bar pairs bot. Polls every 5 minutes on
5-min bars, looks for intraday spread z-score >= 2.0 dislocations, and
takes quick scalp trades (smaller size than the daily bot, max 60-min hold).

This file is intentionally self-contained so it can be launched as a
separate process from the daily autorun without touching the main bot's
state machine.

Quick start
-----------
    source .venv/bin/activate
    python3 scripts/intraday_scalp.py --dry-run
    python3 scripts/intraday_scalp.py --notional 100 --zscore 2.0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time as _time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Allow running from repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient
from src.live import halt_flag

ET = "America/New_York"
SELECTED_PAIRS_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "selected_pairs.json")


# ---------------------------------------------------------------- helpers
def load_pairs(default: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Load top pairs from config/selected_pairs.json, else use default."""
    if not os.path.exists(SELECTED_PAIRS_PATH):
        return default
    try:
        with open(SELECTED_PAIRS_PATH, "r") as f:
            data = json.load(f)
        pairs = [(p["symbol1"], p["symbol2"]) for p in data.get("pairs", [])]
        return pairs or default
    except Exception:
        return default


def now_et() -> datetime:
    return datetime.now(timezone.utc).astimezone(pd.Timestamp.now(tz=ET).tz)


def market_is_open() -> bool:
    et = pd.Timestamp.now(tz=ET)
    if et.weekday() >= 5:
        return False
    open_t = et.replace(hour=9, minute=30, second=0, microsecond=0)
    close_t = et.replace(hour=16, minute=0, second=0, microsecond=0)
    return open_t <= et <= close_t


@dataclass
class ScalpPosition:
    pair: Tuple[str, str]
    side: str  # "long_spread" = long sym1 / short sym2
    qty1: int
    qty2: int
    entry_z: float
    entry_time: datetime
    entry_price1: float
    entry_price2: float


# ---------------------------------------------------------------- scalp
class IntradayScalpBot:
    """5-min mean-reversion scalper over the rotated pair universe."""

    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        client: AlpacaRestClient,
        notional_per_leg: float = 100.0,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        max_hold_minutes: int = 60,
        bar_lookback: int = 48,  # 4 hours of 5-min bars
        min_bars_required: int = 24,  # need ≥2h of bars to compute z
        dry_run: bool = False,
    ):
        self.pairs = pairs
        self.client = client
        self.notional_per_leg = float(notional_per_leg)
        self.entry_z = float(entry_z)
        self.exit_z = float(exit_z)
        self.max_hold_minutes = int(max_hold_minutes)
        self.bar_lookback = int(bar_lookback)
        self.min_bars_required = int(min_bars_required)
        self.dry_run = bool(dry_run)
        self.positions: Dict[str, ScalpPosition] = {}  # key: "SYM1/SYM2"

    # ------------------------------------------------- data
    def _fetch_pair_frame(self, sym1: str, sym2: str) -> Optional[pd.DataFrame]:
        try:
            b1 = self.client.fetch_recent_bars(sym1, limit=self.bar_lookback, timeframe="5Min")
            b2 = self.client.fetch_recent_bars(sym2, limit=self.bar_lookback, timeframe="5Min")
        except Exception as exc:
            print(f"  [{sym1}/{sym2}] fetch failed: {exc}")
            return None
        if b1 is None or b2 is None or "close" not in b1 or "close" not in b2:
            return None
        f1 = b1[["timestamp", "close"]].rename(columns={"close": sym1}).set_index("timestamp")
        f2 = b2[["timestamp", "close"]].rename(columns={"close": sym2}).set_index("timestamp")
        frame = pd.concat([f1, f2], axis=1).dropna().sort_index()
        return frame if len(frame) >= self.min_bars_required else None

    @staticmethod
    def _intraday_zscore(frame: pd.DataFrame, sym1: str, sym2: str) -> Tuple[float, float, float]:
        """Return (current_z, hedge_ratio, current_spread).

        Hedge ratio is fit fresh on this intraday window (OLS sym1 ~ sym2).
        z is normalized over the WHOLE window's spread distribution.
        """
        x = frame[sym2].values.astype(float)
        y = frame[sym1].values.astype(float)
        # Simple OLS slope (no intercept-only fallback if std == 0)
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        denom = float((x_centered**2).sum())
        if denom == 0:
            return 0.0, 1.0, 0.0
        beta = float((x_centered * y_centered).sum() / denom)
        spread = y - beta * x
        mu, sigma = float(spread.mean()), float(spread.std())
        if sigma == 0:
            return 0.0, beta, float(spread[-1] - mu)
        z = float((spread[-1] - mu) / sigma)
        return z, beta, float(spread[-1] - mu)

    # ------------------------------------------------- trading
    def _live_prices(self, sym1: str, sym2: str) -> Optional[Tuple[float, float]]:
        q1 = self.client.fetch_latest_quote(sym1)
        q2 = self.client.fetch_latest_quote(sym2)
        if not q1 or not q2:
            return None
        p1 = (q1["bid"] + q1["ask"]) / 2.0
        p2 = (q2["bid"] + q2["ask"]) / 2.0
        if p1 <= 0 or p2 <= 0:
            return None
        return p1, p2

    def _scalp_key(self, sym1: str, sym2: str) -> str:
        return f"{sym1}/{sym2}"

    def _open_scalp(self, sym1: str, sym2: str, z: float, beta: float) -> None:
        # Late-day cutoff: don't open new scalps too close to the close — they
        # rarely have time to mean-revert and turn into overnight risk if the
        # EOD flatten misses them. Exits are unaffected.
        if halt_flag.late_entry_blocked():
            return
        prices = self._live_prices(sym1, sym2)
        if prices is None:
            print(f"  [{sym1}/{sym2}] no live quote, skipping entry")
            return
        p1, p2 = prices
        # Size leg1 to roughly notional_per_leg; size leg2 as beta-weighted
        # hedge of leg1 (proper cointegration hedge: 1 share sym1 ~ beta sym2).
        qty1 = max(1, int(self.notional_per_leg / p1))
        qty2 = max(1, int(qty1 * abs(beta)))
        gross = qty1 * p1 + qty2 * p2
        # Cap gross exposure so a wild intraday beta can't blow up sizing.
        max_gross = self.notional_per_leg * 4.0  # e.g. $400 for $100/leg config
        if gross > max_gross:
            shrink = max_gross / gross
            qty1 = max(1, int(qty1 * shrink))
            qty2 = max(1, int(qty2 * shrink))
            gross = qty1 * p1 + qty2 * p2
        # z > 0 -> spread above mean -> sym1 expensive -> SHORT spread
        # z < 0 -> spread below mean -> sym1 cheap    -> LONG spread
        if z > 0:
            side = "short_spread"
            side1, side2 = "sell", "buy"
        else:
            side = "long_spread"
            side1, side2 = "buy", "sell"

        tag = f"scalp-{int(_time.time())}"
        print(
            f"  [{sym1}/{sym2}] OPEN {side}: z={z:+.2f} beta={beta:.2f} "
            f"qty {sym1}={qty1} {sym2}={qty2} (~${gross:,.0f} gross)"
        )
        if self.dry_run:
            print("    DRY RUN: orders not sent")
        else:
            try:
                self.client.submit_order(sym1, side1, qty1, client_order_id=f"{tag}-{sym1}")
                self.client.submit_order(sym2, side2, qty2, client_order_id=f"{tag}-{sym2}")
            except Exception as exc:
                print(f"    ! order failed: {exc}")
                return
        self.positions[self._scalp_key(sym1, sym2)] = ScalpPosition(
            pair=(sym1, sym2),
            side=side,
            qty1=qty1,
            qty2=qty2,
            entry_z=z,
            entry_time=datetime.now(timezone.utc),
            entry_price1=p1,
            entry_price2=p2,
        )

    def _close_scalp(self, pos: ScalpPosition, reason: str) -> None:
        sym1, sym2 = pos.pair
        # Flip sides to flatten
        if pos.side == "short_spread":
            side1, side2 = "buy", "sell"
        else:
            side1, side2 = "sell", "buy"
        print(f"  [{sym1}/{sym2}] CLOSE {pos.side} ({reason})")
        if self.dry_run:
            print("    DRY RUN: orders not sent")
        else:
            try:
                self.client.submit_order(
                    sym1, side1, pos.qty1, client_order_id=f"scalp-exit-{int(_time.time())}-{sym1}"
                )
                self.client.submit_order(
                    sym2, side2, pos.qty2, client_order_id=f"scalp-exit-{int(_time.time())}-{sym2}"
                )
            except Exception as exc:
                print(f"    ! close failed: {exc}")
                return
        del self.positions[self._scalp_key(sym1, sym2)]

    # ------------------------------------------------- loop
    def _process_pair(self, sym1: str, sym2: str) -> None:
        frame = self._fetch_pair_frame(sym1, sym2)
        if frame is None:
            return
        z, beta, _ = self._intraday_zscore(frame, sym1, sym2)
        key = self._scalp_key(sym1, sym2)
        held = self.positions.get(key)

        if held is not None:
            age_min = (datetime.now(timezone.utc) - held.entry_time).total_seconds() / 60.0
            # Exit conditions: z reverts to band OR max hold elapsed OR
            # z extended further than 3.5 (stop)
            if abs(z) <= self.exit_z:
                self._close_scalp(held, f"mean-revert z={z:+.2f}")
                return
            if age_min >= self.max_hold_minutes:
                self._close_scalp(held, f"max-hold {age_min:.0f}min z={z:+.2f}")
                return
            if abs(z) >= 3.5 and (
                (held.side == "short_spread" and z > held.entry_z)
                or (held.side == "long_spread" and z < held.entry_z)
            ):
                self._close_scalp(held, f"stop-out z={z:+.2f}")
                return
            print(f"  [{sym1}/{sym2}] hold {held.side} z={z:+.2f} age={age_min:.0f}m")
            return

        # No position -> check for entry
        if abs(z) >= self.entry_z:
            self._open_scalp(sym1, sym2, z, beta)
        else:
            print(f"  [{sym1}/{sym2}] z={z:+.2f} (flat, gate {self.entry_z})")

    def run_cycle(self) -> None:
        print(
            f"\n=== scalp cycle @ {datetime.now(timezone.utc).astimezone().strftime('%H:%M:%S')} "
            f"(open={len(self.positions)}) ==="
        )
        for sym1, sym2 in self.pairs:
            try:
                self._process_pair(sym1, sym2)
            except Exception as exc:
                print(f"  [{sym1}/{sym2}] cycle error: {exc}")

    def flatten_all(self) -> None:
        """Close every scalp position (used at EOD)."""
        for key in list(self.positions.keys()):
            self._close_scalp(self.positions[key], "EOD-flatten")


# ---------------------------------------------------------------- main
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-min intraday mean-reversion scalp loop")
    p.add_argument(
        "--notional", type=float, default=100.0, help="$ per leg per scalp (default 100)"
    )
    p.add_argument("--zscore", type=float, default=2.0, help="entry |z| threshold (default 2.0)")
    p.add_argument("--exit-z", type=float, default=0.5, help="exit |z| threshold (default 0.5)")
    p.add_argument(
        "--max-hold-min", type=int, default=60, help="max hold per scalp in minutes (default 60)"
    )
    p.add_argument(
        "--bar-lookback",
        type=int,
        default=48,
        help="number of 5-min bars to compute spread (default 48 = 4h)",
    )
    p.add_argument(
        "--poll-seconds", type=int, default=300, help="seconds between polls (default 300)"
    )
    p.add_argument("--dry-run", action="store_true", help="log signals, don't submit orders")
    p.add_argument(
        "--pairs",
        type=str,
        default="",
        help="comma list 'SYM1/SYM2,...' (overrides selected_pairs.json)",
    )
    p.add_argument(
        "--flatten-by",
        type=str,
        default="15:50",
        help="ET time to start force-flattening scalps before close (HH:MM)",
    )
    p.add_argument("--no-wait", action="store_true", help="run even if market is closed")
    p.add_argument(
        "--cycles", type=int, default=0, help="stop after N cycles (0 = run until close)"
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    if args.pairs:
        pairs = []
        for token in args.pairs.split(","):
            token = token.strip()
            if "/" in token:
                a, b = token.split("/", 1)
                pairs.append((a.strip().upper(), b.strip().upper()))
    else:
        pairs = load_pairs(default=[("NVDA", "AMD"), ("JNJ", "PFE")])
    if not pairs:
        print("No pairs to scalp. Run scripts/scan_universe.py first.")
        return 1

    print(
        f"Intraday scalp config: notional=${args.notional}/leg | entry|z|>={args.zscore} | "
        f"exit|z|<={args.exit_z} | max_hold={args.max_hold_min}m | poll={args.poll_seconds}s | "
        f"pairs={len(pairs)} | dry_run={args.dry_run}"
    )

    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed="iex",
    )
    if "paper" not in cfg.base_url.lower():
        raise SystemExit(
            "REFUSING to run scalp on non-paper account! Set ALPACA_BASE_URL to paper."
        )
    client = AlpacaRestClient(cfg)
    bot = IntradayScalpBot(
        pairs=pairs,
        client=client,
        notional_per_leg=args.notional,
        entry_z=args.zscore,
        exit_z=args.exit_z,
        max_hold_minutes=args.max_hold_min,
        bar_lookback=args.bar_lookback,
        dry_run=args.dry_run,
    )

    flatten_hh, flatten_mm = (int(x) for x in args.flatten_by.split(":"))
    cycle = 0
    while True:
        if not args.no_wait and not market_is_open():
            print("Market closed; exiting scalp loop.")
            break

        # Book-wide kill switch: if the main session breached the daily loss
        # limit, every sleeve flattens and stops opening new scalps for the day.
        halt = halt_flag.read_halt()
        if halt is not None:
            print(
                f"\n=== BOOK-WIDE HALT ({halt.get('reason', 'kill-switch')}); "
                f"flattening scalps and stopping for the day ==="
            )
            if bot.positions:
                bot.flatten_all()
            break

        et = pd.Timestamp.now(tz=ET)
        # Force-flatten window before close (skip in --no-wait test mode)
        if not args.no_wait and (
            et.hour > flatten_hh or (et.hour == flatten_hh and et.minute >= flatten_mm)
        ):
            if bot.positions:
                print(f"\n=== EOD flatten window ({args.flatten_by} ET) ===")
                bot.flatten_all()
            # After flatten, exit if market past close
            if et.hour >= 16:
                break

        bot.run_cycle()
        cycle += 1
        if args.cycles and cycle >= args.cycles:
            break
        _time.sleep(args.poll_seconds)

    return 0


if __name__ == "__main__":
    sys.exit(main())
