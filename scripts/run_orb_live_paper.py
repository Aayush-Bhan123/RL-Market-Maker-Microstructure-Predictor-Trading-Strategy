#!/usr/bin/env python3
"""Paper-trade the Nasdaq RTH opening-range breakout (ORB) on MNQ/NQ at IBKR.

Same rules as tradingview/nasdaq_rth_orb.pine and the research backtest
(scripts/research/futures_orb_vwap_backtest.py, strategy rth_orb):
  - opening range = high/low of the 1-minute bars that start 09:30-09:44 ET
    (the day is skipped if there are fewer than 3 such bars)
  - from 09:45 ET: a buy stop at the range high and a sell stop at the range
    low, each with a stop-loss 0.4% from the range level and a 1.5R target
  - the first breakout wins: when one entry fills, the other is cancelled
  - one trade per day; flat by 15:45 ET (15 minutes before an early close)
  - needs real-time CME data: if IBKR's newest bar is more than 2 minutes old
    when the orders are due (delayed data runs ~10 min late), the day is
    skipped rather than traded on a partial or stale range

Paper accounts only (see src/live/ibkr_futures.py). Start it once per trading
day before 09:45 ET and leave it running; it exits when the day is done:

    caffeinate -i .venv/bin/python scripts/run_orb_live_paper.py

deploy/com.aayush.futures-orb-paper.plist starts it at 09:25 on weekdays.

Other modes:
    --check        connect, verify the paper account, show the contract, today's
                   session times, real-time data status and the latest bars,
                   then exit (safe any time; places nothing)
    --dry-run      run the day's logic but only log the orders it would place
    --flatten-now  cancel this contract's working orders, close the position, exit

Restarting during the day is safe: it resumes from
data/strategy_state/futures_orb_state.json and the orders and fills at IBKR.
Logs: data/live_sessions/futures_orb_session_<date>.jsonl, and one row per day
in data/live_sessions/futures_orb_paper_trades.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time as _time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.live.ibkr_futures import (  # noqa: E402
    FillView,
    IBKRConfig,
    IBKRFuturesClient,
    NotPaperAccountError,
    OrderView,
    round_to_tick,
)

ET = ZoneInfo("America/New_York")
SESSION_DIR = ROOT / "data" / "live_sessions"
STATE_PATH = ROOT / "data" / "strategy_state" / "futures_orb_state.json"
TRADES_CSV = SESSION_DIR / "futures_orb_paper_trades.csv"

CSV_COLUMNS = [
    "date",
    "contract",
    "status",
    "reason",
    "range_high",
    "range_low",
    "or_bars",
    "side",
    "entry_level",
    "entry_fill",
    "entry_slippage_ticks",
    "exit_fill",
    "exit_reason",
    "qty",
    "gross_usd",
    "commission_usd",
    "net_usd",
]


@dataclass
class OrbParams:
    symbol: str = "MNQ"
    qty: int = 1
    or_start: dtime = dtime(9, 30)
    or_minutes: int = 15
    flatten_time: dtime = dtime(15, 45)
    flatten_before_close_min: int = 15
    stop_pct: float = 0.004
    target_r: float = 1.5
    min_or_bars: int = 3  # backtest skips days with fewer opening-range bars
    place_delay_s: int = 5  # let IBKR finish the 09:44 bar before reading it
    bar_wait_s: int = 120  # how long after 09:45 to wait for that bar
    max_bar_lag_s: int = 120  # newest bar older than this: the feed is behind (e.g. delayed data)
    protect_grace_s: int = 10  # position with no working stop for this long -> repair
    settle_s: int = 3  # position updates can trail fills by a moment
    snapshot_every_s: int = 300


@dataclass
class SessionTimes:
    day: date
    or_start: datetime
    or_end: datetime
    place_after: datetime
    flatten_at: datetime
    session_end: Optional[datetime] = None
    note: str = ""


@dataclass
class DayState:
    day: str
    contract: str = ""
    con_id: int = 0
    status: str = "waiting"  # waiting | armed | in_trade | done | skipped
    reason: str = ""
    range_high: Optional[float] = None
    range_low: Optional[float] = None
    or_bars: int = 0
    levels: Dict[str, float] = field(default_factory=dict)
    orders_placed_at: Optional[str] = None
    entry_side: Optional[str] = None  # LONG | SHORT
    entry_price: Optional[float] = None
    entry_seen_at: Optional[str] = None
    both_sides_filled: bool = False
    repairs: int = 0
    flattened: bool = False
    summary_written: bool = False


def build_session_times(
    day: date,
    sessions: Optional[Sequence[Tuple[datetime, datetime]]],
    params: OrbParams,
) -> Optional[SessionTimes]:
    """Today's ORB timetable, or None if there is no regular session today.

    `sessions` are IBKR liquid-hours sessions; None means IBKR did not supply
    them, in which case weekdays are assumed to be normal days.
    """
    or_start = datetime.combine(day, params.or_start, tzinfo=ET)
    or_end = or_start + timedelta(minutes=params.or_minutes)
    flatten_at = datetime.combine(day, params.flatten_time, tzinfo=ET)
    session_end = None
    note = ""
    if sessions is None:
        if day.weekday() >= 5:
            return None
        note = "IBKR did not supply session hours; assuming a normal 09:30-16:00 ET day"
    else:
        covering = [(s, e) for s, e in sessions if s <= or_start < e]
        if not covering:
            return None
        session_end = max(e for _, e in covering).astimezone(ET)
        early = session_end - timedelta(minutes=params.flatten_before_close_min)
        if early < flatten_at:
            flatten_at = early
            note = f"early close at {session_end:%H:%M} ET"
    if flatten_at <= or_end:
        return None
    return SessionTimes(
        day=day,
        or_start=or_start,
        or_end=or_end,
        place_after=or_end + timedelta(seconds=params.place_delay_s),
        flatten_at=flatten_at,
        session_end=session_end,
        note=note,
    )


def compute_levels(
    range_high: float, range_low: float, stop_pct: float, target_r: float, tick: float
) -> Dict[str, float]:
    """Entry/stop/target prices for both sides, on the tick grid (same formulas as the Pine)."""

    def rt(price: float) -> float:
        return round_to_tick(price, tick)

    levels = {
        "long_entry": rt(range_high),
        "long_stop": rt(range_high * (1.0 - stop_pct)),
        "long_target": rt(range_high * (1.0 + stop_pct * target_r)),
        "short_entry": rt(range_low),
        "short_stop": rt(range_low * (1.0 + stop_pct)),
        "short_target": rt(range_low * (1.0 - stop_pct * target_r)),
    }
    if not (levels["long_stop"] < levels["long_entry"] < levels["long_target"]):
        raise ValueError(f"bad long levels {levels}")
    if not (levels["short_target"] < levels["short_entry"] < levels["short_stop"]):
        raise ValueError(f"bad short levels {levels}")
    return levels


class OrbRunner:
    """One trading day of the ORB for one contract."""

    def __init__(
        self,
        client: Any,
        contract: Any,
        times: Optional[SessionTimes],
        params: OrbParams,
        tick: float,
        multiplier: float,
        *,
        clock: Optional[Callable[[], datetime]] = None,
        state_path: Path = STATE_PATH,
        session_dir: Path = SESSION_DIR,
        trades_csv: Path = TRADES_CSV,
        dry_run: bool = False,
        echo: bool = True,
    ):
        self.client = client
        self.contract = contract
        self.times = times
        self.params = params
        self.tick = tick
        self.multiplier = multiplier
        self.clock = clock or (lambda: datetime.now(ET))
        self.state_path = state_path
        self.session_dir = session_dir
        self.trades_csv = trades_csv
        self.dry_run = dry_run
        self.echo = echo
        self.day = times.day if times else self.clock().date()
        self.prefix = f"ORB-{params.symbol}-{self.day:%Y%m%d}"
        kind = "dryrun" if dry_run else "session"
        self.log_path = session_dir / f"futures_orb_{kind}_{self.day.isoformat()}.jsonl"
        self.state = self._load_state()
        self.finished = False
        self._seen_execs: set = set()
        self._unprotected_since: Optional[datetime] = None
        self._last_snapshot: Optional[datetime] = None
        self._waiting_logged = False
        self._last_bars_request: Optional[datetime] = None
        self._stray_position_logged = False
        self._flatten_sent: Optional[Tuple[datetime, int]] = None  # (when, position it closed)
        self._last_logged: Dict[Any, float] = {}
        client.on_fill(self._on_fill)
        client.on_error(self._on_error)

    # -- helpers ----------------------------------------------------------------
    @property
    def contract_name(self) -> str:
        return getattr(self.contract, "localSymbol", "") or self.params.symbol

    def ref(self, side: str) -> str:
        return f"{self.prefix}-{side}"

    def _side_of(self, ref: str) -> Optional[str]:
        for side in ("LONG", "SHORT"):
            if ref.startswith(f"{self.prefix}-{side}-"):
                return side
        return None

    def _mine(self) -> List[OrderView]:
        return self.client.orders_with_prefix(self.contract, self.prefix + "-")

    def _fills(self) -> List[FillView]:
        return self.client.fills_with_prefix(self.contract, self.prefix + "-")

    def _net_filled(self) -> float:
        """Today's position from this runner's own fills. IBKR reports fills before it
        updates the position, so this is the cross-check for a lagging position report."""
        return sum(f.qty if f.action == "BUY" else -f.qty for f in self._fills())

    def log(self, event: str, **fields: Any) -> None:
        now = self.clock()
        record = {
            "ts": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
            "ts_et": now.strftime("%H:%M:%S"),
            "event": event,
            **fields,
        }
        self.session_dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        if self.echo:
            detail = " ".join(f"{k}={v}" for k, v in fields.items())
            print(f"[{record['ts_et']} ET] {event} {detail}".rstrip(), flush=True)

    def _log_limited(self, key: Any, event: str, every_s: float = 60.0, **fields: Any) -> None:
        now = _time.monotonic()
        if now - self._last_logged.get(key, -1e9) >= every_s:
            self._last_logged[key] = now
            self.log(event, **fields)

    def log_exception(self, exc: BaseException) -> None:
        self._log_limited(
            ("exc", repr(exc)),
            "cycle_error",
            error=repr(exc),
            trace=traceback.format_exc(limit=4),
        )

    def _load_state(self) -> DayState:
        fresh = DayState(
            day=self.day.isoformat(),
            contract=self.contract_name,
            con_id=int(getattr(self.contract, "conId", 0) or 0),
        )
        if self.dry_run:
            return fresh
        try:
            data = json.loads(self.state_path.read_text())
        except FileNotFoundError:
            return fresh
        except (OSError, ValueError) as exc:
            print(
                f"warning: ignoring unreadable state file {self.state_path}: {exc}", file=sys.stderr
            )
            return fresh
        if data.get("day") != fresh.day or data.get("con_id") not in (0, None, fresh.con_id):
            return fresh
        known = DayState.__dataclass_fields__
        return DayState(**{k: v for k, v in data.items() if k in known})

    def save(self) -> None:
        if self.dry_run:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.state), indent=2, default=str))
        os.replace(tmp, self.state_path)

    def next_sleep(self, poll_seconds: float) -> float:
        if self.times is None:
            return poll_seconds
        now = self.clock()
        upcoming = [
            (t - now).total_seconds()
            for t in (self.times.place_after, self.times.flatten_at)
            if t > now
        ]
        nearest = min(upcoming) + 0.05 if upcoming else poll_seconds
        return max(0.2, min(poll_seconds, nearest))

    # -- IBKR callbacks -------------------------------------------------------------
    def _on_fill(self, fill: FillView) -> None:
        if not fill.ref.startswith(self.prefix + "-") or fill.exec_id in self._seen_execs:
            return
        self._seen_execs.add(fill.exec_id)
        self.log("fill", ref=fill.ref, action=fill.action, qty=fill.qty, price=fill.price)
        if fill.ref.endswith("-ENTRY"):
            side = self._side_of(fill.ref)
            if side:
                self._record_entry(side, fill.price)

    def _on_error(self, req_id: int, code: int, message: str) -> None:
        self._log_limited(
            ("ib", code, message), "ib_message", req_id=req_id, code=code, message=message
        )

    # -- entries ------------------------------------------------------------------
    def _record_entry(self, side: str, price: Optional[float]) -> None:
        st = self.state
        if st.entry_side is None:
            st.entry_side = side
            st.entry_price = price or None
            st.entry_seen_at = self.clock().isoformat()
            st.status = "in_trade"
            self.save()
            level = st.levels.get(f"{side.lower()}_entry")
            self.log("entry", side=side, price=price, level=level)
            self._cancel_other_entry(side)
        elif st.entry_side == side:
            if st.entry_price is None and price:
                st.entry_price = price
                self.save()
        elif not st.both_sides_filled:
            st.both_sides_filled = True
            self.save()
            self.log("both_entries_filled", first=st.entry_side, second=side)

    def _cancel_other_entry(self, side: str) -> None:
        if self.dry_run:
            return
        other = "SHORT" if side == "LONG" else "LONG"
        working = [
            o
            for o in self.client.active_orders(self.contract)
            if o.ref == f"{self.ref(other)}-ENTRY"
        ]
        if working:
            self.client.cancel(working)
            self.log("cancel_other_entry", side=other, order_ids=[o.order_id for o in working])

    def _sync_entries_from_ib(self, entries: Sequence[OrderView]) -> None:
        """Pick up entry fills from IBKR's records (restarts, missed fill events)."""
        for f in self._fills():
            if f.ref.endswith("-ENTRY") and f.exec_id not in self._seen_execs:
                self._seen_execs.add(f.exec_id)
                side = self._side_of(f.ref)
                if side:
                    self._record_entry(side, f.price)
        for o in entries:
            side = self._side_of(o.ref)
            if side and (o.filled > 0 or o.status == "Filled"):
                self._record_entry(side, o.avg_fill_price or None)

    # -- startup ----------------------------------------------------------------------
    def startup(self) -> None:
        st = self.state
        now = self.clock()
        self.log(
            "runner_start",
            mode="dry-run" if self.dry_run else "paper",
            contract=self.contract_name,
            expiry=getattr(self.contract, "lastTradeDateOrContractMonth", ""),
            qty=self.params.qty,
            day=self.day.isoformat(),
            place_after=self.times.place_after.strftime("%H:%M:%S") if self.times else None,
            flatten_at=self.times.flatten_at.strftime("%H:%M") if self.times else None,
            resumed_status=st.status,
        )
        if self.times is None:
            self.log("no_session_today", day=self.day.isoformat())
            self.finished = True
            return
        if self.times.note:
            self.log("session_note", note=self.times.note)
        if st.summary_written:
            self.log("already_done_today", status=st.status, reason=st.reason)
            self.finished = True
            return
        try:
            skew = (self.client.server_time() - now).total_seconds()
            if abs(skew) > 2:
                self.log(
                    "clock_warning",
                    skew_seconds=round(skew, 1),
                    note="this Mac's clock differs from IBKR's; fix it in System Settings > Date & Time",
                )
        except Exception:
            pass

        stale = [
            o
            for o in self.client.active_orders(self.contract)
            if not o.ref.startswith(self.prefix + "-")
        ]
        if stale:
            self.log("stale_orders", count=len(stale), refs=[o.ref for o in stale])
            if not self.dry_run:
                self.client.cancel(stale)
                self.client.wait_inactive(stale, 10)

        for name, qty in self.client.other_positions_same_root(self.contract):
            self.log(
                "other_contract_position",
                contract=name,
                position=qty,
                note="not managed by this runner",
            )

        self._sync_entries_from_ib([o for o in self._mine() if o.ref.endswith("-ENTRY")])
        pos = self.client.refresh_position(self.contract)
        if pos != 0 and st.entry_side is None:
            self.log("leftover_position", position=pos)
            leftover_ref = f"ORB-{self.params.symbol}-LEFTOVER-{self.day:%Y%m%d}-FLATTEN"
            if not self._flatten("leftover position from an earlier session", leftover_ref):
                self.log(
                    "fatal",
                    error="could not flatten the leftover position; close it in TWS, then restart",
                )
                self.finished = True

    # -- main cycle -------------------------------------------------------------------
    def cycle(self) -> None:
        if self.finished:
            return
        if self.times is None:
            self.finished = True
            return
        st = self.state
        now = self.clock()
        self._sync_entries_from_ib([o for o in self._mine() if o.ref.endswith("-ENTRY")])
        mine = self._mine()  # re-read: syncing may have cancelled the other entry
        entries = [o for o in mine if o.ref.endswith("-ENTRY")]
        exits = [o for o in mine if o.ref.endswith(("-STOP", "-TARGET"))]
        pos = self.client.position(self.contract)

        if st.both_sides_filled and not st.flattened:
            if self._flatten("both entries filled; flattening for the day"):
                st.flattened = True
                st.reason = "both entries filled"
                self._finish_day()
            return

        if st.entry_side is not None:
            other_working = [
                o for o in entries if o.is_active and self._side_of(o.ref) != st.entry_side
            ]
            if other_working and not self.dry_run:
                self.client.cancel(other_working)
                self.log(
                    "cancel_other_entry",
                    side=self._side_of(other_working[0].ref),
                    order_ids=[o.order_id for o in other_working],
                )

        if now >= self.times.flatten_at:
            self._end_of_day()
            return

        if st.entry_side is None and pos != 0:
            if st.status == "armed":
                # Our stop entry filled but the fill report hasn't arrived yet.
                self._record_entry("LONG" if pos > 0 else "SHORT", None)
            elif not self._stray_position_logged:
                self._stray_position_logged = True
                self.log(
                    "stray_position",
                    position=pos,
                    note="not opened by this runner today; it will be closed at the flatten time",
                )

        if st.entry_side is not None and pos != 0:
            self._ensure_protection(now, pos, exits)
        elif st.entry_side is not None and pos == 0:
            self._maybe_trade_complete(now, exits)
        elif st.status == "waiting" and pos == 0 and now >= self.times.place_after:
            self._try_place(now)
        elif st.status == "armed" and pos == 0:
            if (
                not any(o.is_active for o in entries)
                and self._seconds_since(st.orders_placed_at, now) > 10
            ):
                if not self.client.resync_orders():
                    self._log_limited("resync_failed", "resync_failed", every_s=60)
                elif any(o.is_active for o in self._mine() if o.ref.endswith("-ENTRY")):
                    self.log("entries_resynced", note="IBKR is still working the entry orders")
                else:
                    self._skip(
                        "entry orders stopped working before any breakout "
                        "(rejected or cancelled outside the runner)"
                    )

        self._maybe_snapshot(now, pos)

    @staticmethod
    def _seconds_since(iso: Optional[str], now: datetime) -> float:
        if not iso:
            return float("inf")
        return (now - datetime.fromisoformat(iso)).total_seconds()

    def _maybe_snapshot(self, now: datetime, pos: int) -> None:
        if (
            self._last_snapshot
            and (now - self._last_snapshot).total_seconds() < self.params.snapshot_every_s
        ):
            return
        self._last_snapshot = now
        equity = self.client.net_liquidation()
        self.log(
            "snapshot",
            status=self.state.status,
            position=pos,
            working_orders=len(self.client.active_orders(self.contract)),
            equity=equity[0] if equity else None,
            equity_currency=equity[1] if equity else None,
        )

    # -- placing the day's orders -------------------------------------------------------
    def _try_place(self, now: datetime) -> None:
        st, p, t = self.state, self.params, self.times
        # IBKR treats identical history requests <15 s apart as a pacing violation.
        if (
            self._last_bars_request is not None
            and (now - self._last_bars_request).total_seconds() < 15
        ):
            return
        self._last_bars_request = now
        bars = self.client.get_1min_bars(self.contract)
        if bars.empty:
            day_bars = bars
        else:
            day_bars = bars[bars["start"].dt.date == self.day]
        if day_bars.empty:
            or_bars = day_bars
        else:
            or_bars = day_bars[(day_bars["start"] >= t.or_start) & (day_bars["start"] < t.or_end)]
        # The newest bar must reach the end of the opening range and be current. Delayed
        # data runs ~10 min late: trading on it would use a partial range and could buy
        # into a breakout that has already happened.
        newest = day_bars["start"].max() if not day_bars.empty else None
        lag_s = (
            (now - (newest + timedelta(minutes=1))).total_seconds() if newest is not None else None
        )
        last_or_bar = t.or_end - timedelta(minutes=1)
        current = newest is not None and newest >= last_or_bar and lag_s <= p.max_bar_lag_s
        if not current:
            if (now - t.or_end).total_seconds() < p.bar_wait_s:
                if not self._waiting_logged:
                    self._waiting_logged = True
                    self.log(
                        "waiting_for_bars",
                        opening_range_bars=len(or_bars),
                        newest_bar=newest.isoformat() if newest is not None else None,
                    )
                return
            if newest is None:
                self._skip(
                    "IBKR returned no bars for today; check the CME market-data subscription"
                )
            else:
                self._skip(
                    f"IBKR bars are {lag_s / 60:.0f} min behind (newest {newest:%H:%M} ET), so the "
                    "opening range can't be trusted; this needs real-time CME data "
                    "(delayed data runs about 10 min late)"
                )
            return
        if len(or_bars) < p.min_or_bars:
            self._skip(
                f"only {len(or_bars)} opening-range bars from IBKR (need {p.min_or_bars}); "
                "check the market-data subscription"
            )
            return

        range_high = float(or_bars["high"].max())
        range_low = float(or_bars["low"].min())
        st.range_high, st.range_low, st.or_bars = range_high, range_low, int(len(or_bars))
        if len(or_bars) < p.or_minutes:
            self.log("short_opening_range", bars=len(or_bars), expected=p.or_minutes)

        post = day_bars[day_bars["start"] >= t.or_end]
        broke = post[(post["high"] >= range_high) | (post["low"] <= range_low)]
        if not broke.empty:
            first = broke.iloc[0]
            direction = "up" if first["high"] >= range_high else "down"
            self._skip(
                f"range broke {direction} at {first['start']:%H:%M} ET before orders could be placed"
            )
            return

        try:
            levels = compute_levels(range_high, range_low, p.stop_pct, p.target_r, self.tick)
        except ValueError as exc:
            self._skip(f"could not compute order prices: {exc}")
            return
        st.levels = levels
        risk_long = (levels["long_entry"] - levels["long_stop"]) * self.multiplier * p.qty
        risk_short = (levels["short_stop"] - levels["short_entry"]) * self.multiplier * p.qty

        if self.dry_run:
            self.log(
                "dry_run_orders",
                range_high=range_high,
                range_low=range_low,
                or_bars=len(or_bars),
                risk_usd_long=risk_long,
                risk_usd_short=risk_short,
                **levels,
            )
            st.status = "armed"
            self.finished = True
            return

        try:
            placed = self.client.place_bracket(
                self.contract,
                "BUY",
                p.qty,
                levels["long_entry"],
                levels["long_stop"],
                levels["long_target"],
                self.ref("LONG"),
            )
            placed += self.client.place_bracket(
                self.contract,
                "SELL",
                p.qty,
                levels["short_entry"],
                levels["short_stop"],
                levels["short_target"],
                self.ref("SHORT"),
            )
        except Exception as exc:
            partial = [o for o in self._mine() if o.is_active]
            if partial:
                self.client.cancel(partial)
            self._skip(f"order placement failed: {exc!r}")
            return

        st.status = "armed"
        st.orders_placed_at = now.isoformat()
        self.save()
        self.log(
            "orders_placed",
            range_high=range_high,
            range_low=range_low,
            or_bars=len(or_bars),
            risk_usd_long=risk_long,
            risk_usd_short=risk_short,
            order_ids=[o.order_id for o in placed],
            **levels,
        )

    # -- managing the position ---------------------------------------------------------
    def _ensure_protection(self, now: datetime, pos: int, exits: Sequence[OrderView]) -> None:
        exit_action = "SELL" if pos > 0 else "BUY"
        stops = [
            o
            for o in exits
            if o.is_active and o.order_type.startswith("STP") and o.action == exit_action
        ]
        if stops:
            self._unprotected_since = None
            return
        if self._unprotected_since is None:
            self._unprotected_since = now
            return
        if (now - self._unprotected_since).total_seconds() < self.params.protect_grace_s:
            return
        self._unprotected_since = None
        st = self.state
        side = "LONG" if pos > 0 else "SHORT"
        if self.dry_run:
            return
        if self._net_filled() == 0:
            # Our fills say the trade is closed; IBKR's position report hasn't caught up.
            self._log_limited(
                "position_settling", "position_settling", every_s=30, reported=pos, net_filled=0
            )
            return
        # ib_insync can show a working stop as cancelled (see resync_orders): ask TWS before
        # placing a second one, which could double the exit and flip the position.
        if not self.client.resync_orders():
            self._log_limited("resync_failed", "resync_failed", every_s=60)
            return  # try again after another grace period
        exits = [o for o in self._mine() if o.ref.endswith(("-STOP", "-TARGET"))]
        if any(
            o.is_active and o.order_type.startswith("STP") and o.action == exit_action
            for o in exits
        ):
            self.log("protection_resynced", note="IBKR is still working the stop-loss")
            return
        if st.repairs >= 2 or side != st.entry_side or not st.levels:
            self.log("unprotected_position", position=pos, action="flatten")
            if self._flatten("no working stop-loss for the open position"):
                st.flattened = True
                st.reason = "flattened: stop-loss missing"
                self._finish_day()
            return
        leftovers = [o for o in exits if o.is_active]
        if leftovers:
            self.client.cancel(leftovers)
            self.client.wait_inactive(leftovers, 10)
        stop = st.levels[f"{side.lower()}_stop"]
        target = st.levels[f"{side.lower()}_target"]
        self.client.place_exit_oca(
            self.contract, exit_action, abs(pos), stop, target, self.ref(side)
        )
        st.repairs += 1
        self.save()
        self.log("protection_replaced", side=side, qty=abs(pos), stop=stop, target=target)

    def _maybe_trade_complete(self, now: datetime, exits: Sequence[OrderView]) -> None:
        if self._seconds_since(self.state.entry_seen_at, now) < self.params.settle_s:
            return
        if self.client.refresh_position(self.contract) != 0:
            return
        if self._net_filled() != 0:
            # Our fills say the position is still open; IBKR's report hasn't caught up.
            self._log_limited(
                "position_settling",
                "position_settling",
                every_s=30,
                reported=0,
                net_filled=self._net_filled(),
            )
            return
        working = [o for o in exits if o.is_active]
        if working and not self.dry_run:
            self.client.cancel(working)
            self.client.wait_inactive(working, 10)
            self.log("cancel_leftover_exits", order_ids=[o.order_id for o in working])
        self._finish_day()

    def _end_of_day(self) -> None:
        st = self.state
        if not st.flattened:
            if not self._flatten(f"force-flat at {self.times.flatten_at:%H:%M} ET"):
                return  # try again next cycle
            st.flattened = True
            self.save()
        if st.status == "waiting":
            st.reason = st.reason or "runner was not running at 09:45 ET"
        elif st.status == "armed":
            st.reason = st.reason or "no breakout before the flatten time"
        self._finish_day()

    def _flatten(self, reason: str, ref: Optional[str] = None) -> bool:
        """Cancel this contract's working orders, then close any position at market."""
        if self.dry_run:
            self.log("dry_run_flatten", reason=reason, position=self.client.position(self.contract))
            return True
        self.client.resync_orders()  # include orders ib_insync wrongly shows as cancelled
        working = self.client.active_orders(self.contract)
        if working:
            self.client.cancel(working)
            if not self.client.wait_inactive(working, 10):
                self.log("warning", message="some orders did not confirm cancellation within 10 s")
        pos = self.client.refresh_position(self.contract)
        expected = int(round(self._net_filled()))
        if pos != expected:
            # IBKR's position report trails its fill reports: e.g. a target that filled a
            # moment ago still shows as open. Give the report a moment to agree with our fills;
            # if it still differs, the difference is real (a position from outside the runner).
            pos = self.client.wait_position(self.contract, expected, 5)
        if pos == 0:
            self.log("flatten", reason=reason, cancelled=len(working), closed=0)
            return True
        now = self.clock()
        if (
            self._flatten_sent is not None
            and pos == self._flatten_sent[1]
            and (now - self._flatten_sent[0]).total_seconds() < 60
        ):
            # The last flatten order filled but IBKR still reports the old position:
            # sending another would open a position the other way.
            self._log_limited("flatten_settling", "flatten_settling", every_s=15, position=pos)
            return False
        action = "SELL" if pos > 0 else "BUY"
        order = self.client.market_order(
            self.contract, action, abs(pos), ref or f"{self.prefix}-FLATTEN"
        )
        filled = self.client.wait_filled(order, 30)
        if filled:
            self._flatten_sent = (now, pos)
            after = self.client.wait_position(self.contract, 0, 10)
        else:
            after = self.client.refresh_position(self.contract)
        self.log(
            "flatten",
            reason=reason,
            cancelled=len(working),
            closed=pos,
            filled=filled,
            position_after=after,
        )
        return after == 0

    def flatten_now(self) -> bool:
        return self._flatten("manual --flatten-now", f"{self.prefix}-MANUAL-FLATTEN")

    def _skip(self, reason: str) -> None:
        self.state.status = "skipped"
        self.state.reason = reason
        self.save()
        self.log("skip_day", reason=reason)
        self._finish_day()

    # -- end of day -------------------------------------------------------------------
    def _finish_day(self) -> None:
        st = self.state
        if not self.dry_run:
            self.client.resync_orders()  # include orders ib_insync wrongly shows as cancelled
            working = self.client.active_orders(self.contract)
            mine = [o for o in working if o.ref.startswith(self.prefix + "-")]
            if mine:
                self.client.cancel(mine)
                self.client.wait_inactive(mine, 10)
        if st.status != "skipped":
            st.status = "done"
        if not st.summary_written:
            row = self._summary_row()
            self.log("day_summary", **row)
            if not self.dry_run:
                self._append_csv(row)
            st.summary_written = True
        self.save()
        self.finished = True

    def _summary_row(self) -> Dict[str, Any]:
        st = self.state
        fills = self._fills()
        entry_fills = [f for f in fills if f.ref.endswith("-ENTRY")]
        exit_fills = [f for f in fills if not f.ref.endswith("-ENTRY")]

        def vwap(fs: Sequence[FillView]) -> Optional[float]:
            qty = sum(f.qty for f in fs)
            return round(sum(f.qty * f.price for f in fs) / qty, 4) if qty else None

        net_qty = sum(f.qty if f.action == "BUY" else -f.qty for f in fills)
        cash = sum(f.qty * f.price if f.action == "SELL" else -f.qty * f.price for f in fills)
        gross = round(cash * self.multiplier, 2) if fills and abs(net_qty) < 1e-9 else None
        commission = round(sum(f.commission for f in fills), 2)
        entry_fill = vwap(entry_fills)
        level = st.levels.get(f"{st.entry_side.lower()}_entry") if st.entry_side else None
        slippage = None
        if entry_fill is not None and level is not None:
            sign = 1 if st.entry_side == "LONG" else -1
            slippage = round(sign * (entry_fill - level) / self.tick, 2)
        exit_reason = None
        if exit_fills:
            last = exit_fills[-1].ref.rsplit("-", 1)[-1]
            exit_reason = {"STOP": "stop", "TARGET": "target", "FLATTEN": "flatten"}.get(
                last, last.lower()
            )
        return {
            "date": self.day.isoformat(),
            "contract": self.contract_name,
            "status": st.status if st.status == "skipped" else "done",
            "reason": st.reason,
            "range_high": st.range_high,
            "range_low": st.range_low,
            "or_bars": st.or_bars,
            "side": st.entry_side,
            "entry_level": level,
            "entry_fill": entry_fill,
            "entry_slippage_ticks": slippage,
            "exit_fill": vwap(exit_fills),
            "exit_reason": exit_reason,
            "qty": sum(f.qty for f in entry_fills) or None,
            "gross_usd": gross,
            "commission_usd": commission if fills else None,
            "net_usd": round(gross - commission, 2) if gross is not None else None,
        }

    def _append_csv(self, row: Dict[str, Any]) -> None:
        self.trades_csv.parent.mkdir(parents=True, exist_ok=True)
        new = not self.trades_csv.exists()
        with open(self.trades_csv, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            if new:
                writer.writeheader()
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in CSV_COLUMNS})


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _next_session(sessions, params: OrbParams, after: date) -> Optional[SessionTimes]:
    if sessions is None:
        return None
    for i in range(1, 15):
        times = build_session_times(after + timedelta(days=i), sessions, params)
        if times:
            return times
    return None


def run_check(
    client: IBKRFuturesClient,
    contract: Any,
    details: Any,
    times: Optional[SessionTimes],
    sessions,
    params: OrbParams,
    tick: float,
    multiplier: float,
) -> int:
    now = datetime.now(ET)
    ok = True
    app = {7497: "TWS paper", 4002: "IB Gateway paper"}.get(client.port, "custom port")
    print(
        f"Connected on port {client.port} ({app}) to IBKR paper account(s): {', '.join(client.accounts)}"
    )
    print(
        f"Contract: {contract.localSymbol} (expires {contract.lastTradeDateOrContractMonth}), "
        f"tick {tick:g}, multiplier {multiplier:g}"
    )
    if sessions is None:
        print("Session hours: IBKR did not supply them; weekdays will be treated as normal days.")
    if times:
        extra = f" ({times.note})" if times.note else ""
        print(
            f"Today {times.day}: range {times.or_start:%H:%M}-{times.or_end:%H:%M} ET, orders at "
            f"{times.place_after:%H:%M:%S}, flat by {times.flatten_at:%H:%M} ET{extra}"
        )
    else:
        nxt = _next_session(sessions, params, now.date())
        when = (
            f"{nxt.day:%a %Y-%m-%d}, orders at {nxt.place_after:%H:%M:%S} ET" if nxt else "unknown"
        )
        print(f"Today {now.date()}: no regular session. Next session: {when}")
    print(
        f"Position in {contract.localSymbol}: {client.refresh_position(contract)}; "
        f"working orders from this client: {len(client.active_orders(contract))}"
    )
    equity = client.net_liquidation()
    currency = equity[1] if equity else ""
    print(f"Net liquidation: {equity[0]:,.2f} {currency}" if equity else "Net liquidation: n/a")
    try:
        skew = (client.server_time() - now).total_seconds()
        print(f"Clock difference vs IBKR: {skew:+.1f} s")
    except Exception as exc:
        print(f"Clock check failed: {exc!r}")
    preview = client.what_if(contract, "BUY", params.qty)
    if preview is None:
        ok = False
        read_only = any(
            code == 321 or "read-only" in msg.lower() for code, msg in client.recent_errors
        )
        hint = (
            " TWS is in Read-Only API mode: untick Global Configuration > API > Settings > "
            "Read-Only API."
            if read_only
            else " See the IBKR message above."
        )
        print(f"Order test FAILED: IBKR refused a test order (nothing was placed).{hint}")
    else:
        margin = preview.get("init_margin")
        margin_txt = (
            f"; initial margin about {margin:,.0f} {currency}".rstrip()
            if margin is not None
            else ""
        )
        print(
            f"Order test OK (what-if only, nothing placed) for {params.qty} {contract.localSymbol}{margin_txt}"
        )

    realtime, detail = client.realtime_data_status(contract)
    if realtime:
        print("Real-time CME data: OK")
    elif realtime is None:
        print(
            f"Real-time CME data: not confirmed ({detail}); run --check again while the market is open."
        )
    else:
        ok = False
        print(
            f"Real-time CME data: NOT available ({detail}).\n"
            "  Without it IBKR's bars run about 10 min late and the runner will skip every day\n"
            "  instead of trading. Subscribe to CME real-time data on the live account and share\n"
            "  it with the paper account (Client Portal > Settings)."
        )

    bars = client.get_1min_bars(contract, duration="2 D")
    if bars.empty:
        print(
            "No 1-minute bars returned. The runner needs CME real-time market data on the "
            "paper account; see the IBKR messages above."
        )
        return 1
    print("Latest 1-minute bars (ET):")
    for _, b in bars.tail(3).iterrows():
        print(
            f"  {b['start']:%Y-%m-%d %H:%M}  O {b['open']:.2f}  H {b['high']:.2f}  "
            f"L {b['low']:.2f}  C {b['close']:.2f}  V {b['volume']:.0f}"
        )
    age_min = (
        datetime.now(ET) - (bars["start"].iloc[-1] + timedelta(minutes=1))
    ).total_seconds() / 60
    print(f"  (newest bar ended {age_min:.0f} min ago)")
    print("Ready." if ok else "Not ready yet: fix the item(s) above and run --check again.")
    return 0 if ok else 1


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper-trade the Nasdaq RTH opening-range breakout on MNQ/NQ at IBKR.",
        epilog="Paper accounts only. See the module docstring for details.",
    )
    parser.add_argument("--symbol", choices=["MNQ", "NQ"], default="MNQ")
    parser.add_argument("--qty", type=int, default=1, help="contracts per trade (1-10)")
    parser.add_argument("--contract-month", help="YYYYMM; default is the front month")
    parser.add_argument(
        "--roll-days",
        type=int,
        default=9,
        help="switch to the next quarter when fewer than this many days remain",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="default: try 7497 (TWS paper), then 4002 (IB Gateway paper)",
    )
    parser.add_argument("--client-id", type=int, default=17)
    parser.add_argument(
        "--connect-wait",
        type=float,
        default=0.0,
        metavar="MINUTES",
        help="keep retrying the connection this long (for scheduled starts)",
    )
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the setup and exit")
    mode.add_argument(
        "--dry-run", action="store_true", help="log the orders it would place; place nothing"
    )
    mode.add_argument(
        "--flatten-now", action="store_true", help="cancel orders and close the position, then exit"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.qty <= 10:
        parser.error("--qty must be between 1 and 10")
    return args


def connect_with_retry(
    client: Any,
    wait_minutes: float,
    sleep: Callable[[float], None] = _time.sleep,
    monotonic: Callable[[], float] = _time.monotonic,
) -> None:
    """Connect, retrying every 30 s for up to `wait_minutes` (0 = one attempt)."""
    deadline = monotonic() + wait_minutes * 60
    next_note = monotonic()
    while True:
        try:
            client.connect()
            return
        except NotPaperAccountError:
            raise
        except Exception as exc:
            if monotonic() >= deadline:
                raise
            if monotonic() >= next_note:
                print(
                    f"[{datetime.now(ET):%H:%M:%S} ET] waiting for TWS/IB Gateway to be logged in "
                    f"({exc}); retrying for up to {wait_minutes:g} min",
                    flush=True,
                )
                next_note = monotonic() + 600
            sleep(30)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    # ib_insync's own error log duplicates what the callbacks below report.
    logging.getLogger("ib_insync").setLevel(logging.CRITICAL)
    params = OrbParams(symbol=args.symbol, qty=args.qty)
    client = IBKRFuturesClient(IBKRConfig(host=args.host, port=args.port, client_id=args.client_id))
    client.on_error(lambda req_id, code, msg: print(f"IBKR message {code}: {msg}", file=sys.stderr))
    try:
        connect_with_retry(client, args.connect_wait)
    except KeyboardInterrupt:
        return 130
    except NotPaperAccountError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        where = (
            f"port {args.port}"
            if args.port
            else "ports 7497 (TWS paper) and 4002 (IB Gateway paper)"
        )
        print(
            f"ERROR: could not connect to TWS/IB Gateway on {where} ({exc}).\n"
            "Is it running and logged into the PAPER account, with the API enabled?",
            file=sys.stderr,
        )
        return 2

    try:
        now = datetime.now(ET)
        contract, details = client.resolve_contract(
            args.symbol, args.contract_month, now.date(), args.roll_days
        )
        tick = float(details.minTick or 0.25)
        multiplier = client.multiplier(contract)
        sessions = None
        if (details.liquidHours or "").strip():
            try:
                sessions = client.liquid_sessions(details)
            except ValueError as exc:
                print(
                    f"warning: could not read IBKR session hours ({exc}); assuming normal days",
                    file=sys.stderr,
                )
        times = build_session_times(now.date(), sessions, params)

        if args.check:
            return run_check(client, contract, details, times, sessions, params, tick, multiplier)

        runner = OrbRunner(client, contract, times, params, tick, multiplier, dry_run=args.dry_run)
        if args.flatten_now:
            return 0 if runner.flatten_now() else 1

        runner.startup()
        while not runner.finished:
            if not client.is_connected():
                runner._log_limited("disconnected", "disconnected", every_s=60)
                if client.reconnect():
                    runner.log("reconnected")
                else:
                    _time.sleep(10)
                continue
            try:
                runner.cycle()
            except Exception as exc:  # keep running: the 15:45 flatten must still happen
                runner.log_exception(exc)
            client.sleep(runner.next_sleep(args.poll_seconds))
        return 0
    except KeyboardInterrupt:
        print(
            "\nStopped. Orders already at IBKR stay there (an open position keeps its stop-loss).\n"
            "Run the script again to resume, or with --flatten-now to close everything."
        )
        return 130
    finally:
        client.disconnect()


if __name__ == "__main__":
    sys.exit(main())
