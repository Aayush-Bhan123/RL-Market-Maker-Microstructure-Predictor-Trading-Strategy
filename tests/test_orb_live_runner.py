"""Offline tests for the IBKR futures ORB runner (no TWS/Gateway needed)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("ib_insync")

from src.live.ibkr_futures import (  # noqa: E402
    FillView,
    IBKRConfig,
    IBKRFuturesClient,
    NotPaperAccountError,
    OrderView,
    parse_ib_sessions,
    pick_front_month,
    round_to_tick,
)

_spec = importlib.util.spec_from_file_location(
    "run_orb_live_paper", ROOT / "scripts" / "run_orb_live_paper.py"
)
orb = importlib.util.module_from_spec(_spec)
sys.modules["run_orb_live_paper"] = orb  # dataclasses look the module up while loading
_spec.loader.exec_module(orb)

ET = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")
DAY = date(2026, 12, 14)  # a Monday
PREFIX = "ORB-MNQ-20261214"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self, hh: int, mm: int, ss: int = 0, day: date = DAY):
        self.now = datetime(day.year, day.month, day.day, hh, mm, ss, tzinfo=ET)

    def __call__(self) -> datetime:
        return self.now

    def set(self, hh: int, mm: int, ss: int = 0) -> None:
        self.now = self.now.replace(hour=hh, minute=mm, second=ss)


def make_bars(
    day: date = DAY,
    or_high: float = 21050.25,
    or_low: float = 20950.0,
    or_count: int = 15,
    post: list = (),
) -> pd.DataFrame:
    """Opening-range bars from 09:30 plus optional post-range bars [(hh, mm, high, low)]."""
    rows = []
    start = datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET)
    mid = (or_high + or_low) / 2
    for i in range(or_count):
        hi = or_high if i == 3 else mid + 10
        lo = or_low if i == 7 else mid - 10
        rows.append(
            {
                "start": start + timedelta(minutes=i),
                "open": mid,
                "high": hi,
                "low": lo,
                "close": mid,
                "volume": 100.0,
            }
        )
    for hh, mm, hi, lo in post:
        rows.append(
            {
                "start": datetime(day.year, day.month, day.day, hh, mm, tzinfo=ET),
                "open": mid,
                "high": hi,
                "low": lo,
                "close": mid,
                "volume": 100.0,
            }
        )
    return pd.DataFrame(rows, columns=["start", "open", "high", "low", "close", "volume"])


class FakeClient:
    """Mimics IBKRFuturesClient: brackets, OCA exits, fills and positions."""

    def __init__(self, bars: pd.DataFrame, clock: FakeClock, pos: int = 0):
        self.bars = bars
        self.clock = clock
        self.pos = pos
        self.orders: dict = {}
        self.fills: list = []
        self.next_id = 100
        self.next_exec = 1
        self.fill_cb = None
        self.error_cb = None
        self.bar_requests = 0
        self.market_orders: list = []
        self.accounts = ["DU1234567"]
        self.last_price = 21000.0
        self.callbacks_enabled = True
        self.hidden: dict = {}  # order_id -> status IBKR really has, while the local view says Cancelled
        self.resyncs = 0
        self.position_lag_reads = (
            0  # after a fill, this many position reads still show the old value
        )
        self.stale_reads_left = 0
        self.stale_pos = 0

    # callbacks
    def on_fill(self, cb):
        self.fill_cb = cb

    def on_error(self, cb):
        self.error_cb = cb

    # account / data
    def position(self, contract):
        if self.stale_reads_left > 0:
            self.stale_reads_left -= 1
            return self.stale_pos
        return self.pos

    def refresh_position(self, contract):
        return self.position(contract)

    def wait_position(self, contract, expected, timeout=10.0):
        pos = self.refresh_position(contract)
        for _ in range(5):
            if pos == expected:
                break
            pos = self.refresh_position(contract)
        return pos

    def other_positions_same_root(self, contract):
        return []

    def server_time(self):
        return self.clock()

    def net_liquidation(self):
        return 1_000_000.0, "USD"

    def get_1min_bars(self, contract, duration="43200 S"):
        self.bar_requests += 1
        return self.bars.copy()

    # orders
    def _new(self, ref, action, order_type, qty, status, aux=0.0, lmt=0.0, parent=0):
        oid = self.next_id
        self.next_id += 1
        view = OrderView(
            order_id=oid,
            ref=ref,
            action=action,
            order_type=order_type,
            qty=qty,
            status=status,
            aux_price=aux,
            lmt_price=lmt,
            parent_id=parent,
        )
        self.orders[oid] = view
        return view

    def active_orders(self, contract):
        return [o for o in self.orders.values() if o.is_active]

    def orders_with_prefix(self, contract, prefix):
        return [o for o in self.orders.values() if o.ref.startswith(prefix)]

    def cancel(self, views):
        for v in views:
            o = self.orders[v.order_id]
            if o.is_active:
                o.status = "Cancelled"
                for child in self.orders.values():
                    if child.parent_id == o.order_id and child.is_active:
                        child.status = "Cancelled"

    def wait_inactive(self, views, timeout=10.0):
        return True

    def resync_orders(self, timeout=10.0):
        self.resyncs += 1
        for oid, status in self.hidden.items():
            self.orders[oid].status = status
        self.hidden.clear()
        return True

    # test driver: ib_insync marks a working order Cancelled after a TWS message it treats as an error
    def spurious_cancel(self, view):
        self.hidden[view.order_id] = view.status
        view.status = "Cancelled"

    def place_bracket(self, contract, action, qty, entry, stop, target, ref):
        exit_action = "SELL" if action == "BUY" else "BUY"
        parent = self._new(f"{ref}-ENTRY", action, "STP", qty, "PreSubmitted", aux=entry)
        tp = self._new(
            f"{ref}-TARGET",
            exit_action,
            "LMT",
            qty,
            "PreSubmitted",
            lmt=target,
            parent=parent.order_id,
        )
        sl = self._new(
            f"{ref}-STOP", exit_action, "STP", qty, "PreSubmitted", aux=stop, parent=parent.order_id
        )
        return [parent, tp, sl]

    def place_exit_oca(self, contract, exit_action, qty, stop, target, ref):
        return [
            self._new(f"{ref}-STOP", exit_action, "STP", qty, "Submitted", aux=stop),
            self._new(f"{ref}-TARGET", exit_action, "LMT", qty, "Submitted", lmt=target),
        ]

    def market_order(self, contract, action, qty, ref):
        view = self._new(ref, action, "MKT", qty, "Submitted")
        self.market_orders.append(view)
        self.execute(view.order_id, self.last_price)
        return view

    def wait_filled(self, view, timeout=30.0):
        return self.orders[view.order_id].status == "Filled"

    def fills_with_prefix(self, contract, prefix):
        return [f for f in self.fills if f.ref.startswith(prefix)]

    # test driver: an order executes at IBKR
    def execute(self, order_id: int, price: float) -> None:
        o = self.orders[order_id]
        self.hidden.pop(order_id, None)
        o.status, o.filled, o.avg_fill_price = "Filled", o.qty, price
        if self.position_lag_reads:
            self.stale_pos, self.stale_reads_left = self.pos, self.position_lag_reads
        self.pos += int(o.qty) if o.action == "BUY" else -int(o.qty)
        fill = FillView(
            ref=o.ref,
            action=o.action,
            qty=o.qty,
            price=price,
            time=self.clock(),
            commission=0.62,
            exec_id=f"E{self.next_exec}",
        )
        self.next_exec += 1
        self.fills.append(fill)
        if o.parent_id:  # bracket child: IBKR cancels its sibling
            for sib in self.orders.values():
                if sib.parent_id == o.parent_id and sib.order_id != o.order_id and sib.is_active:
                    sib.status = "Cancelled"
        if self.fill_cb and self.callbacks_enabled:
            self.fill_cb(fill)

    def order(self, suffix: str) -> OrderView:
        matches = [o for o in self.orders.values() if o.ref == f"{PREFIX}-{suffix}"]
        assert len(matches) == 1, (suffix, matches)
        return matches[0]


NORMAL_SESSIONS = [
    (datetime(2026, 12, 14, 8, 30, tzinfo=CT), datetime(2026, 12, 14, 15, 0, tzinfo=CT))
]


def make_runner(tmp_path, client, clock, sessions=NORMAL_SESSIONS, dry_run=False):
    params = orb.OrbParams()
    times = orb.build_session_times(clock().date(), sessions, params)
    contract = SimpleNamespace(
        conId=770561201, localSymbol="MNQH7", symbol="MNQ", lastTradeDateOrContractMonth="20270319"
    )
    return orb.OrbRunner(
        client,
        contract,
        times,
        params,
        tick=0.25,
        multiplier=2.0,
        clock=clock,
        state_path=tmp_path / "state.json",
        session_dir=tmp_path,
        trades_csv=tmp_path / "trades.csv",
        dry_run=dry_run,
        echo=False,
    )


def csv_rows(tmp_path):
    with open(tmp_path / "trades.csv") as fh:
        return list(csv.DictReader(fh))


def events(tmp_path, kind="session"):
    path = tmp_path / f"futures_orb_{kind}_{DAY.isoformat()}.jsonl"
    return [json.loads(line)["event"] for line in path.read_text().splitlines()]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_round_to_tick():
    assert round_to_tick(21050.25 * 0.996, 0.25) == 20966.0
    assert round_to_tick(20950.0 * 1.004, 0.25) == 21033.75
    assert round_to_tick(100.125, 0.25) == 100.25  # halves round up


def test_parse_sessions_new_and_old_formats():
    new = parse_ib_sessions(
        "20261214:0830-20261214:1500;20261225:CLOSED;20261224:0830-20261224:1215", "US/Central"
    )
    assert [
        (s.astimezone(ET).strftime("%m-%d %H:%M"), e.astimezone(ET).strftime("%H:%M"))
        for s, e in new
    ] == [("12-14 09:30", "16:00"), ("12-24 09:30", "13:15")]
    old = parse_ib_sessions("20261214:0830-1500;20261215:CLOSED", "CST")
    assert len(old) == 1 and old[0][1].astimezone(ET).hour == 16


def test_front_month_rolls_nine_days_before_expiry():
    details = [
        SimpleNamespace(contract=SimpleNamespace(lastTradeDateOrContractMonth=d))
        for d in ("20270618", "20261218", "20270319")
    ]
    pick = lambda d: pick_front_month(details, d).contract.lastTradeDateOrContractMonth  # noqa: E731
    assert pick(date(2026, 12, 9)) == "20261218"
    assert pick(date(2026, 12, 10)) == "20270319"  # roll Thursday
    assert pick(date(2026, 12, 13)) == "20270319"


def test_session_times_normal_early_close_and_holiday():
    params = orb.OrbParams()
    normal = orb.build_session_times(DAY, NORMAL_SESSIONS, params)
    assert normal.place_after.strftime("%H:%M:%S") == "09:45:05"
    assert normal.flatten_at.strftime("%H:%M") == "15:45"
    xmas_eve = parse_ib_sessions("20261224:0830-20261224:1215", "US/Central")
    early = orb.build_session_times(date(2026, 12, 24), xmas_eve, params)
    assert early.flatten_at.strftime("%H:%M") == "13:00" and "early close" in early.note
    assert orb.build_session_times(date(2026, 12, 25), [], params) is None
    assert orb.build_session_times(date(2026, 12, 19), None, params) is None  # Saturday, no hours
    assert orb.build_session_times(DAY, None, params) is not None


# ---------------------------------------------------------------------------
# Runner behaviour
# ---------------------------------------------------------------------------


def test_places_both_brackets_at_0945_with_tick_rounded_prices(tmp_path):
    clock = FakeClock(9, 40)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    assert client.orders == {}  # nothing before 09:45:05
    clock.set(9, 45, 5)
    runner.cycle()
    assert client.order("LONG-ENTRY").aux_price == 21050.25
    assert client.order("LONG-STOP").aux_price == 20966.0
    assert client.order("LONG-TARGET").lmt_price == 21176.5
    assert client.order("SHORT-ENTRY").aux_price == 20950.0
    assert client.order("SHORT-STOP").aux_price == 21033.75
    assert client.order("SHORT-TARGET").lmt_price == 20824.25
    assert (
        client.order("LONG-ENTRY").action == "BUY" and client.order("SHORT-ENTRY").action == "SELL"
    )
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["status"] == "armed" and saved["range_high"] == 21050.25


def test_first_breakout_cancels_other_side_then_target_exit(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    clock.set(10, 2)
    client.execute(client.order("LONG-ENTRY").order_id, 21050.5)  # one tick of slippage
    assert client.order("SHORT-ENTRY").status == "Cancelled"
    assert client.order("SHORT-STOP").status == "Cancelled"
    runner.cycle()
    assert client.order("LONG-STOP").is_active  # still protected
    clock.set(11, 30)
    client.execute(client.order("LONG-TARGET").order_id, 21176.5)
    assert client.order("LONG-STOP").status == "Cancelled"
    clock.set(11, 30, 10)
    runner.cycle()
    assert runner.finished
    (row,) = csv_rows(tmp_path)
    assert row["side"] == "LONG" and row["exit_reason"] == "target"
    assert float(row["entry_slippage_ticks"]) == 1.0
    assert float(row["gross_usd"]) == pytest.approx((21176.5 - 21050.5) * 2)
    assert float(row["net_usd"]) == pytest.approx((21176.5 - 21050.5) * 2 - 2 * 0.62)


def test_open_position_is_closed_at_1545(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    clock.set(12, 0)
    client.execute(client.order("SHORT-ENTRY").order_id, 20949.75)
    runner.cycle()
    assert client.pos == -1
    client.last_price = 20900.0
    clock.set(15, 45, 0)
    runner.cycle()
    assert client.pos == 0 and runner.finished
    assert client.order("SHORT-STOP").status == "Cancelled"
    assert client.order("SHORT-TARGET").status == "Cancelled"
    assert (
        client.market_orders[0].ref == f"{PREFIX}-FLATTEN"
        and client.market_orders[0].action == "BUY"
    )
    (row,) = csv_rows(tmp_path)
    assert row["exit_reason"] == "flatten"
    assert float(row["gross_usd"]) == pytest.approx((20949.75 - 20900.0) * 2)


def test_no_breakout_cancels_entries_at_1545(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    clock.set(15, 45, 0)
    runner.cycle()
    assert runner.finished and not client.market_orders
    assert not any(o.is_active for o in client.orders.values())
    (row,) = csv_rows(tmp_path)
    assert row["reason"] == "no breakout before the flatten time"


def test_late_start_after_breakout_skips_the_day(tmp_path):
    clock = FakeClock(10, 15)
    bars = make_bars(
        post=[(9, 45, 21040.0, 20990.0), (9, 52, 21060.0, 21000.0), (10, 14, 21040.0, 21000.0)]
    )
    client = FakeClient(bars, clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    assert client.orders == {} and runner.finished
    (row,) = csv_rows(tmp_path)
    assert row["status"] == "skipped" and "broke up at 09:52" in row["reason"]


def test_waits_for_the_0944_bar_then_places(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(or_count=14), clock)  # 09:44 bar not published yet
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    assert client.orders == {} and not runner.finished
    clock.set(9, 45, 10)
    runner.cycle()
    assert client.bar_requests == 1  # no re-request within 15 s
    client.bars = make_bars()
    clock.set(9, 45, 21)
    runner.cycle()
    assert len(client.orders) == 6


def test_too_few_opening_range_bars_skips(tmp_path):
    clock = FakeClock(9, 47, 10)
    client = FakeClient(make_bars(or_count=2, post=[(9, 46, 21010.0, 20990.0)]), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    assert client.orders == {} and runner.finished
    assert "only 2 opening-range bars" in csv_rows(tmp_path)[0]["reason"]


def test_delayed_bars_skip_instead_of_trading_a_partial_range(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(or_count=5), clock)  # delayed feed: newest bar 09:34
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    assert client.orders == {} and not runner.finished  # still waiting
    clock.set(9, 47, 10)
    client.bars = make_bars(or_count=7)  # 09:36 by now: 7 bars, enough for the old check
    runner.cycle()
    assert client.orders == {} and runner.finished
    (row,) = csv_rows(tmp_path)
    assert row["status"] == "skipped"
    assert "10 min behind (newest 09:36 ET)" in row["reason"] and "real-time" in row["reason"]


def test_late_start_on_delayed_bars_skips_even_with_a_full_range(tmp_path):
    clock = FakeClock(10, 15)
    client = FakeClient(
        make_bars(post=[(10, 4, 21040.0, 21000.0)]), clock
    )  # 10 min late, no break seen
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    assert client.orders == {} and runner.finished
    assert "min behind" in csv_rows(tmp_path)[0]["reason"]


def test_no_bars_at_all_skips_after_the_wait(tmp_path):
    clock = FakeClock(9, 47, 10)
    client = FakeClient(make_bars(or_count=0), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    assert client.orders == {} and runner.finished
    assert "no bars for today" in csv_rows(tmp_path)[0]["reason"]


def test_leftover_position_is_flattened_at_startup(tmp_path):
    clock = FakeClock(9, 0)
    client = FakeClient(make_bars(), clock, pos=-2)
    stale = client._new("ORB-MNQ-20261211-SHORT-STOP", "BUY", "STP", 2, "Submitted", aux=21100.0)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    assert client.pos == 0
    assert stale.status == "Cancelled"
    assert client.market_orders[0].ref == "ORB-MNQ-LEFTOVER-20261214-FLATTEN"
    assert "leftover_position" in events(tmp_path)


def test_restart_resumes_without_duplicate_orders(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    first = make_runner(tmp_path, client, clock)
    first.startup()
    first.cycle()
    assert len(client.orders) == 6
    clock.set(10, 30)
    second = make_runner(tmp_path, client, clock)  # e.g. after a crash
    second.startup()
    second.cycle()
    assert len(client.orders) == 6 and second.state.status == "armed"
    client.execute(client.order("SHORT-ENTRY").order_id, 20950.0)
    assert client.order("LONG-ENTRY").status == "Cancelled"


def test_entry_seen_only_through_order_status_is_recorded(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.callbacks_enabled = False  # fill report lost (e.g. reconnect)
    client.execute(client.order("LONG-ENTRY").order_id, 21050.25)
    clock.set(10, 0)
    runner.cycle()
    assert runner.state.entry_side == "LONG"
    assert client.order("SHORT-ENTRY").status == "Cancelled"


def test_both_entries_filled_flattens_for_the_day(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.callbacks_enabled = False  # both trigger before the runner can react
    client.execute(client.order("LONG-ENTRY").order_id, 21050.25)
    client.execute(client.order("SHORT-ENTRY").order_id, 20950.0)
    clock.set(10, 0)
    runner.cycle()
    assert runner.finished and client.pos == 0
    assert not any(o.is_active for o in client.orders.values())
    assert csv_rows(tmp_path)[0]["reason"] == "both entries filled"


def test_missing_stop_loss_is_replaced(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.execute(client.order("LONG-ENTRY").order_id, 21050.25)
    client.order("LONG-STOP").status = "Cancelled"  # e.g. cancelled by hand in TWS
    client.order("LONG-TARGET").status = "Cancelled"
    clock.set(10, 0, 0)
    runner.cycle()
    clock.set(10, 0, 11)
    runner.cycle()
    stops = [o for o in client.orders.values() if o.is_active and o.ref == f"{PREFIX}-LONG-STOP"]
    assert len(stops) == 1 and stops[0].aux_price == 20966.0
    assert "protection_replaced" in events(tmp_path)


def test_stop_shown_cancelled_only_locally_is_not_duplicated(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.execute(client.order("LONG-ENTRY").order_id, 21050.25)
    stop = client.order("LONG-STOP")
    client.spurious_cancel(stop)  # IBKR still works it
    clock.set(10, 0, 0)
    runner.cycle()
    clock.set(10, 0, 11)
    runner.cycle()
    assert stop.is_active
    assert [o for o in client.orders.values() if o.ref == f"{PREFIX}-LONG-STOP"] == [
        stop
    ]  # no second stop
    assert "protection_resynced" in events(tmp_path) and "protection_replaced" not in events(
        tmp_path
    )


def test_end_of_day_cancels_orders_shown_cancelled_only_locally(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.spurious_cancel(client.order("SHORT-ENTRY"))
    clock.set(15, 45, 0)
    runner.cycle()
    assert runner.finished
    assert client.hidden == {}  # nothing left working at IBKR
    assert not any(o.is_active for o in client.orders.values())


def test_entries_shown_cancelled_only_locally_do_not_end_the_day(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.spurious_cancel(client.order("LONG-ENTRY"))
    client.spurious_cancel(client.order("SHORT-ENTRY"))
    clock.set(9, 46)
    runner.cycle()
    assert not runner.finished and runner.state.status == "armed"
    assert client.order("LONG-ENTRY").is_active and client.order("SHORT-ENTRY").is_active


def test_flatten_now_cancels_a_stop_shown_cancelled_only_locally(tmp_path):
    clock = FakeClock(10, 0)
    client = FakeClient(make_bars(), clock, pos=1)
    stop = client._new(f"{PREFIX}-LONG-STOP", "SELL", "STP", 1, "Submitted", aux=20966.0)
    client.spurious_cancel(stop)  # left working, it could open a short after the flatten
    runner = make_runner(tmp_path, client, clock)
    assert runner.flatten_now()
    assert client.pos == 0 and client.hidden == {} and stop.status == "Cancelled"


def test_entries_really_cancelled_end_the_day(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.cancel([client.order("LONG-ENTRY"), client.order("SHORT-ENTRY")])  # e.g. by hand in TWS
    clock.set(9, 46)
    runner.cycle()
    assert runner.finished
    assert "entry orders stopped working" in csv_rows(tmp_path)[0]["reason"]


def test_lagging_position_report_does_not_strand_a_new_position(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.position_lag_reads = 50  # IBKR still reports 0 after the entry fill
    client.execute(client.order("LONG-ENTRY").order_id, 21050.25)
    for s in (0, 4, 8):  # well past settle_s
        clock.set(10, 0, s)
        runner.cycle()
    assert client.order("LONG-STOP").is_active and client.order("LONG-TARGET").is_active
    assert not runner.finished


def test_lagging_position_report_after_the_stop_fills_places_no_new_exits(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.execute(client.order("LONG-ENTRY").order_id, 21050.25)
    clock.set(10, 0)
    runner.cycle()
    client.position_lag_reads = 50  # IBKR still reports +1 after the stop-loss fill
    client.execute(client.order("LONG-STOP").order_id, 20966.0)
    for s in (1, 12, 24):  # past protect_grace_s
        clock.set(10, 5, s)
        runner.cycle()
    assert not any(o.is_active for o in client.orders.values())
    assert "protection_replaced" not in events(tmp_path) and "unprotected_position" not in events(
        tmp_path
    )
    client.stale_reads_left = 0  # the report catches up
    clock.set(10, 5, 30)
    runner.cycle()
    assert runner.finished and csv_rows(tmp_path)[0]["exit_reason"] == "stop"


def test_flatten_waits_for_the_position_report_instead_of_selling_twice(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.execute(client.order("LONG-ENTRY").order_id, 21050.25)
    clock.set(12, 0)
    runner.cycle()
    client.position_lag_reads = 40  # longer than the flatten's own wait
    for s in (0, 5, 10):
        clock.set(15, 45, s)
        runner.cycle()
    assert len(client.market_orders) == 1 and client.pos == 0
    client.stale_reads_left = 0
    clock.set(15, 45, 15)
    runner.cycle()
    assert runner.finished and len(client.market_orders) == 1


def test_flatten_right_after_the_target_fills_sends_no_order(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock)
    runner.startup()
    runner.cycle()
    client.execute(client.order("LONG-ENTRY").order_id, 21050.25)
    clock.set(12, 0)
    runner.cycle()
    client.position_lag_reads = 3  # IBKR still reports +1 for a moment after the target fills
    clock.set(15, 44, 59)
    client.execute(client.order("LONG-TARGET").order_id, 21176.5)
    clock.set(15, 45, 0)
    runner.cycle()
    assert client.market_orders == [] and client.pos == 0
    assert runner.finished and csv_rows(tmp_path)[0]["exit_reason"] == "target"


def test_dry_run_places_nothing_and_keeps_no_state(tmp_path):
    clock = FakeClock(9, 45, 5)
    client = FakeClient(make_bars(), clock)
    runner = make_runner(tmp_path, client, clock, dry_run=True)
    runner.startup()
    runner.cycle()
    assert client.orders == {} and runner.finished
    assert not (tmp_path / "state.json").exists() and not (tmp_path / "trades.csv").exists()
    assert "dry_run_orders" in events(tmp_path, kind="dryrun")


def test_no_session_today_exits(tmp_path):
    clock = FakeClock(9, 0, day=date(2026, 12, 25))
    client = FakeClient(make_bars(day=date(2026, 12, 25)), clock)
    runner = make_runner(tmp_path, client, clock, sessions=[])
    runner.startup()
    assert runner.finished and client.orders == {}


# ---------------------------------------------------------------------------
# Client: paper-only guard, bar timestamps, order fields
# ---------------------------------------------------------------------------


class _Event:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self

    def emit(self, *args):
        for handler in self.handlers:
            handler(*args)


class FakeIB:
    def __init__(
        self,
        accounts=("DU1234567",),
        refuse_ports=(),
        what_if_result=None,
        quote=None,
        mkt_error=None,
        account_values=(),
        data_type=1,
    ):
        self.accounts = list(accounts)
        self.quote = quote
        self.mkt_error = mkt_error
        self.account_values = list(account_values)
        self.market_data_type = None
        self.data_type = data_type
        self.open_orders_delay = 0.0
        self.what_if_order = None
        self.refuse_ports = set(refuse_ports)
        self.what_if_result = what_if_result
        self.tried_ports = []
        self.connected = False
        self.placed = []
        self.execDetailsEvent = _Event()
        self.errorEvent = _Event()
        self._next = 1
        self.client = SimpleNamespace(getReqId=self._req_id)

    def _req_id(self):
        self._next += 1
        return self._next

    def connect(self, host, port, **kwargs):
        self.tried_ports.append(port)
        if port in self.refuse_ports:
            raise ConnectionRefusedError(61, f"Connect call failed ('{host}', {port})")
        self.connected = True

    def whatIfOrder(self, contract, order):
        self.what_if_order = order
        return self.what_if_result

    async def _open_orders(self):
        if self.open_orders_delay:
            import asyncio

            await asyncio.sleep(self.open_orders_delay)
        return []

    def reqOpenOrdersAsync(self):
        return self._open_orders()

    def accountValues(self):
        return self.account_values

    def reqMarketDataType(self, kind):
        self.market_data_type = kind

    def reqMktData(self, contract, *args):
        nan = float("nan")
        ticker = SimpleNamespace(
            bid=nan, ask=nan, last=nan, close=nan, marketDataType=self.data_type
        )
        if self.quote is not None:
            ticker.last = self.quote
        if self.mkt_error is not None:
            self.errorEvent.emit(9, self.mkt_error[0], self.mkt_error[1], contract)
        return ticker

    def cancelMktData(self, contract):
        pass

    def sleep(self, seconds):
        pass

    def disconnect(self):
        self.connected = False

    def isConnected(self):
        return self.connected

    def managedAccounts(self):
        return self.accounts

    def placeOrder(self, contract, order):
        self.placed.append(order)
        return SimpleNamespace(
            order=order,
            orderStatus=SimpleNamespace(status="PreSubmitted", filled=0.0, avgFillPrice=0.0),
            contract=contract,
        )

    def reqHistoricalData(self, contract, **kwargs):
        assert kwargs["formatDate"] == 2
        utc = datetime(2026, 12, 14, 14, 30, tzinfo=timezone.utc)
        return [
            SimpleNamespace(
                date=utc + timedelta(minutes=i), open=1.0, high=2.0, low=0.5, close=1.5, volume=10.0
            )
            for i in range(3)
        ]


def test_client_refuses_live_accounts_and_ports():
    with pytest.raises(NotPaperAccountError):
        IBKRFuturesClient(IBKRConfig(port=7496), ib=FakeIB()).connect()
    live = FakeIB(accounts=["U7654321"])
    with pytest.raises(NotPaperAccountError):
        IBKRFuturesClient(IBKRConfig(), ib=live).connect()
    assert not live.connected
    mixed = FakeIB(accounts=["DU1234567", "U7654321"])
    with pytest.raises(NotPaperAccountError):
        IBKRFuturesClient(IBKRConfig(), ib=mixed).connect()
    assert IBKRFuturesClient(IBKRConfig(), ib=FakeIB()).connect() == ["DU1234567"]


def test_bars_are_converted_to_eastern_time():
    client = IBKRFuturesClient(IBKRConfig(), ib=FakeIB())
    bars = client.get_1min_bars(SimpleNamespace(conId=1))
    assert bars["start"].iloc[0].strftime("%Y-%m-%d %H:%M %Z") == "2026-12-14 09:30 EST"
    assert bars["start"].dt.date.iloc[0] == DAY


def test_bracket_order_fields():
    ib = FakeIB()
    client = IBKRFuturesClient(IBKRConfig(), ib=ib)
    client.place_bracket(
        SimpleNamespace(conId=1), "BUY", 1, 21050.25, 20966.0, 21176.5, f"{PREFIX}-LONG"
    )
    parent, target, stop = ib.placed
    assert (parent.orderType, parent.auxPrice, parent.tif, parent.transmit) == (
        "STP",
        21050.25,
        "DAY",
        False,
    )
    assert parent.orderRef == f"{PREFIX}-LONG-ENTRY"
    assert (target.orderType, target.action, target.lmtPrice, target.parentId) == (
        "LMT",
        "SELL",
        21176.5,
        parent.orderId,
    )
    assert (stop.orderType, stop.action, stop.auxPrice, stop.parentId) == (
        "STP",
        "SELL",
        20966.0,
        parent.orderId,
    )
    assert target.transmit is False and stop.transmit is True
    assert stop.tif == target.tif == "GTC" and stop.outsideRth and target.outsideRth
    assert not parent.ocaGroup  # the runner, not an OCA group, cancels the other side


def test_client_tries_tws_then_gateway_paper_ports():
    ib = FakeIB(refuse_ports={7497})
    client = IBKRFuturesClient(IBKRConfig(), ib=ib)
    client.connect()
    assert ib.tried_ports == [7497, 4002] and client.port == 4002
    nothing = FakeIB(refuse_ports={7497, 4002})
    with pytest.raises(ConnectionError, match="7497.*4002"):
        IBKRFuturesClient(IBKRConfig(), ib=nothing).connect()


def test_what_if_reports_refusal_and_margin():
    refused = IBKRFuturesClient(IBKRConfig(), ib=FakeIB(what_if_result=[]))
    assert refused.what_if(SimpleNamespace(conId=1)) is None
    state = SimpleNamespace(initMarginChange="2615.5", maintMarginChange="2378.0", commission=0.62)
    ib = FakeIB(what_if_result=state)
    ok = IBKRFuturesClient(IBKRConfig(), ib=ib)
    assert ok.what_if(SimpleNamespace(conId=1)) == {
        "init_margin": 2615.5,
        "maint_margin": 2378.0,
        "commission": 0.62,
    }
    assert (
        ib.what_if_order.tif == "DAY"
    )  # blank TIF draws notice 10349, which ends the request empty


def test_resync_orders_times_out_instead_of_hanging():
    ib = FakeIB()
    assert IBKRFuturesClient(IBKRConfig(), ib=ib).resync_orders() is True
    ib.open_orders_delay = 5.0
    assert IBKRFuturesClient(IBKRConfig(), ib=ib).resync_orders(timeout=0.05) is False


def test_connect_with_retry_waits_for_tws_and_never_retries_live():
    t = {"now": 0.0}

    def sleep(seconds):
        t["now"] += seconds

    class Flaky:
        def __init__(self, failures):
            self.failures, self.calls = failures, 0

        def connect(self):
            self.calls += 1
            if self.calls <= self.failures:
                raise ConnectionError("refused")

    flaky = Flaky(failures=3)
    orb.connect_with_retry(flaky, 5, sleep=sleep, monotonic=lambda: t["now"])
    assert flaky.calls == 4
    t["now"] = 0.0
    with pytest.raises(ConnectionError):
        orb.connect_with_retry(Flaky(failures=99), 2, sleep=sleep, monotonic=lambda: t["now"])
    assert t["now"] == pytest.approx(120)

    class Live:
        calls = 0

        def connect(self):
            Live.calls += 1
            raise NotPaperAccountError("live")

    with pytest.raises(NotPaperAccountError):
        orb.connect_with_retry(Live(), 5, sleep=sleep, monotonic=lambda: t["now"])
    assert Live.calls == 1


def test_net_liquidation_is_reported_in_the_base_currency():
    values = [
        SimpleNamespace(tag="NetLiquidationByCurrency", currency="BASE", value="1000000.00"),
        SimpleNamespace(tag="NetLiquidation", currency="CAD", value="1000000.00"),
    ]
    client = IBKRFuturesClient(IBKRConfig(), ib=FakeIB(account_values=values))
    assert client.net_liquidation() == (1_000_000.0, "CAD")
    assert IBKRFuturesClient(IBKRConfig(), ib=FakeIB()).net_liquidation() is None


def test_realtime_data_status():
    contract = SimpleNamespace(conId=1)
    refused = FakeIB(mkt_error=(354, "Requested market data is not subscribed."))
    ok, detail = IBKRFuturesClient(IBKRConfig(), ib=refused).realtime_data_status(
        contract, wait_s=0.05
    )
    assert ok is False and "354" in detail and refused.market_data_type == 1
    live = FakeIB(quote=21000.25)
    assert (
        IBKRFuturesClient(IBKRConfig(), ib=live).realtime_data_status(contract, wait_s=0.05)[0]
        is True
    )
    quiet = FakeIB()
    assert (
        IBKRFuturesClient(IBKRConfig(), ib=quiet).realtime_data_status(contract, wait_s=0.05)[0]
        is None
    )
    # Seen on a paper account with no CME subscription: a 2186 warning, then delayed quotes.
    fallback = FakeIB(
        quote=21000.25,
        data_type=3,
        mkt_error=(
            2186,
            "Requested real-time market data requires additional subscription "
            "for API. You elected to receive delayed market data instead.",
        ),
    )
    ok, detail = IBKRFuturesClient(IBKRConfig(), ib=fallback).realtime_data_status(
        contract, wait_s=0.05
    )
    assert ok is False and "2186" in detail
    delayed = FakeIB(quote=21000.25, data_type=3)
    ok, detail = IBKRFuturesClient(IBKRConfig(), ib=delayed).realtime_data_status(
        contract, wait_s=0.05
    )
    assert ok is False and "delayed" in detail
