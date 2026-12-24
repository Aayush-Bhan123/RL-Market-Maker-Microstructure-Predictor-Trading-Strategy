"""Holiday and early-close handling for the live bots (2026-12-17).

Before: the session runner and gap fade assumed 09:30-16:00 every weekday. On Thu Dec 24
(13:00 close) the 15:45-15:58 end-of-day flattens would have fired three hours after the
close, the sleeves kept their 15:00 entry cutoff and gap fade ran into the evening; on
Fri Dec 25 (closed) the session would have run all day. The book was flattened before
weekends only on Fridays, and the sleeve flatten skipped Fridays altogether.

Fake calendar, fake clock and fake broker only: no network, no live state files.
"""
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.live import halt_flag
from src.live import market_hours as mh
from src.live.market_hours import ET, TradingDay, trading_day

REPO = Path(__file__).resolve().parents[1]

HOLIDAYS = {"2026-12-25", "2027-01-01", "2027-01-18"}
EARLY_CLOSES = {"2026-11-27": "13:00", "2026-12-24": "13:00"}


def _calendar_rows(start, end):
    """What Alpaca's /v2/calendar returns: one row per trading day, times in ET."""
    rows, d = [], date.fromisoformat(start)
    while d <= date.fromisoformat(end):
        key = d.isoformat()
        if d.weekday() < 5 and key not in HOLIDAYS:
            rows.append({"date": key, "open": "09:30", "close": EARLY_CLOSES.get(key, "16:00"),
                         "session_open": "0400", "session_close": "2000"})
        d += timedelta(days=1)
    return rows


class CalendarClient:
    def __init__(self, fail=0):
        self.fail, self.calendar_calls = fail, 0
        self.orders, self.positions = [], []

    def get_calendar(self, start, end):
        self.calendar_calls += 1
        if self.calendar_calls <= self.fail:
            raise OSError("nodename nor servname provided, or not known")
        return _calendar_rows(start, end)

    def get_clock(self):
        t = mh._now()
        day = trading_day(self, t.date(), log=lambda m: None)
        return {"is_open": bool(day and day.is_open(t)),
                "next_open": (day.open if day and t < day.open else t + timedelta(days=4)).isoformat()}

    def get_account(self):
        return {"equity": "4153.76", "cash": "4153.76", "buying_power": "8000"}

    def get_positions(self):
        return list(self.positions)

    def get_open_orders(self):
        return []

    def submit_order(self, symbol, side, qty, **kw):
        self.orders.append((symbol, side, qty))
        return {"id": f"o{len(self.orders)}", "status": "filled"}


def _et(y, mo, d, h=0, mi=0, s=0):
    return datetime(y, mo, d, h, mi, s, tzinfo=ET)


def _day(y, mo, d):
    return trading_day(CalendarClient(), date(y, mo, d), log=lambda m: None)


# ---------------------------------------------------------------- the calendar itself
def test_christmas_eve_is_an_early_close_before_a_four_day_break():
    eve = _day(2026, 12, 24)
    assert (eve.open, eve.close) == (_et(2026, 12, 24, 9, 30), _et(2026, 12, 24, 13, 0))
    assert eve.early_close and eve.close_shift_minutes == -180
    assert eve.next_session == date(2026, 12, 28) and eve.before_break
    assert [eve.shifted(t) for t in ("15:00", "15:45", "15:50", "15:55", "15:58")] == \
        ["12:00", "12:45", "12:50", "12:55", "12:58"]
    assert eve.is_open(_et(2026, 12, 24, 12, 59)) and not eve.is_open(_et(2026, 12, 24, 13, 0))


def test_holidays_have_no_session_and_ordinary_days_are_unchanged():
    assert _day(2026, 12, 25) is None and _day(2027, 1, 1) is None
    thu = _day(2026, 12, 17)
    assert not thu.early_close and not thu.before_break and thu.shifted("15:45") == "15:45"
    assert _day(2026, 12, 18).before_break                          # Friday
    assert _day(2026, 12, 31).next_session == date(2027, 1, 4)      # New Year's Day off


def test_calendar_outage_is_retried_then_falls_back_to_weekday_hours(monkeypatch):
    monkeypatch.setattr(mh, "_sleep", lambda s: None)
    eve = trading_day(CalendarClient(fail=2), date(2026, 12, 24), attempts=3, log=lambda m: None)
    assert eve.close == _et(2026, 12, 24, 13, 0) and eve.source == "calendar"
    said = []
    eve = trading_day(CalendarClient(fail=9), date(2026, 12, 24), attempts=2, log=said.append)
    assert eve.source != "calendar" and eve.close == _et(2026, 12, 24, 16, 0)
    assert "early closes are not known" in said[-1]
    assert trading_day(CalendarClient(fail=9), date(2026, 12, 19), log=lambda m: None) is None


# ---------------------------------------------------------------- the session runner
def _script(name):
    key = f"_live_script_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


class Clock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += timedelta(seconds=seconds)


@pytest.fixture
def ms(tmp_path, monkeypatch):
    mod = _script("monday_session")
    monkeypatch.setattr(mod, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(mod, "ACTIVE_SESSION_FILE", str(tmp_path / "active_session.json"))
    monkeypatch.setattr(mod.halt_flag, "clear_halt", lambda: None)
    monkeypatch.setattr(mod, "load_env", lambda: None)              # never read .env in tests
    clock = Clock(_et(2026, 12, 24, 9, 15))
    monkeypatch.setattr(mod, "now_et", clock.now)
    monkeypatch.setattr(mod.time, "sleep", clock.sleep)
    monkeypatch.setattr(mh, "_now", clock.now)
    monkeypatch.setattr(mh, "_sleep", clock.sleep)
    mod.clock = clock
    return mod


def _events(session):
    with open(session.logger.path) as fh:
        return [json.loads(line) for line in fh]


def _run_main(ms, monkeypatch, client, argv=()):
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_API_SECRET", "s")
    monkeypatch.setenv("ALPACA_BASE_URL", "https://paper-api.example")
    monkeypatch.setattr(sys, "argv", ["monday_session.py", "--pairs", "AAA/BBB", *argv])
    monkeypatch.setattr(ms, "AlpacaRestClient", lambda cfg: client)
    built = []

    class Session:
        def __init__(self, **kw):
            built.append(kw)

        def run_session(self):
            pass

    monkeypatch.setattr(ms, "MultiPairSession", Session)
    ms.main()
    return built


def test_no_session_on_a_market_holiday(ms, monkeypatch, tmp_path, capsys):
    ms.clock.t = _et(2026, 12, 25, 9, 15)                          # Christmas Day, a Friday
    assert _run_main(ms, monkeypatch, CalendarClient()) == []      # before: traded all day
    assert "Market closed today" in capsys.readouterr().out
    assert not list(tmp_path.glob("session_*.jsonl"))


def test_session_is_given_the_early_close(ms, monkeypatch):
    built = _run_main(ms, monkeypatch, CalendarClient())
    day = built[0]["trading_day"]
    assert day.close == _et(2026, 12, 24, 13, 0) and day.next_session == date(2026, 12, 28)


def _session(ms, client, day, **risk):
    risk = ms.OvernightRiskConfig(enabled=True, vol_spike_flatten=False, **risk)
    session = ms.MultiPairSession(client, pairs=[], use_regime=False, overnight_risk=risk,
                                  trading_day=day)
    session._start_equity = 4153.76
    return session


def test_session_stops_at_the_early_close_after_flattening(ms):
    client = CalendarClient()
    client.positions = [{"symbol": "SNAP", "qty": "43"}]          # a gap-fade name
    ms.clock.t = _et(2026, 12, 24, 12, 40)
    session = _session(ms, client, _day(2026, 12, 24))
    session.run_session()
    events = _events(session)
    cycles = [e["ts_et"] for e in events if e["event"] == "snapshot"]
    assert cycles[0] == "12:40:00" and cycles[-1] == "12:59:00"   # before: kept polling to 16:00
    flat = next(e for e in events if e["event"] == "overnight_flatten")
    assert flat["ts_et"] == "12:55:00" and "closed until Mon Dec 28" in flat["reason"]
    sleeve = next(e for e in events if e["event"] == "sleeve_flatten")
    assert sleeve["ts_et"] == "12:50:00" and client.orders[0] == ("SNAP", "sell", 43)
    assert events[-1]["event"] == "session_end"


def test_end_of_day_checks_move_with_the_close(ms):
    eve = _session(ms, CalendarClient(), _day(2026, 12, 24), weekend_flatten=False)
    thu = _session(ms, CalendarClient(), _day(2026, 12, 17), weekend_flatten=False)
    ms.clock.t = _et(2026, 12, 24, 12, 44)
    assert not eve._overnight_risk_check(-500).flatten
    ms.clock.t = _et(2026, 12, 24, 12, 45)
    assert eve._overnight_risk_check(-500).flatten                 # before: not until 15:45
    ms.clock.t = _et(2026, 12, 17, 12, 45)
    assert not thu._overnight_risk_check(-500).flatten              # ordinary days unchanged
    ms.clock.t = _et(2026, 12, 17, 15, 45)
    assert thu._overnight_risk_check(-500).flatten


def test_book_is_flattened_before_holidays_not_only_on_fridays(ms):
    ms.clock.t = _et(2026, 12, 31, 15, 55)                          # Thu; Jan 1 closed
    decision = _session(ms, CalendarClient(), _day(2026, 12, 31))._overnight_risk_check(0.0)
    assert decision.flatten and "closed until Mon Jan 04" in decision.reason
    ms.clock.t = _et(2026, 12, 17, 15, 55)                          # ordinary Thursday: hold pairs
    assert not _session(ms, CalendarClient(), _day(2026, 12, 17))._overnight_risk_check(0.0).flatten
    ms.clock.t = _et(2026, 12, 18, 15, 55)
    decision = _session(ms, CalendarClient(), _day(2026, 12, 18))._overnight_risk_check(0.0)
    assert decision.flatten and "weekend flatten into Friday close" in decision.reason


def test_sleeves_are_flattened_on_fridays_too(ms):
    client = CalendarClient()
    client.positions = [{"symbol": "LYFT", "qty": "11"}, {"symbol": "GM", "qty": "-2"}]
    ms.clock.t = _et(2026, 12, 18, 15, 51)                          # Dec 4 kept COIN, GM, LYFT
    session = _session(ms, client, _day(2026, 12, 18), check_after="23:59")
    session._poll_cycle(1)
    assert sorted(client.orders) == [("GM", "buy", 2), ("LYFT", "sell", 11)]


# ---------------------------------------------------------------- sleeves
def test_late_entry_cutoff_moves_with_the_close():
    noon = _et(2026, 12, 24, 12, 5)
    assert not halt_flag.late_entry_blocked("15:00", now=noon)
    assert halt_flag.late_entry_blocked("15:00", close_shift_minutes=-180, now=noon)


@pytest.fixture
def gf(monkeypatch):
    mod = _script("gap_fade")
    clock = Clock(_et(2026, 12, 24, 9, 16, 30))
    monkeypatch.setattr(mh, "_now", clock.now)
    monkeypatch.setattr(mh, "_sleep", clock.sleep)
    monkeypatch.setattr(mod, "_time", SimpleNamespace(sleep=clock.sleep))
    monkeypatch.setattr(mod.halt_flag, "read_halt", lambda: None)
    monkeypatch.setattr(mod, "_load_state", lambda: [])
    monkeypatch.setattr(mod, "_save_state", lambda *a, **k: None)    # never touch the live state file
    monkeypatch.setattr(mod, "AlpacaRestClient", lambda cfg: CalendarClient())
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_API_SECRET", "s")
    monkeypatch.setenv("ALPACA_BASE_URL", "https://paper-api.example")
    monkeypatch.setattr(sys, "argv", ["gap_fade.py"])
    scans = []

    def scan(client, trades, *a, close_shift_minutes=0, **k):
        scans.append((clock.t.strftime("%H:%M"), close_shift_minutes))
        return trades

    monkeypatch.setattr(mod, "open_new_fades", scan)
    mod.clock, mod.scans = clock, scans
    return mod


def test_gap_fade_stops_at_the_early_close(gf):
    assert gf.main() == 0
    assert gf.scans[0] == ("09:31", -180)
    assert gf.scans[-1][0] < "13:00" and gf.clock.t < _et(2026, 12, 24, 13, 30)  # before: ran to 16:00


def test_gap_fade_skips_market_holidays(gf):
    gf.clock.t = _et(2026, 12, 25, 9, 16)
    assert gf.main() == 0 and gf.scans == []
