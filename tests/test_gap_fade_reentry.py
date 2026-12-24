"""Gap fade trades a symbol at most once a day (2026-12-24).

On Dec 21 GM was closed for profit and shorted again in the same cycle, on the same gap.

Fake broker and clock; the state file is redirected to tmp, so no live state is touched.
"""
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.live import market_hours as mh

REPO = Path(__file__).resolve().parents[1]


def _script(name):
    key = f"_live_script_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


class Broker:
    """GM with scripted trade prices and a tight quote; positions follow the orders."""

    def __init__(self, prices):
        self.prices, self.positions, self.orders = list(prices), {}, []
        self.last = self.prices[0]

    def get_calendar(self, start, end):
        return [{"date": d, "open": "09:30", "close": "16:00"} for d in ("2026-12-28", "2026-12-29")]

    def get_clock(self):
        return {"is_open": True}

    def get_positions(self):
        return [{"symbol": s, "qty": str(q)} for s, q in self.positions.items() if q]

    def fetch_recent_bars(self, symbol, limit, timeframe):
        return pd.DataFrame({"close": [85.0, 85.09, 86.0]})      # previous close 85.09

    def fetch_latest_trade(self, symbol):
        self.last = self.prices.pop(0) if len(self.prices) > 1 else self.prices[0]
        return {"price": self.last, "time": datetime.now(timezone.utc)}

    def fetch_latest_quote(self, symbol):
        return {"bid": self.last, "ask": self.last}

    def submit_order(self, symbol, side, qty, **kw):
        self.orders.append((symbol, side, qty))
        self.positions[symbol] = self.positions.get(symbol, 0) + (qty if side == "buy" else -qty)
        return {"id": str(len(self.orders)), "status": "filled"}


@pytest.fixture
def gf(tmp_path, monkeypatch):
    mod = _script("gap_fade")
    clock = SimpleNamespace(t=datetime(2026, 12, 28, 9, 31, tzinfo=mh.ET))

    def sleep(seconds):
        clock.t += timedelta(seconds=seconds)

    monkeypatch.setattr(mod, "STATE_DIR", str(tmp_path))
    monkeypatch.setattr(mod, "STATE_PATH", str(tmp_path / "gap_fade.json"))
    monkeypatch.setattr(mh, "_now", lambda: clock.t)
    monkeypatch.setattr(mh, "_sleep", sleep)
    monkeypatch.setattr(mod, "_time", SimpleNamespace(sleep=sleep, time=lambda: 0))
    monkeypatch.setattr(mod, "today_et_str", lambda: clock.t.strftime("%Y-%m-%d"))
    monkeypatch.setattr(mod, "trading_days_since", lambda d: 0)
    monkeypatch.setattr(mod.halt_flag, "read_halt", lambda: None)
    monkeypatch.setattr(mod.halt_flag, "late_entry_blocked", lambda *a, **k: False)
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_API_SECRET", "s")
    monkeypatch.setenv("ALPACA_BASE_URL", "https://paper-api.example")
    mod.clock = clock
    return mod


def _run(gf, monkeypatch, broker, cycles):
    monkeypatch.setattr(gf, "AlpacaRestClient", lambda cfg: broker)
    monkeypatch.setattr(sys, "argv", ["gap_fade.py", "--watchlist", "GM", "--cycles", str(cycles)])
    assert gf.main() == 0


def test_a_symbol_closed_for_profit_is_not_faded_again_the_same_day(gf, monkeypatch):
    # entry at 89.52; exit check 87.18 (take profit); then the scan sees 89.46 again
    broker = Broker([89.52, 87.18, 89.46])
    _run(gf, monkeypatch, broker, cycles=3)
    assert broker.orders == [("GM", "sell", 2), ("GM", "buy", 2)]    # before: a third, "sell"
    state = json.load(open(gf.STATE_PATH))
    assert state["trades"] == [] and state["traded_today"] == {"date": "2026-12-28", "symbols": ["GM"]}

    gf.clock.t = datetime(2026, 12, 29, 9, 31, tzinfo=mh.ET)          # next day: a new gap counts
    _run(gf, monkeypatch, broker, cycles=1)
    assert broker.orders[-1] == ("GM", "sell", 2) and len(broker.orders) == 3


def _seed_state(gf, entry_date):
    trade = gf.GapTrade(symbol="GM", side="short", qty=2, entry_date=entry_date,
                        entry_time=f"{entry_date}T14:31:00+00:00", entry_price=89.52,
                        gap_pct=0.052, prev_close=85.09)
    gf._save_state([trade], set())


def test_a_position_flattened_last_evening_can_be_faded_again(gf, monkeypatch):
    _seed_state(gf, "2026-12-24")                                    # sleeve flatten closed it
    broker = Broker([89.46])
    _run(gf, monkeypatch, broker, cycles=1)
    assert broker.orders == [("GM", "sell", 2)]


def test_a_position_closed_elsewhere_today_is_not_reopened(gf, monkeypatch):
    _seed_state(gf, "2026-12-28")                                    # entered today, then flattened
    broker = Broker([89.46])
    _run(gf, monkeypatch, broker, cycles=2)
    assert broker.orders == []
