"""Gap fade prices from the last trade, not the IEX quote midpoint (2026-12-24).

Over 140 entries (June-December) the midpoint was a median 2.2% from the fill, and 83 entries
had no real 5% gap. The numbers below follow COIN on Dec 22: midpoint $91.85, filled at $94.07.

Fake broker only; nothing touches the network or live state.
"""

import importlib.util
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient

REPO = Path(__file__).resolve().parents[1]
PREV_CLOSE = 96.82


def _script(name):
    key = f"_live_script_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


class Broker:
    def __init__(self, last, bid, ask, age_s=1, held=0):
        self.last, self.bid, self.ask, self.age_s, self.held = last, bid, ask, age_s, held
        self.orders = []

    def fetch_recent_bars(self, symbol, limit, timeframe):
        return pd.DataFrame({"close": [97.0, PREV_CLOSE, self.last]})

    def fetch_latest_trade(self, symbol):
        return {
            "price": self.last,
            "time": datetime.now(timezone.utc) - timedelta(seconds=self.age_s),
        }

    def fetch_latest_quote(self, symbol):
        return {"bid": self.bid, "ask": self.ask}

    def get_positions(self):
        return [{"symbol": "COIN", "qty": str(self.held)}] if self.held else []

    def submit_order(self, symbol, side, qty, **kw):
        self.orders.append((symbol, side, qty))
        return {"id": "1"}


@pytest.fixture
def gf(monkeypatch):
    mod = _script("gap_fade")
    monkeypatch.setattr(mod.halt_flag, "late_entry_blocked", lambda *a, **k: False)
    return mod


def _scan(gf, broker):
    return gf.open_new_fades(
        broker, [], ["COIN"], gap_threshold=0.05, notional=200.0, max_concurrent=5, dry_run=False
    )


def _long(gf):
    return gf.GapTrade(
        symbol="COIN",
        side="long",
        qty=2,
        entry_date=gf.today_et_str(),
        entry_time="",
        entry_price=91.50,
        gap_pct=-0.055,
        prev_close=PREV_CLOSE,
    )


def _manage(gf, broker):
    return gf.manage_existing(
        broker,
        [_long(gf)],
        stop_loss_pct=0.03,
        take_profit_fill=0.5,
        max_hold_days=3,
        dry_run=False,
    )


def test_the_midpoint_of_a_wide_quote_no_longer_makes_a_gap(gf):
    broker = Broker(last=94.07, bid=88.00, ask=95.70)  # midpoint 91.85, a "-5.1% gap"
    assert gf.detect_gaps(broker, ["COIN"], 0.05) == []  # really -2.8%


@pytest.mark.parametrize("bid, ask", [(91.48, 91.53), (88.00, 95.70), (0.0, 91.52)])
def test_a_real_gap_is_entered_at_the_last_trade_whatever_iex_quotes(gf, bid, ask):
    # tight, wide or one-sided: a 1% quote rule would have dropped 20 of 57 real gaps, while
    # the all-exchange spread at those moments was never over 1%
    broker = Broker(last=91.50, bid=bid, ask=ask)
    trades = _scan(gf, broker)
    assert broker.orders == [("COIN", "buy", 2)] and trades[0].entry_price == 91.50


def test_a_stale_last_trade_is_not_a_price(gf):
    broker = Broker(last=91.50, bid=91.48, ask=91.53, age_s=600, held=2)
    assert gf.detect_gaps(broker, ["COIN"], 0.05) == [] and _scan(gf, broker) == []
    assert len(_manage(gf, broker)) == 1 and broker.orders == []


def test_exits_follow_the_last_trade_even_when_the_quote_is_wide(gf):
    phantom = Broker(last=91.60, bid=95.00, ask=97.00, held=2)  # midpoint says take profit
    assert len(_manage(gf, phantom)) == 1 and phantom.orders == []
    real = Broker(last=95.00, bid=88.00, ask=97.00, held=2)  # two thirds of the gap filled
    assert _manage(gf, real) == [] and real.orders == [("COIN", "sell", 2)]


def test_latest_trade_reads_alpacas_reply(monkeypatch):
    client = AlpacaRestClient(
        AlpacaConfig(
            api_key="k",
            api_secret="s",
            base_url="https://paper-api.example",
            data_base_url="https://data.example",
            feed="iex",
        )
    )
    reply = {"symbol": "COIN", "trade": {"p": 94.07, "s": 2, "t": "2026-12-22T16:17:19.123456789Z"}}
    urls = []
    monkeypatch.setattr(client, "_request", lambda method, url, **kw: urls.append(url) or reply)
    assert client.fetch_latest_trade("COIN") == {
        "price": 94.07,
        "time": datetime(2026, 12, 22, 16, 17, 19, tzinfo=timezone.utc),
    }
    assert urls == ["https://data.example/v2/stocks/COIN/trades/latest"]
    monkeypatch.setattr(client, "_request", lambda *a, **k: {"message": "no data"})
    assert client.fetch_latest_trade("COIN") is None

    def offline(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(client, "_request", offline)
    assert client.fetch_latest_trade("COIN") is None
