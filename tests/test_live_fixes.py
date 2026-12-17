"""Regression tests for three live-bot fixes (2026-12-17): the Eastern-time clock, gap-fade state
reconciliation, and the hedge-ratio sign guard. Fake broker clients only; no network."""
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.live.alpaca_paper as AP

REPO = Path(__file__).resolve().parents[1]


def _script(name):
    """Import a script from scripts/ (registered first: its dataclasses look themselves up)."""
    key = f"_live_script_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- clock
def test_session_clock_follows_daylight_saving():
    ms = _script("monday_session")
    winter = datetime(2026, 12, 17, 14, 30, tzinfo=timezone.utc).astimezone(ms.ET)
    summer = datetime(2026, 6, 17, 13, 30, tzinfo=timezone.utc).astimezone(ms.ET)
    assert (winter.hour, winter.minute) == (9, 30)          # EST, UTC-5
    assert (summer.hour, summer.minute) == (9, 30)          # EDT, UTC-4


# ---------------------------------------------------------------- gap fade
class FakeGapClient:
    def __init__(self, positions=None, fail=False):
        self.positions, self.fail, self.orders = positions or [], fail, []

    def get_positions(self):
        if self.fail:
            raise RuntimeError("timeout")
        return self.positions

    def submit_order(self, symbol, side, qty, **kw):
        self.orders.append((symbol, side, qty))
        return {"id": "x"}


@pytest.fixture(scope="module")
def gf():
    return _script("gap_fade")


def _trade(gf, sym="LCID", side="long", qty=28):
    return gf.GapTrade(symbol=sym, side=side, qty=qty, entry_date="2026-07-22", entry_time="",
                       entry_price=6.935, gap_pct=-0.08, prev_close=7.5)


def test_gap_fade_exit_after_outside_flatten_sends_nothing(gf):
    client = FakeGapClient(positions=[])                    # the 15:50 flatten already sold it
    assert gf._exit_fade(client, _trade(gf), "max-hold", dry_run=False) is True
    assert client.orders == []                              # before the fix: sell 28 -> a new short


def test_gap_fade_exit_is_capped_at_the_broker_position(gf):
    client = FakeGapClient(positions=[{"symbol": "LCID", "qty": "10", "side": "long"}])
    assert gf._exit_fade(client, _trade(gf), "stop", dry_run=False) is True
    assert client.orders == [("LCID", "sell", 10)]


def test_gap_fade_never_flips_an_opposite_position(gf):
    client = FakeGapClient(positions=[{"symbol": "COIN", "qty": "2", "side": "long"}])
    assert gf._exit_fade(client, _trade(gf, "COIN", "short", 2), "take-profit", dry_run=False) is True
    assert client.orders == []


def test_gap_fade_lookup_failure_keeps_state_and_sends_nothing(gf):
    client = FakeGapClient(fail=True)
    assert gf._exit_fade(client, _trade(gf), "stop", dry_run=False) is False
    assert client.orders == []
    assert gf.broker_positions(client) is None


def test_gap_fade_reconcile_drops_and_shrinks(gf):
    trades = [_trade(gf, "LCID", "long", 28), _trade(gf, "COIN", "short", 2), _trade(gf, "GM", "long", 5)]
    held = {"COIN": -1.0, "GM": 5.0}
    kept = gf.reconcile_with_broker(trades, held)
    assert [(t.symbol, t.qty) for t in kept] == [("COIN", 1), ("GM", 5)]


def test_gap_fade_normal_exit_unchanged(gf):
    client = FakeGapClient(positions=[{"symbol": "GM", "qty": "5", "side": "long"}])
    assert gf._exit_fade(client, _trade(gf, "GM", "long", 5), "stop", dry_run=False) is True
    assert client.orders == [("GM", "sell", 5)]
    dry = FakeGapClient(fail=True)                          # dry runs never query or order
    assert gf._exit_fade(dry, _trade(gf), "stop", dry_run=True) is True and dry.orders == []


# ---------------------------------------------------------------- pairs hedge sign
class FakePairsClient:
    def __init__(self, closes):
        self.closes, self.orders = closes, []

    def get_account(self):
        return {"equity": "5000", "last_equity": "5000", "trading_blocked": False}

    def fetch_recent_bars(self, symbol, limit=252, timeframe="1Day"):
        c = self.closes[symbol][-limit:]
        ts = pd.bdate_range(end="2026-12-16", periods=len(c), tz="UTC")
        return pd.DataFrame({"timestamp": ts, "open": c, "high": c, "low": c, "close": c, "volume": 1e6})

    def get_position(self, symbol):
        return None

    def get_positions(self):
        return []

    def get_open_orders(self):
        return []

    def submit_order(self, symbol, side, qty, **kw):
        self.orders.append((symbol, side, qty))
        return {"id": str(len(self.orders)), "status": "filled", "filled_qty": str(qty)}

    def get_order(self, order_id):                          # every order fills at once
        symbol, side, qty = self.orders[int(order_id) - 1]
        return {"id": order_id, "symbol": symbol, "status": "filled", "filled_qty": str(qty)}


def _pair_prices(beta, seed=0, n=252):
    rng = np.random.default_rng(seed)
    b = 50 + np.cumsum(rng.normal(0, 0.5, n))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = 0.5 * s[t - 1] + rng.normal(0, 0.5)
    a = (150.0 if beta < 0 else 20.0) + beta * b + s
    a[-1] -= 3.0                                            # spread far below its mean: a long signal
    return {"AAA": a, "BBB": b}


def _bot(client, tmp_path):
    return AP.AlpacaPairsPaperBot(client, ("AAA", "BBB"), signal_mode="zscore", use_guardrails=False,
                                  use_limit_orders=False, pair_state_dir=str(tmp_path))


def test_pairs_bot_blocks_entries_with_a_negative_hedge_ratio(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(AP.time, "sleep", lambda s: None)
    client = FakePairsClient(_pair_prices(-1.0))
    _bot(client, tmp_path).run_once(dry_run=False)
    out = capsys.readouterr().out
    assert "signal=long" in out and "hedge ratio" in out and "<= 0" in out
    assert client.orders == []                              # before the fix: buy AAA and SELL BBB


def test_pairs_bot_still_opens_with_a_positive_hedge_ratio(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(AP.time, "sleep", lambda s: None)
    client = FakePairsClient(_pair_prices(+1.0))
    _bot(client, tmp_path).run_once(dry_run=False)
    assert "signal=long" in capsys.readouterr().out
    assert [(s, side) for s, side, _ in client.orders] == [("AAA", "buy"), ("BBB", "sell")]
