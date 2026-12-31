"""Regression tests for the second round of live-bot fixes (2026-12-17):

1. pair entries are all-or-nothing (no one-legged positions, no stacked orders);
2. the cointegration gate is decided once a day on completed bars;
3. no leg can exceed the per-leg notional cap;
4. a network error no longer ends the session, and is never read as "no position";
5. the side strategies wait for the open instead of exiting before 09:30;
6. the daily loss limit closes every position, not only the pairs (2026-12-29).

Fake brokers and fake clocks only: no network, and no live state files are touched.
"""

import io
import json
import socket
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import src.live.alpaca_client as AC
import src.live.alpaca_paper as AP
from scripts.live import gap_fade, monday_session, sector_rotation, vol_meanrev
from src.live import halt_flag


# ---------------------------------------------------------------- fake broker
class FakeBroker:
    """Market orders fill at once. Limit orders per symbol: "fill" (default), "never" (rest
    until cancelled) or "reject" (every order on that symbol is refused)."""

    def __init__(self, closes, fills=None, end="2026-12-16"):
        self.closes, self.fills, self.end = closes, fills or {}, end
        self.positions, self.orders, self.log, self.cancelled = {}, {}, [], []

    def get_account(self):
        return {"equity": "5000", "last_equity": "5000", "trading_blocked": False}

    def fetch_recent_bars(self, symbol, limit=252, timeframe="1Day"):
        c = self.closes[symbol][-limit:]
        ts = pd.bdate_range(end=self.end, periods=len(c), tz="UTC")
        return pd.DataFrame(
            {"timestamp": ts, "open": c, "high": c, "low": c, "close": c, "volume": 1e6}
        )

    def fetch_latest_quote(self, symbol):
        px = float(self.closes[symbol][-1])
        return {"bid": px - 0.05, "ask": px + 0.05, "bid_size": 1, "ask_size": 1}

    def get_position(self, symbol):
        q = self.positions.get(symbol, 0)
        if q == 0:
            return None
        return {
            "symbol": symbol,
            "qty": str(abs(q)),
            "side": "long" if q > 0 else "short",
            "unrealized_pl": "0",
            "market_value": str(abs(q) * float(self.closes[symbol][-1])),
        }

    def get_positions(self):
        return [p for p in (self.get_position(s) for s in list(self.positions)) if p]

    def get_open_orders(self):
        return [dict(o) for o in self.orders.values() if o["status"] in ("new", "partially_filled")]

    def _fill(self, order, qty):
        sign = 1 if order["side"] == "buy" else -1
        self.positions[order["symbol"]] = self.positions.get(order["symbol"], 0) + sign * qty
        order["filled_qty"] = str(int(order["filled_qty"]) + qty)
        order["status"] = (
            "filled" if int(order["filled_qty"]) >= order["qty"] else "partially_filled"
        )

    def add_resting(self, symbol, side, qty, cid):
        oid = f"o{len(self.orders) + 1}"
        self.orders[oid] = {
            "id": oid,
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "type": "limit",
            "client_order_id": cid,
            "status": "new",
            "filled_qty": "0",
        }
        return oid

    def submit_order(
        self,
        symbol,
        side,
        qty,
        order_type="market",
        time_in_force="day",
        client_order_id=None,
        limit_price=None,
    ):
        self.log.append((symbol, side, int(qty), order_type, client_order_id or ""))
        mode = self.fills.get(symbol, "fill")
        if mode == "reject":
            raise RuntimeError("Alpaca POST /v2/orders failed: 403 rejected")
        oid = self.add_resting(symbol, side, int(qty), client_order_id or "")
        order = self.orders[oid]
        order["type"] = order_type
        if order_type == "market" or mode == "fill":
            self._fill(order, int(qty))
        return dict(order)

    def get_order(self, order_id):
        return dict(self.orders[order_id])

    def cancel_order(self, order_id):
        order = self.orders[order_id]
        if order["status"] in ("new", "partially_filled"):
            order["status"] = "canceled"
        self.cancelled.append(order_id)
        return {}


def _prices(beta, a_level=None, b_level=50.0, b_step=0.5, n=260, seed=0, shock=-3.0):
    """Cointegrated pair: AAA = level + beta * BBB + AR(1) noise; the last AAA bar is pushed
    `shock` dollars off, so the spread is far below its mean (a long-spread signal)."""
    rng = np.random.default_rng(seed)
    b = b_level + np.cumsum(rng.normal(0, b_step, n))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = 0.5 * s[t - 1] + rng.normal(0, 0.5)
    a0 = a_level if a_level is not None else 20.0 + beta * b_level
    a = a0 + beta * (b - b_level) + s
    a[-1] += shock
    return {"AAA": a, "BBB": b}


def _bot(broker, tmp_path, limit=False):
    return AP.AlpacaPairsPaperBot(
        broker,
        ("AAA", "BBB"),
        signal_mode="zscore",
        use_guardrails=False,
        use_limit_orders=limit,
        pair_state_dir=str(tmp_path),
    )


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(AP.time, "sleep", lambda s: None)


# ---------------------------------------------------------------- 1. all-or-nothing entries
def test_entry_with_one_leg_unfilled_is_finished_at_market(tmp_path, no_sleep):
    broker = FakeBroker(_prices(1.0), fills={"BBB": "never"})  # BBB's limit order just rests
    _bot(broker, tmp_path, limit=True).run_once()
    q1, q2 = broker.log[0][2], broker.log[1][2]
    assert broker.positions == {"AAA": q1, "BBB": -q2}  # before: AAA alone, then "mismatch"
    assert len(broker.cancelled) == 1  # the resting BBB order was cancelled
    assert broker.log[-1][:4] == ("BBB", "sell", q2, "market") and broker.log[-1][4].startswith(
        "complete-BBB-"
    )
    assert (tmp_path / "AAA_BBB.json").exists()


def test_entry_with_no_fills_is_cancelled_and_stays_flat(tmp_path, no_sleep):
    broker = FakeBroker(_prices(1.0), fills={"AAA": "never", "BBB": "never"})
    _bot(broker, tmp_path, limit=True).run_once()
    assert all(q == 0 for q in broker.positions.values())
    assert len(broker.cancelled) == 2  # before: both left resting
    assert [o[3] for o in broker.log] == ["limit", "limit"]  # nothing sent at market
    assert not (tmp_path / "AAA_BBB.json").exists()


def test_rejected_hedge_leg_unwinds_the_first_leg(tmp_path, no_sleep):
    broker = FakeBroker(_prices(1.0), fills={"BBB": "reject"})
    _bot(broker, tmp_path, limit=True).run_once()  # before: raised with AAA held alone
    assert broker.positions.get("AAA", 0) == 0 and broker.positions.get("BBB", 0) == 0
    assert broker.log[-1][4].startswith("unwind-AAA-")


def test_open_orders_of_the_bot_block_new_orders(tmp_path, no_sleep, capsys):
    broker = FakeBroker(_prices(1.0))
    oid = broker.add_resting("AAA", "buy", 2, "long-AAA-1700000000")  # leftover entry from this bot
    _bot(broker, tmp_path).run_once()
    assert broker.log == []  # before: a second entry stacked on top
    assert broker.cancelled == [oid]
    assert "[ORDERS]" in capsys.readouterr().out


def test_other_strategies_orders_do_not_block_the_pair(tmp_path, no_sleep):
    broker = FakeBroker(_prices(1.0))
    broker.add_resting("BBB", "buy", 3, "gap-entry-1700000000-BBB")  # not this bot's order
    _bot(broker, tmp_path).run_once()
    assert [(s, side) for s, side, *_ in broker.log] == [("AAA", "buy"), ("BBB", "sell")]
    assert broker.cancelled == []


# ---------------------------------------------------------------- 2. gate once a day
def test_cointegration_gate_is_decided_once_a_day_on_completed_bars(
    tmp_path, no_sleep, monkeypatch
):
    broker = FakeBroker(_prices(1.0))
    bot = _bot(broker, tmp_path)
    seen = []
    real = bot.strategy.find_cointegrated_pairs

    def spy(data, pvalue_threshold):
        seen.append((len(data), data.index[-1]))
        return real(data, pvalue_threshold=pvalue_threshold)

    monkeypatch.setattr(bot.strategy, "find_cointegrated_pairs", spy)
    monkeypatch.setattr(
        AP, "_et_today", lambda: "2026-12-16", raising=False
    )  # last fake bar = today's
    for _ in range(3):
        bot.run_once()
    assert len(seen) == 1  # before: once per cycle
    n, last = seen[0]
    assert n == 252 and last == pd.Timestamp("2026-12-15", tz="UTC")  # today's forming bar left out
    monkeypatch.setattr(AP, "_et_today", lambda: "2026-12-17", raising=False)
    bot.run_once()
    assert len(seen) == 2  # a new day decides again


# ---------------------------------------------------------------- 3. per-leg cap
def test_hedge_leg_is_capped_at_the_per_leg_limit(tmp_path, no_sleep, capsys):
    closes = _prices(3.8, a_level=91.0, b_level=81.0, b_step=0.1)  # IEF/SHY-like
    broker = FakeBroker(closes)
    _bot(broker, tmp_path).run_once()
    px = {s: float(c[-1]) for s, c in closes.items()}
    assert len(broker.log) == 2
    assert all(q * px[s] <= 500.0 for s, _, q, *_ in broker.log)  # before: 16 BBB = about $1,300
    assert "[SIZE] legs capped" in capsys.readouterr().out


def test_pair_that_cannot_fit_under_the_cap_is_not_opened(tmp_path, no_sleep, capsys):
    closes = _prices(3.76, a_level=150.0, b_level=454.0, b_step=0.3)  # INTC/AMD-like hedge
    broker = FakeBroker(closes)
    _bot(broker, tmp_path).run_once()
    assert broker.log == []  # before: thousands of $ in BBB
    assert "[SIZE] entry blocked" in capsys.readouterr().out


def test_cap_rehedges_leg_two_before_cutting_leg_one():
    bot = AP.AlpacaPairsPaperBot(None, ("PSX", "VLO"), use_guardrails=False)
    pair = AP.Pair("PSX", "VLO", 0.58, 0.07, 10.0, 0.0, 1.0)
    assert bot._cap_leg_notional(1, 1, 248.56, 353.30, pair) == (1, 1)  # under the cap: unchanged
    assert bot._cap_leg_notional(2, 2, 248.56, 353.30, pair) == (2, 1)  # $707 of VLO re-hedged to 1
    ief = AP.Pair("IEF", "SHY", 3.765, 0.05, 10.0, 0.0, 1.0)
    assert bot._cap_leg_notional(4, 16, 91.25, 81.36, ief) == (1, 4)


# ---------------------------------------------------------------- 4. network errors
class _Resp:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


def _client():
    cfg = AC.AlpacaConfig(
        base_url="https://paper-api.example",
        data_base_url="https://data.example",
        api_key="k",
        api_secret="s",
    )
    return AC.AlpacaRestClient(cfg)


def _dns_error():
    return AC.error.URLError(socket.gaierror(8, "nodename nor servname provided, or not known"))


def test_reads_are_retried_after_a_network_error(monkeypatch, no_sleep):
    calls = []

    def urlopen(req, timeout):
        calls.append(req.get_method())
        if len(calls) < 3:
            raise _dns_error()
        return _Resp(b'{"equity": "4153.76"}')

    monkeypatch.setattr(AC.request, "urlopen", urlopen)
    assert _client().get_account()["equity"] == "4153.76"  # before: the first DNS error raised
    assert calls == ["GET", "GET", "GET"]


def test_orders_are_never_retried(monkeypatch, no_sleep):
    calls = []

    def urlopen(req, timeout):
        calls.append(req.get_method())
        raise _dns_error()

    monkeypatch.setattr(AC.request, "urlopen", urlopen)
    with pytest.raises(OSError):
        _client().submit_order("AAA", "buy", 1)
    assert calls == ["POST"]


def test_failed_position_lookup_is_not_read_as_flat(monkeypatch, no_sleep):
    def urlopen(req, timeout):
        if req.full_url.endswith("/v2/positions/AAA"):
            body = io.BytesIO(b'{"code":40410000,"message":"position does not exist"}')
            raise AC.error.HTTPError(req.full_url, 404, "Not Found", {}, body)
        raise _dns_error()

    monkeypatch.setattr(AC.request, "urlopen", urlopen)
    client = _client()
    assert client.get_position("AAA") is None  # genuinely no position
    with pytest.raises(OSError):
        client.get_position("BBB")  # before: None, i.e. "flat"


class FakeSessionClient:
    def __init__(self, fail_first=0):
        self.fail_first, self.calls, self.fail_from = fail_first, 0, None

    def get_account(self):
        self.calls += 1
        if self.calls <= self.fail_first or (
            self.fail_from is not None and self.calls >= self.fail_from
        ):
            raise OSError("nodename nor servname provided, or not known")
        return {"equity": "4153.76", "cash": "4153.76", "buying_power": "8000"}

    def get_positions(self):
        return []

    def get_open_orders(self):
        return []


@pytest.fixture
def ms(tmp_path, monkeypatch):
    mod = monday_session
    monkeypatch.setattr(mod, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(mod, "ACTIVE_SESSION_FILE", str(tmp_path / "active_session.json"))
    monkeypatch.setattr(mod.halt_flag, "clear_halt", lambda: None)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    return mod


def _session(ms, client, cycles):
    session = ms.MultiPairSession(
        client, pairs=[], use_regime=False, overnight_risk=ms.OvernightRiskConfig(enabled=False)
    )
    answers = iter([True] * (cycles + 1) + [False])  # first answer: the wait-for-open check
    session._market_open_check = lambda: next(answers)
    return session


def _events(session):
    with open(session.logger.path) as fh:
        return [json.loads(line)["event"] for line in fh]


def test_session_survives_a_failed_cycle(ms):
    session = _session(ms, FakeSessionClient(), cycles=3)
    real = session._poll_cycle

    def flaky(cycle):
        if cycle == 2:
            raise OSError("nodename nor servname provided, or not known")  # Dec 14, 13:20
        real(cycle)

    session._poll_cycle = flaky
    session.run_session()  # before: the OSError ended the session
    events = _events(session)
    assert events.count("snapshot") == 2 and "cycle_error" in events and events[-1] == "session_end"


def test_session_records_the_open_late_when_the_first_snapshot_fails(ms):
    session = _session(ms, FakeSessionClient(fail_first=3), cycles=2)
    session.run_session()  # before: crashed at the open
    events = _events(session)
    assert events.count("market_open") == 1 and events.count("snapshot") == 2
    assert events[-1] == "session_end"


def test_session_end_is_logged_even_if_the_closing_snapshot_fails(ms):
    client = FakeSessionClient()
    session = _session(ms, client, cycles=1)
    client.fail_from = 3  # open + one cycle work, then DNS fails
    session.run_session()
    assert _events(session)[-1] == "session_end"


class _FlakyBot:
    """Stands in for a pair bot whose position lookup fails `fail` times, then shows a long pair."""

    def __init__(self, fail):
        self.fail, self.closed, self.block_new_entries = fail, [], False

    def _pair_state(self):
        if self.fail > 0:
            self.fail -= 1
            raise OSError("timed out")
        return "long", 3.0, -4.0

    def _close_pair(self, q1, q2, dry_run, reason):
        self.closed.append(reason)

    def run_once(self, dry_run=False):
        pass


def test_end_of_day_flatten_is_retried_after_a_lookup_failure(ms, monkeypatch):
    thursday_close = datetime(2026, 12, 17, 15, 58, tzinfo=ms.ET)
    monkeypatch.setattr(ms, "now_et", lambda: thursday_close)
    risk = ms.OvernightRiskConfig(
        enabled=True,
        hard_flatten=True,
        hard_flatten_after="15:55",
        weeknight_sleeve_flatten=False,
        vol_spike_flatten=False,
    )
    session = ms.MultiPairSession(
        FakeSessionClient(), pairs=[], use_regime=False, overnight_risk=risk
    )
    bot = _FlakyBot(fail=1)
    session.bots = [(("AAA", "BBB"), bot)]
    session._start_equity = 4153.76
    session._poll_cycle(1)
    assert bot.closed == [] and not session._overnight_flattened  # before: latched as done
    session._poll_cycle(2)
    assert bot.closed == ["overnight-risk"] and session._overnight_flattened


def test_weeknight_sleeve_flatten_is_retried_when_positions_cannot_be_listed(ms, monkeypatch):
    monkeypatch.setattr(ms, "now_et", lambda: datetime(2026, 12, 17, 15, 51, tzinfo=ms.ET))
    risk = ms.OvernightRiskConfig(enabled=True, check_after="23:59", vol_spike_flatten=False)
    client = FakeSessionClient()
    session = ms.MultiPairSession(client, pairs=[], use_regime=False, overnight_risk=risk)
    session._start_equity = 4153.76
    listed = []

    def get_positions():
        listed.append(1)
        if len(listed) == 2:  # the flatten's own lookup fails once
            raise OSError("timed out")
        return []

    client.get_positions = get_positions
    session._poll_cycle(1)
    assert not session._sleeve_flattened  # before: latched although nothing was checked
    session._poll_cycle(2)
    assert session._sleeve_flattened


def test_without_pairs_the_ones_left_over_are_closed_at_1550(ms, monkeypatch):
    clock = [datetime(2026, 12, 30, 15, 49, tzinfo=ms.ET)]
    monkeypatch.setattr(ms, "now_et", lambda: clock[0])
    client, sent = FakeSessionClient(), []
    client.get_positions = lambda: [
        {"symbol": s, "qty": q, "unrealized_pl": "0", "market_value": "100"}
        for s, q in (("EMR", "1"), ("MMM", "-1"))
    ]
    client.submit_order = lambda symbol, side, qty: sent.append((symbol, side, qty))
    risk = ms.OvernightRiskConfig(vol_spike_flatten=False)
    session = ms.MultiPairSession(client, pairs=[], use_regime=False, overnight_risk=risk)
    session._start_equity = 4153.76
    session._poll_cycle(1)
    assert sent == []
    clock[0] = clock[0].replace(minute=50)
    session._poll_cycle(2)
    session._poll_cycle(3)
    assert sent == [("EMR", "sell", 1), ("MMM", "buy", 1)]


def test_the_trading_desks_trades_stay_open_overnight_but_not_over_the_loss_limit(ms, monkeypatch):
    clock = [datetime(2026, 12, 30, 15, 51, tzinfo=ms.ET)]
    monkeypatch.setattr(ms, "now_et", lambda: clock[0])
    monkeypatch.setattr(ms.desk_book, "symbols", lambda: {"XYZ"})
    monkeypatch.setattr(ms.halt_flag, "set_halt", lambda *a, **k: None)
    client, sent = FakeSessionClient(), []
    client.get_positions = lambda: [
        {"symbol": s, "qty": "3", "unrealized_pl": "0", "market_value": "100"}
        for s in ("EMR", "XYZ")
    ]
    client.submit_order = lambda symbol, side, qty: sent.append((symbol, side, qty))
    risk = ms.OvernightRiskConfig(vol_spike_flatten=False)
    session = ms.MultiPairSession(client, pairs=[], use_regime=False, overnight_risk=risk)
    session._start_equity = 4153.76
    session._poll_cycle(1)
    assert sent == [("EMR", "sell", 3)]
    session._start_equity = 4153.76 + 201  # down $201 on the day
    session._poll_cycle(2)
    assert sent[1:] == [("EMR", "sell", 3), ("XYZ", "sell", 3)]


# ---------------------------------------------------------------- the daily loss limit closes everything
class BookClient(FakeSessionClient):
    """An account that holds `held`; market orders fill at once, except the first one on a
    symbol in `fail_once`."""

    def __init__(self, held, equity, fail_once=()):
        super().__init__()
        self.held, self.equity, self.fail_once = dict(held), equity, set(fail_once)

    def get_account(self):
        return {"equity": str(self.equity), "cash": "0", "buying_power": "0"}

    def get_positions(self):
        return [
            {"symbol": s, "qty": str(q), "avg_entry_price": "1", "unrealized_pl": "0"}
            for s, q in self.held.items()
            if q
        ]

    def submit_order(self, symbol, side, qty, **kwargs):
        if symbol in self.fail_once:
            self.fail_once.remove(symbol)
            raise OSError("timed out")
        self.held[symbol] += qty if side == "buy" else -qty


@pytest.fixture
def halt_file(tmp_path, monkeypatch):
    monkeypatch.setattr(halt_flag, "_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(halt_flag, "_HALT_PATH", str(tmp_path / "trading_halt.json"))


def _open_session(ms, client, start_equity=5000.0):
    session = ms.MultiPairSession(
        client, pairs=[], use_regime=False, overnight_risk=ms.OvernightRiskConfig(enabled=False)
    )
    session.bots = [(("AAA", "BBB"), _FlakyBot(fail=0))]
    session._start_equity = start_equity
    return session


def test_the_daily_loss_limit_closes_every_position_and_keeps_the_account_flat(ms, halt_file):
    client = BookClient({"XLE": 2, "XLY": -4, "VXX": -6, "F": 10, "XLK": 0}, equity=4790)
    session = _open_session(ms, client)
    session._poll_cycle(1)
    assert set(client.held.values()) == {0}  # before: only the pairs were closed
    assert session.bots[0][1].closed == ["kill-switch"]
    client.held["XLK"] = 3  # sector rotation was already placing its orders
    session._poll_cycle(2)
    assert client.held["XLK"] == 0
    events = _events(session)
    assert events.count("kill_switch") == 1 and events.count("snapshot") == 2


def test_a_close_that_fails_after_the_loss_limit_is_sent_again(ms, halt_file):
    client = BookClient({"XLE": 2, "VXX": -6}, equity=4790, fail_once=["XLE"])
    session = _open_session(ms, client)
    session._poll_cycle(1)
    assert client.held == {"XLE": 2, "VXX": 0}
    session._poll_cycle(2)
    assert client.held == {"XLE": 0, "VXX": 0}


def test_a_smaller_loss_closes_nothing(ms, halt_file):
    client = BookClient({"XLE": 2, "VXX": -6}, equity=4801)
    session = _open_session(ms, client)
    session._poll_cycle(1)
    assert client.held == {"XLE": 2, "VXX": -6} and session.bots[0][1].closed == []
    assert not halt_flag.is_halted()


@pytest.mark.parametrize("module, trade", [(sector_rotation, "rebalance"), (vol_meanrev, "manage")])
def test_the_one_shot_strategies_open_nothing_after_the_loss_limit(
    module, trade, ms, halt_file, clock, monkeypatch, capsys
):
    _open_session(ms, BookClient({}, equity=4790))._poll_cycle(1)
    _paper_env(monkeypatch, [module.__name__, *(["--force"] if module is sector_rotation else [])])
    monkeypatch.setattr(module, "paper_client", lambda what: ClockClient())
    monkeypatch.setattr(module, trade, lambda *a, **k: pytest.fail("traded after the halt"))
    assert module.main() == 0
    assert "daily loss -210.00 breached limit -200.00" in capsys.readouterr().out


# ---------------------------------------------------------------- 5. side strategies wait for the open
class FakeClock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += timedelta(seconds=seconds)


class ClockClient:
    def __init__(self, is_open=False, next_open="2026-12-17T09:30:00-05:00", fail=False):
        self.is_open, self.next_open, self.fail = is_open, next_open, fail

    def get_clock(self):
        if self.fail:
            raise OSError("timed out")
        return {"is_open": self.is_open, "next_open": self.next_open}


@pytest.fixture
def clock(monkeypatch):
    from src.live import market_hours as mh

    fake = FakeClock(
        datetime(2026, 12, 17, 9, 16, 30, tzinfo=mh.ET)
    )  # when the autorun starts them
    monkeypatch.setattr(mh, "_now", fake.now)
    monkeypatch.setattr(mh, "_sleep", fake.sleep)
    return fake


def _at(h, m, day=17):
    from src.live.market_hours import ET

    return datetime(2026, 12, day, h, m, tzinfo=ET)


def test_wait_for_open_waits_until_just_after_the_open(clock):
    from src.live.market_hours import wait_for_open

    assert wait_for_open(ClockClient(), settle_seconds=60, log=lambda m: None) is True
    assert _at(9, 31) <= clock.t < _at(9, 32)


def test_wait_for_open_gives_up_on_holidays_and_after_the_close(clock):
    from src.live.market_hours import wait_for_open

    clock.t = _at(9, 16, day=25)  # Christmas Day, a Friday
    assert (
        wait_for_open(ClockClient(next_open="2026-12-28T09:30:00-05:00"), log=lambda m: None)
        is False
    )
    assert clock.t == _at(9, 16, day=25)  # no waiting
    clock.t = _at(16, 5)
    assert (
        wait_for_open(ClockClient(next_open="2026-12-18T09:30:00-05:00"), log=lambda m: None)
        is False
    )


def test_wait_for_open_falls_back_to_the_local_schedule(clock):
    from src.live.market_hours import wait_for_open

    assert wait_for_open(ClockClient(fail=True), settle_seconds=60, log=lambda m: None) is True
    assert clock.t >= _at(9, 31)
    clock.t = _at(11, 0)
    assert wait_for_open(ClockClient(is_open=True), log=lambda m: None) is True
    assert clock.t == _at(11, 0)  # already open: no wait


def _paper_env(monkeypatch, argv):
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_API_SECRET", "s")
    monkeypatch.setenv("ALPACA_BASE_URL", "https://paper-api.example")
    monkeypatch.setattr(sys, "argv", argv)


def test_vol_meanrev_waits_for_the_open_instead_of_exiting(clock, monkeypatch):
    vm = vol_meanrev
    _paper_env(monkeypatch, ["vol_meanrev.py"])
    monkeypatch.setattr(vm, "paper_client", lambda what: ClockClient())
    ran = []
    monkeypatch.setattr(vm, "manage", lambda *a, **k: ran.append(clock.t))
    assert vm.main() == 0
    assert ran and ran[0] >= _at(9, 31)  # before: "Market closed ... Exiting."


def test_sector_rotation_waits_for_the_open_instead_of_exiting(clock, monkeypatch):
    sr = sector_rotation
    _paper_env(monkeypatch, ["sector_rotation.py"])
    monkeypatch.setattr(sr, "is_monday_et", lambda: True)
    monkeypatch.setattr(sr, "paper_client", lambda what: ClockClient())
    ran = []
    monkeypatch.setattr(sr, "rebalance", lambda *a, **k: ran.append(clock.t))
    assert sr.main() == 0
    assert ran and ran[0] >= _at(9, 31)


def test_gap_fade_waits_for_the_open_instead_of_exiting(clock, monkeypatch):
    gf = gap_fade
    _paper_env(monkeypatch, ["gap_fade.py", "--cycles", "1"])
    monkeypatch.setattr(gf, "paper_client", lambda what: ClockClient())
    monkeypatch.setattr(gf.halt_flag, "read_halt", lambda: None)
    monkeypatch.setattr(gf, "_load_state", lambda: [])
    monkeypatch.setattr(gf, "_save_state", lambda *a, **k: None)  # never touch the live state file
    scans = []
    monkeypatch.setattr(
        gf, "open_new_fades", lambda client, trades, *a, **k: scans.append(clock.t) or trades
    )
    assert gf.main() == 0
    assert scans and scans[0] >= _at(9, 31)  # before: "Market closed; gap-fade exiting."
