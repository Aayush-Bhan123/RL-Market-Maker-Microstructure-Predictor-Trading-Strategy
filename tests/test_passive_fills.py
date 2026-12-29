"""A market maker's resting orders fill when someone else trades. Those fills have to reach
its position, its loss limit, its WebSocket and the backtester, not only the aggressor's."""

import asyncio

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
from fastapi import HTTPException

from src.backtest.replay import BacktestEngine
from src.interface.real_market_data import RealMarketDataFeed
from src.interface.trading_interface import OrderRequest, TradingInterface
from src.lob.order_book import LimitOrderBook, Order
from src.risk.risk_manager import ClientRiskState, RiskLimits, RiskManager


class Socket:
    def __init__(self):
        self.sent = []

    async def send_json(self, message):
        self.sent.append(message)


def submit(ui, client, side, price, size):
    endpoint = next(r.endpoint for r in ui.app.routes if getattr(r, "path", "") == "/order")
    kind = "market" if price is None else "limit"
    return asyncio.run(
        endpoint(OrderRequest(client_id=client, side=side, type=kind, price=price, size=size))
    )


def position(ui, client):
    return ui.risk_manager.get_or_create_state(client).position


def test_a_resting_order_updates_its_owners_position_and_socket():
    ui, sock = TradingInterface(), Socket()
    ui.fill_subscribers["mm"].append(sock)
    submit(ui, "mm", "buy", 99.95, 10)

    submit(ui, "taker", "sell", None, 4)

    assert (position(ui, "mm"), position(ui, "taker")) == (4, -4)
    assert [(m["side"], m["price"], m["size"]) for m in sock.sent] == [("buy", 99.95, 4)]


def test_the_position_limit_counts_passive_fills():
    ui = TradingInterface(RiskLimits(max_position=10))
    submit(ui, "mm", "buy", 100.0, 10)
    submit(ui, "taker", "sell", None, 10)

    with pytest.raises(HTTPException) as refused:
        submit(ui, "mm", "buy", 100.0, 1)
    assert refused.value.detail == "Position limit exceeded: 11 > 10"


def test_the_daily_loss_limit_sees_the_loss():
    ui = TradingInterface(RiskLimits(max_daily_loss=50.0, price_deviation_pct=1.0))
    submit(ui, "mm", "buy", 100.0, 10)
    submit(ui, "taker", "sell", None, 10)  # mm is long 10 at 100
    submit(ui, "other", "buy", 93.0, 5)
    submit(ui, "other", "sell", 95.0, 5)  # mid 94: mm is down $60

    with pytest.raises(HTTPException) as refused:
        submit(ui, "mm", "buy", 93.0, 1)
    assert refused.value.detail == "Daily loss limit exceeded: -60.00"


def test_the_simulated_market_trades_with_a_market_maker(monkeypatch):
    ui, updates = TradingInterface(), 0
    rng = np.random.default_rng(0)  # unseeded, the price can leave before both sides trade
    monkeypatch.setattr(np.random, "default_rng", lambda: rng)

    async def no_waiting(_):
        nonlocal updates
        updates += 1
        ui.md_running = updates < 2000

    monkeypatch.setattr("src.interface.trading_interface.asyncio.sleep", no_waiting)
    submit(ui, "mm", "buy", 99.98, 5)  # inside the 3 ticks that the others quote
    submit(ui, "mm", "sell", 100.02, 5)
    ui.md_running = True
    asyncio.run(ui._market_data_generator())

    mm = ui.risk_manager.get_or_create_state("mm")
    assert (mm.position, mm.realized_pnl) == (
        0,
        pytest.approx(0.20),
    )  # 5 shares, bought and sold 0.04 apart
    assert len(ui.lob.orders) == 2 + 11  # it runs for hours: its old orders must not pile up


def test_the_order_rate_limit_is_per_second(monkeypatch):
    now = 1000.0
    monkeypatch.setattr("src.risk.risk_manager.time.time", lambda: now)
    risk = RiskManager(RiskLimits(max_order_rate=4))
    for _ in range(40):  # 4 a second for 10 seconds
        assert risk.check_order_rate("mm") == (True, None)
        now += 0.25

    assert [risk.check_order_rate("burst")[0] for _ in range(6)] == [True] * 4 + [False] * 2


def test_real_quotes_with_simulated_depth_book_the_orders_they_hit():
    class Quote:
        def get_latest_quote(self, symbol):
            feed.running = False  # one pass
            return {"mid": 101.0, "bid": 100.99, "ask": 101.01, "spread": 0.02, "timestamp": 0.0}

    ui = TradingInterface()
    submit(ui, "mm", "sell", 100.5, 7)  # stale: the market is about to be at 101
    feed = RealMarketDataFeed(Quote(), update_interval=0, lob=ui.lob, on_fills=ui._handle_fills)

    asyncio.run(feed.generate_market_data([]))

    assert position(ui, "mm") == -7


@pytest.mark.parametrize(
    "fills, expected",
    [
        ([("buy", 10, 100.0), ("buy", 10, 102.0)], (20, 101.0, 0.0)),
        ([("buy", 10, 100.0), ("sell", 4, 103.0)], (6, 100.0, 12.0)),
        ([("buy", 5, 100.0), ("sell", 8, 102.0)], (-3, 102.0, 10.0)),
        ([("sell", 5, 100.0), ("buy", 5, 101.0)], (0, 0.0, -5.0)),
    ],
)
def test_position_average_price_and_realized_pnl(fills, expected):
    account = ClientRiskState()
    cash = 0.0
    for side, size, price in fills:
        account.apply_fill(side, size, price)
        cash += price * size * (-1 if side == "buy" else 1)
    account.mark(104.0)

    assert (account.position, account.avg_price, account.realized_pnl) == expected
    assert account.daily_pnl == pytest.approx(cash + account.position * 104.0)


def test_the_replay_backtest_counts_resting_fills():
    lob = LimitOrderBook()
    lob.add_order(Order("bid", "mm", "buy", "limit", price=99.0, size=5))
    lob.add_order(Order("ask", "mm", "sell", "limit", price=101.0, size=5))
    engine = BacktestEngine(lob)
    engine.load_ticks(
        pd.DataFrame({"timestamp": [1, 2], "price": 100.0, "size": 5, "side": ["sell", "buy"]})
    )

    result = engine.run_replay("mm")

    assert (result["total_fills"], result["final_position"]) == (2, 0)
    assert result["final_pnl"] == result["realized_pnl"] == pytest.approx(10.0)
