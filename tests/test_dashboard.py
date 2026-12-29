"""Every dashboard page opens, with and without the trading interface running."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

from src.interface.trading_interface import OrderRequest, TradingInterface

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
PAGES = ["Order book", "Market makers", "Options", "Value at risk", "Pairs", "Portfolio", "Regimes"]


@pytest.fixture
def exchange(monkeypatch):
    """The real API, called directly instead of over HTTP"""
    routes = {route.path: route.endpoint for route in TradingInterface().app.routes}

    def request(method, url, json=None, **_):
        path = urlsplit(url).path
        if path == "/order":
            reply = routes["/order"](OrderRequest(**json))
        elif path.startswith("/risk/"):
            reply = routes["/risk/{client_id}"](path.rsplit("/", 1)[1])
        else:
            reply = routes[path]()
        body = asyncio.run(reply)
        body = body if isinstance(body, dict) else body.model_dump()
        return SimpleNamespace(ok=True, json=lambda: body)

    monkeypatch.setattr("requests.request", request)
    return request


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=60)


@pytest.mark.parametrize("page", PAGES)
def test_the_page_opens(app, page, exchange):
    app.run().sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert app.header[0].value


def test_the_order_book_page_shows_the_clients_position_and_pnl(app, exchange):
    for client, side, price, size in [
        ("maker", "sell", 100.0, 10),
        ("dashboard", "buy", 100.0, 10),
        ("maker", "buy", 101.0, 3),
        ("dashboard", "sell", 101.0, 3),
        ("maker", "buy", 100.9, 1),  # these two set the mid to 101
        ("maker", "sell", 101.1, 1),
    ]:
        order = {"client_id": client, "side": side, "price": price, "size": size}
        exchange("POST", "http://exchange/order", json=order)
    app.run()
    shown = {metric.label: metric.value for metric in app.metric}
    assert shown["Position"] == "7"
    assert shown["Realized P&L"] == "$3.00"  # both read $0.00 before
    assert shown["Unrealized P&L"] == "$7.00"


def test_without_the_interface_it_says_how_to_start_it(app, monkeypatch):
    import requests

    def refuse(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr("requests.request", refuse)
    app.run()
    assert not app.exception
    assert "scripts/simulator/run_interface.py" in app.warning[0].value
