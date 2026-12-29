"""Every dashboard page opens, with and without the trading interface running."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
PAGES = ["Order book", "Market makers", "Options", "Value at risk", "Pairs", "Portfolio", "Regimes"]


class Reply:
    ok = True

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def answer(method, url, **_):
    if url.endswith("/book"):
        return Reply({"bids": [[99.97, 10]], "asks": [[100.03, 10]], "mid": 100.0, "spread": 0.06})
    if "/risk/" in url:
        return Reply(
            {"position": 7, "realized_pnl": 1.5, "unrealized_pnl": -0.25, "is_blocked": False}
        )
    return Reply({"order_id": "abc", "status": "active"})


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=60)


@pytest.mark.parametrize("page", PAGES)
def test_the_page_opens(app, page, monkeypatch):
    monkeypatch.setattr("requests.request", answer)
    app.run().sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert app.header[0].value


def test_the_order_book_page_shows_the_clients_position_and_pnl(app, monkeypatch):
    monkeypatch.setattr("requests.request", answer)
    app.run()
    shown = {metric.label: metric.value for metric in app.metric}
    assert shown["Position"] == "7"
    assert (shown["Realized P&L"], shown["Unrealized P&L"]) == (
        "$1.50",
        "$-0.25",
    )  # both read $0.00 before


def test_without_the_interface_it_says_how_to_start_it(app, monkeypatch):
    import requests

    def refuse(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr("requests.request", refuse)
    app.run()
    assert not app.exception
    assert "scripts/simulator/run_interface.py" in app.warning[0].value
