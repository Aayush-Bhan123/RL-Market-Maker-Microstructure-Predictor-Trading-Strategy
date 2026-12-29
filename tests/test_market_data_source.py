"""Quotes from the real data sources, with the network replaced"""

from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("requests")
import src.data.market_data_source as mds


def answer(monkeypatch, payload):
    monkeypatch.setattr(
        mds.requests, "get", lambda *a, **k: SimpleNamespace(json=lambda: payload), raising=True
    )
    return mds.create_data_source("alphavantage", api_key="key")


def test_alpha_vantage_quotes_around_the_last_price(monkeypatch):
    # The bid used to be the day's high and the ask the day's low, so every quote was crossed.
    source = answer(
        monkeypatch,
        {
            "Global Quote": {
                "03. high": "105",
                "04. low": "95",
                "05. price": "100",
                "06. volume": "7",
            }
        },
    )
    quote = source.get_latest_quote("AAPL")
    assert quote["bid"] == pytest.approx(99.95)
    assert quote["ask"] == pytest.approx(100.05)
    assert quote["volume"] == 7


def test_alpha_vantage_says_why_there_is_no_quote(monkeypatch):
    source = answer(monkeypatch, {"Note": "rate limit"})
    with pytest.raises(RuntimeError, match="rate limit"):
        source.get_latest_quote("AAPL")


@pytest.mark.parametrize("bars, price", [([100.0, 101.0], 101.0), ([], 55.0)])
def test_yahoo_uses_the_last_bar_or_the_current_price(bars, price):
    ticker = SimpleNamespace(
        history=lambda **k: pd.DataFrame({"Close": bars, "Volume": [10] * len(bars)}),
        info={"currentPrice": 55.0, "volume": 3},
    )
    source = mds.YahooFinanceSource.__new__(mds.YahooFinanceSource)
    source.yf = SimpleNamespace(Ticker=lambda symbol: ticker)
    quote = source.get_latest_quote("AAPL")
    assert quote["bid"] < quote["mid"] == price < quote["ask"]
