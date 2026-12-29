"""
Real quotes for the trading interface, from Yahoo Finance or Alpha Vantage.

Neither gives a live bid and ask, so both put an assumed spread around the last price.
"""

import time
from abc import ABC, abstractmethod
from typing import Dict, Optional

import requests

ASSUMED_SPREAD = 0.001  # 0.1% of the price


def quote_from_last(symbol: str, last_price: float, volume: int) -> Dict:
    spread = last_price * ASSUMED_SPREAD
    return {
        "symbol": symbol,
        "last_price": last_price,
        "bid": last_price - spread / 2,
        "ask": last_price + spread / 2,
        "mid": last_price,
        "spread": spread,
        "volume": volume,
        "timestamp": time.time(),
    }


class MarketDataSource(ABC):
    @abstractmethod
    def get_latest_quote(self, symbol: str) -> Dict:
        """The latest quote: bid, ask, mid, spread, last_price and volume"""


class YahooFinanceSource(MarketDataSource):
    """Yahoo Finance, through yfinance. Free, no API key."""

    def __init__(self):
        try:
            import yfinance
        except ImportError:
            raise ImportError("yfinance not installed. Install with: pip install yfinance")
        self.yf = yfinance

    def get_latest_quote(self, symbol: str) -> Dict:
        try:
            ticker = self.yf.Ticker(symbol)
            bars = ticker.history(period="1d", interval="1m")
            if len(bars) > 0:
                last_price = float(bars["Close"].iloc[-1])
                volume = int(bars["Volume"].iloc[-1])
            else:
                info = ticker.info
                last_price = info.get("currentPrice", info.get("regularMarketPrice", 0))
                volume = info.get("volume", 0)
        except Exception as e:
            raise RuntimeError(f"Error fetching Yahoo Finance data for {symbol}: {e}") from e
        return quote_from_last(symbol, last_price, volume)


class AlphaVantageSource(MarketDataSource):
    """Alpha Vantage. Needs an API key; the demo key only covers a few symbols."""

    URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or "demo"

    def get_latest_quote(self, symbol: str) -> Dict:
        params = {"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": self.api_key}
        try:
            data = requests.get(self.URL, params=params, timeout=10).json()
            quote = data["Global Quote"]
            return quote_from_last(symbol, float(quote["05. price"]), int(quote["06. volume"]))
        except KeyError:
            raise RuntimeError(f"Alpha Vantage has no quote for {symbol}: {data}") from None
        except Exception as e:
            raise RuntimeError(f"Error fetching Alpha Vantage data for {symbol}: {e}") from e


def create_data_source(source_type: str, api_key: Optional[str] = None) -> MarketDataSource:
    """source_type: "yahoo" or "alphavantage" """
    if source_type.lower() == "yahoo":
        return YahooFinanceSource()
    if source_type.lower() == "alphavantage":
        return AlphaVantageSource(api_key)
    raise ValueError(f"Unknown data source type: {source_type}")
