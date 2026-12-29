"""Alpaca's trading and market data API, and the paper account the bot trades on."""

from __future__ import annotations

import http.client
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional
from urllib import error, parse, request

import pandas as pd

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
BARS_PER_DAY = {"1Min": 390, "5Min": 78, "15Min": 26, "30Min": 13, "1Hour": 7}


class AlpacaHTTPError(RuntimeError):
    """An HTTP error answer from Alpaca. Still a RuntimeError, so existing handlers keep working."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


@dataclass
class AlpacaConfig:
    base_url: str
    data_base_url: str
    api_key: str
    api_secret: str
    feed: str = "iex"


class AlpacaRestClient:
    """Thin REST wrapper around Alpaca Trading + Market Data APIs."""

    RETRY_STATUS = (429, 500, 502, 503, 504)

    def __init__(
        self,
        config: AlpacaConfig,
        timeout: int = 15,
        get_retries: int = 2,
        retry_backoff: float = 1.0,
    ):
        self.config = config
        self.timeout = timeout
        self.get_retries = max(0, int(get_retries))
        self.retry_backoff = float(retry_backoff)

    def _request(
        self,
        method: str,
        url: str,
        params: Optional[Dict] = None,
        json_payload: Optional[Dict] = None,
    ):
        if params:
            url = f"{url}?{parse.urlencode(params)}"

        data = None
        headers = {
            "APCA-API-KEY-ID": self.config.api_key,
            "APCA-API-SECRET-KEY": self.config.api_secret,
            "Content-Type": "application/json",
        }
        if json_payload is not None:
            data = json.dumps(json_payload).encode("utf-8")

        # Reads are retried after a network failure (DNS, refused, timeout) or a 429/5xx answer;
        # before, one failed lookup went straight up and ended the session (Dec 1, Dec 14).
        # Orders and cancels are sent once: a retry could duplicate an order.
        attempts = 1 + (self.get_retries if method.upper() == "GET" else 0)
        for attempt in range(attempts):
            last = attempt + 1 >= attempts
            req = request.Request(url, data=data, headers=headers, method=method.upper())
            try:
                with request.urlopen(req, timeout=self.timeout) as resp:
                    body = resp.read().decode("utf-8").strip()
                    if not body:
                        return {}
                    return json.loads(body)
            except error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code in self.RETRY_STATUS and not last:
                    time.sleep(self.retry_backoff * (attempt + 1))
                    continue
                raise AlpacaHTTPError(
                    f"Alpaca {method} {url} failed: {exc.code} {body}", exc.code
                ) from None
            except (OSError, http.client.HTTPException):
                # URLError (DNS, refused), socket timeouts and resets are OSErrors.
                if last:
                    raise
                time.sleep(self.retry_backoff * (attempt + 1))

    def get(self, path: str, **params):
        """Any other read from the trading API, e.g. get("/v2/orders", status="all")"""
        return self._request("GET", f"{self.config.base_url}{path}", params=params)

    def get_account(self) -> Dict:
        return self.get("/v2/account")

    def get_positions(self) -> List[Dict]:
        payload = self._request("GET", f"{self.config.base_url}/v2/positions")
        return payload if isinstance(payload, list) else payload.get("positions", [])

    def get_position(self, symbol: str) -> Optional[Dict]:
        """The open position in `symbol`, or None when there is none (Alpaca answers 404).

        Other failures raise. Returning None for a network error made a failed lookup look
        like a closed leg, and the pairs bot then closed the other leg of a healthy pair.
        """
        try:
            return self._request("GET", f"{self.config.base_url}/v2/positions/{symbol}")
        except AlpacaHTTPError as exc:
            if exc.status == 404 or "position does not exist" in str(exc).lower():
                return None
            raise

    def get_open_orders(self) -> List[Dict]:
        payload = self._request(
            "GET", f"{self.config.base_url}/v2/orders", params={"status": "open", "limit": 100}
        )
        return payload if isinstance(payload, list) else payload.get("orders", [])

    def get_order(self, order_id: str) -> Dict:
        return self._request("GET", f"{self.config.base_url}/v2/orders/{order_id}")

    def get_clock(self) -> Dict:
        """Alpaca's market clock: is_open, next_open, next_close (it knows holidays)."""
        return self._request("GET", f"{self.config.base_url}/v2/clock")

    def get_calendar(self, start: str, end: str) -> List[Dict]:
        """Trading days from start to end (YYYY-MM-DD), with each day's open and close in ET.

        Holidays are missing from the list; early closes show e.g. close '13:00'."""
        payload = self._request(
            "GET", f"{self.config.base_url}/v2/calendar", params={"start": start, "end": end}
        )
        return payload if isinstance(payload, list) else []

    def cancel_order(self, order_id: str) -> Dict:
        return self._request("DELETE", f"{self.config.base_url}/v2/orders/{order_id}")

    def submit_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        order_type: str = "market",
        time_in_force: str = "day",
        client_order_id: Optional[str] = None,
        limit_price: Optional[float] = None,
    ) -> Dict:
        payload: Dict = {
            "symbol": symbol,
            "qty": int(qty),
            "side": side,
            "type": order_type,
            "time_in_force": time_in_force,
        }
        if client_order_id:
            payload["client_order_id"] = client_order_id
        if limit_price is not None:
            payload["limit_price"] = round(float(limit_price), 2)
        return self._request("POST", f"{self.config.base_url}/v2/orders", json_payload=payload)

    def fetch_latest_quote(self, symbol: str) -> Optional[Dict]:
        """Latest NBBO quote for a symbol. Returns {bid, ask, bid_size, ask_size} or None."""
        url = f"{self.config.data_base_url}/v2/stocks/{symbol}/quotes/latest"
        try:
            payload = self._request("GET", url, params={"feed": self.config.feed})
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        quote = payload.get("quote") or payload.get(symbol, {}).get("quote") or payload
        bid = quote.get("bp") or quote.get("bid_price") or quote.get("bid")
        ask = quote.get("ap") or quote.get("ask_price") or quote.get("ask")
        if bid is None or ask is None:
            return None
        try:
            return {
                "bid": float(bid),
                "ask": float(ask),
                "bid_size": int(quote.get("bs") or quote.get("bid_size") or 0),
                "ask_size": int(quote.get("as") or quote.get("ask_size") or 0),
            }
        except (TypeError, ValueError):
            return None

    def fetch_latest_trade(self, symbol: str) -> Optional[Dict]:
        """Last trade on the feed as {price, time (UTC)}, or None."""
        url = f"{self.config.data_base_url}/v2/stocks/{symbol}/trades/latest"
        try:
            trade = self._request("GET", url, params={"feed": self.config.feed})["trade"]
            price = float(trade["p"])
            # "2026-12-24T17:59:59.123456789Z": fromisoformat cannot read the nanoseconds
            when = datetime.fromisoformat(str(trade["t"])[:19]).replace(tzinfo=timezone.utc)
        except Exception:
            return None
        return {"price": price, "time": when} if price > 0 else None

    def fetch_recent_bars(
        self, symbol: str, limit: int = 252, timeframe: str = "1Day"
    ) -> pd.DataFrame:
        url = f"{self.config.data_base_url}/v2/stocks/{symbol}/bars"
        end = datetime.now(timezone.utc)
        # Go far enough back to ensure we get at least `limit` trading days
        if "Day" in timeframe:
            start = end - timedelta(days=int(limit * 2.0))
        else:
            # Timeframe-aware lookback: coarser bars need MORE calendar days to
            # reach `limit` bars (a 1-min day has ~390 bars, a 15-min day ~26).
            bars_per_day = BARS_PER_DAY.get(timeframe, 390)
            cal_days = max(5, int((limit / max(bars_per_day, 1)) * 2.0))
            start = end - timedelta(days=cal_days)
        # Paginate to get ALL bars from start to now (API caps at 10k per page)
        params = {
            "timeframe": timeframe,
            "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": 10000,
            "feed": self.config.feed,
        }
        all_records = []
        while True:
            payload = self._request("GET", url, params=params)
            records = self._extract_bar_records(payload, symbol)
            if records:
                all_records.extend(records)
            # Check for pagination token
            next_token = payload.get("next_page_token") if isinstance(payload, dict) else None
            if not next_token:
                break
            params["page_token"] = next_token
        # Take the most recent `limit` bars
        if not all_records:
            raise RuntimeError(
                f"No bars returned for {symbol}. Raw response keys: {list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__}"
            )
        all_records = all_records[-limit:]

        df = pd.DataFrame(all_records)
        if "timestamp" not in df.columns:
            if "t" in df.columns:
                df = df.rename(columns={"t": "timestamp"})
            elif "time" in df.columns:
                df = df.rename(columns={"time": "timestamp"})

        rename_map = {
            "o": "open",
            "h": "high",
            "l": "low",
            "c": "close",
            "v": "volume",
            "vw": "vwap",
        }
        df = df.rename(columns=rename_map)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        else:
            raise RuntimeError(f"Could not find timestamp field in bars for {symbol}")

        if "close" not in df.columns:
            raise RuntimeError(f"Could not find close field in bars for {symbol}")

        df = (
            df.sort_values("timestamp")
            .drop_duplicates("timestamp", keep="last")
            .reset_index(drop=True)
        )
        df["symbol"] = symbol
        return df

    @staticmethod
    def _extract_bar_records(payload, symbol: str):
        if isinstance(payload, list):
            return payload
        if not isinstance(payload, dict):
            return []

        bars = payload.get("bars")
        if isinstance(bars, list):
            return bars
        if isinstance(bars, dict):
            if symbol in bars:
                sym_payload = bars.get(symbol)
                if isinstance(sym_payload, dict):
                    return sym_payload.get("bars", sym_payload.get("data", []))
                if isinstance(sym_payload, list):
                    return sym_payload
            return bars.get("bars", []) if "bars" in bars else []

        if symbol in payload and isinstance(payload[symbol], dict):
            sym_payload = payload[symbol]
            return sym_payload.get("bars", sym_payload.get("data", []))

        return payload.get("data", [])


def load_env() -> None:
    """Set the variables in the repo's .env file, except those that are already set"""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        name, equals, value = line.strip().partition("=")
        if equals and name and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def config_from_env(feed: str = "iex") -> AlpacaConfig:
    """The account in ALPACA_API_KEY, ALPACA_API_SECRET and ALPACA_BASE_URL"""
    needed = ("ALPACA_API_KEY", "ALPACA_API_SECRET", "ALPACA_BASE_URL")
    missing = [name for name in needed if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"Set {', '.join(missing)} in the environment or in {ENV_FILE}")
    return AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed=feed,
    )


def paper_client(what: str, feed: str = "iex") -> AlpacaRestClient:
    """A client for the account in the environment, refusing to run `what` with real money"""
    config = config_from_env(feed)
    if "paper" not in config.base_url.lower():
        raise SystemExit(
            f"REFUSING to run {what} on a non-paper account. Set ALPACA_BASE_URL to the paper one."
        )
    return AlpacaRestClient(config)


def mid_price(client, symbol: str) -> Optional[float]:
    """Midpoint of the latest quote, or None unless both sides are quoted"""
    quote = client.fetch_latest_quote(symbol)
    if not quote or quote["bid"] <= 0 or quote["ask"] <= 0:
        return None
    return (quote["bid"] + quote["ask"]) / 2.0


def align_closes(bars: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Closing prices, one column per symbol, at the times when every symbol has a bar"""
    closes = [b.set_index("timestamp")["close"].rename(symbol) for symbol, b in bars.items()]
    return pd.concat(closes, axis=1).dropna().sort_index()


def pair_closes(
    client, symbol1: str, symbol2: str, limit: int, timeframe: str = "1Day"
) -> pd.DataFrame:
    """The last `limit` closes of both symbols, aligned"""
    return align_closes(
        {
            s: client.fetch_recent_bars(s, limit=limit, timeframe=timeframe)
            for s in (symbol1, symbol2)
        }
    )
