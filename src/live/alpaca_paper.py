"""Alpaca paper trading client and stat-arb pairs bot."""

from __future__ import annotations

import http.client
import json
import math
import os
import time
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Dict, List, Optional, Tuple
from urllib import error, parse, request
from zoneinfo import ZoneInfo

import pandas as pd

from src.analysis.pairs_trading import PairsTradingStrategy, Pair, SPREAD_CONVENTION
from src.live.guardrails import TradingGuardrails, GuardrailConfig
from src.live.regime import RegimeDetector

try:  # news overlay is optional; bot stays fully functional without it
    from src.signals.news_sentiment import pair_break_gate as _pair_break_gate
except Exception:  # pragma: no cover - defensive import
    _pair_break_gate = None

ET = ZoneInfo("America/New_York")


def _et_today() -> str:
    """Today's date on the exchange clock (Eastern Time), e.g. '2026-12-17'."""
    return datetime.now(ET).date().isoformat()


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

    def get_account(self) -> Dict:
        return self._request("GET", f"{self.config.base_url}/v2/account")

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
        from datetime import datetime, timedelta, timezone

        end = datetime.now(timezone.utc)
        # Go far enough back to ensure we get at least `limit` trading days
        if "Day" in timeframe:
            start = end - timedelta(days=int(limit * 2.0))
        else:
            # Timeframe-aware lookback: coarser bars need MORE calendar days to
            # reach `limit` bars (a 1-min day has ~390 bars, a 15-min day ~26).
            bars_per_day = {"1Min": 390, "5Min": 78, "15Min": 26, "30Min": 13, "1Hour": 7}.get(
                timeframe, 390
            )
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


class AlpacaPairsPaperBot:
    """Simple paper-trading bot for a single stat-arb pair."""

    def __init__(
        self,
        client: AlpacaRestClient,
        pair: Tuple[str, str],
        lookback_bars: int = 252,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
        coint_pvalue_threshold: float = 0.20,
        target_leg_notional: float = 250.0,
        poll_seconds: int = 60,
        use_rl: bool = False,
        signal_mode: Optional[str] = None,
        hybrid_min_zscore: float = 1.0,
        zscore_override_threshold: float = 2.0,
        rl_timesteps: int = 50_000,
        use_guardrails: bool = True,
        guardrail_config: Optional[GuardrailConfig] = None,
        use_limit_orders: bool = True,
        dynamic_sizing: bool = True,
        max_size_multiplier: float = 2.0,
        use_regime: bool = False,
        regime_detector: Optional[RegimeDetector] = None,
        use_multi_timeframe: bool = False,
        intraday_timeframe: str = "15Min",
        use_momentum_filter: bool = False,
        momentum_lookback_days: int = 5,
        momentum_spy_block_threshold: float = 0.02,
        use_news_overlay: bool = False,
        news_scores: Optional[Dict[str, Dict]] = None,
        news_exit_on_catalyst: bool = True,
        news_min_intensity: float = 0.5,
        pair_state_dir: Optional[str] = None,
        entry_fill_timeout: float = 30.0,
        entry_poll_seconds: float = 2.0,
        max_leg_notional: Optional[float] = None,
    ):
        self.client = client
        self.symbol1, self.symbol2 = pair
        self.lookback_bars = lookback_bars
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.coint_pvalue_threshold = coint_pvalue_threshold
        self.target_leg_notional = target_leg_notional
        self.poll_seconds = poll_seconds
        # signal_mode is the source of truth: "zscore" | "rl" | "hybrid".
        # use_rl is kept for backward compatibility and implies "rl".
        if signal_mode is None:
            signal_mode = "rl" if use_rl else "zscore"
        self.signal_mode = signal_mode
        self.use_rl = signal_mode in ("rl", "hybrid")
        self.hybrid_min_zscore = hybrid_min_zscore
        self.zscore_override_threshold = zscore_override_threshold
        self.rl_timesteps = rl_timesteps
        self._rl_model = None
        self._rl_meta: Optional[Dict] = None
        self.strategy = PairsTradingStrategy(lookback_window=lookback_bars)
        self.use_guardrails = use_guardrails
        self.guardrails = TradingGuardrails(guardrail_config, client=client)
        self.use_limit_orders = use_limit_orders
        self.dynamic_sizing = dynamic_sizing
        self.max_size_multiplier = max(1.0, float(max_size_multiplier))
        # Volatility-regime adaptive entry thresholds (shared across the book
        # when a detector is injected; off by default for backward compat).
        self.use_regime = use_regime
        self.regime_detector = regime_detector or (RegimeDetector(client) if use_regime else None)
        # Multi-timeframe RL: a daily model sets direction, an intraday model
        # times entries within the day. Off by default (single-model behavior).
        self.use_multi_timeframe = use_multi_timeframe
        self.intraday_timeframe = intraday_timeframe
        self._rl_model_daily = None
        self._rl_meta_daily: Optional[Dict] = None
        self._rl_model_intraday = None
        self._rl_meta_intraday: Optional[Dict] = None
        # End-of-day overnight-risk lever: when True, no NEW positions are
        # opened (existing positions are still managed/closed by guardrails).
        self.block_new_entries = False
        # Momentum filter: skip pair entries that fight a strong market trend
        # or where the leg-momentum disagrees with the spread-direction trade.
        self.use_momentum_filter = use_momentum_filter
        self.momentum_lookback_days = max(2, int(momentum_lookback_days))
        self.momentum_spy_block_threshold = float(momentum_spy_block_threshold)
        self._momentum_cache: Optional[Tuple[float, float]] = None  # (cached_at, spy_return)
        # News overlay (structural-break guard): when on, a live material
        # catalyst on either leg blocks new entries and (optionally) exits an
        # open pair, because cointegration may break. Off by default; scores
        # come from reports/news_signal_latest.csv via the session.
        self.use_news_overlay = use_news_overlay
        self.news_scores = news_scores if news_scores is not None else {}
        self.news_exit_on_catalyst = news_exit_on_catalyst
        self.news_min_intensity = float(news_min_intensity)
        self.pair_state_dir = pair_state_dir or os.path.join(
            os.path.dirname(__file__), "..", "..", "data", "strategy_state", "pairs"
        )
        # Entries settle before run_once returns: both legs filled, or nothing (see _settle_entry).
        self.entry_fill_timeout = max(0.0, float(entry_fill_timeout))
        self.entry_poll_seconds = max(0.1, float(entry_poll_seconds))
        # No leg may be larger than this; default = leg 1's own maximum ($250 x 2 = $500).
        self.max_leg_notional = float(
            max_leg_notional
            if max_leg_notional is not None
            else target_leg_notional * self.max_size_multiplier
        )
        # Cointegration gate, decided once per trading day (see _pair_for_today).
        self._gate_day: Optional[str] = None
        self._gate_pair: Optional[Pair] = None

    @property
    def _position_state_path(self) -> str:
        return os.path.join(self.pair_state_dir, f"{self.symbol1}_{self.symbol2}.json")

    def _record_position_opened(self, side: str, opened_on: Optional[str] = None) -> None:
        os.makedirs(self.pair_state_dir, exist_ok=True)
        payload = {
            "pair": f"{self.symbol1}/{self.symbol2}",
            "side": side,
            "opened_on": opened_on or date.today().isoformat(),
            "spread_convention": SPREAD_CONVENTION,
        }
        tmp = self._position_state_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, self._position_state_path)

    def _clear_position_state(self) -> None:
        try:
            os.remove(self._position_state_path)
        except FileNotFoundError:
            pass

    def _infer_position_opened_on(self, state: str) -> Optional[str]:
        log_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "live_sessions")
        try:
            names = sorted(
                name
                for name in os.listdir(log_dir)
                if name.startswith("session_") and name.endswith(".jsonl")
            )
        except OSError:
            return None

        pair_name = f"{self.symbol1}/{self.symbol2}"
        held_by_day = []
        for name in names:
            signal_held = False
            positions_held = None
            try:
                with open(os.path.join(log_dir, name)) as fh:
                    for line in fh:
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        message = str(row.get("message", ""))
                        if (
                            row.get("event") == "bot_action"
                            and row.get("pair") == pair_name
                            and f"state={state}" in message
                        ):
                            signal_held = True
                        positions = row.get("positions")
                        if isinstance(positions, list):
                            symbols = {
                                str(pos.get("symbol")) if isinstance(pos, dict) else str(pos)
                                for pos in positions
                            }
                            positions_held = self.symbol1 in symbols and self.symbol2 in symbols
            except OSError:
                continue
            held = positions_held if positions_held is not None else signal_held
            held_by_day.append((name[8:18], held))

        opened_on = None
        for day, held in reversed(held_by_day):
            if held:
                opened_on = day
            elif opened_on is not None:
                break
        return opened_on

    def _position_opened_on(self, state: str) -> str:
        try:
            with open(self._position_state_path) as fh:
                saved = json.load(fh)
            if saved.get("side") == state and saved.get("opened_on"):
                return str(saved["opened_on"])
        except (OSError, ValueError):
            pass
        opened_on = self._infer_position_opened_on(state) or date.today().isoformat()
        self._record_position_opened(state, opened_on)
        return opened_on

    def _load_price_frame(self, extra_bars: int = 0) -> pd.DataFrame:
        limit = self.lookback_bars + max(0, int(extra_bars))
        bars_1 = self.client.fetch_recent_bars(self.symbol1, limit=limit)
        bars_2 = self.client.fetch_recent_bars(self.symbol2, limit=limit)

        df1 = (
            bars_1[["timestamp", "close"]]
            .rename(columns={"close": self.symbol1})
            .set_index("timestamp")
        )
        df2 = (
            bars_2[["timestamp", "close"]]
            .rename(columns={"close": self.symbol2})
            .set_index("timestamp")
        )
        frame = pd.concat([df1, df2], axis=1).dropna().sort_index()
        return frame

    @staticmethod
    def _completed_bars(frame: pd.DataFrame) -> pd.DataFrame:
        """Daily bars of sessions before today (ET). Today's bar is still forming.

        A bar's session date is its UTC calendar date: Alpaca stamps daily bars at midnight
        New York time (04:00/05:00 UTC), and some sources at midnight UTC; both keep the date.
        """
        idx = pd.DatetimeIndex(frame.index)
        if idx.tz is not None:
            idx = idx.tz_convert("UTC")
        days = idx.strftime("%Y-%m-%d")
        return frame[days < _et_today()]

    def _build_pair(self, frame: pd.DataFrame) -> Optional[Pair]:
        """Cointegration gate on the last `lookback_bars` completed daily bars (today's bar is left out)."""
        data = self._completed_bars(frame)[[self.symbol1, self.symbol2]].iloc[-self.lookback_bars :]
        pairs = self.strategy.find_cointegrated_pairs(
            data, pvalue_threshold=self.coint_pvalue_threshold
        )
        for pair in pairs:
            if {pair.symbol1, pair.symbol2} == {self.symbol1, self.symbol2}:
                return pair
        return None

    def _pair_for_today(self, frame: pd.DataFrame) -> Optional[Pair]:
        """The day's gate result: decided on the first cycle of each trading day, then reused.

        The test used to rerun every minute on a frame that included today's still-forming bar,
        so the p-value flickered across the threshold and positions were closed and reopened
        within minutes (PSX/VLO on Nov 3). Hedge ratio and spread statistics are fixed for the
        day too; the z-score still moves with live prices.
        """
        today = _et_today()
        if self._gate_day != today:
            pair = self._build_pair(frame)
            self._gate_day, self._gate_pair = today, pair
            if pair is None:
                print(
                    f"  [GATE] {self.symbol1}/{self.symbol2} fails the cointegration test "
                    f"(p >= {self.coint_pvalue_threshold}) on completed bars; fixed for {today}"
                )
            else:
                print(
                    f"  [GATE] {self.symbol1}/{self.symbol2} p={pair.cointegration_pvalue:.3f} "
                    f"hedge ratio {pair.hedge_ratio:+.3f} on completed bars; fixed for {today}"
                )
        return self._gate_pair

    @staticmethod
    def _qty_from_position(position: Dict) -> float:
        qty = float(position.get("qty", 0) or 0)
        side = str(position.get("side", "")).lower()
        if side == "short" and qty > 0:
            qty = -qty
        return qty

    def _pair_state(self) -> Tuple[str, float, float]:
        pos_1 = self.client.get_position(self.symbol1)
        pos_2 = self.client.get_position(self.symbol2)
        qty_1 = self._qty_from_position(pos_1) if pos_1 else 0.0
        qty_2 = self._qty_from_position(pos_2) if pos_2 else 0.0

        if qty_1 > 0 and qty_2 < 0:
            return "long", qty_1, qty_2
        if qty_1 < 0 and qty_2 > 0:
            return "short", qty_1, qty_2
        if qty_1 == 0 and qty_2 == 0:
            return "flat", 0.0, 0.0
        return "mismatch", qty_1, qty_2

    def _target_quantities(
        self, latest_price_1: float, latest_price_2: float, pair: Pair
    ) -> Tuple[int, int]:
        qty_1 = max(1, int(self.target_leg_notional / max(latest_price_1, 1e-9)))
        qty_2 = max(1, int(round(abs(pair.hedge_ratio) * qty_1)))
        return qty_1, qty_2

    def _confidence_multiplier(self, zscore: float) -> float:
        """Scale entry size by spread stretch. |z| >= 2.5 -> max, < 1.5 -> half."""
        if not self.dynamic_sizing:
            return 1.0
        az = abs(float(zscore))
        if az >= 2.5:
            mult = self.max_size_multiplier  # high-conviction
        elif az >= 2.0:
            mult = 1.0 + 0.5 * (self.max_size_multiplier - 1.0)
        elif az >= 1.5:
            mult = 1.0  # baseline
        else:
            mult = 0.5  # marginal — defensive
        return min(mult, self.max_size_multiplier)

    def _sized_quantities(
        self, latest_price_1: float, latest_price_2: float, pair: Pair, zscore: float
    ) -> Tuple[int, int]:
        """Compute target quantities with dynamic sizing applied."""
        base_q1, base_q2 = self._target_quantities(latest_price_1, latest_price_2, pair)
        mult = self._confidence_multiplier(zscore)
        if mult == 1.0:
            return base_q1, base_q2
        return max(1, int(round(base_q1 * mult))), max(1, int(round(base_q2 * mult)))

    def _cap_leg_notional(
        self, qty_1: int, qty_2: int, price_1: float, price_2: float, pair: Pair
    ) -> Tuple[int, int]:
        """Shrink the pair until no leg is worth more than max_leg_notional.

        Leg 2 was |hedge ratio| x leg-1 shares with no limit: IEF/SHY put $651 in SHY against
        $182 of IEF, and INTC/AMD would have put about $6,800 in AMD. When a leg is over the
        cap, leg 2 is re-hedged to round(|hedge ratio| x leg-1 shares), and leg 1 is cut one
        share at a time until both legs fit. Returns (0, 0) when even one share of leg 1
        cannot be hedged under the cap; the entry is then blocked.
        """
        cap = self.max_leg_notional
        if cap <= 0 or (qty_1 * price_1 <= cap and qty_2 * price_2 <= cap):
            return qty_1, qty_2
        beta = abs(pair.hedge_ratio)
        for n1 in range(int(qty_1), 0, -1):
            n2 = max(1, int(round(beta * n1)))
            if n1 * price_1 <= cap and n2 * price_2 <= cap:
                return n1, n2
        return 0, 0

    def _regime_state(self):
        """Current volatility regime (cached in the detector), or None if off."""
        if not self.use_regime or self.regime_detector is None:
            return None
        try:
            return self.regime_detector.current()
        except Exception:
            return None

    def _effective_min_zscore(self) -> float:
        """Hybrid entry |z| gate, tightened/loosened by volatility regime."""
        state = self._regime_state()
        if state is None:
            return self.hybrid_min_zscore
        return float(state.entry_zscore)

    def _effective_entry_threshold(self) -> float:
        """Z-score-mode entry threshold, tightened/loosened by volatility regime."""
        state = self._regime_state()
        if state is None:
            return self.entry_threshold
        return float(state.entry_zscore)

    def _limit_price(self, symbol: str, side: str) -> Optional[float]:
        """Mid-price with 1c improvement toward the taker (better fill probability)."""
        if not self.use_limit_orders:
            return None
        quote = self.client.fetch_latest_quote(symbol)
        if not quote:
            return None
        bid, ask = quote["bid"], quote["ask"]
        if bid <= 0 or ask <= 0 or ask < bid:
            return None
        spread = ask - bid
        # If spread is super wide (>1% of mid), bail and use market — likely thin/illiquid.
        mid = (bid + ask) / 2.0
        if spread > 0.01 * mid:
            return None
        # Be 1c aggressive toward the touch we're crossing, capped at the touch.
        if side == "buy":
            return min(ask, mid + 0.01)
        else:  # sell
            return max(bid, mid - 0.01)

    # client_order_id prefixes of this bot's own orders: "<tag>-<SYMBOL>-...".
    _OWN_TAGS = ("long", "short", "close", "complete", "unwind")
    _ENTRY_TAGS = ("long", "short")
    _ORDER_DONE = (
        "filled",
        "canceled",
        "cancelled",
        "expired",
        "rejected",
        "done_for_day",
        "replaced",
    )

    @staticmethod
    def _cid(tag: str, symbol: str) -> str:
        return f"{tag}-{symbol}-{int(time.time())}-{uuid.uuid4().hex[:6]}"

    def _own_open_orders(self) -> List[Dict]:
        """Open orders this bot placed on its two legs (matched by client_order_id prefix)."""
        own = []
        for order in self.client.get_open_orders():
            sym = str(order.get("symbol", "")).upper()
            cid = str(order.get("client_order_id") or "")
            if sym in (self.symbol1, self.symbol2) and any(
                cid.startswith(f"{t}-{sym}-") for t in self._OWN_TAGS
            ):
                own.append(order)
        return own

    def _orders_in_flight(self, dry_run: bool) -> bool:
        """True while this bot still has orders working on its legs; the cycle then does nothing else.

        Acting on positions while orders were still working is what produced the stacked
        entries Alpaca rejected as possible wash trades (PSX/VLO, Nov 3). Leftover entry
        orders are cancelled; close orders are left to fill.
        """
        pending = self._own_open_orders()
        if not pending:
            return False
        for order in pending:
            tag = str(order.get("client_order_id") or "").split("-")[0]
            desc = f"{order.get('symbol')} {order.get('side')} {order.get('qty')} ({tag})"
            if tag in self._ENTRY_TAGS and not dry_run:
                try:
                    self.client.cancel_order(order["id"])
                    print(f"  [ORDERS] cancelled leftover entry order {desc}")
                except Exception as exc:
                    print(f"  [ORDERS] could not cancel {desc}: {exc}")
            else:
                print(f"  [ORDERS] waiting for {desc}")
        print(
            f"  [ORDERS] {self.symbol1}/{self.symbol2}: {len(pending)} order(s) still open; "
            f"no new orders this cycle"
        )
        return True

    def _submit_pair_leg(self, symbol: str, side: str, qty: int, tag: str) -> Dict:
        """Submit one leg as a limit (if quote available) else market."""
        cid = self._cid(tag, symbol)
        lp = self._limit_price(symbol, side)
        if lp is not None:
            return self.client.submit_order(
                symbol,
                side,
                qty,
                order_type="limit",
                limit_price=lp,
                time_in_force="day",
                client_order_id=cid,
            )
        return self.client.submit_order(symbol, side, qty, client_order_id=cid)

    def _close_pair(self, qty_1: float, qty_2: float, dry_run: bool, reason: str):
        if qty_1 == 0 and qty_2 == 0:
            return
        print(
            f"  Closing pair ({reason}): {self.symbol1}={qty_1:+.0f}, {self.symbol2}={qty_2:+.0f}"
        )
        if dry_run:
            return

        # CLOSES stay as MARKET orders: stop-losses, kill-switch, breaker exits
        # must always execute. Limit-order entries only.
        if qty_1 > 0:
            self.client.submit_order(
                self.symbol1,
                "sell",
                int(abs(qty_1)),
                client_order_id=self._cid("close", self.symbol1),
            )
        elif qty_1 < 0:
            self.client.submit_order(
                self.symbol1,
                "buy",
                int(abs(qty_1)),
                client_order_id=self._cid("close", self.symbol1),
            )

        if qty_2 > 0:
            self.client.submit_order(
                self.symbol2,
                "sell",
                int(abs(qty_2)),
                client_order_id=self._cid("close", self.symbol2),
            )
        elif qty_2 < 0:
            self.client.submit_order(
                self.symbol2,
                "buy",
                int(abs(qty_2)),
                client_order_id=self._cid("close", self.symbol2),
            )
        self._clear_position_state()

    def _open_pair(self, side: str, qty_1: int, qty_2: int, dry_run: bool):
        order_kind = "LIMIT@mid" if self.use_limit_orders else "MARKET"
        print(
            f"  Opening {side} pair [{order_kind}]: {self.symbol1}={qty_1}, {self.symbol2}={qty_2}"
        )
        if dry_run:
            return

        side_1, side_2 = ("buy", "sell") if side == "long" else ("sell", "buy")
        tag_1, tag_2 = ("long", "short") if side == "long" else ("short", "long")
        first = self._submit_pair_leg(self.symbol1, side_1, qty_1, tag_1)
        print(f"    {self.symbol1} order: {first.get('id', first)}")
        try:
            second = self._submit_pair_leg(self.symbol2, side_2, qty_2, tag_2)
            print(f"    {self.symbol2} order: {second.get('id', second)}")
        except Exception as exc:
            print(f"  [ENTRY] {self.symbol2} order failed ({exc}); backing out of {self.symbol1}")
            second = None
        legs = [
            {"symbol": self.symbol1, "side": side_1, "qty": int(qty_1), "order": first},
            {"symbol": self.symbol2, "side": side_2, "qty": int(qty_2), "order": second},
        ]
        if self._settle_entry(legs):
            self._record_position_opened(side)
        else:
            self._clear_position_state()

    def _leg_done(self, leg: Dict) -> bool:
        order = leg.get("order")
        return not order or str(order.get("status", "")).lower() in self._ORDER_DONE

    @staticmethod
    def _leg_filled(leg: Dict) -> int:
        order = leg.get("order") or {}
        try:
            return int(float(order.get("filled_qty") or 0))
        except (TypeError, ValueError):
            return 0

    def _refresh_leg(self, leg: Dict) -> None:
        order = leg.get("order")
        if not order or not order.get("id") or self._leg_done(leg):
            return
        try:
            leg["order"] = self.client.get_order(order["id"])
        except Exception as exc:
            print(f"  [ENTRY] status check for {leg['symbol']} failed: {exc}")

    def _settle_entry(self, legs: List[Dict]) -> bool:
        """Make a pair entry all-or-nothing before run_once returns. True if the pair is on.

        Waits up to entry_fill_timeout for both orders. Both filled: done. Nothing filled:
        both cancelled, flat. Anything in between (one leg, or partial fills): what is still
        working is cancelled and both legs are finished at market; if that fails, the filled
        shares are sold back at market. Before, the bot moved on right after submitting, the
        next cycle found one leg filled, called it a mismatch, closed it and re-entered: 306
        mismatch closes against 123 entries in the session logs.
        """
        polls = max(1, int(math.ceil(self.entry_fill_timeout / self.entry_poll_seconds)))
        for i in range(polls + 1):
            for leg in legs:
                self._refresh_leg(leg)
            if all(self._leg_filled(leg) >= leg["qty"] for leg in legs):
                print("  [ENTRY] both legs filled")
                return True
            if any(leg["order"] is None for leg in legs) or all(
                self._leg_done(leg) for leg in legs
            ):
                break
            if i < polls:
                time.sleep(self.entry_poll_seconds)

        for leg in legs:
            if not self._leg_done(leg):
                try:
                    self.client.cancel_order(leg["order"]["id"])
                except Exception as exc:
                    print(f"  [ENTRY] cancel of {leg['symbol']} failed: {exc}")
        for _ in range(5):  # read the final fills once the cancels have landed
            for leg in legs:
                self._refresh_leg(leg)
            if all(self._leg_done(leg) for leg in legs):
                break
            time.sleep(1.0)

        held = [self._leg_filled(leg) for leg in legs]
        if all(h >= leg["qty"] for h, leg in zip(held, legs)):
            print("  [ENTRY] both legs filled")
            return True
        if not any(held):
            print(
                f"  [ENTRY] no fill within {self.entry_fill_timeout:.0f}s; orders cancelled, staying flat"
            )
            return False

        fills = ", ".join(f"{leg['symbol']} {h}/{leg['qty']}" for h, leg in zip(held, legs))
        try:
            for k, leg in enumerate(legs):
                rest = leg["qty"] - held[k]
                if rest > 0:
                    self.client.submit_order(
                        leg["symbol"],
                        leg["side"],
                        rest,
                        client_order_id=self._cid("complete", leg["symbol"]),
                    )
                    held[k] += rest
        except Exception as exc:
            print(f"  [ENTRY] filled {fills}; finishing at market failed ({exc}); unwinding")
            for k, leg in enumerate(legs):
                if held[k] > 0:
                    back = "sell" if leg["side"] == "buy" else "buy"
                    try:
                        self.client.submit_order(
                            leg["symbol"],
                            back,
                            held[k],
                            client_order_id=self._cid("unwind", leg["symbol"]),
                        )
                    except Exception as exc2:
                        print(
                            f"  [ENTRY] unwind of {leg['symbol']} failed ({exc2}); "
                            f"the next cycle closes it as a mismatch"
                        )
            return False
        print(
            f"  [ENTRY] filled {fills} in {self.entry_fill_timeout:.0f}s; finished the rest at market"
        )
        return True

    def _run_rl_model(self, model, meta, frame: pd.DataFrame, pair) -> str:
        """Run a single RL model and return 'long' | 'short' | 'hold'.

        Honors the model's training timeframe (from meta): a daily model runs on
        the daily frame; an intraday model fetches a fresh intraday window and
        uses the intraday spread stats so its observations match training.
        """
        from src.live.rl_signal import get_rl_signal

        prices1 = frame[self.symbol1].values
        prices2 = frame[self.symbol2].values
        tf = (meta or {}).get("timeframe", "1Day")
        if tf != "1Day":
            try:
                bars_per_day = {"1Min": 390, "5Min": 78, "15Min": 26, "30Min": 13, "1Hour": 7}.get(
                    tf, 78
                )
                limit = max(200, bars_per_day * 5)
                f1 = self.client.fetch_recent_bars(self.symbol1, limit=limit, timeframe=tf)
                f2 = self.client.fetch_recent_bars(self.symbol2, limit=limit, timeframe=tf)
                df1 = (
                    f1[["timestamp", "close"]]
                    .rename(columns={"close": self.symbol1})
                    .set_index("timestamp")
                )
                df2 = (
                    f2[["timestamp", "close"]]
                    .rename(columns={"close": self.symbol2})
                    .set_index("timestamp")
                )
                intra = pd.concat([df1, df2], axis=1).dropna().sort_index()
                if len(intra) >= 80:
                    p1_rl = intra[self.symbol1].values
                    p2_rl = intra[self.symbol2].values
                    spr_mean_rl = (
                        meta.get("intraday_spread_mean") if meta else None
                    ) or pair.spread_mean
                    spr_std_rl = (
                        meta.get("intraday_spread_std") if meta else None
                    ) or pair.spread_std
                    return get_rl_signal(
                        model,
                        p1_rl,
                        p2_rl,
                        pair.hedge_ratio,
                        float(spr_mean_rl),
                        float(spr_std_rl),
                    )
                print(f"  [RL] Intraday fetch returned {len(intra)} bars (<80), using daily input")
            except Exception as exc:
                print(f"  [RL] Intraday fetch failed ({exc}), using daily input")
        return get_rl_signal(
            model,
            prices1,
            prices2,
            pair.hedge_ratio,
            pair.spread_mean,
            pair.spread_std,
        )

    def _get_rl_signal_multi(self, frame: pd.DataFrame, pair) -> Optional[Dict]:
        """Layer a daily DIRECTION model with an intraday TIMING model.

        Returns the combined signal dict, or None when both slot models are not
        available (the caller then falls back to the single-model path).

        Prop-desk style layering:
          - the daily model sets the directional bias (long/short/flat spread);
          - the intraday model times the entry within the day;
          - we act only when intraday timing AGREES with the daily direction;
          - if the daily bias is flat, or intraday flips against it, we close.
        """
        from src.live.rl_signal import load_rl_model

        pair_key = f"{self.symbol1}_{self.symbol2}"
        if self._rl_model_daily is None:
            m, meta = load_rl_model(pair_key, max_age_days=7, slot="daily")
            if m is None:
                return None
            self._rl_model_daily, self._rl_meta_daily = m, meta or {}
            print(f"  [MTF] Loaded daily-direction model for {pair_key}")
        if self._rl_model_intraday is None:
            m, meta = load_rl_model(pair_key, max_age_days=7, slot="intraday")
            if m is None:
                return None
            self._rl_model_intraday, self._rl_meta_intraday = m, meta or {}
            tf = self._rl_meta_intraday.get("timeframe", self.intraday_timeframe)
            print(f"  [MTF] Loaded intraday-timing model for {pair_key} (tf={tf})")

        daily_dir = self._run_rl_model(self._rl_model_daily, self._rl_meta_daily, frame, pair)
        intra_timing = self._run_rl_model(
            self._rl_model_intraday, self._rl_meta_intraday, frame, pair
        )

        if daily_dir == "hold":
            final = "close"  # no directional conviction -> stand aside / exit
        elif intra_timing == daily_dir:
            final = daily_dir  # direction confirmed by intraday timing -> act
        elif intra_timing == "hold":
            final = "hold"  # right direction, not the moment yet
        else:
            final = "close"  # intraday points against the daily bias -> exit

        prices1 = frame[self.symbol1].values
        prices2 = frame[self.symbol2].values
        spread = prices1 - pair.hedge_ratio * prices2
        zscore = (spread[-1] - pair.spread_mean) / max(pair.spread_std, 1e-8)
        return {
            "signal": final,
            "zscore": float(zscore),
            "spread": float(spread[-1]),
            "rl_raw": f"{daily_dir}/{intra_timing}",
        }

    def _get_rl_signal(self, frame: pd.DataFrame, pair) -> Dict:
        """Use the RL model(s) to generate a trade signal."""
        # Multi-timeframe layering first; falls back to single model if the
        # daily/intraday slot models are not both present.
        if self.use_multi_timeframe:
            multi = self._get_rl_signal_multi(frame, pair)
            if multi is not None:
                return multi

        from src.live.rl_signal import (
            train_rl_signal_model,
            load_rl_model,
            save_rl_model,
        )

        prices1 = frame[self.symbol1].values
        prices2 = frame[self.symbol2].values
        pair_key = f"{self.symbol1}_{self.symbol2}"

        # Load a cached model first (trained pre-market), else train lazily.
        if self._rl_model is None:
            cached, meta = load_rl_model(pair_key, max_age_days=7)
            if cached is not None:
                self._rl_model = cached
                self._rl_meta = meta or {}
                tf = self._rl_meta.get("timeframe", "1Day")
                print(f"  [RL] Loaded cached model for {pair_key} (tf={tf})")
            else:
                print(f"  [RL] Training signal model on {len(prices1)} bars...")
                self._rl_model = train_rl_signal_model(
                    prices1=prices1,
                    prices2=prices2,
                    hedge_ratio=pair.hedge_ratio,
                    spread_mean=pair.spread_mean,
                    spread_std=pair.spread_std,
                    timesteps=self.rl_timesteps,
                )
                self._rl_meta = {
                    "symbol1": self.symbol1,
                    "symbol2": self.symbol2,
                    "hedge_ratio": pair.hedge_ratio,
                    "spread_mean": pair.spread_mean,
                    "spread_std": pair.spread_std,
                    "timeframe": "1Day",
                    "n_bars": int(len(prices1)),
                }
                save_rl_model(self._rl_model, pair_key, meta=self._rl_meta)
                print("  [RL] Model trained and cached.")

        rl_signal = self._run_rl_model(self._rl_model, self._rl_meta, frame, pair)

        # Z-score from DAILY frame (used by hybrid logic and logging).
        spread = prices1 - pair.hedge_ratio * prices2
        zscore = (spread[-1] - pair.spread_mean) / max(pair.spread_std, 1e-8)

        # Map RL signal to bot format
        if rl_signal == "long":
            sig = "long"
        elif rl_signal == "short":
            sig = "short"
        else:
            sig = "close"

        return {"signal": sig, "zscore": float(zscore), "spread": float(spread[-1])}

    def _get_hybrid_signal(self, frame: pd.DataFrame, pair, latest) -> Dict:
        """
        Combine cointegration (already gated upstream), z-score and the RL policy.

        - Cointegration decided this pair is eligible (run_once returns early otherwise).
        - RL proposes the direction (adaptive timing).
        - Z-score acts as a statistical confirmation/safety filter:
            * an RL *entry* is only allowed when the spread is genuinely stretched
              (|z| >= hybrid_min_zscore) AND z agrees with the RL direction;
            * an *exit* fires if EITHER the RL says close OR the spread has reverted
              inside the exit band (whichever happens first -> tighter risk).
        """
        rl = self._get_rl_signal(frame, pair)
        z = rl["zscore"]
        rl_sig = rl["signal"]

        # Entry |z| gate, adapted to the current volatility regime when enabled.
        min_z = self._effective_min_zscore()

        # Statistical exit: spread back near the mean -> take profit / flatten.
        zscore_reverted = abs(z) < self.exit_threshold

        # Z-score override: when the spread is extremely stretched (|z| >= override
        # threshold), enter on z-score direction alone regardless of RL opinion.
        # A design choice, not a measured edge: replayed on daily bars, entries at
        # |z| >= 2 lost $16 over 8 trades (2022-2024) and made $14 over 5 (2025-Apr 2026).
        if abs(z) >= self.zscore_override_threshold:
            if z <= -self.zscore_override_threshold:
                final = "long"
            else:
                final = "short"
            rl_sig = f"{rl_sig}->zOVR"  # tag for logging
        elif rl_sig == "long":
            # RL wants long spread (spread cheap). Confirm spread is actually low.
            if z <= -min_z:
                final = "long"
            elif zscore_reverted:
                final = "close"
            else:
                final = "hold"
        elif rl_sig == "short":
            # RL wants short spread (spread rich). Confirm spread is actually high.
            if z >= min_z:
                final = "short"
            elif zscore_reverted:
                final = "close"
            else:
                final = "hold"
        else:  # RL says close/hold
            final = "close" if zscore_reverted else "hold"

        return {
            "signal": final,
            "zscore": float(z),
            "spread": rl["spread"],
            "rl_raw": rl_sig,
        }

    def _pair_unrealized(self) -> Tuple[float, float]:
        """Combined unrealized P&L and gross notional of the open pair (live)."""
        upl = 0.0
        notional = 0.0
        for sym in (self.symbol1, self.symbol2):
            pos = self.client.get_position(sym)
            if pos:
                upl += float(pos.get("unrealized_pl", 0) or 0)
                notional += abs(float(pos.get("market_value", 0) or 0))
        return upl, notional

    def _leg_daily_moves(self, frame: pd.DataFrame) -> List[float]:
        """Most recent close-to-close move for each leg, for the entry filter."""
        moves = []
        for sym in (self.symbol1, self.symbol2):
            closes = frame[sym].values
            if len(closes) >= 2 and closes[-2]:
                moves.append(float((closes[-1] - closes[-2]) / closes[-2]))
            else:
                moves.append(0.0)
        return moves

    def _spy_momentum(self) -> Optional[float]:
        """N-day SPY return as a market-trend proxy. Cached 5 min."""
        import time as _t

        now = _t.time()
        if self._momentum_cache is not None and (now - self._momentum_cache[0]) < 300:
            return self._momentum_cache[1]
        try:
            bars = self.client.fetch_recent_bars(
                "SPY", limit=self.momentum_lookback_days + 5, timeframe="1Day"
            )
        except Exception:
            return None
        if bars is None or "close" not in bars or len(bars) < self.momentum_lookback_days + 1:
            return None
        closes = bars["close"].astype(float).values
        ret = float(
            (closes[-1] - closes[-1 - self.momentum_lookback_days])
            / closes[-1 - self.momentum_lookback_days]
        )
        self._momentum_cache = (now, ret)
        return ret

    def _leg_momentum(self, frame: pd.DataFrame) -> Tuple[float, float]:
        """N-day return for each leg from the price frame."""
        n = self.momentum_lookback_days
        legs = []
        for sym in (self.symbol1, self.symbol2):
            closes = frame[sym].values
            if len(closes) > n and closes[-1 - n]:
                legs.append(float((closes[-1] - closes[-1 - n]) / closes[-1 - n]))
            else:
                legs.append(0.0)
        return legs[0], legs[1]

    def _momentum_aligned(self, signal_direction: str, frame: pd.DataFrame) -> Tuple[bool, str]:
        """Return (allowed, reason). Blocks entries that fight market/leg momentum.

        Rules:
          1. SPY strong-trend block: if |SPY 5d return| >= threshold, only allow
             entries that go WITH the trend (long-spread when SPY up, short when down).
          2. Leg-momentum sanity: don't buy the leg that's been falling hardest vs.
             its pair partner over the lookback window.
        """
        spy_ret = self._spy_momentum()
        if spy_ret is None:
            return True, ""  # data missing -> don't block

        thresh = self.momentum_spy_block_threshold
        if abs(spy_ret) >= thresh:
            # Long spread = buy leg1 / short leg2 (leg1-heavy directional bet).
            # In a strong UP trend, long-spread bets that leg1 outperforms work.
            # In a strong DOWN trend, short-spread bets work.
            if signal_direction == "long" and spy_ret < -thresh:
                return False, f"SPY {spy_ret * 100:+.1f}% downtrend blocks long-spread entry"
            if signal_direction == "short" and spy_ret > thresh:
                return False, f"SPY {spy_ret * 100:+.1f}% uptrend blocks short-spread entry"

        # Leg-momentum sanity check: the leg you're BUYING should not be
        # massively underperforming the leg you're SHORTING by recent momentum.
        m1, m2 = self._leg_momentum(frame)
        spread_mom = m1 - m2  # leg1 minus leg2 momentum
        # Long spread = long leg1, short leg2 -> want leg1 not crashing vs leg2.
        # Block if spread_mom is very negative (leg1 sharply underperforming).
        if signal_direction == "long" and spread_mom < -0.05:  # -5% momentum gap
            return (
                False,
                f"leg-momentum: {self.symbol1} {m1 * 100:+.1f}% vs {self.symbol2} {m2 * 100:+.1f}% (gap {spread_mom * 100:.1f}%)",
            )
        if signal_direction == "short" and spread_mom > 0.05:
            return (
                False,
                f"leg-momentum: {self.symbol1} {m1 * 100:+.1f}% vs {self.symbol2} {m2 * 100:+.1f}% (gap {spread_mom * 100:+.1f}%)",
            )

        return True, ""

    def run_once(self, dry_run: bool = False):
        account = self.client.get_account()
        if str(account.get("trading_blocked", False)).lower() == "true":
            raise RuntimeError("Account is trading-blocked")

        # --- Guardrail layer 4: daily portfolio loss kill switch ---
        if self.use_guardrails:
            try:
                equity = float(account.get("equity", 0) or 0)
                last_equity = float(account.get("last_equity", equity) or equity)
                daily_pnl = equity - last_equity
                if self.guardrails.update_daily_pnl(daily_pnl):
                    print(
                        f"  [GUARD] KILL SWITCH: {self.guardrails.halt_reason}. Flattening + halting for the day."
                    )
                    state, qty_1, qty_2 = self._pair_state()
                    if qty_1 or qty_2:
                        self._close_pair(qty_1, qty_2, dry_run, reason="kill-switch")
                    return
            except Exception as exc:
                print(f"  [GUARD] daily P&L check skipped: {exc}")

        # One extra bar so the gate still sees `lookback_bars` completed sessions next to today's.
        full = self._load_price_frame(extra_bars=1)
        frame = full.iloc[-self.lookback_bars :]
        pair = self._pair_for_today(full)
        state, qty_1, qty_2 = self._pair_state()

        # Never act while this bot's own orders are still working on either leg.
        if (state != "flat" or pair is not None) and self._orders_in_flight(dry_run):
            return

        if state in ("long", "short"):
            opened_on = self._position_opened_on(state)
            age_reason = self.guardrails.max_holding_period_hit(opened_on)
            if age_reason:
                print(f"  [GUARD] {age_reason} -> closing position")
                self._close_pair(qty_1, qty_2, dry_run, reason="max-hold")
                return
        elif state == "flat":
            self._clear_position_state()

        if pair is None:
            if state in ("long", "short", "mismatch"):
                print(f"  [GUARD] cointegration gate failed with open position -> closing")
                self._close_pair(qty_1, qty_2, dry_run, reason="cointegration-break")
                return
            print(
                f"[{self.symbol1}/{self.symbol2}] pair does not currently clear cointegration gate ({self.coint_pvalue_threshold})"
            )
            return

        latest = frame.iloc[-1]

        # Get signal: RL model, hybrid (cointegration+z-score+RL), or fixed z-score
        if self.signal_mode == "hybrid":
            signal = self._get_hybrid_signal(frame, pair, latest)
        elif self.signal_mode == "rl":
            signal = self._get_rl_signal(frame, pair)
        else:
            signal = self.strategy.get_trading_signal(
                float(latest[self.symbol1]),
                float(latest[self.symbol2]),
                pair,
                entry_threshold=self._effective_entry_threshold(),
                exit_threshold=self.exit_threshold,
            )

        mode_tag = {"hybrid": " [HYBRID]", "rl": " [RL]"}.get(self.signal_mode, "")
        rl_raw = f" rl={signal['rl_raw']}" if "rl_raw" in signal else ""
        size_mult = self._confidence_multiplier(signal["zscore"])
        size_tag = f" size={size_mult:.2f}x" if size_mult != 1.0 else ""
        regime_state = self._regime_state()
        regime_tag = (
            f" regime={regime_state.regime}@|z|>{regime_state.entry_zscore:.1f}"
            if regime_state is not None
            else ""
        )
        print(
            f"[{latest.name}] {self.symbol1}/{self.symbol2} z={signal['zscore']:+.2f} "
            f"signal={signal['signal']} state={state} px1={latest[self.symbol1]:.2f} px2={latest[self.symbol2]:.2f}"
            f"{mode_tag}{rl_raw}{size_tag}{regime_tag}"
        )

        px_1, px_2 = float(latest[self.symbol1]), float(latest[self.symbol2])
        sized_qty = self._sized_quantities(px_1, px_2, pair, signal["zscore"])
        target_qty_1, target_qty_2 = self._cap_leg_notional(*sized_qty, px_1, px_2, pair)

        if state == "mismatch":
            self._close_pair(qty_1, qty_2, dry_run, reason="mismatch")
            return

        # --- Guardrail layers 1, 3, 5 & 6 + news overlay: circuit breaker +
        # stop-loss + trend exit + profit-lock + structural-break catalyst exit ---
        market_move = None
        breaker_active = False
        if self.use_guardrails:
            market_move = self.guardrails.market_daily_move()
            breaker_active = self.guardrails.breaker_active(market_move)
            # Trend-day tracking runs every cycle (clears itself when flat).
            trend_reason = self.guardrails.check_trend_exit(signal["zscore"], state)
            if state in ("long", "short"):
                upl, notional = self._pair_unrealized()
                stop_reason = self.guardrails.position_stop_hit(
                    upl, notional=notional, breaker_active=breaker_active
                )
                if stop_reason:
                    print(f"  [GUARD] {stop_reason} -> closing position")
                    self._close_pair(qty_1, qty_2, dry_run, reason="stop-loss")
                    return
                # News overlay: a fresh material catalyst on either leg means the
                # spread may not revert — exit rather than ride a structural break.
                if (
                    self.use_news_overlay
                    and self.news_exit_on_catalyst
                    and _pair_break_gate is not None
                ):
                    ok, news_reason = _pair_break_gate(
                        self.symbol1,
                        self.symbol2,
                        self.news_scores,
                        min_intensity=self.news_min_intensity,
                    )
                    if not ok:
                        print(f"  [NEWS] {news_reason} -> closing position")
                        self._close_pair(qty_1, qty_2, dry_run, reason="news-catalyst")
                        return
                # Profit-lock: bail when we give back too much of a peak gain.
                lock_reason = self.guardrails.check_profit_lock(upl, state)
                if lock_reason:
                    print(f"  [GUARD] {lock_reason} -> closing position")
                    self._close_pair(qty_1, qty_2, dry_run, reason="profit-lock")
                    return
                if trend_reason:
                    print(f"  [GUARD] {trend_reason} -> closing position")
                    self._close_pair(qty_1, qty_2, dry_run, reason="trend-exit")
                    return
                if breaker_active:
                    print(
                        f"  [GUARD] circuit breaker active ({self.guardrails.active_reference} "
                        f"{market_move * 100:+.2f}%) -> flattening"
                    )
                    self._close_pair(qty_1, qty_2, dry_run, reason="circuit-breaker")
                    return

        def _entry_allowed(direction: str = "") -> bool:
            # Leg 2 is always traded against leg 1 (long spread = buy leg 1, SELL leg 2) with
            # |hedge ratio| shares, which only hedges when the hedge ratio is positive. With a
            # negative ratio the "hedge" doubles the bet, and the correct same-side legs would be
            # read as a "mismatch" by _pair_state and force-closed, so such pairs are not opened.
            if pair.hedge_ratio <= 0:
                print(
                    f"  [GUARD] entry blocked: hedge ratio {pair.hedge_ratio:+.3f} <= 0 "
                    f"(the leg-2 order side assumes a positive hedge ratio)"
                )
                return False
            if target_qty_1 < 1 or target_qty_2 < 1:
                print(
                    f"  [SIZE] entry blocked: one {self.symbol1} share (${px_1:,.2f}) hedged with "
                    f"{max(1, round(abs(pair.hedge_ratio)))} {self.symbol2} (${px_2:,.2f} each) "
                    f"exceeds the ${self.max_leg_notional:,.0f} per-leg cap"
                )
                return False
            if self.block_new_entries:
                print("  [RISK] new entries blocked (overnight-risk window)")
                return False
            if self.use_guardrails:
                decision = self.guardrails.evaluate_entry(
                    market_move=market_move,
                    leg_moves=self._leg_daily_moves(frame),
                )
                if not decision.allow_entry:
                    print(f"  [GUARD] entry blocked: {'; '.join(decision.reasons)}")
                    return False
            # Momentum overlay: block trades that fight a strong market trend
            # or where the leg you'd buy is sharply underperforming its pair.
            if self.use_momentum_filter and direction in ("long", "short"):
                allowed, reason = self._momentum_aligned(direction, frame)
                if not allowed:
                    print(f"  [MOMENTUM] entry blocked: {reason}")
                    return False
            # News overlay: don't open a pair into a live material catalyst on
            # either leg (earnings/guidance/M&A/legal) — cointegration may break.
            if self.use_news_overlay and _pair_break_gate is not None:
                allowed, reason = _pair_break_gate(
                    self.symbol1,
                    self.symbol2,
                    self.news_scores,
                    min_intensity=self.news_min_intensity,
                )
                if not allowed:
                    print(f"  [NEWS] entry blocked: {reason}")
                    return False
            if (target_qty_1, target_qty_2) != tuple(sized_qty):
                print(
                    f"  [SIZE] legs capped at ${self.max_leg_notional:,.0f}: {self.symbol1} "
                    f"{sized_qty[0]}->{target_qty_1}, {self.symbol2} {sized_qty[1]}->{target_qty_2}"
                )
            return True

        if signal["signal"] == "close":
            if state != "flat":
                self._close_pair(qty_1, qty_2, dry_run, reason="signal-close")
            return

        if signal["signal"] == "long":
            if state == "short":
                self._close_pair(qty_1, qty_2, dry_run, reason="flip-to-long")
            if state != "long" and _entry_allowed("long"):
                self._open_pair("long", target_qty_1, target_qty_2, dry_run)
            return

        if signal["signal"] == "short":
            if state == "long":
                self._close_pair(qty_1, qty_2, dry_run, reason="flip-to-short")
            if state != "short" and _entry_allowed("short"):
                self._open_pair("short", target_qty_1, target_qty_2, dry_run)
            return

        print("  Hold: no trade action taken")

    def run_forever(self, dry_run: bool = False):
        print(f"Starting Alpaca pairs bot for {self.symbol1}/{self.symbol2}")
        print(
            f"Lookback={self.lookback_bars} entry={self.entry_threshold} exit={self.exit_threshold} coint<={self.coint_pvalue_threshold}"
        )
        print(
            f"Target leg notional=${self.target_leg_notional:.2f} poll={self.poll_seconds}s dry_run={dry_run}"
        )
        order_kind = "LIMIT@mid (close=MKT)" if self.use_limit_orders else "MARKET"
        sizing = (
            f"dynamic (max {self.max_size_multiplier:.1f}x)" if self.dynamic_sizing else "fixed"
        )
        print(f"Order routing: {order_kind} | Sizing: {sizing}")
        if self.use_multi_timeframe:
            print(
                f"Signal layering: MULTI-TIMEFRAME (daily direction + {self.intraday_timeframe} timing)"
            )
        if self.use_regime and self.regime_detector is not None:
            try:
                rs = self.regime_detector.current()
                print(f"Regime: ON ({rs.summary()})")
            except Exception as exc:
                print(f"Regime: ON (warmup pending: {exc})")
        if self.use_guardrails:
            g = self.guardrails.config
            refs = "/".join([g.market_reference] + list(g.secondary_references))
            print(
                f"Guardrails ON: breaker={refs} +/-{g.market_flatten_move * 100:.1f}%, "
                f"stop=-${g.stop_loss_dollars:.0f} (breaker -${g.breaker_stop_dollars:.0f}), "
                f"leg-filter {g.max_leg_daily_move * 100:.0f}%, daily-kill -${g.daily_loss_limit:.0f}, "
                f"trend-exit {g.trend_exit_cycles}cyc@|z|>{g.trend_exit_min_zscore:.1f}"
            )
        else:
            print("Guardrails OFF")
        while True:
            try:
                self.run_once(dry_run=dry_run)
            except Exception as exc:
                print(f"Bot error: {exc}")
            time.sleep(self.poll_seconds)
