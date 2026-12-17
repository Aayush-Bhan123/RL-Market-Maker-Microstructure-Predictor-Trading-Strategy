"""Alpaca paper trading client and stat-arb pairs bot."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Tuple
from urllib import error, parse, request

import pandas as pd

from src.analysis.pairs_trading import PairsTradingStrategy, Pair, SPREAD_CONVENTION
from src.live.guardrails import TradingGuardrails, GuardrailConfig
from src.live.regime import RegimeDetector

try:  # news overlay is optional; bot stays fully functional without it
    from src.signals.news_sentiment import pair_break_gate as _pair_break_gate
except Exception:  # pragma: no cover - defensive import
    _pair_break_gate = None


@dataclass
class AlpacaConfig:
    base_url: str
    data_base_url: str
    api_key: str
    api_secret: str
    feed: str = "iex"


class AlpacaRestClient:
    """Thin REST wrapper around Alpaca Trading + Market Data APIs."""

    def __init__(self, config: AlpacaConfig, timeout: int = 15):
        self.config = config
        self.timeout = timeout

    def _request(self, method: str, url: str, params: Optional[Dict] = None, json_payload: Optional[Dict] = None):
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

        req = request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8").strip()
                if not body:
                    return {}
                return json.loads(body)
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Alpaca {method} {url} failed: {exc.code} {body}") from None

    def get_account(self) -> Dict:
        return self._request("GET", f"{self.config.base_url}/v2/account")

    def get_positions(self) -> List[Dict]:
        payload = self._request("GET", f"{self.config.base_url}/v2/positions")
        return payload if isinstance(payload, list) else payload.get("positions", [])

    def get_position(self, symbol: str) -> Optional[Dict]:
        try:
            return self._request("GET", f"{self.config.base_url}/v2/positions/{symbol}")
        except Exception:
            return None

    def get_open_orders(self) -> List[Dict]:
        payload = self._request("GET", f"{self.config.base_url}/v2/orders", params={"status": "open", "limit": 100})
        return payload if isinstance(payload, list) else payload.get("orders", [])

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

    def fetch_recent_bars(self, symbol: str, limit: int = 252, timeframe: str = "1Day") -> pd.DataFrame:
        url = f"{self.config.data_base_url}/v2/stocks/{symbol}/bars"
        from datetime import datetime, timedelta, timezone
        end = datetime.now(timezone.utc)
        # Go far enough back to ensure we get at least `limit` trading days
        if "Day" in timeframe:
            start = end - timedelta(days=int(limit * 2.0))
        else:
            # Timeframe-aware lookback: coarser bars need MORE calendar days to
            # reach `limit` bars (a 1-min day has ~390 bars, a 15-min day ~26).
            bars_per_day = {"1Min": 390, "5Min": 78, "15Min": 26, "30Min": 13, "1Hour": 7}.get(timeframe, 390)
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
            raise RuntimeError(f"No bars returned for {symbol}. Raw response keys: {list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__}")
        all_records = all_records[-limit:]

        df = pd.DataFrame(all_records)
        if "timestamp" not in df.columns:
            if "t" in df.columns:
                df = df.rename(columns={"t": "timestamp"})
            elif "time" in df.columns:
                df = df.rename(columns={"time": "timestamp"})

        rename_map = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "vw": "vwap"}
        df = df.rename(columns=rename_map)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        else:
            raise RuntimeError(f"Could not find timestamp field in bars for {symbol}")

        if "close" not in df.columns:
            raise RuntimeError(f"Could not find close field in bars for {symbol}")

        df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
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
                name for name in os.listdir(log_dir)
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
                        if (row.get("event") == "bot_action"
                                and row.get("pair") == pair_name
                                and f"state={state}" in message):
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

    def _load_price_frame(self) -> pd.DataFrame:
        bars_1 = self.client.fetch_recent_bars(self.symbol1, limit=self.lookback_bars)
        bars_2 = self.client.fetch_recent_bars(self.symbol2, limit=self.lookback_bars)

        df1 = bars_1[["timestamp", "close"]].rename(columns={"close": self.symbol1}).set_index("timestamp")
        df2 = bars_2[["timestamp", "close"]].rename(columns={"close": self.symbol2}).set_index("timestamp")
        frame = pd.concat([df1, df2], axis=1).dropna().sort_index()
        return frame

    def _build_pair(self, frame: pd.DataFrame) -> Optional[Pair]:
        pairs = self.strategy.find_cointegrated_pairs(frame[[self.symbol1, self.symbol2]], pvalue_threshold=self.coint_pvalue_threshold)
        for pair in pairs:
            if {pair.symbol1, pair.symbol2} == {self.symbol1, self.symbol2}:
                return pair
        return None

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

    def _target_quantities(self, latest_price_1: float, latest_price_2: float, pair: Pair) -> Tuple[int, int]:
        qty_1 = max(1, int(self.target_leg_notional / max(latest_price_1, 1e-9)))
        qty_2 = max(1, int(round(abs(pair.hedge_ratio) * qty_1)))
        return qty_1, qty_2

    def _confidence_multiplier(self, zscore: float) -> float:
        """Scale entry size by spread stretch. |z| >= 2.5 -> max, < 1.5 -> half."""
        if not self.dynamic_sizing:
            return 1.0
        az = abs(float(zscore))
        if az >= 2.5:
            mult = self.max_size_multiplier            # high-conviction
        elif az >= 2.0:
            mult = 1.0 + 0.5 * (self.max_size_multiplier - 1.0)
        elif az >= 1.5:
            mult = 1.0                                 # baseline
        else:
            mult = 0.5                                 # marginal — defensive
        return min(mult, self.max_size_multiplier)

    def _sized_quantities(self, latest_price_1: float, latest_price_2: float, pair: Pair, zscore: float) -> Tuple[int, int]:
        """Compute target quantities with dynamic sizing applied."""
        base_q1, base_q2 = self._target_quantities(latest_price_1, latest_price_2, pair)
        mult = self._confidence_multiplier(zscore)
        if mult == 1.0:
            return base_q1, base_q2
        return max(1, int(round(base_q1 * mult))), max(1, int(round(base_q2 * mult)))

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

    def _submit_pair_leg(self, symbol: str, side: str, qty: int, tag: str) -> Dict:
        """Submit one leg as a limit (if quote available) else market."""
        cid = f"{tag}-{symbol}-{int(time.time())}"
        lp = self._limit_price(symbol, side)
        if lp is not None:
            return self.client.submit_order(
                symbol, side, qty,
                order_type="limit", limit_price=lp,
                time_in_force="day", client_order_id=cid,
            )
        return self.client.submit_order(symbol, side, qty, client_order_id=cid)

    def _close_pair(self, qty_1: float, qty_2: float, dry_run: bool, reason: str):
        if qty_1 == 0 and qty_2 == 0:
            return
        print(f"  Closing pair ({reason}): {self.symbol1}={qty_1:+.0f}, {self.symbol2}={qty_2:+.0f}")
        if dry_run:
            return

        # CLOSES stay as MARKET orders: stop-losses, kill-switch, breaker exits
        # must always execute. Limit-order entries only.
        if qty_1 > 0:
            self.client.submit_order(self.symbol1, "sell", int(abs(qty_1)), client_order_id=f"close-{self.symbol1}-{int(time.time())}")
        elif qty_1 < 0:
            self.client.submit_order(self.symbol1, "buy", int(abs(qty_1)), client_order_id=f"close-{self.symbol1}-{int(time.time())}")

        if qty_2 > 0:
            self.client.submit_order(self.symbol2, "sell", int(abs(qty_2)), client_order_id=f"close-{self.symbol2}-{int(time.time())}")
        elif qty_2 < 0:
            self.client.submit_order(self.symbol2, "buy", int(abs(qty_2)), client_order_id=f"close-{self.symbol2}-{int(time.time())}")
        self._clear_position_state()

    def _open_pair(self, side: str, qty_1: int, qty_2: int, dry_run: bool):
        order_kind = "LIMIT@mid" if self.use_limit_orders else "MARKET"
        print(f"  Opening {side} pair [{order_kind}]: {self.symbol1}={qty_1}, {self.symbol2}={qty_2}")
        if dry_run:
            return

        if side == "long":
            first = self._submit_pair_leg(self.symbol1, "buy", qty_1, "long")
            print(f"    {self.symbol1} order: {first.get('id', first)}")
            time.sleep(0.75)
            second = self._submit_pair_leg(self.symbol2, "sell", qty_2, "short")
            print(f"    {self.symbol2} order: {second.get('id', second)}")
        else:
            first = self._submit_pair_leg(self.symbol1, "sell", qty_1, "short")
            print(f"    {self.symbol1} order: {first.get('id', first)}")
            time.sleep(0.75)
            second = self._submit_pair_leg(self.symbol2, "buy", qty_2, "long")
            print(f"    {self.symbol2} order: {second.get('id', second)}")
        self._record_position_opened(side)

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
                bars_per_day = {"1Min": 390, "5Min": 78, "15Min": 26, "30Min": 13, "1Hour": 7}.get(tf, 78)
                limit = max(200, bars_per_day * 5)
                f1 = self.client.fetch_recent_bars(self.symbol1, limit=limit, timeframe=tf)
                f2 = self.client.fetch_recent_bars(self.symbol2, limit=limit, timeframe=tf)
                df1 = f1[["timestamp", "close"]].rename(columns={"close": self.symbol1}).set_index("timestamp")
                df2 = f2[["timestamp", "close"]].rename(columns={"close": self.symbol2}).set_index("timestamp")
                intra = pd.concat([df1, df2], axis=1).dropna().sort_index()
                if len(intra) >= 80:
                    p1_rl = intra[self.symbol1].values
                    p2_rl = intra[self.symbol2].values
                    spr_mean_rl = (meta.get("intraday_spread_mean") if meta else None) or pair.spread_mean
                    spr_std_rl = (meta.get("intraday_spread_std") if meta else None) or pair.spread_std
                    return get_rl_signal(
                        model, p1_rl, p2_rl,
                        pair.hedge_ratio, float(spr_mean_rl), float(spr_std_rl),
                    )
                print(f"  [RL] Intraday fetch returned {len(intra)} bars (<80), using daily input")
            except Exception as exc:
                print(f"  [RL] Intraday fetch failed ({exc}), using daily input")
        return get_rl_signal(
            model, prices1, prices2,
            pair.hedge_ratio, pair.spread_mean, pair.spread_std,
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
        intra_timing = self._run_rl_model(self._rl_model_intraday, self._rl_meta_intraday, frame, pair)

        if daily_dir == "hold":
            final = "close"          # no directional conviction -> stand aside / exit
        elif intra_timing == daily_dir:
            final = daily_dir        # direction confirmed by intraday timing -> act
        elif intra_timing == "hold":
            final = "hold"           # right direction, not the moment yet
        else:
            final = "close"          # intraday points against the daily bias -> exit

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
            train_rl_signal_model, load_rl_model, save_rl_model,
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
                    "symbol1": self.symbol1, "symbol2": self.symbol2,
                    "hedge_ratio": pair.hedge_ratio,
                    "spread_mean": pair.spread_mean, "spread_std": pair.spread_std,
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
        # A 2+ sigma dislocation in a cointegrated pair has strong mean-reversion
        # probability and should not be ignored because the RL is indecisive.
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
            bars = self.client.fetch_recent_bars("SPY", limit=self.momentum_lookback_days + 5, timeframe="1Day")
        except Exception:
            return None
        if bars is None or "close" not in bars or len(bars) < self.momentum_lookback_days + 1:
            return None
        closes = bars["close"].astype(float).values
        ret = float((closes[-1] - closes[-1 - self.momentum_lookback_days]) / closes[-1 - self.momentum_lookback_days])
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
                return False, f"SPY {spy_ret*100:+.1f}% downtrend blocks long-spread entry"
            if signal_direction == "short" and spy_ret > thresh:
                return False, f"SPY {spy_ret*100:+.1f}% uptrend blocks short-spread entry"

        # Leg-momentum sanity check: the leg you're BUYING should not be
        # massively underperforming the leg you're SHORTING by recent momentum.
        m1, m2 = self._leg_momentum(frame)
        spread_mom = m1 - m2  # leg1 minus leg2 momentum
        # Long spread = long leg1, short leg2 -> want leg1 not crashing vs leg2.
        # Block if spread_mom is very negative (leg1 sharply underperforming).
        if signal_direction == "long" and spread_mom < -0.05:  # -5% momentum gap
            return False, f"leg-momentum: {self.symbol1} {m1*100:+.1f}% vs {self.symbol2} {m2*100:+.1f}% (gap {spread_mom*100:.1f}%)"
        if signal_direction == "short" and spread_mom > 0.05:
            return False, f"leg-momentum: {self.symbol1} {m1*100:+.1f}% vs {self.symbol2} {m2*100:+.1f}% (gap {spread_mom*100:+.1f}%)"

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
                    print(f"  [GUARD] KILL SWITCH: {self.guardrails.halt_reason}. Flattening + halting for the day.")
                    state, qty_1, qty_2 = self._pair_state()
                    if qty_1 or qty_2:
                        self._close_pair(qty_1, qty_2, dry_run, reason="kill-switch")
                    return
            except Exception as exc:
                print(f"  [GUARD] daily P&L check skipped: {exc}")

        frame = self._load_price_frame()
        pair = self._build_pair(frame)
        state, qty_1, qty_2 = self._pair_state()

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
            print(f"[{self.symbol1}/{self.symbol2}] pair does not currently clear cointegration gate ({self.coint_pvalue_threshold})")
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
            if regime_state is not None else ""
        )
        print(
            f"[{latest.name}] {self.symbol1}/{self.symbol2} z={signal['zscore']:+.2f} "
            f"signal={signal['signal']} state={state} px1={latest[self.symbol1]:.2f} px2={latest[self.symbol2]:.2f}"
            f"{mode_tag}{rl_raw}{size_tag}{regime_tag}"
        )

        target_qty_1, target_qty_2 = self._sized_quantities(
            float(latest[self.symbol1]), float(latest[self.symbol2]), pair, signal["zscore"]
        )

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
                stop_reason = self.guardrails.position_stop_hit(upl, notional=notional, breaker_active=breaker_active)
                if stop_reason:
                    print(f"  [GUARD] {stop_reason} -> closing position")
                    self._close_pair(qty_1, qty_2, dry_run, reason="stop-loss")
                    return
                # News overlay: a fresh material catalyst on either leg means the
                # spread may not revert — exit rather than ride a structural break.
                if (self.use_news_overlay and self.news_exit_on_catalyst
                        and _pair_break_gate is not None):
                    ok, news_reason = _pair_break_gate(
                        self.symbol1, self.symbol2, self.news_scores,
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
                    print(f"  [GUARD] circuit breaker active ({self.guardrails.active_reference} "
                          f"{market_move*100:+.2f}%) -> flattening")
                    self._close_pair(qty_1, qty_2, dry_run, reason="circuit-breaker")
                    return

        def _entry_allowed(direction: str = "") -> bool:
            # Leg 2 is always traded against leg 1 (long spread = buy leg 1, SELL leg 2) with
            # |hedge ratio| shares, which only hedges when the hedge ratio is positive. With a
            # negative ratio the "hedge" doubles the bet, and the correct same-side legs would be
            # read as a "mismatch" by _pair_state and force-closed, so such pairs are not opened.
            if pair.hedge_ratio <= 0:
                print(f"  [GUARD] entry blocked: hedge ratio {pair.hedge_ratio:+.3f} <= 0 "
                      f"(the leg-2 order side assumes a positive hedge ratio)")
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
                    self.symbol1, self.symbol2, self.news_scores,
                    min_intensity=self.news_min_intensity,
                )
                if not allowed:
                    print(f"  [NEWS] entry blocked: {reason}")
                    return False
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
        print(f"Lookback={self.lookback_bars} entry={self.entry_threshold} exit={self.exit_threshold} coint<={self.coint_pvalue_threshold}")
        print(f"Target leg notional=${self.target_leg_notional:.2f} poll={self.poll_seconds}s dry_run={dry_run}")
        order_kind = "LIMIT@mid (close=MKT)" if self.use_limit_orders else "MARKET"
        sizing = f"dynamic (max {self.max_size_multiplier:.1f}x)" if self.dynamic_sizing else "fixed"
        print(f"Order routing: {order_kind} | Sizing: {sizing}")
        if self.use_multi_timeframe:
            print(f"Signal layering: MULTI-TIMEFRAME (daily direction + {self.intraday_timeframe} timing)")
        if self.use_regime and self.regime_detector is not None:
            try:
                rs = self.regime_detector.current()
                print(f"Regime: ON ({rs.summary()})")
            except Exception as exc:
                print(f"Regime: ON (warmup pending: {exc})")
        if self.use_guardrails:
            g = self.guardrails.config
            refs = "/".join([g.market_reference] + list(g.secondary_references))
            print(f"Guardrails ON: breaker={refs} +/-{g.market_flatten_move*100:.1f}%, "
                  f"stop=-${g.stop_loss_dollars:.0f} (breaker -${g.breaker_stop_dollars:.0f}), "
                  f"leg-filter {g.max_leg_daily_move*100:.0f}%, daily-kill -${g.daily_loss_limit:.0f}, "
                  f"trend-exit {g.trend_exit_cycles}cyc@|z|>{g.trend_exit_min_zscore:.1f}")
        else:
            print("Guardrails OFF")
        while True:
            try:
                self.run_once(dry_run=dry_run)
            except Exception as exc:
                print(f"Bot error: {exc}")
            time.sleep(self.poll_seconds)
