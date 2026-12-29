"""Interactive Brokers client for the futures ORB runner (paper accounts only).

Used by scripts/run_orb_live_paper.py. Needs TWS or IB Gateway running on this
machine, logged into an IBKR *paper* account, with the API enabled:
  Configure > API > Settings: "Enable ActiveX and Socket Clients" on,
  "Read-Only API" off, 127.0.0.1 in Trusted IPs.
Paper ports: TWS 7497, IB Gateway 4002 (both are tried when no port is given).

Safety: the live ports (7496, 4001) are refused, and connect() disconnects and
raises unless every account the login can see is a paper account (IBKR paper
account IDs start with "D", e.g. DU1234567).

Install with: pip install ib_insync
"""

from __future__ import annotations

import asyncio
import math
import time as _time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

try:
    from ib_insync import IB, Future, Order, util
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("ib_insync is required for futures trading: pip install ib_insync") from exc

ET = ZoneInfo("America/New_York")
LIVE_PORTS = {7496, 4001}
PAPER_PORTS = (7497, 4002)  # TWS paper, IB Gateway paper
SUPPORTED_ROOTS = {"NQ", "MNQ"}
DEFAULT_MULTIPLIER = {"NQ": 20.0, "MNQ": 2.0}

# Order states in which an order can still fill.
ACTIVE_STATES = {"PendingSubmit", "ApiPending", "PreSubmitted", "Submitted", "PendingCancel"}
DONE_STATES = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}

# Informational TWS messages (data-farm status, "outside RTH flag ignored", ...).
BENIGN_ERROR_CODES = {2103, 2104, 2105, 2106, 2107, 2108, 2109, 2119, 2150, 2158}

# IBKR replies meaning this login gets no real-time quotes for the contract.
NO_REALTIME_CODES = {
    354,  # requested market data is not subscribed
    10089,  # needs an additional subscription for API use
    10090,  # part of the requested market data is not subscribed
    10167,  # not subscribed; displaying delayed market data
    10168,  # not subscribed; delayed market data not enabled
    10186,  # not subscribed; delayed market data not available
    10197,  # no market data during a competing live session
    2186,  # needs an additional subscription; sending delayed data instead
}

_TZ_ALIASES = {
    "CST": "America/Chicago",
    "CDT": "America/Chicago",
    "CENTRAL STANDARD TIME": "America/Chicago",
    "EST": "America/New_York",
    "EDT": "America/New_York",
    "EASTERN STANDARD TIME": "America/New_York",
}


def _is_price(value: Any) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        return False


class NotPaperAccountError(RuntimeError):
    """Raised when the API session is not a paper-trading session."""


@dataclass
class IBKRConfig:
    host: str = "127.0.0.1"
    port: Optional[int] = None  # None: try 7497 (TWS paper), then 4002 (IB Gateway paper)
    client_id: int = 17
    connect_timeout: float = 15.0


@dataclass
class OrderView:
    """The parts of an IB order the runner needs, decoupled from ib_insync types."""

    order_id: int
    ref: str
    action: str
    order_type: str
    qty: float
    status: str
    filled: float = 0.0
    avg_fill_price: float = 0.0
    aux_price: float = 0.0
    lmt_price: float = 0.0
    parent_id: int = 0
    raw: Any = None

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_STATES


@dataclass
class FillView:
    ref: str
    action: str  # BUY / SELL
    qty: float
    price: float
    time: Optional[datetime]
    commission: float = 0.0
    exec_id: str = ""


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without a connection)
# ---------------------------------------------------------------------------


def is_paper_account(account_id: str) -> bool:
    return account_id.strip().upper().startswith("D")


def round_to_tick(price: float, tick: float) -> float:
    """Nearest valid price (half rounds up). IB rejects prices off the tick grid."""
    if tick <= 0:
        raise ValueError(f"tick must be positive, got {tick}")
    return round(math.floor(price / tick + 0.5) * tick, 8)


def _zone(tz_name: str) -> ZoneInfo:
    name = (tz_name or "").strip()
    try:
        return ZoneInfo(name)
    except Exception:
        alias = _TZ_ALIASES.get(name.upper())
        if alias:
            return ZoneInfo(alias)
        raise ValueError(f"unknown time zone from IBKR: {tz_name!r}")


def parse_ib_sessions(hours: str, tz_name: str) -> List[Tuple[datetime, datetime]]:
    """Parse IB tradingHours/liquidHours into (start, end) datetimes.

    Handles the current format '20261214:0830-20261214:1500;20261225:CLOSED'
    and the older one '20261214:0830-1500' (also with ',' between ranges).
    """
    tz = _zone(tz_name)
    sessions: List[Tuple[datetime, datetime]] = []
    for chunk in (hours or "").split(";"):
        chunk = chunk.strip()
        if not chunk or "CLOSED" in chunk.upper():
            continue
        day_part = chunk.split(":", 1)[0]
        for rng in chunk.split(","):
            if "-" not in rng:
                continue
            start_s, end_s = (part.strip() for part in rng.split("-", 1))
            if ":" not in start_s:
                start_s = f"{day_part}:{start_s}"
            if ":" not in end_s:
                end_s = f"{start_s.split(':', 1)[0]}:{end_s}"
            try:
                start = datetime.strptime(start_s, "%Y%m%d:%H%M").replace(tzinfo=tz)
                end = datetime.strptime(end_s, "%Y%m%d:%H%M").replace(tzinfo=tz)
            except ValueError:
                continue
            if end <= start:
                end += timedelta(days=1)
            sessions.append((start, end))
    return sessions


def pick_front_month(details: Sequence[Any], today: date, roll_days: int = 9) -> Any:
    """Nearest expiry with at least `roll_days` calendar days left.

    roll_days=9 switches to the next quarter on the Thursday eight days before
    the third-Friday expiry, which is when equity-index volume rolls.
    """
    candidates = []
    for d in details:
        raw = str(d.contract.lastTradeDateOrContractMonth or "")
        if len(raw) < 8:
            continue
        expiry = datetime.strptime(raw[:8], "%Y%m%d").date()
        if (expiry - today).days >= roll_days:
            candidates.append((expiry, d))
    if not candidates:
        raise RuntimeError("no listed contract expires far enough in the future")
    return min(candidates, key=lambda item: item[0])[1]


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class IBKRFuturesClient:
    """Thin wrapper around ib_insync for paper-trading one futures contract."""

    def __init__(self, config: IBKRConfig, ib: Optional[IB] = None):
        self.config = config
        self.ib = ib or IB()
        self.accounts: List[str] = []
        self.port: Optional[int] = None
        self.recent_errors: List[Tuple[int, str]] = []
        self._error_seq = 0  # counts every non-benign error, so callers can see what is new
        self._fill_cb: Optional[Callable[[FillView], None]] = None
        self._error_cb: Optional[Callable[[int, int, str], None]] = None
        self.ib.execDetailsEvent += self._on_exec_details
        self.ib.errorEvent += self._on_error

    # -- connection ---------------------------------------------------------
    def connect(self) -> List[str]:
        ports = [self.config.port] if self.config.port else list(PAPER_PORTS)
        if any(p in LIVE_PORTS for p in ports):
            raise NotPaperAccountError(
                f"Port {self.config.port} is a live-trading port. Use 7497 (TWS paper) "
                "or 4002 (IB Gateway paper)."
            )
        failures = []
        for port in ports:
            try:
                self.ib.connect(
                    self.config.host,
                    port,
                    clientId=self.config.client_id,
                    timeout=self.config.connect_timeout,
                )
            except (OSError, asyncio.TimeoutError) as exc:
                failures.append(f"{port}: {exc!r}")
                continue
            self.port = port
            break
        else:
            raise ConnectionError("; ".join(failures))
        accounts = list(self.ib.managedAccounts())
        if not accounts or not all(is_paper_account(a) for a in accounts):
            self.ib.disconnect()
            raise NotPaperAccountError(
                f"Refusing to trade: the logged-in accounts {accounts} are not IBKR paper "
                "accounts (paper IDs start with 'D'). Log TWS/Gateway into Paper Trading."
            )
        self.accounts = accounts
        return accounts

    def is_connected(self) -> bool:
        return self.ib.isConnected()

    def reconnect(self) -> bool:
        try:
            if self.ib.isConnected():
                self.ib.disconnect()
            self.connect()
            return True
        except NotPaperAccountError:
            raise
        except Exception:
            return False

    def disconnect(self) -> None:
        if self.ib.isConnected():
            self.ib.disconnect()

    def sleep(self, seconds: float) -> None:
        """Sleep while keeping ib_insync's event loop (fills, status) running."""
        self.ib.sleep(seconds)

    def server_time(self) -> datetime:
        return self.ib.reqCurrentTime()

    # -- contract -----------------------------------------------------------
    def resolve_contract(
        self,
        root_symbol: str,
        contract_month: Optional[str] = None,
        today: Optional[date] = None,
        roll_days: int = 9,
    ) -> Tuple[Future, Any]:
        """Return (qualified contract, ContractDetails) for the front month,
        or for `contract_month` (YYYYMM) when given."""
        if root_symbol not in SUPPORTED_ROOTS:
            raise ValueError(
                f"unsupported symbol {root_symbol}; use one of {sorted(SUPPORTED_ROOTS)}"
            )
        query = Future(symbol=root_symbol, exchange="CME", currency="USD")
        if contract_month:
            query.lastTradeDateOrContractMonth = contract_month
        details = [
            d
            for d in self.ib.reqContractDetails(query)
            if d.contract.symbol == root_symbol
            and (d.contract.tradingClass or root_symbol) == root_symbol
        ]
        if not details:
            raise RuntimeError(
                f"IBKR returned no {root_symbol} futures"
                + (f" for {contract_month}" if contract_month else "")
                + ". Check the symbol/month and that the account has CME futures permissions."
            )
        if contract_month:
            chosen = sorted(details, key=lambda d: d.contract.lastTradeDateOrContractMonth)[0]
        else:
            chosen = pick_front_month(details, today or datetime.now(ET).date(), roll_days)
        return chosen.contract, chosen

    @staticmethod
    def liquid_sessions(details: Any) -> List[Tuple[datetime, datetime]]:
        return parse_ib_sessions(details.liquidHours, details.timeZoneId)

    @staticmethod
    def multiplier(contract: Any) -> float:
        try:
            return float(contract.multiplier)
        except (TypeError, ValueError):
            return DEFAULT_MULTIPLIER.get(contract.symbol, 1.0)

    # -- market data --------------------------------------------------------
    def get_1min_bars(self, contract: Future, duration: str = "43200 S") -> pd.DataFrame:
        """Recent 1-min TRADES bars, all hours, with `start` as the bar's ET start time."""
        bars = self.ib.reqHistoricalData(
            contract,
            endDateTime="",
            durationStr=duration,
            barSizeSetting="1 min",
            whatToShow="TRADES",
            useRTH=False,
            formatDate=2,  # epoch seconds -> tz-aware UTC datetimes
            keepUpToDate=False,
        )
        rows = []
        for b in bars or []:
            start = b.date
            if not isinstance(start, datetime) or start.tzinfo is None:
                raise RuntimeError(f"unexpected bar timestamp from IBKR: {start!r}")
            rows.append(
                {
                    "start": start.astimezone(ET),
                    "open": float(b.open),
                    "high": float(b.high),
                    "low": float(b.low),
                    "close": float(b.close),
                    "volume": float(b.volume),
                }
            )
        return pd.DataFrame(rows, columns=["start", "open", "high", "low", "close", "volume"])

    # -- account / positions --------------------------------------------------
    def net_liquidation(self) -> Optional[Tuple[float, str]]:
        """(value, currency) in the account's base currency, which need not be USD."""
        for v in self.ib.accountValues():
            if v.tag == "NetLiquidation":
                try:
                    return float(v.value), v.currency
                except ValueError:
                    return None
        return None

    def position(self, contract: Future) -> int:
        total = sum(p.position for p in self.ib.positions() if p.contract.conId == contract.conId)
        return int(round(total))

    def refresh_position(self, contract: Future) -> int:
        """Ask IBKR for a fresh position snapshot (blocking) and return it."""
        self.ib.reqPositions()
        return self.position(contract)

    def wait_position(self, contract: Future, expected: int, timeout: float = 10.0) -> int:
        """Poll until IBKR reports `expected`; returns the last value seen.

        IBKR's position report trails its fill reports (over 1 s on paper, 2026-12-14).
        """
        deadline = _time.monotonic() + timeout
        pos = self.refresh_position(contract)
        while pos != expected and _time.monotonic() < deadline:
            self.ib.sleep(0.5)
            pos = self.refresh_position(contract)
        return pos

    def other_positions_same_root(self, contract: Future) -> List[Tuple[str, float]]:
        return [
            (p.contract.localSymbol or p.contract.symbol, p.position)
            for p in self.ib.positions()
            if p.contract.symbol == contract.symbol
            and p.contract.conId != contract.conId
            and p.position != 0
        ]

    # -- orders ---------------------------------------------------------------
    @staticmethod
    def _price(value: Any) -> float:
        # ib_insync marks unset prices with sys.float_info.max
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 0.0
        return 0.0 if abs(value) > 1e300 else value

    @classmethod
    def _view(cls, trade: Any) -> OrderView:
        o, s = trade.order, trade.orderStatus
        return OrderView(
            order_id=o.orderId,
            ref=o.orderRef or "",
            action=o.action,
            order_type=o.orderType,
            qty=float(o.totalQuantity),
            status=s.status,
            filled=float(s.filled or 0.0),
            avg_fill_price=cls._price(s.avgFillPrice),
            aux_price=cls._price(o.auxPrice),
            lmt_price=cls._price(o.lmtPrice),
            parent_id=o.parentId,
            raw=trade,
        )

    def resync_orders(self, timeout: float = 10.0) -> bool:
        """Re-read this client's open orders from TWS; False if that failed.

        ib_insync marks an order Cancelled on our side whenever TWS sends a message about
        it that ib_insync does not know to be a warning, even though IBKR may still be
        working the order. TWS's reply re-sends the status of every open order, which
        corrects that. Call it before acting on "this order is no longer working".
        """
        try:
            util.run(self.ib.reqOpenOrdersAsync(), timeout=timeout)
            return True
        except Exception:
            return False

    def active_orders(self, contract: Future) -> List[OrderView]:
        """Working orders for this contract placed by this API client."""
        views = [self._view(t) for t in self.ib.openTrades() if t.contract.conId == contract.conId]
        return [v for v in views if v.is_active]

    def orders_with_prefix(self, contract: Future, prefix: str) -> List[OrderView]:
        """All of this session's orders (working or finished) whose orderRef starts with prefix."""
        return [
            self._view(t)
            for t in self.ib.trades()
            if t.contract.conId == contract.conId and (t.order.orderRef or "").startswith(prefix)
        ]

    def cancel(self, orders: Sequence[OrderView]) -> None:
        for v in orders:
            status = v.raw.orderStatus.status if v.raw is not None else v.status
            if status in ACTIVE_STATES and status != "PendingCancel":
                self.ib.cancelOrder(v.raw.order)

    def wait_inactive(self, orders: Sequence[OrderView], timeout: float = 10.0) -> bool:
        deadline = _time.monotonic() + timeout
        while _time.monotonic() < deadline:
            if all(v.raw.orderStatus.status in DONE_STATES for v in orders):
                return True
            self.ib.sleep(0.25)
        return all(v.raw.orderStatus.status in DONE_STATES for v in orders)

    def wait_filled(self, order: OrderView, timeout: float = 30.0) -> bool:
        deadline = _time.monotonic() + timeout
        while _time.monotonic() < deadline:
            status = order.raw.orderStatus.status
            if status == "Filled":
                return True
            if status in DONE_STATES:
                return False
            self.ib.sleep(0.25)
        return order.raw.orderStatus.status == "Filled"

    def place_bracket(
        self,
        contract: Future,
        action: str,
        qty: int,
        entry_stop: float,
        stop_loss: float,
        target: float,
        ref: str,
    ) -> List[OrderView]:
        """Stop-entry (DAY) with an attached stop-loss and target.

        The exits only go live once the entry fills, and IBKR cancels one when the
        other fills. They are GTC with outsideRth so a position is never left
        unprotected overnight if this process dies; the runner cancels them when
        it flattens.
        """
        if action not in ("BUY", "SELL"):
            raise ValueError(action)
        exit_action = "SELL" if action == "BUY" else "BUY"
        get_id = self.ib.client.getReqId
        parent = Order(
            action=action,
            totalQuantity=qty,
            orderType="STP",
            auxPrice=entry_stop,
            tif="DAY",
            orderRef=f"{ref}-ENTRY",
            transmit=False,
        )
        parent.orderId = get_id()
        take_profit = Order(
            action=exit_action,
            totalQuantity=qty,
            orderType="LMT",
            lmtPrice=target,
            tif="GTC",
            outsideRth=True,
            orderRef=f"{ref}-TARGET",
            parentId=parent.orderId,
            transmit=False,
        )
        take_profit.orderId = get_id()
        stop = Order(
            action=exit_action,
            totalQuantity=qty,
            orderType="STP",
            auxPrice=stop_loss,
            tif="GTC",
            outsideRth=True,
            orderRef=f"{ref}-STOP",
            parentId=parent.orderId,
            transmit=True,  # transmits the whole bracket
        )
        stop.orderId = get_id()
        return [self._view(self.ib.placeOrder(contract, o)) for o in (parent, take_profit, stop)]

    def place_exit_oca(
        self,
        contract: Future,
        exit_action: str,
        qty: int,
        stop_loss: float,
        target: float,
        ref: str,
    ) -> List[OrderView]:
        """Stand-alone stop + target in one OCA group (used to re-protect a position)."""
        group = f"{ref}-OCA-{int(_time.time())}"
        stop = Order(
            action=exit_action,
            totalQuantity=qty,
            orderType="STP",
            auxPrice=stop_loss,
            tif="GTC",
            outsideRth=True,
            orderRef=f"{ref}-STOP",
            ocaGroup=group,
            ocaType=1,
        )
        take_profit = Order(
            action=exit_action,
            totalQuantity=qty,
            orderType="LMT",
            lmtPrice=target,
            tif="GTC",
            outsideRth=True,
            orderRef=f"{ref}-TARGET",
            ocaGroup=group,
            ocaType=1,
        )
        return [self._view(self.ib.placeOrder(contract, o)) for o in (stop, take_profit)]

    def market_order(self, contract: Future, action: str, qty: int, ref: str) -> OrderView:
        order = Order(action=action, totalQuantity=qty, orderType="MKT", tif="DAY", orderRef=ref)
        return self._view(self.ib.placeOrder(contract, order))

    # -- fills ----------------------------------------------------------------
    @staticmethod
    def _fill_view(fill: Any) -> FillView:
        ex = fill.execution
        commission = 0.0
        report = getattr(fill, "commissionReport", None)
        if report is not None and report.commission and abs(report.commission) < 1e9:
            commission = float(report.commission)
        return FillView(
            ref=ex.orderRef or "",
            action="BUY" if ex.side == "BOT" else "SELL",
            qty=float(ex.shares),
            price=float(ex.price),
            time=fill.time,
            commission=commission,
            exec_id=ex.execId,
        )

    def fills_with_prefix(self, contract: Future, prefix: str) -> List[FillView]:
        return [
            self._fill_view(f)
            for f in self.ib.fills()
            if f.contract.conId == contract.conId
            and (f.execution.orderRef or "").startswith(prefix)
        ]

    # -- callbacks ------------------------------------------------------------
    def on_fill(self, callback: Callable[[FillView], None]) -> None:
        self._fill_cb = callback

    def on_error(self, callback: Callable[[int, int, str], None]) -> None:
        self._error_cb = callback

    def _on_exec_details(self, trade: Any, fill: Any) -> None:
        if self._fill_cb is not None:
            self._fill_cb(self._fill_view(fill))

    def _on_error(self, req_id: int, code: int, message: str, contract: Any = None) -> None:
        if code in BENIGN_ERROR_CODES:
            return
        self.recent_errors = (self.recent_errors + [(code, message)])[-20:]
        self._error_seq += 1
        if self._error_cb is not None:
            self._error_cb(req_id, code, message)

    # -- setup check ------------------------------------------------------------
    def realtime_data_status(
        self, contract: Future, wait_s: float = 6.0
    ) -> Tuple[Optional[bool], str]:
        """Ask briefly for real-time quotes to learn whether this login gets them.

        Returns (True, ...) if quotes arrive, (False, IBKR's reason) if IBKR refuses
        them, or (None, ...) if neither happens within wait_s (e.g. market closed).
        """
        seq0 = self._error_seq
        self.ib.reqMarketDataType(1)  # real-time only: never fall back to delayed quotes
        ticker = self.ib.reqMktData(contract, "", False, False)
        refused: Optional[Tuple[int, str]] = None
        quoted = False
        deadline = _time.monotonic() + wait_s
        while True:
            new = self.recent_errors[-(self._error_seq - seq0) :] if self._error_seq > seq0 else []
            refused = next(((c, m) for c, m in new if c in NO_REALTIME_CODES), None)
            quoted = any(
                _is_price(getattr(ticker, f, None)) for f in ("bid", "ask", "last", "close")
            )
            if refused or quoted or _time.monotonic() >= deadline:
                break
            self.ib.sleep(0.25)
        if quoted and not refused:
            self.ib.sleep(1.0)  # a "sending delayed data instead" warning can trail the first quote
            new = self.recent_errors[-(self._error_seq - seq0) :] if self._error_seq > seq0 else []
            refused = next(((c, m) for c, m in new if c in NO_REALTIME_CODES), None)
        try:
            self.ib.cancelMktData(contract)
        except Exception:
            pass
        if refused:
            return False, f"IBKR {refused[0]}: {refused[1]}"
        if quoted and getattr(ticker, "marketDataType", 1) != 1:
            return (
                False,
                f"IBKR is sending delayed quotes (market data type {ticker.marketDataType})",
            )
        if quoted:
            return True, "real-time quotes are arriving"
        return None, f"no quotes and no refusal within {wait_s:g} s (market closed?)"

    def what_if(
        self, contract: Future, action: str = "BUY", qty: int = 1
    ) -> Optional[Dict[str, Optional[float]]]:
        """Margin/commission preview of a market order. Nothing is placed.

        Returns None if IBKR refuses it (e.g. TWS in Read-Only API mode, or no
        futures trading permission); the reason arrives as an IBKR error message.
        """
        # Explicit TIF, like the real orders: left blank, TWS fills it from the preset and sends
        # notice 10349, which ib_insync treats as an error and ends the request empty.
        order = Order(action=action, totalQuantity=qty, orderType="MKT", tif="DAY")
        state = self.ib.whatIfOrder(contract, order)
        if not state or isinstance(state, list):
            return None

        def num(value: Any) -> Optional[float]:
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None
            return None if abs(value) > 1e300 else value

        return {
            "init_margin": num(state.initMarginChange),
            "maint_margin": num(state.maintMarginChange),
            "commission": num(state.commission),
        }
