#!/usr/bin/env python3
"""
Monday full-day trading session.

Trades the top cointegrated pairs during US market hours (9:30 AM - 4:00 PM ET)
with RL signal generation and guardrails. Logs all activity to a JSONL file that
the live dashboard reads for real-time charting.

Usage:
  python3 scripts/monday_session.py [--dry-run] [--use-rl] [--pairs JPM/BAC,GS/MS,...]
  
  Dashboard (separate terminal):
    python3 dashboard/live_trading.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient, AlpacaPairsPaperBot
from src.live.guardrails import TradingGuardrails, GuardrailConfig
from src.live.regime import RegimeDetector

# ── Constants ──────────────────────────────────────────────────────────────────
ET = timezone(timedelta(hours=-4))  # Eastern Time (EDT in June)
MARKET_OPEN = (9, 30)
MARKET_CLOSE = (16, 0)

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "live_sessions")
ACTIVE_SESSION_FILE = os.path.join(LOG_DIR, "active_session.json")


@dataclass
class OvernightRiskConfig:
    """End-of-day flatten rules: avoid carrying risk overnight on bad days.

    In the final stretch of the session we decide whether to flatten the book
    rather than hold positions overnight. Triggers: a losing day past a P&L
    floor, or a volatility-regime spike (the free-data stand-in for "VIX spiked
    intraday"). An optional hard-flatten always goes flat into the close.
    """
    enabled: bool = True
    check_after: str = "15:45"            # ET HH:MM — start evaluating end-of-day flatten
    pnl_flatten_threshold: float = -100.0  # flatten if session P&L < this
    vol_spike_flatten: bool = True         # flatten if volatility regime spiked intraday
    vol_spike_stress_jump: float = 0.25    # flatten if regime stress rose >= this vs. open
    flatten_on_high_regime: bool = True    # flatten if regime escalated to "high"
    hard_flatten: bool = False             # always flatten near the close, regardless
    hard_flatten_after: str = "15:58"


@dataclass
class RiskDecision:
    flatten: bool = False
    block_entries: bool = False
    reason: str = ""


def _hhmm_to_minutes(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)

DEFAULT_PAIRS = [
    ("JPM", "BAC"),
    ("GS", "MS"),
    ("NVDA", "AMD"),
    ("AMZN", "MSFT"),
    ("XLE", "XOP"),
    ("JNJ", "PFE"),
    ("TLT", "IEF"),
    ("KO", "PEP"),
    ("WMT", "TGT"),
    ("XOM", "CVX"),
]


def load_env():
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


def now_et() -> datetime:
    return datetime.now(ET)


def market_is_open() -> bool:
    t = now_et()
    if t.weekday() >= 5:  # Sat/Sun
        return False
    current = (t.hour, t.minute)
    return MARKET_OPEN <= current < MARKET_CLOSE


def seconds_until_open() -> float:
    t = now_et()
    open_today = t.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0, microsecond=0)
    if t < open_today:
        return (open_today - t).total_seconds()
    # Next day
    open_tomorrow = open_today + timedelta(days=1)
    return (open_tomorrow - t).total_seconds()


class SessionLogger:
    """Append-only JSONL logger for one trading session."""

    def __init__(self, session_date: str):
        os.makedirs(LOG_DIR, exist_ok=True)
        self.path = os.path.join(LOG_DIR, f"session_{session_date}.jsonl")
        self._fh = open(self.path, "a", buffering=1)  # line-buffered
        # Write active session pointer for the dashboard
        with open(ACTIVE_SESSION_FILE, "w") as f:
            json.dump({"session_file": self.path, "date": session_date}, f)

    def log(self, event_type: str, **kwargs):
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "ts_et": now_et().strftime("%H:%M:%S"),
            "event": event_type,
            **kwargs,
        }
        self._fh.write(json.dumps(record) + "\n")

    def close(self):
        self._fh.close()


class MultiPairSession:
    """Manages N independent pair bots for a full trading day."""

    def __init__(
        self,
        client: AlpacaRestClient,
        pairs: list,
        use_rl: bool = False,
        signal_mode: str = None,
        dry_run: bool = False,
        poll_seconds: int = 60,
        guardrail_config: GuardrailConfig = None,
        use_regime: bool = True,
        use_multi_timeframe: bool = False,
        overnight_risk: OvernightRiskConfig = None,
        zscore_override_threshold: float = 2.0,
    ):
        self.client = client
        self.dry_run = dry_run
        self.poll_seconds = poll_seconds
        # signal_mode is the source of truth; use_rl kept for backward compat.
        if signal_mode is None:
            signal_mode = "rl" if use_rl else "zscore"
        self.signal_mode = signal_mode
        self.use_rl = signal_mode in ("rl", "hybrid")
        self.use_multi_timeframe = use_multi_timeframe
        self.zscore_override_threshold = zscore_override_threshold
        self.guardrail_config = guardrail_config or GuardrailConfig()
        self.logger = SessionLogger(now_et().strftime("%Y-%m-%d"))

        # Shared guardrails instance so the daily kill switch is book-wide
        self.guardrails = TradingGuardrails(self.guardrail_config, client=client)

        # One shared volatility-regime detector for the whole book: a single
        # SPY/VXX fetch per cache window drives every pair's entry threshold.
        self.use_regime = use_regime
        self.regime_detector = RegimeDetector(client) if use_regime else None

        # Overnight (end-of-day) risk management.
        self.overnight_risk = overnight_risk or OvernightRiskConfig()
        self._overnight_flattened = False
        self._baseline_stress = None

        self.bots = []
        for pair in pairs:
            bot = AlpacaPairsPaperBot(
                client=client,
                pair=pair,
                lookback_bars=252,
                entry_threshold=1.5,
                exit_threshold=0.5,
                coint_pvalue_threshold=0.20,
                target_leg_notional=250.0,
                poll_seconds=poll_seconds,
                signal_mode=signal_mode,
                use_guardrails=True,
                guardrail_config=self.guardrail_config,
                use_regime=use_regime,
                regime_detector=self.regime_detector,
                use_multi_timeframe=use_multi_timeframe,
                zscore_override_threshold=zscore_override_threshold,
            )
            # Share the same guardrails instance (daily kill switch is book-wide)
            bot.guardrails = self.guardrails
            self.bots.append((pair, bot))

        # Track session P&L
        self._start_equity = None
        self._trade_count = 0
        self._market_open_check = market_is_open  # overridable for testing

    def _snapshot_account(self) -> dict:
        acc = self.client.get_account()
        return {
            "equity": float(acc.get("equity", 0) or 0),
            "cash": float(acc.get("cash", 0) or 0),
            "buying_power": float(acc.get("buying_power", 0) or 0),
        }

    def _snapshot_positions(self) -> list:
        positions = self.client.get_positions()
        out = []
        for p in positions:
            out.append({
                "symbol": p.get("symbol"),
                "qty": float(p.get("qty", 0) or 0),
                "side": p.get("side"),
                "unrealized_pl": float(p.get("unrealized_pl", 0) or 0),
                "market_value": float(p.get("market_value", 0) or 0),
                "current_price": float(p.get("current_price", 0) or 0),
            })
        return out

    def run_session(self):
        """Main loop: wait for market open, trade until close."""
        print("=" * 72)
        print("  MONDAY FULL-DAY TRADING SESSION")
        print("=" * 72)
        print(f"  Pairs: {', '.join(f'{a}/{b}' for a,b in [p for p,_ in self.bots])}")
        print(f"  Mode: {'DRY RUN' if self.dry_run else 'LIVE PAPER'}")
        sig_desc = {
            "zscore": "Z-score (entry=1.5)",
            "rl": "RL model (PPO)",
            "hybrid": "Cointegration + Z-score + RL (hybrid)",
        }.get(self.signal_mode, self.signal_mode)
        print(f"  Signal: {sig_desc}")
        gc = self.guardrail_config
        breaker_refs = "/".join([gc.market_reference] + list(gc.secondary_references))
        print(f"  Guardrails: breaker={breaker_refs} "
              f"+/-{gc.market_flatten_move*100:.1f}%, "
              f"stop=${gc.stop_loss_dollars:.0f}, "
              f"kill=${gc.daily_loss_limit:.0f}, "
              f"trend-exit={gc.trend_exit_cycles}cyc@|z|>{gc.trend_exit_min_zscore:.1f}")
        if self.use_multi_timeframe:
            print(f"  Signal layering: MULTI-TIMEFRAME (daily direction + intraday timing)")
        orc = self.overnight_risk
        if orc and orc.enabled:
            bits = [f"P&L<${orc.pnl_flatten_threshold:.0f}"]
            if orc.vol_spike_flatten:
                bits.append("vol-spike")
            if orc.hard_flatten:
                bits.append(f"hard@{orc.hard_flatten_after}")
            print(f"  Overnight risk: flatten after {orc.check_after} ET if [{', '.join(bits)}]")
        print(f"  Poll interval: {self.poll_seconds}s")
        print(f"  Log: {self.logger.path}")
        print("=" * 72)

        self.logger.log("session_start",
                        pairs=[f"{a}/{b}" for a, b in [p for p, _ in self.bots]],
                        dry_run=self.dry_run, use_rl=self.use_rl,
                        signal_mode=self.signal_mode)

        # Wait for market open
        if not self._market_open_check():
            wait = seconds_until_open()
            if wait > 0:
                open_time = now_et() + timedelta(seconds=wait)
                print(f"\n  Market closed. Waiting until {open_time.strftime('%H:%M ET')} ({wait/60:.0f} min)...")
                self.logger.log("waiting_for_open", seconds=wait)
                time.sleep(wait)

        # Cancel any stale open orders from prior sessions before trading starts.
        # Alpaca 'day' orders can survive overnight on paper accounts; left-over
        # orders block the close logic and cause 403 "insufficient qty" errors.
        try:
            open_orders = self.client.get_open_orders()
            if open_orders:
                print(f"\n  Cancelling {len(open_orders)} stale open order(s) from prior session...")
                for order in open_orders:
                    try:
                        self.client.cancel_order(order["id"])
                        print(f"    Cancelled order {order['id']} ({order.get('symbol')} {order.get('side')} {order.get('qty')})")
                    except Exception as exc:
                        print(f"    Warning: could not cancel order {order.get('id')}: {exc}")
                self.logger.log("orders_cancelled", count=len(open_orders))
                time.sleep(1)  # let cancellations settle before snapshot
        except Exception as exc:
            print(f"\n  Warning: order cancellation check failed: {exc}")

        # Record starting equity
        acc = self._snapshot_account()
        self._start_equity = acc["equity"]
        self.logger.log("market_open", **acc)
        print(f"\n  Market OPEN. Starting equity: ${self._start_equity:,.2f}")

        # Baseline volatility for the intraday vol-spike comparison.
        if self.regime_detector is not None:
            try:
                self._baseline_stress = self.regime_detector.current().stress
            except Exception:
                self._baseline_stress = None

        # Main polling loop
        cycle = 0
        try:
            while self._market_open_check():
                cycle += 1
                self._poll_cycle(cycle)
                time.sleep(self.poll_seconds)
        except KeyboardInterrupt:
            print("\n  [Ctrl+C] Stopping session early...")

        # End of day
        self._end_session()

    def _poll_cycle(self, cycle: int):
        t = now_et().strftime("%H:%M:%S")
        acc = self._snapshot_account()
        session_pnl = acc["equity"] - self._start_equity
        positions = self._snapshot_positions()

        # Update guardrails daily P&L
        if self.guardrails.update_daily_pnl(session_pnl):
            print(f"  [{t}] KILL SWITCH TRIGGERED: {self.guardrails.halt_reason}")
            self.logger.log("kill_switch", reason=self.guardrails.halt_reason, pnl=session_pnl)
            self._flatten_all_positions(reason="kill-switch")
            return

        # Log snapshot
        self.logger.log("snapshot",
                        cycle=cycle,
                        equity=acc["equity"],
                        cash=acc["cash"],
                        session_pnl=session_pnl,
                        positions=[p["symbol"] for p in positions if p["qty"] != 0],
                        total_unrealized=sum(p["unrealized_pl"] for p in positions))

        if cycle % 5 == 1:  # Print summary every 5 cycles
            pos_str = ", ".join(f"{p['symbol']}={p['qty']:+.0f}" for p in positions if p["qty"] != 0) or "flat"
            print(f"  [{t}] cycle={cycle} equity=${acc['equity']:,.2f} "
                  f"session_pnl=${session_pnl:+.2f} pos=[{pos_str}]")

        # --- Overnight risk management: flatten vs. hold-into-close decision ---
        if self.overnight_risk and self.overnight_risk.enabled:
            decision = self._overnight_risk_check(session_pnl)
            if decision.block_entries:
                for _, bot in self.bots:
                    bot.block_new_entries = True
            if decision.flatten and not self._overnight_flattened:
                print(f"  [{t}] OVERNIGHT RISK: {decision.reason} -> flattening book before close")
                self.logger.log("overnight_flatten", reason=decision.reason, pnl=session_pnl)
                self._flatten_all_positions(reason="overnight-risk")
                self._overnight_flattened = True

        # Run each pair bot
        for pair, bot in self.bots:
            if self.guardrails.halted:
                break
            try:
                # Capture stdout to log signals
                import io
                from contextlib import redirect_stdout
                buf = io.StringIO()
                with redirect_stdout(buf):
                    bot.run_once(dry_run=self.dry_run)
                output = buf.getvalue().strip()
                if output:
                    # Parse out key info for logging
                    for line in output.split("\n"):
                        if "signal=" in line or "[GUARD]" in line or "Opening" in line or "Closing" in line:
                            self.logger.log("bot_action",
                                            pair=f"{pair[0]}/{pair[1]}",
                                            message=line.strip())
                            if "Opening" in line:
                                self._trade_count += 1
            except Exception as exc:
                self.logger.log("bot_error", pair=f"{pair[0]}/{pair[1]}", error=str(exc))

    def _flatten_all_positions(self, reason: str):
        """Close every open pair across the book (used by kill switch + overnight risk)."""
        for pair, bot in self.bots:
            try:
                state, q1, q2 = bot._pair_state()
                if q1 or q2:
                    bot._close_pair(q1, q2, self.dry_run, reason=reason)
            except Exception as exc:
                self.logger.log("flatten_error", pair=f"{pair[0]}/{pair[1]}", error=str(exc))

    def _overnight_risk_check(self, session_pnl: float) -> RiskDecision:
        """Decide whether to flatten the book before the close instead of holding overnight."""
        cfg = self.overnight_risk
        now = now_et()
        cur = now.hour * 60 + now.minute

        # Optional hard flatten into the close (off by default).
        if cfg.hard_flatten and cur >= _hhmm_to_minutes(cfg.hard_flatten_after):
            return RiskDecision(flatten=True, block_entries=True,
                                reason=f"hard flatten into close (>= {cfg.hard_flatten_after} ET)")

        # Only evaluate conditional flatten inside the end-of-day window.
        if cur < _hhmm_to_minutes(cfg.check_after):
            return RiskDecision()

        reasons = []
        if session_pnl < cfg.pnl_flatten_threshold:
            reasons.append(f"session P&L ${session_pnl:+.2f} < ${cfg.pnl_flatten_threshold:.0f}")

        if cfg.vol_spike_flatten and self.regime_detector is not None:
            try:
                state = self.regime_detector.current()
                if cfg.flatten_on_high_regime and state.regime == "high":
                    reasons.append(f"regime=high (stress {state.stress:.2f})")
                if (self._baseline_stress is not None
                        and state.stress - self._baseline_stress >= cfg.vol_spike_stress_jump):
                    reasons.append(
                        f"vol spike +{state.stress - self._baseline_stress:.2f} stress vs open"
                    )
            except Exception:
                pass

        if reasons:
            return RiskDecision(flatten=True, block_entries=True, reason="; ".join(reasons))
        return RiskDecision()

    def _end_session(self):
        acc = self._snapshot_account()
        session_pnl = acc["equity"] - self._start_equity
        positions = self._snapshot_positions()
        self.logger.log("session_end",
                        equity=acc["equity"],
                        session_pnl=session_pnl,
                        trades=self._trade_count,
                        positions=[p for p in positions if p["qty"] != 0])

        print("\n" + "=" * 72)
        print("  SESSION COMPLETE")
        print("=" * 72)
        print(f"  Final equity:   ${acc['equity']:,.2f}")
        print(f"  Session P&L:    ${session_pnl:+.2f}")
        print(f"  Trades placed:  {self._trade_count}")
        open_pos = [p for p in positions if p["qty"] != 0]
        if open_pos:
            print(f"  Open positions: {len(open_pos)}")
            for p in open_pos:
                print(f"    {p['symbol']}: {p['qty']:+.0f} shares, "
                      f"P&L ${p['unrealized_pl']:+.2f}")
        else:
            print("  Open positions: none")
        if self.guardrails.halted:
            print(f"  Kill switch:    TRIGGERED ({self.guardrails.halt_reason})")
        print("=" * 72)
        self.logger.close()


def parse_pairs(s: str) -> list:
    pairs = []
    for token in s.split(","):
        token = token.strip().upper()
        if "/" in token:
            a, b = token.split("/", 1)
            pairs.append((a.strip(), b.strip()))
    return pairs


def load_selected_pairs():
    """Return rotated pairs from config/selected_pairs.json, or None if absent."""
    path = os.path.join(os.path.dirname(__file__), "..", "config", "selected_pairs.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        pairs = [(p["symbol1"].upper(), p["symbol2"].upper()) for p in data.get("pairs", [])]
        return pairs or None
    except Exception:
        return None


def main():
    load_env()

    parser = argparse.ArgumentParser(description="Full-day pairs trading session")
    parser.add_argument("--pairs", type=str, default=None,
                        help="Comma-separated pairs: JPM/BAC,GS/MS,...")
    parser.add_argument("--dry-run", action="store_true",
                        help="Simulate trades without submitting orders")
    parser.add_argument("--use-rl", action="store_true",
                        help="Use RL model instead of z-score rules (shortcut for --signal-mode rl)")
    parser.add_argument("--signal-mode", choices=["zscore", "rl", "hybrid"], default=None,
                        help="Signal source: zscore | rl | hybrid (cointegration+z-score+RL)")
    parser.add_argument("--poll-seconds", type=int, default=60,
                        help="Poll interval in seconds (default 60)")
    parser.add_argument("--no-wait", action="store_true",
                        help="Start immediately without waiting for market open (for testing)")
    parser.add_argument("--breaker-move", type=float, default=0.025,
                        help="Circuit breaker threshold (e.g. 0.025 = 2.5%%)")
    parser.add_argument("--stop-loss", type=float, default=75.0,
                        help="Per-position stop-loss in dollars")
    parser.add_argument("--daily-loss-limit", type=float, default=200.0,
                        help="Daily kill switch threshold")
    parser.add_argument("--no-regime", action="store_true",
                        help="Disable volatility-regime adaptive entry thresholds")
    parser.add_argument("--multi-timeframe", action="store_true",
                        help="Layer daily-direction + intraday-timing RL models (requires "
                             "pretrain_rl.py --multi-timeframe)")
    parser.add_argument("--zscore-override", type=float, default=2.0,
                        help="|z| threshold to override RL and enter on z-score direction alone "
                             "(default 2.0; set 0 to disable)")
    parser.add_argument("--no-overnight-risk", action="store_true",
                        help="Disable end-of-day flatten-before-close risk rules")
    parser.add_argument("--overnight-flatten-pnl", type=float, default=-100.0,
                        help="Flatten before close if session P&L below this (default -100)")
    parser.add_argument("--overnight-check-after", type=str, default="15:45",
                        help="ET HH:MM to start end-of-day flatten checks (default 15:45)")
    parser.add_argument("--hard-flatten", action="store_true",
                        help="Always flatten into the close regardless of P&L/vol")
    parser.add_argument("--hard-flatten-after", type=str, default="15:58",
                        help="ET HH:MM for hard flatten when --hard-flatten set (default 15:58)")
    args = parser.parse_args()

    if args.pairs:
        pairs = parse_pairs(args.pairs)
        pair_source = "--pairs"
    else:
        rotated = load_selected_pairs()
        if rotated:
            pairs, pair_source = rotated, "config/selected_pairs.json"
        else:
            pairs, pair_source = DEFAULT_PAIRS, "DEFAULT_PAIRS"
    print(f"Pair source: {pair_source} ({len(pairs)} pairs)")

    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed="iex",
    )
    client = AlpacaRestClient(cfg)

    # Verify connection
    acc = client.get_account()
    if "paper" not in cfg.base_url.lower():
        raise SystemExit("REFUSING to run on non-paper account! Set ALPACA_BASE_URL to paper.")

    guardrail_config = GuardrailConfig(
        market_halt_move=max(0.0, args.breaker_move - 0.005),
        market_flatten_move=args.breaker_move,
        stop_loss_dollars=args.stop_loss,
        daily_loss_limit=args.daily_loss_limit,
    )

    overnight_risk = OvernightRiskConfig(
        enabled=not args.no_overnight_risk,
        check_after=args.overnight_check_after,
        pnl_flatten_threshold=args.overnight_flatten_pnl,
        hard_flatten=args.hard_flatten,
        hard_flatten_after=args.hard_flatten_after,
    )

    session = MultiPairSession(
        client=client,
        pairs=pairs,
        use_rl=args.use_rl,
        signal_mode=args.signal_mode,
        dry_run=args.dry_run,
        poll_seconds=args.poll_seconds,
        guardrail_config=guardrail_config,
        use_regime=not args.no_regime,
        use_multi_timeframe=args.multi_timeframe,
        overnight_risk=overnight_risk,
        zscore_override_threshold=args.zscore_override,
    )

    if args.no_wait:
        # Override market check for testing — run 10 cycles then stop
        _count = [0]

        def _test_open():
            _count[0] += 1
            return _count[0] <= 10

        session._market_open_check = _test_open

    session.run_session()


if __name__ == "__main__":
    main()
