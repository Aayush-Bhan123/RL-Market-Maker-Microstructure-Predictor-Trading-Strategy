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
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.live import halt_flag
from src.live.alpaca_paper import AlpacaConfig, AlpacaPairsPaperBot, AlpacaRestClient
from src.live.guardrails import GuardrailConfig, TradingGuardrails
from src.live.market_hours import TradingDay
from src.live.market_hours import trading_day as _trading_day
from src.live.regime import RegimeDetector

try:  # optional news overlay
    from src.signals.news_sentiment import load_latest_scores as _load_news_scores
except Exception:  # pragma: no cover
    _load_news_scores = None

# ── Constants ──────────────────────────────────────────────────────────────────
ET = ZoneInfo(
    "America/New_York"
)  # Eastern Time with daylight saving (a fixed UTC-4 ran an hour early from Nov 2)

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "live_sessions")
ACTIVE_SESSION_FILE = os.path.join(LOG_DIR, "active_session.json")


@dataclass
class OvernightRiskConfig:
    """End-of-day flatten rules: avoid carrying risk overnight on bad days.

    In the final stretch of the session we decide whether to flatten the book
    rather than hold positions overnight. Triggers: a losing day past a P&L
    floor, or a volatility-regime spike (the free-data stand-in for "VIX spiked
    intraday"). An optional hard-flatten always goes flat into the close.

    The HH:MM times assume a 16:00 close. On an early close they move with it
    (13:00 on Dec 24 turns 15:45 into 12:45); see TradingDay.shifted.
    """

    enabled: bool = True
    check_after: str = "15:45"  # ET HH:MM — start evaluating end-of-day flatten
    pnl_flatten_threshold: float = -100.0  # flatten if session P&L < this
    vol_spike_flatten: bool = True  # flatten if volatility regime spiked intraday
    vol_spike_stress_jump: float = 0.25  # flatten if regime stress rose >= this vs. open
    flatten_on_high_regime: bool = True  # flatten if regime escalated to "high"
    hard_flatten: bool = False  # always flatten near the close, regardless
    hard_flatten_after: str = "15:58"
    weekend_flatten: bool = True  # ALWAYS flatten before a weekend or market holiday
    weekend_flatten_after: str = "15:55"  # ET HH:MM — flatten time on the last day before a break
    # Jul 7 fix: pairs (JPM/BAC etc.) are ~market-neutral and can hold overnight,
    # but the sleeves (scalp, gap-fade, sector-rotation, factor-model, order-flow)
    # leave UNHEDGED single-name exposure. On Jul 7 that book gapped -$684 at the
    # open. This flattens ONLY non-pair positions into every close (Fridays too:
    # the weekend flatten only closes pairs), while preserving the pairs-overnight hold.
    weeknight_sleeve_flatten: bool = True
    weeknight_sleeve_flatten_after: str = "15:50"


@dataclass
class RiskDecision:
    flatten: bool = False
    block_entries: bool = False
    reason: str = ""


def _hhmm_to_minutes(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def _with_retries(fn, what: str, attempts: int = 5, wait_seconds: float = 30.0):
    """Call fn(), retrying after a failure (network errors); re-raises the last failure."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts:
                raise
            print(
                f"  {what} failed ({type(exc).__name__}: {exc}); "
                f"retry {attempt}/{attempts - 1} in {wait_seconds:.0f}s"
            )
            time.sleep(wait_seconds)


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
        use_momentum_filter: bool = False,
        momentum_lookback_days: int = 5,
        momentum_spy_block_threshold: float = 0.02,
        use_news_overlay: bool = False,
        news_artifact_path: str = None,
        news_exit_on_catalyst: bool = True,
        news_min_intensity: float = 0.5,
        trading_day: TradingDay = None,
    ):
        self.client = client
        # Today's open and close. main() reads them from Alpaca's calendar (holidays,
        # early closes); without one, 09:30-16:00.
        self.day = trading_day or TradingDay.regular(now_et().date())
        self.dry_run = dry_run
        self.poll_seconds = poll_seconds
        # signal_mode is the source of truth; use_rl kept for backward compat.
        if signal_mode is None:
            signal_mode = "rl" if use_rl else "zscore"
        self.signal_mode = signal_mode
        self.use_rl = signal_mode in ("rl", "hybrid")
        self.use_multi_timeframe = use_multi_timeframe
        self.zscore_override_threshold = zscore_override_threshold
        self.use_momentum_filter = use_momentum_filter
        self.momentum_lookback_days = momentum_lookback_days
        self.momentum_spy_block_threshold = momentum_spy_block_threshold
        self.guardrail_config = guardrail_config or GuardrailConfig()
        self.logger = SessionLogger(now_et().strftime("%Y-%m-%d"))

        # News overlay (structural-break guard). Scores are loaded once here
        # from the daily artifact and shared (by reference) across every bot;
        # _poll_cycle refreshes them in place if the file is regenerated.
        self.use_news_overlay = use_news_overlay
        self.news_exit_on_catalyst = news_exit_on_catalyst
        self.news_min_intensity = news_min_intensity
        self.news_artifact_path = news_artifact_path or os.path.join(
            os.path.dirname(__file__), "..", "reports", "news_signal_latest.csv"
        )
        self.news_scores: dict = {}
        self._news_mtime: float = 0.0
        if self.use_news_overlay:
            self._reload_news_scores(initial=True)

        # Shared guardrails instance so the daily kill switch is book-wide
        self.guardrails = TradingGuardrails(self.guardrail_config, client=client)

        # One shared volatility-regime detector for the whole book: a single
        # SPY/VXX fetch per cache window drives every pair's entry threshold.
        self.use_regime = use_regime
        self.regime_detector = RegimeDetector(client) if use_regime else None

        # Overnight (end-of-day) risk management.
        self.overnight_risk = overnight_risk or OvernightRiskConfig()
        self._overnight_flattened = False
        self._sleeve_flattened = False  # weeknight sleeve flatten (once/day)
        self._prior_close_equity = None  # for overnight P&L attribution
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
                use_momentum_filter=use_momentum_filter,
                momentum_lookback_days=momentum_lookback_days,
                momentum_spy_block_threshold=momentum_spy_block_threshold,
                use_news_overlay=self.use_news_overlay,
                news_scores=self.news_scores,
                news_exit_on_catalyst=self.news_exit_on_catalyst,
                news_min_intensity=self.news_min_intensity,
            )
            # Share the same guardrails instance (daily kill switch is book-wide)
            bot.guardrails = self.guardrails
            self.bots.append((pair, bot))

        # Track session P&L
        self._start_equity = None
        self._trade_count = 0
        self._market_open_check = lambda: self.day.is_open(now_et())  # overridable for testing

    def _snapshot_account(self) -> dict:
        acc = self.client.get_account()
        return {
            "equity": float(acc.get("equity", 0) or 0),
            "cash": float(acc.get("cash", 0) or 0),
            "buying_power": float(acc.get("buying_power", 0) or 0),
        }

    def _load_prior_close_equity(self):
        """Scan LOG_DIR for the most recent prior session_end and return its equity.

        Used for overnight P&L attribution (open equity vs. prior close). Returns
        None if no prior log exists. Reads at most the last 10 log files so a
        multi-year log directory never becomes a startup drag.
        """
        try:
            files = sorted(
                (
                    f
                    for f in os.listdir(LOG_DIR)
                    if f.startswith("session_") and f.endswith(".jsonl")
                ),
                reverse=True,
            )
        except OSError:
            return None
        today = datetime.now(ET).strftime("%Y-%m-%d")
        for name in files[:10]:
            if today in name:
                continue  # skip today's own file
            path = os.path.join(LOG_DIR, name)
            try:
                with open(path) as fh:
                    for line in fh:
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if row.get("event") == "session_end" and row.get("equity") is not None:
                            try:
                                return float(row["equity"])
                            except (TypeError, ValueError):
                                continue
            except OSError:
                continue
        return None

    def _snapshot_positions(self) -> list:
        positions = self.client.get_positions()
        out = []
        for p in positions:
            out.append(
                {
                    "symbol": p.get("symbol"),
                    "qty": float(p.get("qty", 0) or 0),
                    "side": p.get("side"),
                    "unrealized_pl": float(p.get("unrealized_pl", 0) or 0),
                    "market_value": float(p.get("market_value", 0) or 0),
                    "current_price": float(p.get("current_price", 0) or 0),
                }
            )
        return out

    def _reload_news_scores(self, initial: bool = False):
        """Load/refresh the news artifact in place so all bots see updates.

        Bots hold a reference to ``self.news_scores``; mutating it in place
        (clear+update) propagates a freshly regenerated artifact to the whole
        book without rebuilding the bots.
        """
        if not self.use_news_overlay or _load_news_scores is None:
            return
        path = self.news_artifact_path
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            if initial:
                print(f"  [NEWS] overlay ON but artifact missing: {path}")
                print(
                    "  [NEWS] run scripts/news_signal.py to populate it (gate is inert until then)"
                )
            return
        if mtime <= self._news_mtime:
            return
        new_scores = _load_news_scores(path)
        self.news_scores.clear()
        self.news_scores.update(new_scores)
        self._news_mtime = mtime
        n_material = sum(1 for v in self.news_scores.values() if v.get("has_material_event"))
        when = "loaded" if initial else "refreshed"
        print(
            f"  [NEWS] {when} {len(self.news_scores)} symbols "
            f"({n_material} with material catalysts) from {os.path.basename(path)}"
        )

    def run_session(self):
        """Main loop: wait for market open, trade until close."""
        print("=" * 72)
        print("  MONDAY FULL-DAY TRADING SESSION")
        print("=" * 72)
        print(f"  Pairs: {', '.join(f'{a}/{b}' for a, b in [p for p, _ in self.bots])}")
        print(f"  Mode: {'DRY RUN' if self.dry_run else 'LIVE PAPER'}")
        sig_desc = {
            "zscore": "Z-score (entry=1.5)",
            "rl": "RL model (PPO)",
            "hybrid": "Cointegration + Z-score + RL (hybrid)",
        }.get(self.signal_mode, self.signal_mode)
        print(f"  Signal: {sig_desc}")
        gc = self.guardrail_config
        breaker_refs = "/".join([gc.market_reference] + list(gc.secondary_references))
        print(
            f"  Guardrails: breaker={breaker_refs} "
            f"+/-{gc.market_flatten_move * 100:.1f}%, "
            f"stop=${gc.stop_loss_dollars:.0f}, "
            f"max-hold={gc.max_holding_days}d, "
            f"kill=${gc.daily_loss_limit:.0f}, "
            f"trend-exit={gc.trend_exit_cycles}cyc@|z|>{gc.trend_exit_min_zscore:.1f}"
        )
        if self.use_multi_timeframe:
            print("  Signal layering: MULTI-TIMEFRAME (daily direction + intraday timing)")
        if self.use_news_overlay:
            n_material = sum(1 for v in self.news_scores.values() if v.get("has_material_event"))
            exit_mode = "entry+exit" if self.news_exit_on_catalyst else "entry-only"
            print(
                f"  News overlay: ON ({exit_mode}) | {len(self.news_scores)} scored, "
                f"{n_material} material catalysts | min_intensity={self.news_min_intensity:.2f}"
            )
        print(f"  Trading day: {self.day.describe()}")
        orc = self.overnight_risk
        if orc and orc.enabled:
            at = self.day.shifted
            bits = [f"P&L<${orc.pnl_flatten_threshold:.0f}"]
            if orc.vol_spike_flatten:
                bits.append("vol-spike")
            if orc.hard_flatten:
                bits.append(f"hard@{at(orc.hard_flatten_after)}")
            if orc.weekend_flatten:
                bits.append(
                    f"break@{at(orc.weekend_flatten_after)}"
                    f"({'today' if self.day.before_break else 'before weekends/holidays'})"
                )
            if orc.weeknight_sleeve_flatten:
                bits.append(f"sleeve-flatten@{at(orc.weeknight_sleeve_flatten_after)}(daily)")
            print(
                f"  Overnight risk: flatten after {at(orc.check_after)} ET if [{', '.join(bits)}]"
            )
            if self.day.early_close:
                print(
                    f"  Early close at {self.day.close:%H:%M} ET: end-of-day times moved "
                    f"{-self.day.close_shift_minutes // 60}h{-self.day.close_shift_minutes % 60:02d} earlier"
                )
        print(f"  Poll interval: {self.poll_seconds}s")
        print(f"  Log: {self.logger.path}")
        print("=" * 72)

        self.logger.log(
            "session_start",
            pairs=[f"{a}/{b}" for a, b in [p for p, _ in self.bots]],
            dry_run=self.dry_run,
            use_rl=self.use_rl,
            signal_mode=self.signal_mode,
            market_open=self.day.open.strftime("%H:%M"),
            market_close=self.day.close.strftime("%H:%M"),
            next_session=self.day.next_session.isoformat(),
            hours_source=self.day.source,
        )

        # Wait for market open (today's; after the close the loop below simply doesn't run)
        if not self._market_open_check():
            wait = (self.day.open - now_et()).total_seconds()
            if wait > 0:
                print(
                    f"\n  Market closed. Waiting until {self.day.open:%H:%M} ET ({wait / 60:.0f} min)..."
                )
                self.logger.log("waiting_for_open", seconds=wait)
                time.sleep(wait)

        # Cancel any stale open orders from prior sessions before trading starts.
        # Alpaca 'day' orders can survive overnight on paper accounts; left-over
        # orders block the close logic and cause 403 "insufficient qty" errors.
        try:
            open_orders = self.client.get_open_orders()
            if open_orders:
                print(
                    f"\n  Cancelling {len(open_orders)} stale open order(s) from prior session..."
                )
                for order in open_orders:
                    try:
                        self.client.cancel_order(order["id"])
                        print(
                            f"    Cancelled order {order['id']} ({order.get('symbol')} {order.get('side')} {order.get('qty')})"
                        )
                    except Exception as exc:
                        print(f"    Warning: could not cancel order {order.get('id')}: {exc}")
                self.logger.log("orders_cancelled", count=len(open_orders))
                time.sleep(1)  # let cancellations settle before snapshot
        except Exception as exc:
            print(f"\n  Warning: order cancellation check failed: {exc}")

        # Record starting equity. If the account can't be read now, the first cycle that can
        # read it records the open instead of the whole session dying here.
        try:
            self._mark_open(
                _with_retries(
                    self._snapshot_account, "Opening account snapshot", attempts=3, wait_seconds=20
                )
            )
        except Exception as exc:
            print(
                f"\n  Opening account snapshot failed ({type(exc).__name__}: {exc}); "
                f"the first successful cycle will record it"
            )
            self.logger.log("snapshot_error", stage="open", error=f"{type(exc).__name__}: {exc}")

        # Clear any book-wide halt left over from a prior day so today starts clean.
        # (The flag is also day-scoped, but clearing on open keeps the file tidy.)
        try:
            halt_flag.clear_halt()
        except Exception:
            pass

        # Baseline volatility for the intraday vol-spike comparison.
        if self.regime_detector is not None:
            try:
                self._baseline_stress = self.regime_detector.current().stress
            except Exception:
                self._baseline_stress = None

        # Main polling loop
        cycle = 0
        failures = 0
        try:
            while self._market_open_check():
                cycle += 1
                try:
                    self._poll_cycle(cycle)
                    failures = 0
                except Exception as exc:
                    # One failed request (a DNS blip on Dec 1 and Dec 14) used to end the session
                    # and leave the book unmanaged until the next morning. Log it and retry.
                    failures += 1
                    err = f"{type(exc).__name__}: {exc}"
                    print(
                        f"  [{now_et().strftime('%H:%M:%S')}] cycle {cycle} failed ({err}); "
                        f"retrying in {self.poll_seconds}s ({failures} in a row)"
                    )
                    self.logger.log("cycle_error", cycle=cycle, consecutive=failures, error=err)
                time.sleep(self.poll_seconds)
        except KeyboardInterrupt:
            print("\n  [Ctrl+C] Stopping session early...")

        # End of day
        self._end_session()

    def _mark_open(self, acc: dict):
        """Record the session's starting equity and the overnight P&L attribution."""
        self._start_equity = acc["equity"]
        self.logger.log("market_open", **acc)
        print(f"\n  Market OPEN. Starting equity: ${self._start_equity:,.2f}")

        # Overnight P&L attribution: yesterday's session_end equity vs. today's
        # market_open equity is the gap risk we ATE overnight. Reporting this
        # explicitly avoids the Jul 7 blind spot where session P&L showed -$0.04
        # while the account actually lost $684 before the bot ever traded.
        prior_close = self._load_prior_close_equity()
        if prior_close is not None:
            overnight_pnl = self._start_equity - prior_close
            self._prior_close_equity = prior_close
            self.logger.log(
                "overnight_pnl",
                prior_close=prior_close,
                open_equity=self._start_equity,
                overnight_pnl=overnight_pnl,
            )
            sign = (
                "GAP DOWN" if overnight_pnl < -50 else ("GAP UP" if overnight_pnl > 50 else "flat")
            )
            print(
                f"  Overnight:      ${prior_close:,.2f} -> ${self._start_equity:,.2f} "
                f"= ${overnight_pnl:+.2f} ({sign})"
            )

    def _poll_cycle(self, cycle: int):
        t = now_et().strftime("%H:%M:%S")
        acc = self._snapshot_account()
        if self._start_equity is None:
            self._mark_open(acc)
        session_pnl = acc["equity"] - self._start_equity
        positions = self._snapshot_positions()

        # Pick up a freshly regenerated news artifact (cheap mtime check).
        if self.use_news_overlay:
            self._reload_news_scores()

        # Update guardrails daily P&L
        if self.guardrails.update_daily_pnl(session_pnl):
            print(f"  [{t}] KILL SWITCH TRIGGERED: {self.guardrails.halt_reason}")
            self.logger.log("kill_switch", reason=self.guardrails.halt_reason, pnl=session_pnl)
            # Latch a book-wide halt so the independent sleeves (scalp, gap-fade,
            # order-flow) also stop opening new positions for the rest of the day.
            try:
                halt_flag.set_halt(self.guardrails.halt_reason, source="monday_session")
            except Exception as exc:
                print(f"  [{t}] warning: could not raise book-wide halt flag: {exc}")
            self._flatten_all_positions(reason="kill-switch")
            return

        # Log snapshot
        self.logger.log(
            "snapshot",
            cycle=cycle,
            equity=acc["equity"],
            cash=acc["cash"],
            session_pnl=session_pnl,
            positions=[p["symbol"] for p in positions if p["qty"] != 0],
            total_unrealized=sum(p["unrealized_pl"] for p in positions),
        )

        if cycle % 5 == 1:  # Print summary every 5 cycles
            pos_str = (
                ", ".join(f"{p['symbol']}={p['qty']:+.0f}" for p in positions if p["qty"] != 0)
                or "flat"
            )
            print(
                f"  [{t}] cycle={cycle} equity=${acc['equity']:,.2f} "
                f"session_pnl=${session_pnl:+.2f} pos=[{pos_str}]"
            )

        # --- Overnight risk management: flatten vs. hold-into-close decision ---
        if self.overnight_risk and self.overnight_risk.enabled:
            decision = self._overnight_risk_check(session_pnl)
            if decision.block_entries:
                for _, bot in self.bots:
                    bot.block_new_entries = True
            if decision.flatten and not self._overnight_flattened:
                print(f"  [{t}] OVERNIGHT RISK: {decision.reason} -> flattening book before close")
                self.logger.log("overnight_flatten", reason=decision.reason, pnl=session_pnl)
                # Latch only when every pair was checked; otherwise retry next cycle.
                if self._flatten_all_positions(reason="overnight-risk") == 0:
                    self._overnight_flattened = True

        # --- Sleeve flatten: kill unhedged single-name overnight risk ---
        # Runs before every close. It used to skip Fridays on the belief that the
        # weekend flatten closes everything, but that only closes pairs: gap-fade
        # names were held over the Nov 20 (6 names) and Dec 4 (3) weekends.
        # Pairs are preserved. This is the Jul 7 structural fix.
        orc = self.overnight_risk
        if (
            orc
            and orc.enabled
            and orc.weeknight_sleeve_flatten
            and not self._sleeve_flattened
            and self._minutes_now() >= self._cutoff(orc.weeknight_sleeve_flatten_after)
        ):
            closed = self._flatten_non_pair_positions(reason="weeknight-sleeve-flatten")
            if closed:
                print(
                    f"  [{t}] SLEEVE FLATTEN: closed {closed} non-pair position(s) "
                    f"(>= {self.day.shifted(orc.weeknight_sleeve_flatten_after)} ET, "
                    f"pair legs preserved)"
                )
            if closed is not None:  # None: positions could not be listed; retry next cycle
                self._sleeve_flattened = True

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
                        if (
                            "signal=" in line
                            or "[GUARD]" in line
                            or "[NEWS]" in line
                            or "[GATE]" in line
                            or "[ENTRY]" in line
                            or "[ORDERS]" in line
                            or "[SIZE]" in line
                            or "Opening" in line
                            or "Closing" in line
                        ):
                            self.logger.log(
                                "bot_action", pair=f"{pair[0]}/{pair[1]}", message=line.strip()
                            )
                            if "Opening" in line:
                                self._trade_count += 1
            except Exception as exc:
                self.logger.log("bot_error", pair=f"{pair[0]}/{pair[1]}", error=str(exc))

    def _flatten_all_positions(self, reason: str) -> int:
        """Close every open pair across the book (used by kill switch + overnight risk).

        Returns how many pairs could not be checked or closed (0 = done)."""
        failed = 0
        for pair, bot in self.bots:
            try:
                state, q1, q2 = bot._pair_state()
                if q1 or q2:
                    bot._close_pair(q1, q2, self.dry_run, reason=reason)
            except Exception as exc:
                failed += 1
                self.logger.log("flatten_error", pair=f"{pair[0]}/{pair[1]}", error=str(exc))
        return failed

    def _pair_leg_symbols(self) -> set:
        """Symbols currently owned by the pairs framework (must be preserved)."""
        syms = set()
        for pair, _ in self.bots:
            syms.add(pair[0].upper())
            syms.add(pair[1].upper())
        return syms

    def _flatten_non_pair_positions(self, reason: str):
        """Close every Alpaca position NOT owned by a monday_session pair.

        Sleeves (scalp, gap-fade, sector-rotation, factor-model, order-flow)
        open positions independently and don't know about the pair overnight
        design. Left alone, they carry naked single-name risk into the next
        session — the Jul 7 -$684 gap-open trigger. This is the counterpart
        to _flatten_all_positions but PRESERVES pair legs.

        Returns the number of positions closed, or None if they could not be listed.
        """
        pair_syms = self._pair_leg_symbols()
        closed = 0
        try:
            positions = self.client.get_positions()
        except Exception as exc:
            self.logger.log("sleeve_flatten_error", stage="list", error=str(exc))
            return None
        for pos in positions:
            sym = str(pos.get("symbol", "")).upper()
            qty = float(pos.get("qty", 0) or 0)
            if not sym or qty == 0 or sym in pair_syms:
                continue
            side_close = "sell" if qty > 0 else "buy"
            try:
                if not self.dry_run:
                    self.client.submit_order(sym, side_close, int(abs(qty)))
                closed += 1
                self.logger.log("sleeve_flatten", symbol=sym, qty=qty, reason=reason)
            except Exception as exc:
                self.logger.log(
                    "sleeve_flatten_error", stage="close", symbol=sym, qty=qty, error=str(exc)
                )
        return closed

    def _minutes_now(self) -> int:
        now = now_et()
        return now.hour * 60 + now.minute

    def _cutoff(self, hhmm: str) -> int:
        """A 16:00-based HH:MM cutoff in minutes, moved earlier on an early-close day."""
        return _hhmm_to_minutes(self.day.shifted(hhmm))

    def _overnight_risk_check(self, session_pnl: float) -> RiskDecision:
        """Decide whether to flatten the book before the close instead of holding overnight."""
        cfg = self.overnight_risk
        cur = self._minutes_now()

        # Optional hard flatten into the close (off by default).
        if cfg.hard_flatten and cur >= self._cutoff(cfg.hard_flatten_after):
            return RiskDecision(
                flatten=True,
                block_entries=True,
                reason=f"hard flatten into close "
                f"(>= {self.day.shifted(cfg.hard_flatten_after)} ET)",
            )

        # Weekend flatten: go flat before the weekend regardless of P&L. Most large
        # overnight gaps happen across the weekend (the Jun 23 gap-down that breached
        # the kill switch at the open), so we never carry the book over a Saturday/Sunday
        # even when the day was green. The same goes for market holidays: Thu Dec 24
        # is followed by four days without a session.
        if (
            cfg.weekend_flatten
            and self.day.before_break
            and cur >= self._cutoff(cfg.weekend_flatten_after)
        ):
            when = self.day.shifted(cfg.weekend_flatten_after)
            nxt = self.day.next_session
            what = (
                "weekend flatten into Friday close"
                if self.day.day.weekday() == 4 and self.day.days_to_next_session == 3
                else f"flatten before market break (closed until {nxt:%a %b %d})"
            )
            return RiskDecision(flatten=True, block_entries=True, reason=f"{what} (>= {when} ET)")

        # Only evaluate conditional flatten inside the end-of-day window.
        if cur < self._cutoff(cfg.check_after):
            return RiskDecision()

        reasons = []
        if session_pnl < cfg.pnl_flatten_threshold:
            reasons.append(f"session P&L ${session_pnl:+.2f} < ${cfg.pnl_flatten_threshold:.0f}")

        if cfg.vol_spike_flatten and self.regime_detector is not None:
            try:
                state = self.regime_detector.current()
                if cfg.flatten_on_high_regime and state.regime == "high":
                    reasons.append(f"regime=high (stress {state.stress:.2f})")
                if (
                    self._baseline_stress is not None
                    and state.stress - self._baseline_stress >= cfg.vol_spike_stress_jump
                ):
                    reasons.append(
                        f"vol spike +{state.stress - self._baseline_stress:.2f} stress vs open"
                    )
            except Exception:
                pass

        if reasons:
            return RiskDecision(flatten=True, block_entries=True, reason="; ".join(reasons))
        return RiskDecision()

    def _end_session(self):
        try:
            acc = _with_retries(
                self._snapshot_account, "Closing account snapshot", attempts=3, wait_seconds=20
            )
            positions = _with_retries(
                self._snapshot_positions, "Closing positions snapshot", attempts=3, wait_seconds=20
            )
        except Exception as exc:
            # Still close the log with a session_end (without equity; the next morning's
            # overnight attribution then looks further back) so the day isn't read as a crash.
            err = f"{type(exc).__name__}: {exc}"
            self.logger.log("session_end", trades=self._trade_count, error=err)
            print(f"\n  SESSION COMPLETE (closing snapshot failed: {err})")
            self.logger.close()
            return
        if self._start_equity is None:  # no cycle could ever read the account
            self._start_equity = acc["equity"]
        session_pnl = acc["equity"] - self._start_equity
        overnight_pnl = (
            self._start_equity - self._prior_close_equity
            if self._prior_close_equity is not None
            else None
        )
        self.logger.log(
            "session_end",
            equity=acc["equity"],
            session_pnl=session_pnl,
            overnight_pnl=overnight_pnl,
            prior_close_equity=self._prior_close_equity,
            trades=self._trade_count,
            positions=[p for p in positions if p["qty"] != 0],
        )

        print("\n" + "=" * 72)
        print("  SESSION COMPLETE")
        print("=" * 72)
        print(f"  Final equity:   ${acc['equity']:,.2f}")
        print(f"  Session P&L:    ${session_pnl:+.2f}")
        if self._prior_close_equity is not None:
            overnight_pnl = self._start_equity - self._prior_close_equity
            total_day_pnl = acc["equity"] - self._prior_close_equity
            print(
                f"  Overnight P&L:  ${overnight_pnl:+.2f}  "
                f"(prior close ${self._prior_close_equity:,.2f} -> open ${self._start_equity:,.2f})"
            )
            print(f"  Total day P&L:  ${total_day_pnl:+.2f}  (overnight + session)")
        print(f"  Trades placed:  {self._trade_count}")
        open_pos = [p for p in positions if p["qty"] != 0]
        if open_pos:
            print(f"  Open positions: {len(open_pos)}")
            for p in open_pos:
                print(f"    {p['symbol']}: {p['qty']:+.0f} shares, P&L ${p['unrealized_pl']:+.2f}")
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
    parser.add_argument(
        "--pairs", type=str, default=None, help="Comma-separated pairs: JPM/BAC,GS/MS,..."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Simulate trades without submitting orders"
    )
    parser.add_argument(
        "--use-rl",
        action="store_true",
        help="Use RL model instead of z-score rules (shortcut for --signal-mode rl)",
    )
    parser.add_argument(
        "--signal-mode",
        choices=["zscore", "rl", "hybrid"],
        default=None,
        help="Signal source: zscore | rl | hybrid (cointegration+z-score+RL)",
    )
    parser.add_argument(
        "--poll-seconds", type=int, default=60, help="Poll interval in seconds (default 60)"
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Start immediately without waiting for market open, even on a holiday (for testing)",
    )
    parser.add_argument(
        "--breaker-move",
        type=float,
        default=0.025,
        help="Circuit breaker threshold (e.g. 0.025 = 2.5%%)",
    )
    parser.add_argument(
        "--stop-loss", type=float, default=75.0, help="Per-position stop-loss in dollars"
    )
    parser.add_argument(
        "--max-holding-days",
        type=int,
        default=7,
        help="Close pair positions after this many calendar days (0 disables)",
    )
    parser.add_argument(
        "--daily-loss-limit", type=float, default=200.0, help="Daily kill switch threshold"
    )
    parser.add_argument(
        "--profit-lock-arm",
        type=float,
        default=0.0,
        help="Arm the trailing profit-lock once unrealized P&L exceeds this many "
        "dollars (default 0 = disabled). E.g. 50 = start tracking the peak "
        "once a position is up $50.",
    )
    parser.add_argument(
        "--profit-lock-giveback",
        type=float,
        default=0.40,
        help="Exit when unrealized P&L gives back this fraction of its peak "
        "(default 0.40 = exit after losing 40%% of peak gain)",
    )
    parser.add_argument(
        "--profit-lock-min-lock",
        type=float,
        default=0.0,
        help="Don't trigger the profit-lock unless this much profit is still locked "
        "(default 0 = always honor the giveback rule)",
    )
    parser.add_argument(
        "--no-regime",
        action="store_true",
        help="Disable volatility-regime adaptive entry thresholds",
    )
    parser.add_argument(
        "--multi-timeframe",
        action="store_true",
        help="Layer daily-direction + intraday-timing RL models (requires "
        "pretrain_rl.py --multi-timeframe)",
    )
    parser.add_argument(
        "--zscore-override",
        type=float,
        default=2.0,
        help="|z| threshold to override RL and enter on z-score direction alone "
        "(default 2.0; set 0 to disable)",
    )
    parser.add_argument(
        "--momentum-filter",
        action="store_true",
        help="Block pair entries that fight a strong market trend "
        "(SPY 5d move) or where leg-momentum is misaligned",
    )
    parser.add_argument(
        "--momentum-lookback-days",
        type=int,
        default=5,
        help="Days for SPY/leg momentum calculation (default 5)",
    )
    parser.add_argument(
        "--momentum-spy-threshold",
        type=float,
        default=0.02,
        help="|SPY return| above which to enforce trend alignment (default 0.02 = 2%%)",
    )
    parser.add_argument(
        "--news-overlay",
        action="store_true",
        help="Enable the news structural-break guard: block opening (and exit) a "
        "pair when either leg has a live material catalyst (earnings/guidance/"
        "M&A/legal). Reads reports/news_signal_latest.csv. Default OFF.",
    )
    parser.add_argument(
        "--no-news-exit",
        action="store_true",
        help="With --news-overlay, only gate NEW entries; do not exit an already-open "
        "pair when a catalyst appears (entry-only mode)",
    )
    parser.add_argument(
        "--news-min-intensity",
        type=float,
        default=0.5,
        help="Minimum news-flow intensity on a leg before the catalyst gate fires "
        "(default 0.5; higher = only react to heavier news flow)",
    )
    parser.add_argument(
        "--news-artifact",
        type=str,
        default=None,
        help="Path to the news signal CSV (default reports/news_signal_latest.csv)",
    )
    parser.add_argument(
        "--no-overnight-risk",
        action="store_true",
        help="Disable end-of-day flatten-before-close risk rules",
    )
    parser.add_argument(
        "--overnight-flatten-pnl",
        type=float,
        default=-100.0,
        help="Flatten before close if session P&L below this (default -100)",
    )
    parser.add_argument(
        "--overnight-check-after",
        type=str,
        default="15:45",
        help="ET HH:MM to start end-of-day flatten checks (default 15:45)",
    )
    parser.add_argument(
        "--hard-flatten",
        action="store_true",
        help="Always flatten into the close regardless of P&L/vol",
    )
    parser.add_argument(
        "--hard-flatten-after",
        type=str,
        default="15:58",
        help="ET HH:MM for hard flatten when --hard-flatten set (default 15:58)",
    )
    parser.add_argument(
        "--no-weekend-flatten",
        action="store_true",
        help="Disable the flatten-before-a-break rule (by default the book is "
        "always flattened into the last close before a weekend or market "
        "holiday, to avoid multi-day gap risk)",
    )
    parser.add_argument(
        "--weekend-flatten-after",
        type=str,
        default="15:55",
        help="ET HH:MM for the weekend/holiday flatten (default 15:55; "
        "moved earlier with an early close)",
    )
    parser.add_argument(
        "--no-weeknight-sleeve-flatten",
        action="store_true",
        help="Disable the daily flatten of NON-PAIR (sleeve) positions. By "
        "default sleeve positions (scalp, gap-fade, sector-rotation, "
        "factor-model, order-flow) are flattened before every close because "
        "they carry unhedged single-name gap risk (this was the Jul 7 -$684 "
        "overnight blow-up). Pair legs are always preserved.",
    )
    parser.add_argument(
        "--weeknight-sleeve-flatten-after",
        type=str,
        default="15:50",
        help="ET HH:MM for the sleeve flatten (default 15:50; moved earlier with an early close)",
    )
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

    # Verify connection (a network blip at startup is retried for about 5 minutes)
    _with_retries(client.get_account, "Account check", attempts=10, wait_seconds=30)
    if "paper" not in cfg.base_url.lower():
        raise SystemExit("REFUSING to run on non-paper account! Set ALPACA_BASE_URL to paper.")

    # Today's hours from Alpaca's calendar: no session on holidays, early closes end early.
    day = _trading_day(client, now_et().date(), attempts=5, retry_wait=30)
    if day is None:
        if not args.no_wait:
            print(f"Market closed today ({now_et():%a %b %d}: weekend or holiday); no session.")
            return
        day = TradingDay.regular(now_et().date())
    print(f"Trading day: {day.describe()}")

    guardrail_config = GuardrailConfig(
        market_halt_move=max(0.0, args.breaker_move - 0.005),
        market_flatten_move=args.breaker_move,
        stop_loss_dollars=args.stop_loss,
        max_holding_days=max(0, args.max_holding_days),
        daily_loss_limit=args.daily_loss_limit,
        profit_lock_arm_dollars=args.profit_lock_arm,
        profit_lock_giveback_pct=args.profit_lock_giveback,
        profit_lock_min_lock_dollars=args.profit_lock_min_lock,
    )

    overnight_risk = OvernightRiskConfig(
        enabled=not args.no_overnight_risk,
        check_after=args.overnight_check_after,
        pnl_flatten_threshold=args.overnight_flatten_pnl,
        hard_flatten=args.hard_flatten,
        hard_flatten_after=args.hard_flatten_after,
        weekend_flatten=not args.no_weekend_flatten,
        weekend_flatten_after=args.weekend_flatten_after,
        weeknight_sleeve_flatten=not args.no_weeknight_sleeve_flatten,
        weeknight_sleeve_flatten_after=args.weeknight_sleeve_flatten_after,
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
        use_momentum_filter=args.momentum_filter,
        momentum_lookback_days=args.momentum_lookback_days,
        momentum_spy_block_threshold=args.momentum_spy_threshold,
        use_news_overlay=args.news_overlay,
        news_artifact_path=args.news_artifact,
        news_exit_on_catalyst=not args.no_news_exit,
        news_min_intensity=args.news_min_intensity,
        trading_day=day,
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
