"""Risk guardrails for the pairs paper-trading bot.

These safeguards are designed to limit damage on anomaly / trend days
(e.g. Friday Jun 5, a ~3-sigma broad selloff where mean-reversion spreads
kept diverging instead of reverting). They sit on top of whatever signal
generator (z-score rule or RL model) is producing trade decisions.

Four independent layers:

1. Market circuit breaker  - if a reference index (SPY) makes an outsized
   daily move, block new mean-reversion entries and optionally flatten.
2. Per-leg move filter     - don't open a pair if either leg is "ripping"
   on the day (a single name moving 5%+ usually means the relationship is
   temporarily broken).
3. Per-position stop-loss  - close a position once its loss exceeds a hard
   dollar cap, so no single trade can bleed unbounded on a trend day.
4. Daily loss kill switch  - if the day's cumulative P&L breaches a floor,
   flatten everything and stop opening trades until the next session.

The same object is used live (driven by Alpaca account/position fields) and
in back-test simulations (driven by close-to-close numbers).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional


@dataclass
class GuardrailConfig:
    """Tunable thresholds for every guardrail layer."""

    # --- Layer 1: market-wide circuit breaker -------------------------------
    market_reference: str = "SPY"
    # Extra indices to watch alongside SPY. A tech-concentrated crash (e.g.
    # Jun 5: QQQ ~-5% while SPY held up) hits these first, so we take the
    # LARGEST absolute move across all references as the regime signal.
    secondary_references: List[str] = field(default_factory=lambda: ["QQQ"])
    # |daily move| above this blocks NEW entries (regime looks risky).
    market_halt_move: float = 0.02            # 2.0%
    # |daily move| above this also FLATTENS existing positions (full risk-off).
    market_flatten_move: float = 0.025        # 2.5%

    # --- Layer 2: per-leg move filter ---------------------------------------
    # If either leg moved more than this on the day, don't open the pair.
    max_leg_daily_move: float = 0.05          # 5.0%

    # --- Layer 3: per-position hard stop-loss -------------------------------
    # Close a position once it is down more than this many dollars...
    stop_loss_dollars: float = 75.0
    # ...or more than this fraction of its notional, whichever triggers first.
    stop_loss_pct: float = 0.08               # 8%
    # Exit stale mean-reversion positions even when their dollar loss is modest.
    max_holding_days: int = 7

    # --- Layer 4: daily portfolio loss kill switch --------------------------
    daily_loss_limit: float = 200.0           # halt + flatten for the day

    # When the circuit breaker is active, tighten the stop so the bot exits
    # quickly instead of riding the move (models fast risk-off behavior).
    breaker_stop_dollars: float = 40.0

    # --- Layer 5: trend-day early exit --------------------------------------
    # Mean-reversion assumes the spread snaps back. On a trend day it keeps
    # diverging. If an OPEN position's z-score moves AGAINST us for this many
    # consecutive cycles while already stretched, bail out before the hard
    # stop-loss bleeds the full amount.
    trend_exit_cycles: int = 3
    trend_exit_min_zscore: float = 2.0

    # --- Layer 6: profit-lock / trailing high-water stop --------------------
    # The original exit logic only fires when the spread reverts (|z|<0.5),
    # which can mean watching $400 of unrealized gains evaporate while waiting
    # for the model exit. Once unrealized P&L exceeds `profit_lock_arm_dollars`
    # we start tracking the position's peak P&L and bail out if it gives back
    # `profit_lock_giveback_pct` of that peak (e.g. peak $400, giveback 50%,
    # exit at $200). Setting `profit_lock_arm_dollars = 0` disables the layer.
    profit_lock_arm_dollars: float = 0.0      # 0 = OFF; set e.g. 50 to enable
    profit_lock_giveback_pct: float = 0.40    # exit after giving back 40% of peak
    profit_lock_min_lock_dollars: float = 0.0 # never exit if locked profit < this


@dataclass
class GuardrailDecision:
    """Result of an entry check."""

    allow_entry: bool
    force_flatten: bool = False
    reasons: List[str] = field(default_factory=list)

    def __bool__(self) -> bool:  # truthy when entry is allowed
        return self.allow_entry


class TradingGuardrails:
    """Stateful risk manager shared across a polling session / a trading day."""

    def __init__(self, config: Optional[GuardrailConfig] = None, client=None):
        self.config = config or GuardrailConfig()
        self.client = client
        self._halted_for_day = False
        self._halt_reason: Optional[str] = None
        self._last_market_move: Optional[float] = None
        # Which reference index drove the last market move (for logging).
        self._active_reference: Optional[str] = None
        # Recent z-scores of the open position, for trend-day detection.
        self._zscore_history: List[float] = []
        # Peak unrealized P&L for the currently-open position (profit lock).
        self._peak_unrealized: float = 0.0

    # ------------------------------------------------------------------ utils
    def market_daily_move(self) -> Optional[float]:
        """Largest |move| since prior close across all reference indices.

        Watching SPY *and* QQQ means a tech-concentrated selloff (QQQ down
        hard while SPY holds) still trips the circuit breaker.
        """
        if self.client is None:
            return self._last_market_move
        refs = [self.config.market_reference] + list(self.config.secondary_references)
        biggest: Optional[float] = None
        worst_ref: Optional[str] = None
        for ref in refs:
            try:
                bars = self.client.fetch_recent_bars(ref, limit=3)
                closes = bars["close"].values
                if len(closes) < 2:
                    continue
                move = (closes[-1] - closes[-2]) / closes[-2]
                if biggest is None or abs(move) > abs(biggest):
                    biggest = float(move)
                    worst_ref = ref
            except Exception:
                continue
        if biggest is not None:
            self._last_market_move = biggest
            self._active_reference = worst_ref
        return self._last_market_move

    @property
    def active_reference(self) -> str:
        """Reference index that drove the last market move."""
        return self._active_reference or self.config.market_reference

    def set_market_move(self, move: float) -> None:
        """Inject a market move (used by simulations / tests)."""
        self._last_market_move = float(move)

    @property
    def halted(self) -> bool:
        return self._halted_for_day

    @property
    def halt_reason(self) -> Optional[str]:
        return self._halt_reason

    def reset_day(self) -> None:
        """Call at the start of a new session."""
        self._halted_for_day = False
        self._halt_reason = None
        self._zscore_history = []
        self._peak_unrealized = 0.0

    # --------------------------------------------------------------- layer 4
    def update_daily_pnl(self, daily_pnl: float) -> bool:
        """Feed the day's P&L (equity - last_equity). Returns True if halted."""
        if daily_pnl <= -abs(self.config.daily_loss_limit):
            self._halted_for_day = True
            self._halt_reason = (
                f"daily loss {daily_pnl:+.2f} breached limit "
                f"-{self.config.daily_loss_limit:.2f}"
            )
        return self._halted_for_day

    # --------------------------------------------------------------- layer 3
    def position_stop_hit(
        self,
        unrealized_pl: float,
        notional: Optional[float] = None,
        breaker_active: bool = False,
    ) -> Optional[str]:
        """Return a reason string if a position should be stopped out, else None."""
        cfg = self.config
        stop_dollars = cfg.breaker_stop_dollars if breaker_active else cfg.stop_loss_dollars
        if unrealized_pl <= -abs(stop_dollars):
            return f"stop-loss: P&L {unrealized_pl:+.2f} <= -{stop_dollars:.2f}"
        if notional and notional > 0:
            pct = unrealized_pl / notional
            if pct <= -abs(cfg.stop_loss_pct):
                return (
                    f"stop-loss: {pct*100:+.1f}% <= -{cfg.stop_loss_pct*100:.1f}%"
                )
        return None

    def max_holding_period_hit(
        self,
        opened_on: str,
        as_of: Optional[str] = None,
    ) -> Optional[str]:
        """Return an exit reason once a position reaches its calendar-day limit."""
        if self.config.max_holding_days <= 0:
            return None
        try:
            opened = date.fromisoformat(opened_on)
            current = date.fromisoformat(as_of) if as_of else date.today()
        except (TypeError, ValueError):
            return None
        age_days = (current - opened).days
        if age_days >= self.config.max_holding_days:
            return (
                f"max-hold: {age_days}d >= {self.config.max_holding_days}d "
                f"(opened {opened_on})"
            )
        return None

    # --------------------------------------------------------------- layer 6
    def check_profit_lock(self, unrealized_pl: float, position_side: str) -> Optional[str]:
        """Trailing high-water stop on unrealized P&L.

        Tracks the peak unrealized P&L of the currently-open position. Once
        the peak has exceeded ``profit_lock_arm_dollars`` we exit if P&L
        retraces by ``profit_lock_giveback_pct`` from that peak. This is what
        would have locked in the $460 morning spike on a $159 close.

        Set ``profit_lock_arm_dollars`` to 0 to disable.
        """
        cfg = self.config
        if cfg.profit_lock_arm_dollars <= 0:
            return None
        if position_side not in ("long", "short"):
            # Reset between positions so a new trade starts fresh.
            self._peak_unrealized = 0.0
            return None
        # Track the high-water mark for THIS position.
        if unrealized_pl > self._peak_unrealized:
            self._peak_unrealized = float(unrealized_pl)
        peak = self._peak_unrealized
        if peak < cfg.profit_lock_arm_dollars:
            return None  # not yet armed
        giveback = peak - unrealized_pl
        threshold = peak * cfg.profit_lock_giveback_pct
        if giveback >= threshold and unrealized_pl >= cfg.profit_lock_min_lock_dollars:
            return (
                f"profit-lock: peak {peak:+.2f} -> now {unrealized_pl:+.2f} "
                f"(gave back {giveback:.2f}, threshold {threshold:.2f})"
            )
        return None

    # --------------------------------------------------------------- layer 5
    def check_trend_exit(self, zscore: float, position_side: str) -> Optional[str]:
        """Detect a trend day and return an exit reason if we should bail.

        Mean-reversion bets the spread snaps back toward 0. If we are SHORT
        the spread (entered on a high +z) and z keeps climbing, or we are LONG
        (entered on a low -z) and z keeps falling, the relationship is
        diverging instead of reverting. After `trend_exit_cycles` consecutive
        moves against us -- while already past `trend_exit_min_zscore` -- exit
        early rather than waiting for the hard dollar stop.

        Called every cycle; history self-clears when flat.
        """
        cfg = self.config
        if position_side not in ("long", "short"):
            self._zscore_history = []
            return None

        self._zscore_history.append(float(zscore))
        maxlen = cfg.trend_exit_cycles + 1
        if len(self._zscore_history) > maxlen:
            self._zscore_history = self._zscore_history[-maxlen:]

        # Need a full window of samples before judging a trend.
        if len(self._zscore_history) <= cfg.trend_exit_cycles:
            return None
        # Only act once the spread is genuinely stretched.
        if abs(zscore) < cfg.trend_exit_min_zscore:
            return None

        window = self._zscore_history[-(cfg.trend_exit_cycles + 1):]
        diffs = [window[i + 1] - window[i] for i in range(len(window) - 1)]
        if position_side == "short" and all(d > 0 for d in diffs):
            return (
                f"trend day: z rose {cfg.trend_exit_cycles} cycles straight to "
                f"{zscore:+.2f} (spread diverging against short)"
            )
        if position_side == "long" and all(d < 0 for d in diffs):
            return (
                f"trend day: z fell {cfg.trend_exit_cycles} cycles straight to "
                f"{zscore:+.2f} (spread diverging against long)"
            )
        return None

    # ------------------------------------------------------- layers 1, 2 & 4
    def evaluate_entry(
        self,
        market_move: Optional[float] = None,
        leg_moves: Optional[List[float]] = None,
        daily_pnl: Optional[float] = None,
    ) -> GuardrailDecision:
        """Decide whether a new pair entry is allowed under current conditions."""
        cfg = self.config
        reasons: List[str] = []
        allow = True
        flatten = False

        # Layer 4: already halted for the day?
        if daily_pnl is not None:
            self.update_daily_pnl(daily_pnl)
        if self._halted_for_day:
            return GuardrailDecision(
                allow_entry=False,
                force_flatten=True,
                reasons=[self._halt_reason or "daily loss kill switch active"],
            )

        # Layer 1: market circuit breaker
        if market_move is None:
            market_move = self._last_market_move
        if market_move is not None:
            self._last_market_move = float(market_move)
            amove = abs(market_move)
            ref_label = self.active_reference
            if amove >= cfg.market_flatten_move:
                allow = False
                flatten = True
                reasons.append(
                    f"circuit breaker: {ref_label} {market_move*100:+.2f}% "
                    f">= {cfg.market_flatten_move*100:.1f}% (flatten + halt entries)"
                )
            elif amove >= cfg.market_halt_move:
                allow = False
                reasons.append(
                    f"circuit breaker: {ref_label} {market_move*100:+.2f}% "
                    f">= {cfg.market_halt_move*100:.1f}% (halt new entries)"
                )

        # Layer 2: per-leg move filter
        if leg_moves:
            for i, lm in enumerate(leg_moves):
                if lm is not None and abs(lm) >= cfg.max_leg_daily_move:
                    allow = False
                    reasons.append(
                        f"leg {i+1} moved {lm*100:+.2f}% "
                        f">= {cfg.max_leg_daily_move*100:.1f}%"
                    )

        if allow and not reasons:
            reasons.append("clear")
        return GuardrailDecision(allow_entry=allow, force_flatten=flatten, reasons=reasons)

    def breaker_active(self, market_move: Optional[float] = None) -> bool:
        """True if the market circuit breaker would flatten right now."""
        if market_move is None:
            market_move = self._last_market_move
        if market_move is None:
            return False
        return abs(market_move) >= self.config.market_flatten_move
