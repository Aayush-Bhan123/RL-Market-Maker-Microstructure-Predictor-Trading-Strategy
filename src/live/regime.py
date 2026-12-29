"""
Volatility-regime detection for adaptive entry thresholds.

On calm days we want to trade more (loosen the entry band so we take more,
slightly-less-stretched spreads). On stressed days we want to trade less and
only the most extreme dislocations (tighten the band) so we are not run over
by a trending market.

The regime signal blends TWO independent measures (per the user's request):

  1. Realized volatility of a market reference (SPY) computed from the daily
     bars we already fetch. Always available, zero extra dependencies.
  2. A volatility-ETF proxy for VIX (VXX, falling back to VIXY). True VIX is a
     CBOE index and is not available on the free IEX equity feed, so a vol ETF
     is used as a stand-in. Its level is converted to a percentile against its
     own recent history so it is comparable across regimes.

The two are combined into a single 0..1 "stress" score which maps to one of
three regimes -> {calm, normal, high} and a corresponding entry z-score.

Results are cached for a few minutes so a 60s poll loop with N pair bots only
triggers one SPY/VXX fetch per cache window.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class RegimeConfig:
    reference: str = "SPY"  # realized-vol reference symbol
    vol_etfs: List[str] = field(
        default_factory=lambda: ["VXX", "VIXY"]
    )  # VIX proxies (first that works)
    realized_window: int = 20  # trading days for realized vol
    history_days: int = 120  # bars pulled to build percentile distribution

    # Annualized realized-vol anchors (decimal: 0.12 = 12% annualized).
    calm_vol: float = 0.12
    high_vol: float = 0.22

    # Entry |z| required per regime (the lever the user described:
    # tighten on stress, loosen when calm to capture more mean-reversion trades).
    entry_calm: float = 0.8
    entry_normal: float = 1.0
    entry_high: float = 1.5

    # Blend weight on the ETF percentile vs the realized-vol score.
    etf_weight: float = 0.5

    cache_minutes: float = 15.0


@dataclass
class RegimeState:
    regime: str  # "calm" | "normal" | "high"
    entry_zscore: float  # |z| required to enter in this regime
    stress: float  # 0..1 blended stress score
    realized_vol: float  # annualized realized vol of the reference
    realized_pct: float  # percentile of realized vol vs its own history
    etf_symbol: Optional[str]  # which vol ETF was used (or None)
    etf_level: Optional[float]  # latest ETF close
    etf_pct: Optional[float]  # percentile of ETF level vs its own history

    def summary(self) -> str:
        etf = (
            f"{self.etf_symbol}={self.etf_level:.2f} p{self.etf_pct * 100:.0f}"
            if self.etf_symbol
            else "etf=n/a"
        )
        return (
            f"regime={self.regime} entry|z|>{self.entry_zscore:.1f} "
            f"stress={self.stress:.2f} rv={self.realized_vol * 100:.1f}% "
            f"p{self.realized_pct * 100:.0f} {etf}"
        )


class RegimeDetector:
    """Computes a volatility regime from SPY realized vol + a vol-ETF proxy."""

    def __init__(self, client, config: Optional[RegimeConfig] = None):
        self.client = client
        self.cfg = config or RegimeConfig()
        self._cached: Optional[RegimeState] = None
        self._cached_at: float = 0.0

    # ----- data helpers ---------------------------------------------------
    def _realized_vol(self):
        """Return (annualized_realized_vol, percentile_vs_history) or (None, None)."""
        cfg = self.cfg
        need = cfg.history_days + cfg.realized_window + 5
        try:
            bars = self.client.fetch_recent_bars(cfg.reference, limit=need, timeframe="1Day")
        except Exception:
            return None, None
        if bars is None or "close" not in bars or len(bars) < cfg.realized_window + 5:
            return None, None

        close = bars["close"].astype(float).to_numpy()
        log_ret = np.diff(np.log(close))
        # Rolling annualized realized vol series.
        s = pd.Series(log_ret)
        rolling = s.rolling(cfg.realized_window).std(ddof=1) * np.sqrt(TRADING_DAYS)
        rolling = rolling.dropna()
        if rolling.empty:
            return None, None
        current = float(rolling.iloc[-1])
        # Percentile of the latest value within its own recent distribution.
        hist = rolling.to_numpy()
        pct = float((hist <= current).mean())
        return current, pct

    def _etf_level(self):
        """Return (symbol, latest_level, percentile) for the first usable vol ETF."""
        cfg = self.cfg
        for sym in cfg.vol_etfs:
            try:
                bars = self.client.fetch_recent_bars(
                    sym, limit=cfg.history_days + 5, timeframe="1Day"
                )
            except Exception:
                continue
            if bars is None or "close" not in bars or len(bars) < 20:
                continue
            close = bars["close"].astype(float).to_numpy()
            current = float(close[-1])
            pct = float((close <= current).mean())
            return sym, current, pct
        return None, None, None

    # ----- scoring --------------------------------------------------------
    def _vol_score(self, realized_vol: Optional[float]) -> float:
        """Map annualized realized vol to a 0..1 score via the calm/high anchors."""
        if realized_vol is None:
            return 0.5  # neutral when unavailable
        cfg = self.cfg
        if cfg.high_vol <= cfg.calm_vol:
            return 0.5
        score = (realized_vol - cfg.calm_vol) / (cfg.high_vol - cfg.calm_vol)
        return float(min(1.0, max(0.0, score)))

    def _classify(self) -> RegimeState:
        cfg = self.cfg
        realized_vol, realized_pct = self._realized_vol()
        etf_symbol, etf_level, etf_pct = self._etf_level()

        rv_score = self._vol_score(realized_vol)
        if etf_pct is not None:
            stress = (1.0 - cfg.etf_weight) * rv_score + cfg.etf_weight * etf_pct
        else:
            stress = rv_score
        stress = float(min(1.0, max(0.0, stress)))

        if stress < 0.34:
            regime, entry_z = "calm", cfg.entry_calm
        elif stress < 0.67:
            regime, entry_z = "normal", cfg.entry_normal
        else:
            regime, entry_z = "high", cfg.entry_high

        return RegimeState(
            regime=regime,
            entry_zscore=entry_z,
            stress=stress,
            realized_vol=realized_vol if realized_vol is not None else float("nan"),
            realized_pct=realized_pct if realized_pct is not None else float("nan"),
            etf_symbol=etf_symbol,
            etf_level=etf_level,
            etf_pct=etf_pct,
        )

    # ----- public API -----------------------------------------------------
    def current(self, force: bool = False) -> RegimeState:
        """Return the current regime, using the cache when fresh."""
        age_min = (time.time() - self._cached_at) / 60.0
        if not force and self._cached is not None and age_min < self.cfg.cache_minutes:
            return self._cached
        state = self._classify()
        self._cached = state
        self._cached_at = time.time()
        return state
