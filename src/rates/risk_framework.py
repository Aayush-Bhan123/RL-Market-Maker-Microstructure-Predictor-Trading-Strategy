"""
Five-layer real-time risk framework for the rates book.

Checks are evaluated in order; the first breach blocks the order and names the
layer. Layers:

  1. Position / notional limits   - gross and per-instrument caps
  2. DV01 / greeks limits         - net and gross DV01 caps
  3. Standalone VaR limit         - parametric VaR on aggregate DV01
  4. Correlated covariance VaR    - portfolio VaR from a DV01 vector and a
                                    yield-change covariance matrix across tenors
  5. Kill-switch                  - daily loss stop; latches until reset

Layer 4 is the one that distinguishes a real rates desk: 2s/5s/10s/30s risk is
highly correlated, so summing standalone VaRs overstates diversification. We
compute w' Σ w on the DV01 vector instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy import stats


@dataclass
class RiskLimits:
    max_gross_notional: float = 50_000_000.0
    max_instrument_notional: float = 20_000_000.0
    max_net_dv01: float = 25_000.0  # $ per 1bp
    max_gross_dv01: float = 60_000.0
    var_limit_95: float = 250_000.0  # standalone parametric VaR ceiling
    portfolio_var_limit_95: float = 300_000.0  # covariance VaR ceiling
    max_daily_loss: float = 500_000.0


@dataclass
class BookLine:
    """One instrument's contribution to portfolio risk, keyed to a tenor bucket."""

    name: str
    tenor_bucket: str  # e.g. "2y", "5y", "10y", "30y"
    dv01: float  # signed $ DV01
    notional: float


class RatesRiskFramework:
    """Stateful risk engine: call check_order before sending, mark P&L to trip the switch."""

    def __init__(self, limits: Optional[RiskLimits] = None):
        self.limits = limits or RiskLimits()
        self.daily_pnl = 0.0
        self.killed = False

    # ---- layer 5 state ---------------------------------------------------
    def mark_pnl(self, pnl_delta: float) -> None:
        self.daily_pnl += pnl_delta
        if self.daily_pnl <= -self.limits.max_daily_loss:
            self.killed = True

    def reset_day(self) -> None:
        self.daily_pnl = 0.0
        self.killed = False

    # ---- individual layers ----------------------------------------------
    def _check_notional(self, book: List[BookLine]) -> Tuple[bool, Optional[str]]:
        gross = sum(abs(line.notional) for line in book)
        if gross > self.limits.max_gross_notional:
            return False, f"L1 notional: gross {gross:,.0f} > {self.limits.max_gross_notional:,.0f}"
        for line in book:
            if abs(line.notional) > self.limits.max_instrument_notional:
                return False, f"L1 notional: {line.name} {abs(line.notional):,.0f} over cap"
        return True, None

    def _check_dv01(self, book: List[BookLine]) -> Tuple[bool, Optional[str]]:
        net = sum(line.dv01 for line in book)
        gross = sum(abs(line.dv01) for line in book)
        if abs(net) > self.limits.max_net_dv01:
            return False, f"L2 dv01: net {net:,.0f} > {self.limits.max_net_dv01:,.0f}"
        if gross > self.limits.max_gross_dv01:
            return False, f"L2 dv01: gross {gross:,.0f} > {self.limits.max_gross_dv01:,.0f}"
        return True, None

    def _check_standalone_var(
        self, book: List[BookLine], daily_yield_vol_bp: float
    ) -> Tuple[bool, Optional[str]]:
        """Parametric 95% VaR treating aggregate net DV01 as one exposure."""
        net_dv01 = sum(line.dv01 for line in book)
        z = stats.norm.ppf(0.95)
        var95 = abs(net_dv01) * daily_yield_vol_bp * z
        if var95 > self.limits.var_limit_95:
            return False, f"L3 VaR: {var95:,.0f} > {self.limits.var_limit_95:,.0f}"
        return True, None

    def _check_covariance_var(
        self,
        book: List[BookLine],
        cov_bp: np.ndarray,
        buckets: List[str],
    ) -> Tuple[bool, Optional[str]]:
        """
        Portfolio 95% VaR from the DV01 vector and a yield-change covariance
        matrix (in bp^2). VaR = z * sqrt(w' Σ w), where w is $DV01 per bucket.
        """
        w = np.zeros(len(buckets))
        idx = {b: i for i, b in enumerate(buckets)}
        for line in book:
            if line.tenor_bucket in idx:
                w[idx[line.tenor_bucket]] += line.dv01
        variance = float(w @ cov_bp @ w)
        variance = max(variance, 0.0)
        z = stats.norm.ppf(0.95)
        port_var = z * variance**0.5
        if port_var > self.limits.portfolio_var_limit_95:
            return (
                False,
                f"L4 covar-VaR: {port_var:,.0f} > {self.limits.portfolio_var_limit_95:,.0f}",
            )
        return True, None

    def _check_kill(self) -> Tuple[bool, Optional[str]]:
        if self.killed:
            return False, f"L5 kill-switch: daily loss {self.daily_pnl:,.0f} breached stop"
        return True, None

    # ---- combined gate ---------------------------------------------------
    def check_order(
        self,
        proposed_book: List[BookLine],
        cov_bp: np.ndarray,
        buckets: List[str],
        daily_yield_vol_bp: float = 6.0,
    ) -> Tuple[bool, Optional[str]]:
        """
        Evaluate the *post-trade* book against all five layers.
        Pass the book as it would look if the order filled.
        """
        for check in (
            self._check_kill,
            lambda: self._check_notional(proposed_book),
            lambda: self._check_dv01(proposed_book),
            lambda: self._check_standalone_var(proposed_book, daily_yield_vol_bp),
            lambda: self._check_covariance_var(proposed_book, cov_bp, buckets),
        ):
            ok, reason = check()
            if not ok:
                return False, reason
        return True, None


def correlation_to_covariance(vols_bp: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Build a covariance matrix (bp^2) from per-tenor vols and a correlation matrix."""
    d = np.diag(vols_bp)
    return d @ corr @ d
