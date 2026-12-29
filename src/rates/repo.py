"""
Repo-rate modelling: a simple term structure of financing rates plus carry/roll.

Provides a piecewise-linear repo curve (tenor in days -> annualized rate),
special-vs-general collateral handling, and forward-price / carry helpers used
by the CTD and fair-value engines.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class RepoCurve:
    """
    Piecewise-linear repo curve keyed by tenor (days). Rates are ACT/360
    annualized decimals. `special_spread` lets a specific CTD trade special
    (finance cheaper) relative to the general-collateral curve.
    """

    pillars: List[Tuple[int, float]] = field(
        default_factory=lambda: [(1, 0.053), (30, 0.0532), (90, 0.0535), (180, 0.0538)]
    )
    special_spread: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pillars = sorted(self.pillars, key=lambda p: p[0])
        self._days = [p[0] for p in self.pillars]
        self._rates = [p[1] for p in self.pillars]

    def rate(self, days: int, bond_name: str | None = None) -> float:
        """General-collateral repo rate for a tenor, minus any special spread."""
        gc = self._interp(days)
        if bond_name and bond_name in self.special_spread:
            return gc - self.special_spread[bond_name]
        return gc

    def _interp(self, days: int) -> float:
        if days <= self._days[0]:
            return self._rates[0]
        if days >= self._days[-1]:
            return self._rates[-1]
        i = bisect_left(self._days, days)
        d0, d1 = self._days[i - 1], self._days[i]
        r0, r1 = self._rates[i - 1], self._rates[i]
        w = (days - d0) / (d1 - d0)
        return r0 + w * (r1 - r0)


def forward_price(
    spot_dirty: float, repo_rate: float, days: int, coupon_income: float = 0.0
) -> float:
    """
    Forward (delivery-date) dirty price under cost-of-carry:
        F = S * (1 + repo * t) - coupon income earned over the horizon.
    """
    t = days / 360.0
    return spot_dirty * (1.0 + repo_rate * t) - coupon_income


def net_carry(
    dirty_price: float,
    coupon: float,
    repo_rate: float,
    days: int,
) -> float:
    """Coupon income minus repo financing over `days`, per 100 face."""
    coupon_income = coupon / 2.0 * 100.0 * (days / 182.0)
    financing = dirty_price * repo_rate * (days / 360.0)
    return coupon_income - financing
