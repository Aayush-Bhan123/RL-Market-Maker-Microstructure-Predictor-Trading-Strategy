"""
Treasury cash bonds and CME Treasury futures contract specifications.

Covers the front-end-to-long-end futures the desk quotes:
  TU (2y), FV (5y), TY (10y), ZN (10y), US/ZB (30y "bond"), UB (ultra).
The two most-referenced in the rates book here are TY/ZN (10y) and ZB (30y).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .bond_math import (
    accrued_interest,
    convexity,
    dv01,
    modified_duration,
    price_from_yield,
    yield_from_price,
)

# CME notional coupon used for conversion factors (6% since 2000).
NOTIONAL_COUPON = 0.06


@dataclass
class TreasuryBond:
    """A single deliverable cash Treasury."""
    name: str
    coupon: float                 # annual coupon rate, decimal (0.0425 == 4.25%)
    years_to_maturity: float      # from futures delivery date
    clean_price: float            # market clean price per 100 face
    days_since_last_coupon: int = 0
    days_in_coupon_period: int = 182
    freq: int = 2

    @property
    def ytm(self) -> float:
        return yield_from_price(
            self.clean_price, self.coupon, self.years_to_maturity, self.freq
        )

    @property
    def accrued(self) -> float:
        return accrued_interest(
            self.coupon, self.days_since_last_coupon, self.days_in_coupon_period
        )

    @property
    def dirty_price(self) -> float:
        return self.clean_price + self.accrued

    @property
    def dv01(self) -> float:
        return dv01(self.coupon, self.ytm, self.years_to_maturity, self.freq)

    @property
    def mod_duration(self) -> float:
        return modified_duration(self.coupon, self.ytm, self.years_to_maturity, self.freq)

    @property
    def convexity(self) -> float:
        return convexity(self.coupon, self.ytm, self.years_to_maturity, self.freq)

    def conversion_factor(self, notional_coupon: float = NOTIONAL_COUPON) -> float:
        """
        CME conversion factor: clean price of the bond priced to yield the
        notional coupon, per $1 of face. The exchange rounds maturity down to
        the nearest quarter; we use the actual remaining maturity, which is
        within a tick for basis work.
        """
        return price_from_yield(
            self.coupon, notional_coupon, self.years_to_maturity, self.freq, 100.0
        ) / 100.0


@dataclass
class TreasuryFuture:
    """A CME Treasury futures contract and its deliverable basket."""
    symbol: str                        # "TY", "ZN", "ZB", ...
    price: float                       # quoted futures price (per 100 face)
    contract_size: float = 100_000.0   # $ face per contract
    basket: List[TreasuryBond] = field(default_factory=list)
    notional_coupon: float = NOTIONAL_COUPON

    @property
    def tick_value(self) -> float:
        """$ per full point move on one contract (price move of 1.0)."""
        return self.contract_size / 100.0

    def add_deliverable(self, bond: TreasuryBond) -> None:
        self.basket.append(bond)


# Standard CME contract sizes ($ face per contract).
CONTRACT_SIZES = {
    "TU": 200_000.0,   # 2-year
    "FV": 100_000.0,   # 5-year
    "TY": 100_000.0,   # 10-year
    "ZN": 100_000.0,   # 10-year (alias)
    "US": 100_000.0,   # classic bond
    "ZB": 100_000.0,   # 30-year bond
    "UB": 100_000.0,   # ultra bond
}


def make_future(symbol: str, price: float) -> TreasuryFuture:
    """Factory that applies the correct contract size for a symbol."""
    return TreasuryFuture(
        symbol=symbol,
        price=price,
        contract_size=CONTRACT_SIZES.get(symbol.upper(), 100_000.0),
    )
