"""
DV01-based hedging engine.

Turns a rates book (cash bonds, swaps expressed by DV01, futures) into hedge
ratios. The core identity for a Treasury future is:

    DV01(future) ~= DV01(CTD) / conversion_factor(CTD)

so a position with $X of DV01 is hedged with

    n_contracts = - book_DV01 / (future_DV01_per_contract)

where future_DV01_per_contract = DV01(CTD per 100) * contract_size/100 / CF.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .ctd import identify_ctd
from .instruments import TreasuryBond, TreasuryFuture


@dataclass
class Position:
    """A book line item carrying a signed DV01 (in $ per 1bp)."""
    name: str
    dv01: float          # signed $ DV01 (long rates risk = positive)
    notional: float = 0.0


def swap_dv01(notional: float, mod_duration: float) -> float:
    """
    DV01 of an interest-rate swap leg from its modified duration:
        DV01 = notional * mod_duration * 1bp.
    Sign convention: receiving fixed is long duration (positive DV01).
    """
    return notional * mod_duration * 1e-4


def future_dv01_per_contract(
    future: TreasuryFuture,
    repo_rate: float,
    days_to_delivery: int,
) -> float:
    """
    $ DV01 of one futures contract, derived from the CTD.
    Returns 0 if the basket is empty.
    """
    ctd = identify_ctd(future, repo_rate, days_to_delivery)
    if ctd is None or ctd.conversion_factor == 0:
        return 0.0
    ctd_dv01_per100 = ctd.bond.dv01
    contracts_face_factor = future.contract_size / 100.0
    return ctd_dv01_per100 * contracts_face_factor / ctd.conversion_factor


def hedge_contracts(
    book_dv01: float,
    future: TreasuryFuture,
    repo_rate: float,
    days_to_delivery: int,
) -> float:
    """
    Number of futures contracts to neutralize `book_dv01` (signed).
    Negative result => sell futures to hedge a long-duration book.
    """
    fut_dv01 = future_dv01_per_contract(future, repo_rate, days_to_delivery)
    if abs(fut_dv01) < 1e-12:
        return 0.0
    return -book_dv01 / fut_dv01


@dataclass
class HedgeReport:
    book_dv01: float
    future_dv01_per_contract: float
    contracts: float
    rounded_contracts: int
    residual_dv01: float


def build_hedge(
    positions: List[Position],
    future: TreasuryFuture,
    repo_rate: float,
    days_to_delivery: int,
) -> HedgeReport:
    """Aggregate a book's DV01 and return the futures hedge + residual risk."""
    book_dv01 = sum(p.dv01 for p in positions)
    fut_dv01 = future_dv01_per_contract(future, repo_rate, days_to_delivery)
    raw = hedge_contracts(book_dv01, future, repo_rate, days_to_delivery)
    rounded = int(round(raw))
    residual = book_dv01 + rounded * fut_dv01
    return HedgeReport(
        book_dv01=book_dv01,
        future_dv01_per_contract=fut_dv01,
        contracts=raw,
        rounded_contracts=rounded,
        residual_dv01=residual,
    )
