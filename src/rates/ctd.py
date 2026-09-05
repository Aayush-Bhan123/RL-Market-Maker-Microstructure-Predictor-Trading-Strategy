"""
Cheapest-to-deliver (CTD) identification for Treasury futures.

Given a futures price and a deliverable basket, computes for each bond:
  - gross basis  = cash clean price - futures price * conversion factor
  - carry        = coupon income - repo financing cost over the horizon
  - net basis     = gross basis - carry
  - implied repo  = the financing rate that makes the trade break even
The CTD is the bond with the highest implied repo (equivalently lowest net basis).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .instruments import TreasuryBond, TreasuryFuture


@dataclass
class BasisResult:
    """Per-bond basis diagnostics against a futures contract."""
    bond: TreasuryBond
    conversion_factor: float
    invoice_price: float
    gross_basis: float
    carry: float
    net_basis: float
    implied_repo: float


def invoice_price(future_price: float, conversion_factor: float, accrued: float) -> float:
    """What the short receives at delivery: F * CF + accrued interest."""
    return future_price * conversion_factor + accrued


def gross_basis(bond: TreasuryBond, future: TreasuryFuture) -> float:
    """Cash price minus the futures' converted price, per 100 face."""
    cf = bond.conversion_factor(future.notional_coupon)
    return bond.clean_price - future.price * cf


def carry(bond: TreasuryBond, repo_rate: float, days_to_delivery: int) -> float:
    """
    Net carry to delivery per 100 face: coupon income earned minus the cost of
    financing the bond position on repo. Positive when coupon > financing.
    """
    coupon_income = bond.coupon / 2.0 * 100.0 * (days_to_delivery / 182.0)
    financing_cost = bond.dirty_price * repo_rate * (days_to_delivery / 360.0)
    return coupon_income - financing_cost


def implied_repo_rate(
    bond: TreasuryBond,
    future: TreasuryFuture,
    days_to_delivery: int,
) -> float:
    """
    The repo rate implied by buying the bond and delivering into the future.
    Annualized ACT/360. Higher => more attractive to deliver => CTD candidate.
    """
    cf = bond.conversion_factor(future.notional_coupon)
    inv = invoice_price(future.price, cf, bond.accrued)
    purchase = bond.dirty_price
    if purchase <= 0 or days_to_delivery <= 0:
        return 0.0
    coupon_income = bond.coupon / 2.0 * 100.0 * (days_to_delivery / 182.0)
    profit = (inv + coupon_income) - purchase
    return (profit / purchase) * (360.0 / days_to_delivery)


def compute_basis(
    bond: TreasuryBond,
    future: TreasuryFuture,
    repo_rate: float,
    days_to_delivery: int,
) -> BasisResult:
    cf = bond.conversion_factor(future.notional_coupon)
    gb = gross_basis(bond, future)
    cy = carry(bond, repo_rate, days_to_delivery)
    return BasisResult(
        bond=bond,
        conversion_factor=cf,
        invoice_price=invoice_price(future.price, cf, bond.accrued),
        gross_basis=gb,
        carry=cy,
        net_basis=gb - cy,
        implied_repo=implied_repo_rate(bond, future, days_to_delivery),
    )


def identify_ctd(
    future: TreasuryFuture,
    repo_rate: float,
    days_to_delivery: int,
) -> Optional[BasisResult]:
    """Return the basis result for the cheapest-to-deliver bond in the basket."""
    results = rank_basket(future, repo_rate, days_to_delivery)
    return results[0] if results else None


def rank_basket(
    future: TreasuryFuture,
    repo_rate: float,
    days_to_delivery: int,
) -> List[BasisResult]:
    """All deliverables ranked CTD-first (highest implied repo)."""
    results = [
        compute_basis(b, future, repo_rate, days_to_delivery) for b in future.basket
    ]
    results.sort(key=lambda r: r.implied_repo, reverse=True)
    return results
