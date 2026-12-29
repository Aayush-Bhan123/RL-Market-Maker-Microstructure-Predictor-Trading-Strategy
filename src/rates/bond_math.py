"""
Core fixed-income math: coupon-bond pricing, yield solving, DV01, duration, convexity.

All prices are quoted per 100 face unless noted. Yields are decimal annualized
(e.g. 0.045 == 4.50%). Semiannual coupons are assumed for US Treasuries (freq=2).
"""

from __future__ import annotations

from dataclasses import dataclass


def price_from_yield(
    coupon: float,
    ytm: float,
    years_to_maturity: float,
    freq: int = 2,
    face: float = 100.0,
) -> float:
    """
    Clean price of a standard fixed-coupon bond from its yield to maturity.

    Uses whole coupon periods; for exact settlement-date pricing use a full
    day-count schedule. This is accurate enough for basis/DV01 work where the
    same convention is applied on both legs.
    """
    n = max(1, int(round(years_to_maturity * freq)))
    cpn = coupon / freq * face
    y = ytm / freq
    if abs(y) < 1e-12:
        return cpn * n + face
    ann = (1.0 - (1.0 + y) ** (-n)) / y  # annuity factor
    return cpn * ann + face * (1.0 + y) ** (-n)


def yield_from_price(
    price: float,
    coupon: float,
    years_to_maturity: float,
    freq: int = 2,
    face: float = 100.0,
    guess: float | None = None,
) -> float:
    """Newton-Raphson solve for YTM given a clean price."""
    y = guess if guess is not None else max(coupon, 0.01)
    for _ in range(100):
        p = price_from_yield(coupon, y, years_to_maturity, freq, face)
        # analytic-ish derivative via central difference (robust, fast enough)
        h = 1e-6
        dp = (
            price_from_yield(coupon, y + h, years_to_maturity, freq, face)
            - price_from_yield(coupon, y - h, years_to_maturity, freq, face)
        ) / (2 * h)
        diff = p - price
        if abs(diff) < 1e-10 or abs(dp) < 1e-14:
            break
        y -= diff / dp
    return y


def dv01(
    coupon: float,
    ytm: float,
    years_to_maturity: float,
    freq: int = 2,
    face: float = 100.0,
) -> float:
    """
    Dollar value of a 1bp yield move (price change per 100 face), positive number.
    DV01 = -dP/dy * 1bp.
    """
    h = 1e-6
    p_up = price_from_yield(coupon, ytm + h, years_to_maturity, freq, face)
    p_dn = price_from_yield(coupon, ytm - h, years_to_maturity, freq, face)
    dpdy = (p_up - p_dn) / (2 * h)
    return -dpdy * 1e-4


def modified_duration(
    coupon: float,
    ytm: float,
    years_to_maturity: float,
    freq: int = 2,
    face: float = 100.0,
) -> float:
    """Modified duration = -(1/P) dP/dy."""
    p = price_from_yield(coupon, ytm, years_to_maturity, freq, face)
    if p == 0:
        return 0.0
    h = 1e-6
    p_up = price_from_yield(coupon, ytm + h, years_to_maturity, freq, face)
    p_dn = price_from_yield(coupon, ytm - h, years_to_maturity, freq, face)
    dpdy = (p_up - p_dn) / (2 * h)
    return -dpdy / p


def convexity(
    coupon: float,
    ytm: float,
    years_to_maturity: float,
    freq: int = 2,
    face: float = 100.0,
) -> float:
    """Convexity = (1/P) d2P/dy2."""
    p = price_from_yield(coupon, ytm, years_to_maturity, freq, face)
    if p == 0:
        return 0.0
    h = 1e-5
    p_up = price_from_yield(coupon, ytm + h, years_to_maturity, freq, face)
    p_dn = price_from_yield(coupon, ytm - h, years_to_maturity, freq, face)
    d2 = (p_up - 2 * p + p_dn) / (h * h)
    return d2 / p


def accrued_interest(
    coupon: float, days_since_last: int, days_in_period: int, face: float = 100.0
) -> float:
    """Straight-line accrued interest per 100 face (ACT/ACT approximation)."""
    if days_in_period <= 0:
        return 0.0
    return (coupon / 2.0 * face) * (days_since_last / days_in_period)


@dataclass
class BondQuote:
    """A priced bond snapshot with its risk sensitivities."""

    clean_price: float
    ytm: float
    dv01: float
    mod_duration: float
    convexity: float
