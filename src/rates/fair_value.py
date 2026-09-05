"""
Bayesian fair-value pricing engine with inventory-skew quoting for rates.

The engine keeps a Gaussian belief over the instrument's fair *yield*. Each
market observation (a mid yield with an observation noise) updates the posterior
via the standard normal-normal conjugate update. Quotes are struck around the
posterior fair price and then skewed by current inventory so the desk leans
against risk it is already carrying (in DV01 terms, not raw units).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .bond_math import dv01 as bond_dv01
from .bond_math import price_from_yield


@dataclass
class FairValueState:
    """Posterior belief over fair yield (mean/variance in yield space)."""
    mean_yield: float
    var_yield: float

    @property
    def std_yield(self) -> float:
        return self.var_yield ** 0.5


@dataclass
class RatesQuote:
    bid_price: float
    ask_price: float
    fair_price: float
    fair_yield: float
    skew_bp: float
    bid_size: int
    ask_size: int


class BayesianFairValue:
    """
    Normal-normal fair-value tracker over yield.

    prior_yield / prior_var:  starting belief (e.g. from the curve model)
    obs_var:                  variance of a single market mid observation
    A smaller obs_var means the engine trusts the market more and converges
    faster; a larger prior_var means a looser prior.
    """

    def __init__(
        self,
        coupon: float,
        years_to_maturity: float,
        prior_yield: float,
        prior_var: float = 1e-4,
        obs_var: float = 4e-6,
        freq: int = 2,
    ) -> None:
        self.coupon = coupon
        self.years_to_maturity = years_to_maturity
        self.freq = freq
        self.obs_var = obs_var
        self.state = FairValueState(mean_yield=prior_yield, var_yield=prior_var)

    def update(self, observed_yield: float) -> FairValueState:
        """Conjugate Gaussian update of the fair-yield posterior."""
        prior_prec = 1.0 / self.state.var_yield
        obs_prec = 1.0 / self.obs_var
        post_prec = prior_prec + obs_prec
        post_mean = (
            prior_prec * self.state.mean_yield + obs_prec * observed_yield
        ) / post_prec
        self.state = FairValueState(mean_yield=post_mean, var_yield=1.0 / post_prec)
        return self.state

    def fair_price(self) -> float:
        return price_from_yield(
            self.coupon, self.state.mean_yield, self.years_to_maturity, self.freq
        )

    def dv01(self) -> float:
        return bond_dv01(
            self.coupon, self.state.mean_yield, self.years_to_maturity, self.freq
        )

    def quote(
        self,
        half_spread_bp: float,
        inventory_dv01: float,
        inventory_skew_bp_per_dv01: float = 0.0,
        max_skew_bp: float = 5.0,
        size: int = 1,
    ) -> RatesQuote:
        """
        Build a two-sided quote around fair value.

        half_spread_bp:              half the quoted spread, in yield bp
        inventory_dv01:              signed $ DV01 currently held (long = +)
        inventory_skew_bp_per_dv01:  how many yield-bp to skew per $ of DV01
        The skew shifts fair yield so that, when long duration (positive DV01),
        we lower our offered yield / raise our bid price aggression on the sell
        side to shed risk -- i.e. we mark the fair *price* down to encourage
        selling. Skew is clamped to +/- max_skew_bp.
        """
        skew_bp = inventory_dv01 * inventory_skew_bp_per_dv01
        skew_bp = max(-max_skew_bp, min(max_skew_bp, skew_bp))

        fair_y = self.state.mean_yield
        # Long duration => want to sell => push fair yield up (price down).
        skewed_y = fair_y + skew_bp * 1e-4

        bid_y = skewed_y + half_spread_bp * 1e-4  # higher yield = lower price = bid
        ask_y = skewed_y - half_spread_bp * 1e-4

        bid_price = price_from_yield(self.coupon, bid_y, self.years_to_maturity, self.freq)
        ask_price = price_from_yield(self.coupon, ask_y, self.years_to_maturity, self.freq)
        fair_price = price_from_yield(self.coupon, fair_y, self.years_to_maturity, self.freq)

        return RatesQuote(
            bid_price=round(bid_price, 4),
            ask_price=round(ask_price, 4),
            fair_price=round(fair_price, 4),
            fair_yield=fair_y,
            skew_bp=skew_bp,
            bid_size=size,
            ask_size=size,
        )
