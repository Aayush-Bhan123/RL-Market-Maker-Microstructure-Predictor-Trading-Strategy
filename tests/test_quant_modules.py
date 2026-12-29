"""The small quant modules: options, value at risk, portfolio weights and regimes."""

import numpy as np
import pytest

from src.analysis.regime_detection import RegimeDetector
from src.options.delta_hedging import DeltaHedger
from src.options.pricing import BlackScholes, Option
from src.options.volatility_surface import VolatilitySurface
from src.portfolio.optimizer import PortfolioOptimizer
from src.risk.advanced_risk import CVaRCalculator, VaRCalculator

SPOT, STRIKE, YEARS, RATE, VOL = 105.0, 100.0, 0.25, 0.03, 0.22


def test_put_call_parity():
    call, put = (
        BlackScholes.price(SPOT, STRIKE, YEARS, RATE, VOL, kind) for kind in ("call", "put")
    )
    assert call - put == pytest.approx(SPOT - STRIKE * np.exp(-RATE * YEARS))


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    def price(spot=SPOT, years=YEARS, rate=RATE, vol=VOL):
        return BlackScholes.price(spot, STRIKE, years, rate, vol, kind)

    greeks, h = BlackScholes.all_greeks(SPOT, STRIKE, YEARS, RATE, VOL, kind), 1e-4
    assert greeks["delta"] == pytest.approx(
        (price(spot=SPOT + h) - price(spot=SPOT - h)) / (2 * h), rel=1e-5
    )
    assert greeks["vega"] == pytest.approx(
        (price(vol=VOL + h) - price(vol=VOL - h)) / (2 * h), rel=1e-5
    )
    assert greeks["rho"] == pytest.approx(
        (price(rate=RATE + h) - price(rate=RATE - h)) / (2 * h), rel=1e-5
    )
    assert greeks["theta"] == pytest.approx(
        -(price(years=YEARS + h) - price(years=YEARS - h)) / (2 * h), rel=1e-5
    )
    up, down = price(spot=SPOT + 0.01), price(spot=SPOT - 0.01)
    assert greeks["gamma"] == pytest.approx((up - 2 * price() + down) / 0.01**2, rel=1e-3)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_volatility_recovers_the_volatility_that_priced_the_option(kind):
    price = BlackScholes.price(SPOT, STRIKE, YEARS, RATE, 0.37, kind)
    implied = VolatilitySurface().calculate_implied_vol_from_price(
        price, SPOT, STRIKE, YEARS, RATE, kind
    )
    assert implied == pytest.approx(0.37, abs=1e-3)


def test_the_volatility_surface_interpolates_and_survives_a_single_point():
    surface = VolatilitySurface()
    surface.add_data_point(100, 0.25, 0.2)
    assert surface.get_implied_vol(110, 0.5) == 0.2
    for strike, years, vol in [(120, 0.25, 0.3), (100, 0.75, 0.24), (120, 0.75, 0.34)]:
        surface.add_data_point(strike, years, vol)
    assert surface.get_implied_vol(110, 0.25) == pytest.approx(0.25)


def test_a_hedged_position_has_no_delta():
    hedger = DeltaHedger("XYZ")
    hedger.add_option_position(Option("call", STRIKE, YEARS, "call", SPOT, VOL), 10)
    hedger.add_option_position(Option("put", STRIKE, YEARS, "put", SPOT, VOL), -4)
    hedge = hedger.update_hedge(98.0)
    hedger.apply_hedge(hedge["hedge_delta"])
    assert hedger.total_delta() + hedger.underlying_position == pytest.approx(0)
    assert hedger.update_hedge(98.0)["shares"] == pytest.approx(0)


def test_value_at_risk_and_expected_shortfall():
    returns = np.arange(-50, 51) / 1000  # -5.0% to +5.0% in steps of 0.1%
    assert VaRCalculator.historical_var(returns, 0.95) == pytest.approx(0.045)
    assert CVaRCalculator.calculate(returns, 0.95) == pytest.approx(0.0475)

    normal = np.random.default_rng(0).normal(0, 0.01, 100_000)
    assert VaRCalculator.parametric_var(normal, 0.95) == pytest.approx(0.01645, rel=0.02)
    assert VaRCalculator.monte_carlo_var(normal, 0.95, n_simulations=100_000) == pytest.approx(
        0.01645, rel=0.03
    )


def test_risk_parity_gives_every_asset_the_same_share_of_the_risk():
    covariance = np.array([[0.04, 0.02, 0.01], [0.02, 0.05, 0.015], [0.01, 0.015, 0.03]])
    weights = PortfolioOptimizer.risk_parity_optimize(covariance)
    shares = weights * (covariance @ weights) / (weights @ covariance @ weights)
    assert weights.sum() == pytest.approx(1)
    assert shares == pytest.approx(
        [1 / 3] * 3, abs=1e-4
    )  # it used to put nothing in the third asset

    uncorrelated = PortfolioOptimizer.risk_parity_optimize(np.diag([0.2, 0.1]) ** 2)
    assert uncorrelated == pytest.approx([1 / 3, 2 / 3], abs=1e-4)


def test_minimum_variance_and_mean_variance():
    covariance = np.diag([0.04, 0.01])
    assert PortfolioOptimizer.min_variance_optimize(covariance) == pytest.approx(
        [0.2, 0.8], abs=1e-3
    )
    greedy = PortfolioOptimizer.mean_variance_optimize(
        np.array([0.1, 0.05]), covariance, risk_aversion=0.0
    )
    assert greedy == pytest.approx([1, 0], abs=1e-6)


@pytest.mark.parametrize("step, regime", [(0.5, "bull"), (-0.5, "bear")])
def test_a_steady_move_has_a_direction(step, regime):
    detector = RegimeDetector()
    noise = np.random.default_rng(0).normal(0, 0.1, 60)
    for i in range(60):
        detector.add_observation(100 + step * i + noise[i], i)
    assert detector.detect_direction_regime()["regime"] == regime
