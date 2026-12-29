"""
Rates trading & market-making toolkit.

Modules:
  bond_math        - pricing, yield, DV01, duration, convexity
  instruments      - Treasury cash bonds and CME futures (TU/FV/TY/ZN/US/ZB/UB)
  ctd              - cheapest-to-deliver: gross/net basis, implied repo
  repo             - repo curve, forward price, carry
  dv01_hedge       - DV01 hedge ratios (cash / swap / futures)
  fair_value       - Bayesian fair-value engine + inventory-skew quoting
  risk_framework   - 5-layer real-time risk (limits -> DV01 -> VaR -> covar -> kill)
  backtest         - MM backtest reporting realized Sharpe
"""

from .backtest import (
    BacktestResult,
    FuturesBacktestResult,
    run_backtest,
    run_price_backtest,
    simulate_yield_path,
)
from .bond_math import (
    BondQuote,
    convexity,
    dv01,
    modified_duration,
    price_from_yield,
    yield_from_price,
)
from .ctd import (
    BasisResult,
    compute_basis,
    identify_ctd,
    implied_repo_rate,
    rank_basket,
)
from .dv01_hedge import (
    HedgeReport,
    Position,
    build_hedge,
    future_dv01_per_contract,
    hedge_contracts,
    swap_dv01,
)
from .fair_value import BayesianFairValue, RatesQuote
from .futures_data import (
    FuturesSeries,
    available_symbols,
    load_futures,
)
from .instruments import TreasuryBond, TreasuryFuture, make_future
from .repo import RepoCurve, forward_price, net_carry
from .risk_framework import (
    BookLine,
    RatesRiskFramework,
    RiskLimits,
    correlation_to_covariance,
)

__all__ = [
    "BondQuote",
    "price_from_yield",
    "yield_from_price",
    "dv01",
    "modified_duration",
    "convexity",
    "TreasuryBond",
    "TreasuryFuture",
    "make_future",
    "BasisResult",
    "compute_basis",
    "identify_ctd",
    "implied_repo_rate",
    "rank_basket",
    "RepoCurve",
    "forward_price",
    "net_carry",
    "HedgeReport",
    "Position",
    "build_hedge",
    "future_dv01_per_contract",
    "hedge_contracts",
    "swap_dv01",
    "BayesianFairValue",
    "RatesQuote",
    "BookLine",
    "RatesRiskFramework",
    "RiskLimits",
    "correlation_to_covariance",
    "BacktestResult",
    "FuturesBacktestResult",
    "run_backtest",
    "run_price_backtest",
    "simulate_yield_path",
    "FuturesSeries",
    "available_symbols",
    "load_futures",
]
