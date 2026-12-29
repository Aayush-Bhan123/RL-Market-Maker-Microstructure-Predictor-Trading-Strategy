"""
End-to-end demo of the rates desk stack:
  1. CTD identification across a TY (10y) deliverable basket
  2. DV01 hedge of a swap book with TY futures
  3. Bayesian fair-value + inventory-skew quoting
  4. 5-layer risk framework gate
  5. MM backtest reporting a realized Sharpe

Run:  python scripts/research/rates_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.rates import (
    BayesianFairValue,
    BookLine,
    Position,
    RatesRiskFramework,
    RiskLimits,
    TreasuryBond,
    build_hedge,
    correlation_to_covariance,
    make_future,
    rank_basket,
    run_backtest,
    swap_dv01,
)
from src.rates.repo import RepoCurve


def section(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def demo_ctd() -> None:
    section("1. CTD identification  -  TY (10y) basket")
    future = make_future("TY", price=110.5)
    # A small deliverable basket (coupon, maturity, price).
    future.add_deliverable(TreasuryBond("T 4.0 2035", 0.040, 9.6, 96.20, 40, 182))
    future.add_deliverable(TreasuryBond("T 4.25 2035", 0.0425, 9.7, 98.05, 55, 182))
    future.add_deliverable(TreasuryBond("T 3.875 2034", 0.03875, 9.2, 94.75, 30, 182))
    future.add_deliverable(TreasuryBond("T 4.5 2036", 0.045, 10.1, 100.60, 70, 182))

    curve = RepoCurve()
    repo = curve.rate(60)
    ranked = rank_basket(future, repo_rate=repo, days_to_delivery=60)
    print(f"repo (60d): {repo * 100:.3f}%   futures: {future.price}")
    print(f"{'bond':<16}{'CF':>8}{'gross':>10}{'net':>10}{'impl repo':>12}")
    for r in ranked:
        print(
            f"{r.bond.name:<16}{r.conversion_factor:>8.4f}"
            f"{r.gross_basis:>10.4f}{r.net_basis:>10.4f}{r.implied_repo * 100:>11.3f}%"
        )
    print(f"--> CTD: {ranked[0].bond.name}  (highest implied repo)")
    return future, repo


def demo_hedge(future, repo) -> None:
    section("2. DV01 hedge  -  receive-fixed 10y swap, hedged with TY")
    # Receive-fixed $100mm 10y swap ~ long duration.
    swap = Position("USD 10y IRS recv", dv01=swap_dv01(100_000_000, mod_duration=8.4))
    report = build_hedge([swap], future, repo_rate=repo, days_to_delivery=60)
    print(f"book DV01:            ${report.book_dv01:,.0f} / bp")
    print(f"TY DV01 / contract:  ${report.future_dv01_per_contract:,.2f} / bp")
    print(
        f"hedge:               {report.rounded_contracts} contracts (raw {report.contracts:,.1f})"
    )
    print(f"residual DV01:       ${report.residual_dv01:,.0f} / bp")


def demo_quote() -> None:
    section("3. Bayesian fair-value + inventory-skew quote")
    engine = BayesianFairValue(coupon=0.04, years_to_maturity=9.5, prior_yield=0.0425)
    for obs in (0.0430, 0.0428, 0.0426):
        engine.update(obs)
    flat = engine.quote(half_spread_bp=0.75, inventory_dv01=0.0, inventory_skew_bp_per_dv01=2e-4)
    long_ = engine.quote(
        half_spread_bp=0.75, inventory_dv01=15_000.0, inventory_skew_bp_per_dv01=2e-4
    )
    print(f"fair yield: {engine.state.mean_yield * 100:.4f}%  fair price: {flat.fair_price}")
    print(f"flat inv :  bid {flat.bid_price}  ask {flat.ask_price}  skew {flat.skew_bp:+.2f}bp")
    print(f"long inv :  bid {long_.bid_price}  ask {long_.ask_price}  skew {long_.skew_bp:+.2f}bp")
    print("   (long duration -> quotes skewed down to shed risk)")


def demo_risk() -> None:
    section("4. Five-layer risk gate")
    buckets = ["2y", "5y", "10y", "30y"]
    vols = np.array([3.0, 4.5, 6.0, 7.5])  # daily bp vol per tenor
    corr = np.array(
        [
            [1.00, 0.92, 0.85, 0.78],
            [0.92, 1.00, 0.95, 0.88],
            [0.85, 0.95, 1.00, 0.94],
            [0.78, 0.88, 0.94, 1.00],
        ]
    )
    cov = correlation_to_covariance(vols, corr)

    # Desk-scale limits so the balanced book passes and breaches are illustrative.
    rf = RatesRiskFramework(
        RiskLimits(
            max_gross_notional=500_000_000,
            max_instrument_notional=200_000_000,
        )
    )
    book = [
        BookLine("10y swap", "10y", dv01=18_000, notional=100_000_000),
        BookLine("TY hedge", "10y", dv01=-8_000, notional=40_000_000),
        BookLine("30y bond", "30y", dv01=6_000, notional=15_000_000),
    ]
    ok, reason = rf.check_order(book, cov, buckets)
    print(f"within-limits book: ok={ok} reason={reason}")

    heavy = book + [BookLine("30y add", "30y", dv01=40_000, notional=30_000_000)]
    ok, reason = rf.check_order(heavy, cov, buckets)
    print(f"oversized book:     ok={ok} reason={reason}")

    rf.mark_pnl(-600_000)
    ok, reason = rf.check_order(book, cov, buckets)
    print(f"after -600k loss:   ok={ok} reason={reason}")


def demo_backtest() -> None:
    section("5. Market-making backtest (simulated 10y path)")
    res = run_backtest()
    print(res.summary())
    print("   NOTE: simulated path. Swap in real ZN/MES tick parquet via the")
    print("   `yields=` argument to get a data-grounded number.")


def main() -> None:
    future, repo = demo_ctd()
    demo_hedge(future, repo)
    demo_quote()
    demo_risk()
    demo_backtest()
    print()


if __name__ == "__main__":
    main()
