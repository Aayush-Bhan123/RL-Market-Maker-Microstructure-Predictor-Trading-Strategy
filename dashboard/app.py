"""
Dashboard for the order book simulator and the small quant modules.

    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.analysis.pairs_trading import PairsTradingStrategy
from src.analysis.regime_detection import RegimeDetector
from src.options.pricing import BlackScholes
from src.portfolio.optimizer import PortfolioOptimizer
from src.risk.advanced_risk import CVaRCalculator, VaRCalculator

API = "http://127.0.0.1:8000"
START_SERVER = "python scripts/simulator/run_interface.py"


def call_api(method: str, path: str, **kwargs):
    """The interface's JSON answer, or None after showing what went wrong"""
    try:
        response = requests.request(method, f"{API}{path}", timeout=5, **kwargs)
    except requests.RequestException:
        st.warning(f"The trading interface is not running. Start it with `{START_SERVER}`.")
        return None
    if response.ok:
        return response.json()
    st.error(response.json().get("detail", response.text))
    return None


def order_book_page():
    st.header("Order book")
    book = call_api("GET", "/book")
    if book is None:
        return

    left, right = st.columns(2)
    left.metric("Mid", f"${book['mid']:.2f}" if book["mid"] else "n/a")
    right.metric("Spread", f"${book['spread']:.2f}" if book["spread"] else "n/a")
    for column, side, name in ((left, "bids", "Bid"), (right, "asks", "Ask")):
        levels = pd.DataFrame(book[side], columns=[name, "Size"])
        column.dataframe(
            levels.style.format({name: "{:.2f}", "Size": "{:.0f}"}),
            hide_index=True,
            use_container_width=True,
        )
    st.button("Refresh")

    st.subheader("Send an order")
    with st.form("order"):
        left, right = st.columns(2)
        client_id = left.text_input("Client", value="dashboard")
        side = left.selectbox("Side", ["buy", "sell"])
        kind = right.selectbox("Type", ["limit", "market"])
        price = right.number_input("Price (limit orders)", value=100.0, step=0.01)
        size = right.number_input("Size", value=10, min_value=1)
        if st.form_submit_button("Send"):
            order = {"client_id": client_id, "side": side, "type": kind, "size": int(size)}
            if kind == "limit":
                order["price"] = float(price)
            answer = call_api("POST", "/order", json=order)
            if answer:
                st.success(f"Order {answer['order_id']}: {answer['status']}")

    st.subheader("Position and P&L")
    risk = call_api("GET", f"/risk/{st.text_input('Client to show', value='dashboard')}")
    if risk:
        columns = st.columns(4)
        columns[0].metric("Position", risk["position"])
        columns[1].metric("Realized P&L", f"${risk['realized_pnl']:.2f}")
        columns[2].metric("Unrealized P&L", f"${risk['unrealized_pnl']:.2f}")
        columns[3].metric("Blocked by a risk limit", "yes" if risk["is_blocked"] else "no")


def market_makers_page():
    st.header("Market makers")
    st.write(
        "Pick a strategy and run the command in a terminal, next to the interface "
        f"(`{START_SERVER}`)."
    )
    kinds = {
        "symmetric": "Quotes a fixed distance either side of the mid.",
        "inventory_skew": "Moves both quotes to work off its inventory.",
        "adaptive": "Widens its quotes when prices move more.",
        "rl": "Quotes with an agent trained by `python scripts/simulator/train_rl.py`.",
    }
    left, right = st.columns(2)
    kind = left.selectbox("Strategy", list(kinds))
    client_id = right.text_input("Client", value="mm_1")
    st.write(kinds[kind])

    command = f"python scripts/simulator/run_strategy.py --strategy {kind} --client-id {client_id}"
    if kind == "rl":
        models = sorted(path.name for path in (REPO / "models").glob("*.zip"))
        if not models:
            st.info("No trained agent in `models/` yet. Training takes about 12 minutes:")
            st.code(
                "python scripts/simulator/train_rl.py --episodes 1000 --save-path models/rl_mm_agent"
            )
            return
        command += f" --model-path models/{left.selectbox('Agent', models)}"
    else:
        half_spread = left.number_input("Half spread ($)", value=0.02, min_value=0.01, step=0.01)
        size = right.number_input("Quote size", value=1, min_value=1, max_value=50)
        command += f" --half-spread {half_spread:.2f} --quote-size {size}"
    st.code(command)


def options_page():
    st.header("Black-Scholes prices and Greeks")
    left, right = st.columns(2)
    spot = left.number_input("Spot", value=100.0, min_value=0.01, step=1.0)
    strike = left.number_input("Strike", value=100.0, min_value=0.01, step=1.0)
    days = left.number_input("Days to expiry", value=30, min_value=1)
    kind = right.selectbox("Type", ["call", "put"])
    volatility = right.number_input("Volatility", value=0.20, min_value=0.01, step=0.01)
    rate = right.number_input("Risk-free rate", value=0.05, step=0.01)
    market = (strike, days / 365, rate, volatility, kind)

    columns = st.columns(3)
    for i, (name, value) in enumerate(BlackScholes.all_greeks(spot, *market).items()):
        columns[i % 3].metric(name.capitalize(), f"{value:.4f}")
    st.caption("Theta is per year. Vega and rho are per 1.00 of volatility or rate.")

    spots = np.linspace(spot * 0.8, spot * 1.2, 50)
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Price", "Delta"))
    figure.add_scatter(x=spots, y=[BlackScholes.price(s, *market) for s in spots], row=1, col=1)
    figure.add_scatter(x=spots, y=[BlackScholes.delta(s, *market) for s in spots], row=1, col=2)
    figure.update_layout(showlegend=False)
    figure.update_xaxes(title="Spot")
    st.plotly_chart(figure, use_container_width=True)


def value_at_risk_page():
    st.header("Value at risk")
    st.caption("A year of simulated daily returns: mean 0.1%, standard deviation 2%.")
    returns = np.random.default_rng(42).normal(0.001, 0.02, 252)
    confidence = st.selectbox("Confidence", [0.90, 0.95, 0.99], index=1)

    figures = VaRCalculator.calculate_all_methods(returns, confidence)
    figures["expected shortfall"] = CVaRCalculator.calculate(returns, confidence)
    for column, (name, value) in zip(st.columns(4), figures.items()):
        column.metric(name.replace("_", " ").capitalize(), f"{value:.2%}")

    figure = go.Figure(go.Histogram(x=returns, nbinsx=50))
    figure.add_vline(x=-figures["historical"], line_dash="dash", annotation_text="Historical VaR")
    figure.update_layout(xaxis_title="Daily return", yaxis_title="Days")
    st.plotly_chart(figure, use_container_width=True)


def pairs_page():
    st.header("Cointegrated pairs")
    st.caption("Two simulated price series, the second following the first with noise.")
    rng = np.random.default_rng(42)
    first = 100 + np.cumsum(rng.normal(0, 0.5, 252))
    prices = pd.DataFrame(
        {"A": first, "B": first + rng.normal(0, 0.2, 252)},
        index=pd.date_range("2023-01-01", periods=252),
    )
    strategy = PairsTradingStrategy()
    found = strategy.find_cointegrated_pairs(prices)
    if not found:
        st.warning("No cointegrated pair found.")
        return

    pair = found[0]
    columns = st.columns(4)
    columns[0].metric("Hedge ratio", f"{pair.hedge_ratio:.3f}")
    columns[1].metric("Cointegration p-value", f"{pair.cointegration_pvalue:.4f}")
    columns[2].metric("Half-life", f"{pair.half_life:.1f} days")
    columns[3].metric("Spread standard deviation", f"{pair.spread_std:.3f}")

    zscores = [
        strategy.calculate_zscore(strategy.calculate_spread(p1, p2, pair), pair)
        for p1, p2 in zip(prices[pair.symbol1], prices[pair.symbol2])
    ]
    figure = make_subplots(
        rows=2, cols=1, shared_xaxes=True, subplot_titles=("Prices", "Spread z-score")
    )
    for symbol in prices:
        figure.add_scatter(x=prices.index, y=prices[symbol], name=symbol, row=1, col=1)
    figure.add_scatter(x=prices.index, y=zscores, name="z-score", row=2, col=1)
    for level in (-2, 2):
        figure.add_hline(y=level, line_dash="dash", row=2, col=1)
    figure.update_layout(height=600)
    st.plotly_chart(figure, use_container_width=True)


def portfolio_page():
    st.header("Portfolio weights")
    st.caption("Assets with the same correlation to each other. Weights are between 0 and 100%.")
    count = int(st.number_input("Assets", value=3, min_value=2, max_value=6))
    correlation = st.slider("Correlation", 0.0, 0.9, 0.3)
    returns, risks = [], []
    for i in range(count):
        left, right = st.columns(2)
        returns.append(
            left.number_input(f"Asset {i + 1} expected return", value=0.06 + 0.02 * i, step=0.01)
        )
        risks.append(
            right.number_input(
                f"Asset {i + 1} volatility", value=0.10 + 0.05 * i, min_value=0.01, step=0.01
            )
        )

    returns, risks = np.array(returns), np.array(risks)
    correlations = np.full((count, count), correlation) + (1 - correlation) * np.eye(count)
    covariance = np.outer(risks, risks) * correlations
    portfolios = {
        "Mean-variance": PortfolioOptimizer.mean_variance_optimize(returns, covariance),
        "Minimum variance": PortfolioOptimizer.min_variance_optimize(covariance),
        "Risk parity": PortfolioOptimizer.risk_parity_optimize(covariance),
    }
    rows, figure = {}, go.Figure()
    for name, weights in portfolios.items():
        metrics = PortfolioOptimizer.calculate_portfolio_metrics(weights, returns, covariance)
        rows[name] = {
            "Expected return": metrics["expected_return"],
            "Volatility": metrics["volatility"],
        }
        figure.add_bar(x=[f"Asset {i + 1}" for i in range(count)], y=weights, name=name)
    st.dataframe(pd.DataFrame(rows).T.style.format("{:.1%}"), use_container_width=True)
    figure.update_layout(yaxis_tickformat=".0%", yaxis_title="Weight")
    st.plotly_chart(figure, use_container_width=True)


def regimes_page():
    st.header("Market regimes")
    st.caption("Classifies a simulated random walk by its volatility, trend and direction.")
    seed = int(st.number_input("Random walk number", value=42, min_value=0))
    prices = 100 + np.cumsum(np.random.default_rng(seed).normal(0, 0.5, 100))
    detector = RegimeDetector()
    for i, price in enumerate(prices):
        detector.add_observation(price, i)
    result = detector.get_regime_recommendation()

    for column, name in zip(st.columns(3), ("volatility", "trend", "direction")):
        regime = result["regimes"][name]
        column.metric(name.capitalize(), regime["regime"].replace("_", " "))
        column.caption(f"Confidence {regime['confidence']:.0%}")
    for line in result["recommendations"]:
        st.write(f"- {line}")
    figure = go.Figure(go.Scatter(y=prices))
    figure.update_layout(xaxis_title="Step", yaxis_title="Price")
    st.plotly_chart(figure, use_container_width=True)


PAGES = {
    "Order book": order_book_page,
    "Market makers": market_makers_page,
    "Options": options_page,
    "Value at risk": value_at_risk_page,
    "Pairs": pairs_page,
    "Portfolio": portfolio_page,
    "Regimes": regimes_page,
}

st.set_page_config(page_title="Order book simulator", layout="wide")
PAGES[st.sidebar.radio("Page", list(PAGES))]()
