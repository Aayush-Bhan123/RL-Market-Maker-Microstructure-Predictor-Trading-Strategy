"""The simulated market, the agent's view of it, and the path from training to quoting."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.lob.order_book import LimitOrderBook, Order
from src.predictor.short_term_predictor import PredictorWrapper
from src.rl.lob_env import AGENT, LOBMarketMakingEnv, OBS_SIZE, quotes_from_action
from src.strategies.base_strategy import MarketState, Quote
from src.strategies.rl_mm import RLMarketMaker

REPO = Path(__file__).resolve().parents[1]


def trained_predictor():
    rng = np.random.default_rng(0)
    predictor = PredictorWrapper("nn", input_dim=12)
    X = rng.normal(size=(200, 12))
    predictor.train(X, X[:, 0])
    return predictor


def snapshot(own=None):
    """Bids and asks of a book with other participants and, if given, the strategy's own quotes"""
    book = LimitOrderBook()
    quotes = [("buy", 249.97, 10), ("buy", 249.96, 10), ("sell", 250.03, 10), ("sell", 250.04, 10)]
    if own:
        quotes += [("buy", own.bid_price, own.bid_size), ("sell", own.ask_price, own.ask_size)]
    for i, (side, price, size) in enumerate(quotes):
        book.add_order(Order(str(i), "", side, "limit", price=price, size=size))
    return book.get_depth("buy"), book.get_depth("sell")


def play(env, action, seed=0):
    env.reset(seed=seed)
    truncated, rewards = False, []
    while not truncated:
        _, reward, _, truncated, info = env.step(np.array(action, dtype=np.float32))
        rewards.append(reward)
    return info, rewards


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("with_predictor", [False, True])
def test_the_environment_keeps_its_own_contract(with_predictor):
    kwargs = dict(use_predictor=True, predictor=trained_predictor()) if with_predictor else {}
    env = LOBMarketMakingEnv(episode_length=30, **kwargs)
    check_env(env, skip_render_check=True)
    assert env.reset()[0].shape == env.observation_space.shape == (OBS_SIZE + with_predictor,)


def test_use_predictor_needs_one():
    with pytest.raises(ValueError, match="needs a trained predictor"):
        LOBMarketMakingEnv(use_predictor=True)


def test_the_agent_is_credited_with_every_fill_the_book_recorded():
    env = LOBMarketMakingEnv(episode_length=500)
    info, _ = play(env, [-0.6, -0.6, 1.0])  # 2 ticks each side

    fills = env.lob.get_client_fills(AGENT)
    signed = [f.size if f.side == "buy" else -f.size for f in fills]
    assert len(fills) > 50
    assert info["inventory"] == sum(signed)
    assert info["cash"] == pytest.approx(-sum(q * f.price for q, f in zip(signed, fills)))
    assert info["pnl"] == pytest.approx(info["cash"] + info["inventory"] * env.market.fair_price)


def test_quoting_pays_and_the_agent_cannot_mark_itself_up():
    still = dict(episode_length=1000, volatility_ticks=0.0)
    both_sides, _ = play(LOBMarketMakingEnv(**still), [-0.6, -0.6, 1.0])
    pushing_up, _ = play(
        LOBMarketMakingEnv(**still), [-1.0, 1.0, 1.0]
    )  # took the mid from 100 to 146

    assert both_sides["pnl"] > 5
    assert pushing_up["pnl"] <= 0


@pytest.mark.parametrize("action", [[-1, -1, -1], [1, 1, 1], [0, -1, 0], [9, -9, 9]])
def test_quotes_stay_in_range_and_never_cross(action):
    bid, ask, size = quotes_from_action(np.array(action, dtype=np.float32), 100.0, 0.01)
    assert 99.9 - 1e-9 <= bid < ask <= 100.1 + 1e-9
    assert 1 <= size <= 10


def test_a_saved_predictor_gives_the_same_forecasts(tmp_path):
    predictor = trained_predictor()
    predictor.save(str(tmp_path / "p.pt"))
    x = np.linspace(-1, 1, 12)
    assert PredictorWrapper.load(str(tmp_path / "p.pt")).predict(x) == pytest.approx(
        predictor.predict(x)
    )


@pytest.mark.parametrize("extra", [[], ["--use-predictor"]], ids=["plain", "predictor"])
def test_train_save_load_and_quote(extra, tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("train_rl", REPO / "scripts" / "train_rl.py")
    train_rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_rl)
    monkeypatch.setattr(train_rl, "train_predictor", lambda: (trained_predictor(), 0.0))
    monkeypatch.setattr(train_rl, "evaluate", lambda policy, make_env: (0.0, 0.0, 0.0))
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_rl.py", "--episodes", "1", "--save-path", str(tmp_path / "agent"), *extra],
    )
    train_rl.main()

    model = str(tmp_path / "agent.zip")
    strategy = RLMarketMaker("rl", model, use_predictor=bool(extra))
    state = MarketState(mid=250.0, best_bid=None, best_ask=None, spread=None, timestamp=0.0)
    strategy.update_book_snapshot(*snapshot())
    quote = strategy.compute_quotes(state)
    assert 249.9 <= quote.bid_price < quote.ask_price <= 250.1

    # Its own resting quotes come back in the next snapshot; it must not price off them.
    seen = []
    monkeypatch.setattr(
        strategy.model,
        "predict",
        lambda obs, deterministic: (seen.append(obs) or np.zeros(3), None),
    )
    book_features = slice(0, 6)
    for own in (quote, Quote(249.97, 250.02, 4, 4)):  # the second joins the others at 249.97
        for resting, levels in ((None, snapshot()), (own, snapshot(own))):
            strategy._resting = resting
            strategy.update_book_snapshot(*levels)
            strategy.compute_quotes(state)
        np.testing.assert_allclose(seen[-2][book_features], seen[-1][book_features], rtol=1e-5)

    with pytest.raises(ValueError, match="set use_predictor="):
        RLMarketMaker("rl", model, use_predictor=not extra)
