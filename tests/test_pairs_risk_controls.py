from src.analysis.pairs_trading import Pair, PairsTradingStrategy
from src.live.guardrails import GuardrailConfig, TradingGuardrails
from src.live.rl_signal import PairsSignalEnv

import numpy as np


def test_long_spread_pnl_matches_spread_change():
    pair = Pair("P1", "P2", 0.5, 0.01, 5.0, 0.0, 1.0)
    strategy = PairsTradingStrategy()

    entry_spread = strategy.calculate_spread(100.0, 200.0, pair)
    current_spread = strategy.calculate_spread(102.0, 202.0, pair)
    pnl = strategy.calculate_pnl(
        100.0, 200.0, 102.0, 202.0, pair, side="long"
    )

    assert current_spread - entry_spread == pnl == 1.0


def test_max_holding_period_triggers_at_limit():
    guardrails = TradingGuardrails(GuardrailConfig(max_holding_days=7))

    assert guardrails.max_holding_period_hit("2026-08-24", "2026-08-30") is None
    reason = guardrails.max_holding_period_hit("2026-08-24", "2026-08-31")

    assert reason == "max-hold: 7d >= 7d (opened 2026-08-24)"


def test_rl_action_mapping_matches_public_signal_contract():
    prices1 = np.linspace(100.0, 103.0, 80)
    prices2 = np.linspace(50.0, 51.0, 80)
    env = PairsSignalEnv(
        prices1,
        prices2,
        hedge_ratio=0.5,
        episode_length=10,
        train_mode=False,
    )

    env.reset()
    env.step(1)
    assert env._position == 1
    env.step(2)
    assert env._position == -1
    env.step(0)
    assert env._position == 0