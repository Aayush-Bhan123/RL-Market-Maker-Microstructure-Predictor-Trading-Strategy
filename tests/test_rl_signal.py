"""The pairs bot's RL signal must be the model's decision on the newest bar.

Until 2026-12-28 the loop stopped one bar early: the daily model decided from yesterday's
close all day, whatever the live price did.
"""

import numpy as np
import pytest

from src.live.rl_signal import get_rl_signal

N = 252


class Model:
    """Buys a spread below its 20-bar mean, sells one above it; remembers what it saw."""

    def __init__(self):
        self.seen = []

    def predict(self, obs, deterministic=True):
        self.seen.append(obs.copy())
        z20 = obs[0]
        return np.array(1 if z20 < -2 else 2 if z20 > 2 else 0), None


def prices(last_move):
    rng = np.random.default_rng(0)
    leg2 = 100 + rng.normal(0, 0.1, N).cumsum()
    leg1 = leg2 + rng.normal(0, 0.1, N)
    leg1[-1] = leg2[-1] + last_move
    return leg1, leg2


def signal(model, last_move):
    leg1, leg2 = prices(last_move)
    spread = leg1 - leg2
    return get_rl_signal(model, leg1, leg2, 1.0, float(spread.mean()), float(spread.std()))


@pytest.mark.parametrize("last_move, expected", [(-5.0, "long"), (5.0, "short"), (0.0, "hold")])
def test_the_signal_follows_the_newest_bar(last_move, expected):
    assert signal(Model(), last_move) == expected


def test_the_model_sees_every_bar_after_warm_up_once():
    model = Model()
    signal(model, 5.0)
    leg1, leg2 = prices(5.0)
    spread = leg1 - leg2

    assert len(model.seen) == N - 60
    last = model.seen[-1]
    window = spread[-21:-1]
    assert last[0] == pytest.approx((spread[-1] - window.mean()) / window.std(ddof=1), rel=1e-5)
