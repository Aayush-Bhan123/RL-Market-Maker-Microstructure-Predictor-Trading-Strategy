"""
RL-based signal generator for live pairs trading.

Trains a PPO model on the recent price history of a pair, then uses the model's
action to generate trade signals. This adapts to market regime rather than using
fixed z-score thresholds.

The observation space uses daily-bar features that are available from Alpaca:
  - spread z-score (multiple windows)
  - spread momentum
  - spread volatility
  - half-life estimate
  - current position (inventory)
  - recent spread returns

The action space is Discrete(3): {0=flat, 1=long_spread, 2=short_spread}
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from src.analysis.pairs_trading import SPREAD_CONVENTION

# Directory where trained PPO models are cached between sessions.
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models", "rl")


class PairsSignalEnv(gym.Env):
    """Simple daily-bar pairs environment for training an RL signal model."""

    def __init__(
        self,
        prices1: np.ndarray,
        prices2: np.ndarray,
        hedge_ratio: float = 1.0,
        spread_mean: float = 0.0,
        spread_std: float = 1.0,
        episode_length: int = 60,
        initial_capital: float = 1000.0,
        transaction_cost_bps: float = 5.0,
        train_mode: bool = True,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.prices1 = prices1.astype(np.float64)
        self.prices2 = prices2.astype(np.float64)
        self.hedge_ratio = hedge_ratio
        self.spread_mean = spread_mean
        self.spread_std = max(spread_std, 1e-8)
        self.episode_length = episode_length
        self.initial_capital = initial_capital
        self.tc_bps = transaction_cost_bps
        self.train_mode = train_mode
        self.rng = np.random.default_rng(seed)

        # Spread series
        self.spread = self.prices1 - self.hedge_ratio * self.prices2
        self.n = len(self.spread)

        # Action: 0=flat, 1=long spread, 2=short spread
        self.action_space = spaces.Discrete(3)

        # Obs: z_20, z_60, spread_mom_5, spread_vol_20, half_life_norm, position, ret_path(5)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32)

        self._t = 0
        self._start = 0
        self._position = 0  # -1, 0, +1
        self._entry_spread = 0.0

    def _compute_obs(self) -> np.ndarray:
        t = self._t
        spread = self.spread

        # Z-scores at different windows
        def z(window):
            if t < window:
                return 0.0
            w = spread[t - window : t]
            std = float(np.std(w, ddof=1))
            if std < 1e-10:
                return 0.0
            return float((spread[t] - np.mean(w)) / std)

        z20 = z(20)
        z60 = z(60)

        # Spread momentum (5-day return)
        if t >= 5:
            mom5 = float(spread[t] - spread[t - 5]) / self.spread_std
        else:
            mom5 = 0.0

        # Spread volatility (20-day)
        if t >= 20:
            vol20 = float(np.std(spread[t - 20 : t], ddof=1)) / self.spread_std
        else:
            vol20 = 1.0

        # Half-life estimate
        if t >= 30:
            window = spread[t - 30 : t]
            y = np.diff(window)
            x = window[:-1] - np.mean(window[:-1])
            denom = np.dot(x, x)
            if denom > 1e-12:
                beta = float(np.dot(x, y) / denom)
                hl = -np.log(2) / beta if beta < 0 else 10.0
                hl_norm = min(hl / 60.0, 2.0)
            else:
                hl_norm = 2.0
        else:
            hl_norm = 1.0

        # Position
        pos = float(self._position)

        # Recent spread returns (5 days)
        ret_path = np.zeros(5, dtype=np.float32)
        for i in range(5):
            idx = t - 5 + i
            if idx >= 1 and idx <= t:
                ret_path[i] = (spread[idx] - spread[idx - 1]) / self.spread_std

        obs = np.array([z20, z60, mom5, vol20, hl_norm, pos] + ret_path.tolist(), dtype=np.float32)
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.train_mode:
            max_start = max(0, self.n - self.episode_length - 60)
            self._start = self.rng.integers(60, max(61, max_start + 60))
        else:
            self._start = 60  # start after warmup
        self._t = self._start
        self._position = 0
        self._entry_spread = 0.0
        return self._compute_obs(), {}

    def step(self, action: int):
        old_pos = self._position
        new_pos = {0: 0, 1: 1, 2: -1}[int(action)]

        # P&L from holding
        spread_change = self.spread[self._t] - self.spread[self._t - 1] if self._t > 0 else 0.0
        pnl = old_pos * spread_change

        # Dollar PnL scaling
        avg_leg = (self.prices1[self._t] + abs(self.hedge_ratio) * self.prices2[self._t]) / 2.0
        dollar_pnl = pnl * (self.initial_capital / max(avg_leg, 1e-6))

        # Transaction cost if position changed
        tc = 0.0
        if new_pos != old_pos:
            tc = self.tc_bps * 1e-4 * self.initial_capital * abs(new_pos - old_pos)

        reward = dollar_pnl - tc

        self._position = new_pos
        self._t += 1

        end_idx = self._start + self.episode_length
        done = self._t >= min(end_idx, self.n - 1)

        return self._compute_obs(), float(reward), done, False, {"dollar_pnl": dollar_pnl, "tc": tc}


def train_rl_signal_model(
    prices1: np.ndarray,
    prices2: np.ndarray,
    hedge_ratio: float,
    spread_mean: float,
    spread_std: float,
    timesteps: int = 50_000,
    seed: int = 42,
):
    """Train a PPO model on the given price history and return it."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    def make_env():
        return PairsSignalEnv(
            prices1=prices1,
            prices2=prices2,
            hedge_ratio=hedge_ratio,
            spread_mean=spread_mean,
            spread_std=spread_std,
            episode_length=min(120, len(prices1) - 70),
            initial_capital=1000.0,
            transaction_cost_bps=5.0,
            train_mode=True,
            seed=seed,
        )

    vec = DummyVecEnv([make_env for _ in range(4)])
    model = PPO(
        "MlpPolicy",
        vec,
        verbose=0,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        seed=seed,
    )
    model.learn(total_timesteps=timesteps)
    return model


def _model_paths(pair_key: str, slot: Optional[str] = None) -> Tuple[str, str]:
    """Return (model_zip_path, meta_json_path) for a pair like 'NVDA_AMD'.

    When ``slot`` is given (e.g. "daily" / "intraday"), it is inserted into the
    filename so several models can coexist for one pair (multi-timeframe RL):
    ``NVDA_AMD.daily.zip`` and ``NVDA_AMD.intraday.zip``. ``slot=None`` preserves
    the original single-model filenames for backward compatibility.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    safe = pair_key.replace("/", "_")
    suffix = f".{slot}" if slot else ""
    return (
        os.path.join(MODEL_DIR, f"{safe}{suffix}.zip"),
        os.path.join(MODEL_DIR, f"{safe}{suffix}.meta.json"),
    )


def save_rl_model(
    model, pair_key: str, meta: Optional[dict] = None, slot: Optional[str] = None
) -> str:
    """Persist a trained PPO model + metadata so it can be reused next session."""
    model_path, meta_path = _model_paths(pair_key, slot)
    model.save(model_path)
    meta = {**(meta or {}), "spread_convention": SPREAD_CONVENTION}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return model_path


def load_rl_model(pair_key: str, max_age_days: Optional[float] = None, slot: Optional[str] = None):
    """
    Load a cached PPO model for a pair if present (and fresh enough).

    Returns (model, meta) or (None, None) if no usable cache exists.
    """
    model_path, meta_path = _model_paths(pair_key, slot)
    if not os.path.exists(model_path):
        return None, None

    if max_age_days is not None:
        import time as _time

        age_days = (_time.time() - os.path.getmtime(model_path)) / 86400.0
        if age_days > max_age_days:
            return None, None

    from stable_baselines3 import PPO

    model = PPO.load(model_path)
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    if meta.get("spread_convention") != SPREAD_CONVENTION:
        return None, None
    return model, meta


def get_rl_signal(
    model,
    prices1: np.ndarray,
    prices2: np.ndarray,
    hedge_ratio: float,
    spread_mean: float,
    spread_std: float,
) -> str:
    """
    Run the trained model on the full price history to get the current signal.
    Returns "long", "short", or "hold".
    """
    env = PairsSignalEnv(
        prices1=prices1,
        prices2=prices2,
        hedge_ratio=hedge_ratio,
        spread_mean=spread_mean,
        spread_std=spread_std,
        episode_length=len(prices1) - 61,
        initial_capital=1000.0,
        transaction_cost_bps=5.0,
        train_mode=False,
    )
    obs, _ = env.reset()
    done = False

    # Step through all history, so the position in the observation is the model's own
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(action)

    # The loop ends on reaching the newest bar, before the model has acted on it. That bar
    # is the current decision: today's live price in the daily model.
    action, _ = model.predict(obs, deterministic=True)
    return {1: "long", 2: "short"}.get(int(action), "hold")
