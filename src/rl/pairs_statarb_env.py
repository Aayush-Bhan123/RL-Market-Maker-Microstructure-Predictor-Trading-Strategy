"""
Stat-arb pairs RL environment for market making on cointegrated pairs.

The agent market-makes on the *spread* between two cointegrated symbols.

State:
  - spread z-score (rolling)
  - microstructure features for both legs
  - net spread inventory
  - recent spread returns

Action (continuous, 3-dim):
  - quote width in z-score units (how far from fair spread to quote)
  - skew [-1, 1] (lean quotes toward long or short spread)
  - size multiplier

Reward:
  spread PnL - unhedged_exposure_penalty - transaction_costs

Fill model:
  Spread = leg2 - beta * leg1
  If spread_next <= spread_bid → buy-spread fill (buy leg2, sell leg1*beta)
  If spread_next >= spread_ask → sell-spread fill (sell leg2, buy leg1*beta)
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


def _rolling_zscore(series: np.ndarray, window: int) -> float:
    """Z-score of last value relative to rolling window."""
    if len(series) < max(2, window):
        return 0.0
    w = series[-window:]
    std = float(np.std(w, ddof=1))
    if std < 1e-12:
        return 0.0
    return float((w[-1] - np.mean(w)) / std)


def _half_life(spread: np.ndarray) -> float:
    """Estimate mean-reversion half-life via OLS on lagged spread."""
    if len(spread) < 20:
        return np.inf
    y = np.diff(spread)
    x = spread[:-1]
    x = x - np.mean(x)
    if np.std(x) < 1e-12:
        return np.inf
    beta = float(np.dot(x, y) / np.dot(x, x))
    if beta >= 0:
        return np.inf
    return max(1.0, -np.log(2) / beta)


class PairsStatArbEnv(gym.Env):
    """
    Stat-arb market-making on a cointegrated pair spread.

    The agent quotes a bid/ask on the spread and captures mean-reversion PnL.
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        leg1_df: pd.DataFrame,  # DataFrame for symbol 1 (must have mid, high, low, close, features)
        leg2_df: pd.DataFrame,  # DataFrame for symbol 2
        feature_cols: List[str],
        hedge_ratio: float = 1.0,  # leg2 = beta * leg1 + alpha
        zscore_window: int = 60,  # rolling window for z-score
        path_len: int = 10,
        episode_length: int = 390,
        train_mode: bool = True,
        # Action bounds
        width_z_min: float = 0.1,  # min quote width in z-score units
        width_z_max: float = 3.0,  # max quote width
        size_min: float = 0.1,
        size_max: float = 1.0,
        # Cost / penalty
        transaction_cost_bps: float = 1.0,
        unhedged_penalty: float = 0.001,
        inv_penalty: float = 0.0001,
        # Risk
        inventory_max: float = 5.0,
        regime_gate: bool = True,  # only trade when spread is mean-reverting
        regime_halflife_max: float = 120.0,  # max half-life to allow trading
        # Initial capital for dollar PnL
        initial_capital: float = 1000.0,
        seed: Optional[int] = None,
    ):
        super().__init__()

        # Align the two legs by date
        leg1 = leg1_df.sort_values("date").reset_index(drop=True).copy()
        leg2 = leg2_df.sort_values("date").reset_index(drop=True).copy()

        # Inner join on date
        merged = (
            pd.merge(leg1, leg2, on="date", suffixes=("_1", "_2"), how="inner")
            .sort_values("date")
            .reset_index(drop=True)
        )

        if len(merged) < 100:
            raise ValueError(f"Not enough aligned bars: {len(merged)}")

        self._merged = merged
        self.feature_cols = feature_cols
        self.hedge_ratio = float(hedge_ratio)
        self.zscore_window = int(zscore_window)
        self.path_len = int(path_len)
        self.episode_length = int(episode_length)
        self.train_mode = train_mode

        self.width_z_min = float(width_z_min)
        self.width_z_max = float(width_z_max)
        self.size_min = float(size_min)
        self.size_max = float(size_max)

        self.transaction_cost_bps = float(transaction_cost_bps)
        self.unhedged_penalty = float(unhedged_penalty)
        self.inv_penalty = float(inv_penalty)
        self.inventory_max = float(inventory_max)

        self.regime_gate = regime_gate
        self.regime_halflife_max = float(regime_halflife_max)
        self.initial_capital = float(initial_capital)

        self.rng = np.random.default_rng(seed)

        # Action: [width_z, skew, size]
        self.action_space = spaces.Box(
            low=np.array([self.width_z_min, -1.0, self.size_min], dtype=np.float32),
            high=np.array([self.width_z_max, 1.0, self.size_max], dtype=np.float32),
            dtype=np.float32,
        )

        # Obs: zscore, half_life_norm, spread_ret, leg1 features, leg2 features, inventory, spread path
        n_feat = len(feature_cols)
        obs_dim = 1 + 1 + 1 + n_feat + n_feat + 1 + self.path_len
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # Internal state
        self._start = 0
        self._end = 0
        self._t = 0
        self._spread_inv = 0.0  # spread units held (+long spread, -short spread)
        self._cash = 0.0
        self._equity = 0.0
        self._spread_buf: deque = deque(maxlen=max(self.zscore_window + 10, 200))
        self._spread_ret_buf: deque = deque(maxlen=self.path_len)
        self._fills_total = 0
        self._steps = 0
        self._regime_off_count = 0

    def _compute_spread(self, idx: int) -> float:
        row = self._merged.iloc[idx]
        mid1 = float(row.get("mid_1", row.get("close_1", 0.0)))
        mid2 = float(row.get("mid_2", row.get("close_2", 0.0)))
        return mid2 - self.hedge_ratio * mid1

    def _get_mids(self, idx: int) -> Tuple[float, float]:
        row = self._merged.iloc[idx]
        m1 = float(row.get("mid_1", row.get("close_1", 0.0)))
        m2 = float(row.get("mid_2", row.get("close_2", 0.0)))
        return max(m1, 1e-9), max(m2, 1e-9)

    def _pick_window(self):
        n = len(self._merged)
        if self.train_mode:
            max_start = n - self.episode_length - 2
            if max_start < self.zscore_window:
                max_start = self.zscore_window
            start = int(
                self.rng.integers(self.zscore_window, max(self.zscore_window + 1, max_start + 1))
            )
            end = min(start + self.episode_length, n - 2)
        else:
            start = self.zscore_window
            end = n - 2
        self._start = start
        self._end = end
        self._t = start

    def _get_obs(self) -> np.ndarray:
        # Current spread z-score
        spread_arr = np.array(list(self._spread_buf), dtype=np.float64)
        zscore = _rolling_zscore(spread_arr, self.zscore_window)

        # Half-life (normalized to [0,1] range)
        hl = _half_life(spread_arr[-min(len(spread_arr), self.zscore_window) :])
        hl_norm = min(1.0, hl / 200.0) if np.isfinite(hl) else 1.0

        # Spread return
        if len(spread_arr) >= 2:
            spread_ret = (spread_arr[-1] - spread_arr[-2]) / max(abs(spread_arr[-2]), 1e-9)
        else:
            spread_ret = 0.0

        # Features for both legs
        row = self._merged.iloc[self._t]
        feat1 = np.array(
            [float(row.get(f"{c}_1", 0.0)) for c in self.feature_cols], dtype=np.float32
        )
        feat2 = np.array(
            [float(row.get(f"{c}_2", 0.0)) for c in self.feature_cols], dtype=np.float32
        )

        # Inventory
        inv_norm = np.array([self._spread_inv / max(self.inventory_max, 1.0)], dtype=np.float32)

        # Spread path
        path = list(self._spread_ret_buf)
        if len(path) < self.path_len:
            path = [0.0] * (self.path_len - len(path)) + path
        path_arr = np.array(path, dtype=np.float32)

        obs = np.concatenate(
            [
                np.array([zscore, hl_norm, spread_ret], dtype=np.float32),
                feat1,
                feat2,
                inv_norm,
                path_arr,
            ]
        )
        return obs.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._pick_window()
        self._spread_inv = 0.0
        self._cash = 0.0
        self._fills_total = 0
        self._steps = 0
        self._regime_off_count = 0

        # Fill spread buffer with history
        self._spread_buf = deque(maxlen=max(self.zscore_window + 10, 200))
        hist_start = max(0, self._start - self.zscore_window - 10)
        for i in range(hist_start, self._start + 1):
            self._spread_buf.append(self._compute_spread(i))

        self._spread_ret_buf = deque(maxlen=self.path_len)
        for i in range(max(1, self._start - self.path_len), self._start + 1):
            s_prev = self._compute_spread(max(0, i - 1))
            s_cur = self._compute_spread(i)
            self._spread_ret_buf.append((s_cur - s_prev) / max(abs(s_prev), 1e-9))

        mid1, mid2 = self._get_mids(self._t)
        self._equity = self._cash + self._spread_inv * self._compute_spread(self._t)

        info = {"t": self._t, "spread_inv": self._spread_inv, "equity": self._equity}
        return self._get_obs(), info

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        width_z = float(np.clip(action[0], self.width_z_min, self.width_z_max))
        skew = float(np.clip(action[1], -1.0, 1.0))
        size = float(np.clip(action[2], self.size_min, self.size_max))

        # Current and next bar
        cur_spread = self._compute_spread(self._t)
        next_spread = self._compute_spread(self._t + 1)
        mid1_cur, mid2_cur = self._get_mids(self._t)
        mid1_nxt, mid2_nxt = self._get_mids(self._t + 1)

        # Spread stats for quoting
        spread_arr = np.array(list(self._spread_buf), dtype=np.float64)
        spread_std = (
            float(np.std(spread_arr[-self.zscore_window :], ddof=1))
            if len(spread_arr) >= 2
            else 1.0
        )
        spread_std = max(spread_std, 1e-9)

        # Regime gate: check if spread is mean-reverting
        hl = _half_life(spread_arr[-min(len(spread_arr), self.zscore_window) :])
        regime_ok = (not self.regime_gate) or (np.isfinite(hl) and hl <= self.regime_halflife_max)

        # Quote the spread
        # Bid/ask in spread units
        half_w = width_z * spread_std
        bid_spread = cur_spread - half_w * (1.0 - skew)  # buy spread at lower price
        ask_spread = cur_spread + half_w * (1.0 + skew)  # sell spread at higher price

        # Fill check on the spread
        # Use min/max of next-bar spread approximation
        row_nxt = self._merged.iloc[self._t + 1]
        low1 = float(row_nxt.get("low_1", mid1_nxt))
        high1 = float(row_nxt.get("high_1", mid1_nxt))
        low2 = float(row_nxt.get("low_2", mid2_nxt))
        high2 = float(row_nxt.get("high_2", mid2_nxt))

        # Approximate spread range on next bar
        spread_low = low2 - self.hedge_ratio * high1  # min spread
        spread_high = high2 - self.hedge_ratio * low1  # max spread

        buy_fill = regime_ok and (spread_low <= bid_spread)
        sell_fill = regime_ok and (spread_high >= ask_spread)

        if not regime_ok:
            self._regime_off_count += 1

        # Calculate equity before fills
        equity_prev = self._cash + self._spread_inv * cur_spread

        # Inventory caps
        buy_size = min(size, max(0.0, self.inventory_max - self._spread_inv)) if buy_fill else 0.0
        sell_size = min(size, max(0.0, self.inventory_max + self._spread_inv)) if sell_fill else 0.0

        fill_count = 0
        total_cost = 0.0

        if buy_fill and buy_size > 0:
            # Buy spread: buy leg2, sell leg1 * beta
            fill_px_spread = bid_spread
            # Transaction costs on both legs
            cost1 = abs(self.hedge_ratio * mid1_cur * buy_size) * (
                self.transaction_cost_bps / 10000.0
            )
            cost2 = abs(mid2_cur * buy_size) * (self.transaction_cost_bps / 10000.0)
            total_cost += cost1 + cost2

            self._cash -= fill_px_spread * buy_size + cost1 + cost2
            self._spread_inv += buy_size
            fill_count += 1

        if sell_fill and sell_size > 0:
            # Sell spread: sell leg2, buy leg1 * beta
            fill_px_spread = ask_spread
            cost1 = abs(self.hedge_ratio * mid1_cur * sell_size) * (
                self.transaction_cost_bps / 10000.0
            )
            cost2 = abs(mid2_cur * sell_size) * (self.transaction_cost_bps / 10000.0)
            total_cost += cost1 + cost2

            self._cash += fill_px_spread * sell_size - cost1 - cost2
            self._spread_inv -= sell_size
            fill_count += 1

        # Mark-to-market
        equity_next = self._cash + self._spread_inv * next_spread
        delta_equity = equity_next - equity_prev

        # Penalties
        inv_cost = self.inv_penalty * (self._spread_inv**2)
        # Unhedged exposure penalty: proportional to absolute inventory * spread move
        unhedged_cost = (
            self.unhedged_penalty * abs(self._spread_inv) * abs(next_spread - cur_spread)
        )

        reward = delta_equity - inv_cost - unhedged_cost

        self._equity = equity_next
        self._fills_total += fill_count
        self._steps += 1

        # Update buffers
        self._spread_buf.append(next_spread)
        if abs(cur_spread) > 1e-12:
            self._spread_ret_buf.append((next_spread - cur_spread) / abs(cur_spread))
        else:
            self._spread_ret_buf.append(0.0)

        self._t += 1
        done = self._t >= self._end

        # Dollar PnL: scale by capital / average leg notional (not spread level)
        # This avoids blow-up when spread is near zero (e.g. SPY/IVV)
        avg_leg_notional = (mid1_cur + abs(self.hedge_ratio) * mid2_cur) / 2.0
        dollar_delta = delta_equity * (self.initial_capital / max(avg_leg_notional, 1e-6))

        zscore = _rolling_zscore(np.array(list(self._spread_buf)), self.zscore_window)

        info = {
            "t": self._t,
            "width_z": width_z,
            "skew": skew,
            "size": size,
            "spread": next_spread,
            "zscore": zscore,
            "spread_inv": self._spread_inv,
            "buy_fill": int(buy_fill and buy_size > 0),
            "sell_fill": int(sell_fill and sell_size > 0),
            "fills": fill_count,
            "cash": self._cash,
            "delta_pnl": delta_equity,
            "dollar_delta_pnl": dollar_delta,
            "reward": reward,
            "equity": self._equity,
            "regime_ok": regime_ok,
            "half_life": hl if np.isfinite(hl) else 999.0,
            "total_cost": total_cost,
        }
        return self._get_obs(), float(reward), done, False, info
