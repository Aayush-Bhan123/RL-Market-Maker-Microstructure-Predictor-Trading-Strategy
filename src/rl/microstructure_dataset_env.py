"""
Dataset-driven Gymnasium environment for 1-minute microstructure market making.

State:
  - microstructure features (from run_microstructure_pivot.py)
  - inventory
  - recent price path (lagged 1m returns)

Action (continuous):
  - quote width in bps
  - quote skew in [-1, 1]
  - quote size multiplier

Reward:
  realized pnl - inventory risk penalty - adverse selection penalty
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


class MicrostructureDatasetMMEnv(gym.Env):
    """Market-making env on historical 1-minute bars and engineered features."""

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        symbol_frames: Dict[str, pd.DataFrame],
        feature_cols: List[str],
        path_len: int = 10,
        episode_length: int = 390,
        train_mode: bool = True,
        fixed_symbol: Optional[str] = None,
        width_bps_min: float = 1.0,
        width_bps_max: float = 20.0,
        size_min: float = 0.2,
        size_max: float = 2.0,
        transaction_cost_bps: float = 0.5,
        inv_penalty: float = 0.00008,
        adverse_penalty: float = 0.70,
        inventory_norm: float = 10.0,
        inventory_max: float = 12.0,
        toxic_ofi_threshold: float = 0.25,
        toxic_vol_threshold: float = 0.002,
        toxic_width_mult: float = 1.75,
        seed: Optional[int] = None,
    ):
        super().__init__()
        if not symbol_frames:
            raise ValueError("symbol_frames cannot be empty")
        self.symbol_frames = {
            k: v.sort_values("date").reset_index(drop=True).copy() for k, v in symbol_frames.items()
        }
        self.feature_cols = feature_cols
        self.path_len = int(path_len)
        self.episode_length = int(episode_length)
        self.train_mode = train_mode
        self.fixed_symbol = fixed_symbol

        self.width_bps_min = float(width_bps_min)
        self.width_bps_max = float(width_bps_max)
        self.size_min = float(size_min)
        self.size_max = float(size_max)

        self.transaction_cost_bps = float(transaction_cost_bps)
        self.inv_penalty = float(inv_penalty)
        self.adverse_penalty = float(adverse_penalty)
        self.inventory_norm = float(inventory_norm)
        self.inventory_max = float(max(0.0, inventory_max))
        self.toxic_ofi_threshold = float(max(0.0, toxic_ofi_threshold))
        self.toxic_vol_threshold = float(max(0.0, toxic_vol_threshold))
        self.toxic_width_mult = float(max(1.0, toxic_width_mult))

        self.rng = np.random.default_rng(seed)

        # action = [width_bps, skew, size]
        self.action_space = spaces.Box(
            low=np.array([self.width_bps_min, -1.0, self.size_min], dtype=np.float32),
            high=np.array([self.width_bps_max, 1.0, self.size_max], dtype=np.float32),
            dtype=np.float32,
        )

        obs_dim = len(self.feature_cols) + 1 + self.path_len
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self._symbol: str = ""
        self._df: pd.DataFrame = pd.DataFrame()
        self._start: int = 0
        self._end: int = 0
        self._t: int = 0
        self._inventory: float = 0.0
        self._cash: float = 0.0
        self._equity: float = 0.0
        self._ret_buf: deque = deque(maxlen=self.path_len)
        self._fills_total: int = 0
        self._steps: int = 0

    def _pick_symbol_and_window(self):
        if self.fixed_symbol is not None:
            symbol = self.fixed_symbol
            if symbol not in self.symbol_frames:
                raise ValueError(f"fixed_symbol={symbol} not in symbol_frames")
        else:
            keys = list(self.symbol_frames.keys())
            symbol = keys[int(self.rng.integers(0, len(keys)))]

        df = self.symbol_frames[symbol]
        if len(df) < max(20, self.episode_length + 2):
            raise ValueError(f"Not enough rows for symbol={symbol}")

        if self.train_mode:
            max_start = len(df) - self.episode_length - 2
            start = int(self.rng.integers(0, max_start + 1))
            end = start + self.episode_length
        else:
            start = 0
            end = len(df) - 2

        self._symbol = symbol
        self._df = df
        self._start = start
        self._end = end
        self._t = start

    def _get_row(self, idx: int) -> pd.Series:
        return self._df.iloc[idx]

    def _mid(self, row: pd.Series) -> float:
        m = float(row.get("mid", np.nan))
        if np.isnan(m) or m <= 0:
            m = float(row["close"])
        return max(m, 1e-9)

    def _get_obs(self) -> np.ndarray:
        row = self._get_row(self._t)
        feats = row[self.feature_cols].astype(float).values

        inv = np.array([self._inventory / self.inventory_norm], dtype=np.float32)

        path = list(self._ret_buf)
        if len(path) < self.path_len:
            path = [0.0] * (self.path_len - len(path)) + path
        path_arr = np.asarray(path, dtype=np.float32)

        obs = np.concatenate([feats.astype(np.float32), inv, path_arr], axis=0)
        return obs.astype(np.float32)

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._pick_symbol_and_window()
        self._inventory = 0.0
        self._cash = 0.0
        self._fills_total = 0
        self._steps = 0

        self._ret_buf = deque(maxlen=self.path_len)
        for i in range(self.path_len):
            idx = max(self._start, self._t - self.path_len + i)
            self._ret_buf.append(float(self._df.iloc[idx].get("ret_1m", 0.0)))

        first_mid = self._mid(self._get_row(self._t))
        self._equity = self._cash + self._inventory * first_mid

        info = {
            "symbol": self._symbol,
            "t": self._t,
            "inventory": self._inventory,
            "equity": self._equity,
        }
        return self._get_obs(), info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        action = np.asarray(action, dtype=np.float32)
        width_bps = float(np.clip(action[0], self.width_bps_min, self.width_bps_max))
        skew = float(np.clip(action[1], -1.0, 1.0))
        size = float(np.clip(action[2], self.size_min, self.size_max))

        cur = self._get_row(self._t)
        nxt = self._get_row(self._t + 1)

        # Widen quotes in toxic flow/volatility regimes to reduce adverse fills.
        ofi_20 = abs(float(cur.get("ofi_20", 0.0)))
        vol_15 = abs(float(cur.get("vol_15", 0.0)))
        toxic_regime = (ofi_20 >= self.toxic_ofi_threshold) or (vol_15 >= self.toxic_vol_threshold)
        min_width = self.width_bps_min * (self.toxic_width_mult if toxic_regime else 1.0)
        width_bps = float(np.clip(width_bps, min_width, self.width_bps_max))

        mid = self._mid(cur)
        next_mid = self._mid(nxt)

        bid_w = width_bps * (1.0 - skew)
        ask_w = width_bps * (1.0 + skew)
        bid = mid * (1.0 - bid_w / 10000.0)
        ask = mid * (1.0 + ask_w / 10000.0)

        low = float(nxt["low"])
        high = float(nxt["high"])
        close = float(nxt["close"])

        buy_fill = low <= bid
        sell_fill = high >= ask

        equity_prev = self._cash + self._inventory * mid

        adverse = 0.0
        fill_count = 0

        # Hard inventory cap: disallow fills that would breach max inventory.
        buy_size = min(size, max(0.0, self.inventory_max - self._inventory))
        sell_size = min(size, max(0.0, self.inventory_max + self._inventory))

        if buy_fill:
            gross_cash = bid * buy_size
            fee = gross_cash * (self.transaction_cost_bps / 10000.0)
            self._cash -= gross_cash + fee
            self._inventory += buy_size
            adverse += max(0.0, bid - close) * buy_size
            if buy_size > 0.0:
                fill_count += 1

        if sell_fill:
            gross_cash = ask * sell_size
            fee = gross_cash * (self.transaction_cost_bps / 10000.0)
            self._cash += gross_cash - fee
            self._inventory -= sell_size
            adverse += max(0.0, close - ask) * sell_size
            if sell_size > 0.0:
                fill_count += 1

        equity_next = self._cash + self._inventory * next_mid
        delta_equity = equity_next - equity_prev

        inv_cost = self.inv_penalty * (self._inventory**2)
        adv_cost = self.adverse_penalty * adverse
        reward = delta_equity - inv_cost - adv_cost

        self._equity = equity_next
        self._fills_total += fill_count
        self._steps += 1

        self._ret_buf.append(float(nxt.get("ret_1m", 0.0)))

        self._t += 1
        done = self._t >= self._end

        info = {
            "symbol": self._symbol,
            "t": self._t,
            "width_bps": width_bps,
            "skew": skew,
            "size": size,
            "bid": bid,
            "ask": ask,
            "buy_fill": int(buy_fill),
            "sell_fill": int(sell_fill),
            "fills": fill_count,
            "inventory": self._inventory,
            "cash": self._cash,
            "delta_pnl": delta_equity / max(mid, 1e-9),
            "reward": reward,
            "adverse": adverse,
            "equity": self._equity,
            "fill_rate_running": self._fills_total / max(self._steps, 1),
        }

        obs = self._get_obs() if not done else self._get_obs()
        return obs, float(reward), bool(done), False, info

    def render(self):
        print(
            f"{self._symbol} t={self._t} inv={self._inventory:.3f} cash={self._cash:.3f} equity={self._equity:.3f}"
        )
