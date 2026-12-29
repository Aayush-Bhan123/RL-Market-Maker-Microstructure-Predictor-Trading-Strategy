"""
Gym-compatible RL environment for market making on a simulated order book
"""

from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..features.microstructure import MicrostructureFeatureExtractor
from ..lob.order_book import Fill, LimitOrderBook, Order
from ..lob.simulated_market import SimulatedMarket
from ..predictor.short_term_predictor import PredictorWrapper

OBS_SIZE = 12  # 11 market features and the inventory
INVENTORY_PENALTY = 0.01  # ticks per step, times inventory squared
AGENT = "RL_AGENT"


# observe() and quotes_from_action() are shared with RLMarketMaker, so that a trained
# agent sees and does the same thing when it quotes as when it was trained.


def observe(
    extractor: MicrostructureFeatureExtractor,
    bids: List[Tuple[float, int]],
    asks: List[Tuple[float, int]],
    inventory: int,
    tick_size: float,
    predictor: Optional[PredictorWrapper] = None,
) -> np.ndarray:
    """
    The agent's view of the other participants' book, its inventory and, with a
    predictor, the forecast of the next mid move.

    In ticks and fractions, all of order one: PPO learns nothing from the raw values,
    where a mid of 100 sits next to returns of 0.0001.
    """
    f = extractor.extract_features(bids, asks)
    price_to_ticks = f["mid"] / tick_size
    obs = [
        f["spread"] / tick_size / 10,
        f["relative_spread"] * 1000,
        f["bid_depth"] / 50,
        f["ask_depth"] / 50,
        f["depth_imbalance"],
        f["order_flow_imbalance"],
        f["return_1s"] * price_to_ticks,
        f["return_5s"] * price_to_ticks,
        f["realized_vol"] / tick_size,
        f["avg_volume"] / 10,
        f["mid_skew"] / tick_size,
        inventory / 10,
    ]
    if predictor is not None:
        obs.append(predictor.predict(extractor.get_feature_vector(f)))
    return np.array(obs, dtype=np.float32)


def quotes_from_action(
    action: np.ndarray, mid: float, tick_size: float
) -> Tuple[float, float, int]:
    """
    Map an action in [-1, 1]^3 to (bid price, ask price, size): each quote 0 to 10 ticks
    from mid, 1 to 10 shares. The ask stays above the bid, or the agent trades with itself.
    """
    bid_offset, ask_offset, size = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0
    bid = mid - 10 * bid_offset * tick_size
    ask = max(mid + 10 * ask_offset * tick_size, bid + tick_size)
    return float(bid), float(ask), int(round(1 + 9 * size))


class LOBMarketMakingEnv(gym.Env):
    """
    Gym environment for RL-based market making

    The agent sees and quotes around the other participants' book (SimulatedMarket), never
    its own orders, and its inventory is valued at the fair price: when the agent could set
    the mid it was valued at, it could mark itself up. That price is a random walk with no
    signal in it, so this tests quoting and inventory control, not price prediction.
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        episode_length: int = 1000,
        initial_mid: float = 100.0,
        tick_size: float = 0.01,
        use_predictor: bool = False,
        predictor: Optional[PredictorWrapper] = None,
        volatility_ticks: float = 1.0,
        half_spread_ticks: int = 3,
    ):
        super().__init__()

        if use_predictor and predictor is None:
            raise ValueError("use_predictor=True needs a trained predictor")

        self.episode_length = episode_length
        self.initial_mid = initial_mid
        self.tick_size = tick_size
        self.predictor = predictor if use_predictor else None
        self.volatility_ticks = volatility_ticks
        self.half_spread_ticks = half_spread_ticks

        obs_dim = OBS_SIZE + (1 if use_predictor else 0)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Action space: [bid_offset, ask_offset, quote_size], scaled by quotes_from_action
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Episode state
        self.reset()

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset environment"""
        super().reset(seed=seed)

        self.lob = LimitOrderBook(tick_size=self.tick_size)
        self.market = SimulatedMarket(
            self.lob,
            self.np_random,
            fair_price=self.initial_mid,
            volatility_ticks=self.volatility_ticks,
            half_spread_ticks=self.half_spread_ticks,
        )
        self.feature_extractor = MicrostructureFeatureExtractor()

        # Agent state
        self.inventory = 0
        self.cash = 0.0
        self.pnl = 0.0  # cash plus inventory at the fair price
        self.t = 0
        self._orders_sent = 0

        return self._get_observation(), self._info()

    def _info(self) -> Dict:
        return {"inventory": self.inventory, "pnl": self.pnl, "cash": self.cash, "t": self.t}

    def _book(self, fills: List[Fill]):
        """Add the agent's side of every trade to its inventory and cash, resting or not"""
        for fill in fills:
            if fill.client_id == AGENT:
                signed_size = fill.size if fill.side == "buy" else -fill.size
                self.inventory += signed_size
                self.cash -= signed_size * fill.price

    def _post_quote(self, side: str, size: int, price: float) -> str:
        """Submit one of the agent's quotes"""
        self._orders_sent += 1
        order = Order(
            order_id=f"{AGENT}_{self._orders_sent}",
            client_id=AGENT,
            side=side,
            type="limit",
            price=price,
            size=size,
        )
        self._book(self.lob.add_order(order))
        return order.order_id

    def _get_observation(self) -> np.ndarray:
        """What the agent sees between steps: the other participants' book"""
        book = self.lob.get_book_snapshot()
        return observe(
            self.feature_extractor,
            book["bids"],
            book["asks"],
            self.inventory,
            self.tick_size,
            self.predictor,
        )

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step"""
        # Quote for one step
        bid, ask, size = quotes_from_action(action, self.lob.mid_price(), self.tick_size)
        quotes = [self._post_quote("buy", size, bid), self._post_quote("sell", size, ask)]
        self._book(self.market.step())
        for order_id in quotes:
            self.lob.cancel_order(order_id)

        self.t += 1
        reward = self._compute_reward()
        out_of_time = self.t >= self.episode_length
        return self._get_observation(), reward, False, out_of_time, self._info()

    def _compute_reward(self) -> float:
        """Change in P&L over the step, in ticks, less a quadratic inventory penalty"""
        previous = self.pnl
        self.pnl = self.cash + self.inventory * self.market.fair_price
        return float((self.pnl - previous) / self.tick_size - INVENTORY_PENALTY * self.inventory**2)

    def render(self):
        """Render environment state"""
        print(
            f"Step {self.t}: Mid={self.lob.mid_price():.2f}, "
            f"Inventory={self.inventory}, PnL={self.pnl:.2f}"
        )
