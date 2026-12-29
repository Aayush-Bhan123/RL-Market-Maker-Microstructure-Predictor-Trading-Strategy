"""
RL-based Market Maker: Uses trained RL agent to make quoting decisions
"""
from typing import List, Optional, Tuple
from stable_baselines3 import PPO

from .base_strategy import BaseStrategy, Quote, MarketState
from ..rl.lob_env import OBS_SIZE, observe, quotes_from_action
from ..features.microstructure import MicrostructureFeatureExtractor
from ..predictor.short_term_predictor import PredictorWrapper, predictor_path


class RLMarketMaker(BaseStrategy):
    """
    Market maker that uses a trained RL agent to decide quotes
    """
    
    def __init__(
        self,
        client_id: str,
        model_path: str,
        tick_size: float = 0.01,
        use_predictor: bool = False
    ):
        super().__init__(client_id)
        self.tick_size = tick_size
        
        # Load trained RL model
        try:
            self.model = PPO.load(model_path)
            print(f"✓ Loaded RL model from {model_path}")
        except Exception as e:
            raise ValueError(f"Failed to load RL model from {model_path}: {e}")
        
        trained_with_predictor = self.model.observation_space.shape[0] == OBS_SIZE + 1
        if trained_with_predictor != use_predictor:
            raise ValueError(f"This model was trained {'with' if trained_with_predictor else 'without'} "
                             f"a predictor: set use_predictor={trained_with_predictor}")
        self.predictor: Optional[PredictorWrapper] = None
        if use_predictor:
            self.predictor = PredictorWrapper.load(predictor_path(model_path))
        
        # Feature extractor
        self.feature_extractor = MicrostructureFeatureExtractor()
        
        # Track last market state for feature extraction
        self.last_bids = []
        self.last_asks = []
        self._resting: Optional[Quote] = None  # this strategy's own quotes in that snapshot
    
    def _without_own(self, levels: list, price: float, size: int) -> List[Tuple[float, int]]:
        """One side of the book as the agent was trained to see it: other participants only"""
        others = [(p, s - size if abs(p - price) < self.tick_size / 2 else s) for p, s in levels]
        return [(p, s) for p, s in others if s > 0]
    
    def compute_quotes(self, market_state: MarketState) -> Quote:
        """Compute quotes using RL agent"""
        bids, asks = self.last_bids, self.last_asks
        if self._resting:
            bids = self._without_own(bids, self._resting.bid_price, self._resting.bid_size)
            asks = self._without_own(asks, self._resting.ask_price, self._resting.ask_size)
        if bids and asks:
            mid = (bids[0][0] + asks[0][0]) / 2.0
        else:
            # No book yet, or nobody else in it: assume a thin one around mid
            mid = market_state.mid
            bids = [(mid - self.tick_size * i, 10) for i in range(1, 6)]
            asks = [(mid + self.tick_size * i, 10) for i in range(1, 6)]
        
        obs = observe(self.feature_extractor, bids, asks, market_state.inventory,
                      self.tick_size, self.predictor)
        action, _ = self.model.predict(obs, deterministic=True)
        bid, ask, size = quotes_from_action(action, mid, self.tick_size)
        
        self._resting = Quote(
            bid_price=round(bid, 2),
            ask_price=round(ask, 2),
            bid_size=size,
            ask_size=size
        )
        return self._resting
    
    def update_book_snapshot(self, bids: list, asks: list):
        """Update book snapshot for feature extraction"""
        self.last_bids = bids
        self.last_asks = asks
