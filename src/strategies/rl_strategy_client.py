"""
Strategy client for RL-based market maker
Connects RL agent to trading interface
"""
from .strategy_client import StrategyClient


class RLStrategyClient(StrategyClient):
    """
    Client that also gives the RL agent the order book, which it needs to quote
    """
    
    def on_market_data(self, md: dict):
        self.strategy.update_book_snapshot(md.get("bids", []), md.get("asks", []))
