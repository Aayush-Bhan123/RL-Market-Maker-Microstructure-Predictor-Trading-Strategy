"""
The other participants in the simulated market. The trading interface and the RL
environment share it, so that a trained agent quotes in the market it was trained in.
"""

from typing import List, Optional

import numpy as np

from .order_book import Fill, LimitOrderBook, Order

BOOK_LEVELS = 5
LEVEL_SIZE = 10


class SimulatedMarket:
    """
    Quotes BOOK_LEVELS price levels on each side of a fair price that follows a random walk,
    re-quotes every step, and now and then sends a small market order.
    """

    def __init__(
        self,
        book: LimitOrderBook,
        rng: np.random.Generator,
        fair_price: float = 100.0,
        volatility_ticks: float = 1.0,
        half_spread_ticks: int = 3,
        order_probability: float = 0.3,
    ):
        self.book = book
        self.rng = rng
        self.fair_price = fair_price
        self.volatility_ticks = volatility_ticks  # std of the fair price move per step
        self.half_spread_ticks = half_spread_ticks  # its best quotes, from the fair price
        self.order_probability = order_probability  # of a market order, per step
        self._quote()

    def step(self) -> List[Fill]:
        """Move the price, re-quote, perhaps trade. Returns the fills of everyone involved."""
        self.fair_price += self.rng.normal(0.0, self.volatility_ticks) * self.book.tick_size
        fills = self._quote()  # trades with any order that the price has run through
        if self.rng.random() < self.order_probability:
            side = "buy" if self.rng.random() < 0.5 else "sell"
            fills += self._send("taker", side, int(self.rng.integers(1, 6)))
        return fills

    def _quote(self) -> List[Fill]:
        """Replace all its quotes"""
        for level in range(BOOK_LEVELS):
            for side in ("buy", "sell"):
                self.book.cancel_order(f"MARKET_{side}_{level}")
        fills = []
        for level in range(BOOK_LEVELS):
            offset = (self.half_spread_ticks + level) * self.book.tick_size
            for side, price in (
                ("buy", self.fair_price - offset),
                ("sell", self.fair_price + offset),
            ):
                fills += self._send(f"{side}_{level}", side, LEVEL_SIZE, price)
        return fills

    def _send(self, name: str, side: str, size: int, price: Optional[float] = None) -> List[Fill]:
        """Names repeat from step to step: the book keeps one record per order id, forever"""
        return self.book.add_order(
            Order(
                order_id=f"MARKET_{name}",
                client_id="MARKET",
                side=side,
                type="market" if price is None else "limit",
                price=price,
                size=size,
            )
        )
