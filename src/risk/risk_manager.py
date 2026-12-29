"""
Risk Manager: Position limits, P&L stops, order rate limits
"""
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, field
import time


@dataclass
class RiskLimits:
    """Risk limit configuration"""
    max_position: int = 100  # Max net position per symbol
    max_daily_loss: float = 1000.0  # Max daily loss in dollars
    max_order_rate: int = 100  # Max orders per second
    max_order_size: int = 50  # Max size per order
    price_deviation_pct: float = 0.05  # Max price deviation from mid (%)


@dataclass
class ClientRiskState:
    """Per-client risk state"""
    position: int = 0
    avg_price: float = 0.0  # average entry price of the open position
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    daily_pnl: float = 0.0
    order_count: int = 0
    window_start: float = 0.0
    is_blocked: bool = False

    def apply_fill(self, side: str, size: int, price: float):
        """Update position, average entry price and realized P&L"""
        delta = size if side == "buy" else -size
        closing = min(size, abs(self.position)) if self.position * delta < 0 else 0
        if closing:
            direction = 1 if self.position > 0 else -1
            self.realized_pnl += closing * direction * (price - self.avg_price)
        self.position += delta
        opening = size - closing
        if opening:
            held = abs(self.position) - opening
            self.avg_price = (held * self.avg_price + opening * price) / abs(self.position)
        elif self.position == 0:
            self.avg_price = 0.0

    def mark(self, mid_price: Optional[float]):
        """Value the open position at mid_price"""
        if mid_price is not None:
            self.unrealized_pnl = self.position * (mid_price - self.avg_price)
        self.daily_pnl = self.realized_pnl + self.unrealized_pnl


class RiskManager:
    """
    Enforces risk limits and position tracking
    """
    
    def __init__(self, limits: Optional[RiskLimits] = None):
        self.limits = limits or RiskLimits()
        self.client_states: Dict[str, ClientRiskState] = {}
        self.session_start_time = time.time()
    
    def get_or_create_state(self, client_id: str) -> ClientRiskState:
        """Get or create risk state for client"""
        if client_id not in self.client_states:
            self.client_states[client_id] = ClientRiskState()
        return self.client_states[client_id]
    
    def check_order_rate(self, client_id: str) -> Tuple[bool, Optional[str]]:
        """Check if client exceeds order rate limit"""
        state = self.get_or_create_state(client_id)
        now = time.time()
        
        # Start a new one-second window. Timed from the last order, the count never reset for
        # a client that kept quoting, and 4 orders a second hit a limit of 100.
        if now - state.window_start >= 1.0:
            state.window_start = now
            state.order_count = 0
        
        if state.order_count >= self.limits.max_order_rate:
            return False, "Order rate limit exceeded"
        
        state.order_count += 1
        return True, None
    
    def check_position_limit(self, client_id: str, side: str, size: int) -> Tuple[bool, Optional[str]]:
        """Check if order would exceed position limit (filled position only: resting orders are not counted)"""
        state = self.get_or_create_state(client_id)
        
        # Calculate new position
        position_delta = size if side == "buy" else -size
        new_position = state.position + position_delta
        
        if abs(new_position) > self.limits.max_position:
            return False, f"Position limit exceeded: {new_position} > {self.limits.max_position}"
        
        return True, None
    
    def check_order_size(self, size: int) -> Tuple[bool, Optional[str]]:
        """Check if order size is within limits"""
        if size > self.limits.max_order_size:
            return False, f"Order size {size} exceeds limit {self.limits.max_order_size}"
        if size <= 0:
            return False, "Order size must be positive"
        return True, None
    
    def check_price_bounds(self, price: float, mid_price: float) -> Tuple[bool, Optional[str]]:
        """Check if price is within allowed deviation from mid"""
        if mid_price is None:
            return True, None
        
        deviation = abs(price - mid_price) / mid_price
        if deviation > self.limits.price_deviation_pct:
            return False, f"Price deviation {deviation:.2%} exceeds limit {self.limits.price_deviation_pct:.2%}"
        
        return True, None
    
    def check_daily_loss(self, client_id: str) -> Tuple[bool, Optional[str]]:
        """Check if client has exceeded daily loss limit"""
        state = self.get_or_create_state(client_id)
        
        total_pnl = state.realized_pnl + state.unrealized_pnl
        if total_pnl < -self.limits.max_daily_loss:
            state.is_blocked = True
            return False, f"Daily loss limit exceeded: {total_pnl:.2f}"
        
        return True, None
    
    def validate_order(
        self,
        client_id: str,
        side: str,
        size: int,
        price: Optional[float] = None,
        mid_price: Optional[float] = None
    ) -> Tuple[bool, Optional[str]]:
        """
        Comprehensive order validation
        Returns (is_valid, error_message)
        """
        state = self.get_or_create_state(client_id)
        
        # Check if blocked
        if state.is_blocked:
            return False, "Client is blocked due to risk violation"
        
        # Check order rate
        valid, msg = self.check_order_rate(client_id)
        if not valid:
            return False, msg
        
        # Check order size
        valid, msg = self.check_order_size(size)
        if not valid:
            return False, msg
        
        # Check position limit
        valid, msg = self.check_position_limit(client_id, side, size)
        if not valid:
            return False, msg
        
        # Check price bounds (for limit orders)
        if price is not None and mid_price is not None:
            valid, msg = self.check_price_bounds(price, mid_price)
            if not valid:
                return False, msg
        
        # Check daily loss
        state.mark(mid_price)
        valid, msg = self.check_daily_loss(client_id)
        if not valid:
            return False, msg
        
        return True, None
    
    def update_position(self, client_id: str, side: str, size: int, price: float):
        """Update position and P&L after fill"""
        self.get_or_create_state(client_id).apply_fill(side, size, price)
    
    def get_client_state(self, client_id: str) -> Optional[ClientRiskState]:
        """Get risk state for client"""
        return self.client_states.get(client_id)
    
    def reset_daily(self):
        """Reset daily counters (call at start of trading day)"""
        for state in self.client_states.values():
            state.realized_pnl = 0.0
            state.daily_pnl = 0.0
            state.order_count = 0
            state.is_blocked = False
