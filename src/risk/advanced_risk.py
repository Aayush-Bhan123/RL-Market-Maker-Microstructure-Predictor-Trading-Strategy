"""
Value at risk and expected shortfall of a series of returns
"""
import numpy as np
from typing import Dict, Optional
from scipy import stats


class VaRCalculator:
    """
    Value at Risk (VaR) calculation using multiple methods
    """
    
    @staticmethod
    def historical_var(returns: np.ndarray, confidence: float = 0.95) -> float:
        """
        Historical VaR: Percentile of historical returns
        
        Args:
            returns: Array of returns
            confidence: Confidence level (0.95 = 95%)
        
        Returns:
            VaR (positive number, represents loss)
        """
        if len(returns) == 0:
            return 0.0
        
        var = -np.percentile(returns, (1 - confidence) * 100)
        return float(var)
    
    @staticmethod
    def parametric_var(
        returns: np.ndarray,
        confidence: float = 0.95,
        mean: Optional[float] = None
    ) -> float:
        """
        Parametric VaR: Assumes normal distribution
        
        VaR = - (mean + z_score * std)
        """
        if len(returns) == 0:
            return 0.0
        
        if mean is None:
            mean = np.mean(returns)
        std = np.std(returns)
        
        z_score = stats.norm.ppf(1 - confidence)
        var = -(mean + z_score * std)
        
        return float(max(0, var))
    
    @staticmethod
    def monte_carlo_var(
        returns: np.ndarray,
        confidence: float = 0.95,
        n_simulations: int = 10000,
        horizon: int = 1
    ) -> float:
        """
        Monte Carlo VaR: Simulate future returns
        
        Args:
            returns: Historical returns
            confidence: Confidence level
            n_simulations: Number of Monte Carlo simulations
            horizon: Time horizon (days)
        """
        if len(returns) == 0:
            return 0.0
        
        mean = np.mean(returns)
        std = np.std(returns)
        
        # Simulate returns
        simulated_returns = np.random.normal(
            mean * horizon,
            std * np.sqrt(horizon),
            n_simulations
        )
        
        var = -np.percentile(simulated_returns, (1 - confidence) * 100)
        return float(max(0, var))
    
    @staticmethod
    def calculate_all_methods(returns: np.ndarray, confidence: float = 0.95) -> Dict:
        """Calculate VaR using all methods"""
        return {
            "historical": VaRCalculator.historical_var(returns, confidence),
            "parametric": VaRCalculator.parametric_var(returns, confidence),
            "monte_carlo": VaRCalculator.monte_carlo_var(returns, confidence)
        }


class CVaRCalculator:
    """
    Conditional Value at Risk (CVaR) / Expected Shortfall
    Average loss beyond VaR threshold
    """
    
    @staticmethod
    def calculate(returns: np.ndarray, confidence: float = 0.95) -> float:
        """
        Calculate CVaR
        
        CVaR = Mean of returns below VaR threshold
        """
        if len(returns) == 0:
            return 0.0
        
        var = VaRCalculator.historical_var(returns, confidence)
        
        # Returns below VaR threshold
        tail_returns = returns[returns <= -var]
        
        if len(tail_returns) == 0:
            return float(var)
        
        cvar = -np.mean(tail_returns)
        return float(max(0, cvar))
