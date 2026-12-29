"""
Portfolio Optimization: Mean-Variance, Risk Parity, etc.
"""
import numpy as np
from typing import Dict
from scipy.optimize import minimize


class PortfolioOptimizer:
    """
    Portfolio optimization using various methods
    """
    
    @staticmethod
    def mean_variance_optimize(
        expected_returns: np.ndarray,
        covariance_matrix: np.ndarray,
        risk_aversion: float = 1.0
    ) -> np.ndarray:
        """
        Mean-variance optimization
        
        Maximize: w' * mu - lambda * w' * Sigma * w
        Subject to: sum(w) = 1, w >= 0
        """
        n = len(expected_returns)
        
        def objective(weights):
            portfolio_return = np.dot(weights, expected_returns)
            portfolio_risk = np.sqrt(np.dot(weights.T, np.dot(covariance_matrix, weights)))
            return -(portfolio_return - risk_aversion * portfolio_risk ** 2)
        
        # Constraints
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(n)]
        
        # Initial guess (equal weights)
        x0 = np.ones(n) / n
        
        # Optimize
        result = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints
        )
        
        return result.x if result.success else x0
    
    @staticmethod
    def risk_parity_optimize(covariance_matrix: np.ndarray) -> np.ndarray:
        """
        Risk parity optimization
        Equal risk contribution from each asset
        """
        n = covariance_matrix.shape[0]
        
        # At the minimum of w'Cw/2 - mean(log(w)), w * (Cw) is 1/n for every asset
        def objective(weights):
            return 0.5 * weights @ covariance_matrix @ weights - np.mean(np.log(weights))
        
        def gradient(weights):
            return covariance_matrix @ weights - 1 / (n * weights)
        
        x0 = 1 / np.sqrt(np.diag(covariance_matrix))
        result = minimize(objective, x0, jac=gradient, method="L-BFGS-B", bounds=[(1e-9, None)] * n)
        return result.x / result.x.sum()
    
    @staticmethod
    def min_variance_optimize(covariance_matrix: np.ndarray) -> np.ndarray:
        """
        Minimum variance portfolio
        """
        n = covariance_matrix.shape[0]
        
        def objective(weights):
            return np.dot(weights.T, np.dot(covariance_matrix, weights))
        
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(n)]
        x0 = np.ones(n) / n
        
        result = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints
        )
        
        return result.x if result.success else x0
    
    @staticmethod
    def calculate_portfolio_metrics(
        weights: np.ndarray,
        expected_returns: np.ndarray,
        covariance_matrix: np.ndarray
    ) -> Dict:
        """Calculate portfolio-level metrics"""
        portfolio_return = np.dot(weights, expected_returns)
        portfolio_variance = np.dot(weights.T, np.dot(covariance_matrix, weights))
        portfolio_vol = np.sqrt(portfolio_variance)
        
        # Sharpe ratio (assuming risk-free rate = 0)
        sharpe = portfolio_return / portfolio_vol if portfolio_vol > 0 else 0.0
        
        return {
            "expected_return": float(portfolio_return),
            "volatility": float(portfolio_vol),
            "variance": float(portfolio_variance),
            "sharpe_ratio": float(sharpe),
            "weights": {f"asset_{i}": float(w) for i, w in enumerate(weights)}
        }
