# Project Summary

## What Was Built

A simulated exchange with market-making strategies that trade on it (February 2026). For the strategy
research and the paper-trading bot, see [README.md](README.md).

### Core Systems
1. **Limit Order Book (LOB)** - Full matching engine with price-time priority
2. **Trading Interface** - REST API + WebSocket for market data and fills
3. **Risk Manager** - Position limits, P&L stops, order rate limits
4. **Market-Making Strategies** - an RL agent (`rl_mm.py`) and three rules:
   - Symmetric (fixed spread)
   - Inventory-Skew (manages inventory risk)
   - Adaptive Spread (volatility-based)

### Advanced Features
5. **Microstructure Feature Extractor** - Order flow, depth imbalance, volatility
6. **Short-Term Predictor** - ML model for next-period returns
7. **RL Environment** - Gym-compatible environment for training RL agents
8. **Backtest/Replay System** - Deterministic testing on historical/synthetic data
9. **Performance Metrics** - P&L, Sharpe, drawdown, inventory analytics

## File Structure

```
src/
├── lob/              # Limit Order Book & matching
├── interface/       # REST + WebSocket trading API
├── strategies/      # Market-making strategies
├── features/        # Microstructure features
├── predictor/       # ML predictor models
├── rl/             # RL environment
├── backtest/       # Backtest/replay engine
├── risk/           # Risk management
└── metrics/        # Performance analytics

scripts/            # Entry point scripts
examples/           # Example code
config/             # Configuration files
```

## Quick Start Commands

```bash
# Install
pip install -r requirements.txt

# Run interface
python scripts/simulator/run_interface.py

# Run strategy (in another terminal)
python scripts/simulator/run_strategy.py --strategy symmetric

# Train RL agent
python scripts/simulator/train_rl.py --episodes 1000

# Run quick start example
python examples/quick_start.py
```

## Technology Stack

- **Language**: Python 3.11 or 3.12
- **Web Framework**: FastAPI (REST + WebSocket)
- **ML/RL**: PyTorch, stable-baselines3, scikit-learn
- **Data**: NumPy, Pandas
- **Visualization**: Plotly, Matplotlib
- **Deployment**: Docker, docker-compose
