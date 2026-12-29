# Order Book Simulator: Components

A simulated exchange with market-making strategies that trade on it, from February 2026. It is a
test bed: prices are synthetic, or real quotes with synthetic depth around them, and nothing here
reaches a real market.

For the strategy research and the paper-trading bot, see [README.md](README.md).

---

## 📦 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    STRATEGY LAYER                            │
│  • Symmetric Market Maker                                    │
│  • Inventory-Skew Market Maker                               │
│  • Adaptive Spread Market Maker                              │
│  • RL-Based Market Maker                                     │
└──────────────────────┬──────────────────────────────────────┘
                       │ REST + WebSocket
┌──────────────────────▼──────────────────────────────────────┐
│              TRADING INTERFACE                                │
│  • REST API (order submission, queries)                      │
│  • WebSocket (real-time market data, fills)                  │
│  • Risk Manager (position limits, P&L stops)                 │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│            MATCHING ENGINE / LOB                              │
│  • Price-time priority matching                              │
│  • Partial fills support                                     │
│  • Market & limit orders                                     │
│  • Python + C++ implementations                              │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│              MARKET DATA SOURCES                              │
│  • Synthetic (for development)                               │
│  • Yahoo Finance (real data, free)                           │
│  • Alpha Vantage (real data, API key)                         │
└─────────────────────────────────────────────────────────────┘
```

---

## 🏗️ Components

### 1. **Limit Order Book (LOB) & Matching Engine**
**Location**: `src/lob/order_book.py`

**Features**:
- Price-time priority matching
- Partial fills
- Market and limit orders
- Real-time book snapshots (L1/L2)
- Order cancellation
- Fill history tracking

**Performance**: measured in [core/cpp/README.md](core/cpp/README.md)

### 2. **Trading Interface (REST + WebSocket)**
**Location**: `src/interface/trading_interface.py`

**REST API Endpoints**:
- `POST /order` - Submit orders
- `POST /cancel/{order_id}` - Cancel orders
- `GET /book` - Get order book snapshot
- `GET /order/{order_id}` - Get order status
- `GET /fills/{client_id}` - Get fill history
- `GET /risk/{client_id}` - Get risk state

**WebSocket Endpoints**:
- `ws://.../ws/md` - Real-time market data (L1/L2)
- `ws://.../ws/fills/{client_id}` - Fill notifications

**Features**:
- Real-time market data feed
- Order lifecycle management (ACK → Fill → Cancel)
- Risk controls integration
- Multi-client support

### 3. **Risk Management System**
**Location**: `src/risk/risk_manager.py`

**Controls**:
- Position limit per client (filled position; resting orders are not counted)
- Daily loss limit, from realized and unrealized P&L; blocks the client
- Order rate and order size limits
- Price bounds: orders must be within 5% of mid

### 4. **Market-Making Strategies**
**Location**: `src/strategies/`

**Implemented Strategies**:

1. **Symmetric Market Maker** (`symmetric_mm.py`)
   - Fixed spread around mid-price
   - Simple baseline strategy

2. **Inventory-Skew Market Maker** (`inventory_skew_mm.py`)
   - Moves both quotes away from its inventory

3. **Adaptive Spread Market Maker** (`adaptive_spread_mm.py`)
   - Adjusts spread based on volatility
   - EWMA volatility estimation
   - Tighter spreads in low vol, wider in high vol

4. **RL-Based Market Maker** (`rl_mm.py`)
   - Quotes with an agent trained by `scripts/simulator/train_rl.py`
   - Observes microstructure features and its inventory

### 5. **Microstructure Feature Extraction**
**Location**: `src/features/microstructure.py`

**Features Extracted**:
- Spread (absolute & relative)
- Depth imbalance (bid vs ask depth)
- Order flow imbalance (OFI)
- Price momentum (1s, 5s returns)
- Realized volatility (EWMA)
- Weighted mid price
- Volume statistics

**Used by**: RL agent, predictor models, strategies

### 6. **Short-Term Predictor**
**Location**: `src/predictor/short_term_predictor.py`

**Capabilities**:
- Neural network (PyTorch) or Random Forest
- Predicts the next move of the mid, in ticks
- Trained on microstructure features

**Integration**: Optional input to the RL agent (`train_rl.py --use-predictor`). On the simulated
market it has nothing to find, because the price is a random walk.

### 7. **Reinforcement Learning Environment**
**Location**: `src/rl/lob_env.py`

**Gym-Compatible Environment**:
- **Observation**: 11 microstructure features + inventory, and the predictor's forecast if used
- **Action**: Bid/ask offsets + quote size (3D continuous)
- **Reward**: Change in P&L, in ticks, less a quadratic inventory penalty
- **Training**: PPO algorithm (stable-baselines3)

Details and results: [docs/RL_AGENT_GUIDE.md](docs/RL_AGENT_GUIDE.md)

### 8. **Backtest/Replay System**
**Location**: `src/backtest/replay.py`

**Capabilities**:
- Replay historical/synthetic ticks
- Deterministic testing
- Same code path as live trading
- Performance metrics computation

**Features**:
- Tick-by-tick replay
- Fill tracking
- P&L calculation
- Inventory monitoring

### 9. **Performance Metrics & Analytics**
**Location**: `src/metrics/performance.py`

**Metrics Computed**:
- Realized P&L (mean, median, distribution)
- Sharpe ratio (risk-adjusted returns)
- Maximum drawdown
- Fill rate & fill imbalance
- Time-weighted average inventory
- Spread statistics

### 10. **Real Market Data Integration**
**Location**: `src/data/market_data_source.py`

**Supported Sources**:
- **Yahoo Finance**: Free, no API key, real prices
- **Alpha Vantage**: Free tier, API key required
- **Synthetic**: For development/testing

**Features**:
- Real-time quote fetching
- Historical data retrieval
- Automatic integration with trading interface

### 11. **C++ Low-Latency Core** (Optional)
**Location**: `core/cpp/`

**Implementation**:
- C++ matching engine
- Python bindings (pybind11)
- Drop-in replacement for Python LOB (`tests/test_order_book.py` holds both to the same behaviour)
- Not used by default; build it first ([core/cpp/README.md](core/cpp/README.md))

---

## 📚 Documentation

### Complete Documentation Set
1. **README.md** - Main project documentation
2. **PROJECT_OVERVIEW.md** - This file
3. **docs/RL_AGENT_GUIDE.md** - RL training guide
4. **docs/REAL_DATA_INTEGRATION.md** - Real data setup
5. **docs/DATA_SOURCES.md** - Data source details
6. **docs/ASSET_CLASS_CONFIG.md** - Equities vs commodities
7. **docs/LOW_LATENCY_ARCHITECTURE.md** - C++ integration
8. **docs/PYTHON_CPP_INTEGRATION.md** - Python + C++ guide
9. **docs/MIGRATION_PLAN.md** - Migration strategies

### Examples & Scripts
- `examples/quick_start.py` - Quick demo
- `examples/use_real_data.py` - Real data examples
- `scripts/simulator/run_interface.py` - Start interface
- `scripts/simulator/run_strategy.py` - Run strategies
- `scripts/simulator/train_rl.py` - Train RL agent
