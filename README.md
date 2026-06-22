# Statistical Arbitrage & Reinforcement Learning Trading System

A live automated pairs-trading system that combines **statistical arbitrage**, **reinforcement learning**, and **multi-layer risk management** to trade equity pairs on Alpaca. The system runs autonomously Monday–Friday during US market hours.

---

## Trading Strategies

### 1. Statistical Arbitrage — Cointegration-Based Pairs Trading

The core strategy exploits **mean reversion** in cointegrated equity pairs.

**How it works:**
- Two stocks with a long-run equilibrium relationship (e.g., GS/MS, NVDA/AMD) temporarily diverge.
- The system detects this divergence via the **spread z-score** (how many standard deviations the spread is from its historical mean).
- When the spread is stretched, the system enters a **market-neutral** position (long the cheap leg, short the expensive leg), profiting when the spread reverts.

**Statistical foundation:**
- **Engle-Granger cointegration test** (p-value < 0.20) — confirms the pair has a stable long-run relationship before trading it.
- **Hedge ratio** (β from OLS regression) — determines the ratio of shares in each leg to be dollar-neutral.
- **Z-score** = (spread − μ) / σ — measures how far the spread has drifted from equilibrium.

**Current pair universe (10 pairs):**

| Pair | Sector | Relationship |
|------|--------|-------------|
| JPM / BAC | Banking | Large-cap bank peers |
| GS / MS | Investment Banking | Bulge bracket peers |
| NVDA / AMD | Semiconductors | GPU/chip competitors |
| AMZN / MSFT | Tech Mega-cap | Cloud infrastructure peers |
| XLE / XOP | Energy | Sector ETF vs. E&P ETF |
| JNJ / PFE | Pharma | Large-cap pharma peers |
| TLT / IEF | Fixed Income | Long-duration vs. intermediate Treasury ETFs |
| KO / PEP | Consumer Staples | Beverage competitors |
| WMT / TGT | Retail | Big-box retail peers |
| XOM / CVX | Oil Majors | Integrated oil peers |

---

### 2. Reinforcement Learning Signal (PPO Policy)

A **Proximal Policy Optimization (PPO)** agent trained on historical spread dynamics provides directional timing signals.

**Architecture:**
- **Observation space:** Normalized spread, z-score, rolling volatility, regime indicator, position state.
- **Action space:** Long / Short / Hold (discrete).
- **Reward function:** Realized P&L of the spread position per timestep, penalized for holding through adverse moves.
- **Training data:** 252 daily bars per pair (≈1 year lookback).

**Multi-Timeframe RL (active in production):**
- **Daily model** (trained on 1-Day bars, 252-bar window): Picks the directional bias for the day — "go long the spread", "go short", or "stay flat".
- **Intraday model** (trained on 15-Min bars, ~780-bar window): Times the entry within the day — confirms the daily direction or signals to wait.
- **Layering logic:** Final entry only fires when **both** models agree. If the daily model says "hold", no entries are taken regardless of intraday.

---

### 3. Hybrid Signal — Cointegration + Z-Score + RL

The production signal combines all three components:

```
Entry requires ALL of:
  ✓ Pair passes cointegration test (p < 0.20)
  ✓ Spread z-score exceeds regime-adjusted threshold
  ✓ RL model agrees with the z-score direction
  
  OR (override rule):
  ✓ |z-score| ≥ 2.0 → enter on z-score alone (RL overridden)
```

**Why the override?** A 2+ sigma dislocation in a verified cointegrated pair has >95% probability of mean reversion. The RL model, trained on limited data, can be overly conservative. When statistics are overwhelming, the system trusts the math over the model.

---

### 4. Volatility-Regime Adaptive Thresholds

A real-time **regime detector** adjusts entry aggressiveness based on current market stress:

| Regime | Stress Score | Entry Gate |z|| Behavior |
|--------|-------------|-----------|----------|
| **Calm** | < 0.34 | > 0.8 | Trade more frequently (markets are mean-reverting) |
| **Normal** | 0.34 – 0.67 | > 1.0 | Standard selectivity |
| **High Stress** | > 0.67 | > 1.5 | Only extreme setups (trending markets hurt pairs) |

**Stress score** blends:
1. **Realized volatility** of SPY (20-day rolling, annualized) — percentile vs. 120-day history.
2. **Vol-ETF proxy** (VXX/VIXY level) — percentile vs. its own recent history.

---

### 5. Dynamic Position Sizing

Entry size scales with conviction (z-score magnitude):

| Z-Score | Size Multiplier | Rationale |
|---------|----------------|-----------|
| |z| < 1.5 | 0.5× (half size) | Low conviction — smaller bet |
| 1.5 ≤ |z| < 2.0 | 1.0× (base size) | Standard conviction |
| 2.0 ≤ |z| < 2.5 | 1.5× | High conviction |
| |z| ≥ 2.5 | 2.0× (max size) | Extreme dislocation — max bet |

Base notional per leg: $250. Max position: $500/leg at 2× multiplier.

---

## Risk Management

### Layer 1: Circuit Breaker
- Monitors SPY and QQQ intraday moves.
- If either moves **±2.5%** in a day: halt new entries, flatten existing positions.
- Prevents trading into a market crash or short squeeze.

### Layer 2: Per-Position Stop-Loss
- Each pair position has a **$75 stop-loss**.
- If unrealized P&L breaches the stop, the pair is closed immediately at market.

### Layer 3: Trend-Day Exit
- If the spread trends against the position for **3+ consecutive cycles** while |z| > 2.0, exit.
- Prevents holding through a structural break in the pair relationship.

### Layer 4: Daily Kill Switch
- If total daily P&L drops below **−$200**, flatten everything and halt for the day.
- Absolute worst-case loss limit.

### Layer 5: Overnight Risk Management
- After **15:45 ET**, the system evaluates whether to flatten before the close:
  - Session P&L < −$100 → flatten.
  - Regime = "high stress" → flatten.
  - Intraday stress spike ≥ 0.25 above morning baseline → flatten.
- Blocks new entries in the final 15 minutes if conditions warrant.
- Optional **hard flatten** at 15:58 ET (unconditional close regardless of P&L).

---

## Execution

- **Order type:** Limit orders at bid-ask midpoint (1¢ improvement toward taker side).
- **Close orders:** Market orders (ensure exits execute immediately).
- **Broker:** Alpaca Paper Trading (REST API, IEX feed).
- **Polling frequency:** Every 60 seconds during market hours.
- **Data source:** 252 daily bars (1-year lookback) for cointegration + z-score computation.

---

## Live Performance (Sample Week)

| Date | Realized P&L | Trades | Pairs Active |
|------|-------------|--------|-------------|
| Mon 2026-06-15 | $0.00 | 0 | — |
| Tue 2026-06-16 | $0.00 | 0 | — |
| Wed 2026-06-17 | +$7.02 | 1 | GS/MS |
| Thu 2026-06-18 | +$9.84 | — | GS/MS, JNJ/PFE |
| Fri 2026-06-19 | $0.00 | 0 | (circuit breaker blocked) |
| Mon 2026-06-22 | +$22.64 realized, +$113.63 unrealized | 2 | NVDA/AMD, JNJ/PFE |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Daily Autorun (launchd, 9:15 AM ET)           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Step 1: Pre-train RL models (PPO, 50K timesteps/pair)          │
│          └── Daily slot + Intraday slot for each pair            │
│                                                                  │
│  Step 2: Trading Session (9:30 AM – 4:00 PM ET)                 │
│          ┌────────────────────────────────────────────┐          │
│          │  Every 60 seconds:                         │          │
│          │  1. Fetch 252 daily bars (Alpaca IEX)      │          │
│          │  2. Cointegration test (Engle-Granger)     │          │
│          │  3. Compute spread z-score                 │          │
│          │  4. Detect volatility regime (SPY + VXX)   │          │
│          │  5. RL signal (daily + intraday models)    │          │
│          │  6. Hybrid decision (z + RL + override)    │          │
│          │  7. Guardrail gauntlet (5 risk layers)     │          │
│          │  8. Execute (limit orders at mid)          │          │
│          └────────────────────────────────────────────┘          │
│                                                                  │
│  Step 3: End-of-day report                                       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

```bash
# Clone and install
git clone <repo-url>
cd RL-Market-Maker-Microstructure-Predictor-Trading-Strategy
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Set Alpaca credentials in .env
echo "ALPACA_API_KEY=your_key" >> .env
echo "ALPACA_API_SECRET=your_secret" >> .env
echo "ALPACA_BASE_URL=https://paper-api.alpaca.markets" >> .env
echo "ALPACA_DATA_BASE_URL=https://data.alpaca.markets" >> .env

# Pre-train RL models
python3 scripts/pretrain_rl.py --multi-timeframe --timesteps 50000

# Run a trading session (waits for market open)
python3 scripts/monday_session.py --signal-mode hybrid --multi-timeframe

# Or dry-run (simulates without placing orders)
python3 scripts/monday_session.py --signal-mode hybrid --multi-timeframe --dry-run --no-wait
```

### Automated Daily Execution

The system is designed to run unattended via macOS `launchd`:

```bash
# Install the launch agent (fires Mon–Fri at 9:15 AM ET)
cp com.aayush.pairs-trading-bot.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.aayush.pairs-trading-bot.plist
```

The autorun script (`scripts/daily_autorun.sh`) handles pre-training, session execution, and end-of-day reporting.

---

## Configuration & Tuning

All parameters are controllable via CLI flags or environment variables:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--signal-mode` | hybrid | `zscore` / `rl` / `hybrid` |
| `--multi-timeframe` | on | Daily + intraday RL layering |
| `--zscore-override` | 2.0 | |z| to bypass RL (0 = disabled) |
| `--overnight-flatten-pnl` | −$100 | Flatten if session P&L below this |
| `--overnight-check-after` | 15:45 | ET time to start EOD risk checks |
| `--breaker-move` | 2.5% | Circuit breaker threshold (SPY/QQQ) |
| `--stop-loss` | $75 | Per-position stop |
| `--daily-loss-limit` | $200 | Kill switch |

Environment variable overrides in `scripts/daily_autorun.sh`:
```bash
MULTI_TIMEFRAME=1          # 1 = use multi-tf RL, 0 = single model
INTRADAY_TIMEFRAME=15Min   # 1Min / 5Min / 15Min / 30Min / 1Hour
ZSCORE_OVERRIDE=2.0        # |z| threshold for RL override
OVERNIGHT_FLATTEN_PNL=-100 # session P&L flatten threshold
HARD_FLATTEN=0             # 1 = always flatten at 15:58
```

---

## Project Structure

```
├── src/
│   ├── live/
│   │   ├── alpaca_paper.py      # Bot: order execution, signal generation, guardrails
│   │   ├── regime.py            # Volatility-regime detector (SPY + VXX)
│   │   ├── guardrails.py        # Circuit breaker, stop-loss, kill switch
│   │   └── rl_signal.py         # PPO model training, inference, save/load
│   ├── analysis/
│   │   └── pairs_trading.py     # Cointegration, z-score, hedge ratio
│   ├── lob/                     # Limit Order Book engine
│   ├── interface/               # REST + WebSocket trading interface
│   ├── strategies/              # Market-making strategies
│   ├── features/                # Microstructure feature extraction
│   └── rl/                      # RL environment (Gym-compatible)
├── scripts/
│   ├── monday_session.py        # Full-day multi-pair session manager
│   ├── pretrain_rl.py           # Pre-market RL model training
│   ├── daily_autorun.sh         # Automated daily execution script
│   ├── scan_universe.py         # Weekly pair universe scanner
│   └── ...                      # Backtests, reports, diagnostics
├── dashboard/
│   └── live_trading.py          # Real-time Dash/Plotly monitoring dashboard
├── config/
│   └── config.yaml              # Base configuration
├── models/rl/                   # Trained RL model weights (.zip + .meta.json)
├── data/live_sessions/          # Daily session logs (JSONL)
└── reports/                     # Backtest results and performance CSVs
```

---

## Infrastructure

| Component | Technology |
|-----------|-----------|
| Language | Python 3.9 |
| RL Framework | Stable-Baselines3 (PPO) |
| Gym Environment | Custom `PairsSignalEnv` |
| Broker API | Alpaca REST (paper trading) |
| Data Feed | Alpaca IEX (free equity feed) |
| Scheduling | macOS launchd (Mon–Fri 9:15 AM ET) |
| Dashboard | Plotly Dash (localhost:8050) |
| Low-Latency Core | Optional C++/Rust matching engine |

---

## Key Concepts for Finance Readers

**Why pairs trading?** It is **market-neutral** — profit comes from the relative relationship between two stocks, not from the direction of the overall market. In a crash, both legs drop together; the spread (which is what we trade) is insulated from broad beta.

**Why RL on top of z-score?** Pure z-score strategies enter too early or too late. The RL agent learns *when* within a dislocation the spread is most likely to revert, adding timing alpha on top of the statistical edge.

**Why the z-score override?** RL models trained on limited data (50K steps ≈ 200 trading days) can be overly conservative. A 3-sigma event in a cointegrated pair is rare and high-probability — the system should not miss it because the model is uncertain.

**Why regime-adaptive thresholds?** Pair relationships break down in high-volatility environments (correlations spike to 1 in a crash). By tightening entry requirements when VIX is elevated, the system avoids entering positions that are likely to diverge further rather than revert.

---

## License

See LICENSE file.

---

**Built for live automated trading — running daily on US equity markets.**
