# Microstructure RL Pivot (1min)

## Problem Statement Shift

From:
- Find cointegrated pairs and trade spread mean reversion.

To:
- Predict short-horizon price movement and order-flow pressure.
- Quote and size around that pressure while controlling inventory and adverse selection.

This pivot is consistent with the observed result that daily cointegration signals are weak in the current regime.

## 1min Feature Pipeline

Implemented in [scripts/research/run_microstructure_pivot.py](../scripts/research/run_microstructure_pivot.py).

Core feature groups:
- Returns and momentum: ret_1m, mom_3, mom_10
- Rolling volatility: vol_15, vol_60
- Volume imbalance: rolling up-volume vs down-volume ratio
- Order-flow proxy: volume-weighted signed notional pressure (ofi_1, ofi_20)
- Spread and mid-price changes: spread_proxy, mid_change_1m
- VWAP distance: vwap_dist from rolling 20-bar VWAP proxy

Target labels:
- fwd_ret_5m: forward 5-minute return
- target_up_5m: binary direction label

## RL Loop Definition

State (s_t):
- Microstructure feature vector from the 1min pipeline
- Current inventory and optional recent price path context

Action (a_t):
- Quote width (half-spread)
- Quote skew (bid/ask asymmetry)
- Quote size
- Optional directional override (buy/sell/hold)

Reward (r_t):
- r_t = realized_pnl_t - lambda_inv * inventory_t^2 - lambda_adv * adverse_selection_t

Where:
- realized_pnl_t is bar-level mark-to-market or execution PnL
- inventory penalty discourages large directional exposure
- adverse selection penalty discourages being run over by informed flow

## Baselines for Backtest Comparison

The pivot runner backtests these on 1min test split:
- always-flat
- momentum_rule
- ofi_threshold_rule
- symmetric_market_maker

Outputs:
- [reports/microstructure_features_1min.csv](../reports/microstructure_features_1min.csv)
- [reports/microstructure_baselines_1min_by_symbol.csv](../reports/microstructure_baselines_1min_by_symbol.csv)
- [reports/microstructure_baselines_1min_summary.csv](../reports/microstructure_baselines_1min_summary.csv)
- [reports/microstructure_baselines_1min_pnl.csv](../reports/microstructure_baselines_1min_pnl.csv)
- [reports/microstructure_baselines_1min.png](../reports/microstructure_baselines_1min.png)

## Dataset-Driven RL Training

Environment implementation:
- [src/rl/microstructure_dataset_env.py](../src/rl/microstructure_dataset_env.py)

Training + evaluation runner:
- [scripts/research/train_microstructure_rl.py](../scripts/research/train_microstructure_rl.py)

Run sequence:
```bash
python3 scripts/research/run_microstructure_pivot.py
python3 scripts/research/train_microstructure_rl.py --timesteps 120000
python3 scripts/research/run_microstructure_rl_sweep_walkforward.py --n-envs 2 --episode-length 390
```

RL outputs:
- [reports/microstructure_rl_by_symbol.csv](../reports/microstructure_rl_by_symbol.csv)
- [reports/microstructure_rl_vs_baselines_by_symbol.csv](../reports/microstructure_rl_vs_baselines_by_symbol.csv)
- [reports/microstructure_rl_vs_baselines_summary.csv](../reports/microstructure_rl_vs_baselines_summary.csv)
- [reports/microstructure_rl_vs_baselines_pnl.csv](../reports/microstructure_rl_vs_baselines_pnl.csv)
- [reports/microstructure_rl_vs_baselines.png](../reports/microstructure_rl_vs_baselines.png)

Sweep + holdout + walk-forward outputs:
- [reports/microstructure_rl_sweep_results.csv](../reports/microstructure_rl_sweep_results.csv)
- [reports/microstructure_rl_holdout_by_symbol.csv](../reports/microstructure_rl_holdout_by_symbol.csv)
- [reports/microstructure_rl_holdout_vs_baselines_by_symbol.csv](../reports/microstructure_rl_holdout_vs_baselines_by_symbol.csv)
- [reports/microstructure_rl_holdout_vs_baselines_summary.csv](../reports/microstructure_rl_holdout_vs_baselines_summary.csv)
- [reports/microstructure_rl_holdout_vs_baselines_pnl.csv](../reports/microstructure_rl_holdout_vs_baselines_pnl.csv)
- [reports/microstructure_rl_walkforward_folds.csv](../reports/microstructure_rl_walkforward_folds.csv)
- [reports/microstructure_rl_walkforward_summary.csv](../reports/microstructure_rl_walkforward_summary.csv)
- [reports/microstructure_rl_holdout_walkforward.png](../reports/microstructure_rl_holdout_walkforward.png)

## Message for Stakeholders

The daily cointegration strategy is confirmed weak in this regime, so I am pivoting the baseline to 1min microstructure signals. Next I will use a volume-weighted order-flow proxy, short-horizon momentum, and spread/volatility features as the state for the RL market-making agent, then compare it against simple rule-based baselines.
