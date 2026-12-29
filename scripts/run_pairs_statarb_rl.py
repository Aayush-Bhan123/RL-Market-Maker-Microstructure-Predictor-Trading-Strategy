#!/usr/bin/env python3
"""
Stat-arb pairs RL market-making: train, walk-forward backtest, dollar PnL reporting.

Uses PairsStatArbEnv to trade the spread between cointegrated pairs.
Reports dollar PnL assuming $1000 initial capital per pair.

Usage:
  python3 scripts/run_pairs_statarb_rl.py --pairs SPY/IVV,XOM/CVX --timesteps 500000
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from statsmodels.tsa.stattools import coint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.rl.pairs_statarb_env import PairsStatArbEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "reports")
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_CSV = os.path.join(OUT_DIR, "microstructure_features_1min.csv")

FEATURE_COLS = [
    "ret_1m",
    "mom_3",
    "mom_10",
    "vol_15",
    "vol_60",
    "volume_imbalance_20",
    "ofi_1",
    "ofi_20",
    "spread_proxy",
    "mid_change_1m",
    "vwap_dist",
]

OUT_FOLDS = os.path.join(OUT_DIR, "pairs_statarb_rl_folds.csv")
OUT_BY_PAIR = os.path.join(OUT_DIR, "pairs_statarb_rl_by_pair.csv")
OUT_SUMMARY = os.path.join(OUT_DIR, "pairs_statarb_rl_summary.csv")
OUT_CHART = os.path.join(OUT_DIR, "pairs_statarb_rl.png")


def annualized_sharpe(ret: pd.Series, bars_per_year: int = 98_280) -> float:
    ret = ret.dropna()
    if len(ret) < 2:
        return 0.0
    s = ret.std(ddof=1)
    if s == 0:
        return 0.0
    return float(np.sqrt(bars_per_year) * ret.mean() / s)


def load_features() -> pd.DataFrame:
    if not os.path.exists(FEATURE_CSV):
        raise FileNotFoundError(f"Missing {FEATURE_CSV}")
    df = pd.read_csv(FEATURE_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df


def estimate_hedge_ratio(leg1_prices: np.ndarray, leg2_prices: np.ndarray) -> float:
    """OLS hedge ratio: leg2 = beta * leg1 + alpha."""
    if len(leg1_prices) < 20:
        return 1.0
    x = leg1_prices.reshape(-1, 1)
    ones = np.ones_like(x)
    A = np.hstack([x, ones])
    result = np.linalg.lstsq(A, leg2_prices, rcond=None)
    return float(result[0][0])


def check_cointegration(leg1_prices: np.ndarray, leg2_prices: np.ndarray) -> float:
    """Return cointegration p-value."""
    try:
        _, pval, _ = coint(leg1_prices, leg2_prices)
        return float(pval)
    except Exception:
        return 1.0


def split_data_by_month(df: pd.DataFrame):
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M")
    months = sorted(df["month"].unique())
    return df, months


def train_model(
    leg1_train: pd.DataFrame,
    leg2_train: pd.DataFrame,
    hedge_ratio: float,
    args,
    seed: int = 42,
) -> PPO:
    env_kwargs = dict(
        leg1_df=leg1_train,
        leg2_df=leg2_train,
        feature_cols=FEATURE_COLS,
        hedge_ratio=hedge_ratio,
        zscore_window=args.zscore_window,
        path_len=10,
        episode_length=args.episode_length,
        train_mode=True,
        width_z_min=0.1,
        width_z_max=3.0,
        size_min=0.1,
        size_max=1.0,
        transaction_cost_bps=args.transaction_cost_bps,
        unhedged_penalty=args.unhedged_penalty,
        inv_penalty=args.inv_penalty,
        inventory_max=args.inventory_max,
        regime_gate=True,
        regime_halflife_max=args.halflife_max,
        initial_capital=args.capital,
        seed=seed,
    )

    def make_env():
        return PairsStatArbEnv(**env_kwargs)

    vec = DummyVecEnv([make_env for _ in range(max(1, args.n_envs))])

    model = PPO(
        "MlpPolicy",
        vec,
        verbose=0,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        seed=seed,
    )
    model.learn(total_timesteps=args.timesteps)
    return model


def eval_pair(
    model: PPO,
    leg1_test: pd.DataFrame,
    leg2_test: pd.DataFrame,
    hedge_ratio: float,
    args,
    kill_window: int = 180,
    kill_pnl: float = -50.0,
) -> Tuple[pd.Series, Dict]:
    env = PairsStatArbEnv(
        leg1_df=leg1_test,
        leg2_df=leg2_test,
        feature_cols=FEATURE_COLS,
        hedge_ratio=hedge_ratio,
        zscore_window=args.zscore_window,
        path_len=10,
        episode_length=max(50, min(len(leg1_test), len(leg2_test)) - 2),
        train_mode=False,
        width_z_min=0.1,
        width_z_max=3.0,
        size_min=0.1,
        size_max=1.0,
        transaction_cost_bps=args.transaction_cost_bps,
        unhedged_penalty=args.unhedged_penalty,
        inv_penalty=args.inv_penalty,
        inventory_max=args.inventory_max,
        regime_gate=True,
        regime_halflife_max=args.halflife_max,
        initial_capital=args.capital,
    )
    obs, _ = env.reset()
    done = False
    dollar_pnls = []
    raw_pnls = []
    kills = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        dollar_pnls.append(float(info["dollar_delta_pnl"]))
        raw_pnls.append(float(info["delta_pnl"]))

        # Kill switch on cumulative dollar PnL (can be disabled)
        if not args.no_kill and len(dollar_pnls) >= kill_window:
            recent = sum(dollar_pnls[-kill_window:])
            if recent <= kill_pnl:
                kills = True
                break

    dollar_s = pd.Series(dollar_pnls)
    raw_s = pd.Series(raw_pnls)

    row = {
        "n_bars": len(dollar_s),
        "total_dollar_pnl": float(dollar_s.sum()),
        "total_raw_pnl": float(raw_s.sum()),
        "sharpe": annualized_sharpe(raw_s),
        "dollar_sharpe": annualized_sharpe(dollar_s),
        "win_rate": float((dollar_s > 0).mean()) if len(dollar_s) > 0 else 0.0,
        "max_drawdown_dollar": float((dollar_s.cumsum() - dollar_s.cumsum().cummax()).min()),
        "kill_triggered": kills,
        "final_equity": args.capital + float(dollar_s.sum()),
    }
    return dollar_s, row


def run_mean_reversion_baseline(
    leg1_test: pd.DataFrame,
    leg2_test: pd.DataFrame,
    hedge_ratio: float,
    zscore_window: int,
    entry_z: float = 1.5,
    exit_z: float = 0.3,
    transaction_cost_bps: float = 1.0,
    capital: float = 1000.0,
) -> Tuple[pd.Series, Dict]:
    """Simple z-score mean-reversion baseline for comparison."""
    merged = (
        pd.merge(
            leg1_test.sort_values("date").reset_index(drop=True),
            leg2_test.sort_values("date").reset_index(drop=True),
            on="date",
            suffixes=("_1", "_2"),
            how="inner",
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    spreads = []
    for i in range(len(merged)):
        m1 = float(merged.iloc[i].get("mid_1", merged.iloc[i].get("close_1", 0)))
        m2 = float(merged.iloc[i].get("mid_2", merged.iloc[i].get("close_2", 0)))
        spreads.append(m2 - hedge_ratio * m1)
    spreads = np.array(spreads)

    pos = 0.0  # spread position
    pnl = []
    for i in range(zscore_window, len(spreads) - 1):
        w = spreads[i - zscore_window : i]
        mu, sigma = np.mean(w), np.std(w, ddof=1)
        if sigma < 1e-12:
            pnl.append(0.0)
            continue
        z = (spreads[i] - mu) / sigma

        old_pos = pos
        if z < -entry_z and pos <= 0:
            pos = 1.0  # buy spread
        elif z > entry_z and pos >= 0:
            pos = -1.0  # sell spread
        elif abs(z) < exit_z:
            pos = 0.0

        # Cost of position change
        trade_size = abs(pos - old_pos)
        m1 = float(merged.iloc[i].get("mid_1", 100.0))
        m2 = float(merged.iloc[i].get("mid_2", 100.0))
        cost = trade_size * (abs(m1 * hedge_ratio) + abs(m2)) * (transaction_cost_bps / 10000.0)

        # PnL from spread move
        spread_move = spreads[i + 1] - spreads[i]
        raw_pnl = pos * spread_move - cost
        # Scale by capital / average leg notional (not spread level)
        avg_leg_notional = (abs(m1) + abs(m2 * hedge_ratio)) / 2.0
        dollar_pnl = raw_pnl * (capital / max(avg_leg_notional, 1e-6))
        pnl.append(dollar_pnl)

    pnl_s = pd.Series(pnl)
    row = {
        "n_bars": len(pnl_s),
        "total_dollar_pnl": float(pnl_s.sum()),
        "sharpe": annualized_sharpe(pnl_s),
        "win_rate": float((pnl_s > 0).mean()) if len(pnl_s) > 0 else 0.0,
        "final_equity": capital + float(pnl_s.sum()),
    }
    return pnl_s, row


def main():
    parser = argparse.ArgumentParser(description="Stat-arb pairs RL market maker")
    parser.add_argument(
        "--pairs",
        type=str,
        default="SPY/IVV,XOM/CVX",
        help="Comma-separated pairs e.g. SPY/IVV,XOM/CVX",
    )
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--episode-length", type=int, default=390)
    parser.add_argument("--zscore-window", type=int, default=60)
    parser.add_argument("--transaction-cost-bps", type=float, default=1.0)
    parser.add_argument("--unhedged-penalty", type=float, default=0.001)
    parser.add_argument("--inv-penalty", type=float, default=0.0001)
    parser.add_argument("--inventory-max", type=float, default=5.0)
    parser.add_argument("--halflife-max", type=float, default=120.0)
    parser.add_argument("--ent-coef", type=float, default=0.008)
    parser.add_argument("--capital", type=float, default=1000.0)
    parser.add_argument("--min-train-months", type=int, default=2)
    parser.add_argument("--kill-window", type=int, default=180)
    parser.add_argument("--kill-pnl", type=float, default=-50.0)
    parser.add_argument("--no-kill", action="store_true", help="Disable kill switch")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading features from {FEATURE_CSV}")
    df = load_features()

    pair_strs = [p.strip() for p in args.pairs.split(",") if "/" in p]
    if not pair_strs:
        raise ValueError("No valid pairs specified. Use format: SPY/IVV,XOM/CVX")

    print(f"Pairs to trade: {pair_strs}")
    print(f"Capital per pair: ${args.capital:.0f}")
    print(f"Training timesteps: {args.timesteps}")

    all_fold_rows = []
    all_pair_rows = []
    all_equity_curves = {}

    for pair_str in pair_strs:
        sym1, sym2 = pair_str.split("/")
        print(f"\n{'=' * 60}")
        print(f"PAIR: {sym1}/{sym2}")
        print(f"{'=' * 60}")

        df1 = df[df["symbol"] == sym1].copy()
        df2 = df[df["symbol"] == sym2].copy()

        if len(df1) < 200 or len(df2) < 200:
            print(f"  Skipping {pair_str}: not enough data (leg1={len(df1)}, leg2={len(df2)})")
            continue

        # Split into months
        df1["month"] = df1["date"].dt.to_period("M")
        df2["month"] = df2["date"].dt.to_period("M")
        common_months = sorted(set(df1["month"].unique()) & set(df2["month"].unique()))
        print(f"  Common months: {[str(m) for m in common_months]}")

        if len(common_months) < args.min_train_months + 1:
            print(f"  Skipping: need at least {args.min_train_months + 1} months")
            continue

        for i in range(args.min_train_months, len(common_months)):
            test_month = common_months[i]
            train_months = common_months[:i]

            leg1_train = df1[df1["month"].isin(train_months)].copy()
            leg2_train = df2[df2["month"].isin(train_months)].copy()
            leg1_test = df1[df1["month"] == test_month].copy()
            leg2_test = df2[df2["month"] == test_month].copy()

            if len(leg1_train) < 200 or len(leg2_train) < 200:
                continue
            if len(leg1_test) < 50 or len(leg2_test) < 50:
                continue

            # Estimate hedge ratio from training data
            merged_train = pd.merge(
                leg1_train[["date", "mid"]].rename(columns={"mid": "mid_1"}),
                leg2_train[["date", "mid"]].rename(columns={"mid": "mid_2"}),
                on="date",
                how="inner",
            )
            if len(merged_train) < 50:
                continue

            hedge_ratio = estimate_hedge_ratio(
                merged_train["mid_1"].values,
                merged_train["mid_2"].values,
            )

            # Check cointegration on training data
            coint_pval = check_cointegration(
                merged_train["mid_1"].values,
                merged_train["mid_2"].values,
            )

            print(f"\n  Test month: {test_month}")
            print(f"    Hedge ratio: {hedge_ratio:.4f}")
            print(f"    Cointegration p-value (train): {coint_pval:.4f}")
            print(f"    Training bars: leg1={len(leg1_train)}, leg2={len(leg2_train)}")

            # Train RL
            print(f"    Training RL ({args.timesteps} steps)...")
            try:
                model = train_model(leg1_train, leg2_train, hedge_ratio, args, seed=args.seed)
            except Exception as e:
                print(f"    Training failed: {e}")
                continue

            # Evaluate RL
            print(f"    Evaluating on {test_month}...")
            try:
                rl_pnl, rl_row = eval_pair(
                    model,
                    leg1_test,
                    leg2_test,
                    hedge_ratio,
                    args,
                    kill_window=args.kill_window,
                    kill_pnl=args.kill_pnl,
                )
            except Exception as e:
                print(f"    Eval failed: {e}")
                continue

            rl_row["pair"] = pair_str
            rl_row["test_month"] = str(test_month)
            rl_row["hedge_ratio"] = hedge_ratio
            rl_row["coint_pval"] = coint_pval
            rl_row["strategy"] = "rl_statarb"

            # Baseline: simple z-score mean reversion
            try:
                bl_pnl, bl_row = run_mean_reversion_baseline(
                    leg1_test,
                    leg2_test,
                    hedge_ratio,
                    zscore_window=args.zscore_window,
                    transaction_cost_bps=args.transaction_cost_bps,
                    capital=args.capital,
                )
            except Exception as e:
                bl_pnl = pd.Series([0.0])
                bl_row = {
                    "total_dollar_pnl": 0.0,
                    "sharpe": 0.0,
                    "win_rate": 0.0,
                    "final_equity": args.capital,
                    "n_bars": 0,
                }

            bl_row["pair"] = pair_str
            bl_row["test_month"] = str(test_month)
            bl_row["hedge_ratio"] = hedge_ratio
            bl_row["coint_pval"] = coint_pval
            bl_row["strategy"] = "zscore_baseline"

            all_pair_rows.append(rl_row)
            all_pair_rows.append(bl_row)

            # Fold summary
            fold = {
                "pair": pair_str,
                "test_month": str(test_month),
                "hedge_ratio": hedge_ratio,
                "coint_pval": coint_pval,
                "rl_dollar_pnl": rl_row["total_dollar_pnl"],
                "rl_sharpe": rl_row.get("dollar_sharpe", rl_row["sharpe"]),
                "rl_win_rate": rl_row["win_rate"],
                "rl_final_equity": rl_row["final_equity"],
                "rl_kill": rl_row.get("kill_triggered", False),
                "bl_dollar_pnl": bl_row["total_dollar_pnl"],
                "bl_sharpe": bl_row["sharpe"],
                "bl_final_equity": bl_row["final_equity"],
                "rl_beats_baseline": rl_row["total_dollar_pnl"] > bl_row["total_dollar_pnl"],
                "rl_profitable": rl_row["total_dollar_pnl"] > 0,
            }
            all_fold_rows.append(fold)

            # Store equity curve
            key = f"{pair_str}_{test_month}"
            all_equity_curves[key] = {
                "rl": list((args.capital + rl_pnl.cumsum()).values),
                "bl": list((args.capital + bl_pnl.cumsum()).values),
            }

            print(
                f"    RL:       ${rl_row['total_dollar_pnl']:+.2f}  (final ${rl_row['final_equity']:.2f}, "
                f"Sharpe={rl_row['sharpe']:.2f}, WR={rl_row['win_rate']:.1%}, kill={rl_row.get('kill_triggered', False)})"
            )
            print(
                f"    Baseline: ${bl_row['total_dollar_pnl']:+.2f}  (final ${bl_row['final_equity']:.2f}, "
                f"Sharpe={bl_row['sharpe']:.2f}, WR={bl_row['win_rate']:.1%})"
            )

    # Save results
    folds_df = pd.DataFrame(all_fold_rows)
    pairs_df = pd.DataFrame(all_pair_rows)

    folds_df.to_csv(OUT_FOLDS, index=False)
    pairs_df.to_csv(OUT_BY_PAIR, index=False)

    if folds_df.empty:
        summary = pd.DataFrame([{"status": "no_folds_completed"}])
    else:
        rl_folds = folds_df.copy()
        summary = pd.DataFrame(
            [
                {
                    "n_folds": len(rl_folds),
                    "n_pairs": len(pair_strs),
                    "capital_per_pair": args.capital,
                    "mean_rl_dollar_pnl": float(rl_folds["rl_dollar_pnl"].mean()),
                    "total_rl_dollar_pnl": float(rl_folds["rl_dollar_pnl"].sum()),
                    "mean_bl_dollar_pnl": float(rl_folds["bl_dollar_pnl"].mean()),
                    "total_bl_dollar_pnl": float(rl_folds["bl_dollar_pnl"].sum()),
                    "mean_rl_sharpe": float(rl_folds["rl_sharpe"].mean()),
                    "rl_profitable_fold_rate": float(rl_folds["rl_profitable"].mean()),
                    "rl_beats_baseline_rate": float(rl_folds["rl_beats_baseline"].mean()),
                    "mean_rl_win_rate": float(rl_folds["rl_win_rate"].mean()),
                    "mean_rl_final_equity": float(rl_folds["rl_final_equity"].mean()),
                }
            ]
        )

    summary.to_csv(OUT_SUMMARY, index=False)

    # Plot
    n_curves = len(all_equity_curves)
    fig, axes = plt.subplots(
        2, max(1, (n_curves + 1) // 2), figsize=(7 * max(1, (n_curves + 1) // 2), 10), squeeze=False
    )
    fig.suptitle(
        f"Stat-Arb Pairs RL Market Maker — ${args.capital:.0f} Capital\n"
        f"Pairs: {', '.join(pair_strs)} | {args.timesteps} training steps",
        fontsize=12,
        fontweight="bold",
    )

    for idx, (key, curves) in enumerate(sorted(all_equity_curves.items())):
        ax = axes[idx // axes.shape[1], idx % axes.shape[1]]
        rl_eq = curves["rl"]
        bl_eq = curves["bl"]
        ax.plot(rl_eq, label="RL Stat-Arb", color="blue", lw=1.5)
        ax.plot(bl_eq, label="Z-Score Baseline", color="orange", lw=1.2)
        ax.axhline(args.capital, color="black", ls="--", lw=0.8, label=f"Start ${args.capital:.0f}")
        ax.set_title(key, fontsize=10)
        ax.set_xlabel("Bars")
        ax.set_ylabel("Equity ($)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    # Hide unused axes
    for idx in range(n_curves, axes.shape[0] * axes.shape[1]):
        axes[idx // axes.shape[1], idx % axes.shape[1]].axis("off")

    plt.tight_layout()
    fig.savefig(OUT_CHART, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\n{'=' * 60}")
    print("SAVED OUTPUTS:")
    print(f"  {OUT_FOLDS}")
    print(f"  {OUT_BY_PAIR}")
    print(f"  {OUT_SUMMARY}")
    print(f"  {OUT_CHART}")

    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(summary.to_string(index=False))

    if not folds_df.empty:
        print(f"\n  Starting capital per pair: ${args.capital:.0f}")
        total_rl = float(folds_df["rl_dollar_pnl"].sum())
        total_bl = float(folds_df["bl_dollar_pnl"].sum())
        print(f"  Total RL dollar PnL:      ${total_rl:+.2f}")
        print(f"  Total Baseline dollar PnL: ${total_bl:+.2f}")
        profitable_folds = folds_df["rl_profitable"].sum()
        print(f"  Profitable folds:          {int(profitable_folds)}/{len(folds_df)}")
        if total_rl > 0:
            print(
                f"\n  *** RL IS PROFITABLE: ${args.capital:.0f} → ${args.capital + total_rl:.2f} ***"
            )
        else:
            print(f"\n  RL net negative: ${args.capital:.0f} → ${args.capital + total_rl:.2f}")


if __name__ == "__main__":
    main()
