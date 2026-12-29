#!/usr/bin/env python3
"""
Train and evaluate PPO on 1min microstructure dataset features.

Consumes output from scripts/run_microstructure_pivot.py and produces:
  - reports/microstructure_rl_by_symbol.csv
  - reports/microstructure_rl_vs_baselines_by_symbol.csv
  - reports/microstructure_rl_vs_baselines_summary.csv
  - reports/microstructure_rl_vs_baselines_pnl.csv
  - reports/microstructure_rl_vs_baselines.png
"""

import argparse
import os
import sys
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.rl.microstructure_dataset_env import MicrostructureDatasetMMEnv


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "reports")
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURE_CSV = os.path.join(OUT_DIR, "microstructure_features_1min.csv")
BASELINE_BY_SYMBOL_CSV = os.path.join(OUT_DIR, "microstructure_baselines_1min_by_symbol.csv")
BASELINE_PNL_CSV = os.path.join(OUT_DIR, "microstructure_baselines_1min_pnl.csv")

RL_BY_SYMBOL_CSV = os.path.join(OUT_DIR, "microstructure_rl_by_symbol.csv")
RL_VS_BY_SYMBOL_CSV = os.path.join(OUT_DIR, "microstructure_rl_vs_baselines_by_symbol.csv")
RL_VS_SUMMARY_CSV = os.path.join(OUT_DIR, "microstructure_rl_vs_baselines_summary.csv")
RL_VS_PNL_CSV = os.path.join(OUT_DIR, "microstructure_rl_vs_baselines_pnl.csv")
RL_VS_CHART = os.path.join(OUT_DIR, "microstructure_rl_vs_baselines.png")

MODEL_PATH = os.path.join(MODELS_DIR, "ppo_microstructure_mm")


def annualized_sharpe(ret: pd.Series, bars_per_year: int = 98_280) -> float:
    ret = ret.dropna()
    if len(ret) < 2:
        return 0.0
    std = ret.std(ddof=1)
    if std == 0:
        return 0.0
    return float(np.sqrt(bars_per_year) * ret.mean() / std)


def max_drawdown(pnl: pd.Series) -> float:
    eq = pnl.cumsum()
    dd = eq - eq.cummax()
    return float(dd.min()) if len(dd) else 0.0


def aggregate_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    return (
        summary_df.groupby("baseline", as_index=False)
        .agg(
            symbols=("symbol", "nunique"),
            mean_total_pnl=("total_pnl", "mean"),
            median_total_pnl=("total_pnl", "median"),
            mean_sharpe=("sharpe", "mean"),
            median_sharpe=("sharpe", "median"),
            mean_max_drawdown=("max_drawdown", "mean"),
            mean_win_rate=("win_rate", "mean"),
        )
        .sort_values("mean_sharpe", ascending=False)
    )


def load_feature_dataset() -> pd.DataFrame:
    if not os.path.exists(FEATURE_CSV):
        raise FileNotFoundError(
            f"Missing {FEATURE_CSV}. Run /usr/bin/python3 scripts/run_microstructure_pivot.py first."
        )
    df = pd.read_csv(FEATURE_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df


def build_frames_by_symbol(df: pd.DataFrame, split: str) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for sym, g in df[df["split"] == split].groupby("symbol"):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) >= 128:
            out[sym] = g
    return out


def evaluate_symbol(
    model: PPO,
    symbol: str,
    df: pd.DataFrame,
    feature_cols: List[str],
    path_len: int,
) -> (Dict, pd.DataFrame):
    env = MicrostructureDatasetMMEnv(
        symbol_frames={symbol: df},
        feature_cols=feature_cols,
        path_len=path_len,
        episode_length=max(50, len(df) - 2),
        train_mode=False,
        fixed_symbol=symbol,
    )

    obs, _ = env.reset()
    done = False
    pnl_list = []
    rewards = []
    inventories = []
    fills = []
    widths = []

    idx = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)
        pnl_list.append(float(info["delta_pnl"]))
        rewards.append(float(reward))
        inventories.append(abs(float(info["inventory"])))
        fills.append(int(info["fills"]))
        widths.append(float(info["width_bps"]))
        idx += 1

    pnl = pd.Series(pnl_list)
    row = {
        "symbol": symbol,
        "baseline": "rl_market_maker",
        "n_bars": int(len(pnl)),
        "total_pnl": float(pnl.sum()),
        "sharpe": float(annualized_sharpe(pnl)),
        "max_drawdown": float(max_drawdown(pnl)),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else 0.0,
        "avg_abs_inventory": float(np.mean(inventories)) if inventories else 0.0,
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "fill_rate": float(np.mean(fills)) if fills else 0.0,
        "mean_width_bps": float(np.mean(widths)) if widths else 0.0,
    }

    pnl_df = pd.DataFrame(
        {
            "symbol": symbol,
            "baseline": "rl_market_maker",
            "idx": np.arange(len(pnl)),
            "pnl": pnl.values,
        }
    )
    return row, pnl_df


def plot_results(agg_df: pd.DataFrame, pnl_df: pd.DataFrame, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    ax = axes[0]
    colors = ["#455A64", "#1E88E5", "#00897B", "#F4511E", "#6A1B9A"]
    ax.bar(agg_df["baseline"], agg_df["mean_sharpe"], color=colors[: len(agg_df)])
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("1min RL vs Baselines: Mean Sharpe Across Symbols")
    ax.set_ylabel("Mean annualized Sharpe")
    ax.tick_params(axis="x", rotation=25)

    ax = axes[1]
    for baseline in sorted(pnl_df["baseline"].unique()):
        sub = pnl_df[pnl_df["baseline"] == baseline].copy()
        grp = sub.groupby("idx", as_index=True)["pnl"].mean().cumsum()
        lw = 2.2 if baseline == "rl_market_maker" else 1.5
        ax.plot(grp.index, grp.values, label=baseline, lw=lw)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("1min RL vs Baselines: Average Equity Curve")
    ax.set_xlabel("Test bar index")
    ax.set_ylabel("Mean cumulative pnl")
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train PPO on microstructure feature dataset")
    parser.add_argument("--timesteps", type=int, default=120_000, help="PPO total timesteps")
    parser.add_argument("--episode-length", type=int, default=390, help="Episode bars (train mode)")
    parser.add_argument(
        "--path-len", type=int, default=10, help="Recent return path length in state"
    )
    parser.add_argument("--n-envs", type=int, default=4, help="Vectorized env count")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print("Loading feature dataset...")
    feat = load_feature_dataset()

    feature_cols = [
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

    missing = [c for c in feature_cols if c not in feat.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    train_frames = build_frames_by_symbol(feat, "train")
    test_frames = build_frames_by_symbol(feat, "test")
    if not train_frames or not test_frames:
        raise RuntimeError("No train/test symbol frames found in microstructure_features_1min.csv")

    print(f"Train symbols: {sorted(train_frames.keys())}")
    print(f"Test symbols:  {sorted(test_frames.keys())}")

    def make_env():
        return MicrostructureDatasetMMEnv(
            symbol_frames=train_frames,
            feature_cols=feature_cols,
            path_len=args.path_len,
            episode_length=args.episode_length,
            train_mode=True,
            seed=args.seed,
        )

    print("Creating vectorized env...")
    vec_env = DummyVecEnv([make_env for _ in range(max(1, args.n_envs))])

    print("Initializing PPO...")
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        seed=args.seed,
    )

    print(f"Training for {args.timesteps:,} timesteps...")
    model.learn(total_timesteps=args.timesteps)

    model.save(MODEL_PATH)
    print(f"Saved model: {MODEL_PATH}.zip")

    print("Evaluating model on test split by symbol...")
    rl_rows = []
    rl_pnl_rows = []
    for sym in sorted(test_frames.keys()):
        row, pnl_df = evaluate_symbol(model, sym, test_frames[sym], feature_cols, args.path_len)
        rl_rows.append(row)
        rl_pnl_rows.append(pnl_df)
        print(
            f"{sym:<5} RL Sharpe={row['sharpe']:+.3f}  PnL={row['total_pnl']:+.6f}  "
            f"fill_rate={row['fill_rate']:.3f}  inv={row['avg_abs_inventory']:.3f}"
        )

    rl_by_symbol = pd.DataFrame(rl_rows).sort_values("sharpe", ascending=False)
    rl_by_symbol.to_csv(RL_BY_SYMBOL_CSV, index=False)

    # Merge with existing baselines
    if not os.path.exists(BASELINE_BY_SYMBOL_CSV) or not os.path.exists(BASELINE_PNL_CSV):
        raise FileNotFoundError(
            "Missing baseline outputs. Run /usr/bin/python3 scripts/run_microstructure_pivot.py first."
        )

    baseline_by_symbol = pd.read_csv(BASELINE_BY_SYMBOL_CSV)
    baseline_pnl = pd.read_csv(BASELINE_PNL_CSV)

    combined_by_symbol = pd.concat(
        [baseline_by_symbol, rl_by_symbol], ignore_index=True, sort=False
    )
    combined_by_symbol.to_csv(RL_VS_BY_SYMBOL_CSV, index=False)

    rl_pnl = pd.concat(rl_pnl_rows, ignore_index=True)
    combined_pnl = pd.concat([baseline_pnl, rl_pnl], ignore_index=True)
    combined_pnl.to_csv(RL_VS_PNL_CSV, index=False)

    summary = aggregate_summary(combined_by_symbol)
    summary.to_csv(RL_VS_SUMMARY_CSV, index=False)

    plot_results(summary, combined_pnl, RL_VS_CHART)

    print("\nSaved RL outputs:")
    print(f"  - {RL_BY_SYMBOL_CSV}")
    print(f"  - {RL_VS_BY_SYMBOL_CSV}")
    print(f"  - {RL_VS_SUMMARY_CSV}")
    print(f"  - {RL_VS_PNL_CSV}")
    print(f"  - {RL_VS_CHART}")

    print("\n=== RL vs Baseline Summary (mean across symbols) ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
