#!/usr/bin/env python3
"""
Microstructure Pivot Runner (1min bars)

Goal shift:
  from pair cointegration search
  to short-horizon pressure/price prediction + market-making controls.

What this script does:
1) Build a 1min microstructure feature pipeline
2) Create short-horizon target labels
3) Backtest simple baselines:
   - always-flat
   - momentum rule
    - volume-weighted flow threshold rule
   - symmetric market maker
4) Export reports for the RL-pivot story
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.research.microstructure import (
    FEATURE_CSV,
    aggregate_summary,
    build_features,
    load_1min,
    run_baselines,
)

OUT_DIR = REPO / "reports"
os.makedirs(OUT_DIR, exist_ok=True)

SYMBOLS = ["AAPL", "BAC", "CVX", "IVV", "JPM", "KO", "MSFT", "PEP", "QQQ", "SPY", "XOM"]

TRAIN_FRAC = 0.60


def run_symbol(symbol: str):
    features = build_features(load_1min(symbol))
    split = int(len(features) * TRAIN_FRAC)
    train, test = features.iloc[:split], features.iloc[split:].reset_index(drop=True)
    return train, test, *run_baselines(test, symbol)


def plot_results(agg_df: pd.DataFrame, pnl_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    # 1) mean sharpe by baseline
    ax = axes[0]
    colors = ["#455A64", "#1E88E5", "#00897B", "#F4511E"]
    ax.bar(agg_df["baseline"], agg_df["mean_sharpe"], color=colors[: len(agg_df)])
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("1min Baselines: Mean Sharpe Across Symbols")
    ax.set_ylabel("Mean annualized Sharpe")
    ax.tick_params(axis="x", rotation=20)

    # 2) aggregate equity by baseline
    ax = axes[1]
    for baseline in sorted(pnl_df["baseline"].unique()):
        sub = pnl_df[pnl_df["baseline"] == baseline].copy()
        grp = sub.groupby("idx", as_index=True)["pnl"].mean().cumsum()
        ax.plot(grp.index, grp.values, label=baseline, lw=1.7)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("1min Baselines: Average Equity Curve")
    ax.set_xlabel("Test bar index")
    ax.set_ylabel("Mean cumulative pnl")
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "microstructure_baselines_1min.png")
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    print("=" * 72)
    print("Microstructure pivot run (1min): feature pipeline + baseline backtests")
    print("=" * 72)

    train_frames: List[pd.DataFrame] = []
    test_frames: List[pd.DataFrame] = []
    summary_rows: List[Dict] = []
    pnl_rows: List[pd.DataFrame] = []

    for sym in SYMBOLS:
        try:
            train_df, test_df, rows, pnl_df = run_symbol(sym)
            train_df = train_df.copy()
            test_df = test_df.copy()
            train_df["split"] = "train"
            test_df["split"] = "test"

            train_frames.append(train_df)
            test_frames.append(test_df)
            summary_rows.extend(rows)
            pnl_rows.append(pnl_df)

            print(
                f"{sym:<5} bars={len(train_df) + len(test_df):>5} "
                f"train={len(train_df):>5} test={len(test_df):>5}"
            )
        except Exception as exc:
            print(f"WARN: skipping {sym}: {exc}")

    if not summary_rows:
        raise RuntimeError("No symbols were processed successfully.")

    feature_df = pd.concat(train_frames + test_frames, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    agg_df = aggregate_summary(summary_df)
    pnl_df = pd.concat(pnl_rows, ignore_index=True)

    feature_path = FEATURE_CSV
    summary_path = os.path.join(OUT_DIR, "microstructure_baselines_1min_by_symbol.csv")
    agg_path = os.path.join(OUT_DIR, "microstructure_baselines_1min_summary.csv")
    pnl_path = os.path.join(OUT_DIR, "microstructure_baselines_1min_pnl.csv")

    feature_cols = [
        "symbol",
        "date",
        "split",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "mid",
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
        "vwap_20",
        "vwap_dist",
        "fwd_ret_5m",
        "target_up_5m",
    ]
    feature_df[feature_cols].to_csv(feature_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    agg_df.to_csv(agg_path, index=False)
    pnl_df.to_csv(pnl_path, index=False)

    chart_path = plot_results(agg_df, pnl_df)

    print("\nSaved reports:")
    print(f"  - {feature_path}")
    print(f"  - {summary_path}")
    print(f"  - {agg_path}")
    print(f"  - {pnl_path}")
    print(f"  - {chart_path}")

    print("\n=== Baseline Summary (mean across symbols) ===")
    print(agg_df.to_string(index=False))


if __name__ == "__main__":
    main()
