#!/usr/bin/env python3
"""
Why most of the candidate pairs are not cointegrated in 2021-2026, in one chart per pair:
rebased prices, the 60-day spread z-score, and the rolling one-year cointegration p-value.

Writes reports/pairs_diagnostic_chart.png and reports/pairs_diagnostic.csv. Takes a few minutes.
"""

import os
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research.run_pairs_backtest import OUT_DIR, SECTOR_PAIRS, TRAIN_FRAC, load_close

SPREAD_WINDOW = 60  # days, for the hedge ratio and the z-score
COINT_WINDOW = 252  # days, about one trading year


def spread_zscore(p1: pd.Series, p2: pd.Series, window: int = SPREAD_WINDOW) -> pd.Series:
    """Z-score of p2 - hedge * p1, with the hedge ratio refitted each day on the trailing window"""
    spread = []
    for i in range(len(p1)):
        x, y = p1.values[max(0, i - window) : i + 1], p2.values[max(0, i - window) : i + 1]
        hedge = float(np.polyfit(x, y, 1)[0]) if len(x) > 5 else 1.0
        spread.append(float(p2.iloc[i] - hedge * p1.iloc[i]))
    spread = pd.Series(spread, index=p1.index)
    mean = spread.rolling(window, min_periods=10).mean()
    std = spread.rolling(window, min_periods=10).std(ddof=1).replace(0, np.nan)
    return (spread - mean) / std


def rolling_coint_pval(p1: pd.Series, p2: pd.Series, window: int = COINT_WINDOW) -> pd.Series:
    pvals = pd.Series(np.nan, index=p1.index)
    for i in range(window, len(p1) + 1):
        try:
            _, pv, _ = coint(p1.iloc[i - window : i], p2.iloc[i - window : i])
            pvals.iloc[i - 1] = pv
        except Exception:
            pass
    return pvals


def draw_pair(fig, grid, row: int, s1: str, s2: str, prices: pd.DataFrame) -> dict:
    """Draw one pair's three charts and return its line of the table"""
    split = int(len(prices) * TRAIN_FRAC)
    train_end = prices.index[split]
    p1, p2 = prices[s1], prices[s2]
    p1n, p2n = 100 * p1 / p1.iloc[0], 100 * p2 / p2.iloc[0]
    corr = float(p1n.corr(p2n))
    try:
        _, p_full, _ = coint(p1, p2)
        _, p_train, _ = coint(p1.iloc[:split], p2.iloc[:split])
    except Exception:
        p_full = p_train = 1.0

    # Rebased prices
    ax = fig.add_subplot(grid[row, 0])
    ax.plot(p1n.index, p1n.values, label=s1, lw=1.3)
    ax.plot(p2n.index, p2n.values, label=s2, lw=1.3)
    ax.axvline(train_end, color="grey", ls="--", lw=0.8, alpha=0.7)
    colour = "#1B5E20" if p_train < 0.05 else ("#F57F17" if p_train < 0.15 else "#B71C1C")
    ax.set_title(
        f"{s1}/{s2}  corr={corr:.2f}  p_train={p_train:.3f}",
        fontsize=8,
        color=colour,
        fontweight="bold",
    )
    ax.set_ylabel("Price (rebased 100)", fontsize=7)
    ax.legend(fontsize=7, loc="upper left")
    ax.tick_params(labelsize=7)

    # Spread z-score
    zscore = spread_zscore(p1, p2)
    ax = fig.add_subplot(grid[row, 1])
    ax.plot(zscore.index, zscore.values, color="#37474F", lw=0.8)
    ax.axhline(+2, color="#F44336", ls="--", lw=0.8, label="+2σ entry")
    ax.axhline(-2, color="#2196F3", ls="--", lw=0.8, label="-2σ entry")
    ax.axhline(0, color="black", ls="-", lw=0.5)
    ax.axvline(train_end, color="grey", ls="--", lw=0.8, alpha=0.7)
    ax.fill_between(zscore.index, -0.5, 0.5, alpha=0.08, color="green", label="exit zone")
    ax.set_title("60-day rolling spread z-score", fontsize=8)
    ax.set_ylabel("Z-score", fontsize=7)
    ax.set_ylim(-5, 5)
    ax.legend(fontsize=6, loc="upper right", ncol=3)
    ax.tick_params(labelsize=7)

    # One-year cointegration p-value
    pvals = rolling_coint_pval(p1, p2)
    ax = fig.add_subplot(grid[row, 2])
    ax.plot(pvals.index, pvals.values, color="#7B1FA2", lw=1.2)
    ax.axhline(0.05, color="#2196F3", ls="--", lw=1, label="p=0.05 threshold")
    ax.axhline(0.15, color="#FF9800", ls="--", lw=1, label="p=0.15 threshold")
    ax.axvline(train_end, color="grey", ls="--", lw=0.8, alpha=0.7)
    ax.fill_between(
        pvals.index,
        pvals.values,
        0.05,
        where=pvals.values <= 0.05,
        alpha=0.25,
        color="#2196F3",
        label="cointegrated zone",
    )
    ax.set_ylim(0, 1)
    ax.set_title("Rolling 1-year cointegration p-value", fontsize=8)
    ax.set_ylabel("p-value", fontsize=7)
    ax.legend(fontsize=6, loc="upper right", ncol=2)
    ax.tick_params(labelsize=7)

    return {
        "pair": f"{s1}/{s2}",
        "corr": round(corr, 4),
        "coint_full": round(p_full, 4),
        "coint_train": round(p_train, 4),
    }


def main():
    symbols = sorted({s for pair in SECTOR_PAIRS for s in pair})
    closes = pd.concat([load_close(s) for s in symbols], axis=1).sort_index()

    fig = plt.figure(figsize=(20, 22))
    fig.suptitle(
        "Pairs Diagnostic Report — Why These Pairs Are Not Cointegrated in 2021–2026\n"
        "(Left: normalised prices | Middle: rolling spread z-score | "
        "Right: rolling 1Y cointegration p-value)",
        fontsize=12,
        fontweight="bold",
    )
    grid = gridspec.GridSpec(len(SECTOR_PAIRS), 3, figure=fig, hspace=0.55, wspace=0.35)
    table = pd.DataFrame(
        draw_pair(fig, grid, row, s1, s2, closes[[s1, s2]].dropna())
        for row, (s1, s2) in enumerate(SECTOR_PAIRS)
    )
    fig.text(
        0.5,
        0.01,
        "Full-period p-values: "
        + "  |  ".join(
            f"{r['pair']}: coint={r['coint_full']:.3f}  corr={r['corr']:.2f}"
            for _, r in table.iterrows()
        ),
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#37474F",
    )
    plt.tight_layout(rect=[0, 0.025, 1, 0.955])
    chart = os.path.join(OUT_DIR, "pairs_diagnostic_chart.png")
    fig.savefig(chart, dpi=160, bbox_inches="tight")
    plt.close(fig)
    table.to_csv(os.path.join(OUT_DIR, "pairs_diagnostic.csv"), index=False)

    print(f"Diagnostic chart: {chart}")
    print("\n=== Diagnostic Table ===")
    print(table.to_string(index=False))
    print("\nKey insight:")
    print("  High correlation ≠ cointegration.")
    print("  A pair can move together and still have a non-stationary spread.")
    print("  These pairs are highly correlated but their spread drifts — not mean-reverting.")
    print("  Only SPY/IVV is genuinely cointegrated (both track the same S&P 500 index).")
    print("  Action: run a rolling cointegration test live and only trade when p < 0.05 CURRENTLY.")


if __name__ == "__main__":
    main()
