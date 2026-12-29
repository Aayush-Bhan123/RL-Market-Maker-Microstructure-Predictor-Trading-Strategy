#!/usr/bin/env python3
"""
Universe Quality Filter
For each candidate pair, score on:
  1. Structural linkage score  — rolling cointegration p-value stability
  2. Liquidity score           — average daily volume relative to universe median
  3. Beta stability score      — rolling 60-day beta std (lower is better)
Output: ranked universe CSV + bar chart.
SPY/IVV is tagged as BENCHMARK and excluded from tradeable universe.
"""

import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "reports")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Universe definition ──────────────────────────────────────────────────────
# SPY/IVV is kept only as BENCHMARK (excluded from trading)
CANDIDATE_PAIRS = [
    ("AAPL", "MSFT"),  # Tech
    ("KO", "PEP"),  # Consumer staples
    ("XOM", "CVX"),  # Energy
    ("JPM", "BAC"),  # Financials
    ("QQQ", "SPY"),  # Broad market
]
BENCHMARK_PAIR = ("SPY", "IVV")

COINT_WIN = 252  # 1-year rolling cointegration window
BETA_WIN = 60  # 60-day rolling beta
COINT_THRESH = 0.10  # p-value threshold for "cointegrated" flag in rolling window


def load_daily(sym: str) -> pd.DataFrame:
    df = pd.read_csv(
        os.path.join(DATA_DIR, f"{sym}_daily.csv.gz"),
        compression="gzip",
        usecols=["date", "close", "volume"],
    )
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset="date", keep="last").set_index("date")
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    df.columns = [f"{c}_{sym}" for c in df.columns]
    return df


def score_pair(
    px_full: pd.DataFrame, vol_full: pd.DataFrame, s1: str, s2: str, is_benchmark: bool = False
) -> dict:
    p1 = px_full[s1].dropna()
    p2 = px_full[s2].dropna()
    v1 = vol_full[s1].dropna()
    v2 = vol_full[s2].dropna()
    common = p1.index.intersection(p2.index)
    if len(common) < COINT_WIN + 10:
        return None
    p1, p2 = p1.loc[common], p2.loc[common]
    v1 = v1.reindex(common).fillna(method="ffill")
    v2 = v2.reindex(common).fillna(method="ffill")

    # ── 1. Structural linkage: fraction of rolling windows where p < threshold ──
    coint_flags = []
    for i in range(COINT_WIN, len(p1) + 1):
        try:
            _, pv, _ = coint(p1.iloc[i - COINT_WIN : i], p2.iloc[i - COINT_WIN : i])
            coint_flags.append(1.0 if pv < COINT_THRESH else 0.0)
        except Exception:
            coint_flags.append(np.nan)
    linkage_score = float(np.nanmean(coint_flags)) if coint_flags else 0.0

    # Also record last rolling p-value
    try:
        _, last_pval, _ = coint(p1.iloc[-COINT_WIN:], p2.iloc[-COINT_WIN:])
    except Exception:
        last_pval = 1.0

    # ── 2. Liquidity: avg of both symbols' ADV ($ million) ───────────────────
    adv1 = float((v1 * p1).mean() / 1e6)
    adv2 = float((v2 * p2).mean() / 1e6)
    avg_adv = (adv1 + adv2) / 2

    # ── 3. Beta stability: std of rolling 60-day beta (lower = more stable) ──
    r1 = p1.pct_change().dropna()
    r2 = p2.pct_change().dropna()
    rc = r1.index.intersection(r2.index)
    r1, r2 = r1.loc[rc], r2.loc[rc]
    betas = []
    for i in range(BETA_WIN, len(r1) + 1):
        x = r1.iloc[i - BETA_WIN : i].values
        y = r2.iloc[i - BETA_WIN : i].values
        if np.std(x) > 0:
            betas.append(float(np.cov(x, y)[0, 1] / np.var(x)))
    beta_std = float(np.std(betas)) if betas else 999.0

    return dict(
        pair=f"{s1}/{s2}",
        is_benchmark=is_benchmark,
        n_obs=len(p1),
        linkage_score=round(linkage_score, 4),  # 0–1, higher = more structurally linked
        last_coint_pval=round(float(last_pval), 4),
        adv1_m=round(adv1, 2),
        adv2_m=round(adv2, 2),
        avg_adv_m=round(avg_adv, 2),
        beta_std=round(beta_std, 4),  # lower = more stable
        gate_open_now=last_pval < COINT_THRESH,
    )


def composite_score(row: pd.Series) -> float:
    """
    Weighted composite: linkage 40% + liquidity 30% + beta_stability 30%
    All normalised 0-1 within universe (caller normalises before calling).
    """
    return 0.40 * row["linkage_norm"] + 0.30 * row["adv_norm"] + 0.30 * row["beta_norm"]


def main():
    # Load all symbols
    all_syms = sorted({s for p in CANDIDATE_PAIRS + [BENCHMARK_PAIR] for s in p})
    daily_data = {s: load_daily(s) for s in all_syms}

    px_full = pd.DataFrame({s: daily_data[s][f"close_{s}"] for s in all_syms})
    vol_full = pd.DataFrame({s: daily_data[s][f"volume_{s}"] for s in all_syms})

    rows = []
    for s1, s2 in CANDIDATE_PAIRS:
        print(f"  Scoring {s1}/{s2} ...")
        r = score_pair(px_full, vol_full, s1, s2, is_benchmark=False)
        if r:
            rows.append(r)

    # Benchmark
    s1b, s2b = BENCHMARK_PAIR
    print(f"  Scoring {s1b}/{s2b} (BENCHMARK) ...")
    r = score_pair(px_full, vol_full, s1b, s2b, is_benchmark=True)
    if r:
        rows.append(r)

    df = pd.DataFrame(rows)

    # Normalise scores within tradeable (non-benchmark) pairs
    tradeable = df[~df["is_benchmark"]].copy()
    benchmark = df[df["is_benchmark"]].copy()

    # linkage: higher is better → normalise 0-1
    mn, mx = tradeable["linkage_score"].min(), tradeable["linkage_score"].max()
    tradeable["linkage_norm"] = (tradeable["linkage_score"] - mn) / (mx - mn + 1e-9)

    # liquidity: higher ADV is better
    mn, mx = tradeable["avg_adv_m"].min(), tradeable["avg_adv_m"].max()
    tradeable["adv_norm"] = (tradeable["avg_adv_m"] - mn) / (mx - mn + 1e-9)

    # beta stability: lower std is better → invert
    mn, mx = tradeable["beta_std"].min(), tradeable["beta_std"].max()
    tradeable["beta_norm"] = 1.0 - (tradeable["beta_std"] - mn) / (mx - mn + 1e-9)

    tradeable["composite_score"] = tradeable.apply(composite_score, axis=1).round(4)
    tradeable = tradeable.sort_values("composite_score", ascending=False)

    # Add benchmark row (not scored)
    benchmark["linkage_norm"] = benchmark["adv_norm"] = benchmark["beta_norm"] = np.nan
    benchmark["composite_score"] = np.nan

    result = pd.concat([tradeable, benchmark], ignore_index=True)

    out_csv = os.path.join(OUT_DIR, "universe_quality_filter.csv")
    result.to_csv(out_csv, index=False)
    print(f"\nUniverse filter saved: {out_csv}")

    # ── Print table ──────────────────────────────────────────────────────────
    show = [
        "pair",
        "is_benchmark",
        "linkage_score",
        "last_coint_pval",
        "avg_adv_m",
        "beta_std",
        "composite_score",
        "gate_open_now",
    ]
    print("\n=== UNIVERSE QUALITY RANKING ===")
    print(result[show].to_string(index=False))
    print("\n  linkage_score : fraction of 252-day windows that are cointegrated (higher=better)")
    print("  last_coint_pval: most recent rolling 1Y cointegration p-value (lower=better)")
    print("  avg_adv_m     : average daily volume in $ millions (higher=better)")
    print("  beta_std      : rolling 60-day beta std dev (lower=more stable)")
    print("  composite     : 40% linkage + 30% liquidity + 30% beta stability")
    print("  gate_open_now : True if currently cointegrated (p < 0.10)")

    # ── Chart ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "Universe Quality Filter\n"
        "(Structural Linkage + Liquidity + Beta Stability)\n"
        "SPY/IVV shown as BENCHMARK — excluded from tradeable universe",
        fontsize=11,
        fontweight="bold",
    )

    t = tradeable.sort_values("composite_score", ascending=False)
    b = benchmark.copy()
    b["pair"] = b["pair"] + "\n(BENCH)"
    all_pairs_plot = pd.concat([t, b])

    def bar_with_bench(ax, data, col, ylabel, title, higher_better=True):
        vals = data[col].values
        pairs = data["pair"].values
        bench = data["is_benchmark"].values
        colors = [
            "#90A4AE"
            if bk
            else (
                "#2196F3"
                if (higher_better and v == max(vals[~bench]))
                else ("#F44336" if (not higher_better and v == min(vals[~bench])) else "#78909C")
            )
            for v, bk in zip(vals, bench)
        ]
        colors = ["#90A4AE" if bk else "#2196F3" for bk, v in zip(bench, vals)]
        # Highlight best tradeable
        if not all(bench):
            trade_vals = [(i, v) for i, (v, bk) in enumerate(zip(vals, bench)) if not bk]
            best_idx = max(trade_vals, key=lambda x: x[1] if higher_better else -x[1])[0]
            colors[best_idx] = "#4CAF50"
        bars = ax.bar(pairs, vals, color=colors, edgecolor="white")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
        for bar, bk in zip(bars, bench):
            if bk:
                bar.set_hatch("//")

    bar_with_bench(
        axes[0, 0],
        all_pairs_plot,
        "linkage_score",
        "Fraction of time cointegrated",
        "Structural Linkage Score\n(higher = better, green = best tradeable)",
    )
    bar_with_bench(
        axes[0, 1],
        all_pairs_plot,
        "last_coint_pval",
        "p-value",
        "Current Rolling Coint p-value\n(lower = better)",
        higher_better=False,
    )
    bar_with_bench(
        axes[1, 0],
        all_pairs_plot,
        "avg_adv_m",
        "ADV ($ million)",
        "Average Daily Volume $ (Liquidity)\n(higher = better)",
    )
    bar_with_bench(
        axes[1, 1],
        all_pairs_plot,
        "beta_std",
        "Beta std dev",
        "Beta Stability (lower = more stable)\n(lower = better)",
        higher_better=False,
    )

    for ax in axes.flat:
        ax.axhline(0, color="black", lw=0.5)

    # Add composite score as text annotation above each bar in top-left chart
    composite_ax = axes[0, 0]
    for i, (_, row) in enumerate(all_pairs_plot.iterrows()):
        if not np.isnan(row.get("composite_score", np.nan)):
            composite_ax.annotate(
                f"★{row['composite_score']:.2f}",
                xy=(i, row["linkage_score"]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color="#1A237E",
            )

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    chart_path = os.path.join(OUT_DIR, "universe_quality_filter.png")
    fig.savefig(chart_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nChart saved: {chart_path}")


if __name__ == "__main__":
    main()
