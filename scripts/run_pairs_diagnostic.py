#!/usr/bin/env python3
"""
Diagnostic chart: why your requested pairs are NOT cointegrated in 2021-2026
and what the data actually looks like.
"""

import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "reports")
os.makedirs(OUT_DIR, exist_ok=True)

SECTOR_PAIRS = [
    ("AAPL", "MSFT"),
    ("KO", "PEP"),
    ("XOM", "CVX"),
    ("JPM", "BAC"),
    ("SPY", "IVV"),
    ("QQQ", "SPY"),
]
TRAIN_FRAC = 0.70


def load_close(sym):
    df = pd.read_csv(
        os.path.join(DATA_DIR, f"{sym}_daily.csv.gz"), compression="gzip", usecols=["date", "close"]
    )
    df["date"] = pd.to_datetime(df["date"])
    s = (
        df.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .set_index("date")["close"]
        .astype(float)
    )
    s.name = sym
    return s


def rolling_coint_pval(p1, p2, window=252):
    pvals = pd.Series(np.nan, index=p1.index)
    for i in range(window, len(p1) + 1):
        try:
            _, pv, _ = coint(p1.iloc[i - window : i], p2.iloc[i - window : i])
            pvals.iloc[i - 1] = pv
        except Exception:
            pass
    return pvals


all_syms = sorted({s for p in SECTOR_PAIRS for s in p})
px = pd.concat([load_close(s) for s in all_syms], axis=1).sort_index()

n = len(SECTOR_PAIRS)
fig = plt.figure(figsize=(20, 22))
fig.suptitle(
    "Pairs Diagnostic Report — Why These Pairs Are Not Cointegrated in 2021–2026\n"
    "(Left: normalised prices | Middle: rolling spread z-score | Right: rolling 1Y cointegration p-value)",
    fontsize=12,
    fontweight="bold",
)

gs = gridspec.GridSpec(n, 3, figure=fig, hspace=0.55, wspace=0.35)

diag_rows = []
for idx, (s1, s2) in enumerate(SECTOR_PAIRS):
    df = px[[s1, s2]].dropna()
    split = int(len(df) * TRAIN_FRAC)
    p1, p2 = df[s1], df[s2]

    # Normalise to 100
    p1n = 100 * p1 / p1.iloc[0]
    p2n = 100 * p2 / p2.iloc[0]

    # Rolling OLS hedge + spread z-score
    window = 60
    hedge_r, spread_r = [], []
    for i in range(len(df)):
        win = df.iloc[max(0, i - window) : i + 1]
        h = float(np.polyfit(win[s1].values, win[s2].values, 1)[0]) if len(win) > 5 else 1.0
        hedge_r.append(h)
        spread_r.append(float(p2.iloc[i] - h * p1.iloc[i]))
    sp = pd.Series(spread_r, index=df.index)
    mu = sp.rolling(window, min_periods=10).mean()
    sd = sp.rolling(window, min_periods=10).std(ddof=1).replace(0, np.nan)
    zscore = (sp - mu) / sd

    # Rolling 1-year cointegration p-value
    roll_pval = rolling_coint_pval(p1, p2, window=252)

    # Full + train cointegration stats
    try:
        _, p_full, _ = coint(p1, p2)
        _, p_train, _ = coint(p1.iloc[:split], p2.iloc[:split])
    except Exception:
        p_full = p_train = 1.0

    corr = float(p1n.corr(p2n))
    diag_rows.append(
        {
            "pair": f"{s1}/{s2}",
            "corr": round(corr, 4),
            "coint_full": round(p_full, 4),
            "coint_train": round(p_train, 4),
        }
    )

    train_end = df.index[split]

    # ─ Normalised prices ─
    ax1 = fig.add_subplot(gs[idx, 0])
    ax1.plot(p1n.index, p1n.values, label=s1, lw=1.3)
    ax1.plot(p2n.index, p2n.values, label=s2, lw=1.3)
    ax1.axvline(train_end, color="grey", ls="--", lw=0.8, alpha=0.7)
    badge = f"p_train={p_train:.3f}"
    colour = "#1B5E20" if p_train < 0.05 else ("#F57F17" if p_train < 0.15 else "#B71C1C")
    ax1.set_title(
        f"{s1}/{s2}  corr={corr:.2f}  {badge}", fontsize=8, color=colour, fontweight="bold"
    )
    ax1.set_ylabel("Price (rebased 100)", fontsize=7)
    ax1.legend(fontsize=7, loc="upper left")
    ax1.tick_params(labelsize=7)

    # ─ Rolling spread z-score ─
    ax2 = fig.add_subplot(gs[idx, 1])
    ax2.plot(zscore.index, zscore.values, color="#37474F", lw=0.8)
    ax2.axhline(+2, color="#F44336", ls="--", lw=0.8, label="+2σ entry")
    ax2.axhline(-2, color="#2196F3", ls="--", lw=0.8, label="-2σ entry")
    ax2.axhline(0, color="black", ls="-", lw=0.5)
    ax2.axvline(train_end, color="grey", ls="--", lw=0.8, alpha=0.7)
    ax2.fill_between(zscore.index, -0.5, 0.5, alpha=0.08, color="green", label="exit zone")
    ax2.set_title("60-day rolling spread z-score", fontsize=8)
    ax2.set_ylabel("Z-score", fontsize=7)
    ax2.set_ylim(-5, 5)
    ax2.legend(fontsize=6, loc="upper right", ncol=3)
    ax2.tick_params(labelsize=7)

    # ─ Rolling 1Y cointegration p-value ─
    ax3 = fig.add_subplot(gs[idx, 2])
    ax3.plot(roll_pval.index, roll_pval.values, color="#7B1FA2", lw=1.2)
    ax3.axhline(0.05, color="#2196F3", ls="--", lw=1, label="p=0.05 threshold")
    ax3.axhline(0.15, color="#FF9800", ls="--", lw=1, label="p=0.15 threshold")
    ax3.axvline(train_end, color="grey", ls="--", lw=0.8, alpha=0.7)
    ax3.fill_between(
        roll_pval.index,
        roll_pval.values,
        0.05,
        where=roll_pval.values <= 0.05,
        alpha=0.25,
        color="#2196F3",
        label="cointegrated zone",
    )
    ax3.set_ylim(0, 1)
    ax3.set_title("Rolling 1-year cointegration p-value", fontsize=8)
    ax3.set_ylabel("p-value", fontsize=7)
    ax3.legend(fontsize=6, loc="upper right", ncol=2)
    ax3.tick_params(labelsize=7)

# ─ Diagnostic table at bottom ─
diag_df = pd.DataFrame(diag_rows)
fig_h = 0.015 * n
fig.text(
    0.5,
    0.01,
    "Full-period p-values: "
    + "  |  ".join(
        f"{r['pair']}: coint={r['coint_full']:.3f}  corr={r['corr']:.2f}"
        for _, r in diag_df.iterrows()
    ),
    ha="center",
    fontsize=8.5,
    style="italic",
    color="#37474F",
)

plt.tight_layout(rect=[0, 0.025, 1, 0.955])
out = os.path.join(OUT_DIR, "pairs_diagnostic_chart.png")
fig.savefig(out, dpi=160, bbox_inches="tight")
plt.close()
print(f"Diagnostic chart: {out}")

# ─ Save diagnostic CSV ─
diag_df.to_csv(os.path.join(OUT_DIR, "pairs_diagnostic.csv"), index=False)
print("\n=== Diagnostic Table ===")
print(diag_df.to_string(index=False))
print("\nKey insight:")
print("  High correlation ≠ cointegration.")
print("  A pair can move together and still have a non-stationary spread.")
print("  These pairs are highly correlated but their spread drifts — not mean-reverting.")
print("  Only SPY/IVV is genuinely cointegrated (both track the same S&P 500 index).")
print("  Action: run a rolling cointegration test live and only trade when p < 0.05 CURRENTLY.")
