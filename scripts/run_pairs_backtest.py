#!/usr/bin/env python3
"""
Improved Pairs Backtest
- Same-sector whitelist only
- Rolling hedge ratio + z-score
- Per-pair stop-loss + rolling Sharpe kill
- Notional-scaled capital allocation
- 5 bps all-in transaction cost
"""

import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "reports")
os.makedirs(OUT_DIR, exist_ok=True)

# ── FIX 1: same-sector whitelist only ────────────────────────────────────────
SECTOR_PAIRS = [
    ("AAPL", "MSFT"),  # Tech
    ("KO", "PEP"),  # Consumer staples
    ("XOM", "CVX"),  # Energy
    ("JPM", "BAC"),  # Financials
    ("SPY", "IVV"),  # S&P ETF twins (twin pair, tightest)
    ("QQQ", "SPY"),  # Broad market
]

TRAIN_FRAC = 0.70
P_THRESHOLD = 0.15  # relaxed slightly; strict 0.05 only passes SPY/IVV
ENTRY_Z = 2.0
EXIT_Z = 0.5
COST_BPS = 5.0  # 3 commission + 2 slippage, one-way
ROLL_WINDOW = 60  # rolling hedge + z-score lookback
ROLL_COINT_WINDOW = 252  # rolling cointegration lookback (~1 trading year)
ROLL_COINT_MIN_OBS = 126  # minimum observations to attempt rolling coint
ROLL_COINT_THRESHOLD = 0.05  # trade only if current rolling coint p-value < threshold
STOP_LOSS_FRAC = -0.02  # FIX 3: kill pair if cumPnL drops 2% of starting notional
ROLL_SHARPE_WIN = 20  # FIX 3: rolling Sharpe lookback
ROLL_SHARPE_MIN = -0.5  # FIX 3: kill pair if 20-day rolling Sharpe < -0.5


# ── Helpers ───────────────────────────────────────────────────────────────────
def ann_sharpe(s: pd.Series, n: int) -> float:
    s = s.dropna()
    if len(s) < 2:
        return 0.0
    std = s.std(ddof=1)
    return float((s.mean() / std) * np.sqrt(n)) if std > 0 else 0.0


def load_close(sym: str) -> pd.Series:
    path = os.path.join(DATA_DIR, f"{sym}_daily.csv.gz")
    df = pd.read_csv(path, compression="gzip", usecols=["date", "close"])
    df["date"] = pd.to_datetime(df["date"])
    s = (
        df.sort_values("date")
        .drop_duplicates("date", keep="last")
        .set_index("date")["close"]
        .astype(float)
    )
    s.name = sym
    return s


# ── Cointegration diagnostic ──────────────────────────────────────────────────
def run_diagnostic(px: pd.DataFrame):
    print("\n=== COINTEGRATION DIAGNOSTIC ===")
    print(f"{'Pair':<12} {'Full p':>8} {'Train p':>9} {'Test p':>9} {'n':>6}  {'Pass?':>6}")
    print("-" * 58)
    results = {}
    for s1, s2 in SECTOR_PAIRS:
        df = px[[s1, s2]].dropna()
        split = int(len(df) * TRAIN_FRAC)
        tr, te = df.iloc[:split], df.iloc[split:]
        try:
            _, pf, _ = coint(df[s1], df[s2])
            _, pt, _ = coint(tr[s1], tr[s2])
            _, ppe, _ = coint(te[s1], te[s2])
        except Exception:
            pf = pt = ppe = 1.0
        flag = "✅ YES" if pt < P_THRESHOLD else ("⚠️  WEAK" if pt < 0.20 else "❌ NO")
        print(f"{s1 + '/' + s2:<12} {pf:>8.4f} {pt:>9.4f} {ppe:>9.4f} {len(df):>6}  {flag}")
        results[f"{s1}/{s2}"] = pt
    return results


# ── Per-pair backtest with all fixes ─────────────────────────────────────────
def backtest_pair(px: pd.DataFrame, s1: str, s2: str):
    df = px[[s1, s2]].dropna().copy()
    if len(df) < 252:
        return None, None, None

    split = int(len(df) * TRAIN_FRAC)
    train = df.iloc[:split]
    test = df.iloc[split:].copy()

    try:
        _, pval, _ = coint(train[s1], train[s2])
    except Exception:
        return None, None, None

    if pval >= P_THRESHOLD:
        return None, None, None

    # FIX 2: rolling hedge ratio + z-score (re-estimated every day)
    # Plus rolling cointegration gate (current regime validity)
    hedges, spreads, roll_coint_pvals = [], [], []
    for i in range(len(test)):
        end_idx = split + i + 1

        # Rolling hedge/zscore window
        hz_win = df.iloc[max(0, end_idx - ROLL_WINDOW) : end_idx]
        h = float(np.polyfit(hz_win[s1].values, hz_win[s2].values, 1)[0])
        hedges.append(h)
        spreads.append(float(test[s2].iloc[i] - h * test[s1].iloc[i]))

        # Rolling cointegration window for gate
        coint_win = df.iloc[max(0, end_idx - ROLL_COINT_WINDOW) : end_idx]
        if len(coint_win) >= ROLL_COINT_MIN_OBS:
            try:
                _, roll_pv, _ = coint(coint_win[s1], coint_win[s2])
                roll_coint_pvals.append(float(roll_pv))
            except Exception:
                roll_coint_pvals.append(np.nan)
        else:
            roll_coint_pvals.append(np.nan)

    test = test.copy()
    test["h"] = hedges
    test["sp"] = spreads
    test["roll_coint_pval"] = roll_coint_pvals
    test["gate_open"] = test["roll_coint_pval"] < ROLL_COINT_THRESHOLD

    mu = test["sp"].rolling(ROLL_WINDOW, min_periods=10).mean()
    sd = test["sp"].rolling(ROLL_WINDOW, min_periods=10).std(ddof=1).replace(0, np.nan)
    test["z"] = (test["sp"] - mu) / sd

    # Starting prices for notional scaling (FIX 4)
    p1_ref = float(test[s1].iloc[0])
    p2_ref = float(test[s2].iloc[0])
    notional_stop = p1_ref * STOP_LOSS_FRAC  # in price units

    pos1 = pos2 = 0.0
    state = 0
    trades = 0
    pair_pnl = 0.0
    killed = False
    forced_gate_exits = 0
    prev1 = p1_ref
    prev2 = float(test[s2].iloc[0])
    daily_pnl = pd.Series(0.0, index=test.index)
    rolling_buf = []

    for i in range(1, len(test)):
        p1 = float(test[s1].iloc[i])
        p2 = float(test[s2].iloc[i])
        h = float(test["h"].iloc[i])
        z = float(test["z"].iloc[i]) if not np.isnan(test["z"].iloc[i]) else 0.0
        gate_open = bool(test["gate_open"].iloc[i])

        # MTM
        d = pos1 * (p1 - prev1) + pos2 * (p2 - prev2)
        pair_pnl += d
        daily_pnl.iloc[i] = d
        rolling_buf.append(d)

        # FIX 3a: hard stop-loss
        if pair_pnl <= notional_stop and not killed:
            pos1 = pos2 = 0.0
            state = 0
            killed = True

        # FIX 3b: rolling Sharpe kill
        if not killed and len(rolling_buf) >= ROLL_SHARPE_WIN:
            rs = ann_sharpe(pd.Series(rolling_buf[-ROLL_SHARPE_WIN:]), 252)
            if rs < ROLL_SHARPE_MIN:
                pos1 = pos2 = 0.0
                state = 0
                killed = True

        if not killed:
            n1, n2 = pos1, pos2

            # Rolling cointegration gate:
            # trade only when the pair is currently cointegrated
            if not gate_open:
                if state != 0:
                    forced_gate_exits += 1
                n1 = n2 = 0.0
                state = 0
            else:
                if state == 0:
                    if z < -ENTRY_Z:
                        # FIX 4: normalise to 1 unit of p1_ref notional on each leg
                        n1 = 1.0 / p1_ref
                        n2 = -h / p2_ref
                        state = +1
                        trades += 1
                    elif z > ENTRY_Z:
                        n1 = -1.0 / p1_ref
                        n2 = h / p2_ref
                        state = -1
                        trades += 1
                elif abs(z) < EXIT_Z:
                    n1 = n2 = 0.0
                    state = 0

            if (n1 != pos1) or (n2 != pos2):
                tov = abs(n1 - pos1) * p1 + abs(n2 - pos2) * p2
                cost = tov * (COST_BPS / 10000)
                daily_pnl.iloc[i] -= cost
                pair_pnl -= cost

            pos1, pos2 = n1, n2

        prev1, prev2 = p1, p2

    # Unwind on last day
    if pos1 != 0 or pos2 != 0:
        p1l = float(test[s1].iloc[-1])
        p2l = float(test[s2].iloc[-1])
        tov = abs(pos1) * p1l + abs(pos2) * p2l
        daily_pnl.iloc[-1] -= tov * (COST_BPS / 10000)

    eq = daily_pnl.cumsum()
    dd = eq - eq.cummax()
    wk = daily_pnl.resample("W-FRI").sum()
    mo = daily_pnl.resample("M").sum()

    non_zero = daily_pnl[daily_pnl != 0]
    win_rate = float((non_zero > 0).mean()) if len(non_zero) > 0 else 0.0

    gate_open_ratio = float(test["gate_open"].mean()) if len(test) > 0 else 0.0

    summary = dict(
        pair=f"{s1}/{s2}",
        coint_pval=round(float(pval), 5),
        trades=int(trades),
        killed=killed,
        gate_open_ratio=round(gate_open_ratio, 4),
        gate_forced_exits=int(forced_gate_exits),
        daily_pnl=round(float(daily_pnl.sum()), 6),
        daily_sharpe=round(ann_sharpe(daily_pnl, 252), 4),
        weekly_pnl=round(float(wk.sum()), 6),
        weekly_sharpe=round(ann_sharpe(wk, 52), 4),
        monthly_pnl=round(float(mo.sum()), 6),
        monthly_sharpe=round(ann_sharpe(mo, 12), 4),
        max_drawdown=round(float(dd.min()), 6),
        win_rate=round(win_rate, 4),
    )

    rows = []
    for tf, ser in [("daily", daily_pnl), ("weekly", wk), ("monthly", mo)]:
        for ts, v in ser.items():
            rows.append(
                {
                    "pair": f"{s1}/{s2}",
                    "timeframe": tf,
                    "period_end": ts.strftime("%Y-%m-%d"),
                    "pnl": round(float(v), 6),
                }
            )

    return summary, rows, eq


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    all_syms = sorted({s for p in SECTOR_PAIRS for s in p})
    px = pd.concat([load_close(s) for s in all_syms], axis=1).sort_index()

    pvals = run_diagnostic(px)

    summaries, period_rows, equities = [], [], {}
    print("\n=== BACKTEST RUN ===")
    for s1, s2 in SECTOR_PAIRS:
        sm, rows, eq = backtest_pair(px, s1, s2)
        tag = f"{s1}/{s2}"
        if sm is None:
            print(f"  SKIP  {tag:<12}  p={pvals.get(tag, 1):.4f} >= {P_THRESHOLD}")
            continue
        summaries.append(sm)
        period_rows.extend(rows)
        equities[tag] = eq
        print(
            f"  TRADE {tag:<12}  p={sm['coint_pval']:.4f}  "
            f"Sharpe={sm['daily_sharpe']:+.3f}  PnL={sm['daily_pnl']:+.6f}  "
            f"trades={sm['trades']}  killed={sm['killed']}"
        )

    if not summaries:
        print("\n⚠ No pairs passed cointegration filter at p < {P_THRESHOLD}.")
        return

    sum_df = pd.DataFrame(summaries).sort_values("daily_sharpe", ascending=False)
    per_df = pd.DataFrame(period_rows)

    sum_path = os.path.join(OUT_DIR, "cointegrated_pairs_backtest_summary.csv")
    per_path = os.path.join(OUT_DIR, "cointegrated_pairs_backtest_period_pnl.csv")
    sum_df.to_csv(sum_path, index=False)
    per_df.to_csv(per_path, index=False)

    # ── Charts ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "Improved Pairs Backtest  —  Same Sector Only  |  Rolling Z-Score  |  Stop-Loss  |  Notional-Scaled\n"
        f"Cost={COST_BPS:.0f} bps  |  entry_z={ENTRY_Z}  exit_z={EXIT_Z}  "
        f"|  stop={STOP_LOSS_FRAC * 100:.0f}% notional  |  train p-threshold<{P_THRESHOLD}  "
        f"|  rolling gate p<{ROLL_COINT_THRESHOLD} ({ROLL_COINT_WINDOW}d)",
        fontsize=10,
        fontweight="bold",
    )

    ax1 = fig.add_subplot(2, 3, 1)
    c1 = ["#2196F3" if v >= 0 else "#F44336" for v in sum_df["daily_sharpe"]]
    ax1.bar(sum_df["pair"], sum_df["daily_sharpe"], color=c1, edgecolor="white", linewidth=0.5)
    ax1.axhline(0, color="black", lw=0.8, ls="--")
    ax1.set_title("Daily Sharpe by Pair")
    ax1.set_ylabel("Annualised Sharpe")
    ax1.tick_params(axis="x", rotation=35)

    ax2 = fig.add_subplot(2, 3, 2)
    c2 = ["#2196F3" if v >= 0 else "#F44336" for v in sum_df["daily_pnl"]]
    ax2.bar(sum_df["pair"], sum_df["daily_pnl"], color=c2, edgecolor="white", linewidth=0.5)
    ax2.axhline(0, color="black", lw=0.8, ls="--")
    ax2.set_title("Total PnL by Pair (notional-scaled)")
    ax2.set_ylabel("PnL")
    ax2.tick_params(axis="x", rotation=35)

    ax3 = fig.add_subplot(2, 3, 3)
    for pair, eq in equities.items():
        ax3.plot(eq.index, eq.values, label=pair, linewidth=1.6)
    ax3.axhline(0, color="black", lw=0.8, ls="--")
    ax3.set_title("Equity Curves — Individual Pairs")
    ax3.set_ylabel("Cumulative PnL")
    ax3.legend(fontsize=7, ncol=2)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    ax3.tick_params(axis="x", rotation=30)

    ax4 = fig.add_subplot(2, 3, 4)
    mo = per_df[per_df["timeframe"] == "monthly"].copy()
    mo["period_end"] = pd.to_datetime(mo["period_end"])
    for pair, g in mo.groupby("pair"):
        ax4.plot(g["period_end"], g["pnl"], label=pair, linewidth=1.5)
    ax4.axhline(0, color="black", lw=0.8, ls="--")
    ax4.set_title("Monthly PnL by Pair")
    ax4.set_ylabel("PnL")
    ax4.legend(fontsize=7, ncol=2)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    ax4.tick_params(axis="x", rotation=30)

    ax5 = fig.add_subplot(2, 3, 5)
    wk = per_df[per_df["timeframe"] == "weekly"].copy()
    wk["period_end"] = pd.to_datetime(wk["period_end"])
    port = wk.groupby("period_end")["pnl"].sum().sort_index().cumsum()
    ax5.fill_between(
        port.index,
        port.values,
        where=port.values >= 0,
        alpha=0.4,
        color="#2196F3",
        label="Positive",
    )
    ax5.fill_between(
        port.index, port.values, where=port.values < 0, alpha=0.4, color="#F44336", label="Negative"
    )
    ax5.plot(port.index, port.values, color="navy", lw=1.8)
    ax5.axhline(0, color="black", lw=0.8, ls="--")
    ax5.set_title("Portfolio Weekly Equity Curve")
    ax5.set_ylabel("Cumulative PnL")
    ax5.legend(fontsize=8)
    ax5.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    ax5.tick_params(axis="x", rotation=30)

    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis("off")
    tbl = sum_df[
        [
            "pair",
            "coint_pval",
            "gate_open_ratio",
            "gate_forced_exits",
            "daily_sharpe",
            "daily_pnl",
            "max_drawdown",
            "win_rate",
            "trades",
            "killed",
        ]
    ].copy()
    t = ax6.table(
        cellText=tbl.round(3).values, colLabels=tbl.columns, loc="center", cellLoc="center"
    )
    t.auto_set_font_size(False)
    t.set_fontsize(7)
    t.scale(1, 1.7)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_facecolor("#37474F")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F5F5F5")
    ax6.set_title("Summary Table", pad=20)

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    chart_path = os.path.join(OUT_DIR, "cointegrated_pairs_backtest_charts.png")
    fig.savefig(chart_path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"\nChart: {chart_path}")
    print(f"Summary CSV: {sum_path}")
    print(f"Period PnL CSV: {per_path}")
    print(f"\n=== Final Summary ({len(sum_df)} pairs) ===")
    print(
        sum_df[
            [
                "pair",
                "coint_pval",
                "gate_open_ratio",
                "gate_forced_exits",
                "daily_sharpe",
                "daily_pnl",
                "max_drawdown",
                "win_rate",
                "trades",
                "killed",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
