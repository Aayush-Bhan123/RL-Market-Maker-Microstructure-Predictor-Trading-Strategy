#!/usr/bin/env python3
"""
Intraday Microstructure Backtest — 1min and 5min bars
Strategy: rolling z-score spread mean reversion with cointegration gate.
Designed as a microstructure / pre-RL baseline.

Output:
  - reports/intraday_backtest_1min_summary.csv
  - reports/intraday_backtest_5min_summary.csv
  - reports/intraday_backtest_charts.png
  - reports/intraday_backtest_period_pnl.csv

SPY/IVV is run as benchmark only (not included in tradeable portfolio).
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

# ── Tradeable universe (same-sector only, quality-filtered) ──────────────────
# Keep only the best structural pairs based on universe filter output.
# QQQ/SPY and SPY/IVV removed from tradeable; SPY/IVV is benchmark only.
TRADEABLE_PAIRS = [
    ("AAPL", "MSFT"),  # Tech — high ADV, sector-linked
    ("KO", "PEP"),  # Consumer staples — fundamental linkage
    ("XOM", "CVX"),  # Energy — crude price driven
    ("JPM", "BAC"),  # Financials — rate/credit driven
]
BENCHMARK_PAIR = ("SPY", "IVV")  # sanity check only, not traded

# ── Strategy params (intraday-tuned) ─────────────────────────────────────────
TRAIN_FRAC = 0.60  # more test data for intraday
ROLL_WINDOW = 60  # bars for rolling hedge + z-score
ROLL_COINT_WINDOW = 390  # ~1 trading day of 1min bars for gate
ROLL_COINT_MIN_OBS = 195  # 0.5 day minimum
ROLL_COINT_THRESH = 0.10  # gate opens when rolling p < threshold
ENTRY_Z = 2.0
EXIT_Z = 0.5
COST_BPS = 3.0  # intraday: tighter spread, lower cost
STOP_LOSS_FRAC = -0.005  # 0.5% per-pair stop (tighter for intraday)
ROLL_SHARPE_WIN = 60  # bars
ROLL_SHARPE_MIN = -0.5

INTRADAY_SESSION_START = "09:30"
INTRADAY_SESSION_END = "15:55"  # avoid MOC noise


def ann_sharpe(s: pd.Series, n: int) -> float:
    s = s.dropna()
    if len(s) < 2:
        return 0.0
    std = s.std(ddof=1)
    return float((s.mean() / std) * np.sqrt(n)) if std > 0 else 0.0


def load_intraday(sym: str, freq: str = "1min") -> pd.Series:
    path = os.path.join(DATA_DIR, f"{sym}_{freq}.csv.gz")
    df = pd.read_csv(path, compression="gzip", usecols=["date", "close"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset="date", keep="last")
    # Filter to regular session only
    t = df["date"].dt.time.astype(str)
    df = df[(t >= INTRADAY_SESSION_START) & (t <= INTRADAY_SESSION_END)]
    s = df.set_index("date")["close"].astype(float)
    s.name = sym
    return s


def backtest_intraday(
    px: pd.DataFrame, s1: str, s2: str, bars_per_year: int, is_benchmark: bool = False
):
    df = px[[s1, s2]].dropna().copy()
    n = len(df)
    if n < ROLL_COINT_WINDOW + 100:
        return None, None, None

    split = int(n * TRAIN_FRAC)
    train = df.iloc[:split]
    test = df.iloc[split:].copy()

    # Train-period cointegration (informational only for intraday)
    try:
        _, pval_train, _ = coint(train[s1], train[s2])
    except Exception:
        pval_train = 1.0

    # Pre-compute rolling hedge, spread, z-score, and cointegration gate
    hedges, spreads, roll_pvals = [], [], []
    for i in range(len(test)):
        end = split + i + 1

        hz_win = df.iloc[max(0, end - ROLL_WINDOW) : end]
        if len(hz_win) > 5:
            h = float(np.polyfit(hz_win[s1].values, hz_win[s2].values, 1)[0])
        else:
            h = 1.0
        hedges.append(h)
        spreads.append(float(test[s2].iloc[i] - h * test[s1].iloc[i]))

        # Rolling cointegration gate
        cwin = df.iloc[max(0, end - ROLL_COINT_WINDOW) : end]
        if len(cwin) >= ROLL_COINT_MIN_OBS:
            try:
                _, pv, _ = coint(cwin[s1], cwin[s2])
                roll_pvals.append(float(pv))
            except Exception:
                roll_pvals.append(np.nan)
        else:
            roll_pvals.append(np.nan)

    test = test.copy()
    test["h"] = hedges
    test["sp"] = spreads
    test["roll_pval"] = roll_pvals
    test["gate_open"] = test["roll_pval"].fillna(1.0) < ROLL_COINT_THRESH

    mu = test["sp"].rolling(ROLL_WINDOW, min_periods=10).mean()
    sd = test["sp"].rolling(ROLL_WINDOW, min_periods=10).std(ddof=1).replace(0, np.nan)
    test["z"] = (test["sp"] - mu) / sd

    # Skip benchmark pair from gate (always gate-open for benchmark)
    if is_benchmark:
        test["gate_open"] = True

    p1_ref = float(test[s1].iloc[0])
    p2_ref = float(test[s2].iloc[0])
    stop_level = p1_ref * STOP_LOSS_FRAC

    pos1 = pos2 = 0.0
    state = trades = 0
    pair_pnl = 0.0
    killed = False
    gate_forced_exits = 0
    prev1 = p1_ref
    prev2 = float(test[s2].iloc[0])
    bar_pnl = pd.Series(0.0, index=test.index)
    roll_buf = []

    for i in range(1, len(test)):
        p1 = float(test[s1].iloc[i])
        p2 = float(test[s2].iloc[i])
        h = float(test["h"].iloc[i])
        z = float(test["z"].iloc[i]) if not np.isnan(test["z"].iloc[i]) else 0.0
        gate = bool(test["gate_open"].iloc[i])

        d = pos1 * (p1 - prev1) + pos2 * (p2 - prev2)
        pair_pnl += d
        bar_pnl.iloc[i] = d
        roll_buf.append(d)

        # Stop-loss
        if pair_pnl <= stop_level and not killed:
            pos1 = pos2 = 0.0
            state = 0
            killed = True

        # Rolling Sharpe kill
        if not killed and len(roll_buf) >= ROLL_SHARPE_WIN:
            rs = ann_sharpe(pd.Series(roll_buf[-ROLL_SHARPE_WIN:]), bars_per_year)
            if rs < ROLL_SHARPE_MIN:
                pos1 = pos2 = 0.0
                state = 0
                killed = True

        if not killed:
            n1, n2 = pos1, pos2
            if not gate:
                if state != 0:
                    gate_forced_exits += 1
                n1 = n2 = 0.0
                state = 0
            else:
                if state == 0:
                    if z < -ENTRY_Z:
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
                bar_pnl.iloc[i] -= cost
                pair_pnl -= cost

            pos1, pos2 = n1, n2
        prev1, prev2 = p1, p2

    # Final unwind
    if pos1 != 0 or pos2 != 0:
        tov = abs(pos1) * float(test[s1].iloc[-1]) + abs(pos2) * float(test[s2].iloc[-1])
        bar_pnl.iloc[-1] -= tov * (COST_BPS / 10000)

    eq = bar_pnl.cumsum()
    dd = eq - eq.cummax()

    # Aggregate to daily for reporting
    daily_pnl = bar_pnl.resample("D").sum()
    weekly_pnl = bar_pnl.resample("W-FRI").sum()

    gate_pct = float(test["gate_open"].mean())
    non_zero = bar_pnl[bar_pnl != 0]
    win_rate = float((non_zero > 0).mean()) if len(non_zero) > 0 else 0.0

    summary = dict(
        pair=f"{s1}/{s2}",
        is_benchmark=is_benchmark,
        n_bars=len(df),
        n_test_bars=len(test),
        train_coint_pval=round(float(pval_train), 5),
        trades=int(trades),
        killed=killed,
        gate_open_pct=round(gate_pct, 4),
        gate_forced_exits=int(gate_forced_exits),
        total_pnl=round(float(bar_pnl.sum()), 6),
        sharpe_annualised=round(ann_sharpe(bar_pnl, bars_per_year), 4),
        daily_sharpe=round(ann_sharpe(daily_pnl, 252), 4),
        weekly_sharpe=round(ann_sharpe(weekly_pnl, 52), 4),
        max_drawdown=round(float(dd.min()), 6),
        win_rate=round(win_rate, 4),
    )

    period_rows = []
    for tf, ser in [("daily", daily_pnl), ("weekly", weekly_pnl)]:
        for ts, v in ser.items():
            period_rows.append(
                {
                    "pair": f"{s1}/{s2}",
                    "timeframe": tf,
                    "period_end": ts.strftime("%Y-%m-%d"),
                    "pnl": round(float(v), 6),
                }
            )

    return summary, period_rows, eq


def run_freq(freq: str, bars_per_year: int):
    print(f"\n{'=' * 60}")
    print(f"  Intraday backtest — {freq}")
    print(f"{'=' * 60}")

    all_syms = sorted({s for p in TRADEABLE_PAIRS + [BENCHMARK_PAIR] for s in p})
    series = {}
    for sym in all_syms:
        try:
            series[sym] = load_intraday(sym, freq)
            print(
                f"  Loaded {sym}: {len(series[sym])} bars  "
                f"({series[sym].index[0].date()} – {series[sym].index[-1].date()})"
            )
        except Exception as e:
            print(f"  WARN: could not load {sym}: {e}")

    px = pd.DataFrame(series).sort_index().dropna(how="all")

    summaries, period_rows, equities = [], [], {}

    for s1, s2 in TRADEABLE_PAIRS:
        tag = f"{s1}/{s2}"
        if s1 not in px.columns or s2 not in px.columns:
            print(f"  SKIP {tag} — data missing")
            continue
        sm, rows, eq = backtest_intraday(px, s1, s2, bars_per_year, is_benchmark=False)
        if sm is None:
            print(f"  SKIP {tag} — insufficient data")
            continue
        summaries.append(sm)
        period_rows.extend(rows)
        equities[tag] = eq
        print(
            f"  {tag:<12}  p_train={sm['train_coint_pval']:.4f}  "
            f"Sharpe={sm['sharpe_annualised']:+.3f}  PnL={sm['total_pnl']:+.6f}  "
            f"trades={sm['trades']}  gate%={sm['gate_open_pct']:.1%}  killed={sm['killed']}"
        )

    # Benchmark
    s1b, s2b = BENCHMARK_PAIR
    if s1b in px.columns and s2b in px.columns:
        sm, rows, eq = backtest_intraday(px, s1b, s2b, bars_per_year, is_benchmark=True)
        if sm:
            summaries.append(sm)
            equities[f"{s1b}/{s2b}"] = eq
            print(
                f"  {s1b}/{s2b} (BENCH)  p_train={sm['train_coint_pval']:.4f}  "
                f"Sharpe={sm['sharpe_annualised']:+.3f}  PnL={sm['total_pnl']:+.6f}"
            )

    if not summaries:
        print("  No results.")
        return None, None, None

    sum_df = pd.DataFrame(summaries).sort_values("sharpe_annualised", ascending=False)
    per_df = pd.DataFrame(period_rows)
    return sum_df, per_df, equities


def make_charts(sum_1m, eq_1m, sum_5m, eq_5m):
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle(
        "Intraday Pairs Backtest — 1min vs 5min\n"
        f"Rolling hedge + z-score  |  Cointegration gate (p<{ROLL_COINT_THRESH})  |  "
        f"{COST_BPS:.0f} bps cost  |  SPY/IVV = benchmark only",
        fontsize=11,
        fontweight="bold",
    )

    def sharpe_bar(ax, df, title):
        if df is None or df.empty:
            ax.set_visible(False)
            return
        t = df[~df["is_benchmark"]].sort_values("sharpe_annualised", ascending=False)
        b = df[df["is_benchmark"]]
        colors_t = ["#2196F3" if v >= 0 else "#F44336" for v in t["sharpe_annualised"]]
        ax.bar(t["pair"], t["sharpe_annualised"], color=colors_t, label="Tradeable")
        if not b.empty:
            ax.bar(
                b["pair"] + "\n(BENCH)",
                b["sharpe_annualised"],
                color="#90A4AE",
                hatch="//",
                label="Benchmark",
            )
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_ylabel("Annualised Sharpe")
        ax.tick_params(axis="x", rotation=35)
        ax.legend(fontsize=7)

    def equity_plot(ax, equities, df, title):
        if equities is None:
            ax.set_visible(False)
            return
        for tag, eq in equities.items():
            is_bench = df is not None and any((df["pair"] == tag) & df["is_benchmark"])
            ax.plot(
                eq.index,
                eq.values,
                label=tag + (" (BENCH)" if is_bench else ""),
                lw=2.0 if is_bench else 1.4,
                ls="--" if is_bench else "-",
                alpha=0.7 if is_bench else 1.0,
            )
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_ylabel("Cumulative PnL")
        ax.legend(fontsize=7, ncol=2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.tick_params(axis="x", rotation=30)

    def summary_table(ax, df, title):
        ax.axis("off")
        if df is None or df.empty:
            return
        cols = [
            "pair",
            "sharpe_annualised",
            "total_pnl",
            "max_drawdown",
            "gate_open_pct",
            "trades",
            "killed",
            "is_benchmark",
        ]
        tbl = df[cols].copy().round(4)
        t = ax.table(cellText=tbl.values, colLabels=tbl.columns, loc="center", cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(6.5)
        t.scale(1, 1.6)
        for (r, c), cell in t.get_celld().items():
            if r == 0:
                cell.set_facecolor("#37474F")
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#F5F5F5")
        ax.set_title(title, pad=15)

    sharpe_bar(axes[0, 0], sum_1m, "1min Bars — Annualised Sharpe")
    sharpe_bar(axes[0, 1], sum_5m, "5min Bars — Annualised Sharpe")
    equity_plot(axes[1, 0], eq_1m, sum_1m, "1min Equity Curves")
    equity_plot(axes[1, 1], eq_5m, sum_5m, "5min Equity Curves")
    summary_table(axes[2, 0], sum_1m, "1min Summary")
    summary_table(axes[2, 1], sum_5m, "5min Summary")

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    path = os.path.join(OUT_DIR, "intraday_backtest_charts.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nIntraday chart: {path}")
    return path


def main():
    # 1min: ~390 bars/day × 252 days = ~98,280 bars/year
    sum_1m, per_1m, eq_1m = run_freq("1min", bars_per_year=98_280)
    # 5min: ~78 bars/day × 252 days = ~19,656 bars/year
    sum_5m, per_5m, eq_5m = run_freq("5min", bars_per_year=19_656)

    if sum_1m is not None:
        sum_1m.to_csv(os.path.join(OUT_DIR, "intraday_backtest_1min_summary.csv"), index=False)
    if sum_5m is not None:
        sum_5m.to_csv(os.path.join(OUT_DIR, "intraday_backtest_5min_summary.csv"), index=False)
    if per_1m is not None:
        per_1m.to_csv(os.path.join(OUT_DIR, "intraday_backtest_period_pnl.csv"), index=False)

    make_charts(sum_1m, eq_1m, sum_5m, eq_5m)

    print("\n=== FINAL RESULTS ===")
    if sum_1m is not None and not sum_1m.empty:
        print("\n--- 1min ---")
        print(
            sum_1m[
                [
                    "pair",
                    "is_benchmark",
                    "sharpe_annualised",
                    "total_pnl",
                    "max_drawdown",
                    "gate_open_pct",
                    "trades",
                    "killed",
                ]
            ].to_string(index=False)
        )
    if sum_5m is not None and not sum_5m.empty:
        print("\n--- 5min ---")
        print(
            sum_5m[
                [
                    "pair",
                    "is_benchmark",
                    "sharpe_annualised",
                    "total_pnl",
                    "max_drawdown",
                    "gate_open_pct",
                    "trades",
                    "killed",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
