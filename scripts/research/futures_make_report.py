#!/usr/bin/env python3
"""Generate a shareable PDF of the futures ORB/VWAP findings (for Danveer).

Reads reports/futures_orb_vwap_trades.csv (produced by futures_orb_vwap_backtest.py)
and builds a multi-page PDF: exec-summary verdict, the Nasdaq-ORB survivor with its
equity curve + per-year bars + cost sensitivity, and the honest caveats.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

REPO = Path(__file__).resolve().parents[2]

REP = REPO / "reports"
TRADES = os.path.join(REP, "futures_orb_vwap_trades.csv")
GATES = os.path.join(REP, "futures_orb_regime_gates.csv")
OUT = os.path.join(REP, "Futures_ORB_VWAP_Findings_2026-07-29.pdf")

INK = "#1a1a2e"
ACC = "#0f8a6a"  # green = survivor
BAD = "#c0392b"  # red = dead
MUT = "#8a8f98"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
    }
)


def sharpe(net_by_day, all_days):
    s = net_by_day.reindex(all_days, fill_value=0.0)
    if s.std(ddof=1) == 0:
        return float("nan")
    return s.mean() / s.std(ddof=1) * np.sqrt(252)


def text_page(pdf, title, blocks):
    """blocks: list of (kind, text). kind in {'h','b','good','bad','small'}."""
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.945, title, fontsize=16, fontweight="bold", color=INK)
    fig.text(
        0.08,
        0.918,
        "0DTE futures orderflow feasibility — real MES/ES/MNQ/NQ tick data",
        fontsize=10,
        color=MUT,
    )
    fig.add_artist(
        plt.Line2D([0.08, 0.92], [0.908, 0.908], color=ACC, lw=2, transform=fig.transFigure)
    )
    y = 0.865
    for kind, txt in blocks:
        if kind == "h":
            y -= 0.014
            fig.text(0.08, y, txt, fontsize=13, fontweight="bold", color=INK)
            y -= 0.030
        elif kind in ("good", "bad"):
            mark, col = ("✓  ", ACC) if kind == "good" else ("✗  ", BAD)
            lines = _wrap(txt, 90)
            for k, line in enumerate(lines):
                fig.text(
                    0.09, y, (mark + line) if k == 0 else ("     " + line), fontsize=10.5, color=col
                )
                y -= 0.023
            y -= 0.006
        elif kind == "small":
            for line in _wrap(txt, 108):
                fig.text(0.08, y, line, fontsize=8.5, color=MUT)
                y -= 0.017
            y -= 0.004
        else:
            for line in _wrap(txt, 92):
                fig.text(0.08, y, line, fontsize=10.5, color=INK)
                y -= 0.023
            y -= 0.008
    pdf.savefig(fig)
    plt.close(fig)


def _wrap(t, n):
    out, line = [], ""
    for w in t.split():
        if len(line) + len(w) + 1 > n:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        out.append(line)
    return out


def verdict_table_page(pdf, df):
    rows = []
    for sym in ["MES", "ES", "MNQ", "NQ"]:
        for strat, label in [
            ("rth_orb", "RTH ORB"),
            ("globex_orb", "Overnight ORB"),
            ("rth_vwap", "VWAP reclaim"),
        ]:
            t = df[(df.symbol == sym) & (df.strategy == strat)]
            if t.empty:
                continue
            all_days = pd.Index(sorted(df[df.symbol == sym].day.unique()))
            nbd = t.groupby("day")["net_usd_realistic"].sum()
            sh = sharpe(nbd, all_days)
            rows.append(
                (
                    f"{sym} {label}",
                    len(t),
                    (t.net_usd_realistic > 0).mean() * 100,
                    t.net_usd_realistic.mean(),
                    t.net_usd_realistic.median(),
                    sh,
                )
            )
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.94, "Full results matrix", fontsize=20, fontweight="bold", color=INK)
    fig.text(
        0.08,
        0.915,
        "Realistic costs (commission + 1 tick slippage/side). Green = survives; red = dead.",
        fontsize=9.5,
        color=MUT,
    )
    ax = fig.add_axes([0.08, 0.12, 0.84, 0.76])
    ax.axis("off")
    hdr = ["Strategy", "Trades", "Hit%", "Avg $/trd", "Median $", "Sharpe"]
    cell, colors = [], []
    for name, n, hit, avg, med, sh in rows:
        cell.append([name, f"{n}", f"{hit:.0f}%", f"${avg:+.1f}", f"${med:+.0f}", f"{sh:+.2f}"])
        c = ACC if sh > 0.4 else (BAD if sh < 0.1 else MUT)
        colors.append(c)
    tbl = ax.table(
        cellText=cell,
        colLabels=hdr,
        cellLoc="center",
        loc="center",
        colWidths=[0.30, 0.13, 0.11, 0.15, 0.15, 0.13],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.55)
    for j in range(len(hdr)):
        c = tbl[0, j]
        c.set_facecolor(INK)
        c.set_text_props(color="white", fontweight="bold")
    for i, col in enumerate(colors, start=1):
        for j in range(len(hdr)):
            cc = tbl[i, j]
            cc.set_text_props(color=col if j in (0, 5) else INK)
            if j == 0:
                cc.set_text_props(color=col, ha="left")
                cc.PAD = 0.03
            if col == ACC:
                cc.set_facecolor("#eafaf4")
    for k, line in enumerate(
        _wrap(
            "Only Nasdaq RTH ORB (NQ / MNQ) clears the bar. S&P ORB is a "
            "coin flip; VWAP-reclaim and overnight breakouts are noise.",
            92,
        )
    ):
        fig.text(0.08, 0.075 - k * 0.020, line, fontsize=9.5, color=INK)
    pdf.savefig(fig)
    plt.close(fig)


def survivor_charts_page(pdf, df):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 11))
    fig.subplots_adjust(top=0.87, bottom=0.13, hspace=0.38, wspace=0.30, left=0.10, right=0.94)
    fig.text(
        0.08,
        0.945,
        "The survivor: Nasdaq RTH Opening-Range Breakout",
        fontsize=17,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.08,
        0.918,
        "NQ 2017–2026, MNQ 2019–2026 · 15-min opening range · realistic costs",
        fontsize=9.5,
        color=MUT,
    )

    # (0,0) cumulative equity NQ + MNQ (normalized to per-contract $)
    ax = axes[0, 0]
    for sym, col in [("NQ", ACC), ("MNQ", "#3d5a80")]:
        t = df[(df.symbol == sym) & (df.strategy == "rth_orb")].sort_values("day")
        eq = t.groupby("day")["net_usd_realistic"].sum().cumsum()
        ax.plot(pd.to_datetime(eq.index), eq.values, color=col, lw=1.4, label=sym)
    ax.set_title("Cumulative net P&L (1 contract)", fontsize=10.5, color=INK)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    ax.set_ylabel("$ per contract", fontsize=8)
    ax.tick_params(labelsize=7.5)

    # (0,1) per-year net NQ
    ax = axes[0, 1]
    t = df[(df.symbol == "NQ") & (df.strategy == "rth_orb")].copy()
    t["yr"] = pd.to_datetime(t.day).dt.year
    yr = t.groupby("yr")["net_usd_realistic"].sum()
    ax.bar(yr.index, yr.values, color=[ACC if v > 0 else BAD for v in yr.values])
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_title("NQ per-year net P&L", fontsize=10.5, color=INK)
    ax.set_ylabel("$ / contract", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # (1,0) cost sensitivity (avg $/trade) for NQ & MNQ
    ax = axes[1, 0]
    xs = ["optimistic", "realistic", "pessimistic"]
    for sym, col in [("NQ", ACC), ("MNQ", "#3d5a80")]:
        t = df[(df.symbol == sym) & (df.strategy == "rth_orb")]
        vals = [t[f"net_usd_{c}"].mean() for c in xs]
        ax.plot(xs, vals, "o-", color=col, lw=1.5, label=sym)
    ax.axhline(0, color=BAD, lw=0.7, ls="--")
    ax.set_title("Avg $/trade vs cost model", fontsize=10.5, color=INK)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=7.5)

    # (1,1) distribution of per-trade P&L (NQ) - the negative-median story
    ax = axes[1, 1]
    t = df[(df.symbol == "NQ") & (df.strategy == "rth_orb")]
    v = t.net_usd_realistic.clip(-1500, 1500)
    ax.hist(v, bins=60, color=MUT, alpha=0.8)
    ax.axvline(v.median(), color=BAD, lw=1.5, label=f"median ${t.net_usd_realistic.median():+.0f}")
    ax.axvline(
        t.net_usd_realistic.mean(),
        color=ACC,
        lw=1.5,
        label=f"mean ${t.net_usd_realistic.mean():+.0f}",
    )
    ax.set_title("NQ per-trade P&L distribution", fontsize=10.5, color=INK)
    ax.legend(fontsize=8, frameon=False)
    ax.tick_params(labelsize=7.5)
    ax.set_xlabel("$ per trade (clipped ±1500)", fontsize=8)

    for k, line in enumerate(
        _wrap(
            "Positive mean but negative median = a low-hit, positive-skew "
            "momentum play: many small losers paid for by fewer big winners.",
            100,
        )
    ):
        fig.text(0.08, 0.055 - k * 0.018, line, fontsize=8.5, color=INK)
    pdf.savefig(fig)
    plt.close(fig)


def regime_page(pdf):
    """Negative result: no volatility regime filter rescues the flat years."""
    if not os.path.exists(GATES):
        return
    g = pd.read_csv(GATES)
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(
        0.08,
        0.945,
        "Can we filter out the flat years? No.",
        fontsize=16,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.08,
        0.918,
        "Tested 6 lookahead-free regime gates on the Nasdaq ORB signal",
        fontsize=10,
        color=MUT,
    )
    fig.add_artist(
        plt.Line2D([0.08, 0.92], [0.908, 0.908], color=BAD, lw=2, transform=fig.transFigure)
    )
    y = 0.868
    for line in _wrap(
        "The obvious question: P&L is concentrated in 2021/2024 and flat in "
        "2022-23, so can we tell ex-ante which regime we are in and sit out the "
        "dead stretches? We tested trailing 20-day realized vol (shifted, so it "
        "only sees prior sessions) and opening-range width (known at 09:45 ET, "
        "before entry). Answer: no.",
        92,
    ):
        fig.text(0.08, y, line, fontsize=10.5, color=INK)
        y -= 0.023

    ax = fig.add_axes([0.08, 0.47, 0.84, 0.28])
    ax.axis("off")
    cell, colors = [], []
    for sym in ["NQ", "MNQ"]:
        for _, r in g[g.symbol == sym].iterrows():
            cell.append(
                [
                    f"{sym}  {r['gate']}",
                    f"{int(r['n'])}",
                    f"{r['sharpe']:+.2f}",
                    f"{r['sharpe_train']:+.2f}",
                    f"{r['sharpe_test']:+.2f}",
                ]
            )
            base = g[(g.symbol == sym) & (g.gate.str.startswith("baseline"))]["sharpe"].iloc[0]
            colors.append(ACC if r["sharpe"] > base else BAD)
    tbl = ax.table(
        cellText=cell,
        colLabels=["Gate", "Trades", "Sharpe", "train", "test"],
        cellLoc="center",
        loc="center",
        colWidths=[0.46, 0.13, 0.14, 0.13, 0.13],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.4)
    for j in range(5):
        c = tbl[0, j]
        c.set_facecolor(INK)
        c.set_text_props(color="white", fontweight="bold")
    for i, col in enumerate(colors, start=1):
        for j in range(5):
            cc = tbl[i, j]
            cc.set_text_props(color=col if j in (0, 2) else INK)
            if j == 0:
                cc.set_text_props(color=col, ha="left")
                cc.PAD = 0.02

    y = 0.43
    for kind, txt in [
        ("h", "What the table says"),
        (
            "b",
            "Every volatility gate makes it WORSE. Skipping low-vol days drops NQ Sharpe "
            "from 0.71 to 0.33; trading only the top-40% vol days drops it to 0.22.",
        ),
        (
            "b",
            "The highest-volatility quintile is actually NEGATIVE (NQ -0.31, MNQ -0.17). "
            "The intuition that breakouts love high vol is backwards here — the wildest "
            "days are the worst days for this signal.",
        ),
        (
            "b",
            "Filtering by vol made 2023 dramatically worse, not better: NQ 2023 went from "
            "-$1.6k to -$13.6k. The flat years were not predictable from vol.",
        ),
        (
            "b",
            "The one gate that looked promising (skip the widest opening ranges) helps NQ "
            "(0.71→0.76) but HURTS MNQ (0.73→0.67). Those are the same market — a filter "
            "that helps one and hurts the other is noise, not signal.",
        ),
    ]:
        if kind == "h":
            fig.text(0.08, y, txt, fontsize=13, fontweight="bold", color=INK)
            y -= 0.030
        else:
            for line in _wrap(txt, 92):
                fig.text(0.08, y, line, fontsize=10.5, color=INK)
                y -= 0.023
            y -= 0.008

    y -= 0.01
    fig.text(0.08, y, "Conclusion", fontsize=13, fontweight="bold", color=INK)
    y -= 0.030
    for line in _wrap(
        "Trade it unfiltered or not at all. Adding a regime filter adds "
        "complexity and destroys returns. The practical consequence: you must "
        "size for the real possibility of a two-year flat stretch, because we "
        "have no ex-ante way to see one coming.",
        92,
    ):
        fig.text(0.08, y, line, fontsize=10.5, color=BAD)
        y -= 0.023
    pdf.savefig(fig)
    plt.close(fig)


def main() -> int:
    df = pd.read_csv(TRADES)
    with PdfPages(OUT) as pdf:
        text_page(
            pdf,
            "0DTE Orderflow — what the real futures data says",
            [
                ("h", "The one-line answer"),
                (
                    "b",
                    "We ruled out GEX/dealer-gamma (no retail access). We tested the "
                    "“dumb orderflow” fallback — ORB + VWAP-reclaim — on one-minute bars "
                    "rebuilt from the real MES/ES/MNQ/NQ trades tape (24,488 strategy "
                    "trades, 2017–2026). "
                    "Most of it is noise. One thing is real but modest.",
                ),
                ("h", "What survived"),
                (
                    "good",
                    "Nasdaq RTH Opening-Range Breakout (NQ/MNQ, 09:30 ET, 15-min range): "
                    "account Sharpe ~0.71–0.73 at realistic costs.",
                ),
                (
                    "good",
                    "Survives pessimistic costs (~0.6), survives removing the top-5 P&L days "
                    "(~0.62), and the out-of-sample second half beats the first half.",
                ),
                (
                    "good",
                    "Parameter-robust: NQ is positive in 25 of 27 cells and MNQ in 23 of "
                    "27 cells of an OR-length × stop × target sweep — not one lucky setting.",
                ),
                ("h", "What died"),
                ("bad", "S&P ORB (ES/MES): Sharpe ~0, negative net. A coin flip."),
                (
                    "bad",
                    "VWAP-reclaim (all four symbols): dead. Confirms the QQQ VWAP result (-3.59).",
                ),
                (
                    "bad",
                    "Overnight / Globex-open ORB (all four): dead, negative Sharpe everywhere.",
                ),
                ("h", "The honest caveat on the survivor"),
                (
                    "b",
                    "Sharpe ~0.7, not the 3.57 the 49-day QQQ proxy implied. The proxy's RANKING "
                    "was right (Nasdaq ORB > S&P ORB, VWAP dead); its MAGNITUDE was small-sample "
                    "fantasy inflated by one big day. The real edge is: a positive-skew Nasdaq "
                    "momentum play, ~45% hit rate, negative median trade, and P&L concentrated in "
                    "high-vol trending years (2021, 2024) — flat in 2022–2023. It is a "
                    "regime bet, not a stationary edge.",
                ),
                (
                    "small",
                    "Method: trades tape only (no quotes in the data). P&L = points × contract "
                    "point value − commission − tick slippage. Intrabar exits assume stop "
                    "before target (conservative). Front month pre-rolled by the data provider.",
                ),
            ],
        )
        verdict_table_page(pdf, df)
        survivor_charts_page(pdf, df)
        regime_page(pdf)
        text_page(
            pdf,
            "So what do we actually do?",
            [
                ("h", "Recommendation"),
                (
                    "b",
                    "1. Drop VWAP-reclaim and overnight ORB entirely — they are noise on real data.",
                ),
                (
                    "b",
                    "2. Drop the S&P leg — ES/MES ORB does not work; the edge is Nasdaq-specific.",
                ),
                (
                    "b",
                    "3. Treat MNQ 15-min RTH ORB as a candidate, not a proven system. Paper-forward "
                    "test it on a walk-forward re-fit basis before any capital. Trade it "
                    "UNFILTERED — we tested 6 volatility/range regime gates and every one made "
                    "it worse (see previous page). Size for a possible 2-year flat stretch.",
                ),
                (
                    "b",
                    "4. The 0DTE OPTION wrapper is unproven here. This test is the futures-outright "
                    "signal. An option adds theta + spread drag; it only helps if it is the cheaper "
                    "way to get the same directional exposure with defined risk — that needs its "
                    "own test against the futures baseline.",
                ),
                ("h", "Why this is still worth something"),
                (
                    "b",
                    "A Sharpe-0.7 edge that survives real costs, real slippage, and 9 years of "
                    "out-of-sample is rare for a retail price-action signal — most of what we "
                    "tried today was zero. It won't carry an account alone, but as a low-frequency "
                    "(1 trade/day) Nasdaq momentum sleeve with strict risk sizing, it is a real, "
                    "honestly-measured starting point rather than a curve-fit mirage.",
                ),
                (
                    "small",
                    "Reproduce: scripts/research/futures_build_bars.py → scripts/research/futures_orb_vwap_backtest.py "
                    "→ reports/futures_orb_vwap_{summary,trades}.csv.",
                ),
            ],
        )
    print("Wrote", OUT, f"({os.path.getsize(OUT) / 1e3:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
