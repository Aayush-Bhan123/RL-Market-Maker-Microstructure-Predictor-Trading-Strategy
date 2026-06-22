#!/usr/bin/env python3
"""
Generate PDF report: daily P&L per pair + trend lines (model vs actual market).
Compares RL model simulated trades against actual market spread movement.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from io import BytesIO

from statsmodels.tsa.stattools import coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient
from src.live.rl_signal import train_rl_signal_model, PairsSignalEnv

from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT


def load_env():
    with open(os.path.join(os.path.dirname(__file__), "..", ".env")) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


def fig_to_image(fig, width=6.5*inch, height=3*inch):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return Image(buf, width=width, height=height)


def main():
    load_env()

    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed="iex",
    )
    client = AlpacaRestClient(cfg)

    all_pairs = [
        ("JPM", "BAC"), ("GS", "MS"), ("C", "BAC"), ("JPM", "GS"), ("WFC", "BAC"),
        ("XOM", "CVX"), ("COP", "EOG"), ("OXY", "DVN"), ("XOM", "COP"),
        ("MSFT", "AAPL"), ("GOOGL", "META"), ("AMZN", "MSFT"), ("NVDA", "AMD"),
        ("QQQ", "SPY"), ("IWM", "SPY"), ("XLF", "KBE"), ("XLE", "XOP"),
        ("GLD", "GDX"), ("TLT", "IEF"), ("EEM", "EFA"),
        ("KO", "PEP"), ("MCD", "YUM"), ("HD", "LOW"), ("WMT", "TGT"),
        ("JNJ", "PFE"), ("UNH", "CI"), ("ABT", "MDT"),
    ]

    # Collect data for all pairs
    print("Fetching data and training models for all pairs...")
    pair_results = []

    for idx, (s1, s2) in enumerate(all_pairs):
        print(f"  [{idx+1}/{len(all_pairs)}] {s1}/{s2}...", end=" ")
        try:
            bars1 = client.fetch_recent_bars(s1, limit=252, timeframe="1Day")
            bars2 = client.fetch_recent_bars(s2, limit=252, timeframe="1Day")

            df1 = bars1[["timestamp", "close"]].rename(columns={"close": s1}).set_index("timestamp")
            df2 = bars2[["timestamp", "close"]].rename(columns={"close": s2}).set_index("timestamp")
            frame = df1.join(df2, how="inner").dropna().sort_index()

            if len(frame) < 104:
                print("too few bars, skipping")
                continue

            train_frame = frame.iloc[:-2]  # up to Wed Jun 3
            _, pval, _ = coint(train_frame[s1], train_frame[s2])

            Y = train_frame[s1].values
            X = add_constant(train_frame[s2].values)
            result = OLS(Y, X).fit()
            hr = result.params[1]

            spread_train = train_frame[s2] - hr * train_frame[s1]
            sp_mean = float(spread_train.mean())
            sp_std = float(spread_train.std())
            if sp_std < 1e-8:
                print("zero spread std, skipping")
                continue

            # Train RL model
            model = train_rl_signal_model(
                prices1=train_frame[s1].values, prices2=train_frame[s2].values,
                hedge_ratio=hr, spread_mean=sp_mean, spread_std=sp_std,
                timesteps=30000, seed=42,
            )

            # Simulate on full data (including Thu/Fri)
            all_p1 = frame[s1].values
            all_p2 = frame[s2].values

            env = PairsSignalEnv(
                prices1=all_p1, prices2=all_p2,
                hedge_ratio=hr, spread_mean=sp_mean, spread_std=sp_std,
                episode_length=len(all_p1) - 61,
                initial_capital=1000.0, transaction_cost_bps=5.0, train_mode=False,
            )
            obs, _ = env.reset()
            actions, pnls = [], []
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, _, info = env.step(action)
                actions.append(int(action))
                pnls.append(info["dollar_pnl"])

            # Extract Thu/Fri data
            action_map = {0: "SHORT", 1: "FLAT", 2: "LONG"}
            thu_action = actions[-2] if len(actions) >= 2 else 1
            fri_action = actions[-1] if len(actions) >= 1 else 1
            thu_pnl = pnls[-2] if len(pnls) >= 2 else 0.0
            fri_pnl = pnls[-1] if len(pnls) >= 1 else 0.0

            # Prices
            wed_p1, wed_p2 = frame[s1].iloc[-3], frame[s2].iloc[-3]
            thu_p1, thu_p2 = frame[s1].iloc[-2], frame[s2].iloc[-2]
            fri_p1, fri_p2 = frame[s1].iloc[-1], frame[s2].iloc[-1]

            # Spread
            spread_all = frame[s2] - hr * frame[s1]
            z_scores = (spread_all - sp_mean) / sp_std

            # Cumulative RL equity (last 30 days)
            cum_pnl = np.cumsum(pnls)
            dates = frame.index[61:]  # aligned with env steps

            pair_results.append({
                "pair": f"{s1}/{s2}",
                "s1": s1, "s2": s2,
                "coint_p": pval,
                "hedge_ratio": hr,
                "thu_action": action_map[thu_action],
                "fri_action": action_map[fri_action],
                "thu_pnl": thu_pnl,
                "fri_pnl": fri_pnl,
                "total_pnl": thu_pnl + fri_pnl,
                "frame": frame,
                "spread_all": spread_all,
                "z_scores": z_scores,
                "cum_pnl": cum_pnl,
                "dates": dates,
                "actions": actions,
                "pnls": pnls,
                "sp_mean": sp_mean,
                "sp_std": sp_std,
            })
            print(f"done (RL total: ${thu_pnl + fri_pnl:+.1f})")
            import time; time.sleep(0.3)

        except Exception as e:
            print(f"ERROR: {e}")
            import time; time.sleep(0.5)

    # --- Generate PDF ---
    out_path = os.path.join(os.path.dirname(__file__), "..", "reports", "daily_pnl_report_jun4_5.pdf")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"\nGenerating PDF report with {len(pair_results)} pairs...")

    doc = SimpleDocTemplate(out_path, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title2", parent=styles["Title"], fontSize=16, spaceAfter=12)
    subtitle_style = ParagraphStyle("Subtitle", parent=styles["Normal"], fontSize=11, textColor=colors.grey, spaceAfter=6)
    heading_style = ParagraphStyle("Heading", parent=styles["Heading2"], fontSize=13, spaceAfter=6)

    elements = []

    # Title page
    elements.append(Paragraph("Daily P&L Report", title_style))
    elements.append(Paragraph("RL Model Simulated Trades vs Actual Market", subtitle_style))
    elements.append(Paragraph(f"Period: Thursday June 4 – Friday June 5, 2026", subtitle_style))
    elements.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", subtitle_style))
    elements.append(Spacer(1, 0.3*inch))

    # Summary table
    elements.append(Paragraph("Summary: All Pairs", heading_style))

    total_thu = sum(r["thu_pnl"] for r in pair_results)
    total_fri = sum(r["fri_pnl"] for r in pair_results)
    total_all = sum(r["total_pnl"] for r in pair_results)

    summary_data = [["Metric", "Value"]]
    summary_data.append(["Total Pairs Analyzed", str(len(pair_results))])
    summary_data.append(["Thursday Total P&L", f"${total_thu:+,.2f}"])
    summary_data.append(["Friday Total P&L", f"${total_fri:+,.2f}"])
    summary_data.append(["2-Day Total P&L", f"${total_all:+,.2f}"])
    profitable = sum(1 for r in pair_results if r["total_pnl"] > 0)
    summary_data.append(["Profitable Pairs", f"{profitable}/{len(pair_results)}"])
    best = max(pair_results, key=lambda r: r["total_pnl"])
    worst = min(pair_results, key=lambda r: r["total_pnl"])
    summary_data.append(["Best Pair", f"{best['pair']} (${best['total_pnl']:+,.1f})"])
    summary_data.append(["Worst Pair", f"{worst['pair']} (${worst['total_pnl']:+,.1f})"])

    t = Table(summary_data, colWidths=[2.5*inch, 3*inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#ecf0f1")]),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.3*inch))

    # Daily breakdown table
    elements.append(Paragraph("Daily P&L Breakdown by Pair", heading_style))
    table_data = [["Pair", "Coint p", "Thu Action", "Thu P&L", "Fri Action", "Fri P&L", "Total"]]

    sorted_results = sorted(pair_results, key=lambda r: r["total_pnl"], reverse=True)
    for r in sorted_results:
        table_data.append([
            r["pair"],
            f"{r['coint_p']:.4f}",
            r["thu_action"],
            f"${r['thu_pnl']:+,.1f}",
            r["fri_action"],
            f"${r['fri_pnl']:+,.1f}",
            f"${r['total_pnl']:+,.1f}",
        ])

    # Totals row
    table_data.append(["TOTAL", "", "", f"${total_thu:+,.1f}", "", f"${total_fri:+,.1f}", f"${total_all:+,.1f}"])

    t2 = Table(table_data, colWidths=[1.1*inch, 0.8*inch, 0.9*inch, 0.9*inch, 0.9*inch, 0.9*inch, 0.9*inch])
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#ecf0f1")]),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#34495e")),
        ("TEXTCOLOR", (0, -1), (-1, -1), colors.white),
    ]
    # Color positive/negative P&L cells
    for row_idx in range(1, len(table_data) - 1):
        for col_idx in [3, 5, 6]:
            val = table_data[row_idx][col_idx]
            if val.startswith("$+") or val.startswith("$0"):
                style_cmds.append(("TEXTCOLOR", (col_idx, row_idx), (col_idx, row_idx), colors.HexColor("#27ae60")))
            elif val.startswith("$-"):
                style_cmds.append(("TEXTCOLOR", (col_idx, row_idx), (col_idx, row_idx), colors.HexColor("#e74c3c")))

    t2.setStyle(TableStyle(style_cmds))
    elements.append(t2)
    elements.append(PageBreak())

    # Individual pair charts
    elements.append(Paragraph("Pair-by-Pair: Model Trend vs Actual Market", title_style))
    elements.append(Spacer(1, 0.2*inch))

    for r in sorted_results:
        s1, s2 = r["s1"], r["s2"]
        frame = r["frame"]
        spread_all = r["spread_all"]
        z_scores = r["z_scores"]
        cum_pnl = r["cum_pnl"]
        dates = r["dates"]
        sp_mean, sp_std = r["sp_mean"], r["sp_std"]

        # Use last 30 trading days for the chart
        n_chart = 30
        chart_dates = frame.index[-n_chart:]
        chart_spread = spread_all.iloc[-n_chart:]
        chart_z = z_scores.iloc[-n_chart:]
        chart_p1 = frame[s1].iloc[-n_chart:]
        chart_p2 = frame[s2].iloc[-n_chart:]

        # RL equity last 30 days
        if len(cum_pnl) >= n_chart:
            chart_equity = cum_pnl[-n_chart:]
        else:
            chart_equity = cum_pnl

        fig, axes = plt.subplots(2, 2, figsize=(10, 5.5))
        fig.suptitle(f"{s1}/{s2}  |  Coint p={r['coint_p']:.4f}  |  2-day RL P&L: ${r['total_pnl']:+.1f}", fontsize=11, fontweight="bold")

        # Top-left: Stock prices (normalized to 100)
        ax = axes[0, 0]
        p1_norm = 100 * chart_p1 / chart_p1.iloc[0]
        p2_norm = 100 * chart_p2 / chart_p2.iloc[0]
        ax.plot(chart_dates, p1_norm, label=s1, color="#2980b9", linewidth=1.2)
        ax.plot(chart_dates, p2_norm, label=s2, color="#e67e22", linewidth=1.2)
        ax.axvline(chart_dates[-2], color="red", linestyle="--", alpha=0.5, label="Thu")
        ax.axvline(chart_dates[-1], color="darkred", linestyle="--", alpha=0.5, label="Fri")
        ax.set_title("Stock Prices (normalized to 100)", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

        # Top-right: Spread and mean
        ax = axes[0, 1]
        ax.plot(chart_dates, chart_spread, color="#8e44ad", linewidth=1.2, label="Spread")
        ax.axhline(sp_mean, color="grey", linestyle="--", alpha=0.7, label="Mean")
        ax.axhline(sp_mean + 1.5 * sp_std, color="red", linestyle=":", alpha=0.5, label="±1.5σ")
        ax.axhline(sp_mean - 1.5 * sp_std, color="red", linestyle=":", alpha=0.5)
        ax.axvline(chart_dates[-2], color="red", linestyle="--", alpha=0.5)
        ax.axvline(chart_dates[-1], color="darkred", linestyle="--", alpha=0.5)
        ax.set_title("Spread (Leg2 - β×Leg1)", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

        # Bottom-left: Z-score
        ax = axes[1, 0]
        ax.plot(chart_dates, chart_z, color="#16a085", linewidth=1.2)
        ax.axhline(0, color="grey", linestyle="-", alpha=0.3)
        ax.axhline(1.5, color="red", linestyle="--", alpha=0.5, label="Entry ±1.5")
        ax.axhline(-1.5, color="red", linestyle="--", alpha=0.5)
        ax.axhline(0.5, color="green", linestyle=":", alpha=0.5, label="Exit ±0.5")
        ax.axhline(-0.5, color="green", linestyle=":", alpha=0.5)
        ax.axvline(chart_dates[-2], color="red", linestyle="--", alpha=0.5)
        ax.axvline(chart_dates[-1], color="darkred", linestyle="--", alpha=0.5)
        ax.fill_between(chart_dates, -0.5, 0.5, alpha=0.05, color="green")
        ax.set_title("Z-Score", fontsize=9)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

        # Bottom-right: RL cumulative P&L (last 30 days)
        ax = axes[1, 1]
        if len(chart_equity) == len(chart_dates):
            eq_dates = chart_dates
        else:
            eq_dates = range(len(chart_equity))
        ax.plot(eq_dates, chart_equity, color="#2c3e50", linewidth=1.5, label="RL Cumulative P&L")
        ax.axhline(0, color="grey", linestyle="-", alpha=0.3)
        if len(chart_equity) >= 2:
            ax.axvline(eq_dates[-2], color="red", linestyle="--", alpha=0.5, label="Thu")
            ax.axvline(eq_dates[-1], color="darkred", linestyle="--", alpha=0.5, label="Fri")
        ax.set_title("RL Model Cumulative P&L ($1000 capital)", fontsize=9)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
        if hasattr(eq_dates, "strftime") or (hasattr(eq_dates, '__getitem__') and hasattr(eq_dates[0], 'strftime')):
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

        plt.tight_layout()
        img = fig_to_image(fig, width=7*inch, height=4*inch)

        # Pair header
        pair_block = []
        pair_block.append(Paragraph(f"{s1}/{s2}", heading_style))
        info_text = (
            f"Thu: {r['thu_action']} → <b>${r['thu_pnl']:+,.2f}</b> &nbsp;|&nbsp; "
            f"Fri: {r['fri_action']} → <b>${r['fri_pnl']:+,.2f}</b> &nbsp;|&nbsp; "
            f"Total: <b>${r['total_pnl']:+,.2f}</b>"
        )
        pair_block.append(Paragraph(info_text, styles["Normal"]))
        pair_block.append(Spacer(1, 0.1*inch))
        pair_block.append(img)
        pair_block.append(Spacer(1, 0.3*inch))

        elements.append(KeepTogether(pair_block))
        elements.append(PageBreak())

    # Build PDF
    doc.build(elements)
    print(f"\n✓ PDF saved to: {os.path.abspath(out_path)}")
    print(f"  Size: {os.path.getsize(out_path) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
