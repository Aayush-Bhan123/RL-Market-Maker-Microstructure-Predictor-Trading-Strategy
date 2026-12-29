#!/usr/bin/env python3
"""
Generate a professional PDF report summarizing the RL Market-Making project:
methodology, experiments, and results.

The pairs figures are read from reports/pairs_statarb_rl_by_pair.csv, written by
run_pairs_statarb_rl.py (1,000,000 steps, --no-kill). They come from a simulator whose fill
rule is too generous to show an edge; see scripts/check_pairs_fill_model.py.
"""
import os
import sys
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")
OUT_PDF = os.path.join(REPORTS, "RL_StatArb_Market_Making_Report.pdf")

RESULTS_CSV = os.path.join(REPORTS, "pairs_statarb_rl_by_pair.csv")
CAPITAL_PER_PAIR = 1000.0
CHART_STATARB = os.path.join(REPORTS, "pairs_statarb_rl.png")
CHART_OVERLAY = os.path.join(REPORTS, "microstructure_rl_profit_overlay.png")


def usd(x: float) -> str:
    return f"{'+' if x >= 0 else '−'}${abs(x):,.2f}"


def signed(x: float) -> str:
    return f"{x:+.2f}".replace("-", "−")


def load_folds() -> pd.DataFrame:
    """One row per pair and month, the RL agent's results (rl_*) beside the baseline's (bl_*)"""
    if not os.path.exists(RESULTS_CSV):
        raise SystemExit(
            f"Missing {RESULTS_CSV}. Run scripts/run_pairs_statarb_rl.py, or restore the committed file: "
            "git show e355178:reports/pairs_statarb_rl_by_pair.csv > reports/pairs_statarb_rl_by_pair.csv"
        )
    df = pd.read_csv(RESULTS_CSV).set_index(["pair", "test_month"])
    rl = df[df["strategy"] == "rl_statarb"].add_prefix("rl_")
    baseline = df[df["strategy"] == "zscore_baseline"].add_prefix("bl_")
    return rl.join(baseline).reset_index()


def pnl_colors(column: int, values) -> list:
    """Table styles: green behind a profit, red behind a loss"""
    return [("BACKGROUND", (column, row), (column, row), colors.HexColor("#c8e6c9" if v > 0 else "#ffcdd2"))
            for row, v in enumerate(values, start=1)]


def build_pdf():
    folds = load_folds()
    rl_pnl, bl_pnl = folds["rl_total_dollar_pnl"], folds["bl_total_dollar_pnl"]
    n = len(folds)
    n_pairs = folds["pair"].nunique()
    capital = CAPITAL_PER_PAIR * n_pairs
    profitable, beats = int((rl_pnl > 0).sum()), int((rl_pnl > bl_pnl).sum())
    best, worst = folds.loc[rl_pnl.idxmax()], folds.loc[rl_pnl.idxmin()]

    def fold_name(fold) -> str:
        return f"{fold['pair']} {fold['test_month']}"

    doc = SimpleDocTemplate(
        OUT_PDF,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle", parent=styles["Title"],
        fontSize=22, spaceAfter=6, textColor=colors.HexColor("#1a237e"),
    )
    subtitle_style = ParagraphStyle(
        "Subtitle", parent=styles["Normal"],
        fontSize=12, spaceAfter=18, textColor=colors.HexColor("#455a64"),
        alignment=1,
    )
    h1 = ParagraphStyle(
        "H1", parent=styles["Heading1"],
        fontSize=16, spaceBefore=18, spaceAfter=8,
        textColor=colors.HexColor("#0d47a1"),
        borderWidth=0, borderPadding=0,
    )
    h2 = ParagraphStyle(
        "H2", parent=styles["Heading2"],
        fontSize=13, spaceBefore=12, spaceAfter=6,
        textColor=colors.HexColor("#1565c0"),
    )
    body = ParagraphStyle(
        "Body", parent=styles["Normal"],
        fontSize=10.5, leading=14.5, spaceAfter=8,
    )
    body_bold = ParagraphStyle(
        "BodyBold", parent=body, fontName="Helvetica-Bold",
    )
    bullet = ParagraphStyle(
        "Bullet", parent=body,
        leftIndent=20, bulletIndent=8, spaceBefore=2, spaceAfter=2,
    )
    caption = ParagraphStyle(
        "Caption", parent=styles["Normal"],
        fontSize=9, textColor=colors.HexColor("#616161"),
        alignment=1, spaceAfter=10, spaceBefore=4,
    )

    elements = []

    # ── Title Page ──────────────────────────────────────────
    elements.append(Spacer(1, 1.5 * inch))
    elements.append(Paragraph(
        "RL Market Maker:<br/>Microstructure Predictor &amp; Statistical Arbitrage",
        title_style,
    ))
    elements.append(Spacer(1, 0.15 * inch))
    elements.append(Paragraph(
        "Reinforcement Learning for Pairs Stat-Arb Market Making on 1-Minute Bars",
        subtitle_style,
    ))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(HRFlowable(width="60%", thickness=1.5, color=colors.HexColor("#1565c0")))
    elements.append(Spacer(1, 0.25 * inch))
    elements.append(Paragraph(f"Report generated: {datetime.now().strftime('%B %d, %Y')}", subtitle_style))
    elements.append(Paragraph("Data period: January 2026 – April 2026", subtitle_style))
    elements.append(Paragraph("Symbols: SPY, IVV, QQQ, XOM, CVX, JPM, BAC, AAPL, MSFT, KO, PEP", subtitle_style))
    elements.append(PageBreak())

    # ── Executive Summary ───────────────────────────────────
    elements.append(Paragraph("1. Executive Summary", h1))
    elements.append(Paragraph(
        "This report documents the development and evaluation of a Reinforcement Learning (RL) "
        "market-making system that uses microstructure features to trade cointegrated equity pairs. "
        "The project evolved through two phases:",
        body,
    ))
    elements.append(Paragraph(
        "<b>Phase 1 — Single-Name RL Market Making:</b> A PPO agent quoted bid/ask on individual "
        "stocks using microstructure features (OFI, volume imbalance, volatility). Despite 500K+ "
        "training steps and extensive risk controls, the strategy was consistently unprofitable, "
        "even with a fill model that counts a quote as filled whenever the next bar touches it.",
        bullet,
    ))
    elements.append(Paragraph(
        "<b>Phase 2 — Statistical Arbitrage Pairs RL:</b> The agent was redesigned to trade the "
        "<i>spread</i> between cointegrated pairs, which hedges out most market exposure. "
        f"With 1M training steps, the simulated agent made <b>{usd(rl_pnl.sum())} on ${capital:,.0f} of capital "
        f"({rl_pnl.sum() / capital:+.1%})</b> across {n_pairs} pairs over {folds['test_month'].nunique()} out-of-sample "
        f"months, with {profitable} of {n} folds profitable.",
        bullet,
    ))
    elements.append(Paragraph(
        "<b>This is not evidence of an edge.</b> The simulator fills a spread quote if one leg's low against "
        "the other's high reaches it, two prices that rarely occur at the same moment. Quotes with no learning at all are "
        "worth $565 to $3,425 more under that rule than when both legs are priced together "
        f"(scripts/check_pairs_fill_model.py); the agent's whole profit is {usd(rl_pnl.sum())}.",
        bullet,
    ))
    elements.append(Spacer(1, 0.15 * inch))

    # Key results box
    key_data = [
        ["Metric", "Value"],
        ["Total RL Dollar PnL (simulated)", usd(rl_pnl.sum())],
        ["Capital Deployed", f"${CAPITAL_PER_PAIR:,.0f} per pair, ${capital:,.0f} in total"],
        ["Profitable Folds", f"{profitable} / {n}  ({profitable / n:.1%})"],
        ["RL Beats Baseline", f"{beats} / {n}  ({beats / n:.1%}), not like for like (section 5)"],
        ["Mean Annualized Sharpe", signed(folds["rl_dollar_sharpe"].mean())],
        ["Mean Win Rate", f"{folds['rl_win_rate'].mean():.1%}"],
        [f"Best Fold ({fold_name(best)})", usd(best["rl_total_dollar_pnl"])],
        ["Training Algorithm", "PPO (stable-baselines3)"],
        ["Training Steps per Fold", "1,000,000"],
    ]
    t = Table(key_data, colWidths=[2.8 * inch, 3.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b0bec5")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eceff1")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    elements.append(t)
    elements.append(PageBreak())

    # ── Methodology ─────────────────────────────────────────
    elements.append(Paragraph("2. Methodology", h1))

    elements.append(Paragraph("2.1 Data Pipeline", h2))
    elements.append(Paragraph(
        "1-minute OHLCV bars for 11 US equities and ETFs were sourced for January–April 2026. "
        "From these bars, 11 microstructure features were engineered per symbol:",
        body,
    ))
    feat_data = [
        ["Feature", "Description"],
        ["ret_1m", "1-minute log return"],
        ["mom_3, mom_10", "3-bar and 10-bar momentum"],
        ["vol_15, vol_60", "15-bar and 60-bar rolling volatility"],
        ["volume_imbalance_20", "20-bar buy/sell volume imbalance"],
        ["ofi_1, ofi_20", "1-bar and 20-bar order flow imbalance"],
        ["spread_proxy", "Estimated bid-ask spread from OHLC"],
        ["mid_change_1m", "Mid-price change over 1 minute"],
        ["vwap_dist", "Distance from VWAP (20-bar)"],
    ]
    t = Table(feat_data, colWidths=[2.0 * inch, 4.3 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#37474f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8dc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eceff1")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.15 * inch))

    elements.append(Paragraph("2.2 Phase 1 — Single-Name RL Market Making", h2))
    elements.append(Paragraph(
        "The initial approach trained a PPO agent on a Gymnasium environment "
        "(<tt>MicrostructureDatasetMMEnv</tt>) that simulated market making on individual stocks.",
        body,
    ))
    elements.append(Paragraph("<b>Action Space</b> (continuous, 3-dim):", body_bold))
    elements.append(Paragraph("• <b>Quote width</b> (1.5–24 bps): how wide to set the bid-ask spread", bullet))
    elements.append(Paragraph("• <b>Skew</b> (−1 to +1): lean quotes toward one side to manage inventory", bullet))
    elements.append(Paragraph("• <b>Size</b> (0.05–1.0): how many units to quote per side", bullet))
    elements.append(Paragraph("<b>Fill Model:</b> OHLC bar-based — buy fills if next_bar_low ≤ bid, sell fills if next_bar_high ≥ ask.", body))
    elements.append(Paragraph(
        "<b>Reward:</b> r<sub>t</sub> = Δequity − λ<sub>inv</sub> · inventory² − λ<sub>adv</sub> · adverse_fill_cost",
        body,
    ))
    elements.append(Paragraph("<b>Risk Controls Added:</b>", body_bold))
    elements.append(Paragraph("• Hard inventory cap (≤8 units)", bullet))
    elements.append(Paragraph("• Toxic-regime quote widening (2.2× when OFI ≥ 0.18 or vol ≥ 0.0016)", bullet))
    elements.append(Paragraph("• Rolling kill switch (180-bar window, PnL ≤ −0.15 or Sharpe ≤ −10)", bullet))
    elements.append(Paragraph("• Profit overlay gating (only trade when prior month was profitable)", bullet))
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(Paragraph(
        "<b>Phase 1 Result:</b> Despite 500K–1M training steps across multiple configurations, "
        "the single-name agent was <b>consistently unprofitable</b>. The kill switch fired on every "
        "symbol after 180 one-minute bars. We blamed adverse selection in the fill model at the "
        "time; later work found that this fill model flatters a market maker instead "
        "(docs/paper/self_improving_loop.tex).",
        body,
    ))

    elements.append(Spacer(1, 0.15 * inch))
    elements.append(Paragraph("2.3 Phase 2 — Statistical Arbitrage Pairs RL", h2))
    elements.append(Paragraph(
        "To reduce directional risk, the agent was redesigned to trade the <i>spread</i> "
        "between cointegrated pairs. Key differences from Phase 1:",
        body,
    ))
    elements.append(Paragraph("• <b>Spread-based quoting:</b> Agent quotes bid/ask on the spread "
                              "(spread = leg₂ − β·leg₁), not individual stock prices", bullet))
    elements.append(Paragraph("• <b>Automatic hedging:</b> Every fill is pair-neutral — buying "
                              "the spread buys leg₂ and sells β·leg₁ simultaneously", bullet))
    elements.append(Paragraph("• <b>Z-score observation:</b> Agent observes rolling z-score of the spread, "
                              "half-life, and microstructure features for both legs", bullet))
    elements.append(Paragraph("• <b>Regime gate:</b> Trading disabled when estimated half-life > 120 bars "
                              "(spread not mean-reverting)", bullet))
    elements.append(Paragraph("• <b>Reward:</b> r<sub>t</sub> = Δspread_equity − λ<sub>inv</sub> · spread_inv² "
                              "− λ<sub>unhedged</sub> · |inv| · |Δspread|", bullet))
    elements.append(Spacer(1, 0.08 * inch))
    elements.append(Paragraph("<b>Pairs Tested:</b>", body_bold))

    pairs_info = [
        ["Pair", "Sector", "Coint p-val (train)", "Hedge Ratio Range"],
        ["SPY / IVV", "ETF (identical)", "0.0004", "1.005 – 1.009"],
        ["XOM / CVX", "Energy", "0.45 – 0.49", "1.003 – 1.308"],
        ["QQQ / SPY", "ETF (tech vs broad)", "0.24 – 0.68", "0.445 – 0.976"],
        ["JPM / BAC", "Financials", "0.01 – 0.15", "0.218 – 0.261"],
    ]
    t = Table(pairs_info, colWidths=[1.5 * inch, 1.8 * inch, 1.5 * inch, 1.5 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#37474f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8dc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eceff1")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t)

    elements.append(Spacer(1, 0.12 * inch))
    elements.append(Paragraph("<b>Training Configuration:</b>", body_bold))
    train_data = [
        ["Parameter", "Value"],
        ["Algorithm", "PPO (Proximal Policy Optimization)"],
        ["Policy", "MlpPolicy (2×64 hidden layers)"],
        ["Total Timesteps", "1,000,000 per fold"],
        ["Parallel Envs", "4 (DummyVecEnv)"],
        ["Learning Rate", "3×10⁻⁴"],
        ["Entropy Coefficient", "0.008"],
        ["Batch Size / n_steps", "128 / 1024"],
        ["Gamma / GAE Lambda", "0.99 / 0.95"],
        ["Episode Length", "390 bars (≈1 trading day)"],
        ["Z-Score Window", "60 bars"],
        ["Inventory Max", "5 spread units"],
        ["Transaction Cost", "1.0 bps per leg"],
        ["Initial Capital", "$1,000 per pair"],
    ]
    t = Table(train_data, colWidths=[2.5 * inch, 3.8 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#37474f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8dc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eceff1")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t)
    elements.append(PageBreak())

    # ── Walk-Forward Design ─────────────────────────────────
    elements.append(Paragraph("2.4 Walk-Forward Evaluation Design", h2))
    elements.append(Paragraph(
        "Each pair is evaluated using a rolling walk-forward protocol to avoid lookahead bias:",
        body,
    ))
    elements.append(Paragraph("1. First 2 months (Jan–Feb 2026) used exclusively for training.", bullet))
    elements.append(Paragraph("2. For each subsequent month, the model is retrained on all prior data.", bullet))
    elements.append(Paragraph("3. Out-of-sample evaluation runs on the test month with deterministic policy.", bullet))
    elements.append(Paragraph("4. Hedge ratio re-estimated from training data each fold via OLS.", bullet))
    elements.append(Paragraph("5. Cointegration re-tested each fold; regime gate blocks non-mean-reverting periods.", bullet))
    elements.append(Paragraph(
        "Baseline comparison: a simple z-score threshold strategy (enter at |z| > 1.5, exit at |z| < 0.3) "
        "with the same transaction costs.",
        body,
    ))

    elements.append(Spacer(1, 0.2 * inch))

    # ── Results ─────────────────────────────────────────────
    elements.append(Paragraph("3. Results", h1))
    elements.append(Paragraph("3.1 Per-Fold Dollar PnL (Out-of-Sample)", h2))

    results_data = [
        ["Pair", "Month", "RL PnL ($)", "Final Equity ($)", "Sharpe", "Win Rate", "Baseline PnL ($)", "RL Beats BL"],
    ] + [
        [f["pair"], f["test_month"], usd(f["rl_total_dollar_pnl"]), f"${f['rl_final_equity']:,.2f}", signed(f["rl_sharpe"]),
         f"{f['rl_win_rate']:.1%}", usd(f["bl_total_dollar_pnl"]),
         "Yes" if f["rl_total_dollar_pnl"] > f["bl_total_dollar_pnl"] else "No"]
        for _, f in folds.iterrows()
    ]
    t = Table(results_data, colWidths=[0.85 * inch, 0.7 * inch, 0.85 * inch, 1.05 * inch, 0.7 * inch, 0.7 * inch, 1.05 * inch, 0.7 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (1, -1), "CENTER"),
        ("ALIGN", (-1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b0bec5")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eceff1")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        *pnl_colors(2, rl_pnl),
    ]))
    elements.append(t)
    elements.append(Paragraph(
        "Table: Out-of-sample dollar PnL per pair per month. Green = profitable, Red = loss. "
        "Starting capital = $1,000 per pair. All results use deterministic policy.",
        caption,
    ))

    elements.append(Spacer(1, 0.15 * inch))
    elements.append(Paragraph("3.2 Aggregate Portfolio Results", h2))

    agg_data = [
        ["Metric", "RL Stat-Arb", "Z-Score Baseline"],
        ["Total Dollar PnL (all folds)", usd(rl_pnl.sum()), usd(bl_pnl.sum())],
        ["Mean Dollar PnL per fold", usd(rl_pnl.mean()), usd(bl_pnl.mean())],
        ["Mean Annualized Sharpe", signed(folds["rl_dollar_sharpe"].mean()), signed(folds["bl_sharpe"].mean())],
        ["Profitable Fold Rate", f"{profitable / n:.1%} ({profitable}/{n})",
         f"{(bl_pnl > 0).mean():.1%} ({(bl_pnl > 0).sum()}/{n})"],
        ["RL Beats Baseline Rate", f"{beats / n:.1%} ({beats}/{n})", "—"],
        ["Mean Win Rate", f"{folds['rl_win_rate'].mean():.1%}", f"{folds['bl_win_rate'].mean():.1%}"],
        ["Best Single Fold", f"{usd(rl_pnl.max())} ({fold_name(best)})", usd(bl_pnl.max())],
        ["Worst Single Fold", f"{usd(rl_pnl.min())} ({fold_name(worst)})", usd(bl_pnl.min())],
    ]
    t = Table(agg_data, colWidths=[2.5 * inch, 2.2 * inch, 2.0 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b0bec5")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eceff1")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    elements.append(t)

    elements.append(Spacer(1, 0.15 * inch))
    elements.append(Paragraph("3.3 Per-Pair Summary", h2))

    by_pair = folds.groupby("pair").agg(
        pnl=("rl_total_dollar_pnl", "sum"), sharpe=("rl_sharpe", "mean"), win_rate=("rl_win_rate", "mean"),
        profitable=("rl_total_dollar_pnl", lambda x: int((x > 0).sum())), months=("test_month", "size"),
    ).sort_values("pnl", ascending=False)
    pair_summ = [
        ["Pair", "Total RL PnL", "Avg Sharpe", "Avg Win Rate", "Profitable Months"],
    ] + [
        [pair, usd(p["pnl"]), signed(p["sharpe"]), f"{p['win_rate']:.1%}", f"{p['profitable']:.0f} / {p['months']:.0f}"]
        for pair, p in by_pair.iterrows()
    ]
    t = Table(pair_summ, colWidths=[1.3 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch, 1.4 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#37474f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8dc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eceff1")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        *pnl_colors(1, by_pair["pnl"]),
    ]))
    elements.append(t)

    # Chart
    if os.path.exists(CHART_STATARB):
        elements.append(Spacer(1, 0.2 * inch))
        elements.append(Paragraph("3.4 Equity Curves (Out-of-Sample)", h2))
        img = Image(CHART_STATARB, width=6.5 * inch, height=3.7 * inch)
        elements.append(img)
        elements.append(Paragraph(
            "Figure: Per-pair equity curves. Blue = RL stat-arb agent, Orange = z-score baseline. "
            "Dashed line = $1,000 starting capital.",
            caption,
        ))

    elements.append(PageBreak())

    # ── Phase Comparison ────────────────────────────────────
    elements.append(Paragraph("4. Phase 1 vs Phase 2 Comparison", h1))
    elements.append(Paragraph(
        "How the two set-ups differ. Both P&amp;L figures come from fill models that favour the agent:",
        body,
    ))

    compare = [
        ["Aspect", "Phase 1: Single-Name MM", "Phase 2: Pairs Stat-Arb"],
        ["Strategy", "Quote both sides on one stock", "Quote spread between pair"],
        ["Fill Rule", "Next bar touches the quote", "Leg lows and highs combined"],
        ["Intended Edge", "Bid-ask spread capture", "Spread mean-reversion"],
        ["Inventory Risk", "Directional single-stock exposure", "Market-neutral pair position"],
        ["Kill Switch", "Always fired at 180 bars", "Disabled for this run"],
        ["Sharpe", "−30 to −35", f"{signed(folds['rl_dollar_sharpe'].mean())} average (simulated)"],
        ["Win Rate", "43–53%", f"{folds['rl_win_rate'].min():.0%}–{folds['rl_win_rate'].max():.0%}"],
    ]
    t = Table(compare, colWidths=[1.5 * inch, 2.4 * inch, 2.4 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8dc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eceff1")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t)

    if os.path.exists(CHART_OVERLAY):
        elements.append(Spacer(1, 0.2 * inch))
        elements.append(Paragraph("Phase 1 Profit Overlay Results (for reference):", body_bold))
        img = Image(CHART_OVERLAY, width=6.0 * inch, height=3.2 * inch)
        elements.append(img)
        elements.append(Paragraph(
            "Figure: Phase 1 profit overlay — gating never opened because the RL agent "
            "never produced a profitable warmup month.",
            caption,
        ))

    elements.append(PageBreak())

    # ── Key Findings ────────────────────────────────────────
    elements.append(Paragraph("5. Key Findings &amp; Insights", h1))

    elements.append(Paragraph("<b>1. Single-name RL market making lost money even with generous fills.</b>", body_bold))
    elements.append(Paragraph(
        "The OHLC fill model (buy if low ≤ bid) fills every quote the next bar touches. A stricter rule, "
        "under which price must trade through the quote, makes results worse, not better.",
        body,
    ))

    elements.append(Paragraph("<b>2. Hedging removes market exposure, not adverse selection.</b>", body_bold))
    elements.append(Paragraph(
        "Trading the spread makes every fill market-neutral, but the quotes still fill when the spread runs through "
        "them. The simulator hides that cost, because it lets each leg trade at its best price of the minute.",
        body,
    ))

    elements.append(Paragraph("<b>3. Results differ widely by pair.</b>", body_bold))
    elements.append(Paragraph(
        f"The best pair made {usd(by_pair['pnl'].max())} ({by_pair['pnl'].idxmax()}) and the worst "
        f"{usd(by_pair['pnl'].min())} ({by_pair['pnl'].idxmin()}). With {folds['test_month'].nunique()} test months each, "
        "the difference could be chance.",
        body,
    ))

    elements.append(Paragraph("<b>4. The baseline comparison is not like for like.</b>", body_bold))
    elements.append(Paragraph(
        f"The RL agent beat the z-score baseline in {beats} of {n} folds, but the baseline trades at mid prices while the "
        "agent is filled at its own better quotes under the generous fill rule.",
        body,
    ))

    elements.append(Spacer(1, 0.2 * inch))

    # ── Limitations & Future Work ───────────────────────────
    elements.append(Paragraph("6. Limitations &amp; Future Work", h1))
    elements.append(Paragraph("<b>Limitations:</b>", body_bold))
    elements.append(Paragraph("• The spread fill rule combines leg prices from different moments of the bar, which inflates every P&amp;L in section 3", bullet))
    elements.append(Paragraph("• OHLC bar-based fill simulation — does not model queue position, partial fills, or latency", bullet))
    elements.append(Paragraph("• 4-month data window — limited sample for robust statistical conclusions", bullet))
    elements.append(Paragraph("• Transaction costs modeled as fixed bps — real costs vary with size and market conditions", bullet))
    elements.append(Paragraph("• Dollar PnL scaling assumes constant position sizing relative to capital", bullet))
    elements.append(Paragraph("• SPY/IVV pair performs poorly — pair selection needs systematic screening", bullet))
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(Paragraph("<b>Future Work:</b>", body_bold))
    elements.append(Paragraph("• Probabilistic fill model (fill probability ∝ quote depth and volatility)", bullet))
    elements.append(Paragraph("• Dynamic pair selection: drop pairs when cointegration breaks down", bullet))
    elements.append(Paragraph("• Multi-pair portfolio optimization with correlation-based position sizing", bullet))
    elements.append(Paragraph("• Tick-level or LOB data for more realistic fill simulation", bullet))
    elements.append(Paragraph("• Longer out-of-sample period (6–12 months) for strategy validation", bullet))
    elements.append(Paragraph("• SAC or TD3 algorithms as alternatives to PPO for continuous action spaces", bullet))

    elements.append(Spacer(1, 0.3 * inch))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#b0bec5")))
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(Paragraph(
        "<b>Repository:</b> Aayush-Bhan123/RL-Market-Maker-Microstructure-Predictor-Trading-Strategy",
        ParagraphStyle("Footer", parent=body, fontSize=9, textColor=colors.HexColor("#757575")),
    ))

    # Build
    doc.build(elements)
    print(f"PDF report saved to: {OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
