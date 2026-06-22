#!/usr/bin/env python3
"""
Generate a PDF that shows, pair by pair, how the risk guardrails would have
softened the Friday Jun 5 anomaly-day losses.

Reads the cached comparison produced by simulate_guardrails_comparison.py:
  reports/guardrails_comparison.csv

Output:
  reports/guardrails_report_jun5.pdf
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io import BytesIO

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

COMP_CSV = os.path.join(os.path.dirname(__file__), "..", "reports", "guardrails_comparison.csv")
OUT_PDF = os.path.join(os.path.dirname(__file__), "..", "reports", "guardrails_report_jun5.pdf")


def fig_to_image(fig, width=7.0 * inch, height=3.6 * inch):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return Image(buf, width=width, height=height)


def build_before_after_chart(df):
    d = df.sort_values("baseline_total")
    pairs = d["pair"].values
    base = d["baseline_total"].values
    guard = d["guardrail_total"].values
    y = np.arange(len(pairs))
    h = 0.4

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.barh(y + h / 2, base, height=h, color="#c0392b", label="Without guardrails")
    ax.barh(y - h / 2, guard, height=h, color="#27ae60", label="With guardrails")
    ax.set_yticks(y)
    ax.set_yticklabels(pairs, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Thu Jun 4 + Fri Jun 5 P&L ($, $1000/pair)")
    ax.set_title("Per-pair P&L: baseline RL vs guardrail-protected", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig_to_image(fig)


def build_waterfall_chart(df):
    base_total = df["baseline_total"].sum()
    guard_total = df["guardrail_total"].sum()
    saved = guard_total - base_total

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(
        ["Baseline\n(no guardrails)", "Damage\navoided", "Guardrail\nprotected"],
        [base_total, saved, guard_total],
        color=["#c0392b", "#2980b9", "#27ae60"],
    )
    for b, v in zip(bars, [base_total, saved, guard_total]):
        ax.text(b.get_x() + b.get_width() / 2, v + (8 if v >= 0 else -18),
                f"${v:+.0f}", ha="center", fontsize=11, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Book P&L ($)")
    ax.set_title("Friday anomaly: total book impact", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig_to_image(fig)


def main():
    if not os.path.exists(COMP_CSV):
        raise SystemExit(f"Missing {COMP_CSV}. Run scripts/simulate_guardrails_comparison.py first.")
    df = pd.read_csv(COMP_CSV)

    base_total = df["baseline_total"].sum()
    guard_total = df["guardrail_total"].sum()
    saved = guard_total - base_total
    base_green = int((df["baseline_total"] > 0).sum())
    guard_green = int((df["guardrail_total"] > 0).sum())
    worst_base = df["baseline_total"].min()
    worst_guard = df["guardrail_total"].min()
    worst_pair = df.loc[df["baseline_total"].idxmin(), "pair"]

    styles = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=styles["Title"], fontSize=20, alignment=TA_CENTER)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13, spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("s", parent=styles["BodyText"], fontSize=8, leading=10, textColor=colors.grey)

    doc = SimpleDocTemplate(OUT_PDF, pagesize=letter,
                            topMargin=0.6 * inch, bottomMargin=0.6 * inch,
                            leftMargin=0.6 * inch, rightMargin=0.6 * inch)
    story = []

    story.append(Paragraph("Risk Guardrails: Friday Jun 5 Anomaly", title))
    story.append(Paragraph("Before / after impact of circuit breaker, stop-loss, leg filter, and daily kill switch",
                           ParagraphStyle("sub", parent=styles["Normal"], fontSize=11, alignment=TA_CENTER, textColor=colors.grey)))
    story.append(Spacer(1, 0.2 * inch))

    # headline metrics box
    metrics = [
        ["Book P&L without guardrails", f"${base_total:,.2f}", f"{base_green}/{len(df)} pairs green"],
        ["Book P&L with guardrails", f"${guard_total:,.2f}", f"{guard_green}/{len(df)} pairs green"],
        ["Damage avoided", f"${saved:,.2f}", f"{(1 - guard_total/base_total)*100:.0f}% smaller drawdown" if base_total < 0 else ""],
        ["Worst single pair", f"${worst_base:,.2f} \u2192 ${worst_guard:,.2f}", f"({worst_pair})"],
    ]
    mt = Table(metrics, colWidths=[2.6 * inch, 2.2 * inch, 2.4 * inch])
    mt.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("TEXTCOLOR", (1, 0), (1, 0), colors.HexColor("#c0392b")),
        ("TEXTCOLOR", (1, 1), (1, 1), colors.HexColor("#27ae60")),
        ("TEXTCOLOR", (1, 2), (1, 2), colors.HexColor("#2980b9")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.whitesmoke, colors.white]),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(mt)
    story.append(Spacer(1, 0.15 * inch))
    story.append(build_waterfall_chart(df))
    story.append(Spacer(1, 0.1 * inch))

    story.append(Paragraph("How the four guardrails work", h2))
    story.append(Paragraph(
        "<b>1. Market circuit breaker.</b> If the reference index (SPY) makes an outsized daily move "
        "(&ge; 2.5%), the bot stops opening new mean-reversion trades and flattens existing ones. "
        "Friday Jun 5 SPY closed <b>-2.58%</b> (a 3.2&sigma; day), so the breaker was active all session.", body))
    story.append(Paragraph(
        "<b>2. Per-position stop-loss.</b> Any single pair is closed once it is down more than $75 "
        "(tightened to $40 while the breaker is active), so no one trade can bleed unbounded on a trend day.", body))
    story.append(Paragraph(
        "<b>3. Per-leg move filter.</b> A pair is not opened if either leg has already moved &ge; 5% on the day "
        "\u2014 a single name spiking usually means the relationship is temporarily broken.", body))
    story.append(Paragraph(
        "<b>4. Daily loss kill switch.</b> If the whole book loses more than $200 on the day, everything is "
        "flattened and trading halts until the next session.", body))

    story.append(PageBreak())
    story.append(Paragraph("Per-pair before / after", h2))
    story.append(build_before_after_chart(df))

    story.append(PageBreak())
    story.append(Paragraph("Detail table (sorted by baseline loss)", h2))

    d = df.sort_values("baseline_total")
    table_data = [["Pair", "Thu", "Fri", "Baseline", "Guarded", "Saved", "Guardrail action"]]
    for _, r in d.iterrows():
        table_data.append([
            r["pair"],
            f"{r['baseline_thu']:+.0f}",
            f"{r['baseline_fri']:+.0f}",
            f"{r['baseline_total']:+.0f}",
            f"{r['guardrail_total']:+.0f}",
            f"{r['saved']:+.0f}",
            str(r["notes"]),
        ])
    # totals row
    table_data.append([
        "TOTAL",
        f"{df['baseline_thu'].sum():+.0f}",
        f"{df['baseline_fri'].sum():+.0f}",
        f"{base_total:+.0f}",
        f"{guard_total:+.0f}",
        f"{saved:+.0f}",
        "",
    ])

    tbl = Table(table_data, colWidths=[0.95*inch, 0.6*inch, 0.6*inch, 0.85*inch, 0.85*inch, 0.7*inch, 2.0*inch], repeatRows=1)
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#34495e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#f4f6f7")]),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#d5dbdb")),
        ("LINEBELOW", (0, -2), (-1, -2), 0.5, colors.grey),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (5, -1), "RIGHT"),
    ]
    # color baseline/guarded/saved cells
    for i in range(1, len(table_data) - 1):
        base_v = float(table_data[i][3])
        guard_v = float(table_data[i][4])
        saved_v = float(table_data[i][5])
        style.append(("TEXTCOLOR", (3, i), (3, i), colors.HexColor("#27ae60") if base_v >= 0 else colors.HexColor("#c0392b")))
        style.append(("TEXTCOLOR", (4, i), (4, i), colors.HexColor("#27ae60") if guard_v >= 0 else colors.HexColor("#c0392b")))
        if saved_v > 0:
            style.append(("TEXTCOLOR", (5, i), (5, i), colors.HexColor("#2980b9")))
    tbl.setStyle(TableStyle(style))
    story.append(tbl)
    story.append(Spacer(1, 0.12 * inch))
    story.append(Paragraph(
        "Model assumptions: P&L is close-to-close on daily IEX bars, $1000 notional per pair. Stop-loss caps a "
        "position's loss at the stop level (assumes a fill near the stop given 60s polling on liquid names). The "
        "breaker flattens on the day SPY breaches -2.5%. This is paper/simulated capital for research only.", small))

    doc.build(story)
    print(f"Saved {OUT_PDF}  ({os.path.getsize(OUT_PDF)//1024} KB)")
    print(f"Baseline ${base_total:+.2f}  ->  Guarded ${guard_total:+.2f}  (saved ${saved:+.2f})")


if __name__ == "__main__":
    main()
