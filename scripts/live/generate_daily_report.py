#!/usr/bin/env python3
"""
generate_daily_report.py — Auto-generate a PDF report from any session log.
Usage:
    python3 scripts/live/generate_daily_report.py              # today
    python3 scripts/live/generate_daily_report.py --date 2026-06-09
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import matplotlib

matplotlib.use("Agg")
from io import BytesIO

import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--date", default=datetime.now().strftime("%Y-%m-%d"), help="Session date YYYY-MM-DD"
    )
    return p.parse_args()


def load_session(date_str):
    log_path = f"data/live_sessions/session_{date_str}.jsonl"
    if not os.path.exists(log_path):
        print(f"No session log found: {log_path}")
        sys.exit(1)
    events = []
    with open(log_path) as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    return events


def fig_to_image(fig, width=6.8 * inch, height=3.2 * inch):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return Image(buf, width=width, height=height)


def build_pnl_chart(snaps, entries):
    times = [s["ts_et"] for s in snaps]
    pnls = [s["session_pnl"] for s in snaps]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(len(pnls)), pnls, color="#58a6ff", linewidth=1.5)
    ax.fill_between(
        range(len(pnls)), pnls, 0, where=[p >= 0 for p in pnls], color="#3fb950", alpha=0.15
    )
    ax.fill_between(
        range(len(pnls)), pnls, 0, where=[p < 0 for p in pnls], color="#f85149", alpha=0.15
    )
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)

    for e in entries:
        ts = e["ts_et"]
        idx = next((i for i, s in enumerate(snaps) if s["ts_et"] >= ts), None)
        if idx is not None:
            ax.axvline(idx, color="#d2a8ff", linestyle=":", alpha=0.7)
            ax.scatter(
                [idx], [pnls[min(idx, len(pnls) - 1)]], color="#d2a8ff", s=80, zorder=5, marker="^"
            )
            ax.annotate(
                e.get("pair", ""),
                (idx, pnls[min(idx, len(pnls) - 1)]),
                fontsize=8,
                textcoords="offset points",
                xytext=(5, 10),
                color="#d2a8ff",
                fontweight="bold",
            )

    tick_idx = list(range(0, len(times), max(1, len(times) // 7)))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([times[i] for i in tick_idx], fontsize=8, rotation=30)
    ax.set_ylabel("Session P&L ($)", fontsize=10)
    ax.set_title("Intraday P&L Curve", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    return fig_to_image(fig)


def build_pair_chart(pair_pnl):
    fig, ax = plt.subplots(figsize=(7, max(2, len(pair_pnl) * 0.8)))
    pairs_list = sorted(pair_pnl.keys(), key=lambda x: pair_pnl[x])
    vals = [pair_pnl[p] for p in pairs_list]
    bar_colors = ["#27ae60" if v >= 0 else "#e74c3c" for v in vals]
    bars = ax.barh(pairs_list, vals, color=bar_colors, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="grey", linewidth=0.8)
    for bar, v in zip(bars, vals):
        offset = max(abs(max(vals) - min(vals)) * 0.03, 0.5) * (1 if v >= 0 else -1)
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2,
            f"${v:+.2f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_xlabel("P&L ($)")
    ax.set_title("P&L by Pair", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    return fig_to_image(fig, height=max(2.0, len(pair_pnl) * 0.6) * inch)


def build_guardrail_chart(snaps, actions):
    times = [s["ts_et"] for s in snaps]
    block_actions = [a for a in actions if "[GUARD]" in a.get("message", "")]
    entry_actions = [a for a in actions if "Opening" in a.get("message", "")]

    # Group blocks by pair
    pair_blocks = {}
    for b in block_actions:
        pair = b.get("pair", "unknown")
        pair_blocks.setdefault(pair, []).append(b)

    if not pair_blocks:
        return None

    # Find the most-blocked pair for the chart
    top_pair = max(pair_blocks, key=lambda p: len(pair_blocks[p]))
    blocks = pair_blocks[top_pair]

    fig, ax = plt.subplots(figsize=(9, 2.5))
    block_indices = []
    for b in blocks:
        idx = next((i for i, s in enumerate(snaps) if s["ts_et"] >= b["ts_et"]), None)
        if idx is not None:
            block_indices.append(idx)
    if block_indices:
        ax.scatter(
            block_indices,
            [1] * len(block_indices),
            color="#e74c3c",
            s=15,
            alpha=0.5,
            label=f"Blocked ({len(block_indices)}x)",
        )

    pair_entry = next((a for a in entry_actions if a.get("pair") == top_pair), None)
    if pair_entry:
        idx = next((i for i, s in enumerate(snaps) if s["ts_et"] >= pair_entry["ts_et"]), None)
        if idx:
            ax.scatter(
                [idx], [1], color="#27ae60", s=200, marker="*", zorder=5, label="Entry allowed"
            )

    ax.set_yticks([])
    tick_idx = list(range(0, len(times), max(1, len(times) // 7)))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([times[i] for i in tick_idx], fontsize=8, rotation=30)
    ax.set_title(f"{top_pair}: Guardrail Activity", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.2)
    return fig_to_image(fig, height=2.0 * inch)


def compute_pair_pnl(session_end):
    """Compute per-pair P&L from session_end positions."""
    positions = session_end.get("positions", [])
    # Map symbols to pairs (infer from known pairs list)
    pair_map = {
        "JPM": "JPM/BAC",
        "BAC": "JPM/BAC",
        "GS": "GS/MS",
        "MS": "GS/MS",
        "NVDA": "NVDA/AMD",
        "AMD": "NVDA/AMD",
        "AMZN": "AMZN/MSFT",
        "MSFT": "AMZN/MSFT",
        "XLE": "XLE/XOP",
        "XOP": "XLE/XOP",
        "JNJ": "JNJ/PFE",
        "PFE": "JNJ/PFE",
        "TLT": "TLT/IEF",
        "IEF": "TLT/IEF",
        "KO": "KO/PEP",
        "PEP": "KO/PEP",
        "WMT": "WMT/TGT",
        "TGT": "WMT/TGT",
        "XOM": "XOM/CVX",
        "CVX": "XOM/CVX",
    }
    pair_pnl = {}
    for p in positions:
        sym = p.get("symbol", "")
        pair = pair_map.get(sym, sym)
        upl = float(p.get("unrealized_pl", 0))
        pair_pnl[pair] = pair_pnl.get(pair, 0) + upl
    return pair_pnl


def generate_pdf(date_str, events):
    snaps = [e for e in events if e.get("event") == "snapshot"]
    actions = [e for e in events if e.get("event") == "bot_action"]
    session_end = next((e for e in events if e.get("event") == "session_end"), None)
    entries = [a for a in actions if "Opening" in a.get("message", "")]
    blocks = [a for a in actions if "[GUARD]" in a.get("message", "")]

    if not session_end or not snaps:
        print(f"Incomplete session log for {date_str}")
        sys.exit(1)

    # A session_end without equity means the closing snapshot failed; use the last snapshot.
    final_equity = session_end.get("equity", snaps[-1].get("equity"))
    session_pnl = session_end.get("session_pnl", snaps[-1].get("session_pnl"))
    pair_pnl = compute_pair_pnl(session_end)

    # Parse date for display
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    day_name = dt.strftime("%A")

    # Build charts
    pnl_chart = build_pnl_chart(snaps, entries)
    pair_chart = build_pair_chart(pair_pnl) if pair_pnl else None
    guard_chart = build_guardrail_chart(snaps, actions)

    # ─── PDF ───
    out_path = f"reports/session_report_{dt.strftime('%b%d').lower()}.pdf"
    os.makedirs("reports", exist_ok=True)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("t", parent=styles["Title"], fontSize=22, alignment=TA_CENTER)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=14, spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("s", parent=styles["BodyText"], fontSize=8, textColor=colors.grey)

    doc = SimpleDocTemplate(
        out_path,
        pagesize=letter,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
    )
    story = []

    # Title
    story.append(Paragraph("Daily Trading Report", title_style))
    story.append(
        Paragraph(
            f"{day_name} {dt.strftime('%B %d, %Y')} — Pairs Stat-Arb Paper Trading",
            ParagraphStyle(
                "sub",
                parent=styles["Normal"],
                fontSize=11,
                alignment=TA_CENTER,
                textColor=colors.grey,
            ),
        )
    )
    story.append(Spacer(1, 0.25 * inch))

    # Metrics
    pnl_color = colors.HexColor("#27ae60") if session_pnl >= 0 else colors.HexColor("#e74c3c")
    metrics = [
        ["Session P&L", f"${session_pnl:+.2f}", "Trades", str(len(entries))],
        ["Final Equity", f"${final_equity:,.2f}", "Guardrail Blocks", str(len(blocks))],
        ["Duration", f"{snaps[0]['ts_et']} - {snaps[-1]['ts_et']} ET", "Cycles", str(len(snaps))],
    ]
    mt = Table(metrics, colWidths=[1.8 * inch, 1.8 * inch, 1.8 * inch, 1.8 * inch])
    mt.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("TEXTCOLOR", (1, 0), (1, 0), pnl_color),
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.whitesmoke, colors.white]),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(mt)
    story.append(Spacer(1, 0.2 * inch))
    story.append(pnl_chart)
    if pair_chart:
        story.append(Spacer(1, 0.1 * inch))
        story.append(pair_chart)

    story.append(PageBreak())

    # Page 2: Trade log
    story.append(Paragraph("Trade Log", h2))
    trade_data = [["#", "Time (ET)", "Pair", "Action"]]
    for i, e in enumerate(entries, 1):
        trade_data.append([str(i), e["ts_et"], e.get("pair", ""), e.get("message", "")[:50]])
    if not entries:
        trade_data.append(["—", "—", "No trades placed", "—"])
    trade_data.append(["", "", "SESSION TOTAL", f"${session_pnl:+.2f}"])
    tt = Table(trade_data, colWidths=[0.4 * inch, 1.2 * inch, 1.3 * inch, 3.8 * inch])
    tt.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#f8f9fa")]),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                (
                    "BACKGROUND",
                    (0, -1),
                    (-1, -1),
                    colors.HexColor("#d4edda") if session_pnl >= 0 else colors.HexColor("#f8d7da"),
                ),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tt)
    story.append(Spacer(1, 0.25 * inch))

    # Positions
    positions = session_end.get("positions", [])
    if positions:
        story.append(Paragraph("Open Positions (Carrying Overnight)", h2))
        pos_data = [["Symbol", "Side", "Qty", "Entry", "Current", "Value", "P&L"]]
        total_val = 0
        total_upl = 0
        for p in positions:
            mkt_val = abs(float(p.get("market_value", 0)))
            upl = float(p.get("unrealized_pl", 0))
            total_val += mkt_val
            total_upl += upl
            pos_data.append(
                [
                    p["symbol"],
                    p["side"],
                    f"{float(p['qty']):.0f}",
                    f"${float(p.get('avg_entry_price', 0)):.2f}",
                    f"${float(p.get('current_price', 0)):.2f}",
                    f"${mkt_val:.2f}",
                    f"${upl:+.2f}",
                ]
            )
        pos_data.append(["TOTAL", "", "", "", "", f"${total_val:.2f}", f"${total_upl:+.2f}"])
        pt = Table(
            pos_data,
            colWidths=[
                0.8 * inch,
                0.7 * inch,
                0.5 * inch,
                0.95 * inch,
                0.95 * inch,
                1.1 * inch,
                0.9 * inch,
            ],
        )
        pt.setStyle(
            TableStyle(
                [
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#34495e")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -2),
                        [colors.white, colors.HexColor("#f4f6f7")],
                    ),
                    ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                    ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#d5dbdb")),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                    ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(pt)

    # Guardrail chart
    if guard_chart:
        story.append(Spacer(1, 0.2 * inch))
        story.append(Paragraph("Guardrail Activity", h2))
        story.append(guard_chart)
        if blocks:
            story.append(
                Paragraph(
                    f"<b>{len(blocks)} guardrail blocks</b> prevented entries during "
                    f"adverse conditions this session.",
                    body,
                )
            )

    story.append(Spacer(1, 0.3 * inch))
    story.append(
        Paragraph(
            "Paper trading. $250 target per leg. Z-score entry +/-1.5 sigma, exit +/-0.5. "
            "Alpaca IEX feed. 60s poll interval. 10 pairs monitored.",
            small,
        )
    )

    doc.build(story)
    print(f"PDF saved: {out_path}  ({os.path.getsize(out_path) // 1024} KB)")
    return out_path


if __name__ == "__main__":
    args = parse_args()
    events = load_session(args.date)
    generate_pdf(args.date, events)
