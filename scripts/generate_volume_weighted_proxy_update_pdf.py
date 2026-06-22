#!/usr/bin/env python3
"""Generate a standalone PDF report for the volume-weighted order-flow proxy update."""
import os
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(ROOT, "reports")
OUTPUT_PDF = os.path.join(REPORTS_DIR, "Danveer_Volume_Weighted_Order_Flow_Update_2026-04-26.pdf")


def _safe_read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _fmt(value, digits: int = 4) -> str:
    try:
        if pd.isna(value):
            return "N/A"
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def _table_style(header_color: str = "#0f172a") -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]
    )


def _add_table(elems, styles, title: str, rows, col_widths, header_color: str = "#0f172a"):
    elems.append(Paragraph(f"<b>{title}</b>", styles["Heading3"]))
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(_table_style(header_color))
    elems.append(table)
    elems.append(Spacer(1, 10))


def _add_chart(elems, styles, title: str, path: str, explanation: str):
    if not os.path.exists(path):
        return

    img_reader = ImageReader(path)
    iw, ih = img_reader.getSize()
    max_w = 7.0 * inch
    max_h = 4.6 * inch
    scale = min(max_w / float(iw), max_h / float(ih))

    elems.append(Paragraph(f"<b>{title}</b>", styles["Heading3"]))
    elems.append(Image(path, width=float(iw) * scale, height=float(ih) * scale))
    elems.append(Spacer(1, 6))
    elems.append(Paragraph(explanation, styles["BodyText"]))
    elems.append(Spacer(1, 10))


def build_report() -> str:
    os.makedirs(REPORTS_DIR, exist_ok=True)

    baseline_summary = _safe_read_csv(os.path.join(REPORTS_DIR, "microstructure_baselines_1min_summary.csv"))
    rl_summary = _safe_read_csv(os.path.join(REPORTS_DIR, "microstructure_rl_vs_baselines_summary.csv"))
    rl_by_symbol = _safe_read_csv(os.path.join(REPORTS_DIR, "microstructure_rl_by_symbol.csv"))

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=9, leading=12))

    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=LETTER,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    elems = []

    elems.append(Paragraph("Volume-Weighted Order-Flow Proxy Update", styles["Title"]))
    elems.append(Paragraph("Prepared for Danveer | Date: 2026-04-26", styles["Small"]))
    elems.append(Spacer(1, 10))

    elems.append(
        Paragraph(
            "<b>What changed</b><br/>"
            "The order-flow proxy used by the 1-minute microstructure model was updated from plain signed share volume to a volume-weighted signed notional pressure measure. "
            "Concretely, the proxy now uses sign(price change) multiplied by close and volume, then normalizes by rolling dollar volume. "
            "This keeps the feature aligned with economic intensity rather than raw share count.",
            styles["BodyText"],
        )
    )
    elems.append(Spacer(1, 8))

    elems.append(
        Paragraph(
            "<b>Implementation status</b><br/>"
            "The feature builder was updated, the feature dataset was rebuilt, and the main PPO RL model was retrained on the refreshed dataset. "
            "This means the current baseline outputs, main RL outputs, and the saved model now reflect the volume-weighted proxy. "
            "The larger sweep, holdout refresh, and profit-overlay refresh were not rerun in this step.",
            styles["BodyText"],
        )
    )
    elems.append(Spacer(1, 10))

    rows = [["Metric", "Result"]]
    if not rl_summary.empty:
        rl_row = rl_summary[rl_summary["baseline"] == "rl_market_maker"]
        sym_row = rl_summary[rl_summary["baseline"] == "symmetric_market_maker"]
        ofi_row = rl_summary[rl_summary["baseline"] == "ofi_threshold_rule"]
        if not rl_row.empty:
            rows.append(["RL mean total PnL", _fmt(rl_row.iloc[0]["mean_total_pnl"])])
            rows.append(["RL mean Sharpe", _fmt(rl_row.iloc[0]["mean_sharpe"])])
            rows.append(["RL mean max drawdown", _fmt(rl_row.iloc[0]["mean_max_drawdown"])])
        if not sym_row.empty:
            rows.append(["Symmetric MM mean total PnL", _fmt(sym_row.iloc[0]["mean_total_pnl"])])
            rows.append(["Symmetric MM mean Sharpe", _fmt(sym_row.iloc[0]["mean_sharpe"])])
        if not ofi_row.empty:
            rows.append(["Flow-threshold baseline mean total PnL", _fmt(ofi_row.iloc[0]["mean_total_pnl"])])
            rows.append(["Flow-threshold baseline mean Sharpe", _fmt(ofi_row.iloc[0]["mean_sharpe"])])
    _add_table(elems, styles, "Headline Results After Proxy Update", rows, [2.8 * inch, 2.1 * inch], "#1d4ed8")

    baseline_rows = [["Baseline", "Mean Total PnL", "Mean Sharpe", "Mean Win Rate"]]
    if not baseline_summary.empty:
        for _, row in baseline_summary.iterrows():
            baseline_rows.append([
                str(row["baseline"]),
                _fmt(row["mean_total_pnl"]),
                _fmt(row["mean_sharpe"]),
                _fmt(row["mean_win_rate"]),
            ])
    _add_table(elems, styles, "Refreshed Baseline Summary", baseline_rows, [2.2 * inch, 1.2 * inch, 1.0 * inch, 1.0 * inch], "#0f766e")

    symbol_rows = [["Symbol", "Total PnL", "Sharpe", "Avg Abs Inventory"]]
    if not rl_by_symbol.empty:
        ranked = rl_by_symbol.sort_values("sharpe", ascending=False)
        for _, row in pd.concat([ranked.head(3), ranked.tail(3)], ignore_index=True).iterrows():
            symbol_rows.append([
                str(row["symbol"]),
                _fmt(row["total_pnl"]),
                _fmt(row["sharpe"]),
                _fmt(row["avg_abs_inventory"]),
            ])
    _add_table(elems, styles, "Best And Worst RL Symbols After Retraining", symbol_rows, [1.2 * inch, 1.4 * inch, 1.1 * inch, 1.5 * inch], "#7c3aed")

    _add_chart(
        elems,
        styles,
        "Refreshed Baseline Chart",
        os.path.join(REPORTS_DIR, "microstructure_baselines_1min.png"),
        "This chart shows the baseline set after rebuilding the dataset with the volume-weighted proxy. The main takeaway is that the baseline difficulty of the problem did not disappear; the active simple strategies remain economically weak.",
    )

    _add_chart(
        elems,
        styles,
        "Refreshed RL Versus Baselines Chart",
        os.path.join(REPORTS_DIR, "microstructure_rl_vs_baselines.png"),
        "This chart reflects the retrained PPO model after the proxy update. In this run, the RL model remained unstable overall, with positive performance concentrated in a small subset of symbols such as CVX and XOM, while many other names remained negative. That means the proxy change is implemented, but it is not by itself a profitability fix.",
    )

    elems.append(
        Paragraph(
            "<b>Interpretation</b><br/>"
            "The requested feature change is now live in the main model path. The updated results show that using a volume-weighted order-flow proxy is technically implemented and end-to-end active in the refreshed main training run. "
            "However, this single feature change did not solve the broader stability problem. The results still show concentration in a few winning symbols and substantial weakness in several others.",
            styles["BodyText"],
        )
    )
    elems.append(Spacer(1, 8))

    elems.append(
        Paragraph(
            "<b>Important caveat</b><br/>"
            "This PDF covers the refreshed baseline dataset and the refreshed main PPO training run only. The walk-forward sweep and profit-overlay outputs were not regenerated after this proxy change, so those older reports should not be presented as if they already incorporate the new proxy.",
            styles["BodyText"],
        )
    )
    elems.append(Spacer(1, 10))

    elems.append(Paragraph(f"Generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Small"]))

    doc.build(elems)
    return OUTPUT_PDF


if __name__ == "__main__":
    path = build_report()
    print(f"PDF report created: {path}")