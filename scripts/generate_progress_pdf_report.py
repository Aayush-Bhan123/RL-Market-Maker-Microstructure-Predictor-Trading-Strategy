#!/usr/bin/env python3
"""Generate a comprehensive shareable PDF progress report for the microstructure RL project."""
import os
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(ROOT, "reports")
OUTPUT_PDF = os.path.join(REPORTS_DIR, "Danveer_Microstructure_RL_Progress_Report_2026-04-26.pdf")

CHART_FILES = [
    ("Universe quality and data diagnostics", "universe_quality_filter.png"),
    ("Original pairs diagnostic (before pivot)", "pairs_diagnostic_chart.png"),
    ("Cointegrated pairs backtest results", "cointegrated_pairs_backtest_charts.png"),
    ("Intraday backtest charts", "intraday_backtest_charts.png"),
    ("Microstructure baseline comparison", "microstructure_baselines_1min.png"),
    ("RL versus baseline comparison", "microstructure_rl_vs_baselines.png"),
    ("Holdout and walk-forward overview", "microstructure_rl_holdout_walkforward.png"),
    ("Profit overlay with risk controls", "microstructure_rl_profit_overlay.png"),
]

CHART_EXPLANATIONS = {
    "universe_quality_filter.png": [
        "This graphic summarizes the early data-quality screening step. It is meant to show which names had acceptable coverage, stability, and tradability characteristics before deeper strategy work was attempted.",
        "The main reason this chart matters is that weak data quality can create fake backtest edge. This step was used to reduce that risk before moving into pairs research and later the microstructure pivot.",
    ],
    "pairs_diagnostic_chart.png": [
        "This chart belongs to the original daily pairs workflow. It illustrates the statistical diagnostics used to judge whether candidate pairs had relationships consistent with a mean-reversion hypothesis.",
        "The important takeaway is not that the diagnostics were absent, but that they were not strong enough to support an economically convincing strategy in the current regime. That is what motivated the pivot away from pairs.",
    ],
    "cointegrated_pairs_backtest_charts.png": [
        "This figure shows the realized behavior of the original cointegration-based backtests. It provides the evidence that the earlier research direction was not producing robust, attractive results.",
        "In the project narrative, this chart is the visual justification for changing the problem statement. Instead of continuing to optimize a weak daily spread strategy, the work was redirected toward intraday microstructure-based market making.",
    ],
    "intraday_backtest_charts.png": [
        "This chart bridges the project from broad strategy experimentation into intraday execution-focused analysis. It shows that the meaningful action in this repository is happening at short horizons where quoting, flow, and inventory matter.",
        "The key interpretation is that intraday behavior is a more promising research surface than long-horizon spread convergence for this dataset and universe.",
    ],
    "microstructure_baselines_1min.png": [
        "This figure compares the transparent 1-minute baseline strategies built after the pivot: always-flat, momentum, volume-weighted flow threshold, and symmetric market maker. It is the first honest benchmark for the new problem framing.",
        "The chart shows that none of the simple baselines are economically impressive. Always-flat is zero by construction, while the active baselines are generally negative on mean PnL and Sharpe. That establishes that the problem is hard and that any improvement must be measured carefully.",
    ],
    "microstructure_rl_vs_baselines.png": [
        "This graphic compares the first trained RL market maker against the rule-based baselines on the common 1-minute dataset. It answers whether the RL setup is learning anything useful beyond simple heuristics.",
        "The result is mixed. RL shows competitive or better relative behavior than some simple rules, but it still does not solve profitability by itself. This is why the project later moved into sweep, holdout, and risk-gated deployment analysis instead of stopping here.",
    ],
    "microstructure_rl_holdout_walkforward.png": [
        "This chart summarizes the stronger validation phase: holdout month performance plus walk-forward folds. It is the main visual check against overfitting.",
        "The best tested configuration improved relative Sharpe versus the symmetric market maker across folds, with mean RL minus symmetric Sharpe around 1.7130 and a fold win rate of 1.0. However, the mean RL total PnL remained negative, which is why the project focus shifted from relative performance to actual profitability.",
    ],
    "microstructure_rl_profit_overlay.png": [
        "This figure shows the final profitability-control layer: monthly retraining, risk-off gating, and cold-start paper trading before going live. It represents the most deployment-oriented stage of the work so far.",
        "The key story in this chart is that profitability improved only after adding conservative deployment logic. In the current sample, March was held flat as warmup and April traded live with positive gated PnL, producing a positive mean gated portfolio PnL of about 1.6522. The lesson is that the policy should not be run continuously without regime-aware controls.",
    ],
}


def _safe_read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _fmt(x, digits: int = 4) -> str:
    if x is None:
        return "N/A"
    try:
        if pd.isna(x):
            return "N/A"
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def _table_style(header_color: str = "#1f2937") -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d1d5db")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]
    )


def _add_table_from_df(
    elems,
    styles,
    title: str,
    df: pd.DataFrame,
    cols,
    col_widths,
    max_rows: int = 20,
    header_color: str = "#1f2937",
):
    elems.append(Paragraph(f"<b>{title}</b>", styles["Heading3"]))
    if df.empty:
        elems.append(Paragraph("No data available for this section.", styles["Small"]))
        elems.append(Spacer(1, 6))
        return

    rows = [list(cols)]
    for _, r in df.head(max_rows).iterrows():
        out = []
        for c in cols:
            v = r.get(c, "N/A")
            if isinstance(v, float):
                out.append(_fmt(v))
            else:
                out.append(str(v))
        rows.append(out)

    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(_table_style(header_color=header_color))
    elems.append(t)
    if len(df) > max_rows:
        elems.append(Paragraph(f"Showing first {max_rows} of {len(df)} rows.", styles["Small"]))
    elems.append(Spacer(1, 8))


def _add_chart(elems, styles, caption: str, path: str):
    if not os.path.exists(path):
        return

    max_w = 7.0 * inch
    max_h = 4.8 * inch

    img_reader = ImageReader(path)
    iw, ih = img_reader.getSize()
    scale = min(max_w / float(iw), max_h / float(ih))
    w = float(iw) * scale
    h = float(ih) * scale

    elems.append(Paragraph(f"<b>{caption}</b>", styles["Heading3"]))
    elems.append(Image(path, width=w, height=h))
    elems.append(Spacer(1, 8))

    filename = os.path.basename(path)
    for paragraph in CHART_EXPLANATIONS.get(filename, []):
        elems.append(Paragraph(paragraph, styles["Small"]))
        elems.append(Spacer(1, 4))
    elems.append(Spacer(1, 6))


def _add_bullet_section(elems, styles, title: str, items):
    elems.append(Paragraph(f"<b>{title}</b>", styles["Heading3"]))
    for item in items:
        elems.append(Paragraph(f"- {item}", styles["Small"]))
    elems.append(Spacer(1, 8))


def _add_paragraph_section(elems, styles, title: str, paragraphs):
    elems.append(Paragraph(f"<b>{title}</b>", styles["Heading3"]))
    for paragraph in paragraphs:
        elems.append(Paragraph(paragraph, styles["BodyText"]))
        elems.append(Spacer(1, 5))
    elems.append(Spacer(1, 6))


def build_report() -> str:
    os.makedirs(REPORTS_DIR, exist_ok=True)

    baselines = _safe_read_csv(os.path.join(REPORTS_DIR, "microstructure_baselines_1min_summary.csv"))
    holdout = _safe_read_csv(os.path.join(REPORTS_DIR, "microstructure_rl_holdout_vs_baselines_summary.csv"))
    walkforward = _safe_read_csv(os.path.join(REPORTS_DIR, "microstructure_rl_walkforward_summary.csv"))
    overlay_summary = _safe_read_csv(os.path.join(REPORTS_DIR, "microstructure_rl_profit_overlay_summary.csv"))
    overlay_folds = _safe_read_csv(os.path.join(REPORTS_DIR, "microstructure_rl_profit_overlay_folds.csv"))

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=9, leading=12))
    styles.add(ParagraphStyle(name="Tiny", parent=styles["BodyText"], fontSize=8, leading=10))

    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=LETTER,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    elems = []

    title = "Microstructure RL Market-Making Progress Report"
    subtitle = "Prepared for Danveer | Date: 2026-04-26"
    elems.append(Paragraph(title, styles["Title"]))
    elems.append(Paragraph(subtitle, styles["Small"]))
    elems.append(Spacer(1, 10))

    overview = (
        "<b>Project Objective</b><br/>"
        "Pivot from daily cointegration pairs trading to a 1-minute microstructure-driven RL market-making strategy. "
        "The goal is to predict short-horizon pressure and quote adaptively with robust risk controls for profitability."
    )
    elems.append(Paragraph(overview, styles["BodyText"]))
    elems.append(Spacer(1, 8))

    executive_context = [
        "This project started as a quantitative trading research effort around mean-reverting pairs and then evolved into a broader microstructure-driven market-making system after the original signal family failed to hold up economically.",
        "The current work is not just model training. It includes hypothesis revision, feature engineering, simulator design, baseline construction, RL training, validation design, and deployment-style profit controls.",
        "The most important practical constraint has been that improving Sharpe relative to weak baselines is not enough. The work had to be pushed toward actual profitability, even if that meant trading less and staying flat during weak regimes.",
    ]
    _add_paragraph_section(elems, styles, "Project Context", executive_context)

    chronology = [
        "Started from daily cointegration pairs strategy; results were weak and unstable.",
        "Pivoted to 1-minute microstructure framing for short-horizon pressure prediction.",
        "Engineered features: returns/momentum, volatility windows, volume-weighted order-flow proxy, imbalance, spread proxy, VWAP distance.",
        "Implemented RL market-making environment with quote width/skew/size actions.",
        "Trained PPO and benchmarked against always-flat, momentum, volume-weighted flow threshold, symmetric MM.",
        "Added holdout month and walk-forward sweeps to reduce overfitting risk.",
        "Introduced strict risk-off plus cold-start deployment controls for profitability.",
    ]
    _add_bullet_section(elems, styles, "Full Work Chronology", chronology)

    starting_point = [
        "The work in the beginning of the research was centered on daily cointegration and pairs selection. The intent was to identify asset pairs with stable long-run relationships and then monetize spread mean reversion.",
        "Diagnostics and backtests showed that this framing was weak in the observed regime. Cointegration relationships were not stable enough, the realized economics were poor, and the strategy did not provide a credible path to robust profitability.",
        "That failure was important because it changed the research direction. Instead of continuing to optimize a weak daily signal, the project pivoted to the intraday domain where microstructure information can directly affect quoting quality and short-horizon edge.",
    ]
    _add_paragraph_section(elems, styles, "Phase 1: Original Pairs Research And Why It Was Abandoned", starting_point)

    pivot_detail = [
        "The new framing became: do not ask whether two instruments are cointegrated over long horizons; ask whether very short-horizon order-flow and price-pressure signals can help the agent quote more intelligently over the next few minutes.",
        "This changed the objective from spread speculation to adaptive market making. The system now tries to estimate near-term pressure and choose quote width, skew, and size while explicitly managing inventory and adverse selection risk.",
        "This is a better fit for the existing platform because the repository already includes a market-making interface, matching logic, feature extraction, and reinforcement-learning infrastructure. The pivot therefore reused the strongest parts of the codebase rather than forcing a weak research direction to continue.",
    ]
    _add_paragraph_section(elems, styles, "Phase 2: Pivot To 1-Minute Microstructure RL", pivot_detail)

    feature_detail = [
        "A dedicated 1-minute feature pipeline was built in scripts/run_microstructure_pivot.py. The state representation includes short-horizon return and momentum features, rolling volatility windows, volume imbalance, a volume-weighted order-flow proxy, spread proxies, mid-price changes, and VWAP distance.",
        "The specific features used were ret_1m, mom_3, mom_10, vol_15, vol_60, volume_imbalance_20, ofi_1, ofi_20, spread_proxy, mid_change_1m, and vwap_dist. Here, ofi_1 and ofi_20 now represent signed notional pressure, meaning price direction is weighted by traded dollar volume rather than raw share count. The target labels included forward 5-minute return and a binary direction label to support evaluation and possible supervised extensions.",
        "This stage was important because it produced the common dataset used by both the rule-based baselines and the RL agent. That keeps the comparison fair: everyone trades off the same information set and the same market sample.",
    ]
    _add_paragraph_section(elems, styles, "Phase 3: Feature Engineering And Dataset Construction", feature_detail)

    baseline_detail = [
        "Before training any RL policy, transparent baselines were required. Four benchmark strategies were evaluated on the 1-minute dataset: always-flat, momentum rule, volume-weighted flow threshold rule, and a symmetric market maker.",
        "This benchmark set matters because it prevents the RL policy from being judged only against a strawman. The always-flat baseline gives a trivial zero benchmark. The directional rules test whether simple microstructure heuristics already contain enough edge. The symmetric market maker tests whether standard passive quoting is already sufficient without any learning.",
        "The baseline results were generally weak from an economic standpoint. That reinforced the central conclusion that raw signal quality and execution conditions are challenging in this sample, and that any profitable strategy would need tighter control of risk, fills, and deployment conditions.",
    ]
    _add_paragraph_section(elems, styles, "Phase 4: Baseline Backtesting", baseline_detail)

    env_detail = [
        "A dataset-driven RL environment was then implemented in src/rl/microstructure_dataset_env.py. The environment uses historical 1-minute bars and engineered features rather than a stylized toy simulator.",
        "The observation contains the feature vector, normalized inventory, and a recent path of returns. The action space is continuous and controls quote width, skew, and size. The fill logic uses next-bar high and low to determine whether posted quotes would have been hit or lifted.",
        "The reward function combines bar-level equity change with explicit penalties for inventory and adverse selection. This design was chosen to encourage the agent to capture spread only when the expected microstructure conditions justify the risk.",
    ]
    _add_paragraph_section(elems, styles, "Phase 5: RL Environment And Reward Design", env_detail)

    training_detail = [
        "The first PPO training pipeline was then implemented and run using the dataset-driven environment. Training and evaluation were done by symbol, with comparisons merged back against the baseline outputs so the RL results could be judged in the same reporting format.",
        "The initial outcome was mixed. RL improved on some weak baselines and demonstrated that the state/action formulation contained usable structure, but it still did not clearly beat the symmetric market maker on the metric that mattered most: consistent net profitability.",
        "That result pushed the project into a more rigorous validation phase instead of celebrating relative improvements that were not economically convincing.",
    ]
    _add_paragraph_section(elems, styles, "Phase 6: First RL Training Cycle", training_detail)

    validation_detail = [
        "To reduce the risk of overfitting, a sweep and walk-forward runner was added. Multiple RL configurations were tested across hyperparameters such as reward settings, entropy, and training timesteps, with a dedicated holdout month and rolling monthly walk-forward folds.",
        "This stage produced a stronger presentation-ready validation story. One configuration improved relative Sharpe compared with the symmetric market maker in holdout and in both walk-forward folds.",
        "However, the profitability story still failed. Even when the RL setup won on relative Sharpe, aggregate PnL remained negative in the important evaluation slices. This was the key turning point where the project focus shifted fully from optimization to economics.",
    ]
    _add_paragraph_section(elems, styles, "Phase 7: Hyperparameter Sweep, Holdout, And Walk-Forward", validation_detail)

    diagnosis_detail = [
        "After the user pushed on the obvious issue, namely that the system was still not profitable, the work moved into diagnostics. The by-symbol holdout and overlay outputs showed severe month-to-month instability. Symbols that were strong winners in one month could flip sharply negative in the next month.",
        "That made naive winner-rotation unreliable. A prior-month top-k gating overlay was implemented, but it did not solve the problem because the symbol leadership regime itself was not stable enough.",
        "This was an important finding: the challenge was no longer just policy quality. It was deployment stability under nonstationary symbol-level regimes.",
    ]
    _add_paragraph_section(elems, styles, "Phase 8: Profitability Diagnostics", diagnosis_detail)

    overlay_detail = [
        "The next step was to treat the system more like a live deployment problem than a pure backtest problem. The profit overlay script retrains monthly, evaluates out of sample, and decides whether to trade based on recent realized quality.",
        "Strict risk-off gating was added, along with transaction-cost and slippage stress. If the previous out-of-sample month failed minimum quality thresholds, the strategy could stay flat instead of forcing trades.",
        "Cold-start risk-off was then added to avoid going live immediately in the first fold before there was any deployment evidence. In the current Jan-Apr sample, that conservative policy changed the gated portfolio from loss-making to positive mean total PnL, because March was treated as a paper-trade warmup and April was the first live month.",
    ]
    _add_paragraph_section(elems, styles, "Phase 9: Profit-First Deployment Controls", overlay_detail)

    milestones = [
        "Built 1-minute feature pipeline: momentum, volatility, volume-weighted order-flow proxy, volume imbalance, spread and VWAP distance.",
        "Implemented dataset-driven RL environment with continuous actions: quote width, skew, and size.",
        "Trained PPO policy and compared against baselines: always-flat, momentum, volume-weighted flow threshold, symmetric MM.",
        "Ran hyperparameter sweep, holdout month evaluation, and walk-forward validation.",
        "Added profitability overlay with strict risk-off gating and cold-start paper-trade deployment.",
    ]
    _add_bullet_section(elems, styles, "What Has Been Implemented", milestones)

    files_built = [
        "scripts/run_microstructure_pivot.py: builds the 1-minute feature dataset and baseline reports.",
        "src/rl/microstructure_dataset_env.py: dataset-driven RL environment with quote simulation and reward shaping.",
        "scripts/train_microstructure_rl.py: trains PPO and evaluates RL against baselines.",
        "scripts/run_microstructure_rl_sweep_walkforward.py: performs configuration sweep, holdout, and walk-forward evaluation.",
        "scripts/run_rl_profit_overlay.py: adds monthly retraining, risk gating, cold-start control, and execution-stress options.",
        "scripts/generate_progress_pdf_report.py: generates this shareable PDF from project artifacts.",
    ]
    _add_bullet_section(elems, styles, "Key Files Added Or Extended During The Work", files_built)

    methodology = [
        "Use the same 1-minute feature dataset for rule-based baselines and RL so comparisons remain apples-to-apples.",
        "Measure outcomes by symbol and by month rather than relying only on aggregate metrics, because the instability was highly regime-specific.",
        "Treat holdout and walk-forward reporting as mandatory, not optional, because the sample is small and overfitting risk is high.",
        "Judge success primarily by economic outcomes. Relative Sharpe improvement is useful but not sufficient if the deployment portfolio still loses money.",
        "Use conservative deployment filters when the policy is not robust enough to run continuously. Staying flat is preferable to forcing unprofitable trades.",
    ]
    _add_bullet_section(elems, styles, "Research Methodology And Decision Rules", methodology)

    metrics_rows = [["Section", "Metric", "Value"]]

    if not baselines.empty:
        sym = baselines[baselines["baseline"] == "symmetric_market_maker"]
        if not sym.empty:
            metrics_rows.append(["Initial Baseline", "Symmetric MM mean total PnL", _fmt(sym.iloc[0]["mean_total_pnl"])])
            metrics_rows.append(["Initial Baseline", "Symmetric MM mean Sharpe", _fmt(sym.iloc[0]["mean_sharpe"])])

    if not holdout.empty:
        rl_h = holdout[holdout["baseline"] == "rl_market_maker"]
        sym_h = holdout[holdout["baseline"] == "symmetric_market_maker"]
        if not rl_h.empty:
            metrics_rows.append(["Holdout (Apr 2026)", "RL mean total PnL", _fmt(rl_h.iloc[0]["mean_total_pnl"])])
            metrics_rows.append(["Holdout (Apr 2026)", "RL mean Sharpe", _fmt(rl_h.iloc[0]["mean_sharpe"])])
        if not sym_h.empty:
            metrics_rows.append(["Holdout (Apr 2026)", "Symmetric MM mean total PnL", _fmt(sym_h.iloc[0]["mean_total_pnl"])])
            metrics_rows.append(["Holdout (Apr 2026)", "Symmetric MM mean Sharpe", _fmt(sym_h.iloc[0]["mean_sharpe"])])

    if not walkforward.empty:
        best = walkforward.sort_values("mean_rl_minus_sym_sharpe", ascending=False).head(1)
        if not best.empty:
            metrics_rows.append(["Walk-Forward", "Best config", str(best.iloc[0]["config"])])
            metrics_rows.append(["Walk-Forward", "Mean RL minus Sym Sharpe", _fmt(best.iloc[0]["mean_rl_minus_sym_sharpe"])])
            metrics_rows.append(["Walk-Forward", "Mean RL total PnL", _fmt(best.iloc[0]["mean_rl_total_pnl"])])

    if not overlay_summary.empty:
        o = overlay_summary.iloc[0]
        metrics_rows.append(["Profit Overlay", "Mean gated RL total PnL", _fmt(o["mean_gated_rl_total_pnl"])])
        metrics_rows.append(["Profit Overlay", "Mean gated RL Sharpe", _fmt(o["mean_gated_rl_sharpe"])])
        metrics_rows.append(["Profit Overlay", "Gated profitable fold rate", _fmt(o["gated_profitable_fold_rate"], digits=2)])

    table = Table(metrics_rows, colWidths=[1.75 * inch, 2.75 * inch, 1.6 * inch], repeatRows=1)
    table.setStyle(_table_style())

    elems.append(Paragraph("<b>Key Results Snapshot</b>", styles["Heading3"]))
    elems.append(table)
    elems.append(Spacer(1, 10))

    if not overlay_folds.empty:
        latest = overlay_folds.tail(2).copy()
        fold_rows = [["Month", "Gate", "Active Symbols", "Gated Mean PnL"]]
        for _, r in latest.iterrows():
            fold_rows.append([
                str(r.get("test_month", "N/A")),
                str(r.get("gate_source", "N/A")),
                str(int(r.get("n_active", 0))),
                _fmt(r.get("gated_rl_mean_total_pnl", None)),
            ])
        fold_table = Table(fold_rows, colWidths=[1.1 * inch, 2.4 * inch, 1.2 * inch, 1.4 * inch], repeatRows=1)
        fold_table.setStyle(_table_style(header_color="#334155"))
        elems.append(Paragraph("<b>Recent Fold Outcomes</b>", styles["Heading3"]))
        elems.append(fold_table)
        elems.append(Spacer(1, 10))

    interpretation = (
        "<b>Current Interpretation</b><br/>"
        "The always-on RL policy improves relative risk-adjusted metrics in multiple folds, but standalone profitability is unstable. "
        "Profitability improved after adding strict risk-off deployment and a cold-start paper-trading month: the gated portfolio now shows "
        "positive mean PnL on the current Jan-Apr sample."
    )
    elems.append(Paragraph(interpretation, styles["BodyText"]))
    elems.append(Spacer(1, 8))

    interpretation_detail = [
        "The strongest conclusion from the work so far is that the project did find a more credible direction after abandoning the weak daily pairs framing. The microstructure RL setup is much better aligned with the available platform and with the behavior seen in the data.",
        "The second conclusion is that there is a large difference between model promise and deployable profitability. The project only became economically positive in the current sample after adding explicit deployment logic that can stay flat during weak or unproven conditions.",
        "The third conclusion is that symbol-level and month-level instability are the main remaining risks. The next iteration should therefore focus less on making the policy more complex and more on making the deployment filter more conservative and robust under stress.",
    ]
    _add_paragraph_section(elems, styles, "Detailed Interpretation Of Results", interpretation_detail)

    challenges = [
        "Daily cointegration relationships were too weak to justify continued investment in that strategy family.",
        "Baseline microstructure rules and early RL runs often improved relative metrics without solving net profitability.",
        "Symbol winners rotated across months, so naive prior-winner gating was unreliable.",
        "The sample history currently used for walk-forward is still limited, which means conclusions should be treated as promising rather than production-final.",
        "Execution realism matters materially. Once slippage and transaction-cost stress are introduced, fragile apparent edge disappears quickly.",
    ]
    _add_bullet_section(elems, styles, "Key Challenges Encountered", challenges)

    lessons = [
        "Do not keep optimizing a weak framing when diagnostics show the regime has moved on.",
        "Use transparent baselines early so the RL policy has to beat something meaningful.",
        "Build reporting at the symbol and month level; aggregate averages hide regime breaks.",
        "A profitable deployment policy can require not trading. Flat is a valid action.",
        "The right success metric for this work is robust positive PnL under stress, not only headline Sharpe improvement.",
    ]
    _add_bullet_section(elems, styles, "Lessons Learned So Far", lessons)

    next_steps = [
        "Stress test with higher slippage and transaction costs to verify robustness.",
        "Grid search gate thresholds (mean Sharpe, mean PnL, positive symbol fraction) with conservative selection.",
        "Extend walk-forward history to additional months before production deployment.",
        "Add downside-aware objective terms (drawdown or tail-risk penalty) during training.",
    ]
    elems.append(Paragraph("<b>Recommended Next Steps</b>", styles["Heading3"]))
    for item in next_steps:
        elems.append(Paragraph(f"- {item}", styles["Small"]))

    elems.append(PageBreak())
    elems.append(Paragraph("<b>Detailed Result Tables</b>", styles["Heading2"]))
    elems.append(Spacer(1, 4))

    _add_table_from_df(
        elems,
        styles,
        title="Baseline Summary (1-minute)",
        df=baselines,
        cols=[
            "baseline",
            "symbols",
            "mean_total_pnl",
            "mean_sharpe",
            "mean_max_drawdown",
            "mean_win_rate",
        ],
        col_widths=[1.8 * inch, 0.6 * inch, 1.0 * inch, 0.8 * inch, 1.1 * inch, 0.8 * inch],
        max_rows=20,
        header_color="#0f766e",
    )

    _add_table_from_df(
        elems,
        styles,
        title="Holdout (Apr 2026) vs Baselines",
        df=holdout,
        cols=[
            "baseline",
            "symbols",
            "mean_total_pnl",
            "mean_sharpe",
            "mean_max_drawdown",
            "mean_win_rate",
        ],
        col_widths=[1.8 * inch, 0.6 * inch, 1.0 * inch, 0.8 * inch, 1.1 * inch, 0.8 * inch],
        max_rows=20,
        header_color="#7c3aed",
    )

    _add_table_from_df(
        elems,
        styles,
        title="Walk-Forward Summary",
        df=walkforward,
        cols=[
            "config",
            "n_folds",
            "mean_rl_sharpe",
            "mean_sym_sharpe",
            "mean_rl_minus_sym_sharpe",
            "mean_rl_total_pnl",
            "mean_sym_total_pnl",
        ],
        col_widths=[2.0 * inch, 0.55 * inch, 0.8 * inch, 0.8 * inch, 0.95 * inch, 0.85 * inch, 0.85 * inch],
        max_rows=20,
        header_color="#1d4ed8",
    )

    _add_table_from_df(
        elems,
        styles,
        title="Profit Overlay Summary",
        df=overlay_summary,
        cols=[
            "n_folds",
            "mean_gated_rl_sharpe",
            "mean_gated_rl_total_pnl",
            "gated_fold_win_rate_vs_sym_sharpe",
            "gated_profitable_fold_rate",
        ],
        col_widths=[0.7 * inch, 1.3 * inch, 1.3 * inch, 1.9 * inch, 1.4 * inch],
        max_rows=10,
        header_color="#9a3412",
    )

    _add_table_from_df(
        elems,
        styles,
        title="Profit Overlay Fold-by-Fold",
        df=overlay_folds,
        cols=[
            "test_month",
            "gate_source",
            "n_active",
            "gated_rl_mean_sharpe",
            "gated_rl_mean_total_pnl",
            "gated_profitable",
        ],
        col_widths=[0.85 * inch, 2.2 * inch, 0.6 * inch, 1.0 * inch, 1.1 * inch, 0.8 * inch],
        max_rows=24,
        header_color="#4b5563",
    )

    elems.append(PageBreak())
    elems.append(Paragraph("<b>All Available Charts</b>", styles["Heading2"]))
    elems.append(Paragraph("This section includes every generated chart artifact found in reports for visual context.", styles["Small"]))
    elems.append(Spacer(1, 6))

    chart_count = 0
    for caption, filename in CHART_FILES:
        chart_path = os.path.join(REPORTS_DIR, filename)
        if os.path.exists(chart_path):
            _add_chart(elems, styles, caption, chart_path)
            chart_count += 1

    if chart_count == 0:
        elems.append(Paragraph("No chart files were found in the reports directory.", styles["Small"]))

    artifact_lines = [
        "<b>Artifact Inventory Used in This Report</b>",
        "CSV artifacts:",
        "- microstructure_baselines_1min_summary.csv",
        "- microstructure_rl_holdout_vs_baselines_summary.csv",
        "- microstructure_rl_walkforward_summary.csv",
        "- microstructure_rl_profit_overlay_summary.csv",
        "- microstructure_rl_profit_overlay_folds.csv",
        "Chart artifacts:",
    ]
    for _, filename in CHART_FILES:
        artifact_lines.append(f"- {filename}")

    elems.append(PageBreak())
    elems.append(Paragraph("<b>Appendix: Data Sources</b>", styles["Heading2"]))
    for line in artifact_lines:
        elems.append(Paragraph(line, styles["Tiny"]))

    footer = f"Generated automatically from project artifacts on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    elems.append(Spacer(1, 10))
    elems.append(Paragraph(footer, styles["Small"]))

    doc.build(elems)
    return OUTPUT_PDF


if __name__ == "__main__":
    path = build_report()
    print(f"PDF report created: {path}")
