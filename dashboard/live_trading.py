#!/usr/bin/env python3
"""
Live Trading Dashboard — real-time P&L chart + positions + trade log.

Reads the JSONL session log written by monday_session.py and auto-refreshes
every 10 seconds. Open in your browser at http://127.0.0.1:8050

Usage:
  python3 dashboard/live_trading.py
"""

import json
import os
from bisect import bisect_right
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import dash
import plotly.graph_objects as go
from dash import dcc, html
from dash.dependencies import Input, Output
from plotly.subplots import make_subplots

# ── Paths ──────────────────────────────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "live_sessions")
ACTIVE_SESSION_FILE = os.path.join(LOG_DIR, "active_session.json")


def load_session_events(path: str) -> list:
    """Read all JSONL events from a session file."""
    events = []
    if not os.path.exists(path):
        return events
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return events


def get_active_session_path() -> str:
    """Return the path to the active session log."""
    if os.path.exists(ACTIVE_SESSION_FILE):
        with open(ACTIVE_SESSION_FILE) as f:
            info = json.load(f)
            return info.get("session_file", "")
    # Fallback: most recent file in LOG_DIR
    if os.path.exists(LOG_DIR):
        files = sorted(Path(LOG_DIR).glob("session_*.jsonl"))
        if files:
            return str(files[-1])
    return ""


def et_time(event: dict) -> datetime:
    """When it happened in New York, without the zone, so that Plotly shows it unchanged"""
    et = datetime.fromisoformat(event["ts"]).astimezone(ZoneInfo("America/New_York"))
    return et.replace(tzinfo=None)


def pnl_history(events: list) -> tuple:
    """Times and session P&L through the day. In logs up to 2026-12-29, only kill_switch events
    follow once the daily loss limit trips."""
    fields = {"snapshot": "session_pnl", "kill_switch": "pnl", "session_end": "session_pnl"}
    points = [
        (et_time(e), e[fields[e["event"]]])
        for e in events
        if e.get("event") in fields and fields[e["event"]] in e
    ]
    return [time for time, _ in points], [pnl for _, pnl in points]


# ── Dash App ──────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    title="Live Trading Dashboard",
    update_title=None,
)

app.layout = html.Div(
    style={"fontFamily": "Menlo, monospace", "padding": "20px", "backgroundColor": "#0d1117"},
    children=[
        # Header
        html.Div(
            [
                html.H1(
                    "📈 Live Pairs Trading Dashboard",
                    style={"color": "#58a6ff", "marginBottom": "5px"},
                ),
                html.Div(
                    id="status-bar",
                    style={"color": "#8b949e", "fontSize": "14px", "marginBottom": "20px"},
                ),
            ]
        ),
        # Top metrics row
        html.Div(
            id="metrics-row",
            style={"display": "flex", "gap": "20px", "marginBottom": "20px", "flexWrap": "wrap"},
        ),
        # Main chart
        dcc.Graph(id="pnl-chart", style={"height": "400px"}),
        # Bottom section: positions + trade log side by side
        html.Div(
            style={"display": "flex", "gap": "20px", "marginTop": "20px", "flexWrap": "wrap"},
            children=[
                # Positions table
                html.Div(
                    style={"flex": "1", "minWidth": "300px"},
                    children=[
                        html.H3("Open Positions", style={"color": "#c9d1d9"}),
                        html.Div(id="positions-table"),
                    ],
                ),
                # Trade log
                html.Div(
                    style={"flex": "1", "minWidth": "400px"},
                    children=[
                        html.H3("Recent Activity", style={"color": "#c9d1d9"}),
                        html.Div(
                            id="trade-log",
                            style={
                                "maxHeight": "300px",
                                "overflowY": "auto",
                                "backgroundColor": "#161b22",
                                "padding": "10px",
                                "borderRadius": "6px",
                                "border": "1px solid #30363d",
                            },
                        ),
                    ],
                ),
            ],
        ),
        # Auto-refresh every 10s
        dcc.Interval(id="refresh-interval", interval=10_000, n_intervals=0),
    ],
)


def metric_card(label: str, value: str, color: str = "#c9d1d9") -> html.Div:
    return html.Div(
        style={
            "backgroundColor": "#161b22",
            "padding": "15px 25px",
            "borderRadius": "8px",
            "border": "1px solid #30363d",
            "minWidth": "150px",
        },
        children=[
            html.Div(label, style={"color": "#8b949e", "fontSize": "12px", "marginBottom": "4px"}),
            html.Div(value, style={"color": color, "fontSize": "24px", "fontWeight": "bold"}),
        ],
    )


@app.callback(
    [
        Output("status-bar", "children"),
        Output("metrics-row", "children"),
        Output("pnl-chart", "figure"),
        Output("positions-table", "children"),
        Output("trade-log", "children"),
    ],
    Input("refresh-interval", "n_intervals"),
)
def update_dashboard(_):
    session_path = get_active_session_path()
    events = load_session_events(session_path) if session_path else []

    # Parse events
    snapshots = [e for e in events if e.get("event") == "snapshot"]
    actions = [e for e in events if e.get("event") == "bot_action"]
    session_start = next((e for e in events if e.get("event") == "session_start"), None)
    session_end = next((e for e in events if e.get("event") == "session_end"), None)

    # ── Status bar ──
    if not events:
        status = "⏳ No active session. Start with: python3 scripts/live/monday_session.py"
    elif session_end:
        status = f"✅ Session ended. Final P&L: ${session_end.get('session_pnl', 0):+.2f} | Trades: {session_end.get('trades', 0)}"
    else:
        last_snap = snapshots[-1] if snapshots else {}
        status = (
            f"🟢 LIVE | Last update: {last_snap.get('ts_et', '?')} ET | "
            f"Cycle: {last_snap.get('cycle', 0)} | "
            f"Pairs: {', '.join(session_start.get('pairs', [])) if session_start else '?'}"
        )

    # ── Metrics ──
    times, pnls = pnl_history(events)
    pnl = pnls[-1] if pnls else 0
    market_open = next((e for e in events if e.get("event") == "market_open"), {})
    equity = market_open.get("equity", 0) + pnl
    if session_end and "positions" in session_end:
        positions = [p["symbol"] for p in session_end["positions"]]
        unrealized = sum(p["unrealized_pl"] for p in session_end["positions"])
    else:
        latest = snapshots[-1] if snapshots else {}
        positions = latest.get("positions", [])
        unrealized = latest.get("total_unrealized", 0)

    metrics = [
        metric_card("Session P&L", f"${pnl:+.2f}", "#3fb950" if pnl >= 0 else "#f85149"),
        metric_card("Equity", f"${equity:,.2f}"),
        metric_card("Open Positions", str(len(positions))),
        metric_card(
            "Unrealized P&L", f"${unrealized:+.2f}", "#3fb950" if unrealized >= 0 else "#f85149"
        ),
        metric_card(
            "Entries Tried", str(len([a for a in actions if "Opening" in a.get("message", "")]))
        ),
    ]

    # ── P&L Chart ──
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=("Session P&L ($)", "Unrealized P&L ($)"),
        vertical_spacing=0.12,
    )

    if snapshots:
        unrealizeds = [s.get("total_unrealized", 0) for s in snapshots]

        # P&L line with color fill
        fig.add_trace(
            go.Scatter(
                x=times,
                y=pnls,
                mode="lines",
                name="Session P&L",
                line=dict(color="#58a6ff", width=2),
                fill="tozeroy",
                fillcolor="rgba(88,166,255,0.1)",
            ),
            row=1,
            col=1,
        )

        # Zero line
        fig.add_hline(y=0, line_dash="dash", line_color="#484f58", row=1, col=1)

        # Unrealized
        fig.add_trace(
            go.Bar(
                x=[et_time(s) for s in snapshots],
                y=unrealizeds,
                name="Unrealized",
                marker_color=["#3fb950" if v >= 0 else "#f85149" for v in unrealizeds],
                opacity=0.7,
            ),
            row=2,
            col=1,
        )

        # Trade markers, on the P&L line
        entries = [a for a in actions if "Opening" in a.get("message", "")]
        trade_times = [et_time(a) for a in entries]
        trade_values = [pnls[max(bisect_right(times, t) - 1, 0)] for t in trade_times]
        trade_labels = [a.get("pair", "") for a in entries]

        if trade_times:
            fig.add_trace(
                go.Scatter(
                    x=trade_times,
                    y=trade_values,
                    mode="markers",
                    name="Trade entries",
                    marker=dict(color="#d2a8ff", size=10, symbol="triangle-up"),
                    text=trade_labels,
                    hovertemplate="%{text}<br>P&L: $%{y:+.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    # Style
    fig.update_layout(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(color="#c9d1d9", family="Menlo, monospace"),
        showlegend=True,
        legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
        margin=dict(l=60, r=20, t=40, b=30),
    )
    fig.update_xaxes(gridcolor="#21262d", tickfont=dict(size=10))
    fig.update_yaxes(gridcolor="#21262d", tickfont=dict(size=10))

    # ── Positions Table ──
    if positions:
        positions_div = html.Div(
            [
                html.Div(symbol, style={"color": "#c9d1d9", "padding": "2px 0"})
                for symbol in positions
            ],
            style={
                "backgroundColor": "#161b22",
                "padding": "10px",
                "borderRadius": "6px",
                "border": "1px solid #30363d",
            },
        )
    else:
        text = "All flat" if snapshots else "No data yet"
        positions_div = html.Div(text, style={"color": "#8b949e", "padding": "10px"})

    # ── Trade Log ──
    recent_actions = actions[-30:]  # last 30 events
    log_elements = []
    for a in reversed(recent_actions):
        msg = a.get("message", "")
        ts = a.get("ts_et", "")
        pair = a.get("pair", "")

        if "[GUARD]" in msg:
            color = "#d29922"
            icon = "🛡️"
        elif "Opening" in msg:
            color = "#3fb950"
            icon = "📈"
        elif "Closing" in msg:
            color = "#f85149"
            icon = "📉"
        else:
            color = "#8b949e"
            icon = "•"

        log_elements.append(
            html.Div(
                f"{icon} [{ts}] {pair} {msg}",
                style={
                    "color": color,
                    "fontSize": "11px",
                    "padding": "2px 0",
                    "borderBottom": "1px solid #21262d",
                },
            )
        )

    if not log_elements:
        log_elements = [html.Div("No activity yet", style={"color": "#8b949e"})]

    trade_log = html.Div(log_elements)

    return status, metrics, fig, positions_div, trade_log


if __name__ == "__main__":
    print("=" * 60)
    print("  LIVE TRADING DASHBOARD")
    print("  Open: http://127.0.0.1:8050")
    print("  Auto-refreshes every 10 seconds")
    print("=" * 60)
    app.run(debug=False, host="127.0.0.1", port=8050)
