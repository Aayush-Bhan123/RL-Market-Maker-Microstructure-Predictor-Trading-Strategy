"""Rebuild the live Alpaca paper account's P&L from data/live_sessions (read-only, no API calls).

The session logs hold no fills or order ids. Two broker numbers are logged at every snapshot: equity
and total unrealised P&L. Equity minus unrealised P&L (cash plus cost basis) moves only when a position
is closed, so its change between two snapshots is realised P&L. It is credited to the sleeve whose
symbols left the book in that interval (or, if none left, joined it); several sleeves -> "multi".
What cannot be attributed (open-position mark-to-market) is reported as "mtm". Totals reconcile to
the logged equity path exactly; attribution is by symbol membership and so approximate.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
SESSIONS = REPO / "data" / "live_sessions"
START_EQUITY = 5000.0
SLEEVES_FROM = "2026-06-26"          # before this only the pairs bot traded
ANOMALY_DAY = "2026-07-07"           # a single -$684 print with four positions missing (see live ledger)

# universes as written in the sleeve scripts (checked 2026-12-17)
GAP = set("AAPL MSFT AMZN TSLA NFLX DIS V MA HD MCD PYPL SQ COIN PLTR SOFI SHOP F GM RIVN LCID "
          "UBER LYFT ABNB DASH SNAP PINS ROKU ZM".split())                       # scripts/gap_fade.py
ROT = set("XLF XLK XLE XLV XLI XLY XLP XLU XLB XLRE XLC".split())                # scripts/sector_rotation.py
FLOW = set("AAPL MSFT AMZN TSLA NVDA META GOOGL AMD NFLX".split())               # scripts/order_flow.py
LEGS = set("JPM BAC NVDA AMD UNP CSX ADBE CRM AMGN GILD PSX VLO BA LMT GOOGL META INTC IEF SHY".split())


def _ran(kind: str, day: str) -> bool:
    """Did the scalp / order_flow sleeve really trade that day (its log is not just 'Market closed')?"""
    f = SESSIONS / f"{kind}_{day}.log"
    if not f.exists():
        return False
    with open(f, errors="replace") as fh:
        return "Market closed" not in fh.read(300)


def sleeve_of(sym: str, day: str) -> str:
    if day < SLEEVES_FROM:
        return "pairs"
    if sym in LEGS:
        return "pairs|scalp" if _ran("scalp", day) or (sym in FLOW and _ran("order_flow", day)) else "pairs"
    if sym in ROT:
        return "rotation"
    if sym == "VXX":
        return "vol_meanrev"
    if sym in GAP:
        return "gap|flow" if sym in FLOW and _ran("order_flow", day) else "gap_fade"
    return "other"


def records() -> List[tuple]:
    out = []
    for f in glob.glob(str(SESSIONS / "session_2026-*.jsonl")):
        if "hybrid_am" in f:                      # a duplicate of session_2026-06-10.jsonl
            continue
        day = os.path.basename(f)[8:18]
        with open(f) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ev = r.get("event")
                if ev == "snapshot" and r.get("equity") is not None and r.get("total_unrealized") is not None:
                    out.append((r["ts"], day, "snap", float(r["equity"]), float(r["total_unrealized"]),
                                frozenset(r.get("positions") or [])))
                elif ev == "session_end" and r.get("equity") is not None:
                    pos = [x for x in (r.get("positions") or []) if float(x.get("qty") or 0)]
                    out.append((r["ts"], day, "end", float(r["equity"]),
                                sum(float(x.get("unrealized_pl") or 0) for x in pos),
                                frozenset(x["symbol"] for x in pos)))
                elif ev == "market_open" and r.get("equity") is not None:
                    out.append((r["ts"], day, "open", float(r["equity"]), None, None))
    out.sort(key=lambda x: x[0])
    return out


def rebuild() -> pd.DataFrame:
    """One row per logged session day: open/close equity, realised P&L by sleeve, day P&L, unattributed MTM."""
    real: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    eq: Dict[str, Dict] = {}
    prev = None
    for ts, day, kind, E, U, pos in records():
        d = eq.setdefault(day, {"open": np.nan, "close": np.nan, "has_end": False})
        if kind == "open":
            if np.isnan(d["open"]):
                d["open"] = E
            continue
        d["close"] = E
        d["has_end"] = d["has_end"] or kind == "end"
        if prev is not None:
            dR = (E - U) - (prev[0] - prev[1])
            moved = (prev[2] - pos) or (pos - prev[2])
            owners = {sleeve_of(s, day) for s in moved}
            key = owners.pop() if len(owners) == 1 else ("multi" if owners else "unexplained")
            if ANOMALY_DAY in (day, prev[3]):
                key = "jul7_anomaly"
            real[day][key] += dR
        prev = (E, U, pos, day)
    df = pd.DataFrame(eq).T.sort_index()
    rz = pd.DataFrame(real).T.reindex(df.index).fillna(0.0)
    cols = sorted(rz.columns)
    df = df.join(rz[cols])
    df[["open", "close"]] = df[["open", "close"]].astype(float)
    df["day_pnl"] = df["close"].diff()
    df.loc[df.index[0], "day_pnl"] = df["close"].iloc[0] - START_EQUITY
    df["mtm"] = df["day_pnl"] - df[cols].sum(axis=1)
    df.attrs["sleeve_cols"] = cols
    return df


def window(df: pd.DataFrame, start: str, end: str) -> Dict:
    """Observed block for a live period: equity change, daily Sharpe and realised P&L by sleeve."""
    w = df[(df.index >= start) & (df.index <= end)]
    cols = [c for c in df.attrs.get("sleeve_cols", []) if c in w]
    x = w["day_pnl"].to_numpy(float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    eqc = np.r_[0.0, np.cumsum(x)]
    return {
        "first": str(w.index[0]) if len(w) else None, "last": str(w.index[-1]) if len(w) else None,
        "days": int(len(w)), "net_usd": round(float(x.sum()), 2),
        "sharpe": round(float(x.mean() / sd * np.sqrt(252)), 2) if sd > 0 else None,
        "max_dd_usd": round(float((eqc - np.maximum.accumulate(eqc)).min()), 2),
        "equity_end": round(float(w["close"].iloc[-1]), 2) if len(w) else None,
        "realised_by_sleeve": {c: round(float(w[c].sum()), 2) for c in cols if abs(w[c].sum()) >= 0.5},
        "mtm_usd": round(float(w["mtm"].sum()), 2),
        "days_without_session_end": int((~w["has_end"].astype(bool)).sum()),
    }
