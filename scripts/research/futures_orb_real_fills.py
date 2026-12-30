#!/usr/bin/env python3
"""The MNQ opening-range breakout with real bid and ask prices. Rules written before any result.

futures_orb_vwap_backtest.py (rth_orb) assumes that every market order fills one tick worse than
planned. On 2019 to July 2026 minute bars, that rule breaks even at about 8 ticks a side. This test
measures the real cost on one-second quotes from Databento.

Registered 2026-12-30:

  days     every session from 2025-12-29 to 2026-07-24 with a bar in the 15:45 minute. Later days
           are the project's final test and are not read.
  rule     as in July: the range is the high and low of 09:30-09:44; the first break after 09:45
           sets the side; stop 0.4%, target 0.6%, out at 15:46; one contract, $0.62 a side.
  trader   looks at the last trade once a second. A break, a stop or the end of the day sends a
           market order: it buys at the ask and sells at the bid. The target is a limit order,
           filled only once the bid (for a long) reaches it or a trade goes past it.
  speed    two cases: the quote at the end of that same second, and the quote one second later.

What is measured, in ticks (0.25 points, $0.50) and averaged over all trades:

  cost     how much worse the entry and the exit filled than July's test assumed before its own
           one tick: than the range's edge, the stop, the target, or the last trade at 15:46. The
           sum of the two, divided by two, is the cost a side.

Verdict, on the slower case: 4 ticks a side or less, the breakout holds; between 4 and 8, thin;
8 or more, dead. No result with fewer than 120 trades or less than 99% of the seconds covered.

Also reported, but too noisy on 140 days to decide anything: the dollars made on these days, and the
days on which watching every second changes the trade itself (another side, or another exit).

    python scripts/research/futures_orb_real_fills.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import futures_orb_vwap_backtest as fb  # noqa: E402

QUOTES = REPO / "data" / "futures_bars" / "MNQ_quotes_1s.parquet"
OUT = REPO / "reports" / "futures_orb_real_fills"
FIRST, LAST = "2025-12-29", "2026-07-24"
OR_MINUTES, STOP_PCT, TARGET_R = 15, 0.004, 1.5
EXIT_MIN = fb.CASH_CLOSE - 15  # the 15:45 bar
TICK, POINT, FEE = (fb.SPECS["MNQ"][k] for k in ("tick", "point_value", "commission"))
# Seconds after 09:30:00. Second s ends at that time, so 901 is the first one after 09:45:00.
RANGE_END, ENTRY_END, FLAT = 900, 22_500, 22_560
SPEEDS = {"same_second": 0, "one_second_late": 1}
HOLDS, DEAD = 4.0, 8.0


def grid(day_quotes: pd.DataFrame) -> pd.DataFrame:
    """One row per second, 0 to two seconds after the exit; a quiet second keeps the last quote."""
    q = day_quotes.set_index("sec").reindex(range(FLAT + 3))
    q["traded"] = q["traded"].eq(True)  # a second with no record had no trade
    return q.ffill()


def one_trade(q: pd.DataFrame, high: float, low: float, delay: int) -> Optional[dict]:
    """The day's trade, or None if no second after 09:45 ended at or past the range's edge."""
    last, traded = q["last"].to_numpy(), q["traded"].to_numpy()
    w = np.arange(RANGE_END + 1, ENTRY_END + 1)
    up, down = traded[w] & (last[w] >= high), traded[w] & (last[w] <= low)
    if not (up | down).any():
        return None
    i = int(np.argmax(up | down))
    t, side = int(w[i]), 1 if up[i] else -1
    edge = high if side > 0 else low
    pay, get = (q["ask"], q["bid"]) if side > 0 else (q["bid"], q["ask"])
    pay, get = pay.to_numpy(), get.to_numpy()
    entry = pay[t + delay]
    stop, target = edge * (1 - side * STOP_PCT), edge * (1 + side * STOP_PCT * TARGET_R)
    limit = side * np.ceil(side * target / TICK - 1e-9) * TICK  # on a tick, never short of it
    s = np.arange(t + delay + 1, FLAT + 1)
    stopped = side * (last[s] - stop) <= 0
    reached = (side * (get[s] - limit) >= 0) | (side * (last[s] - limit) > 0)
    if (stopped | reached).any():
        j = int(np.argmax(stopped | reached))
        x = int(s[j])
        if stopped[j]:
            reason, planned, exit_px = "stop", stop, get[x + delay]
        else:
            reason, planned, exit_px = "target", target, limit
    else:
        x, reason, planned, exit_px = FLAT, "eod", last[FLAT], get[FLAT + delay]
    return {
        "side": "long" if side > 0 else "short",
        "entry_sec": t,
        "exit_sec": x,
        "exit_reason": reason,
        "entry_ticks": side * (entry - edge) / TICK,
        "exit_ticks": side * (planned - exit_px) / TICK,
        "gross_points": side * (exit_px - entry),
    }


def run(bars: pd.DataFrame, quotes: pd.DataFrame) -> tuple:
    """(one row per day, share of seconds covered). July's rule and both speeds, side by side."""
    in_dates = (bars["session_day"] >= FIRST) & (bars["session_day"] <= LAST)
    bars = bars[in_dates].sort_values(["session_day", "sess_min"]).reset_index(drop=True)
    full = bars.loc[bars["sess_min"] == EXIT_MIN, "session_day"].unique()
    bars = bars[bars["session_day"].isin(full)]
    july = fb.trades_to_frame(
        fb.backtest_orb(bars, fb.RTH_OPEN, OR_MINUTES, EXIT_MIN, STOP_PCT, TARGET_R, "rth_orb"),
        "MNQ",
    ).set_index("day")
    window = bars["sess_min"].between(fb.RTH_OPEN, fb.RTH_OPEN + OR_MINUTES - 1)
    edges = bars[window].groupby("session_day").agg(high=("high", "max"), low=("low", "min"))
    by_day = dict(tuple(quotes[quotes["session_day"].isin(full)].groupby("session_day")))
    rows, seen = [], []
    for day in full:
        q = by_day.get(day)
        seen.append(0 if q is None else q["sec"].between(RANGE_END + 1, FLAT).sum())
        row = {"day": day}
        if day in july.index:
            j = july.loc[day]
            row.update(july_side=j["side"], july_reason=j["exit_reason"])
            row.update(july_points=j["gross_points"], july_minute=j["entry_sm"] - fb.RTH_OPEN)
        if q is not None:
            g = grid(q)
            for name, delay in SPEEDS.items():
                t = one_trade(g, edges.at[day, "high"], edges.at[day, "low"], delay)
                row.update({f"{name}.{k}": v for k, v in (t or {}).items()})
        rows.append(row)
    return pd.DataFrame(rows).set_index("day"), sum(seen) / (len(full) * (FLAT - RANGE_END))


def dollars(points: pd.Series, ticks_a_side: float = 0.0) -> float:
    """Net dollars of one contract per trade, after fees and an extra cost a side."""
    n = points.notna().sum()
    return float(points.sum() * POINT - n * 2 * (FEE + ticks_a_side * TICK * POINT))


def cost(d: pd.DataFrame, speed: str) -> dict:
    e, x = d[f"{speed}.entry_ticks"].dropna(), d[f"{speed}.exit_ticks"].dropna()
    c = (e + x) / 2
    half = 1.96 * c.std(ddof=1) / np.sqrt(len(c))
    by_exit = x.groupby(d.loc[x.index, f"{speed}.exit_reason"]).agg(["count", "mean", "max"])
    return {
        "trades": len(c),
        "a_side": c.mean(),
        "low": c.mean() - half,
        "high": c.mean() + half,
        "entry": e.mean(),
        "entry_worst": e.max(),
        "exit": x.mean(),
        "by_exit": by_exit,
        "net_usd": dollars(d[f"{speed}.gross_points"]),
    }


def verdict(ticks: float) -> str:
    return "HOLDS" if ticks <= HOLDS else "DEAD" if ticks >= DEAD else "THIN"


def main() -> int:
    bars = pd.read_parquet(fb.BARS_DIR / "MNQ_1min.parquet")
    quotes = pd.read_parquet(QUOTES)
    d, covered = run(bars, quotes)
    print(f"{len(d)} days, {d.index.min()} to {d.index.max()}; {covered:.2%} of seconds covered")
    july = d["july_points"]
    print(f"July's rule on minute bars, 1 tick a side: ${dollars(july, 1):+,.0f}")
    results = {name: cost(d, name) for name in SPEEDS}
    for name, r in results.items():
        print(
            f"\n{name}: {r['trades']} trades, {r['a_side']:.2f} ticks a side "
            f"(95% {r['low']:.2f} to {r['high']:.2f}); entry {r['entry']:.2f}, worst "
            f"{r['entry_worst']:.0f}; exit {r['exit']:.2f}; net ${r['net_usd']:+,.0f}"
        )
        print(r["by_exit"].round(2).to_string())
        same = (d["july_side"] == d[f"{name}.side"]) & (
            d["july_reason"] == d[f"{name}.exit_reason"]
        )
        both = july.notna() & d[f"{name}.gross_points"].notna()
        gap = dollars(d.loc[both & ~same, f"{name}.gross_points"]) - dollars(july[both & ~same])
        print(
            f"another side or exit on {int((both & ~same).sum())} days, worth ${gap:+,.0f}; "
            f"no trade on {int((july.notna() & ~both).sum())} days that July's rule traded"
        )
    r = results["one_second_late"]
    if r["trades"] < 120 or covered < 0.99:
        print("\nVERDICT: not enough data")
    else:
        print(f"\nVERDICT: {verdict(r['a_side'])} at {r['a_side']:.2f} ticks a side")
    OUT.mkdir(parents=True, exist_ok=True)
    cols = [c for c in d if not c.startswith("july_") and "points" not in c]
    d[cols].round(2).to_csv(OUT / "trades.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
