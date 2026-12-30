#!/usr/bin/env python3
"""The MNQ breakout the way the repo's own bot trades it, on every trade. Rules before any result.

futures_orb_real_fills.py tested a program that checks the price once a second, and it failed. The
bot, scripts/run_orb_live_paper.py, does something else: it leaves stop orders at the broker. This
follows those orders through Databento's record of every trade.

Registered 2026-12-30:

  days     every session from 2025-12-30 to 2026-07-24 with a bar in the 15:45 minute. Later days
           are the project's final test and are not read.
  orders   live from 09:45:06, once the bot has read the range of 09:30-09:44: a buy stop at its
           high and a sell stop at its low, each with a stop-loss 0.4% and a target 0.6% away,
           rounded to ticks as the bot rounds them. If the price reached an edge between 09:45:00
           and then, the bot skips the day.
  stops    the first trade at or past the price sets the order off. It is then a market order that
           arrives after a delay and pays what the next buyer pays (or gets what the next seller
           gets). IBKR keeps stop orders on US futures on its own server, so there is a delay.
  target   a limit order: filled at its price once a trade goes past it.
  exit     whatever is open at 15:45:00 is closed with a market order, after the same delay.
  delay    0, 0.1 and 0.5 seconds. One contract, $0.62 a side.

Cost and verdict as in futures_orb_real_fills.py: how much worse the entry and the exit filled than
their planned prices, in ticks, halved. On the 0.1-second case, 4 ticks a side or less holds, 8 or
more is dead, and between them is thin. No verdict with fewer than 80 trades.

Also reported, and deciding nothing: the dollars on these days, and the same with the orders live at
09:45:00 and no day skipped.

Order the trades of MNQ.FUT (DBN, split by month) and build the minute bars first:

    python scripts/research/futures_from_databento.py bars ~/Downloads/glbx-mdp3-*.ohlcv-1m.dbn.zst
    python scripts/research/futures_orb_stop_orders.py ~/Downloads/glbx-mdp3-*.trades.dbn.zst
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import futures_orb_real_fills as R  # noqa: E402

BARS_DIR = R.fb.BARS_DIR
OUT = REPO / "reports" / "futures_orb_stop_orders"
FIRST, LAST = "2025-12-30", R.LAST
TICK = R.TICK
START_S = 9 * 3600 + 45 * 60  # times below are seconds after 09:45:00, New York
BOT_LIVE, FLAT, END = 6.0, 21_600.0, 21_660.0
DELAYS = (0.0, 0.1, 0.5)
DECIDES, MIN_TRADES = 0.1, 80


def to_tick(price: float) -> float:
    """The bot's rounding: the nearest tick, half up."""
    return float(np.floor(price / TICK + 0.5) * TICK)


def one_trade(t, px, who, high: float, low: float, delay: float, live: float) -> Optional[dict]:
    """The day's trade from its tape: arrays of the seconds after 09:45, the price, and who started
    each trade (1 a buyer, -1 a seller, 0 unknown).

    None if no edge is reached by 15:45, {"skipped": True} if one is reached before the orders."""
    hit = ((px >= high) | (px <= low)) & (t < FLAT)
    if not hit.any():
        return None
    i = int(np.argmax(hit))
    if t[i] < live:
        return {"skipped": True}
    side = 1 if px[i] >= high else -1
    edge = high if side > 0 else low
    stop = to_tick(edge * (1 - side * R.STOP_PCT))
    target = to_tick(edge * (1 + side * R.STOP_PCT * R.TARGET_R))

    def market(trigger: int, at: float, way: int) -> int:
        """The first trade after the trigger, once our order is there, by someone going our way."""
        k = max(trigger + 1, int(np.searchsorted(t, at)))
        same = np.flatnonzero(who[k:] == way)
        if not len(same):
            raise ValueError("the tape ends before the order fills")
        return k + int(same[0])

    e = market(i, t[i] + delay, side)
    s = slice(e + 1, int(np.searchsorted(t, FLAT)))
    stopped = side * (px[s] - stop) <= 0
    passed = side * (px[s] - target) > 0
    if (stopped | passed).any():
        j = e + 1 + int(np.argmax(stopped | passed))
        if stopped[j - e - 1]:
            x = market(j, t[j] + delay, -side)
            reason, planned, exit_px = "stop", stop, px[x]
        else:
            reason, planned, exit_px = "target", target, target
    else:
        j = max(s.stop - 1, e)
        x = market(j, FLAT + delay, -side)
        reason, planned, exit_px = "eod", px[j], px[x]
    return {
        "side": "long" if side > 0 else "short",
        "entry_sec": float(t[i]),
        "exit_sec": float(t[j]),
        "exit_reason": reason,
        "entry_ticks": side * (px[e] - edge) / TICK,
        "exit_ticks": side * (planned - exit_px) / TICK,
        "gross_points": side * (exit_px - px[e]),
    }


def tapes(chunks, contract: dict) -> Iterator[tuple]:
    """(day, t, price, who) for each day in `contract` (day -> instrument id), 09:45 to 15:46."""
    days = sorted(contract)
    start = pd.DatetimeIndex(days).tz_localize("America/New_York") + pd.Timedelta(seconds=START_S)
    start = start.as_unit("ns").asi8
    ids = np.array([contract[d] for d in days])
    held, parts = None, []
    for rec in chunks:
        ts = rec["ts_event"].astype("int64")
        n = np.searchsorted(start, ts, side="right") - 1
        ok = n >= 0
        ok &= ts < start[n] + int(END * 1e9)
        ok &= rec["instrument_id"] == ids[n]
        rec, ts, n = rec[ok], ts[ok], n[ok]
        for k in np.unique(n):
            if held is not None and k != held:
                yield (days[held], *(np.concatenate(p) for p in zip(*parts)))
                parts = []
            held, m = k, n == k
            who = (rec["side"][m] == b"B").astype(int) - (rec["side"][m] == b"A").astype(int)
            parts.append(((ts[m] - start[k]) / 1e9, rec["price"][m] / 1e9, who))
    if parts:
        yield (days[held], *(np.concatenate(p) for p in zip(*parts)))


def edges() -> pd.DataFrame:
    """high, low and symbol for every full day of the test."""
    b = pd.read_parquet(
        BARS_DIR / "MNQ_1min.parquet", columns=["session_day", "sess_min", "high", "low"]
    )
    b = b[(b["session_day"] >= FIRST) & (b["session_day"] <= LAST)]
    full = b.loc[b["sess_min"] == R.EXIT_MIN, "session_day"]
    first = R.fb.RTH_OPEN
    b = b[b["session_day"].isin(full) & b["sess_min"].between(first, first + R.OR_MINUTES - 1)]
    out = b.groupby("session_day").agg(high=("high", "max"), low=("low", "min"))
    names = pd.read_csv(BARS_DIR / "MNQ_contracts.csv", dtype=str).set_index("session_day")
    return out.join(names["symbol"])


def summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (live, delay), g in d.groupby(["live", "delay"]):
        x = g[g["side"].notna()]
        c = (x["entry_ticks"] + x["exit_ticks"]) / 2
        half = 1.96 * c.std(ddof=1) / np.sqrt(len(c))
        row = {"live": live, "delay": delay, "trades": len(x), "skipped": int(g["skipped"].sum())}
        row.update(a_side=c.mean(), low=c.mean() - half, high=c.mean() + half)
        row.update(entry=x["entry_ticks"].mean(), entry_worst=x["entry_ticks"].max())
        for why in ("stop", "target", "eod"):
            e = x.loc[x["exit_reason"] == why, "exit_ticks"]
            row.update({f"{why}s": len(e), f"{why}_ticks": e.mean()})
        row["net_usd"] = R.dollars(x["gross_points"])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("files", nargs="+", type=Path)
    a = ap.parse_args()

    import databento as db  # not needed to test this code

    level, rows = edges(), []
    for p in sorted(a.files):
        store = db.DBNStore.from_file(p)
        contract = {
            day: int(m["symbol"])
            for day, name in level["symbol"].items()
            for m in store.mappings.get(name, [])
            if str(m["start_date"]) <= day < str(m["end_date"])
        }
        for day, t, px, who in tapes(store.to_ndarray(count=2_000_000), contract):
            high, low = level.loc[day, ["high", "low"]]
            for live in (BOT_LIVE, 0.0):
                for delay in DELAYS:
                    r = one_trade(t, px, who, high, low, delay, live) or {}
                    rows.append({"day": day, "live": live, "delay": delay, "skipped": False, **r})
        print(f"{p.name}: done", flush=True)
    d = pd.DataFrame(rows)
    s = summary(d)
    print(f"\n{d['day'].nunique()} of {len(level)} days, {d['day'].min()} to {d['day'].max()}")
    print(s.round(2).to_string(index=False))
    r = s[(s["live"] == BOT_LIVE) & (s["delay"] == DECIDES)].iloc[0]
    if r["trades"] < MIN_TRADES or d["day"].nunique() < len(level):
        print("\nVERDICT: not enough data")
    else:
        print(f"\nVERDICT: {R.verdict(r['a_side'])} at {r['a_side']:.2f} ticks a side")
    OUT.mkdir(parents=True, exist_ok=True)
    s.round(2).to_csv(OUT / "summary.csv", index=False)
    d.drop(columns="gross_points").round(2).to_csv(OUT / "trades.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
