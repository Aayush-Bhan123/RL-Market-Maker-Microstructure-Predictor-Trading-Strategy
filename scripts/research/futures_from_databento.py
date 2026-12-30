#!/usr/bin/env python3
"""Databento downloads -> the price files the futures tests read.

Order from databento.com: dataset GLBX.MDP3, symbol MNQ.FUT, encoding DBN. Then:

    pip install databento
    python scripts/research/futures_from_databento.py bars ~/Downloads/glbx-mdp3-*.ohlcv-1m.dbn.zst
    python scripts/research/futures_from_databento.py quotes ~/Downloads/glbx-mdp3-*.bbo-1s.dbn.zst

  bars     MNQ_1min.parquet, one-minute prices, and MNQ_contracts.csv, the contract held each day:
           the one that traded most the day before, never going back to an earlier one. --root NQ
           does the same for another quarterly index future.
  quotes   MNQ_quotes_1s.parquet: the bid, the ask and the last trade at the end of every second
           from 09:30 to 16:00, for that day's contract. Run "bars" first.

Both stop at the last day of the gate split. The days after it are the project's final test, which
only the owner opens (src/research/drl_mnq/ledger.py). The files are git-ignored: the prices are
licensed and must not be published.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.research.drl_mnq.ledger import SPLITS  # noqa: E402

BARS_DIR = REPO / "data" / "futures_bars"
LAST_DAY = SPLITS["gate"][1]
FIRST_DAY = {"MNQ": "2019-05-06"}  # its first day of trading
MONTH = {"H": 3, "M": 6, "U": 9, "Z": 12}
RTH_START = 9 * 3600 + 30 * 60  # seconds after midnight, New York
RTH_SECONDS = 23_400
UNDEFINED = np.iinfo(np.int64).max


def expiry(symbol: str, day: pd.Timestamp) -> int:
    """MNQH7 -> 202703. The last digit repeats every ten years: take the first not yet past."""
    m = re.fullmatch(r"[A-Z]+([HMUZ])(\d)", symbol)
    month, digit = MONTH[m.group(1)], int(m.group(2))
    year = day.year - 1
    while year % 10 != digit or (year, month) < (day.year, day.month):
        year += 1
    return year * 100 + month


def held_contracts(volume: pd.DataFrame) -> pd.DataFrame:
    """session_day, symbol, volume -> the contract held each day, chosen from the day before."""
    v = volume.assign(key=[expiry(s, d) for s, d in zip(volume.symbol, volume.session_day)])
    held, prev, rows = None, None, []
    for day, g in v.groupby("session_day"):
        live = g.set_index("key")
        if held is None:
            held = live.volume.idxmax()
        else:
            held = max(held, prev.volume.idxmax())
        if held not in live.index:  # it expired
            later = live.loc[live.index >= held]
            held = (later if len(later) else live).volume.idxmax()
        rows.append((day, live.loc[held, "symbol"]))
        prev = live
    return pd.DataFrame(rows, columns=["session_day", "symbol"])


def outrights(raw: pd.DataFrame, root: str) -> pd.DataFrame:
    """The rows of single contracts of this future: no spreads, no other futures."""
    return raw[raw.symbol.str.fullmatch(root + r"[HMUZ]\d", na=False)]


def build_bars(raw: pd.DataFrame, root: str = "MNQ") -> tuple:
    """Bars indexed by UTC time, every contract -> (bars in the repo's layout, contract per day)."""
    d = outrights(raw, root)
    d = d.assign(bar_et=d.index.tz_convert("America/New_York").tz_localize(None))
    d["session_day"] = (d.bar_et + pd.Timedelta(hours=6)).dt.normalize()  # opens at 18:00
    d = d[(d.session_day >= FIRST_DAY.get(root, "2000")) & (d.session_day <= LAST_DAY)]
    d = d.reset_index(drop=True)
    held = held_contracts(d.groupby(["session_day", "symbol"]).volume.sum().reset_index())
    d = d.merge(held, on=["session_day", "symbol"]).sort_values("bar_et")
    since_open = d.bar_et - (d.session_day - pd.Timedelta(hours=6))
    d["sess_min"] = since_open.dt.total_seconds().astype("int64") // 60
    d["volume"], d["n_trades"] = d.volume.astype(float), 0
    for t in (d, held):
        t["session_day"] = t.session_day.dt.strftime("%Y-%m-%d")
    cols = ["session_day", "bar_et", "open", "high", "low", "close", "volume", "n_trades"]
    return d[[*cols, "sess_min"]].reset_index(drop=True), held


def tidy_quotes(rec: np.ndarray, contract: dict) -> pd.DataFrame:
    """Records for any contract and hour -> regular hours of the contract held that day.

    `sec` counts from 09:30:00 and marks the end of the second: sec 1 is what was showing at
    09:30:01. `traded` says whether a trade happened within that second."""
    rec = rec[np.isin(rec["instrument_id"], list(set(contract.values())))]
    t = pd.DatetimeIndex(rec["ts_recv"].astype("datetime64[ns]"), tz="UTC")
    et = t.tz_convert("America/New_York").tz_localize(None)
    day = et.normalize()
    sec = ((et - day).total_seconds() - RTH_START).astype("int64")
    day = day.strftime("%Y-%m-%d")
    keep = (sec >= 1) & (sec <= RTH_SECONDS) & (day <= LAST_DAY)
    keep &= pd.Series(day).map(contract).to_numpy() == rec["instrument_id"]
    rec, out = rec[keep], pd.DataFrame({"session_day": day[keep], "sec": sec[keep]})
    for name, col in (("bid", "bid_px_00"), ("ask", "ask_px_00"), ("last", "price")):
        px = rec[col]
        out[name] = np.where(px == UNDEFINED, np.nan, px / 1e9)
    out["bid_size"], out["ask_size"] = rec["bid_sz_00"], rec["ask_sz_00"]
    out["traded"] = rec["ts_event"].astype("int64") > rec["ts_recv"].astype("int64") - 10**9
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=["bars", "quotes"])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--root", default="MNQ", help="which future: MNQ (default), NQ, ES, YM, RTY")
    a = ap.parse_args()

    import databento as db  # only this script needs it

    BARS_DIR.mkdir(parents=True, exist_ok=True)
    contracts = BARS_DIR / f"{a.root}_contracts.csv"
    if a.what == "bars":
        parts = [
            outrights(chunk, a.root)
            for p in a.files
            for chunk in db.DBNStore.from_file(p).to_df(count=2_000_000)
        ]
        out, held = build_bars(pd.concat(parts), a.root)
        held.to_csv(contracts, index=False)
        path = BARS_DIR / f"{a.root}_1min.parquet"
    else:
        held = pd.read_csv(contracts, dtype=str).set_index("session_day")["symbol"]
        parts = []
        for p in sorted(a.files):
            store = db.DBNStore.from_file(p)
            contract = {
                day: int(m["symbol"])
                for day, name in held.items()
                for m in store.mappings.get(name, [])
                if str(m["start_date"]) <= day < str(m["end_date"])
            }
            for rec in store.to_ndarray(count=2_000_000):
                parts.append(tidy_quotes(rec, contract))
        out = pd.concat(parts, ignore_index=True).sort_values(["session_day", "sec"])
        path = BARS_DIR / f"{a.root}_quotes_1s.parquet"
    out.to_parquet(path, index=False)
    days = out.session_day
    print(f"{path.name}: {len(out):,} rows, {days.nunique()} days, {days.min()} to {days.max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
