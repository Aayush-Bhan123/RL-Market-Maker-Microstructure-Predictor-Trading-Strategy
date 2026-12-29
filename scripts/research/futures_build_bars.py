#!/usr/bin/env python3
"""Preprocess raw CME tick trades -> compact 1-minute bars (one file per symbol).

The raw Massive.com data is ~31GB of nanosecond trade prints under
``~/Downloads/{SYM}/trades/{CONTRACT}/{YYYY-MM-DD}.parquet``. Key facts learned
from inspecting it (see design notes):

  * Columns: timestamp(int64 ns, UTC), sequence_number, report_sequence, price,
    size, correction, exchange.  NO bid/ask, NO aggressor side -> trades tape only.
  * ``correction != 0`` marks busted/corrected prints; we drop them.
  * Contract folders are NON-overlapping in date -- the provider already rolled
    the front month. So the continuous series is just "all files, one contract
    per session-day". The filename date == the RTH session date; each file holds
    the FULL Globex session: prev-day 18:00 ET open -> RTH-day 17:00 ET close.

We collapse that to 1-minute OHLCV bars in America/New_York, tagged with:
  * session_day : the RTH date (from the filename) -- the label for the whole
                  Globex+RTH session that ends on that RTH date.
  * bar_et      : the minute bucket, tz-aware ET.
  * sess_min    : minutes since the Globex open (18:00 ET of session_day-1).
                  Globex open = 0, RTH open (09:30 ET) = 930, cash close
                  (16:00 ET) = 1320, session end (17:00 ET) = 1380.

Output: data/futures_bars/{SYM}_1min.parquet  (a few MB each).

Usage:
    python scripts/research/futures_build_bars.py                 # all 4 symbols
    python scripts/research/futures_build_bars.py --symbols MES   # one
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from pathlib import Path

import duckdb
import pandas as pd

REPO = Path(__file__).resolve().parents[2]

RAW_BASE = os.path.expanduser("~/Downloads")
OUT_DIR = REPO / "data" / "futures_bars"
SYMBOLS = ["MES", "ES", "MNQ", "NQ"]


def build_symbol(sym: str, con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    globpath = os.path.join(RAW_BASE, sym, "trades", "*", "*.parquet")
    files = glob.glob(globpath)
    if not files:
        raise SystemExit(f"No parquet under {globpath}")
    print(f"[{sym}] {len(files)} daily files -> resampling to 1-min ET bars...")

    # One pass over the whole symbol. session_day comes from the FILENAME
    # (robust against the session straddling ET midnight); the minute bucket
    # comes from the trade timestamp converted UTC->ET.
    q = f"""
    WITH raw AS (
        SELECT
            -- filename tail 'YYYY-MM-DD.parquet' -> session_day
            CAST(regexp_extract(filename, '(\\d{{4}}-\\d{{2}}-\\d{{2}})\\.parquet$', 1) AS DATE) AS session_day,
            time_bucket(INTERVAL '1 minute',
                        timezone('America/New_York', to_timestamp(timestamp / 1e9))) AS bar_et,
            timestamp AS ts,
            price, size
        FROM read_parquet('{globpath}', filename=true)
        WHERE correction = 0 AND size > 0
    )
    SELECT
        session_day,
        bar_et,
        arg_min(price, ts) AS open,
        max(price)         AS high,
        min(price)         AS low,
        arg_max(price, ts) AS close,
        sum(size)          AS volume,
        count(*)           AS n_trades
    FROM raw
    GROUP BY session_day, bar_et
    ORDER BY session_day, bar_et
    """
    t0 = time.time()
    df = con.sql(q).df()
    print(
        f"[{sym}] {len(df):,} bars over {df['session_day'].nunique()} sessions "
        f"in {time.time() - t0:.1f}s"
    )

    # sess_min: minutes since 18:00 ET of the day BEFORE session_day.
    # bar_et is tz-aware ET; anchor is naive-ET 18:00 on session_day-1.
    bar_et = pd.to_datetime(df["bar_et"])
    if bar_et.dt.tz is not None:
        bar_naive = bar_et.dt.tz_localize(None)
    else:
        bar_naive = bar_et
    anchor = (
        pd.to_datetime(df["session_day"]) - pd.Timedelta(days=1)
    ).dt.normalize() + pd.Timedelta(hours=18)
    df["sess_min"] = ((bar_naive - anchor).dt.total_seconds() // 60).astype("int64")
    df["session_day"] = pd.to_datetime(df["session_day"]).dt.strftime("%Y-%m-%d")
    df["bar_et"] = bar_naive  # store naive ET; unambiguous with sess_min
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=SYMBOLS)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    con = duckdb.connect()
    con.sql("SET threads TO 8")
    for sym in args.symbols:
        df = build_symbol(sym, con)
        out = os.path.join(OUT_DIR, f"{sym}_1min.parquet")
        df.to_parquet(out, index=False)
        print(f"[{sym}] wrote {out}  ({os.path.getsize(out) / 1e6:.1f} MB)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
