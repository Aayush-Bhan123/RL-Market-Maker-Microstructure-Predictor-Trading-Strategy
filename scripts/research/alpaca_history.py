#!/usr/bin/env python3
"""Ten years of free prices, from Alpaca, for every stock and ETF the bot looks at.

Daily bars and 5-minute bars of the regular session since January 2016, with splits and dividends
taken out. One file per symbol goes to data/alpaca_history/, which is git-ignored. It only reads
prices, with the paper keys in .env. Alpaca allows 200 requests a minute and the bot needs some of
them, so run it after the close. All of it takes about an hour and half a gigabyte. A symbol that
already has its file is skipped, so a stopped run goes on where it was.

    python scripts/research/alpaca_history.py
    python scripts/research/alpaca_history.py --symbols SPY,QQQ --timeframes 1Day

The list is today's. Companies that failed or were bought since 2016 are not on it, so a test on
these files looks better than the past really was.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, List

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.live.alpaca_client import AlpacaHTTPError, load_env, paper_client  # noqa: E402

OUT = REPO / "data" / "alpaca_history"
START = "2016-01-01"
TIMEFRAMES = ("1Day", "5Min")
PAUSE = 0.5  # seconds between requests: at most 120 a minute
MIN_FREE_GB = 2.0
COLUMNS = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}


def bot_symbols() -> List[str]:
    from scripts.live import factor_model, gap_fade, scan_universe, sector_rotation, vol_meanrev

    names = {s for pair in scan_universe.UNIVERSE for s in pair}
    names |= {*factor_model.FACTOR_UNIVERSE, *gap_fade.DEFAULT_WATCHLIST, *sector_rotation.SECTORS}
    return sorted(names | {vol_meanrev.SYMBOL, "SPY", "QQQ"})


def tidy(records: list, timeframe: str) -> pd.DataFrame:
    """Alpaca's bars -> New York time and prices; 5-minute bars from 09:30 to 16:00 only."""
    d = pd.DataFrame(records).rename(columns=COLUMNS)
    et = pd.to_datetime(d["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    if timeframe == "1Day":
        d.insert(0, "time", et.dt.strftime("%Y-%m-%d"))
    else:
        d.insert(0, "time", et.dt.strftime("%Y-%m-%d %H:%M"))
        d = d[d["time"].str[11:].between("09:30", "15:59")]
    return d[["time", *COLUMNS.values()]]


def pages(client, symbol: str, timeframe: str, end: str) -> Iterator[pd.DataFrame]:
    params = {"timeframe": timeframe, "start": START, "end": end, "limit": 10000}
    params.update(feed="sip", adjustment="all")
    url = f"{client.config.data_base_url}/v2/stocks/{symbol}/bars"
    while True:
        got = client._request("GET", url, params=params)
        time.sleep(PAUSE)
        if got.get("bars"):
            yield tidy(got["bars"], timeframe)
        if not got.get("next_page_token"):
            return
        params["page_token"] = got["next_page_token"]


def save(client, symbol: str, timeframe: str, end: str) -> str:
    """Downloads one file. Returns what happened, for the log."""
    path = OUT / timeframe / f"{symbol}.csv.gz"
    if path.exists():
        return "already there"
    parts = list(pages(client, symbol, timeframe, end))
    d = pd.concat(parts) if parts else pd.DataFrame()
    if d.empty:
        return "NO PRICES"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{symbol}.tmp")
    d.to_csv(tmp, index=False, compression="gzip")
    tmp.rename(path)
    return f"{len(d):,} bars, {d['time'].iloc[0][:10]} to {d['time'].iloc[-1][:10]}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--symbols", help="comma-separated (default: everything the bot looks at)")
    ap.add_argument("--timeframes", default=",".join(TIMEFRAMES))
    a = ap.parse_args()
    symbols = a.symbols.upper().split(",") if a.symbols else bot_symbols()
    load_env()
    client = paper_client("the price download")
    # Without a subscription, prices from all exchanges are free once they are 15 minutes old.
    end = (datetime.now(timezone.utc) - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
    missing = []
    for timeframe in a.timeframes.split(","):
        for i, symbol in enumerate(symbols, 1):
            free = shutil.disk_usage(REPO).free / 1e9
            if free < MIN_FREE_GB:
                print(f"Stopped: only {free:.1f} GB of disk left, and the bot needs some.")
                return 1
            try:
                note = save(client, symbol, timeframe, end)
            except (AlpacaHTTPError, OSError) as exc:
                note = f"FAILED: {exc}"
            print(f"{timeframe} {i}/{len(symbols)} {symbol}: {note}", flush=True)
            if note.startswith(("NO PRICES", "FAILED")):
                missing.append(f"{symbol} {timeframe}")
    print(f"Done. Without prices: {', '.join(missing) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
