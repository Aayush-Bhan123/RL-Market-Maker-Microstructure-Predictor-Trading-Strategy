#!/usr/bin/env python3
"""Ten years of free prices, from Alpaca, for every stock and ETF the bot looks at.

Daily bars and 5-minute bars of the regular session since January 2016, with splits and dividends
taken out. One file per symbol goes to data/alpaca_history/, which is git-ignored. It only reads
prices, with the paper keys in .env. It needs about 25,000 requests, some 180 a symbol, because an
answer covers 10,000 minutes. Alpaca allows 200 a minute and this uses most of them, so run it after
the close. All of it takes about an hour and a half and 0.4 gigabytes. A symbol that already has its
file is skipped, so a stopped run goes on where it was.

    python scripts/research/alpaca_history.py
    python scripts/research/alpaca_history.py --symbols SPY,QQQ --timeframes 1Day
    python scripts/research/alpaca_history.py --symbols QQQ --timeframes 1Min --feed iex

`--feed iex` gets the trades of one exchange, which is what the free plan shows as it happens. They
start in July 2020 and go to a folder of their own.

The list is today's. Companies that failed or were bought since 2016 are not on it, so a test on
these files looks better than the past really was.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
PAUSE = 0.35  # seconds between requests: at most 171 a minute
WORKERS = 4  # one alone would reach half of that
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
    et = pd.to_datetime(d["t"], utc=True, format="ISO8601").dt.tz_convert("America/New_York")
    if timeframe != "1Day":
        open_now = (et.dt.hour * 60 + et.dt.minute).between(9 * 60 + 30, 16 * 60 - 1)
        d, et = d[open_now], et[open_now]
    d.insert(0, "time", et.dt.strftime("%Y-%m-%d" if timeframe == "1Day" else "%Y-%m-%d %H:%M"))
    return d[["time", *COLUMNS.values()]]


class Queue:
    """Lets one request go every PAUSE seconds, whichever thread asks."""

    def __init__(self):
        self.lock, self.next = threading.Lock(), 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            self.next = max(now, self.next) + PAUSE
            delay = self.next - PAUSE - now
        time.sleep(max(0.0, delay))


def ask(client, queue: Queue, url: str, params: dict, tries: int = 6) -> dict:
    """One page. Waits and asks again when there were too many requests, the bot's own included."""
    while True:
        queue.wait()
        try:
            return client._request("GET", url, params=params)
        except AlpacaHTTPError as exc:
            tries -= 1
            if exc.status != 429 or not tries:
                raise
        time.sleep(30)


def folder(timeframe: str, feed: str = "sip") -> Path:
    return OUT / (timeframe if feed == "sip" else f"{timeframe}_{feed}")


def pages(client, queue, symbol, timeframe: str, end: str, feed="sip") -> Iterator[pd.DataFrame]:
    params = {"timeframe": timeframe, "start": START, "end": end, "limit": 10000}
    params.update(feed=feed, adjustment="all")
    url = f"{client.config.data_base_url}/v2/stocks/{symbol}/bars"
    while True:
        got = ask(client, queue, url, params)
        if got.get("bars"):
            yield tidy(got["bars"], timeframe)
        if not got.get("next_page_token"):
            return
        params["page_token"] = got["next_page_token"]


def save(client, queue, symbol: str, timeframe: str, end: str, feed: str = "sip") -> str:
    """Downloads one file. Returns what happened, for the log."""
    path = folder(timeframe, feed) / f"{symbol}.csv.gz"
    if path.exists():
        return "already there"
    free = shutil.disk_usage(REPO).free / 1e9
    if free < MIN_FREE_GB:
        return f"FAILED: only {free:.1f} GB of disk left, and the bot needs some"
    try:
        parts = list(pages(client, queue, symbol, timeframe, end, feed))
    except (AlpacaHTTPError, OSError) as exc:
        return f"FAILED: {exc}"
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
    ap.add_argument("--feed", choices=["sip", "iex"], default="sip", help="sip: all exchanges")
    a = ap.parse_args()
    symbols = a.symbols.upper().split(",") if a.symbols else bot_symbols()
    load_env()
    client = paper_client("the price download")
    # Without a subscription, prices from all exchanges are free once they are 15 minutes old.
    end = (datetime.now(timezone.utc) - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
    queue, missing, failed = Queue(), [], False
    jobs = [(s, timeframe) for timeframe in a.timeframes.split(",") for s in symbols]
    with ThreadPoolExecutor(WORKERS) as pool:
        notes = pool.map(lambda job: save(client, queue, *job, end, a.feed), jobs)
        for i, ((symbol, timeframe), note) in enumerate(zip(jobs, notes), 1):
            print(f"{i}/{len(jobs)} {symbol} {timeframe}: {note}", flush=True)
            failed |= note.startswith("FAILED")
            if note.startswith(("NO PRICES", "FAILED")):
                missing.append(f"{symbol} {timeframe}")
    print(f"Done. Without prices: {', '.join(missing) or 'none'}")
    if failed:
        print("Run it again for the ones that failed.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
