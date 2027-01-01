#!/usr/bin/env python3
"""Databento downloads -> one price a day for every contract of 41 futures.

Order from databento.com: dataset GLBX.MDP3, the futures below as CL.FUT and so on, encoding DBN. Then:

    pip install databento
    python scripts/research/futures_daily.py prices ~/Downloads/glbx-mdp3-*.ohlcv-1m.dbn.zst
    python scripts/research/futures_daily.py gaps ~/Downloads/GLBX-*.zip ~/Downloads/*.bbo-1s.dbn.zst

  prices   futures_daily.csv.gz, from one-minute prices. For every contract and day: the last trade,
           how many minutes old it was, and how many contracts had traded.
  gaps     reports/trend_futures/gaps.csv, from the quotes at the end of every minute or second (BBO-1m,
           BBO-1s): the usual distance between bid and ask at 14:00, for the contract that traded
           most. Run "prices" first.

A day runs from 14:00 to 14:00 in New York, the last hour when all of these markets are open. With
--end 16 it ends when the stock market closes, and the file is futures_daily_16.csv.gz. What trades on
a holiday counts for the next trading day. Databento has gaps in 2014 and 2020, mostly of a day: those
prices are missing, and the move shows up on the next day that has one.

Both stop at the last day of the gate split: the days after it are the project's final test. The
prices are git-ignored: they are licensed and must not be published.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from pandas.tseries import holiday as H

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.research.drl_mnq.ledger import SPLITS  # noqa: E402

FOLDER = REPO / "data" / "futures_bars"
PRICES = FOLDER / "futures_daily.csv.gz"
PRICES_16 = FOLDER / "futures_daily_16.csv.gz"
GAPS = REPO / "reports" / "trend_futures" / "gaps.csv"
LAST_DAY = SPLITS["gate"][1]

GROUPS = {
    "stocks": "ES NQ YM RTY EMD NKD",
    "bonds": "ZT ZF ZN TN ZB UB",
    "currencies": "6A 6B 6C 6E 6J 6M 6N 6S",
    "energy": "CL BZ HO RB NG",
    "metals": "GC SI HG PL PA",
    "crops": "ZC ZS ZW KE ZM ZL",
    "animals": "LE HE GF",
    "crypto": "BTC ETH",
}
MARKETS = {m: group for group, names in GROUPS.items() for m in names.split()}
# Databento gives an instrument's number to another one later, so earlier prices are not theirs.
FIRST_DAY = {"RTY": "2017-07-10", "TN": "2016-01-11", "BTC": "2017-12-18", "ETH": "2021-02-08"}
# The quotes of these four come from their small versions, which cost at least as much to trade.
SMALL = {"MES": "ES", "MNQ": "NQ", "MYM": "YM", "M2K": "RTY"}

MONTHS = {letter: n for n, letter in enumerate("FGHJKMNQUVXZ", 1)}
DAY_END = 14  # o'clock, New York
VOLUME_DAYS = 3
DAYS_LEFT = 5
KEY = ["market", "contract", "day"]


class Holidays(H.AbstractHolidayCalendar):
    """Days when the futures on stocks, bonds and crops close early or stay shut."""

    rules = [
        H.Holiday("New Year", month=1, day=1, observance=H.sunday_to_monday),
        H.USMartinLutherKingJr,
        H.USPresidentsDay,
        H.GoodFriday,
        H.USMemorialDay,
        H.Holiday(
            "Juneteenth", month=6, day=19, start_date="2022-01-01", observance=H.nearest_workday
        ),
        H.Holiday("Independence Day", month=7, day=4, observance=H.nearest_workday),
        H.USLaborDay,
        H.USThanksgivingDay,
        H.Holiday("Christmas", month=12, day=25, observance=H.nearest_workday),
    ]


def day_number(day) -> int:
    return int(np.datetime64(pd.Timestamp(day), "D").astype(np.int64))


def contracts(mappings: Dict[str, list], roots: Iterable[str] = MARKETS) -> pd.DataFrame:
    """Which contract a number stood for, and when. No spreads, no other futures. From 2010 on, CLF6
    is January 2016: its year is the first one that ends in 6 and is not yet past."""
    name = re.compile(f"({'|'.join(roots)})([{''.join(MONTHS)}])" + r"(\d{1,2})")
    rows = []
    for symbol, spans in mappings.items():
        m = name.fullmatch(symbol)
        for span in spans if m else []:
            start, month, digits = pd.Timestamp(span["start_date"]), MONTHS[m.group(2)], m.group(3)
            year = start.year + (month < start.month)
            year += (int(digits) - year) % 10 ** len(digits)
            end = day_number(span["end_date"])
            number, contract = int(span["symbol"]), year * 100 + month
            rows.append((number, day_number(start), end, m.group(1), contract))
    out = pd.DataFrame(rows, columns=["number", "start", "end", "market", "contract"])
    return out.sort_values(["number", "start"], ignore_index=True)


class Clock:
    """Nanoseconds since 1970 -> the day, and the minutes left until it ends in New York."""

    def __init__(self, end: int = DAY_END) -> None:
        self.end = end * 60
        hours = pd.date_range("2010-01-01", "2027-01-01", freq="h", tz="UTC")
        new_york = hours.tz_convert("America/New_York").tz_localize(None)
        shift = (new_york - hours.tz_localize(None)) // pd.Timedelta(minutes=1)
        self.shift = shift.to_numpy().astype(np.int64)
        self.first = int(hours[0].value // 3_600_000_000_000)

    def __call__(self, ns: np.ndarray):
        minute = ns.astype(np.int64) // 60_000_000_000
        local = minute + self.shift[minute // 60 - self.first]
        day = (local + 1440 - self.end) // 1440
        return day, day * 1440 + self.end - local


def find_contract(numbers: np.ndarray, utc_day: np.ndarray, c: pd.DataFrame) -> np.ndarray:
    """The row of `c` each record belongs to, or -1."""
    begins = c.number.to_numpy() * 100_000 + c.start.to_numpy()
    row = np.searchsorted(begins, numbers * 100_000 + utc_day, side="right") - 1
    found = (row >= 0) & (c.number.to_numpy()[row] == numbers) & (utc_day < c.end.to_numpy()[row])
    return np.where(found, row, -1)


def reduce_bars(bars: np.ndarray, c: pd.DataFrame, clock: Clock) -> pd.DataFrame:
    """One-minute prices in order of time -> one row for every contract and day in them."""
    bars = bars[np.isin(bars["instrument_id"], c.number.unique())]
    ns = bars["ts_event"].astype(np.int64)
    row = find_contract(bars["instrument_id"].astype(np.int64), ns // 86_400_000_000_000, c)
    bars, ns, row = bars[row >= 0], ns[row >= 0], row[row >= 0]
    day, left = clock(ns)
    key = row * 100_000 + day
    _, last, group = np.unique(key[::-1], return_index=True, return_inverse=True)
    last = len(key) - 1 - last
    out = c[["market", "contract"]].iloc[row[last]].reset_index(drop=True)
    out["day"], out["price"] = day[last], bars["close"][last] / 1e9
    out["age"] = left[last] - 1  # a bar starts one minute before its last trade
    out["volume"] = np.bincount(group, weights=bars["volume"][::-1].astype(float)).astype(np.int64)
    return out


def merge_days(d: pd.DataFrame) -> pd.DataFrame:
    """Parts of the same day together: the newest price, all the volume."""
    d = d.sort_values("age", ascending=False, kind="stable")
    how = {"price": ("price", "last"), "age": ("age", "last"), "volume": ("volume", "sum")}
    return d.groupby(KEY).agg(**how).reset_index()


def tidy(parts: List[pd.DataFrame]) -> pd.DataFrame:
    """All parts -> trading days only, in order, without the sealed days."""
    d = merge_days(pd.concat(parts, ignore_index=True))
    start = pd.Timestamp(int(d.day.min()), unit="D")
    trading = pd.bdate_range(start, LAST_DAY).difference(Holidays().holidays(start, LAST_DAY))
    trading = trading.to_numpy().astype("datetime64[D]").astype(np.int64)
    at = np.searchsorted(trading, d.day)
    d, at = d[at < len(trading)], at[at < len(trading)]
    d = d.assign(age=d.age + 1440 * (trading[at] - d.day), day=trading[at])
    d = merge_days(d)
    first = d.market.map({m: day_number(day) for m, day in FIRST_DAY.items()}).fillna(0)
    d = d[d.day >= first].sort_values(["market", "day", "contract"], ignore_index=True)
    return d.assign(day=day_names(d.day))


def day_names(numbers) -> np.ndarray:
    return np.asarray(numbers, dtype="datetime64[D]").astype(str)


def recent_volume(d: pd.DataFrame, days: pd.Index) -> pd.DataFrame:
    """day x contract of one future -> contracts traded in the last three days, or -1 with fewer than
    five trading days to go. When a contract expires is known years ahead; here it is the last day it
    traded."""
    volume = d.pivot(index="day", columns="contract", values="volume").reindex(days)
    ends = days.get_indexer(volume.apply(pd.Series.last_valid_index))
    ends = np.where(ends < len(days) - DAYS_LEFT, ends, len(days) + DAYS_LEFT)  # not yet known
    left = ends - np.arange(len(days))[:, None]
    recent = volume.fillna(0.0).rolling(VOLUME_DAYS, min_periods=1).sum()
    return recent.where(left >= DAYS_LEFT, -1.0).loc[volume.first_valid_index() :]


def held_contracts(daily: pd.DataFrame) -> pd.DataFrame:
    """day x market -> the contract to hold from that day to the next: the one that traded most in the
    last three days, of those with five trading days or more to go. It never goes back to an earlier
    one."""
    days = pd.Index(sorted(daily.day.unique()))
    best = {m: recent_volume(d, days).idxmax(axis=1).cummax() for m, d in daily.groupby("market")}
    return pd.DataFrame(best).reindex(days)


def one_file(path: Path, end: int = DAY_END) -> pd.DataFrame:
    import databento as db  # only this script needs it

    store = db.DBNStore.from_file(path)
    c, clock = contracts(store.metadata.mappings), Clock(end)
    parts = [reduce_bars(bars, c, clock) for bars in store.to_ndarray(count=4_000_000)]
    return merge_days(pd.concat(parts, ignore_index=True))


def day_gaps(quotes: np.ndarray, c: pd.DataFrame, clock: Clock) -> pd.DataFrame:
    """Quotes -> bid and ask of every contract at 14:00, or up to 15 minutes before."""
    ns = quotes["ts_recv"].astype(np.int64) - 1  # the quote at 14:00:00 closes the day
    day, left = clock(ns)
    row = find_contract(quotes["instrument_id"].astype(np.int64), ns // 86_400_000_000_000, c)
    both = (quotes["bid_px_00"] < 2**62) & (quotes["ask_px_00"] < 2**62)
    keep = (left <= 15) & (row >= 0) & both
    q = c[["market", "contract"]].iloc[row[keep]].reset_index(drop=True)
    q["day"] = day_names(day[keep])
    q["gap"] = (quotes["ask_px_00"][keep] - quotes["bid_px_00"][keep]) / 1e9
    return q.groupby(KEY).gap.last().reset_index()


def quote_stores(paths: Iterable[Path]):
    """The files of quotes, one by one, also those inside a zip."""
    import databento as db

    for path in paths:
        if path.suffix != ".zip":
            yield db.DBNStore.from_file(path)
            continue
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if ".bbo-1" in n):
                yield db.DBNStore.from_bytes(z.read(name))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=["prices", "gaps"])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--end", type=int, choices=[14, 16], default=DAY_END, help="when a day ends")
    a = ap.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if a.what == "prices":
        with ProcessPoolExecutor() as pool:
            d = tidy(list(pool.map(one_file, sorted(a.files), repeat(a.end))))
        d.to_csv(PRICES if a.end == DAY_END else PRICES_16, index=False)
        print(f"{len(d):,} rows, {d.market.nunique()} futures, {d.day.nunique()} days")
        return 0

    held = held_contracts(pd.read_csv(PRICES)).stack().astype(int).reset_index()
    held.columns = ["day", "market", "contract"]
    clock, parts = Clock(), []
    for store in quote_stores(a.files):
        c = contracts(store.metadata.mappings, [*MARKETS, *SMALL])
        parts += [day_gaps(q, c, clock) for q in store.to_ndarray(count=4_000_000)]
    g = pd.concat(parts).groupby(KEY).gap.last().reset_index().replace({"market": SMALL})
    g = g[g.day <= LAST_DAY].merge(held, on=KEY)
    out = g.groupby("market").gap.agg(["median", "count"]).reset_index()
    out.columns = ["market", "gap", "days"]
    out.to_csv(GAPS, index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
