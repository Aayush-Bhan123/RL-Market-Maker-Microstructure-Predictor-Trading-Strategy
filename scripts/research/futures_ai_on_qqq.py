#!/usr/bin/env python3
"""Can the futures AI trade QQQ on the paper account?

The AI is attempt A0016 of drl_mnq_loop.py. It trades Micro Nasdaq futures, which the Alpaca paper
account does not have. QQQ is a fund that follows the same index, and the account can buy it and sell
it short. This checks that the AI makes the same choices on QQQ, and money after QQQ's costs.

Registered 2026-12-31, before any result on QQQ:

  recipe   A0016's settings, refit every 20 days on the 250 before them, on QQQ's minute prices of
           all exchanges, from April 3, 2017 to July 24, 2026. The prices are multiplied by 41, which
           is about the index, so that the costs in the settings are the same share of the price as
           on the futures. Eight runs of five seeds. What counts is their average result each day.
  costs    One cent a share every time it buys or sells: the usual gap between QQQ's buying and
           selling price, and about twice what a small order pays.
  marks    It goes on the paper account only if all four hold:
           1 same choices   A run on QQQ and a run on the futures hold the same position in at least
                            75% of the minutes, on average. Two runs on the futures do in 86%, and
                            in 81 to 84% when they are refit on different days, as here.
           2 known years    The average run makes money both from July 2020 to 2024 and from 2025 to
                            July 2026, the years it was chosen and checked on.
           3 new years      It also makes money from April 2017 to June 2020. This AI has never been
                            tested on those years.
           4 live prices    As prices happen, the bot sees the trades of one exchange only (IEX).
                            Given those, the same policies hold the same position in at least 90% of
                            the minutes, and the average run still makes money, on all the days that
                            have them (from July 2020). A minute without a trade there repeats the
                            last price, and before the day's first trade there is no position, as it
                            will be for the bot.
  after    No tuning. Prices after July 24, 2026 stay sealed.

Amended twice the same night, still before any result:
  - At first, only the days with nearly every minute counted for mark 4. On the one exchange that is
    one day in four, and the bot has to trade on all.
  - The AI turned out to keep the character of the days it first learned on (futures_ai_starts.py).
    The futures runs that mark 1 was going to use began in June 2020, and these begin in April 2017.
    So mark 1 uses eight runs on the futures (NQ) that begin on the same day as these.
Whether the AI makes money whatever day it began is for futures_ai_starts.py to say. The paper
account needs both.

Also reported, and deciding nothing: the t of the daily result, trading a minute late, six whole
shares that follow the average of the eight runs, and holding QQQ.

    python scripts/research/alpaca_history.py --symbols QQQ --timeframes 1Min
    python scripts/research/alpaca_history.py --symbols QQQ --timeframes 1Min --feed iex
    python scripts/research/futures_ai_on_qqq.py futures  # mark 1's runs; needs Databento's prices
    python scripts/research/futures_ai_on_qqq.py run      # hours on the small server; can be resumed
    python scripts/research/futures_ai_on_qqq.py score
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import alpaca_history as A  # noqa: E402
from src.research.drl_mnq import data as D  # noqa: E402
from src.research.drl_mnq import evaluate as E  # noqa: E402
from src.research.drl_mnq.ledger import Ledger  # noqa: E402

SYMBOL, INDEX = "QQQ", 41.0
START, END = "2017-04-03", "2026-07-24"
CENT = 0.01  # dollars a share, each time it buys or sells
RUNS, SEEDS, SHARES = 8, 5, 6
PERIODS = {
    "new: Apr 2017 to Jun 2020": (START, "2020-06-30"),
    "known: Jul 2020 to 2024": ("2020-07-01", "2024-12-31"),
    "known: 2025 to Jul 2026": ("2025-01-01", END),
    "all": (START, END),
}
SAME_FUTURES, SAME_LIVE = 0.75, 0.90
CACHE = A.OUT / "results" / "futures_ai_qqq"  # git-ignored: made from Alpaca's prices
OUT = REPO / "reports" / "futures_ai_qqq"
KEPT = ("days", "price", "open_px", "ret_bps", "sigma", "X")  # what the training reads


def read_bars(feed: str) -> pd.DataFrame:
    """The downloaded minutes, up to END, in index points and in the columns the AI's code reads."""
    d = pd.read_csv(A.folder("1Min", feed) / f"{SYMBOL}.csv.gz")
    day, clock = d["time"].str[:10], d["time"].str[11:]
    minute = clock.str[:2].astype(int) * 60 + clock.str[3:].astype(int)
    d = d.assign(session_day=day, sess_min=minute + 360, source="alpaca")  # minutes since 18:00
    d = d[(day <= END) & d["sess_min"].between(D.OPEN_SM, D.FLAT_SM)].drop(columns="time")
    for c in ("open", "high", "low", "close"):
        d[c] = d[c] * INDEX
    return d.reset_index(drop=True)


def prepare(feed: str) -> None:
    """The AI's inputs for every day, in files that the workers can share."""
    folder = CACHE / feed
    if (folder / "X.npy").exists():
        return
    bars = read_bars(feed)
    folder.mkdir(parents=True, exist_ok=True)
    if feed == "iex":
        traded = len(bars)
        bars = D.fill_gaps(bars)
        first = bars.groupby("session_day")["first"].first() - D.OPEN_SM
        first.to_csv(folder / "first_trade.csv")
        print(f"{feed}: {traded / len(bars):.1%} of the minutes have a trade", flush=True)
    dd = D.from_bars(bars)
    assert dd.days[-1] <= END
    for name in KEPT:  # X last: it says that the others are there
        np.save(folder / f"{name}.npy", getattr(dd, name))
    print(f"{feed}: {len(dd.days)} days, {dd.days[0]} to {dd.days[-1]}", flush=True)


def load(feed: str) -> D.DayData:
    return load_arrays(CACHE / feed)


def load_arrays(folder: Path) -> D.DayData:
    """The arrays in KEPT, shared between the workers instead of copied."""
    arrays = {name: np.load(folder / f"{name}.npy", mmap_mode="c") for name in KEPT}
    names = [f"lag{k}" for k in range(D.N_LAGS)]
    names += ["mom15m", "mom60m", "mom180m", "since_open", "prior1d", "prior3d", "prior10d"]
    names += ["rv_today", "tod", "tod2", "first30", *D.ORB_FEATURES]
    assert arrays["X"].shape[2] == len(names)
    return D.DayData(feature_names=names, source=np.array([]), **arrays)


def futures_member(job) -> np.ndarray:
    """One seed's walk on the futures' own prices, from the same day on."""
    import torch

    from src.research.drl_mnq import train as TR

    run_, m = job
    out = CACHE / f"NQ_run{run_}_seed{m}.npy"
    if not out.exists():
        torch.set_num_threads(1)
        dd = load("NQ")
        cfg = TR.Config.from_dict({**Ledger().attempts()["A0016"]["config"], "seed": run_})
        first = dd.index_of(START)
        delta = TR._walk_member(dd, cfg, m, first, len(dd.days), False)[0]
        np.save(out.with_suffix(".tmp.npy"), delta.astype(np.float32))
        out.with_suffix(".tmp.npy").rename(out)
        print(out.name, flush=True)
    return np.load(out)


def futures(workers: int) -> int:
    """Runs the recipe on NQ and keeps the positions, without prices, for mark 1."""
    if not (CACHE / "NQ" / "X.npy").exists():
        columns = ["session_day", "sess_min", "open", "high", "low", "close", "volume"]
        bars = pd.read_parquet(D.BARS_DIR / "NQ_1min.parquet", columns=columns)
        bars = bars[bars["session_day"].between("2016-01-01", END)].assign(source="NQ")
        dd = D.from_bars(bars[bars["sess_min"].between(D.OPEN_SM, D.FLAT_SM)])
        (CACHE / "NQ").mkdir(parents=True, exist_ok=True)
        for name in KEPT:
            np.save(CACHE / "NQ" / f"{name}.npy", getattr(dd, name))
    jobs = [(r, m) for r in range(RUNS) for m in range(SEEDS)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        seeds = np.stack(list(pool.map(futures_member, jobs))).astype(float)
    runs = seeds.reshape(RUNS, SEEDS, *seeds.shape[1:]).mean(axis=1)
    days = load("NQ").days.astype(str)[-seeds.shape[1] :]
    held = np.stack([E.discrete(x) for x in runs]).astype(np.int8)
    np.savez_compressed(OUT / "futures_positions.npz", days=days, position=held)
    print(f"{len(days)} days, {days[0]} to {days[-1]}")
    return 0


def member(job) -> str:
    """One seed's walk through the years. Saved, so that a stopped run can go on."""
    import torch

    from src.research.drl_mnq import train as TR

    run, m = job
    out = CACHE / f"run{run}_seed{m}.npz"
    if not out.exists():
        started = time.time()
        torch.set_num_threads(1)
        dd, seen = load("sip"), load("iex")
        cfg = TR.Config.from_dict({**Ledger().attempts()["A0016"]["config"], "seed": run})
        first = max(dd.index_of(START), cfg.train_days)
        live = np.full((len(dd.days), D.T), np.nan, dtype=np.float32)
        row = {day: i for i, day in enumerate(seen.days)}
        first_trade = pd.read_csv(CACHE / "iex" / "first_trade.csv", index_col=0)["first"]
        inputs = seen.subset_features(cfg.features, cfg.extra_features)

        def on_live_prices(model, _, block):
            for i in range(block.start, block.stop):
                j = row.get(dd.days[i])
                if j is not None:
                    live[i] = model.act(torch.from_numpy(inputs[j : j + 1])).numpy()[0]
                    live[i, : first_trade[dd.days[i]]] = 0

        delta = TR._walk_member(dd, cfg, m, first, len(dd.days), False, on_live_prices)[0]
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, days=dd.days[first:], delta=delta.astype(np.float32), live=live[first:]
        )
        tmp.rename(out)
        print(f"{out.name} {time.time() - started:.0f}s", flush=True)
    return str(out)


def run(workers: int) -> int:
    for feed in ("sip", "iex"):
        prepare(feed)
    jobs = [(r, m) for r in range(RUNS) for m in range(SEEDS)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(member, jobs))
    return 0


def day_results(pos: np.ndarray, price: np.ndarray, open_px: np.ndarray, late: int = 0):
    """(before costs, after costs, shares traded per share held at most), a day each, in basis
    points of the opening price. pos is held from the close of its minute; the last one is 0."""
    if late:
        pos = np.concatenate([np.zeros((len(pos), late)), pos[:, :-late]], axis=1)
        pos[:, -1] = 0
    gross = (pos[:, :-1] * np.diff(price, axis=1)).sum(axis=1)
    traded = np.abs(np.diff(pos, axis=1, prepend=0.0)).sum(axis=1)
    return gross / open_px * 1e4, (gross - CENT * traded) / open_px * 1e4, traded


def tstat(x: np.ndarray) -> float:
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))


def describe(before: np.ndarray, after: np.ndarray, traded: np.ndarray) -> dict:
    """Rows are runs, columns are days. The average run, except for the count of winners."""
    b, x = before.mean(axis=0), after.mean(axis=0)
    path = np.cumsum(x)
    return {
        "days": len(x),
        "bought or sold a day": traded.mean(),
        "bps a day before costs": b.mean(),
        "after costs": x.mean(),
        "percent a year": x.mean() * 252 / 100,
        "sharpe": E.sharpe(x),
        "t": tstat(x),
        "worst fall, percent": (np.maximum.accumulate(np.maximum(path, 0)) - path).max() / 100,
        "worst day, percent": x.min() / 100,
        "runs that made money": int((after.mean(axis=1) > 0).sum()),
    }


def score() -> int:
    dd = load("sip")
    files = [[np.load(CACHE / f"run{r}_seed{m}.npz") for m in range(SEEDS)] for r in range(RUNS)]
    days = files[0][0]["days"].astype(str)
    first = dd.index_of(days[0])
    price, open_px = dd.price[first:] / INDEX, dd.open_px[first:] / INDEX

    def positions(name, k=slice(None)):
        mean = [np.mean([z[name][k].astype(float) for z in run_], axis=0) for run_ in files]
        return [E.discrete(x) for x in mean]

    pos = positions("delta")
    table, years = {}, {}

    def add(name, held, k, late=0):
        parts = [day_results(p[k], price[k], open_px[k], late) for p in held]
        before, after, traded = (np.stack(x) for x in zip(*parts))
        table[name] = describe(before, after, traded)
        return after.mean(axis=0)

    for name, (a, b) in PERIODS.items():
        k = (days >= a) & (days <= b)
        average = add(name, pos, k)
        if name == "all":
            years["the AI"] = pd.Series(average, days).groupby(lambda d: d[:4]).sum() / 100
    everything = np.ones(len(days), bool)
    add("all, a minute late", pos, everything, late=1)
    six = np.round(np.mean(pos, axis=0) * SHARES) / SHARES
    add(f"all, {SHARES} shares follow the average", [six], everything)
    held = np.ones_like(six)
    held[:, -1] = 0
    average = add("all, holding QQQ from 09:31 to 15:46", [held], everything)
    years["holding it in the day"] = pd.Series(average, days).groupby(lambda d: d[:4]).sum() / 100

    k = ~np.isnan(files[0][0]["live"]).any(axis=1)
    live = positions("live", k)
    add("days with live prices, all exchanges", pos, k)
    # chosen on one exchange's prices, and paid for at the market's
    parts = [day_results(p, price[k], open_px[k]) for p in live]
    table["days with live prices, IEX only"] = describe(*(np.stack(x) for x in zip(*parts)))

    f = np.load(OUT / "futures_positions.npz")
    both, i, j = np.intersect1d(days, f["days"].astype(str), return_indices=True)
    same = np.array([[np.mean(p[i][:, :-1] == q[j][:, :-1]) for q in f["position"]] for p in pos])
    alike = np.array([np.mean(p[k][:, :-1] == q[:, :-1]) for p, q in zip(pos, live)])

    s, y = pd.DataFrame(table).T, pd.DataFrame(years).T
    a_year = (price[-1, -1] / open_px[0]) ** (252 / len(days)) - 1
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(
        f"{len(days)} days, {days[0]} to {days[-1]}; live prices on {k.sum()}, from {days[k][0]}\n"
    )
    print(s.round(2).to_string())
    print(f"\nBy year, percent of the money in the trade\n{y.round(1).to_string()}")
    print(f"\nHolding QQQ day and night: {a_year:.1%} a year")
    net = s["after costs"]
    known = [name for name in PERIODS if name.startswith("known")]
    marks = {
        "1 same choices": (same.mean() >= SAME_FUTURES, f"{same.mean():.1%} on {len(both)} days"),
        "2 known years": ((net[known] > 0).all(), f"{net[known].round(2).to_list()} bps a day"),
        "3 new years": (net.iloc[0] > 0, f"{net.iloc[0]:.2f} bps a day"),
        "4 live prices": (
            alike.mean() >= SAME_LIVE and net.iloc[-1] > 0,
            f"{alike.mean():.1%} the same, {net.iloc[-1]:.2f} bps a day",
        ),
    }
    print()
    for name, (held_, note) in marks.items():
        print(f"{'PASS' if held_ else 'FAIL'}  {name}: {note}")
    print("VERDICT:", "PAPER TRADE IT" if all(m[0] for m in marks.values()) else "DO NOT")
    s.round(2).to_csv(OUT / "summary.csv", index_label="period")
    y.round(2).to_csv(OUT / "by_year.csv", index_label="percent")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=["futures", "run", "score"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    return score() if a.what == "score" else {"run": run, "futures": futures}[a.what](a.workers)


if __name__ == "__main__":
    raise SystemExit(main())
