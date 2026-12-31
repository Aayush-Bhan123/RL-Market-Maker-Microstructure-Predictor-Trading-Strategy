#!/usr/bin/env python3
"""Does the futures AI make money whatever day it began to learn?

Found on 2026-12-31, while getting the AI (attempt A0016 of drl_mnq_loop.py) ready for the paper
account: it keeps the character of its first 250 days for years, because it goes on from its last
weights at every refit. Runs that began in June 2020 hold the same position in 86% of the minutes.
One that began in November 2021 agrees with them in about half, and takes the other side in a quarter.
Yet everything known about the AI comes from two starts, July 2011 and June 2020. Its record could be
the luck of two days.

Registered 2026-12-31, before any result:

  data     Nasdaq-100 futures (NQ) from Databento, June 2010 to July 24, 2026. Every day is multiplied
           by one number so that it opens at 14,800, the average of July 2020 to 2024. So the costs,
           0.62 dollars and one tick a side, are 0.38 basis points of the price in every year.
  runs     A0016's settings, refit every 20 days on the 250 before them. One run of five seeds begins
           every 120 trading days, the first in July 2011, as long as 120 days are left. It trades to
           the end. Every run that has begun has one vote; what counts is their average result a day.
  marks    It goes on the paper account only if both hold:
           1 new years   The average makes money from April 2017 to June 2020. No attempt was ever
                         scored on those years.
           2 all years   The t of the daily average is 1.65 or more from July 2011 to July 2026.
  after    No tuning. If a mark fails, the AI does not trade.

Also reported, and deciding nothing: each start on its own, the years, and whether a run gets better
or worse with its age.

    python scripts/research/futures_from_databento.py bars --root NQ FILE
    python scripts/research/futures_ai_starts.py run      # about an hour on two cores; can be resumed
    python scripts/research/futures_ai_starts.py score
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

from scripts.research.futures_ai_on_qqq import KEPT, describe, load_arrays  # noqa: E402
from src.research.drl_mnq import data as D  # noqa: E402
from src.research.drl_mnq import evaluate as E  # noqa: E402
from src.research.drl_mnq.ledger import Ledger  # noqa: E402

LEVEL, END = 14_800.0, "2026-07-24"
EVERY, SEEDS = 120, 5
PERIODS = {
    "older: Jul 2011 to Mar 2017": ("2011-07-01", "2017-03-31"),
    "new: Apr 2017 to Jun 2020": ("2017-04-01", "2020-06-30"),
    "chosen on: Jul 2020 to 2024": ("2020-07-01", "2024-12-31"),
    "checked on: 2025 to Jul 2026": ("2025-01-01", END),
    "all": ("2011-07-01", END),
}
AGES = {"first year": (0, 250), "years 2 and 3": (250, 750), "later": (750, 10**6)}
CACHE = (
    REPO / "reports" / "drl_mnq" / "cache" / "starts"
)  # git-ignored: made from Databento's prices
OUT = REPO / "reports" / "futures_ai_starts"


def settings(start_number: int) -> dict:
    return {**Ledger().attempts()["A0016"]["config"], "seed": start_number}


def starts(days: int, train_days: int = 250) -> list:
    """The day numbers on which a run begins to trade."""
    return list(range(train_days, days - EVERY + 1, EVERY))


def prepare() -> None:
    if (CACHE / "X.npy").exists():
        return
    columns = ["session_day", "sess_min", "open", "high", "low", "close", "volume"]
    bars = pd.read_parquet(D.BARS_DIR / "NQ_1min.parquet", columns=columns)
    assert bars["session_day"].max() <= END
    bars = bars[bars["sess_min"].between(D.OPEN_SM, D.FLAT_SM)].assign(source="NQ")
    dd = D.from_bars(D.level_days(bars, LEVEL))
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in KEPT:  # X last: it says that the others are there
        np.save(CACHE / f"{name}.npy", getattr(dd, name))
    print(f"{len(dd.days)} days, {dd.days[0]} to {dd.days[-1]}, {len(starts(len(dd.days)))} starts")


def member(job) -> str:
    """One seed of one run. Keeps its positions, its weights after every refit, and the state it
    ends in, so that it can go on later."""
    import torch

    from src.research.drl_mnq import train as TR

    number, first, m = job
    out = CACHE / f"start{number}_seed{m}.npz"
    if not out.exists():
        began = time.time()
        torch.set_num_threads(1)
        dd, weights, state = load_arrays(CACHE), [], {}

        def keep(model, opt, block):
            weights.append(np.concatenate([p.detach().numpy().ravel() for p in model.parameters()]))
            for i, slot in opt.state_dict()["state"].items():
                state.update({f"adam{i}_{k}": np.asarray(v).copy() for k, v in slot.items()})

        cfg = TR.Config.from_dict(settings(number))
        delta = TR._walk_member(dd, cfg, m, first, len(dd.days), False, keep)[0]
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, first=first, delta=delta.astype(np.float32), weights=np.stack(weights), **state
        )
        tmp.rename(out)
        print(f"{out.name} {time.time() - began:.0f}s", flush=True)
    return str(out)


def run(workers: int) -> int:
    prepare()
    days = len(load_arrays(CACHE).days)
    jobs = [(j, first, m) for j, first in enumerate(starts(days)) for m in range(SEEDS)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(member, jobs))
    return 0


def daily(delta: np.ndarray, price: np.ndarray) -> np.ndarray:
    """(before costs, after costs, contracts traded) a day, in basis points of the opening price."""
    p = E.day_pnl(E.discrete(delta), price, 1.0)
    points = p[["gross", "net"]].to_numpy().T / D.POINT_VALUE / LEVEL * 1e4
    return np.vstack([points, p["contracts"].to_numpy()])


def score() -> int:
    dd = load_arrays(CACHE)
    firsts, days = starts(len(dd.days)), dd.days.astype(str)
    table = np.full((3, len(firsts), len(days)), np.nan)  # one row a run, empty before it begins
    for j, first in enumerate(firsts):
        seeds = [np.load(CACHE / f"start{j}_seed{m}.npz")["delta"] for m in range(SEEDS)]
        table[:, j, first:] = daily(np.mean(seeds, axis=0, dtype=float), dd.price[first:])
    average = np.nanmean(table[:, :, firsts[0] :], axis=1)  # every run that has begun, one vote
    when = days[firsts[0] :]

    def period(k):
        r = describe(average[0][None, k], average[1][None, k], average[2][None, k])
        r.pop("runs that made money")
        return r

    s = pd.DataFrame({n: period((when >= a) & (when <= b)) for n, (a, b) in PERIODS.items()}).T
    y = pd.Series(average[1], when).groupby(lambda d: d[:4]).agg(["mean", "count"])
    age = np.arange(len(days))[None] - np.array(firsts)[:, None]
    ages = {n: np.nanmean(np.where((age >= a) & (age < b), table[1], np.nan), axis=0)
            for n, (a, b) in AGES.items()}  # fmt: skip
    ages = pd.DataFrame({n: line(x[~np.isnan(x)]) for n, x in ages.items()}).T
    each = {}
    for j, first in enumerate(firsts):
        x = table[1, j, first:]
        others = average[1][first - firsts[0] :]
        each[days[first]] = {**line(x), "average of all runs, same days": others.mean()}
    each = pd.DataFrame(each).T

    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 60)
    print(f"{len(firsts)} starts, {SEEDS} seeds each; the average run\n{s.round(2).to_string()}\n")
    print(f"By year, basis points a day after costs\n{y.round(2).T.to_string()}\n")
    print(f"By the age of a run\n{ages.round(2).to_string()}\n")
    print(f"By the day it began\n{each.round(2).to_string()}\n")
    print(f"{(each['bps a day'] > 0).sum()} of {len(each)} starts made money")
    new, t = s.loc["new: Apr 2017 to Jun 2020", "after costs"], s.loc["all", "t"]
    marks = {
        "1 new years": (new > 0, f"{new:.2f} bps a day"),
        "2 all years": (t >= 1.65, f"t {t:.2f}"),
    }
    for name, (held, note) in marks.items():
        print(f"{'PASS' if held else 'FAIL'}  {name}: {note}")
    print("VERDICT:", "PAPER TRADE IT" if all(m[0] for m in marks.values()) else "DO NOT")
    OUT.mkdir(parents=True, exist_ok=True)
    s.round(2).to_csv(OUT / "summary.csv", index_label="period")
    y.round(2).to_csv(OUT / "by_year.csv", index_label="year")
    each.round(2).to_csv(OUT / "by_start.csv", index_label="began")
    return 0


def line(x: np.ndarray) -> dict:
    return {"days": len(x), "bps a day": x.mean(), "t": x.mean() / x.std(ddof=1) * len(x) ** 0.5}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=["run", "score"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    return run(a.workers) if a.what == "run" else score()


if __name__ == "__main__":
    raise SystemExit(main())
