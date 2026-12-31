#!/usr/bin/env python3
"""A last chance for the futures AI: markets it has never seen, and no old runs.

futures_ai_starts.py failed on the Nasdaq: a t of 1.07 where 1.65 was needed. One thing stood out.
Runs in their first three years had a t of 1.8 to 1.9, older ones 0.9. That would make sense, because
a run changes little after its first lessons. But it was seen after the fact, on prices that were used
before, so it proves nothing there. Here it is tested on markets that no attempt has ever used.

Registered 2026-12-31, before any result:

  data     Futures on the S&P 500 (ES) and the Dow (YM), June 2010 to July 24, 2026, and on the
           Russell 2000 (RTY), which begin in July 2017. Every day opens at 14,800, so that the costs
           are 0.38 basis points a side, as on the Nasdaq.
  runs     A0016's settings. A run of five seeds begins every 120 trading days, the first on day 250,
           and stops after 750 days. Every run that is trading has one vote. A day's result is the
           average of the markets that have a run that day.
  marks    Both must hold for it to go on, to the check that QQQ had, with SPY, DIA and IWM:
           1 together    The t of the daily result is 1.65 or more over all days.
           2 no fluke    At least two of the three markets make money.
  after    No tuning. If a mark fails, this AI is finished.

Also reported, and deciding nothing: the Nasdaq with the same limit, and the years.

    python scripts/research/futures_ai_other_markets.py run      # about an hour and a half
    python scripts/research/futures_ai_other_markets.py score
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

from scripts.research import futures_ai_starts as S  # noqa: E402
from scripts.research.futures_ai_on_qqq import KEPT, load_arrays  # noqa: E402
from src.research.drl_mnq import data as D  # noqa: E402

MARKETS, OLDEST = ("ES", "YM", "RTY"), 750
OUT = REPO / "reports" / "futures_ai_other_markets"


def cache(root: str) -> Path:
    return S.CACHE if root == "NQ" else S.CACHE.with_name(f"starts_{root}")


def prepare(root: str) -> None:
    folder = cache(root)
    if (folder / "X.npy").exists():
        return
    columns = ["session_day", "sess_min", "open", "high", "low", "close", "volume"]
    bars = pd.read_parquet(D.BARS_DIR / f"{root}_1min.parquet", columns=columns)
    assert bars["session_day"].max() <= S.END
    bars = bars[bars["sess_min"].between(D.OPEN_SM, D.FLAT_SM)].assign(source=root)
    dd = D.from_bars(D.level_days(bars, S.LEVEL))
    folder.mkdir(parents=True, exist_ok=True)
    for name in KEPT:  # X last: it says that the others are there
        np.save(folder / f"{name}.npy", getattr(dd, name))
    print(f"{root}: {len(dd.days)} days, {dd.days[0]} to {dd.days[-1]}, "
          f"{len(S.starts(len(dd.days)))} starts", flush=True)  # fmt: skip


def member(job) -> str:
    """One seed of one run on one market. Saved, so that a stopped run can go on."""
    import torch

    from src.research.drl_mnq import train as TR

    root, number, first, m = job
    out = cache(root) / f"start{number}_seed{m}.npz"
    if not out.exists():
        began = time.time()
        torch.set_num_threads(1)
        dd = load_arrays(cache(root))
        cfg = TR.Config.from_dict(S.settings(number))
        end = min(first + OLDEST, len(dd.days))
        delta = TR._walk_member(dd, cfg, m, first, end, False)[0]
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, first=first, delta=delta.astype(np.float32))
        tmp.rename(out)
        print(f"{root} {out.name} {time.time() - began:.0f}s", flush=True)
    return str(out)


def run(workers: int) -> int:
    jobs = []
    for root in MARKETS:
        prepare(root)
        firsts = S.starts(len(load_arrays(cache(root)).days))
        jobs += [(root, j, first, m) for j, first in enumerate(firsts) for m in range(S.SEEDS)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(member, jobs))
    return 0


def market(root: str) -> pd.DataFrame:
    """Each day's average over the runs that trade then: before costs, after costs, contracts."""
    dd = load_arrays(cache(root))
    firsts = S.starts(len(dd.days))
    table = np.full((3, len(firsts), len(dd.days)), np.nan)
    for j, first in enumerate(firsts):
        files = [cache(root) / f"start{j}_seed{m}.npz" for m in range(S.SEEDS)]
        delta = np.mean([np.load(f)["delta"][:OLDEST] for f in files], axis=0, dtype=float)
        end = first + len(delta)
        table[:, j, first:end] = S.daily(delta, dd.price[first:end])
    average = np.nanmean(table[:, :, firsts[0] :], axis=1)
    columns = ["bps a day before costs", "after costs", "bought or sold a day"]
    return pd.DataFrame(average.T, dd.days[firsts[0] :].astype(str), columns)


def score() -> int:
    each = {root: market(root) for root in (*MARKETS, "NQ")}
    net = pd.DataFrame({root: d["after costs"] for root, d in each.items()})
    together = net[list(MARKETS)].mean(axis=1).dropna()
    rows = {}
    for name, x in {**{r: net[r].dropna() for r in each}, "the three together": together}.items():
        line = S.line(x.to_numpy())
        line["percent a year"] = x.mean() * 252 / 100
        if name in each:
            line["before costs"] = each[name]["bps a day before costs"].mean()
            line["bought or sold a day"] = each[name]["bought or sold a day"].mean()
        rows[name] = line
    s = pd.DataFrame(rows).T
    years = net.assign(**{"the three together": together})
    y = years.groupby(years.index.str[:4]).mean().T
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"Runs of {OLDEST} days at most; basis points after costs\n{s.round(2).to_string()}\n")
    print(f"By year\n{y.round(1).to_string()}\n")
    t, winners = (
        s.loc["the three together", "t"],
        int((s.loc[list(MARKETS), "bps a day"] > 0).sum()),
    )
    marks = {
        "1 together": (t >= 1.65, f"t {t:.2f}"),
        "2 no fluke": (winners >= 2, f"{winners} of {len(MARKETS)} markets made money"),
    }
    for name, (held, note) in marks.items():
        print(f"{'PASS' if held else 'FAIL'}  {name}: {note}")
    print("VERDICT:", "GO ON WITH THE FUNDS" if all(m[0] for m in marks.values()) else "FINISHED")
    OUT.mkdir(parents=True, exist_ok=True)
    s.round(2).to_csv(OUT / "summary.csv", index_label="market")
    y.round(2).to_csv(OUT / "by_year.csv", index_label="market")
    return 0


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
