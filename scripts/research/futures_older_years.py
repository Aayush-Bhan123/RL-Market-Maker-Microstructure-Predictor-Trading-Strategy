#!/usr/bin/env python3
"""Do they work in years they were not found in? The breakout and the futures policy before 2017.

July's work on the breakout used NQ, ES and their micros from 2017-04-03 on. The futures policy
(A0016) was searched and tested on 2019 to July 2026. Databento's prices start in June 2010, so
2010-06-07 to 2017-03-31 is new to both.

Registered 2026-12-30, before any result:

  breakout   July's rule, unchanged, on NQ, one trade a day at most, on days with a bar in the 15:45
             minute. Measured in basis points of the entry price, because a tick was a far larger
             share of the price then. Every trade pays what it costs today: 3.87 ticks (from
             futures_orb_stop_orders.py) and $0.62 a side on a Micro Nasdaq contract at 27,044,
             which makes 0.95 basis points a round trip.
  policy     A0016's settings on NQ, refit every 20 days on the 250 before them. All prices are
             multiplied by one number, so that their average is MNQ's from July 2020 to 2024 and the
             costs in the settings are the same share of the price as on record. Eight runs of five
             seeds; what counts is their average profit each day.
  verdict    on the t of the daily net result, for each of the two: 1.65 or more, confirmed; zero or
             less, contradicted; between them, open. No tuning after that.

Also reported, and deciding nothing: the breakout on ES in the same years, on YM and RTY, which were
never used here, on NQ since 2017, and with the costs of the time (one tick and $2.25 a side on the
full-size contract).

    python scripts/research/futures_from_databento.py bars --root NQ FILE   # and ES, YM, RTY
    python scripts/research/futures_older_years.py breakout
    python scripts/research/futures_older_years.py policy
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

from scripts.research import futures_orb_real_fills as R  # noqa: E402
from src.research.drl_mnq import data as D  # noqa: E402
from src.research.drl_mnq import evaluate as E  # noqa: E402
from src.research.drl_mnq.ledger import EVOLVE_SCORE_FROM, SPLITS, Ledger  # noqa: E402

fb = R.fb
OUT = REPO / "reports" / "futures_older_years"
CACHE = REPO / "reports" / "drl_mnq" / "cache" / "older_years"
START, NEW_UNTIL, END = "2010-06-07", "2017-03-31", "2026-07-24"
TODAY_BPS = 2 * (3.87 * R.TICK + R.FEE / R.POINT) / 27_044 * 1e4
# tick, dollars a point, fee a side
FULL_SIZE = {"NQ": (0.25, 20, 2.25), "ES": (0.25, 50, 2.25), "YM": (1, 5, 2.25)}
FULL_SIZE["RTY"] = (0.1, 50, 2.25)
RUNS, SEEDS = 8, 5


def verdict(t: float) -> str:
    return "CONFIRMED" if t >= 1.65 else "CONTRADICTED" if t <= 0 else "OPEN"


def tstat(x: pd.Series) -> float:
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))


def breakout_days(bars: pd.DataFrame, root: str) -> pd.DataFrame:
    """One row per full day: the trade before costs, and after both costs, in basis points."""
    full = bars.loc[bars["sess_min"] == R.EXIT_MIN, "session_day"].unique()
    b = bars[bars["session_day"].isin(full)].sort_values(["session_day", "sess_min"])
    trades = fb.backtest_orb(
        b.reset_index(drop=True),
        fb.RTH_OPEN,
        R.OR_MINUTES,
        R.EXIT_MIN,
        R.STOP_PCT,
        R.TARGET_R,
        "rth_orb",
    )
    t = pd.DataFrame([x.__dict__ for x in trades]).set_index("day")
    tick, point, fee = FULL_SIZE[root]
    out = pd.DataFrame(index=pd.Index(sorted(full), name="day"))
    out["gross"] = t["gross_points"] / t["entry_px"] * 1e4
    out["today"] = out["gross"] - TODAY_BPS
    out["then"] = out["gross"] - 2 * (tick + fee / point) / t["entry_px"] * 1e4
    return out


def breakout() -> int:
    rows, years = [], {}
    periods = {
        "NQ new years": ("NQ", START, NEW_UNTIL),
        "ES new years": ("ES", START, NEW_UNTIL),
        "YM new years": ("YM", START, NEW_UNTIL),
        "YM since": ("YM", "2017-04-01", END),
        "RTY since 2017": ("RTY", "2017-07-10", END),
        "NQ since, used in July": ("NQ", "2017-04-01", END),
    }
    days = {}
    for name, (root, first, last) in periods.items():
        if root not in days:
            cols = ["session_day", "sess_min", "high", "low", "close"]
            bars = pd.read_parquet(fb.BARS_DIR / f"{root}_1min.parquet", columns=cols)
            days[root] = breakout_days(bars, root)
        d = days[root].loc[first:last]
        x = d.fillna(0.0)
        row = {"market": name, "days": len(d), "trades": int(d["gross"].notna().sum())}
        for c in ("gross", "today", "then"):
            row.update({f"{c}_bps": d[c].mean(), f"{c}_t": tstat(x[c])})
        rows.append(row)
        by_year = d.groupby(d.index.str[:4])["today"].mean()
        years[name] = by_year
    s = pd.DataFrame(rows).set_index("market")
    y = pd.DataFrame(years).T
    print(f"Basis points a trade; today's cost is {TODAY_BPS:.2f} a round trip\n")
    print(s.round(2).to_string())
    print(f"\nBy year, at today's cost\n{y.round(1).to_string(na_rep='')}")
    t = s.loc["NQ new years", "today_t"]
    print(f"\nVERDICT, breakout: {verdict(t)} (t = {t:.2f})")
    OUT.mkdir(parents=True, exist_ok=True)
    s.round(2).to_csv(OUT / "breakout.csv")
    y.round(2).to_csv(OUT / "breakout_by_year.csv")
    return 0


def scaled_file() -> Path:
    """NQ's new years with every price multiplied by one number."""
    path = CACHE / "NQ_scaled.parquet"
    if not path.exists():
        now = pd.read_parquet(D.STORED, columns=["session_day", "close"])
        then = pd.read_parquet(fb.BARS_DIR / "NQ_1min.parquet")
        then = then[then["session_day"].between(START, NEW_UNTIL)]
        search = now["session_day"].between(EVOLVE_SCORE_FROM, SPLITS["evolve"][1])
        k = now.loc[search, "close"].mean() / then["close"].mean()
        for c in ("open", "high", "low", "close"):
            then[c] = then[c] * k
        CACHE.mkdir(parents=True, exist_ok=True)
        then.to_parquet(path, index=False)
        print(f"NQ prices times {k:.3f}")
    return path


def member(job) -> str:
    """One seed's walk through the new years; saved, so that a stopped run can go on."""
    import torch

    from src.research.drl_mnq import train as TR

    run, m, path = job
    out = CACHE / f"run{run}_seed{m}.npz"
    if not out.exists():
        start = time.time()
        torch.set_num_threads(1)
        D.STORED = Path(path)
        dd = D.load_days(include_ibkr=False)
        assert dd.days[-1] <= NEW_UNTIL
        config = {**Ledger().attempts()["A0016"]["config"], "seed": run}
        cfg = TR.Config.from_dict(config)
        delta = TR._walk_member(dd, cfg, m, cfg.train_days, len(dd.days), False)[0]
        tmp = out.with_suffix(".tmp.npz")
        sl = slice(cfg.train_days, None)
        np.savez_compressed(
            tmp, days=dd.days[sl].astype(str), delta=delta.astype(np.float32), price=dd.price[sl]
        )
        tmp.rename(out)
        print(f"{out.name} {time.time() - start:.0f}s", flush=True)
    return str(out)


def policy(workers: int) -> int:
    path = str(scaled_file())
    jobs = [(r, m, path) for r in range(RUNS) for m in range(SEEDS)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        files = list(ex.map(member, jobs))
    net = {}
    for r in range(RUNS):
        z = [np.load(f) for f in files[r * SEEDS : (r + 1) * SEEDS]]
        delta = np.stack([x["delta"].astype(float) for x in z]).mean(axis=0)
        p = E.day_pnl(E.discrete(delta), z[0]["price"], 1.0)
        net[r] = pd.Series(p["net"].to_numpy(), index=z[0]["days"])
    n = pd.DataFrame(net)
    s = pd.DataFrame({"sharpe": n.apply(lambda x: E.sharpe(x.to_numpy())), "net_usd": n.sum()})
    s.index.name = "run"
    avg = n.mean(axis=1)
    print(f"\n{len(n)} days, {n.index[0]} to {n.index[-1]}\n{s.round(2).to_string()}")
    lo, hi = E.stationary_bootstrap_ci(avg.to_numpy())
    print(f"average of the runs: Sharpe {E.sharpe(avg.to_numpy()):+.2f} ({lo:+.2f} to {hi:+.2f})")
    print("by year:", avg.groupby(avg.index.str[:4]).sum().round(0).to_dict())
    print(f"\nVERDICT, policy: {verdict(tstat(avg))} (t = {tstat(avg):.2f})")
    OUT.mkdir(parents=True, exist_ok=True)
    s.round(2).to_csv(OUT / "policy.csv")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", choices=["breakout", "policy"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    return breakout() if a.what == "breakout" else policy(a.workers)


if __name__ == "__main__":
    raise SystemExit(main())
