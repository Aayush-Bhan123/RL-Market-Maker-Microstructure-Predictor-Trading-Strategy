#!/usr/bin/env python3
"""Does a learned schedule sell an order better than the classical ones?

Assignment 5, Question 3, on the one-minute stock and ETF bars in data/. Orders of 1% to 20% of the
window's usual volume are sold or bought over 30 minutes. The policy (src/research/liquidation.py)
trains on the first 60% of days, picks its stopping point on the next 15%, and is scored once on
the last 25%.

The hardest benchmark is the best fixed schedule: the optimum for usual volume, computed directly.

Impact is a formula with published stock estimates, not our own fills, so this compares schedules
under that formula. It cannot say what a real order would cost.

    python scripts/research/liquidation_test.py
    python scripts/research/liquidation_test.py --horizon 60 --hidden 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.research import liquidation as Q  # noqa: E402

SIGNALS = ["ret1", "ret5", "ret15", "ret30"]
LIQUIDITY = ["rel_volume", "rel_volume15", "rv15", "volume_ahead"]
MINUTES = 390
WARMUP = 5  # earlier days needed for usual volume and volatility


def load(symbol: str):
    """Returns (days, bps moves, volume, usual volume, volatility); minutes 09:30 to 15:59."""
    df = pd.read_csv(REPO / "data" / f"{symbol}_1min.csv.gz", parse_dates=["date"])
    df["day"] = df["date"].dt.strftime("%Y-%m-%d")
    df["m"] = df["date"].dt.hour * 60 + df["date"].dt.minute - 570
    df = df[(df["m"] >= 0) & (df["m"] < MINUTES)]
    px = df.pivot_table(index="day", columns="m", values="close", aggfunc="last")
    px = px.reindex(columns=range(MINUTES))
    px = px[px.notna().sum(axis=1) >= 380]
    vol = df.pivot_table(index="day", columns="m", values="volume", aggfunc="last")
    vol = vol.reindex(index=px.index, columns=px.columns).fillna(0.0).to_numpy()
    logp = np.log(px.ffill(axis=1).bfill(axis=1).to_numpy())
    z = np.diff(logp, axis=1, prepend=logp[:, :1]) * 1e4
    usual = pd.DataFrame(vol).shift(1).rolling(20, min_periods=WARMUP).mean()
    usual = np.maximum(usual.T.rolling(5, center=True, min_periods=1).mean().T.to_numpy(), 1.0)
    var = pd.Series((z[:, 1:] ** 2).mean(axis=1)).shift(1).rolling(20, min_periods=WARMUP).mean()
    return (
        px.index.to_numpy()[WARMUP:],
        z[WARMUP:],
        vol[WARMUP:],
        usual[WARMUP:],
        np.sqrt(var.to_numpy())[WARMUP:],
    )


def inputs(z, vol, usual, sigma, T):
    """(days, minutes, F), all known when the minute starts."""
    s = sigma[:, None]

    def c(a):
        return np.concatenate([np.zeros((len(a), 1)), np.cumsum(a, axis=1)], axis=1)

    m = np.arange(MINUTES)

    def last(a, w):  # sum over the w minutes before each minute
        k = c(a)
        return k[:, m] - k[:, np.maximum(m - w, 0)]

    f = [last(z, w) / (s * np.sqrt(w)) for w in (1, 5, 15, 30)]
    f += [np.log((last(vol, w) + 1.0) / (last(usual, w) + 1.0)) for w in (1, 15)]
    f.append(np.sqrt(last(z**2, 15) / 15) / s - 1.0)
    k = c(usual)
    ahead = (k[:, np.minimum(m + T, MINUTES)] - k[:, m]) / np.minimum(T, MINUTES - m)
    f.append(np.log(usual / ahead))
    return np.clip(np.stack(f, axis=2), -5, 5)


def draw(books, days, n, T, rng, urgency=None):
    """n random orders on the given days."""
    parts = {k: [] for k in ("z", "h", "volume", "usual", "sigma", "day")}
    names = sorted(books)
    which = rng.integers(len(names), size=n)
    side = rng.choice([-1.0, 1.0], size=n)
    for j, name in enumerate(names):
        i = np.flatnonzero(which == j)
        d, z, vol, usual, sigma, h = books[name]
        rows = rng.choice(np.flatnonzero(np.isin(d, days)), size=len(i))
        start = rng.integers(30, MINUTES - T + 1, size=len(i))
        cols = start[:, None] + np.arange(T)
        sg = side[i][:, None]
        hh = h[rows[:, None], cols].copy()
        hh[:, :, : len(SIGNALS)] *= sg[:, :, None]
        for k, v in (("z", z[rows[:, None], cols] * sg), ("h", hh), ("volume", vol[rows[:, None], cols]),
                     ("usual", usual[rows[:, None], cols]), ("sigma", sigma[rows]), ("day", d[rows])):  # fmt: skip
            parts[k].append(v)
    p = {k: np.concatenate(v) for k, v in parts.items()}
    size = np.exp(rng.uniform(np.log(0.01), np.log(0.20), n))
    urg = rng.uniform(0, 4, n) if urgency is None else np.full(n, float(urgency))
    return Q.make_orders(size=size, urgency=urg, **p)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--symbols", nargs="*", help="default: every *_1min file in data/")
    ap.add_argument("--horizon", type=int, default=30, help="minutes to finish the order")
    ap.add_argument("--orders", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--hidden", type=int, default=0, help="hidden units (0 = linear)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "liquidation_test.csv")
    a = ap.parse_args()

    names = a.symbols or sorted(p.name.split("_")[0] for p in (REPO / "data").glob("*_1min.csv.gz"))
    books = {}
    for s in names:
        d, z, vol, usual, sigma = load(s)
        books[s] = (d, z, vol, usual, sigma, inputs(z, vol, usual, sigma, a.horizon))
    days = np.array(sorted(set().union(*(set(b[0]) for b in books.values()))))
    i, j = int(0.60 * len(days)), int(0.75 * len(days))
    print(f"{len(names)} symbols, {len(days)} days: fit to {days[i - 1]}, choose to {days[j - 1]}, "
          f"score {days[j]} to {days[-1]}")  # fmt: skip
    rng = np.random.default_rng(0)
    fit = draw(books, days[:i], a.orders, a.horizon, rng)
    val = draw(books, days[i:j], a.orders // 2, a.horizon, rng)
    test = draw(books, days[j:], a.orders, a.horizon, rng)

    T = a.horizon
    n_in = len(SIGNALS) + len(LIQUIDITY)
    sig, liq = range(len(SIGNALS)), range(len(SIGNALS), n_in)
    twap = (1.0 / torch.arange(T, 0, -1)).expand(len(test), T)
    paths = {"TWAP": twap, "VWAP": test.a_vwap, "Almgren-Chriss": test.a_ref,
             "Best fixed schedule": Q.best_fixed(test)}  # fmt: skip
    runs = []
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        pol = Q.LiquidationPolicy(n_in, a.hidden)
        info = Q.train(pol, fit, val, steps=a.steps, seed=seed)
        print(f"  seed {seed}: validation reward {info['val_reference']:+.3f} -> {info['val_best']:+.3f} "
              f"(step {info['best_step']})", flush=True)  # fmt: skip
        with torch.no_grad():
            runs.append(
                [
                    pol.path(o)
                    for o in (test, Q.shuffled(test, sig), Q.shuffled(test, liq, zero=True))
                ]
            )
    for k, label in enumerate(
        ("Learned", "Learned, signals shuffled", "Learned, no liquidity inputs")
    ):
        paths[label] = torch.stack([r[k] for r in runs]).mean(dim=0)
    table = Q.compare(paths, test, against="Best fixed schedule")
    print(
        "\nBasis points of the order's value; reward = -(shortfall + holding risk), gain is against the best fixed schedule"
    )
    print(table.round(3).to_string())
    base = Q.evaluate(paths["Best fixed schedule"], test)["reward"]
    each = [float((Q.evaluate(r[0], test)["reward"] - base).mean()) for r in runs]
    print("gain of each seed alone:", [round(g, 3) for g in each])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
