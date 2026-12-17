"""Strict evaluator and policies for the 1-minute equity market-making research (Apr-May 2026 work).

The original environment (src/rl/microstructure_dataset_env.py) filled a quote whenever the next
bar touched it, at any size, with sub-tick prices, and ran episodes across the overnight gap.
This evaluator is the fixed ground truth for the research loop:

  * one episode per symbol-day: flat at 09:30, flattened at the 15:59 bar close (one tick paid);
  * a quote set at the close of bar t is live during bar t+1 only;
  * prices on the cent grid: bid rounded down, ask rounded up;
  * a buy fills only if the next bar's low trades THROUGH the bid by at least one tick (and a
    sell if the high trades through the ask): touching the price says nothing about queue
    position, so it is not a fill. The original "touch" rule is kept for comparison only;
  * fees: Alpaca charges no commission; the SEC fee (~0.28 bps of sell notional) and FINRA TAF
    average about 0.15 bps per fill, the primary assumption. The original environment's
    0.5 bps per fill is the stress case;
  * size: about $10,000 of stock per quote, inventory capped at 5 quotes.

Every feature uses bars up to and including t. P&L is in dollars per symbol-day.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
SYMBOLS = ["AAPL", "BAC", "CVX", "IVV", "JPM", "KO", "MSFT", "PEP", "QQQ", "SPY", "XOM"]
T = 390                      # 09:30 .. 15:59
TICK = 0.01
FEE_BPS = 0.15              # primary: regulatory fees only
FEE_STRESS_BPS = 0.5        # the original environment's figure
NOTIONAL = 10_000.0
INV_CAP_QUOTES = 5


@dataclass
class MMData:
    symbols: List[str]
    days: np.ndarray              # (D,)
    o: np.ndarray                 # (S, D, T)
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    data_id: str = ""


def load(symbols: Optional[List[str]] = None, min_bars: int = 380) -> MMData:
    symbols = symbols or SYMBOLS
    frames = {}
    for s in symbols:
        df = pd.read_csv(DATA / f"{s}_1min.csv.gz", parse_dates=["date"])
        df = df[(df["date"].dt.hour * 60 + df["date"].dt.minute >= 570)
                & (df["date"].dt.hour * 60 + df["date"].dt.minute <= 959)]
        df["day"] = df["date"].dt.strftime("%Y-%m-%d")
        df["m"] = df["date"].dt.hour * 60 + df["date"].dt.minute - 570
        frames[s] = df
    days = sorted(set.intersection(*[set(f.groupby("day").size().loc[lambda x: x >= min_bars].index)
                                     for f in frames.values()]))
    arrs = {k: np.full((len(symbols), len(days), T), np.nan) for k in "ohlcv"}
    for i, s in enumerate(symbols):
        f = frames[s][frames[s]["day"].isin(days)]
        di = np.searchsorted(days, f["day"].to_numpy())
        for k, col in zip("ohlcv", ["open", "high", "low", "close", "volume"]):
            arrs[k][i, di, f["m"].to_numpy()] = f[col].to_numpy()
    # A missing bar: no trade, so no fill can happen in it. Carry the close; high=low=close; volume 0.
    c = pd.DataFrame(arrs["c"].reshape(-1, T)).ffill(axis=1).bfill(axis=1).to_numpy().reshape(arrs["c"].shape)
    miss = np.isnan(arrs["h"])
    for k in "ohl":
        arrs[k] = np.where(miss, c, arrs[k])
    arrs["v"] = np.where(miss, 0.0, arrs["v"])
    hsh = hashlib.sha256("|".join(days).encode() + np.round(c, 4).tobytes()).hexdigest()[:12]
    return MMData(symbols, np.array(days), arrs["o"], arrs["h"], arrs["l"], c, arrs["v"], hsh)


def features(d: MMData) -> Dict[str, np.ndarray]:
    """Causal features per (S, D, T): bar range and 15-bar volatility in bps, 20-bar order-flow
    imbalance (signed dollar volume over dollar volume), all reset each morning."""
    c, h, l, v = d.c, d.h, d.l, d.v
    ret = np.diff(np.log(c), axis=2, prepend=np.log(d.o[:, :, :1])) * 1e4
    def roll_mean(x, w):
        cs = np.cumsum(x, axis=2)
        out = cs.copy()
        out[:, :, w:] = cs[:, :, w:] - cs[:, :, :-w]
        n = np.minimum(np.arange(1, T + 1), w)
        return out / n
    vol = np.sqrt(np.maximum(roll_mean(ret ** 2, 15) - roll_mean(ret, 15) ** 2, 0.0))
    dv = c * v
    signed = np.sign(np.diff(c, axis=2, prepend=d.o[:, :, :1])) * dv
    ofi = roll_mean(signed, 20) / np.maximum(roll_mean(dv, 20), 1e-9)
    rng = (h - l) / c * 1e4
    return {"ret": ret, "vol": vol, "ofi": ofi, "range": rng}


QuoteFn = Callable[[int, Dict[str, np.ndarray], np.ndarray, np.ndarray, dict], tuple]


def simulate(d: MMData, policy: QuoteFn, params: dict, day_idx: Optional[np.ndarray] = None,
             fill: str = "through", fee_bps: float = FEE_BPS) -> Dict[str, np.ndarray]:
    """Run a quote policy over the chosen days. Returns per (S, D') dollars, fills and inventory."""
    sl = np.arange(len(d.days)) if day_idx is None else np.asarray(day_idx)
    c, h, l = d.c[:, sl], d.h[:, sl], d.l[:, sl]
    F = {k: x[:, sl] for k, x in features(d).items()}
    S, Dn, _ = c.shape
    q = np.maximum(1.0, np.round(NOTIONAL / c[:, :, 0]))            # shares per quote, fixed per day
    cap = INV_CAP_QUOTES * q
    inv = np.zeros((S, Dn)); cash = np.zeros((S, Dn)); fills = np.zeros((S, Dn)); gross_inv = np.zeros((S, Dn))
    fees = np.zeros((S, Dn))
    edge = TICK if fill == "through" else 0.0
    fee = fee_bps / 1e4
    for t in range(T - 1):
        bid, ask, qb, qa = policy(t, F, c[:, :, t], inv / cap, params)
        bid = np.floor(bid / TICK + 1e-9) * TICK
        ask = np.ceil(ask / TICK - 1e-9) * TICK
        qb = np.minimum(qb * q, np.maximum(cap - inv, 0.0))
        qa = np.minimum(qa * q, np.maximum(cap + inv, 0.0))
        buy = (l[:, :, t + 1] <= bid - edge) & (qb > 0)
        sell = (h[:, :, t + 1] >= ask + edge) & (qa > 0)
        cash += np.where(buy, -bid * qb * (1 + fee), 0.0) + np.where(sell, ask * qa * (1 - fee), 0.0)
        fees += np.where(buy, bid * qb * fee, 0.0) + np.where(sell, ask * qa * fee, 0.0)
        inv += np.where(buy, qb, 0.0) - np.where(sell, qa, 0.0)
        fills += buy.astype(float) + sell.astype(float)
        gross_inv += np.abs(inv) * c[:, :, t + 1]
    last = c[:, :, -1]
    exit_px = last - np.sign(inv) * TICK                               # pay a tick to get flat
    cash += inv * exit_px - np.abs(inv) * exit_px * fee
    fees += np.abs(inv) * exit_px * fee
    return {"pnl": cash, "fees": fees, "fills": fills, "avg_inv_usd": gross_inv / (T - 1)}


# ---------------------------------------------------------------- quote policies
def flat_policy(t, F, mid, inv_frac, p):
    z = np.zeros_like(mid)
    return mid * 0.5, mid * 2.0, z, z


def symmetric_policy(t, F, mid, inv_frac, p):
    """The original pivot baseline: half-width max(3 bps, 0.5 x bar range + 0.6 x 15-bar vol),
    size shrinking with inventory (floor 0.2). Optional, off by default: max_vol (bps) stands aside
    while the 15-bar volatility is above it; ofi_pull pulls the bid when the 20-bar order-flow
    imbalance is below -ofi_pull and the ask when it is above +ofi_pull."""
    half = np.maximum(p.get("min_bps", 3.0), p.get("a", 0.5) * F["range"][:, :, t] + p.get("b", 0.6) * F["vol"][:, :, t])
    size = np.maximum(0.2, 1 - np.abs(inv_frac))
    qb, qa = size, size
    if p.get("max_vol") is not None:
        calm = F["vol"][:, :, t] <= p["max_vol"]
        qb, qa = np.where(calm, qb, 0.0), np.where(calm, qa, 0.0)
    if p.get("ofi_pull") is not None:
        ofi = F["ofi"][:, :, t]
        qb = np.where(ofi < -p["ofi_pull"], 0.0, qb)
        qa = np.where(ofi > p["ofi_pull"], 0.0, qa)
    return mid * (1 - half / 1e4), mid * (1 + half / 1e4), qb, qa


def skew_policy(t, F, mid, inv_frac, p):
    """Avellaneda-Stoikov-style quotes: width from volatility, centre shifted against inventory
    (gamma) and toward order flow (beta). Parameters are re-fitted by the inner loop."""
    half = p["h0"] + p["k"] * F["vol"][:, :, t]
    shift = -p["gamma"] * inv_frac * half + p["beta"] * np.clip(F["ofi"][:, :, t], -1, 1) * half
    bid = mid * (1 - (half - shift) / 1e4)
    ask = mid * (1 + (half + shift) / 1e4)
    one = np.ones_like(mid)
    return bid, ask, one, one


POLICIES = {"flat": flat_policy, "symmetric": symmetric_policy, "skew": skew_policy}

SKEW_GRID = [dict(h0=h0, k=k, gamma=g, beta=b)
             for h0 in (1.0, 3.0, 6.0) for k in (0.0, 0.5, 1.0) for g in (0.0, 0.5, 1.0) for b in (0.0, 0.5)]


@dataclass
class MMConfig:
    policy: str = "symmetric"
    params: Dict = field(default_factory=dict)
    fit: bool = False                 # inner loop: re-fit params on the trailing window (skew only)
    train_days: int = 10
    test_days: int = 5
    fit_objective: str = "sharpe"     # sharpe | mean
    fill: str = "through"             # the evaluator's rule; "touch" only for diagnosis

    def to_dict(self):
        return asdict(self)


def _objective(pnl_by_day: np.ndarray, kind: str) -> float:
    if kind == "mean":
        return float(pnl_by_day.mean())
    sd = pnl_by_day.std(ddof=1)
    return float(pnl_by_day.mean() / sd) if sd > 0 else -np.inf


def walk_forward(d: MMData, cfg: MMConfig, start: str, end: str, fee_bps: float = FEE_BPS) -> Dict:
    """Out-of-sample portfolio P&L (sum over symbols) for each day in [start, end].
    With cfg.fit the skew parameters are chosen on the cfg.train_days days before each block."""
    i0 = max(int(np.searchsorted(d.days, start)), cfg.train_days if cfg.fit else 0)
    i1 = int(np.searchsorted(d.days, end, side="right"))
    pol = POLICIES[cfg.policy]
    out_pnl, out_fills, chosen = [], [], []
    for s in range(i0, i1, cfg.test_days):
        params = dict(cfg.params)
        if cfg.fit:
            tr = np.arange(s - cfg.train_days, s)
            scores = [(_objective(simulate(d, pol, g, tr, cfg.fill, fee_bps)["pnl"].sum(axis=0), cfg.fit_objective), i)
                      for i, g in enumerate(SKEW_GRID)]
            params = dict(SKEW_GRID[max(scores)[1]])
        te = np.arange(s, min(s + cfg.test_days, i1))
        r = simulate(d, pol, params, te, cfg.fill, fee_bps)
        out_pnl.append(r["pnl"]); out_fills.append(r["fills"]); chosen.append(params)
    pnl = np.concatenate(out_pnl, axis=1)
    return {"days": d.days[i0:i1], "pnl_sym": pnl, "pnl": pnl.sum(axis=0),
            "fills": np.concatenate(out_fills, axis=1), "chosen": chosen}
