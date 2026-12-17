"""Daily replay of the live Alpaca pairs rule (src/live/alpaca_paper.py) for the research loop.

Kept from the live bot (checked against the code on 2026-12-17):
  * gate: Engle-Granger coint(p1, p2) on the last 252 daily closes, p < 0.20; failing it while in a
    position closes the position (run_once, "cointegration-break");
  * hedge ratio beta = polyfit(p2, p1, 1) on the same window; spread = p1 - beta * p2;
    z = (spread_t - mean) / std (pandas std, ddof = 1), today's close included;
  * z <= -2 -> long the spread (buy leg 1, SELL leg 2); z >= 2 -> short (sell leg 1, buy leg 2).
    Leg 2 is sold on a long whatever the sign of beta: the live bug, kept unless beta_sign_fix;
  * exit when |z| < 0.5; an opposite |z| >= 2 signal closes and, if entries are allowed, reverses;
  * guardrails: max hold 7 calendar days; stop at -$75 or -8% of gross notional; profit lock armed
    at +$50, exit after giving back 35% of the peak if at least $25 is kept; flatten when SPY or QQQ
    is 2.5% or more from the prior close; no entries at 2% or more, nor when a leg moved 5%;
    momentum filter (a 5-day SPY move of 2% or more blocks the counter-trend side; a 5-day leg gap
    of 5% blocks buying the laggard); Friday flatten at the close;
  * size: leg 1 = int($250 / p1) shares, leg 2 = round(|beta| x leg 1), both x the |z| multiplier
    (0.5 below 1.5, 1 to 2, 1.5 to 2.5, 2 above).

Dropped or simplified, so this replays the z-score core, not the whole bot:
  * the RL policy (its daily models were never archived). The RL can only add entries in the
    min_z..2 band and delay exits ("hold"); entry_z = 1 is the variant where it always says yes;
  * formation > 0 is not live: it freezes beta, the spread mean/std and the gate decision for N days
    after each fit (Gatev et al.'s formation/trading split), instead of refitting every day;
  * minute polling: signals use each day's close. fill="next_open" fills at the next open (no
    look-ahead); fill="close" fills at the same close (optimistic). Friday flattens fill at Friday's
    close either way. Each leg pays cost_bps per trade;
  * minute-level guardrails (trend exit after 3 adverse polls), the news overlay (no archive), the
    account-wide -$200 kill switch and -$100-after-15:45 flatten, and the volatility regime (no VXX).
Every decision uses closes up to the decision day only.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
CACHE = REPO / "reports" / "alpaca" / "cache"
PAIRS = [("JPM", "BAC"), ("AAPL", "MSFT"), ("XOM", "CVX"), ("KO", "PEP"), ("SPY", "QQQ")]


@dataclass
class PairsData:
    dates: np.ndarray              # (N,) "YYYY-MM-DD"
    weekday: np.ndarray            # (N,) 0 = Monday
    o: Dict[str, np.ndarray]
    c: Dict[str, np.ndarray]
    data_id: str = ""


def load(symbols: Optional[List[str]] = None) -> PairsData:
    symbols = symbols or sorted({s for p in PAIRS for s in p} | {"SPY", "QQQ"})
    frames = {}
    for s in symbols:
        df = pd.read_csv(DATA / f"{s}_daily.csv.gz")
        frames[s] = df.set_index(df["date"].astype(str).str[:10])[["open", "close"]]
    common = sorted(set.intersection(*[set(f.index) for f in frames.values()]))
    o = {s: frames[s].loc[common, "open"].to_numpy(float) for s in symbols}
    c = {s: frames[s].loc[common, "close"].to_numpy(float) for s in symbols}
    wd = pd.to_datetime(pd.Series(common)).dt.weekday.to_numpy()
    h = hashlib.sha256("|".join(common).encode())
    for s in symbols:
        h.update(s.encode()); h.update(np.round(o[s], 4).tobytes()); h.update(np.round(c[s], 4).tobytes())
    return PairsData(np.array(common), wd, o, c, h.hexdigest()[:12])


@dataclass
class PairsConfig:
    lookback: int = 252
    gate_p: float = 0.20
    gate_exit_p: Optional[float] = None     # hysteresis: once in, close only if p rises above this
    entry_z: float = 2.0                     # the z-score override, the only entry rule without the RL
    exit_z: float = 0.5
    max_hold_days: int = 7
    friday_flatten: bool = True
    stop_usd: float = 75.0
    stop_pct: float = 0.08
    lock_arm_usd: float = 50.0
    lock_giveback: float = 0.35
    lock_min_usd: float = 25.0
    market_halt: float = 0.02
    market_flatten: float = 0.025
    leg_move_block: float = 0.05
    momentum_filter: bool = True
    momentum_days: int = 5
    momentum_spy: float = 0.02
    momentum_gap: float = 0.05
    leg_notional: float = 250.0
    dynamic_sizing: bool = True
    max_mult: float = 2.0
    beta_sign_fix: bool = False              # live bug kept by default
    leg2_cap_mult: Optional[float] = None    # cap leg-2 notional at this multiple of leg 1 (live: none)
    formation: int = 0                       # 0: refit beta, spread stats and gate every day (live);
                                             # N: refit every N days and freeze them in between
    fill: str = "next_open"                  # or "close"
    cost_bps: float = 2.0                    # per leg per trade, fixed before the first run
    pairs: Optional[List[List[str]]] = None

    def to_dict(self):
        return asdict(self)


def gate_pvalues(d: PairsData, s1: str, s2: str, lookback: int) -> np.ndarray:
    """p-value of coint(p1, p2) on the window ending at each day (NaN before a full window), cached."""
    path = CACHE / f"coint_{s1}_{s2}_{lookback}_{d.data_id}.npy"
    if path.exists():
        return np.load(path)
    from statsmodels.tsa.stattools import coint
    p1, p2 = d.c[s1], d.c[s2]
    out = np.full(len(p1), np.nan)
    for i in range(lookback - 1, len(p1)):
        w = slice(i - lookback + 1, i + 1)
        try:
            out[i] = coint(p1[w], p2[w])[1]
        except Exception:
            out[i] = np.nan
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def size_mult(cfg: PairsConfig, z: float) -> float:
    if not cfg.dynamic_sizing:
        return 1.0
    az = abs(z)
    if az >= 2.5:
        return cfg.max_mult
    if az >= 2.0:
        return 1.0 + 0.5 * (cfg.max_mult - 1.0)
    return 1.0 if az >= 1.5 else 0.5


def _ret(x: np.ndarray, i: int, n: int) -> float:
    return float(x[i] / x[i - n] - 1.0) if i - n >= 0 and x[i - n] else 0.0


def simulate_pair(d: PairsData, cfg: PairsConfig, s1: str, s2: str, start: str, end: str) -> Dict:
    """Daily dollar P&L of one pair for the days in [start, end], plus trade and signal logs."""
    c1, c2, o1, o2 = d.c[s1], d.c[s2], d.o[s1], d.o[s2]
    spy, qqq = d.c["SPY"], d.c["QQQ"]
    pv = gate_pvalues(d, s1, s2, cfg.lookback)
    i0 = max(int(np.searchsorted(d.dates, start)), cfg.lookback)
    i1 = int(np.searchsorted(d.dates, end, side="right"))
    cost = cfg.cost_bps / 1e4
    pnl = np.zeros(max(i1 - i0, 0))
    st = {"q1": 0.0, "q2": 0.0, "side": 0, "tpnl": 0.0, "peak": 0.0, "info": {}, "entry_i": None}
    dnum = pd.to_datetime(pd.Series(d.dates.astype(str))).to_numpy().astype("datetime64[D]").astype(np.int64)
    pending = None                      # (n1, n2, reason, z, beta) to fill at the next open
    trades: List[Dict] = []
    stats = {"days": 0, "gate_open_days": 0, "neg_beta_days": 0, "signal_days": 0, "leg2_ratio_max": 0.0,
             "blocked_market": 0, "blocked_leg": 0, "blocked_momentum": 0}

    def tc(n1, n2, p1, p2):
        return (abs(n1) * p1 + abs(n2) * p2) * cost

    def close_trade(i, reason, px1, px2):
        c = tc(st["q1"], st["q2"], px1, px2)
        st["tpnl"] -= c
        trades.append({**st["info"], "exit": str(d.dates[i]), "reason": reason, "pnl": round(st["tpnl"], 2),
                       "held_days": int(dnum[i] - dnum[st["entry_i"]])})
        st.update(q1=0.0, q2=0.0, side=0, tpnl=0.0, peak=0.0, info={}, entry_i=None)
        return c

    def open_trade(i, order, px1, px2):
        n1, n2, reason, z_at, beta_at = order
        c = tc(n1, n2, px1, px2)
        st.update(q1=n1, q2=n2, side=int(np.sign(n1)), tpnl=-c, peak=0.0, entry_i=i,
                  info={"entry": str(d.dates[i]), "side": "long" if n1 > 0 else "short", "q1": n1, "q2": n2,
                        "z": round(float(z_at), 2), "beta": round(float(beta_at), 3), "how": reason})
        return c

    for k, i in enumerate(range(i0, i1)):
        today = 0.0
        # -- the open: fill what yesterday's close decided
        if pending is not None:
            order, pending = pending, None
            ov = st["q1"] * (o1[i] - c1[i - 1]) + st["q2"] * (o2[i] - c2[i - 1])
            today += ov; st["tpnl"] += ov
            if st["q1"] != 0 and (order[0] == 0 or np.sign(order[0]) != st["side"]):
                today -= close_trade(i, order[2], o1[i], o2[i])
            if order[0] != 0 and st["q1"] == 0:
                today -= open_trade(i, order, o1[i], o2[i])
            mv = st["q1"] * (c1[i] - o1[i]) + st["q2"] * (c2[i] - o2[i])
        else:
            mv = st["q1"] * (c1[i] - c1[i - 1]) + st["q2"] * (c2[i] - c2[i - 1])
        today += mv
        if st["q1"] != 0:
            st["tpnl"] += mv
            st["peak"] = max(st["peak"], st["tpnl"])

        # -- the close: the live checks, in run_once's order
        if cfg.formation <= 0 or (i - i0) % cfg.formation == 0:
            w = slice(i - cfg.lookback + 1, i + 1)
            beta = float(np.polyfit(c2[w], c1[w], 1)[0])
            spread = c1[w] - beta * c2[w]
            fit = (beta, float(spread.mean()), max(float(spread.std(ddof=1)), 1e-8), float(pv[i]))
        beta, mu, sd, p_fit = fit
        z = float((c1[i] - beta * c2[i] - mu) / sd)
        mkt = max(abs(_ret(spy, i, 1)), abs(_ret(qqq, i, 1)))
        legmove = max(abs(_ret(c1, i, 1)), abs(_ret(c2, i, 1)))
        in_pos = st["q1"] != 0
        thr = cfg.gate_exit_p if (in_pos and cfg.gate_exit_p) else cfg.gate_p
        gate_ok = bool(p_fit < thr)
        stats["days"] += 1; stats["gate_open_days"] += gate_ok; stats["neg_beta_days"] += beta < 0
        stats["signal_days"] += gate_ok and abs(z) >= cfg.entry_z
        target, reason = None, ""        # None = no order; 0 = close; +-1 = (re)open that side
        if in_pos:
            held = int(dnum[i] - dnum[st["entry_i"]])
            gross = abs(st["q1"]) * c1[i] + abs(st["q2"]) * c2[i]
            tp, pk = st["tpnl"], st["peak"]
            if cfg.max_hold_days and held >= cfg.max_hold_days: target, reason = 0, "max_hold"
            elif not gate_ok: target, reason = 0, "gate"
            elif tp <= -cfg.stop_usd or (gross > 0 and tp / gross <= -cfg.stop_pct): target, reason = 0, "stop"
            elif cfg.lock_arm_usd > 0 and pk >= cfg.lock_arm_usd and pk - tp >= cfg.lock_giveback * pk \
                    and tp >= cfg.lock_min_usd: target, reason = 0, "lock"
            elif mkt >= cfg.market_flatten: target, reason = 0, "breaker"
            elif abs(z) >= cfg.entry_z and int(np.sign(-z)) != st["side"]: target, reason = int(np.sign(-z)), "flip"
            elif abs(z) < cfg.exit_z: target, reason = 0, "revert"
        elif gate_ok and abs(z) >= cfg.entry_z:
            target, reason = int(np.sign(-z)), "entry"
        if target not in (None, 0):                       # an entry, or the opening half of a flip
            direction = "long" if target > 0 else "short"
            blocked = None
            if mkt >= cfg.market_halt:
                blocked = "blocked_market"
            elif legmove >= cfg.leg_move_block:
                blocked = "blocked_leg"
            elif cfg.momentum_filter:
                spy5 = _ret(spy, i, cfg.momentum_days)
                gap = _ret(c1, i, cfg.momentum_days) - _ret(c2, i, cfg.momentum_days)
                if (direction == "long" and (spy5 < -cfg.momentum_spy or gap < -cfg.momentum_gap)) or \
                        (direction == "short" and (spy5 > cfg.momentum_spy or gap > cfg.momentum_gap)):
                    blocked = "blocked_momentum"
            if blocked:
                stats[blocked] += 1
                target, reason = (0, "flip_close") if in_pos else (None, "")   # a blocked flip still closes
        order = None
        if target == 0:
            order = (0.0, 0.0, reason, z, beta)
        elif target is not None:
            n1 = max(1, int(cfg.leg_notional / c1[i]))
            n2 = max(1, int(round(abs(beta) * n1)))
            if cfg.leg2_cap_mult:
                n2 = min(n2, max(1, int(cfg.leg2_cap_mult * n1 * c1[i] / c2[i])))
            m = size_mult(cfg, z)
            if m != 1.0:
                n1, n2 = max(1, int(round(n1 * m))), max(1, int(round(n2 * m)))
            stats["leg2_ratio_max"] = max(stats["leg2_ratio_max"], n2 * c2[i] / (n1 * c1[i]))
            leg2 = -float(np.sign(beta)) if (cfg.beta_sign_fix and beta != 0) else -1.0
            order = (float(target * n1), float(target * leg2 * n2), reason, z, beta)

        friday = cfg.friday_flatten and d.weekday[i] == 4
        closes_now = order is not None and in_pos and (order[0] == 0 or np.sign(order[0]) != st["side"])
        if cfg.fill == "close":
            if in_pos and (closes_now or friday):
                today -= close_trade(i, order[2] if closes_now else "friday", c1[i], c2[i])
            if order is not None and order[0] != 0 and st["q1"] == 0 and not friday:
                today -= open_trade(i, order, c1[i], c2[i])
        elif friday and in_pos:
            today -= close_trade(i, order[2] if closes_now else "friday", c1[i], c2[i])
            pending = order if (order is not None and order[0] != 0) else None   # re-entry at Monday's open
        else:
            pending = order
        pnl[k] = today
    if st["q1"] != 0:                                      # the trade still open at the end, marked
        trades.append({**st["info"], "exit": None, "reason": "open", "pnl": round(st["tpnl"], 2),
                       "held_days": None})
    return {"days": d.dates[i0:i1], "pnl": pnl, "trades": trades, "stats": stats}


def run(d: PairsData, cfg: PairsConfig, start: str, end: str) -> Dict:
    """Portfolio of the configured pairs: daily dollars, plus per-pair results."""
    pairs = [tuple(p) for p in (cfg.pairs or PAIRS)]
    per = {f"{a}/{b}": simulate_pair(d, cfg, a, b, start, end) for a, b in pairs}
    days = next(iter(per.values()))["days"]
    pnl = np.sum([r["pnl"] for r in per.values()], axis=0)
    return {"days": days, "pnl": pnl, "per_pair": per}
