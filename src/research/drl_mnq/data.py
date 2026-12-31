"""MNQ regular-hours minute bars, laid out one row per day, for direct-RL research.

Each day is one independent episode: the policy starts flat at the 09:30 bar
close and is forced flat at the 15:45 bar close (the same flat time as the ORB
runner). That lets training batch across days, and it keeps the contract roll,
which always happens overnight, out of every return the policy sees.

Every feature at minute t uses only closes up to and including minute t, plus
earlier days. tests/test_drl_mnq.py checks this by changing future prices.

Sources: the stored Databento-built file (2019-05 .. 2026-07-24) and, for later
days, the IBKR file fetched in Dec 2026 (MNQ_1min_ibkr_rth.parquet).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
BARS_DIR = REPO / "data" / "futures_bars"
STORED = BARS_DIR / "MNQ_1min.parquet"
IBKR = BARS_DIR / "MNQ_1min_ibkr_rth.parquet"

OPEN_SM = 930            # 09:30 ET in minutes since 18:00 ET the evening before
FLAT_SM = 1305           # 15:45 ET: forced flat
T = FLAT_SM - OPEN_SM + 1  # 376 decision points: the closes of the 09:30 .. 15:45 bars
N_LAGS = 45              # Deng et al.: the last 45 one-minute changes
VOL_LOOKBACK = 20        # days of 1-minute variance used to scale features
MIN_BARS = 370           # drop half days and gappy days
CLIP = 5.0

# Opening-range breakout state, matching scripts/research/futures_orb_vwap_backtest.py (rth_orb):
# 15-minute range, first break (long checked first), stop 0.4%, target 1.5R, out by 15:45.
OR_BARS = 15
ORB_STOP = 0.004
ORB_TP_R = 1.5
# Liquidity inputs (Assignment 5, Q2). They live in DayData.L, apart from the price features. The bars
# come from a trades tape, so spread, depth and book imbalance are not available.
LIQ_FEATURES = ["rel_volume", "rel_volume15", "volume_curve", "bar_range", "rv15", "log_eta"]
ORB_FEATURES = ["or_formed", "or_width", "dist_orh", "dist_orl", "orb_side", "orb_pos"]

# MNQ contract, per side, as in scripts/research/futures_orb_vwap_backtest.py
POINT_VALUE = 2.0
TICK = 0.25
COMMISSION = 0.62


def cost_points(slip_ticks: float) -> float:
    """Cost of changing the position by one contract, in index points."""
    return COMMISSION / POINT_VALUE + slip_ticks * TICK


@dataclass
class DayData:
    days: np.ndarray          # (D,) session_day strings, ascending
    price: np.ndarray         # (D, T) bar closes, points, forward-filled inside the day
    open_px: np.ndarray       # (D,) open of the 09:30 bar
    ret_bps: np.ndarray       # (D, T) log return of each minute, bps; minute 0 is open->close of 09:30
    sigma: np.ndarray         # (D,) trailing 1-minute volatility, bps (earlier days only)
    X: np.ndarray             # (D, T, F) float32 features
    feature_names: List[str]
    source: np.ndarray        # (D,) "stored" or "ibkr"
    dropped_days: List[str] = field(default_factory=list)
    data_id: str = ""
    volume: Optional[np.ndarray] = None       # (D, T) contracts traded in each minute
    vol_fcst: Optional[np.ndarray] = None     # (D, T) usual volume of that minute, earlier days only
    L: Optional[np.ndarray] = None            # (D, T, len(LIQ_FEATURES)) float32 liquidity inputs

    def index_of(self, day: str, side: str = "left") -> int:
        return int(np.searchsorted(self.days, day, side=side))

    def subset_features(self, names: Optional[List[str]] = None,
                        extra: Optional[List[str]] = None) -> np.ndarray:
        """names=None means the base inputs (everything but the ORB state); extra is appended."""
        names = list(names) if names else [n for n in self.feature_names if n not in ORB_FEATURES]
        names += [n for n in (extra or []) if n not in names]
        # Always contiguous: a strided view changes the floating-point summation order, and
        # training amplifies that into position differences of ~0.016 (checked on A0003).
        if names == self.feature_names[:len(names)]:
            return np.ascontiguousarray(self.X[:, :, :len(names)])
        idx = [self.feature_names.index(n) for n in names]
        return np.ascontiguousarray(self.X[:, :, idx])


def _read_bars(path: Path, cols: List[str]) -> pd.DataFrame:
    """The columns asked for, plus volume (missing when the file has none)."""
    import pyarrow.parquet as pq  # here, not at the top: the server tests this code without pyarrow

    have = pq.read_schema(path).names
    df = pd.read_parquet(path, columns=cols + (["volume"] if "volume" in have else []))
    return df if "volume" in df else df.assign(volume=np.nan)


def load_rth(include_ibkr: bool = True) -> pd.DataFrame:
    cols = ["session_day", "sess_min", "open", "high", "low", "close"]
    old = _read_bars(STORED, cols)
    old = old[(old["sess_min"] >= OPEN_SM) & (old["sess_min"] <= FLAT_SM)].assign(source="stored")
    frames = [old]
    if include_ibkr and IBKR.exists():
        new = _read_bars(IBKR, cols)
        new = new[(new["session_day"] > old["session_day"].max())
                  & (new["sess_min"] >= OPEN_SM) & (new["sess_min"] <= FLAT_SM)].assign(source="ibkr")
        frames.append(new)
    return pd.concat(frames, ignore_index=True)


def _shift_right(a: np.ndarray, k: int) -> np.ndarray:
    """a[:, t-k] along axis 1, zero where t-k < 0."""
    if k == 0:
        return a
    out = np.zeros_like(a)
    out[:, k:] = a[:, :-k]
    return out


def orb_state(high: np.ndarray, low: np.ndarray):
    """Opening-range high/low so far, first-break side, and the ORB's position after each bar closes.

    Same rules as the backtest: the range is bars 0..14 (09:30-09:44); the first later bar
    whose high reaches the range high goes long (checked first), else whose low reaches the
    range low goes short; entries only before the 15:45 bar; exits from the next bar on,
    stop checked before target; whatever is open is closed at the 15:45 bar."""
    Dn, Tn = high.shape
    run_hi = np.maximum.accumulate(high[:, :OR_BARS], axis=1)
    run_lo = np.minimum.accumulate(low[:, :OR_BARS], axis=1)
    orh = np.concatenate([run_hi, np.repeat(run_hi[:, -1:], Tn - OR_BARS, axis=1)], axis=1)
    orl = np.concatenate([run_lo, np.repeat(run_lo[:, -1:], Tn - OR_BARS, axis=1)], axis=1)
    side = np.zeros((Dn, Tn)); pos = np.zeros((Dn, Tn))
    for d in range(Dn):
        H, L = orh[d, -1], orl[d, -1]
        up = high[d, OR_BARS:Tn - 1] >= H
        dn = low[d, OR_BARS:Tn - 1] <= L
        hit = up | dn
        if not hit.any():
            continue
        k = int(np.argmax(hit)); e = OR_BARS + k
        s = 1.0 if up[k] else -1.0
        entry = H if s > 0 else L
        stop = entry * (1 - s * ORB_STOP)
        target = entry * (1 + s * ORB_STOP * ORB_TP_R)
        hi, lo = high[d, e + 1:], low[d, e + 1:]
        out = ((lo <= stop) | (hi >= target)) if s > 0 else ((hi >= stop) | (lo <= target))
        x = e + 1 + int(np.argmax(out)) if out.any() else Tn - 1
        side[d, e:] = s
        pos[d, e:x] = s
    return orh, orl, side, pos


TOKEN_EDGES = (-1.5, -0.5, 0.5, 1.5)   # one-minute move in units of trailing volatility -> 5 tokens
PAD_TOKEN = 5                          # before the open
HASH_PRIME = 1_000_003


def minute_tokens(ret_bps: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """0 = big down .. 4 = big up, from each minute's own return and earlier days' volatility."""
    return np.digitize(ret_bps / sigma[:, None], TOKEN_EDGES).astype(np.int64)


def engram_indices(ret_bps: np.ndarray, sigma: np.ndarray, orders=(2, 3, 4), heads: int = 2,
                   table: int = 256) -> np.ndarray:
    """(D, T, len(orders) * heads) row numbers into one memory table of that many slots x `table` rows.

    Slot (order n, head h) hashes the n tokens ending at minute t (pad before the open) with its own
    multiplier, as Engram's multi-head hashing does, so a collision in one head is unlikely in another."""
    tok = minute_tokens(ret_bps, sigma)
    Dn, Tn = tok.shape
    padded = np.concatenate([np.full((Dn, max(orders)), PAD_TOKEN, dtype=np.int64), tok], axis=1)
    out = np.empty((Dn, Tn, len(orders) * heads), dtype=np.int64)
    slot = 0
    for n in orders:
        code = np.zeros((Dn, Tn), dtype=np.int64)
        for k in range(n):                       # tokens t, t-1, ..., t-n+1 (base 6 exact code)
            code = code * 6 + padded[:, max(orders) - k: max(orders) - k + Tn]
        for h in range(heads):
            mult = 2 * (7919 * (slot + 1) + 104729 * h) + 1
            out[:, :, slot] = slot * table + ((code * mult + 31 * slot + 17) % HASH_PRIME) % table
            slot += 1
    return out


def build_features(price: np.ndarray, open_px: np.ndarray, high: Optional[np.ndarray] = None,
                   low: Optional[np.ndarray] = None):
    """Causal features from the day grid. Returns (ret_bps, sigma, X, names, ok_mask).
    Without highs and lows (synthetic tests) the closes stand in for both."""
    high = price if high is None else high
    low = price if low is None else low
    D = price.shape[0]
    logp = np.log(price)
    ret = np.diff(logp, axis=1, prepend=np.log(open_px)[:, None]) * 1e4      # (D, T) bps

    day_var = pd.Series(ret.var(axis=1)).shift(1)                          # earlier days only
    sig = np.sqrt(day_var.rolling(VOL_LOOKBACK, min_periods=VOL_LOOKBACK).mean().to_numpy())
    ok = np.isfinite(sig)
    # Warm-up days (dropped by load_days) get an expanding estimate; the first day a constant.
    warm = np.sqrt(day_var.expanding().mean().fillna(5.0 ** 2).to_numpy())
    sig = np.where(ok, sig, warm)
    s = sig[:, None]
    rn = ret / s

    names: List[str] = []
    feats: List[np.ndarray] = []
    for k in range(N_LAGS):                       # 45 one-minute changes, zero before the open
        feats.append(_shift_right(rn, k)); names.append(f"lag{k}")

    cum = np.cumsum(ret, axis=1)
    for w in (15, 60, 180):                       # intraday momentum
        feats.append((cum - _shift_right(cum, w)) / (s * np.sqrt(w))); names.append(f"mom{w}m")
    t_idx = np.arange(T)[None, :]
    feats.append(cum / (s * np.sqrt(t_idx + 1))); names.append("since_open")

    day_ret = cum[:, -1]                          # 09:30 open -> 15:45 close, known only after the day
    prev = pd.Series(day_ret).shift(1)
    for k in (1, 3, 10):                          # multi-day momentum from earlier days only
        m = prev.rolling(k, min_periods=k).sum().fillna(0.0).to_numpy()
        feats.append(np.repeat((m / (sig * np.sqrt(T * k)))[:, None], T, axis=1)); names.append(f"prior{k}d")

    rv = np.sqrt(np.cumsum(ret ** 2, axis=1) / (t_idx + 1)) / s
    feats.append(rv - 1.0); names.append("rv_today")
    tod = np.broadcast_to(t_idx / (T - 1), (D, T))
    feats.append(tod * 2 - 1); names.append("tod")
    feats.append((tod * 2 - 1) ** 2); names.append("tod2")
    feats.append(np.broadcast_to((t_idx < 30).astype(float), (D, T))); names.append("first30")

    orh, orl, side, pos = orb_state(high, low)
    scale = s * np.sqrt(OR_BARS) / 1e4                          # 15 minutes of volatility, as a fraction
    feats.append(np.broadcast_to((t_idx >= OR_BARS - 1).astype(float), (D, T))); names.append("or_formed")
    feats.append((orh - orl) / price / scale - 1.0); names.append("or_width")
    feats.append((price - orh) / price / scale); names.append("dist_orh")
    feats.append((price - orl) / price / scale); names.append("dist_orl")
    feats.append(side); names.append("orb_side")
    feats.append(pos); names.append("orb_pos")
    assert names[-len(ORB_FEATURES):] == ORB_FEATURES

    X = np.empty((D, T, len(feats)), dtype=np.float32)          # one input at a time: the server has 2 GB
    for i, f in enumerate(feats):
        X[:, :, i] = np.clip(f, -CLIP, CLIP)
        feats[i] = None
    return ret, sig, X, names, ok


def volume_forecast(volume: np.ndarray, lookback: int = VOL_LOOKBACK) -> np.ndarray:
    """Usual volume of each minute: the mean of that minute over the earlier `lookback` days,
    smoothed over 5 minutes of the day. At least 1; NaN only where no earlier day has volume."""
    v = pd.DataFrame(volume)
    m = v.shift(1).rolling(lookback, min_periods=1).mean()
    m = m.T.rolling(5, center=True, min_periods=1).mean().T
    return np.maximum(m.to_numpy(), 1.0)


def liquidity_features(price: np.ndarray, open_px: np.ndarray, high: np.ndarray, low: np.ndarray,
                       volume: np.ndarray, sigma: np.ndarray, beta: float = 0.6):
    """(vol_fcst, L). Minute t uses bars up to t and earlier days. Unknown volume gives 0."""
    fc = volume_forecast(volume)
    ret = np.diff(np.log(price), axis=1, prepend=np.log(open_px)[:, None]) * 1e4
    s = sigma[:, None]
    t15 = np.minimum(np.arange(price.shape[1]) + 1, 15)[None, :]

    def last15(a):
        c = np.cumsum(a, axis=1)
        return c - _shift_right(c, 15)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_eta = np.log(s) - beta * np.log(fc)      # impact of one contract, up to a constant
        usual = pd.Series(log_eta.mean(axis=1)).shift(1).rolling(VOL_LOOKBACK, min_periods=1).mean()
        cols = [
            np.log(np.maximum(volume, 1.0) / fc),
            np.log(np.maximum(last15(volume), 1.0) / last15(fc)),
            np.log(fc / fc.mean(axis=1, keepdims=True)),
            np.log(np.maximum((high - low) / price * 1e4, 0.05) / s),
            np.sqrt(last15(ret ** 2) / t15) / s - 1.0,
            log_eta - usual.to_numpy()[:, None],
        ]
    L = np.nan_to_num(np.stack(cols, axis=2), nan=0.0, posinf=0.0, neginf=0.0)
    return fc, np.clip(L, -CLIP, CLIP).astype(np.float32)


def load_days(include_ibkr: bool = True) -> DayData:
    return from_bars(load_rth(include_ibkr))


def fill_gaps(raw: pd.DataFrame) -> pd.DataFrame:
    """Every minute of every full day, for prices of one exchange, where some minutes have no trade.
    Such a minute repeats the last price; before the day's first trade, that trade's price. The new
    column `first` is the minute of the first trade. Early closes (no trade from 15:00 on) go."""
    raw = raw[raw["sess_min"].between(OPEN_SM, FLAT_SM)]
    by_day = raw.groupby("session_day")["sess_min"]
    full = by_day.max() >= FLAT_SM - 45
    days = full.index[full]
    every = pd.MultiIndex.from_product([days, range(OPEN_SM, FLAT_SM + 1)], names=["session_day", "sess_min"])
    d = raw.set_index(["session_day", "sess_min"]).reindex(every)
    day = d.index.get_level_values(0)
    last = d["close"].groupby(day).ffill().fillna(d["open"].groupby(day).bfill())
    for c in ("open", "high", "low", "close"):
        d[c] = d[c].fillna(last)
    d["volume"] = d["volume"].fillna(0.0)
    d["source"] = d["source"].groupby(day).transform("first")
    d["first"] = by_day.min().reindex(day).to_numpy()
    return d.reset_index()


def level_days(raw: pd.DataFrame, level: float) -> pd.DataFrame:
    """Every day multiplied by one number, so that it opens at `level`. No input changes, because
    they are all relative to the day's own prices; the costs become the same share of every price."""
    raw = raw.sort_values(["session_day", "sess_min"])
    k = level / raw.groupby("session_day")["open"].transform("first")
    return raw.assign(**{c: raw[c] * k for c in ("open", "high", "low", "close")})


def from_bars(raw: pd.DataFrame) -> DayData:
    """Minute bars of the regular session -> one row a day, with every input. Needs the columns
    session_day, sess_min, open, high, low, close, volume and source."""
    close = raw.pivot_table(index="session_day", columns="sess_min", values="close", aggfunc="last")
    close = close.reindex(columns=range(OPEN_SM, FLAT_SM + 1))
    grid = lambda col: raw.pivot_table(index="session_day", columns="sess_min", values=col,
                                       aggfunc="last").reindex(index=close.index, columns=close.columns)
    high, low = grid("high"), grid("low")
    opens = raw[raw["sess_min"] == OPEN_SM].groupby("session_day")["open"].first()
    source = raw.groupby("session_day")["source"].first()

    counts = close.notna().sum(axis=1)
    keep = (counts >= MIN_BARS) & close[OPEN_SM].notna() & close.index.isin(opens.index)
    dropped = sorted(close.index[~keep])
    close = close[keep].ffill(axis=1)
    # A missing bar has no range of its own: its high and low are the carried-forward close.
    high = high[keep].where(high[keep].notna(), close).to_numpy(dtype=float)
    low = low[keep].where(low[keep].notna(), close).to_numpy(dtype=float)
    # A minute with no bar traded nothing; a day without a volume column stays unknown.
    vol = grid("volume").to_numpy(dtype=float)
    vol = np.where(np.isnan(vol) & ~np.isnan(vol).all(axis=1, keepdims=True), 0.0, vol)
    days = close.index.to_numpy().astype(str)
    price = close.to_numpy(dtype=float)
    open_px = opens.reindex(close.index).to_numpy(dtype=float)

    ret, sig, X, names, ok = build_features(price, open_px, high, low)
    fc, L = liquidity_features(price, open_px, high, low, vol, sig)
    # The first VOL_LOOKBACK days have no trailing volatility yet: drop them.
    first = int(np.argmax(ok))
    sl = slice(first, None)
    h = hashlib.sha256()
    h.update("|".join(days[sl]).encode()); h.update(np.round(price[sl], 2).tobytes())
    return DayData(days=days[sl], price=price[sl], open_px=open_px[sl], ret_bps=ret[sl], sigma=sig[sl],
                   X=X[sl], feature_names=names, source=source.reindex(close.index).to_numpy()[sl],
                   dropped_days=dropped, data_id=h.hexdigest()[:12],
                   volume=vol[sl], vol_fcst=fc[sl], L=L[sl])
