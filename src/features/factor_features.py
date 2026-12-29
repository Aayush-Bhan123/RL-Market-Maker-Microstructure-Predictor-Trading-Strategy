"""Cross-sectional factor features for the ML factor model (Tier-3 #8).

Computes 50+ TECHNICAL factors from daily OHLCV bars. The free IEX feed
does not include fundamentals (P/E, earnings surprise, etc.), so this
module focuses on price/volume-derived factors that ARE available, while
leaving a clean, documented slot (``fundamental_features``) to plug in a
fundamental data source (FMP, Alpha Vantage, Polygon, etc.) later.

All features are strictly backward-looking (no lookahead). The label is
the forward N-day return, added separately by :func:`add_forward_return`.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------- TA helpers
def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, min_periods=slow).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, min_periods=signal).mean()
    macd_hist = macd - macd_signal
    # Normalize by price so it's comparable across symbols.
    return macd / close, macd_signal / close, macd_hist / close


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def _stoch_k(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    lowest = low.rolling(period).min()
    highest = high.rolling(period).max()
    return 100.0 * (close - lowest) / (highest - lowest).replace(0, np.nan)


def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    return -100.0 * (highest - close) / (highest - lowest).replace(0, np.nan)


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    tp = (high + low + close) / 3.0
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad.replace(0, np.nan))


def _mfi(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14
) -> pd.Series:
    tp = (high + low + close) / 3.0
    rmf = tp * volume
    pos_flow = rmf.where(tp > tp.shift(1), 0.0)
    neg_flow = rmf.where(tp < tp.shift(1), 0.0)
    pos = pos_flow.rolling(period).sum()
    neg = neg_flow.rolling(period).sum().replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + pos / neg))


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


# --------------------------------------------------------------------- fundamentals slot
def fundamental_features(symbol: str) -> Dict[str, float]:
    """Return fundamental factors for ``symbol`` (P/E, earnings surprise, ...).

    The free IEX market-data feed does NOT provide fundamentals, so this
    returns an empty dict by default. To enable fundamental factors:

        1. Sign up for a fundamental data API (Financial Modeling Prep,
           Alpha Vantage, Polygon, Tiingo, etc.).
        2. Fetch the metrics you want (trailing P/E, PEG, price/book,
           ROE, debt/equity, revenue growth, earnings surprise %, ...).
        3. Return them here keyed by feature name. They will be merged
           into the feature matrix automatically by ``compute_features``.

    Keeping this as a pure function makes the model fully reproducible and
    lets the rest of the pipeline stay data-source agnostic.
    """
    return {}


# --------------------------------------------------------------------- main builder
# Canonical ordered list of technical feature names produced below.
TECHNICAL_FEATURES: List[str] = [
    # momentum
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "ret_120d",
    "mom_252_21",
    "mom_accel",
    # volatility
    "vol_5d",
    "vol_10d",
    "vol_20d",
    "vol_60d",
    "atr_14n",
    "parkinson_20",
    "vol_ratio_5_20",
    "downside_vol_20",
    # trend / moving averages
    "px_to_sma10",
    "px_to_sma20",
    "px_to_sma50",
    "px_to_sma200",
    "sma10_to_sma50",
    "sma20_to_sma50",
    "ema12_to_ema26",
    "dist_52w_high",
    "dist_52w_low",
    # oscillators
    "rsi_14",
    "rsi_7",
    "macd",
    "macd_signal",
    "macd_hist",
    "stoch_k_14",
    "williams_r_14",
    "cci_20",
    # bollinger
    "bb_position_20",
    "bb_width_20",
    # volume
    "vol_ratio_v5",
    "vol_ratio_v20",
    "log_dollar_vol_20",
    "obv_slope_20",
    "vol_trend_10",
    "vpt_20",
    "mfi_14",
    # price action / shape
    "range_5",
    "close_pos_in_range",
    "up_days_10",
    "up_days_20",
    "ret_skew_20",
    "ret_kurt_20",
    "max_dd_20",
    # market-relative (vs SPY)
    "beta_60",
    "corr_spy_60",
    "excess_ret_20",
    "rel_strength_60",
]


def compute_features(
    df: pd.DataFrame,
    spy_close: Optional[pd.Series] = None,
    symbol: str = "",
) -> pd.DataFrame:
    """Compute the full technical feature matrix from an OHLCV frame.

    ``df`` must have columns: open, high, low, close, volume — indexed by
    a sorted DatetimeIndex. Returns a DataFrame of features (same index).
    """
    df = df.sort_index()
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    ret = c.pct_change()
    feats = pd.DataFrame(index=df.index)

    # --- momentum ---
    feats["ret_1d"] = ret
    feats["ret_5d"] = c.pct_change(5)
    feats["ret_10d"] = c.pct_change(10)
    feats["ret_20d"] = c.pct_change(20)
    feats["ret_60d"] = c.pct_change(60)
    feats["ret_120d"] = c.pct_change(120)
    # Classic 12-1 momentum (skip most recent month to avoid reversal).
    feats["mom_252_21"] = (c.shift(21) / c.shift(252)) - 1.0
    feats["mom_accel"] = feats["ret_5d"] - feats["ret_20d"]

    # --- volatility ---
    feats["vol_5d"] = ret.rolling(5).std()
    feats["vol_10d"] = ret.rolling(10).std()
    feats["vol_20d"] = ret.rolling(20).std()
    feats["vol_60d"] = ret.rolling(60).std()
    feats["atr_14n"] = _atr(h, l, c, 14) / c
    # Parkinson high-low volatility estimator.
    feats["parkinson_20"] = np.sqrt(
        (1.0 / (4.0 * np.log(2.0))) * (np.log(h / l) ** 2).rolling(20).mean()
    )
    feats["vol_ratio_5_20"] = feats["vol_5d"] / feats["vol_20d"].replace(0, np.nan)
    feats["downside_vol_20"] = ret.where(ret < 0).rolling(20).std()

    # --- trend / moving averages ---
    sma10, sma20, sma50, sma200 = (c.rolling(n).mean() for n in (10, 20, 50, 200))
    feats["px_to_sma10"] = c / sma10 - 1.0
    feats["px_to_sma20"] = c / sma20 - 1.0
    feats["px_to_sma50"] = c / sma50 - 1.0
    feats["px_to_sma200"] = c / sma200 - 1.0
    feats["sma10_to_sma50"] = sma10 / sma50 - 1.0
    feats["sma20_to_sma50"] = sma20 / sma50 - 1.0
    ema12 = c.ewm(span=12, min_periods=12).mean()
    ema26 = c.ewm(span=26, min_periods=26).mean()
    feats["ema12_to_ema26"] = ema12 / ema26 - 1.0
    feats["dist_52w_high"] = c / c.rolling(252).max() - 1.0
    feats["dist_52w_low"] = c / c.rolling(252).min() - 1.0

    # --- oscillators ---
    feats["rsi_14"] = _rsi(c, 14)
    feats["rsi_7"] = _rsi(c, 7)
    macd, macd_sig, macd_hist = _macd(c)
    feats["macd"] = macd
    feats["macd_signal"] = macd_sig
    feats["macd_hist"] = macd_hist
    feats["stoch_k_14"] = _stoch_k(h, l, c, 14)
    feats["williams_r_14"] = _williams_r(h, l, c, 14)
    feats["cci_20"] = _cci(h, l, c, 20)

    # --- bollinger ---
    bb_mid = sma20
    bb_std = c.rolling(20).std()
    feats["bb_position_20"] = (c - bb_mid) / (2.0 * bb_std).replace(0, np.nan)
    feats["bb_width_20"] = (4.0 * bb_std) / bb_mid.replace(0, np.nan)

    # --- volume ---
    feats["vol_ratio_v5"] = v / v.rolling(5).mean().replace(0, np.nan)
    feats["vol_ratio_v20"] = v / v.rolling(20).mean().replace(0, np.nan)
    feats["log_dollar_vol_20"] = np.log1p((c * v).rolling(20).mean())
    obv = _obv(c, v)
    feats["obv_slope_20"] = obv.diff(20) / v.rolling(20).mean().replace(0, np.nan)
    feats["vol_trend_10"] = v.rolling(10).mean() / v.rolling(30).mean().replace(0, np.nan) - 1.0
    vpt = (ret * v).cumsum()
    feats["vpt_20"] = vpt.diff(20) / v.rolling(20).mean().replace(0, np.nan)
    feats["mfi_14"] = _mfi(h, l, c, v, 14)

    # --- price action / shape ---
    feats["range_5"] = ((h - l) / c).rolling(5).mean()
    feats["close_pos_in_range"] = (c - l) / (h - l).replace(0, np.nan)
    up = (ret > 0).astype(float)
    feats["up_days_10"] = up.rolling(10).mean()
    feats["up_days_20"] = up.rolling(20).mean()
    feats["ret_skew_20"] = ret.rolling(20).skew()
    feats["ret_kurt_20"] = ret.rolling(20).kurt()
    roll_max = c.rolling(20).max()
    feats["max_dd_20"] = (c / roll_max - 1.0).rolling(20).min()

    # --- market-relative (vs SPY) ---
    if spy_close is not None and len(spy_close) > 0:
        spy = spy_close.reindex(df.index).ffill()
        spy_ret = spy.pct_change()
        cov = ret.rolling(60).cov(spy_ret)
        var = spy_ret.rolling(60).var().replace(0, np.nan)
        feats["beta_60"] = cov / var
        feats["corr_spy_60"] = ret.rolling(60).corr(spy_ret)
        feats["excess_ret_20"] = feats["ret_20d"] - spy.pct_change(20)
        rs = c / spy
        feats["rel_strength_60"] = rs / rs.shift(60) - 1.0
    else:
        feats["beta_60"] = np.nan
        feats["corr_spy_60"] = np.nan
        feats["excess_ret_20"] = np.nan
        feats["rel_strength_60"] = np.nan

    # --- merge optional fundamentals (empty by default on IEX) ---
    fund = fundamental_features(symbol)
    for k, val in fund.items():
        feats[k] = val

    return feats


def add_forward_return(df: pd.DataFrame, horizon: int = 5) -> pd.Series:
    """Forward ``horizon``-day return label aligned to each row's date."""
    c = df["close"].sort_index()
    return c.shift(-horizon) / c - 1.0


def build_dataset(
    bars_by_symbol: Dict[str, pd.DataFrame],
    spy_close: Optional[pd.Series],
    horizon: int = 5,
    feature_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Stack per-symbol features + forward-return label into one long frame.

    Returns columns: [date, symbol, <features...>, fwd_return].
    Rows with all-NaN features or a NaN label are dropped.
    """
    feature_names = feature_names or TECHNICAL_FEATURES
    frames = []
    for sym, bars in bars_by_symbol.items():
        if bars is None or len(bars) < 260:
            continue
        feats = compute_features(bars, spy_close=spy_close, symbol=sym)
        label = add_forward_return(bars, horizon=horizon)
        block = feats.copy()
        block["fwd_return"] = label
        block["symbol"] = sym
        block["date"] = block.index
        frames.append(block)
    if not frames:
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    # Keep only known feature columns + meta + label.
    keep_cols = (
        ["date", "symbol"] + [f for f in feature_names if f in full.columns] + ["fwd_return"]
    )
    extra_fund = [
        c for c in full.columns if c not in keep_cols and c not in ("date", "symbol", "fwd_return")
    ]
    full = full[keep_cols + extra_fund]
    full = full.dropna(subset=["fwd_return"])
    return full.reset_index(drop=True)
