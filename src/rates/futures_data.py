"""
Futures market-data loader for the local globex 1-minute bars.

Reads data/futures_bars/{SYMBOL}_1min.parquet (ES/MES/MNQ/NQ) produced from the
tick scrape. Bars are session-aware: `session_day` is the trading date and
`sess_min` is minutes into the globex session. Returns OHLCV + trade count so
the passive-fill MM backtest can model resting-order fills against bar ranges.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# CME dollar value per 1.00 index point.
POINT_VALUE = {
    "ES": 50.0,
    "MES": 5.0,
    "NQ": 20.0,
    "MNQ": 2.0,
}

# Index-point tick sizes.
TICK_SIZE = {
    "ES": 0.25,
    "MES": 0.25,
    "NQ": 0.25,
    "MNQ": 0.25,
}

_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "futures_bars"


@dataclass
class FuturesSeries:
    symbol: str
    point_value: float
    tick_size: float
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    n_trades: np.ndarray
    bar_et: pd.Series
    session_day: pd.Series

    def __len__(self) -> int:
        return len(self.close)


def _rth_mask(df: pd.DataFrame) -> pd.Series:
    """Regular US cash-session hours (09:30-16:00 ET) from the bar timestamp."""
    ts = pd.to_datetime(df["bar_et"])
    minutes = ts.dt.hour * 60 + ts.dt.minute
    return (minutes >= 9 * 60 + 30) & (minutes <= 16 * 60)


def load_futures(
    symbol: str,
    rth_only: bool = True,
    start: Optional[str] = None,
    end: Optional[str] = None,
    max_bars: Optional[int] = None,
    data_dir: Optional[Path] = None,
) -> FuturesSeries:
    """
    Load a symbol's 1-minute bars as a FuturesSeries.

    rth_only: keep only 09:30-16:00 ET bars (cleaner MM microstructure).
    start/end: inclusive session_day filters, 'YYYY-MM-DD'.
    max_bars: cap the number of bars (most recent kept) for quick runs.
    """
    sym = symbol.upper()
    directory = data_dir or _DATA_DIR
    path = directory / f"{sym}_1min.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No futures bars for {sym} at {path}")

    df = pd.read_parquet(path)
    df = df.sort_values("bar_et").reset_index(drop=True)

    if start is not None:
        df = df[df["session_day"] >= start]
    if end is not None:
        df = df[df["session_day"] <= end]
    if rth_only:
        df = df[_rth_mask(df)]

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if max_bars is not None and len(df) > max_bars:
        df = df.iloc[-max_bars:].reset_index(drop=True)

    return FuturesSeries(
        symbol=sym,
        point_value=POINT_VALUE.get(sym, 1.0),
        tick_size=TICK_SIZE.get(sym, 0.25),
        open=df["open"].to_numpy(dtype=float),
        high=df["high"].to_numpy(dtype=float),
        low=df["low"].to_numpy(dtype=float),
        close=df["close"].to_numpy(dtype=float),
        volume=df["volume"].to_numpy(dtype=float),
        n_trades=df["n_trades"].to_numpy(dtype=float),
        bar_et=pd.to_datetime(df["bar_et"]).reset_index(drop=True),
        session_day=df["session_day"].reset_index(drop=True),
    )


def available_symbols(data_dir: Optional[Path] = None) -> list[str]:
    directory = data_dir or _DATA_DIR
    if not directory.exists():
        return []
    return sorted(p.stem.replace("_1min", "") for p in directory.glob("*_1min.parquet"))
