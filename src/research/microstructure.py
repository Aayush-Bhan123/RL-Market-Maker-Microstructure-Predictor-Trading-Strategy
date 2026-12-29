"""
1-minute microstructure features, and the rules that the RL market makers are compared with.

run_microstructure_pivot.py writes the features; the RL scripts in scripts/research read them.
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FEATURE_CSV = REPO / "reports" / "microstructure_features_1min.csv"
FEATURE_COLS = [
    "ret_1m", "mom_3", "mom_10", "vol_15", "vol_60", "volume_imbalance_20",
    "ofi_1", "ofi_20", "spread_proxy", "mid_change_1m", "vwap_dist",
]  # fmt: skip

SESSION_START = "09:30"
SESSION_END = "15:55"

# Rule baselines
TRADE_COST_BPS = 1.0
MOM_THRESHOLD = 0.0003
OFI_THRESHOLD = 0.08

# Symmetric market maker
MM_INV_MAX = 8.0
MM_BASE_HALF_WIDTH_BPS = 3.0
MM_VOL_MULT = 0.60
MM_INV_PENALTY = 0.00008
MM_ADVERSE_PENALTY = 0.70


# ---------------------------------------------------------------- features
def load_1min(symbol: str) -> pd.DataFrame:
    path = REPO / "data" / f"{symbol}_1min.csv.gz"
    df = pd.read_csv(
        path,
        compression="gzip",
        usecols=["date", "open", "high", "low", "close", "volume", "symbol"],
    )
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset="date", keep="last")

    t = df["date"].dt.time.astype(str)
    df = df[(t >= SESSION_START) & (t <= SESSION_END)].copy()

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["mid"] = (out["high"] + out["low"]) / 2.0
    out["ret_1m"] = out["close"].pct_change().fillna(0.0)

    # Returns / momentum
    out["mom_3"] = out["ret_1m"].rolling(3, min_periods=1).sum()
    out["mom_10"] = out["ret_1m"].rolling(10, min_periods=1).sum()

    # Rolling volatility
    out["vol_15"] = out["ret_1m"].rolling(15, min_periods=5).std(ddof=1).fillna(0.0)
    out["vol_60"] = out["ret_1m"].rolling(60, min_periods=10).std(ddof=1).fillna(0.0)

    # Volume imbalance (up/down volume pressure)
    delta = out["close"].diff().fillna(0.0)
    up_vol = out["volume"].where(delta > 0, 0.0)
    down_vol = out["volume"].where(delta < 0, 0.0)
    uv = up_vol.rolling(20, min_periods=5).sum()
    dv = down_vol.rolling(20, min_periods=5).sum()
    out["volume_imbalance_20"] = (uv - dv) / (uv + dv + 1e-9)

    # Volume-weighted order-flow proxy using signed notional pressure.
    sign = np.sign(delta)
    dollar_volume = out["close"] * out["volume"]
    signed_notional = sign * dollar_volume
    out["ofi_1"] = signed_notional / (dollar_volume.rolling(20, min_periods=5).mean() + 1e-9)
    out["ofi_20"] = signed_notional.rolling(20, min_periods=5).sum() / (
        dollar_volume.rolling(20, min_periods=5).sum() + 1e-9
    )

    # Spread / mid-price changes (bar-level proxy)
    out["spread_proxy"] = (out["high"] - out["low"]) / out["close"].replace(0, np.nan)
    out["spread_proxy"] = out["spread_proxy"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["mid_change_1m"] = out["mid"].pct_change().fillna(0.0)

    # VWAP distance (proxy from rolling bar VWAP)
    roll_pv = (out["close"] * out["volume"]).rolling(20, min_periods=5).sum()
    roll_v = out["volume"].rolling(20, min_periods=5).sum()
    out["vwap_20"] = roll_pv / (roll_v + 1e-9)
    out["vwap_dist"] = (out["close"] - out["vwap_20"]) / out["vwap_20"].replace(0, np.nan)
    out["vwap_dist"] = out["vwap_dist"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Short-horizon targets (5-minute horizon)
    out["fwd_ret_5m"] = out["close"].shift(-5) / out["close"] - 1.0
    out["target_up_5m"] = (out["fwd_ret_5m"] > 0).astype(int)

    out = out.dropna().reset_index(drop=True)
    return out


def load_features() -> pd.DataFrame:
    """The features written by run_microstructure_pivot.py, by symbol and time"""
    if not FEATURE_CSV.exists():
        raise FileNotFoundError(
            f"Missing {FEATURE_CSV}. Run scripts/research/run_microstructure_pivot.py first."
        )
    df = pd.read_csv(FEATURE_CSV, parse_dates=["date"])
    missing = [column for column in FEATURE_COLS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def split_by_symbol(df: pd.DataFrame, min_rows: int = 128) -> Dict[str, pd.DataFrame]:
    """One frame per symbol, leaving out symbols with fewer than min_rows bars"""
    frames = {
        symbol: g.sort_values("date").reset_index(drop=True) for symbol, g in df.groupby("symbol")
    }
    return {symbol: frame for symbol, frame in frames.items() if len(frame) >= min_rows}


# ---------------------------------------------------------------- statistics
def annualized_sharpe(ret: pd.Series, bars_per_year: int = 98_280) -> float:
    ret = ret.dropna()
    if len(ret) < 2:
        return 0.0
    std = ret.std(ddof=1)
    if std == 0:
        return 0.0
    return float(np.sqrt(bars_per_year) * ret.mean() / std)


def max_drawdown(pnl: pd.Series) -> float:
    eq = pnl.cumsum()
    dd = eq - eq.cummax()
    return float(dd.min()) if len(dd) else 0.0


def summarize_baseline(pnl: pd.Series, name: str, symbol: str, extras: Dict = None) -> Dict:
    extras = extras or {}
    out = {
        "symbol": symbol,
        "baseline": name,
        "n_bars": int(len(pnl)),
        "total_pnl": float(pnl.sum()),
        "sharpe": float(annualized_sharpe(pnl)),
        "max_drawdown": float(max_drawdown(pnl)),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else 0.0,
    }
    out.update(extras)
    return out


def aggregate_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    return (
        summary_df.groupby("baseline", as_index=False)
        .agg(
            symbols=("symbol", "nunique"),
            mean_total_pnl=("total_pnl", "mean"),
            median_total_pnl=("total_pnl", "median"),
            mean_sharpe=("sharpe", "mean"),
            median_sharpe=("sharpe", "median"),
            mean_max_drawdown=("max_drawdown", "mean"),
            mean_win_rate=("win_rate", "mean"),
        )
        .sort_values("mean_sharpe", ascending=False)
    )


# ---------------------------------------------------------------- baselines
def run_always_flat(df_test: pd.DataFrame) -> pd.Series:
    return pd.Series(0.0, index=df_test.index)


def run_momentum_rule(df_test: pd.DataFrame, cost_bps: float = TRADE_COST_BPS) -> pd.Series:
    signal = np.where(
        df_test["mom_3"] > MOM_THRESHOLD,
        1.0,
        np.where(df_test["mom_3"] < -MOM_THRESHOLD, -1.0, 0.0),
    )
    pos = pd.Series(signal, index=df_test.index).shift(1).fillna(0.0)
    gross = pos * df_test["ret_1m"]
    turns = pos.diff().abs().fillna(pos.abs())
    cost = turns * (cost_bps / 10000.0)
    return gross - cost


def run_ofi_rule(df_test: pd.DataFrame, cost_bps: float = TRADE_COST_BPS) -> pd.Series:
    signal = np.where(
        df_test["ofi_20"] > OFI_THRESHOLD,
        1.0,
        np.where(df_test["ofi_20"] < -OFI_THRESHOLD, -1.0, 0.0),
    )
    pos = pd.Series(signal, index=df_test.index).shift(1).fillna(0.0)
    gross = pos * df_test["ret_1m"]
    turns = pos.diff().abs().fillna(pos.abs())
    cost = turns * (cost_bps / 10000.0)
    return gross - cost


def run_symmetric_mm(
    df_test: pd.DataFrame, transaction_cost_bps: float = 0.0, slippage_bps: float = 0.0
) -> pd.DataFrame:
    """
    Approximate bar-based MM simulation.

    Action (fixed baseline): symmetric quote width + fixed unit size.
    Reward proxy each bar:
      reward_t = delta_equity_t - inv_penalty*inv_t^2 - adverse_penalty*adverse_t
    """
    inv = 0.0
    cash = 0.0

    records = []

    for i in range(1, len(df_test)):
        prev = df_test.iloc[i - 1]
        cur = df_test.iloc[i]

        mid_prev = float(prev["mid"])
        mid_cur = float(cur["mid"])

        base_half = mid_prev * (MM_BASE_HALF_WIDTH_BPS / 10000.0)
        dyn_half = mid_prev * (
            0.50 * float(prev["spread_proxy"]) + MM_VOL_MULT * float(prev["vol_15"])
        )
        half_width = max(base_half, dyn_half)

        bid = mid_prev - half_width
        ask = mid_prev + half_width

        # Inventory-aware size reduction near limit
        size = max(0.2, 1.0 - abs(inv) / MM_INV_MAX)

        buy_fill = float(cur["low"]) <= bid
        sell_fill = float(cur["high"]) >= ask
        adverse = 0.0

        if buy_fill:
            paid = bid * (1.0 + slippage_bps / 10000.0) * size
            inv += size
            cash -= paid + paid * (transaction_cost_bps / 10000.0)
            adverse += max(0.0, bid - float(cur["close"])) * size

        if sell_fill:
            received = ask * (1.0 - slippage_bps / 10000.0) * size
            inv -= size
            cash += received - received * (transaction_cost_bps / 10000.0)
            adverse += max(0.0, float(cur["close"]) - ask) * size

        equity_prev = cash + inv * mid_prev
        equity_cur = cash + inv * mid_cur
        delta_equity = equity_cur - equity_prev

        inv_penalty = MM_INV_PENALTY * (inv**2)
        adverse_penalty = MM_ADVERSE_PENALTY * adverse
        reward = delta_equity - inv_penalty - adverse_penalty

        # Normalized by notional so this can be compared with return-like pnl
        pnl_norm = delta_equity / max(mid_prev, 1e-9)

        records.append(
            {
                "idx": int(cur.name),
                "pnl": pnl_norm,
                "reward": reward,
                "inventory": inv,
                "half_width": half_width,
                "buy_fill": int(buy_fill),
                "sell_fill": int(sell_fill),
            }
        )

    rec = pd.DataFrame(records)
    if rec.empty:
        rec = pd.DataFrame(
            columns=["idx", "pnl", "reward", "inventory", "half_width", "buy_fill", "sell_fill"]
        )
    return rec


def run_baselines(test: pd.DataFrame, symbol: str) -> Tuple[list, pd.DataFrame]:
    """Every baseline on one symbol: summary rows, and the P&L of each bar"""
    quotes = run_symmetric_mm(test)
    pnl = {
        "always_flat": run_always_flat(test),
        "momentum_rule": run_momentum_rule(test),
        "ofi_threshold_rule": run_ofi_rule(test),
        "symmetric_market_maker": quotes["pnl"].astype(float),
    }
    quoting = {}
    if not quotes.empty:
        quoting = {
            "avg_abs_inventory": float(quotes["inventory"].abs().mean()),
            "mean_half_width": float(quotes["half_width"].mean()),
            "mean_reward": float(quotes["reward"].mean()),
            "fill_rate": float((quotes["buy_fill"] + quotes["sell_fill"]).mean()),
        }
    rows = [
        summarize_baseline(p, name, symbol, quoting if name == "symmetric_market_maker" else None)
        for name, p in pnl.items()
    ]
    bars = [
        pd.DataFrame(
            {"symbol": symbol, "baseline": name, "idx": np.arange(len(p)), "pnl": p.values}
        )
        for name, p in pnl.items()
    ]
    return rows, pd.concat(bars, ignore_index=True)
