#!/usr/bin/env python3
"""
Microstructure Pivot Runner (1min bars)

Goal shift:
  from pair cointegration search
  to short-horizon pressure/price prediction + market-making controls.

What this script does:
1) Build a 1min microstructure feature pipeline
2) Create short-horizon target labels
3) Backtest simple baselines:
   - always-flat
   - momentum rule
    - volume-weighted flow threshold rule
   - symmetric market maker
4) Export reports for the RL-pivot story
"""

import os
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "reports")
os.makedirs(OUT_DIR, exist_ok=True)

SYMBOLS = ["AAPL", "BAC", "CVX", "IVV", "JPM", "KO", "MSFT", "PEP", "QQQ", "SPY", "XOM"]

TRAIN_FRAC = 0.60

# Baseline params
TRADE_COST_BPS = 1.0
MOM_THRESHOLD = 0.0003
OFI_THRESHOLD = 0.08

# Symmetric MM params
MM_INV_MAX = 8.0
MM_BASE_HALF_WIDTH_BPS = 3.0
MM_VOL_MULT = 0.60
MM_INV_PENALTY = 0.00008
MM_ADVERSE_PENALTY = 0.70

SESSION_START = "09:30"
SESSION_END = "15:55"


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


def load_1min(symbol: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{symbol}_1min.csv.gz")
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


def run_symmetric_mm(df_test: pd.DataFrame) -> pd.DataFrame:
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

        spread_capture = 0.0
        adverse = 0.0

        if buy_fill:
            inv += size
            cash -= bid * size
            spread_capture += (mid_cur - bid) * size
            adverse += max(0.0, bid - float(cur["close"])) * size

        if sell_fill:
            inv -= size
            cash += ask * size
            spread_capture += (ask - mid_cur) * size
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


def run_symbol(symbol: str):
    raw = load_1min(symbol)
    feat = build_features(raw)
    split = int(len(feat) * TRAIN_FRAC)

    train = feat.iloc[:split].copy()
    test = feat.iloc[split:].copy().reset_index(drop=True)

    # Baseline returns on test only
    pnl_flat = run_always_flat(test)
    pnl_mom = run_momentum_rule(test)
    pnl_ofi = run_ofi_rule(test)

    mm_df = run_symmetric_mm(test)
    pnl_mm = mm_df["pnl"] if not mm_df.empty else pd.Series(dtype=float)

    rows = [
        summarize_baseline(pnl_flat, "always_flat", symbol),
        summarize_baseline(pnl_mom, "momentum_rule", symbol),
        summarize_baseline(pnl_ofi, "ofi_threshold_rule", symbol),
        summarize_baseline(
            pnl_mm,
            "symmetric_market_maker",
            symbol,
            extras={
                "avg_abs_inventory": float(mm_df["inventory"].abs().mean())
                if not mm_df.empty
                else 0.0,
                "mean_half_width": float(mm_df["half_width"].mean()) if not mm_df.empty else 0.0,
                "mean_reward": float(mm_df["reward"].mean()) if not mm_df.empty else 0.0,
                "fill_rate": float((mm_df["buy_fill"] + mm_df["sell_fill"]).mean())
                if not mm_df.empty
                else 0.0,
            },
        ),
    ]

    test_baseline_pnl = pd.DataFrame(
        {
            "symbol": symbol,
            "baseline": "always_flat",
            "idx": np.arange(len(pnl_flat)),
            "pnl": pnl_flat.values,
        }
    )
    for name, pnl in [
        ("momentum_rule", pnl_mom),
        ("ofi_threshold_rule", pnl_ofi),
        ("symmetric_market_maker", pnl_mm),
    ]:
        test_baseline_pnl = pd.concat(
            [
                test_baseline_pnl,
                pd.DataFrame(
                    {
                        "symbol": symbol,
                        "baseline": name,
                        "idx": np.arange(len(pnl)),
                        "pnl": pnl.values,
                    }
                ),
            ],
            ignore_index=True,
        )

    return train, test, rows, test_baseline_pnl


def aggregate_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    agg = (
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
    return agg


def plot_results(agg_df: pd.DataFrame, pnl_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    # 1) mean sharpe by baseline
    ax = axes[0]
    colors = ["#455A64", "#1E88E5", "#00897B", "#F4511E"]
    ax.bar(agg_df["baseline"], agg_df["mean_sharpe"], color=colors[: len(agg_df)])
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("1min Baselines: Mean Sharpe Across Symbols")
    ax.set_ylabel("Mean annualized Sharpe")
    ax.tick_params(axis="x", rotation=20)

    # 2) aggregate equity by baseline
    ax = axes[1]
    for baseline in sorted(pnl_df["baseline"].unique()):
        sub = pnl_df[pnl_df["baseline"] == baseline].copy()
        grp = sub.groupby("idx", as_index=True)["pnl"].mean().cumsum()
        ax.plot(grp.index, grp.values, label=baseline, lw=1.7)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("1min Baselines: Average Equity Curve")
    ax.set_xlabel("Test bar index")
    ax.set_ylabel("Mean cumulative pnl")
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, "microstructure_baselines_1min.png")
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    print("=" * 72)
    print("Microstructure pivot run (1min): feature pipeline + baseline backtests")
    print("=" * 72)

    train_frames: List[pd.DataFrame] = []
    test_frames: List[pd.DataFrame] = []
    summary_rows: List[Dict] = []
    pnl_rows: List[pd.DataFrame] = []

    for sym in SYMBOLS:
        try:
            train_df, test_df, rows, pnl_df = run_symbol(sym)
            train_df = train_df.copy()
            test_df = test_df.copy()
            train_df["split"] = "train"
            test_df["split"] = "test"

            train_frames.append(train_df)
            test_frames.append(test_df)
            summary_rows.extend(rows)
            pnl_rows.append(pnl_df)

            print(
                f"{sym:<5} bars={len(train_df) + len(test_df):>5} "
                f"train={len(train_df):>5} test={len(test_df):>5}"
            )
        except Exception as exc:
            print(f"WARN: skipping {sym}: {exc}")

    if not summary_rows:
        raise RuntimeError("No symbols were processed successfully.")

    feature_df = pd.concat(train_frames + test_frames, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    agg_df = aggregate_summary(summary_df)
    pnl_df = pd.concat(pnl_rows, ignore_index=True)

    feature_path = os.path.join(OUT_DIR, "microstructure_features_1min.csv")
    summary_path = os.path.join(OUT_DIR, "microstructure_baselines_1min_by_symbol.csv")
    agg_path = os.path.join(OUT_DIR, "microstructure_baselines_1min_summary.csv")
    pnl_path = os.path.join(OUT_DIR, "microstructure_baselines_1min_pnl.csv")

    feature_cols = [
        "symbol",
        "date",
        "split",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "mid",
        "ret_1m",
        "mom_3",
        "mom_10",
        "vol_15",
        "vol_60",
        "volume_imbalance_20",
        "ofi_1",
        "ofi_20",
        "spread_proxy",
        "mid_change_1m",
        "vwap_20",
        "vwap_dist",
        "fwd_ret_5m",
        "target_up_5m",
    ]
    feature_df[feature_cols].to_csv(feature_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    agg_df.to_csv(agg_path, index=False)
    pnl_df.to_csv(pnl_path, index=False)

    chart_path = plot_results(agg_df, pnl_df)

    print("\nSaved reports:")
    print(f"  - {feature_path}")
    print(f"  - {summary_path}")
    print(f"  - {agg_path}")
    print(f"  - {pnl_path}")
    print(f"  - {chart_path}")

    print("\n=== Baseline Summary (mean across symbols) ===")
    print(agg_df.to_string(index=False))


if __name__ == "__main__":
    main()
