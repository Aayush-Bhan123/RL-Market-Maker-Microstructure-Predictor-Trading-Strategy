#!/usr/bin/env python3
"""Cross-sectional ML factor model (Tier-3 #8).

Trains a gradient-boosted-tree model (XGBoost) on 50+ technical factors to
predict each stock's forward 5-day return, then ranks the universe into
deciles: go LONG the top decile, SHORT the bottom decile, rebalance
weekly. This is the classic multi-factor quant approach, adapted to the
data we have (technical factors from the IEX feed; fundamentals are a
documented plug-in slot in ``src/features/factor_features.py``).

Modes
-----
    train   Fetch history, build dataset, fit model, evaluate on a holdout
            (rank-IC + long/short decile spread), save the model artifact.
    signal  Load the model, score today's universe, print the long/short
            book; with --trade, rebalance the live paper book (Mondays).

Quick start
-----------
    source .venv/bin/activate
    python3 scripts/factor_model.py --mode train --history-days 600
    python3 scripts/factor_model.py --mode signal
    python3 scripts/factor_model.py --mode signal --trade --force
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time as _time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features.factor_features import (
    TECHNICAL_FEATURES,
    build_dataset,
    compute_features,
)
from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient

ET = "America/New_York"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "factor_model.json")
META_PATH = os.path.join(MODEL_DIR, "factor_model_meta.json")
STATE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "strategy_state")
STATE_PATH = os.path.join(STATE_DIR, "factor_positions.json")
REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")

# Liquid, diversified single-name universe for cross-sectional ranking.
FACTOR_UNIVERSE: List[str] = [
    # Tech
    "AAPL", "MSFT", "NVDA", "AMD", "GOOGL", "META", "AMZN", "NFLX", "CRM",
    "ADBE", "ORCL", "INTC", "QCOM", "TXN", "AVGO", "CSCO", "IBM",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "V", "MA", "SCHW", "BLK",
    # Healthcare
    "JNJ", "PFE", "MRK", "ABBV", "UNH", "CVS", "AMGN", "GILD", "BMY",
    # Consumer
    "WMT", "TGT", "COST", "HD", "MCD", "KO", "PEP", "PG", "NKE", "SBUX",
    # Energy / Industrial
    "XOM", "CVX", "COP", "CAT", "DE", "BA", "GE", "HON", "UPS", "UNP",
    # Other mega-cap / high-beta
    "TSLA", "DIS", "PYPL", "UBER", "COIN", "PLTR",
]  # fmt: skip


# ----------------------------------------------------------------- data
def _build_client() -> AlpacaRestClient:
    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed=os.environ.get("ALPACA_FEED", "iex"),
    )
    return AlpacaRestClient(cfg)


def _to_ohlcv(bars: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Normalize a fetch_recent_bars frame to an OHLCV frame indexed by ts."""
    if bars is None or "close" not in bars:
        return None
    need = {"open", "high", "low", "close", "volume", "timestamp"}
    if not need.issubset(set(bars.columns)):
        return None
    df = bars[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    df = df.set_index("timestamp").sort_index()
    return df


def fetch_universe_bars(
    client: AlpacaRestClient,
    universe: List[str],
    history_days: int,
) -> Tuple[Dict[str, pd.DataFrame], Optional[pd.Series]]:
    bars_by_symbol: Dict[str, pd.DataFrame] = {}
    print(f"Fetching {history_days}d daily bars for {len(universe)} symbols + SPY...")
    for i, sym in enumerate(universe, 1):
        try:
            raw = client.fetch_recent_bars(sym, limit=history_days, timeframe="1Day")
        except Exception as exc:
            print(f"  [{i:>2}/{len(universe)}] {sym}: fetch failed ({exc})")
            continue
        df = _to_ohlcv(raw)
        if df is not None and len(df) >= 260:
            bars_by_symbol[sym] = df
        else:
            print(f"  [{i:>2}/{len(universe)}] {sym}: insufficient bars")
    # SPY for market-relative factors.
    try:
        spy_raw = client.fetch_recent_bars("SPY", limit=history_days, timeframe="1Day")
        spy_df = _to_ohlcv(spy_raw)
        spy_close = spy_df["close"] if spy_df is not None else None
    except Exception:
        spy_close = None
    print(f"  Got {len(bars_by_symbol)} usable symbols.")
    return bars_by_symbol, spy_close


# ----------------------------------------------------------------- metrics
def rank_ic(pred: np.ndarray, actual: np.ndarray) -> float:
    """Spearman rank correlation (information coefficient)."""
    if len(pred) < 5:
        return float("nan")
    pr = pd.Series(pred).rank()
    ar = pd.Series(actual).rank()
    return float(pr.corr(ar))


def xsection_normalize(
    df: pd.DataFrame,
    feature_cols: List[str],
    normalize_label: bool = True,
) -> pd.DataFrame:
    """Rank-normalize features within each date and demean the label per date.

    Multi-factor models predict RELATIVE (cross-sectional) returns, not
    absolute ones: on each date we rank every name's factor values into
    [-0.5, 0.5] and subtract the day's mean forward return from the label.
    This strips out market beta so the model learns what makes a name
    out/under-perform its peers -- exactly what a long/short decile book
    trades.
    """
    df = df.copy()

    def _rank_norm(group: pd.DataFrame) -> pd.DataFrame:
        for c in feature_cols:
            r = group[c].rank(pct=True)  # 0..1, NaNs -> NaN
            group[c] = (r - 0.5).fillna(0.0)  # center; missing -> median
        return group

    df = df.groupby("date", group_keys=False).apply(_rank_norm)
    if normalize_label and "fwd_return" in df.columns:
        df["fwd_return"] = df.groupby("date")["fwd_return"].transform(lambda s: s - s.mean())
    return df


def mean_ic_per_date(
    df: pd.DataFrame, pred_col: str, label_col: str = "fwd_return"
) -> Dict[str, float]:
    """Average per-date rank IC + information ratio (the proper quant metric).

    Pooling all dates together inflates IC; the honest measure is the mean
    of each day's cross-sectional rank correlation, plus its consistency
    (IC IR = mean / std).
    """
    ics = []
    for _, grp in df.groupby("date"):
        if len(grp) < 8:
            continue
        ic = rank_ic(grp[pred_col].values, grp[label_col].values)
        if not np.isnan(ic):
            ics.append(ic)
    if not ics:
        return {"ic": float("nan"), "ic_ir": float("nan"), "n": 0}
    arr = np.array(ics)
    mean = float(arr.mean())
    std = float(arr.std()) or 1e-9
    return {"ic": mean, "ic_ir": float(mean / std), "n": len(ics)}


def decile_spread(
    df: pd.DataFrame, pred_col: str, label_col: str = "fwd_return"
) -> Dict[str, float]:
    """Per-date top-minus-bottom decile spread on realized forward returns."""
    spread_daily, long_daily, short_daily = [], [], []
    for _, grp in df.groupby("date"):
        if len(grp) < 10:
            continue
        g = grp.sort_values(pred_col)
        n = max(1, len(g) // 10)
        bottom = g.head(n)[label_col].mean()
        top = g.tail(n)[label_col].mean()
        spread_daily.append(top - bottom)
        long_daily.append(top)  # long top decile
        short_daily.append(-bottom)  # short bottom decile (profit = -ret)
    if not spread_daily:
        return {
            "mean": float("nan"),
            "sharpe": float("nan"),
            "hit_rate": float("nan"),
            "long_leg": float("nan"),
            "short_leg": float("nan"),
            "n": 0,
        }
    arr = np.array(spread_daily)
    mean = float(arr.mean())
    std = float(arr.std()) or 1e-9
    sharpe = float(mean / std * np.sqrt(52))
    hit = float((arr > 0).mean())
    return {
        "mean": mean,
        "sharpe": sharpe,
        "hit_rate": hit,
        "long_leg": float(np.mean(long_daily)),
        "short_leg": float(np.mean(short_daily)),
        "n": len(spread_daily),
    }


# ----------------------------------------------------------------- train
def train(args: argparse.Namespace) -> int:
    import xgboost as xgb

    client = _build_client()
    bars, spy_close = fetch_universe_bars(client, FACTOR_UNIVERSE, args.history_days)
    if len(bars) < 10:
        print("Not enough symbols to train. Aborting.")
        return 1

    print(f"Building dataset (horizon={args.horizon}d)...")
    data = build_dataset(bars, spy_close, horizon=args.horizon)
    if data.empty:
        print("Empty dataset. Aborting.")
        return 1
    feature_cols = [c for c in data.columns if c not in ("date", "symbol", "fwd_return")]
    print(
        f"  Dataset: {len(data):,} rows | {len(feature_cols)} features | "
        f"{data['symbol'].nunique()} symbols | "
        f"{data['date'].min().date()} -> {data['date'].max().date()}"
    )
    # Cross-sectional normalization: rank features per date + demean the
    # label per date so the model predicts market-NEUTRAL relative returns.
    data = xsection_normalize(data, feature_cols, normalize_label=True)
    # Time-ordered split (no shuffling — avoid lookahead).
    data = data.sort_values("date").reset_index(drop=True)
    split_date = data["date"].quantile(1.0 - args.test_frac)
    train_df = data[data["date"] <= split_date]
    test_df = data[data["date"] > split_date]
    print(
        f"  Train: {len(train_df):,} rows (<= {pd.Timestamp(split_date).date()}) | "
        f"Test: {len(test_df):,} rows"
    )

    X_train = train_df[feature_cols].astype(float).values
    y_train = train_df["fwd_return"].astype(float).values
    X_test = test_df[feature_cols].astype(float).values
    y_test = test_df["fwd_return"].astype(float).values

    model = xgb.XGBRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=1.0,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    print("Training XGBoost...")
    model.fit(X_train, y_train)

    # --- evaluate on holdout ---
    test_df = test_df.copy()
    test_df["pred"] = model.predict(X_test)
    ic_stats = mean_ic_per_date(test_df, "pred")
    spread = decile_spread(test_df, "pred")
    print("\n=== Holdout evaluation (per-date, market-neutral) ===")
    print(
        f"  Mean daily IC:       {ic_stats['ic']:+.4f}  (IR {ic_stats['ic_ir']:+.2f}, {ic_stats['n']} days)"
    )
    print(
        f"  Decile spread/day:   {spread['mean'] * 100:+.3f}%  (top-minus-bottom, {args.horizon}d fwd)"
    )
    print(f"    long leg/day:      {spread['long_leg'] * 100:+.3f}%")
    print(f"    short leg/day:     {spread['short_leg'] * 100:+.3f}%")
    print(f"  Spread Sharpe (ann): {spread['sharpe']:.2f}")
    print(
        f"  Hit rate:            {spread['hit_rate'] * 100:.1f}%  over {spread['n']} rebalance days"
    )
    ic = ic_stats["ic"]

    # --- feature importances ---
    importances = sorted(
        zip(feature_cols, model.feature_importances_),
        key=lambda x: -x[1],
    )
    print("\n=== Top 15 features ===")
    for name, imp in importances[:15]:
        print(f"  {name:<22} {imp:.4f}")

    # --- persist ---
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_model(MODEL_PATH)
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "horizon": args.horizon,
        "history_days": args.history_days,
        "feature_cols": feature_cols,
        "universe": FACTOR_UNIVERSE,
        "rank_ic": ic,
        "decile_spread_mean": spread["mean"],
        "decile_spread_sharpe": spread["sharpe"],
        "hit_rate": spread["hit_rate"],
        "n_rows": int(len(data)),
        "top_features": importances[:15],
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"\nSaved model -> {os.path.relpath(MODEL_PATH)}")
    print(f"Saved meta  -> {os.path.relpath(META_PATH)}")
    return 0


# ----------------------------------------------------------------- signal
def _load_model_and_meta():
    import xgboost as xgb

    if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
        print("No trained model found. Run: python3 scripts/factor_model.py --mode train")
        return None, None
    model = xgb.XGBRegressor()
    model.load_model(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return model, meta


def _score_latest(client, model, meta) -> pd.DataFrame:
    """Compute today's prediction for every symbol in the universe.

    Features are rank-normalized ACROSS the current cross-section (the same
    transform used in training) so predictions are market-neutral ranks.
    """
    universe = meta.get("universe", FACTOR_UNIVERSE)
    feature_cols = meta["feature_cols"]
    history = max(300, meta.get("history_days", 600) // 2)
    bars, spy_close = fetch_universe_bars(client, universe, history)
    rows = []
    prices = {}
    for sym, df in bars.items():
        feats = compute_features(df, spy_close=spy_close, symbol=sym)
        last = feats.iloc[-1]
        rows.append({"symbol": sym, **{c: last.get(c, np.nan) for c in feature_cols}})
        prices[sym] = float(df["close"].iloc[-1])
    if not rows:
        return pd.DataFrame()
    cross = pd.DataFrame(rows).set_index("symbol")
    # Rank-normalize each feature across the cross-section -> [-0.5, 0.5].
    for c in feature_cols:
        cross[c] = (cross[c].rank(pct=True) - 0.5).fillna(0.0)
    preds = model.predict(cross[feature_cols].astype(float).values)
    out = (
        pd.DataFrame(
            {
                "symbol": cross.index,
                "pred_5d_return": preds,
                "price": [prices[s] for s in cross.index],
            }
        )
        .sort_values("pred_5d_return", ascending=False)
        .reset_index(drop=True)
    )
    return out


def _mid_price(client, sym) -> Optional[float]:
    q = client.fetch_latest_quote(sym)
    if not q or q["bid"] <= 0 or q["ask"] <= 0:
        return None
    return (q["bid"] + q["ask"]) / 2.0


def _load_state() -> Dict[str, dict]:
    if not os.path.exists(STATE_PATH):
        return {}
    try:
        with open(STATE_PATH) as f:
            return json.load(f).get("positions", {})
    except Exception:
        return {}


def _save_state(positions: Dict[str, dict]) -> None:
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(STATE_PATH, "w") as f:
        json.dump(
            {"updated_at": datetime.now(timezone.utc).isoformat(), "positions": positions},
            f,
            indent=2,
        )


def is_monday_et() -> bool:
    return pd.Timestamp.now(tz=ET).weekday() == 0


def market_is_open() -> bool:
    et = pd.Timestamp.now(tz=ET)
    if et.weekday() >= 5:
        return False
    return et.replace(hour=9, minute=30) <= et <= et.replace(hour=16, minute=0)


def signal(args: argparse.Namespace) -> int:
    model, meta = _load_model_and_meta()
    if model is None:
        return 1
    client = _build_client()

    print(
        f"Model trained {meta.get('trained_at', '?')} | rank IC {meta.get('rank_ic', float('nan')):+.4f} | "
        f"decile spread/day {meta.get('decile_spread_mean', 0) * 100:+.3f}%"
    )
    scores = _score_latest(client, model, meta)
    if scores.empty:
        print("No scores produced.")
        return 1

    n = max(1, args.top_n)
    longs = scores.head(n)
    shorts = scores.tail(args.bottom_n)
    print(
        f"\n=== Factor signal ({datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M')}) ==="
    )
    print(f"LONG  (top {n}):")
    for _, r in longs.iterrows():
        print(f"  {r['symbol']:<6} pred {r['pred_5d_return'] * 100:+.2f}%  @ ${r['price']:.2f}")
    print(f"SHORT (bottom {args.bottom_n}):")
    for _, r in shorts.iterrows():
        print(f"  {r['symbol']:<6} pred {r['pred_5d_return'] * 100:+.2f}%  @ ${r['price']:.2f}")

    # Persist a daily ranking artifact for the dashboard/report.
    os.makedirs(REPORT_DIR, exist_ok=True)
    artifact = os.path.join(REPORT_DIR, "factor_signal_latest.csv")
    scores.to_csv(artifact, index=False)
    print(f"\nFull ranking -> {os.path.relpath(artifact)}")

    if not args.trade:
        print("\n(signal-only; pass --trade to rebalance the live book)")
        return 0

    # --- live rebalance (weekly) ---
    if not args.force and not is_monday_et():
        print(f"\nNot Monday; skipping live rebalance (use --force to override).")
        return 0
    if not args.no_wait and not market_is_open():
        print("\nMarket closed; need live quotes to rebalance. Skipping.")
        return 0

    target_long = set(longs["symbol"])
    target_short = set(shorts["symbol"])
    prior = _load_state()
    new_state: Dict[str, dict] = {}

    print("\n=== Rebalancing factor book ===")
    # Close prior positions no longer in target set.
    for sym, info in prior.items():
        side = info.get("side")
        qty = int(info.get("qty", 0))
        still = (side == "long" and sym in target_long) or (side == "short" and sym in target_short)
        if still:
            new_state[sym] = info  # keep
            continue
        close_side = "sell" if side == "long" else "buy"
        print(f"  CLOSE {sym} {side} x{qty}")
        if not args.dry_run:
            try:
                client.submit_order(
                    sym, close_side, qty, client_order_id=f"factor-close-{int(_time.time())}-{sym}"
                )
            except Exception as exc:
                print(f"    ! close failed: {exc}")

    # Open new targets.
    def _open(sym: str, side: str):
        if sym in new_state:
            return
        price = _mid_price(client, sym)
        if price is None:
            print(f"  [{sym}] no quote, skip")
            return
        qty = max(1, int(args.notional / price))
        order_side = "buy" if side == "long" else "sell"
        print(f"  OPEN {side.upper():<5} {sym} x{qty} @ ${price:.2f}")
        if not args.dry_run:
            try:
                client.submit_order(
                    sym, order_side, qty, client_order_id=f"factor-{int(_time.time())}-{sym}"
                )
            except Exception as exc:
                print(f"    ! open failed: {exc}")
                return
        new_state[sym] = {
            "side": side,
            "qty": qty,
            "entry_price": price,
            "opened": datetime.now(timezone.utc).isoformat(),
        }

    for sym in target_long:
        _open(sym, "long")
    for sym in target_short:
        _open(sym, "short")

    if not args.dry_run:
        _save_state(new_state)
    print(
        f"\nFactor book: {sum(1 for v in new_state.values() if v['side'] == 'long')} long / "
        f"{sum(1 for v in new_state.values() if v['side'] == 'short')} short"
    )
    return 0


# ----------------------------------------------------------------- main
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-sectional ML factor model")
    p.add_argument("--mode", choices=["train", "signal"], default="signal")
    # train
    p.add_argument(
        "--history-days", type=int, default=600, help="Daily bars to fetch (default 600)"
    )
    p.add_argument(
        "--horizon", type=int, default=5, help="Forward-return label horizon (default 5)"
    )
    p.add_argument(
        "--test-frac", type=float, default=0.30, help="Holdout fraction by time (default 0.30)"
    )
    p.add_argument("--n-estimators", type=int, default=400)
    p.add_argument("--max-depth", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=0.03)
    # signal
    p.add_argument("--top-n", type=int, default=6, help="Names to long (default 6)")
    p.add_argument("--bottom-n", type=int, default=6, help="Names to short (default 6)")
    p.add_argument("--notional", type=float, default=200.0, help="$ per name (default 200)")
    p.add_argument("--trade", action="store_true", help="Place live orders (else signal-only)")
    p.add_argument("--force", action="store_true", help="Rebalance regardless of weekday")
    p.add_argument("--dry-run", action="store_true", help="Print orders, don't submit")
    p.add_argument("--no-wait", action="store_true", help="Skip market-open check")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    if args.trade and "paper" not in os.environ["ALPACA_BASE_URL"].lower():
        raise SystemExit("REFUSING to trade the factor model on non-paper account.")
    if args.mode == "train":
        return train(args)
    return signal(args)


if __name__ == "__main__":
    sys.exit(main())
