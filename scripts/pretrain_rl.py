#!/usr/bin/env python3
"""
pretrain_rl.py — Train and cache RL signal models for all pairs before market open.

Run this once before the trading session (or each morning). It downloads recent
daily bars for each pair, checks cointegration, trains a PPO signal model, and
saves it to models/rl/ so the live session loads instantly instead of training
mid-loop (which would block the poll cycle).

Usage:
    python3 scripts/pretrain_rl.py
    python3 scripts/pretrain_rl.py --pairs NVDA/AMD,JPM/BAC --timesteps 50000
    python3 scripts/pretrain_rl.py --timeframe 5Min --intraday-days 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient, AlpacaPairsPaperBot
from src.live.rl_signal import train_rl_signal_model, save_rl_model
from src.analysis.pairs_trading import SPREAD_CONVENTION

DEFAULT_PAIRS = [
    ("JPM", "BAC"),
    ("GS", "MS"),
    ("NVDA", "AMD"),
    ("AMZN", "MSFT"),
    ("XLE", "XOP"),
    ("JNJ", "PFE"),
    ("TLT", "IEF"),
    ("KO", "PEP"),
    ("WMT", "TGT"),
    ("XOM", "CVX"),
]


def load_env():
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


def parse_pairs(s: str):
    pairs = []
    for token in s.split(","):
        token = token.strip().upper()
        if "/" in token:
            a, b = token.split("/", 1)
            pairs.append((a.strip(), b.strip()))
    return pairs


def load_selected_pairs():
    """Return rotated pairs from config/selected_pairs.json, or None if absent."""
    path = os.path.join(os.path.dirname(__file__), "..", "config", "selected_pairs.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        pairs = [(p["symbol1"].upper(), p["symbol2"].upper()) for p in data.get("pairs", [])]
        return pairs or None
    except Exception:
        return None


BARS_PER_DAY = {"1Min": 390, "5Min": 78, "15Min": 26, "30Min": 13, "1Hour": 7}


def fetch_intraday_training_data(client, symbol1, symbol2, timeframe, intraday_limit, hedge_ratio):
    """Fetch aligned intraday closes and recompute spread stats at that scale.

    Uses the DAILY hedge ratio (the long-run relationship) but the intraday
    spread mean/std so the RL observations are correctly normalized for the
    higher-frequency bars. Returns (prices1, prices2, mean, std, n) or None.
    """
    f1 = client.fetch_recent_bars(symbol1, limit=intraday_limit, timeframe=timeframe)
    f2 = client.fetch_recent_bars(symbol2, limit=intraday_limit, timeframe=timeframe)
    df1 = f1[["timestamp", "close"]].rename(columns={"close": symbol1}).set_index("timestamp")
    df2 = f2[["timestamp", "close"]].rename(columns={"close": symbol2}).set_index("timestamp")
    intra = pd.concat([df1, df2], axis=1).dropna().sort_index()
    if len(intra) < 200:
        return None
    p1 = intra[symbol1].values
    p2 = intra[symbol2].values
    spr = p1 - hedge_ratio * p2
    return p1, p2, float(np.mean(spr)), float(np.std(spr, ddof=1)), int(len(intra))


def main():
    load_env()
    parser = argparse.ArgumentParser(description="Pre-train RL signal models")
    parser.add_argument(
        "--pairs", type=str, default=None, help="Comma-separated pairs (default: all 10)"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=50_000,
        help="PPO training timesteps per pair (default 50000)",
    )
    parser.add_argument(
        "--lookback", type=int, default=252, help="Daily bars for cointegration check (default 252)"
    )
    parser.add_argument(
        "--coint-pvalue", type=float, default=0.20, help="Cointegration p-value gate (default 0.20)"
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default="1Day",
        choices=["1Day", "1Min", "5Min", "15Min", "30Min", "1Hour"],
        help="Bar timeframe for RL training (default 1Day)",
    )
    parser.add_argument(
        "--intraday-days",
        type=int,
        default=30,
        help="Days of intraday history for RL training (default 30)",
    )
    parser.add_argument(
        "--multi-timeframe",
        action="store_true",
        help="Train TWO models per pair: a daily direction model "
        "and an intraday timing model (prop-desk signal layering)",
    )
    parser.add_argument(
        "--intraday-timeframe",
        type=str,
        default="15Min",
        choices=["1Min", "5Min", "15Min", "30Min", "1Hour"],
        help="Timeframe for the intraday timing model in --multi-timeframe (default 15Min)",
    )
    args = parser.parse_args()
    # ~78 5-min bars/trading day (390min / 5). Other timeframes scaled proportionally.
    is_intraday = args.timeframe != "1Day"
    intraday_limit = args.intraday_days * BARS_PER_DAY.get(args.timeframe, 78) if is_intraday else 0

    if args.pairs:
        pairs = parse_pairs(args.pairs)
        pair_source = "--pairs"
    else:
        rotated = load_selected_pairs()
        if rotated:
            pairs, pair_source = rotated, "config/selected_pairs.json"
        else:
            pairs, pair_source = DEFAULT_PAIRS, "DEFAULT_PAIRS"
    print(f"Pair source: {pair_source} ({len(pairs)} pairs)")

    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed="iex",
    )
    client = AlpacaRestClient(cfg)

    print("=" * 64)
    print("  RL PRE-TRAINING")
    print(f"  Pairs: {len(pairs)}  |  Timesteps: {args.timesteps:,}  |  Lookback: {args.lookback}")
    if args.multi_timeframe:
        intra_n = args.intraday_days * BARS_PER_DAY.get(args.intraday_timeframe, 26)
        print(f"  Mode: MULTI-TIMEFRAME (daily direction + {args.intraday_timeframe} timing)")
        print(f"  Intraday window: {args.intraday_days}d ~= {intra_n} bars")
    elif is_intraday:
        print(
            f"  Training timeframe: {args.timeframe} ({args.intraday_days}d ~= {intraday_limit} bars)"
        )
    else:
        print(f"  Training timeframe: 1Day")
    print("=" * 64)

    trained, skipped, failed = 0, 0, 0
    t_start = time.time()

    for symbol1, symbol2 in pairs:
        pair_key = f"{symbol1}_{symbol2}"
        try:
            bot = AlpacaPairsPaperBot(
                client=client,
                pair=(symbol1, symbol2),
                lookback_bars=args.lookback,
                coint_pvalue_threshold=args.coint_pvalue,
                signal_mode="rl",
                use_guardrails=False,
            )
            # Same gate as the live session: the last `lookback` completed daily bars.
            full = bot._load_price_frame(extra_bars=1)
            frame = full.iloc[-args.lookback :]
            pair = bot._build_pair(full)
            if pair is None:
                print(f"  [SKIP] {pair_key}: not cointegrated (p > {args.coint_pvalue})")
                skipped += 1
                continue

            prices1 = frame[symbol1].values
            prices2 = frame[symbol2].values

            # ---- Multi-timeframe: train a daily DIRECTION model + an intraday TIMING model ----
            if args.multi_timeframe:
                base_meta = {
                    "symbol1": symbol1,
                    "symbol2": symbol2,
                    "hedge_ratio": pair.hedge_ratio,
                    "spread_mean": pair.spread_mean,
                    "spread_std": pair.spread_std,
                    "n_bars": int(len(prices1)),
                    "coint_pvalue": pair.cointegration_pvalue,
                    "half_life": pair.half_life,
                    "spread_convention": SPREAD_CONVENTION,
                    "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "timesteps": args.timesteps,
                }

                # 1) Daily direction model
                t0 = time.time()
                print(
                    f"  [TRAIN] {pair_key} daily-direction: {len(prices1)} 1Day bars ...",
                    flush=True,
                )
                daily_model = train_rl_signal_model(
                    prices1=prices1,
                    prices2=prices2,
                    hedge_ratio=pair.hedge_ratio,
                    spread_mean=pair.spread_mean,
                    spread_std=pair.spread_std,
                    timesteps=args.timesteps,
                )
                save_rl_model(
                    daily_model,
                    pair_key,
                    slot="daily",
                    meta={**base_meta, "timeframe": "1Day", "role": "direction"},
                )
                print(
                    f"          daily done in {time.time() - t0:.1f}s -> models/rl/{pair_key}.daily.zip"
                )

                # 2) Intraday timing model
                tf = args.intraday_timeframe
                intra_limit = args.intraday_days * BARS_PER_DAY.get(tf, 26)
                data = fetch_intraday_training_data(
                    client, symbol1, symbol2, tf, intra_limit, pair.hedge_ratio
                )
                if data is None:
                    print(
                        f"  [WARN] {pair_key}: insufficient {tf} bars for timing model; "
                        f"daily-only (multi-tf will fall back to single model)"
                    )
                    trained += 1
                    continue
                p1i, p2i, mi, si, ni = data
                t0 = time.time()
                print(f"  [TRAIN] {pair_key} intraday-timing: {ni} {tf} bars ...", flush=True)
                intra_model = train_rl_signal_model(
                    prices1=p1i,
                    prices2=p2i,
                    hedge_ratio=pair.hedge_ratio,
                    spread_mean=mi,
                    spread_std=si,
                    timesteps=args.timesteps,
                )
                save_rl_model(
                    intra_model,
                    pair_key,
                    slot="intraday",
                    meta={
                        **base_meta,
                        "timeframe": tf,
                        "role": "timing",
                        "intraday_spread_mean": mi,
                        "intraday_spread_std": si,
                        "intraday_bars": ni,
                    },
                )
                print(
                    f"          intraday done in {time.time() - t0:.1f}s -> models/rl/{pair_key}.intraday.zip ({tf})"
                )
                trained += 1
                continue

            # ---- Optional: fetch intraday bars for higher-resolution RL training ----
            train_prices1 = prices1
            train_prices2 = prices2
            train_mean = pair.spread_mean
            train_std = pair.spread_std
            tf_label = "1Day"
            if is_intraday:
                try:
                    f1 = client.fetch_recent_bars(
                        symbol1, limit=intraday_limit, timeframe=args.timeframe
                    )
                    f2 = client.fetch_recent_bars(
                        symbol2, limit=intraday_limit, timeframe=args.timeframe
                    )
                    df1 = (
                        f1[["timestamp", "close"]]
                        .rename(columns={"close": symbol1})
                        .set_index("timestamp")
                    )
                    df2 = (
                        f2[["timestamp", "close"]]
                        .rename(columns={"close": symbol2})
                        .set_index("timestamp")
                    )
                    intra = pd.concat([df1, df2], axis=1).dropna().sort_index()
                    if len(intra) < 200:
                        print(
                            f"  [WARN] {pair_key}: only {len(intra)} intraday bars, falling back to daily"
                        )
                    else:
                        train_prices1 = intra[symbol1].values
                        train_prices2 = intra[symbol2].values
                        # Recompute spread stats at the intraday scale using DAILY hedge ratio
                        intra_spread = train_prices2 - pair.hedge_ratio * train_prices1
                        train_mean = float(np.mean(intra_spread))
                        train_std = float(np.std(intra_spread, ddof=1))
                        tf_label = args.timeframe
                except Exception as exc:
                    print(f"  [WARN] {pair_key}: intraday fetch failed ({exc}), using daily")

            t0 = time.time()
            print(
                f"  [TRAIN] {pair_key}: {len(train_prices1)} {tf_label} bars, "
                f"hedge={pair.hedge_ratio:.3f} spr_std={train_std:.3f} ...",
                flush=True,
            )
            model = train_rl_signal_model(
                prices1=train_prices1,
                prices2=train_prices2,
                hedge_ratio=pair.hedge_ratio,
                spread_mean=train_mean,
                spread_std=train_std,
                timesteps=args.timesteps,
            )
            save_rl_model(
                model,
                pair_key,
                meta={
                    "symbol1": symbol1,
                    "symbol2": symbol2,
                    "hedge_ratio": pair.hedge_ratio,
                    "spread_mean": pair.spread_mean,
                    "spread_std": pair.spread_std,
                    "intraday_spread_mean": train_mean if tf_label != "1Day" else None,
                    "intraday_spread_std": train_std if tf_label != "1Day" else None,
                    "timeframe": tf_label,
                    "intraday_bars": int(len(train_prices1)) if tf_label != "1Day" else 0,
                    "n_bars": int(len(prices1)),
                    "coint_pvalue": pair.cointegration_pvalue,
                    "half_life": pair.half_life,
                    "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "timesteps": args.timesteps,
                },
            )
            print(
                f"          done in {time.time() - t0:.1f}s -> models/rl/{pair_key}.zip ({tf_label})"
            )
            trained += 1
        except Exception as exc:
            print(f"  [FAIL] {pair_key}: {exc}")
            failed += 1

    print("=" * 64)
    print(f"  Trained: {trained}  |  Skipped: {skipped}  |  Failed: {failed}")
    print(f"  Total time: {time.time() - t_start:.1f}s")
    print("=" * 64)


if __name__ == "__main__":
    main()
