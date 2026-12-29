#!/usr/bin/env python3
"""
pretrain_rl.py — Train and cache RL signal models for all pairs before market open.

Run this once before the trading session (or each morning). It downloads recent
daily bars for each pair, checks cointegration, trains a PPO signal model, and
saves it to models/rl/ so the live session loads instantly instead of training
mid-loop (which would block the poll cycle).

Usage:
    python3 scripts/live/pretrain_rl.py
    python3 scripts/live/pretrain_rl.py --pairs NVDA/AMD,JPM/BAC --timesteps 50000
    python3 scripts/live/pretrain_rl.py --timeframe 5Min --intraday-days 30
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.live.alpaca_client import (
    BARS_PER_DAY,
    AlpacaRestClient,
    config_from_env,
    load_env,
    pair_closes,
)
from src.live.alpaca_paper import AlpacaPairsPaperBot
from src.live.pair_list import choose_pairs
from src.live.rl_signal import save_rl_model, train_rl_signal_model


def intraday_training_data(client, symbol1, symbol2, timeframe, days, hedge_ratio):
    """Aligned intraday closes, and the spread's mean and standard deviation at that scale.

    Uses the DAILY hedge ratio (the long-run relationship) but the intraday
    spread mean/std so the RL observations are correctly normalized for the
    higher-frequency bars. Returns (prices1, prices2, mean, std, n), or None
    when there are fewer than 200 bars.
    """
    limit = days * BARS_PER_DAY[timeframe]
    closes = pair_closes(client, symbol1, symbol2, limit, timeframe)
    if len(closes) < 200:
        return None
    prices1, prices2 = closes[symbol1].values, closes[symbol2].values
    spread = prices1 - hedge_ratio * prices2
    return prices1, prices2, float(np.mean(spread)), float(np.std(spread, ddof=1)), len(closes)


def train_pair(client, symbol1: str, symbol2: str, args) -> bool:
    """Train and save the pair's model(s). False if the pair fails the cointegration gate."""
    pair_key = f"{symbol1}_{symbol2}"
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
        return False

    daily = (frame[symbol1].values, frame[symbol2].values, pair.spread_mean, pair.spread_std)
    meta = {
        "symbol1": symbol1,
        "symbol2": symbol2,
        "hedge_ratio": pair.hedge_ratio,
        "spread_mean": pair.spread_mean,
        "spread_std": pair.spread_std,
        "n_bars": len(frame),
        "coint_pvalue": pair.cointegration_pvalue,
        "half_life": pair.half_life,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "timesteps": args.timesteps,
    }

    def train(data, slot, label, **extra):
        prices1, prices2, mean, std = data
        started = time.time()
        print(f"  [TRAIN] {pair_key} {label} ...", flush=True)
        model = train_rl_signal_model(
            prices1=prices1,
            prices2=prices2,
            hedge_ratio=pair.hedge_ratio,
            spread_mean=mean,
            spread_std=std,
            timesteps=args.timesteps,
        )
        save_rl_model(model, pair_key, slot=slot, meta={**meta, **extra})
        name = f"{pair_key}.{slot}.zip" if slot else f"{pair_key}.zip"
        print(f"          done in {time.time() - started:.1f}s -> models/rl/{name}")

    def intraday(timeframe):
        """(training data, its metadata), or None after saying why there is none"""
        try:
            data = intraday_training_data(
                client, symbol1, symbol2, timeframe, args.intraday_days, pair.hedge_ratio
            )
        except Exception as exc:
            print(f"  [WARN] {pair_key}: no {timeframe} bars ({exc}), using daily only")
            return None
        if data is None:
            print(f"  [WARN] {pair_key}: fewer than 200 {timeframe} bars, using daily only")
            return None
        *series, bars = data
        return series, {
            "timeframe": timeframe,
            "intraday_spread_mean": series[2],
            "intraday_spread_std": series[3],
            "intraday_bars": bars,
        }

    if args.multi_timeframe:
        train(
            daily,
            "daily",
            f"daily-direction: {len(frame)} 1Day bars",
            timeframe="1Day",
            role="direction",
        )
        found = intraday(args.intraday_timeframe)
        if found:
            data, extra = found
            label = f"intraday-timing: {extra['intraday_bars']} {args.intraday_timeframe} bars"
            train(data, "intraday", label, role="timing", **extra)
        return True

    data, extra = daily, {"timeframe": "1Day"}
    if args.timeframe != "1Day":
        data, extra = intraday(args.timeframe) or (data, extra)
    train(data, None, f"{len(data[0])} {extra['timeframe']} bars", **extra)
    return True


def main():
    load_env()
    parser = argparse.ArgumentParser(description="Pre-train RL signal models")
    parser.add_argument(
        "--pairs",
        type=str,
        default=None,
        help="Comma-separated pairs (default: the weekly selection)",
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
        "--coint-pvalue",
        type=float,
        default=0.20,
        help="Cointegration p-value gate (default 0.20)",
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default="1Day",
        choices=["1Day", *BARS_PER_DAY],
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
        choices=[*BARS_PER_DAY],
        help="Timeframe for the intraday timing model in --multi-timeframe (default 15Min)",
    )
    args = parser.parse_args()

    pairs = choose_pairs(args.pairs)
    client = AlpacaRestClient(config_from_env())

    mode = (
        f"daily direction + {args.intraday_timeframe} timing"
        if args.multi_timeframe
        else args.timeframe
    )
    print("=" * 64)
    print("  RL PRE-TRAINING")
    print(f"  Pairs: {len(pairs)}  |  Timesteps: {args.timesteps:,}  |  Lookback: {args.lookback}")
    print(f"  Bars: {mode}")
    print("=" * 64)

    trained, skipped, failed = 0, 0, 0
    started = time.time()
    for symbol1, symbol2 in pairs:
        try:
            if train_pair(client, symbol1, symbol2, args):
                trained += 1
            else:
                skipped += 1
        except Exception as exc:
            print(f"  [FAIL] {symbol1}_{symbol2}: {exc}")
            failed += 1

    print("=" * 64)
    print(f"  Trained: {trained}  |  Skipped: {skipped}  |  Failed: {failed}")
    print(f"  Total time: {time.time() - started:.1f}s")
    print("=" * 64)


if __name__ == "__main__":
    main()
