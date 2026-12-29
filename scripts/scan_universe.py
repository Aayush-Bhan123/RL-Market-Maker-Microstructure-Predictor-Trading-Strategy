#!/usr/bin/env python3
"""
scan_universe.py — Weekend cointegration scan over a curated ETF/stock universe.

Only a handful of the original 10 pairs reliably clear the cointegration gate at
any given time. This scanner walks a curated, same-sector universe (~50 pairs),
fetches recent daily bars from Alpaca, scores every candidate on:

    * cointegration p-value   (lower  -> stronger long-run relationship)
    * half-life of mean rev.  (a sensible band, not too fast/noisy nor too slow)
    * liquidity               (min dollar volume of the two legs)

and writes the top-N freshest relationships to ``config/selected_pairs.json``.

Only pairs the live bot can actually trade are selected: a positive hedge ratio,
legs that fit the per-leg notional cap, a hedge that survives rounding to whole
shares, a spread that does not revert faster than HALF_LIFE_MIN, and no stock
shared with a pair already selected (two bots on one symbol read each other's
shares as their own).
The live session and the RL pre-trainer read that file (falling back to their
built-in defaults when it is absent), so a Sunday run rotates next week's book.

Usage:
    python3 scripts/scan_universe.py                       # full scan, top 10
    python3 scripts/scan_universe.py --top 12 --pvalue 0.15
    python3 scripts/scan_universe.py --dry-run             # score only, no write
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.analysis.pairs_trading import PairsTradingStrategy
from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient

# Curated, same-sector candidate universe. Liquid names with reliable IEX data.
UNIVERSE = [
    # --- Financials ---
    ("JPM", "BAC"), ("GS", "MS"), ("C", "WFC"), ("USB", "PNC"), ("AXP", "COF"),
    ("V", "MA"), ("SCHW", "IBKR"), ("BLK", "BX"), ("MET", "PRU"), ("CME", "ICE"),
    # --- Technology / semis ---
    ("AAPL", "MSFT"), ("NVDA", "AMD"), ("GOOGL", "META"), ("INTC", "AMD"),
    ("CRM", "NOW"), ("ADBE", "CRM"), ("ORCL", "IBM"), ("QCOM", "AVGO"),
    ("TXN", "ADI"), ("AMAT", "LRCX"), ("MU", "WDC"),
    # --- Energy ---
    ("XOM", "CVX"), ("COP", "EOG"), ("SLB", "HAL"), ("XLE", "XOP"),
    ("OXY", "DVN"), ("PSX", "VLO"), ("KMI", "WMB"),
    # --- Consumer staples ---
    ("KO", "PEP"), ("PG", "CL"), ("WMT", "TGT"), ("COST", "WMT"),
    ("MO", "PM"), ("GIS", "K"),
    # --- Healthcare ---
    ("JNJ", "PFE"), ("MRK", "PFE"), ("ABBV", "BMY"), ("UNH", "HUM"),
    ("CVS", "CI"), ("AMGN", "GILD"),
    # --- Industrials ---
    ("CAT", "DE"), ("BA", "LMT"), ("UPS", "FDX"), ("GE", "HON"),
    ("UNP", "CSX"), ("MMM", "EMR"),
    # --- Rates / bonds ---
    ("TLT", "IEF"), ("IEF", "SHY"), ("LQD", "HYG"), ("AGG", "BND"),
    # --- Broad / sector ETFs ---
    ("SPY", "QQQ"), ("XLK", "QQQ"), ("XLF", "KRE"), ("GLD", "SLV"), ("XLY", "XLP"),
]  # fmt: skip

# Half-life "sweet spot" in trading days: fast enough to recycle capital, slow
# enough that we are not just trading microstructure noise.
HALF_LIFE_MIN = 2.0
HALF_LIFE_MAX = 40.0

# Live sizing (monday_session -> AlpacaPairsPaperBot): $250 per leg, no leg above $500.
LEG_NOTIONAL = 250.0
MAX_LEG_NOTIONAL = 500.0
MAX_HEDGE_ERROR = 0.30  # whole-share hedge may be at most 30% off the hedge ratio

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "selected_pairs.json")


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


class BarCache:
    """Fetch each symbol's daily bars at most once per scan."""

    def __init__(self, client: AlpacaRestClient, lookback: int):
        self.client = client
        self.lookback = lookback
        self._cache: dict = {}

    def get(self, symbol: str):
        if symbol in self._cache:
            return self._cache[symbol]
        try:
            bars = self.client.fetch_recent_bars(symbol, limit=self.lookback, timeframe="1Day")
        except Exception as exc:
            print(f"    ! {symbol}: fetch failed ({exc})")
            bars = None
        self._cache[symbol] = bars
        return bars


def _price_frame(bars1, bars2, sym1, sym2):
    """Align two legs' closes on common timestamps -> [sym1, sym2] frame."""
    f1 = bars1[["timestamp", "close"]].rename(columns={"close": sym1}).set_index("timestamp")
    f2 = bars2[["timestamp", "close"]].rename(columns={"close": sym2}).set_index("timestamp")
    frame = pd.concat([f1, f2], axis=1).dropna().sort_index()
    return frame


def _avg_dollar_volume(bars):
    if bars is None or "close" not in bars or "volume" not in bars:
        return 0.0
    dv = bars["close"].astype(float) * bars["volume"].astype(float)
    return float(dv.mean()) if len(dv) else 0.0


def _half_life_score(half_life: float) -> float:
    """1.0 inside the sweet-spot band, decaying smoothly outside it."""
    if not np.isfinite(half_life) or half_life <= 0:
        return 0.0
    if HALF_LIFE_MIN <= half_life <= HALF_LIFE_MAX:
        return 1.0
    if half_life < HALF_LIFE_MIN:
        return max(0.0, half_life / HALF_LIFE_MIN)
    # half_life > HALF_LIFE_MAX: decay over the next ~40 days, floor at 0.
    return max(0.0, 1.0 - (half_life - HALF_LIFE_MAX) / HALF_LIFE_MAX)


def scan(client: AlpacaRestClient, lookback: int, pvalue_gate: float):
    strategy = PairsTradingStrategy(lookback_window=lookback)
    cache = BarCache(client, lookback)
    rows = []

    print(f"Scanning {len(UNIVERSE)} candidate pairs (lookback={lookback}d)...")
    for i, (sym1, sym2) in enumerate(UNIVERSE, 1):
        bars1, bars2 = cache.get(sym1), cache.get(sym2)
        if bars1 is None or bars2 is None:
            continue
        frame = _price_frame(bars1, bars2, sym1, sym2)
        if len(frame) < 50:
            print(f"  [{i:>2}/{len(UNIVERSE)}] {sym1}/{sym2}: insufficient overlap ({len(frame)})")
            continue
        # pvalue_threshold=1.01 -> always returns the pair with full stats so we
        # can score it; the real gate is applied during ranking/selection.
        found = strategy.find_cointegrated_pairs(frame, pvalue_threshold=1.01)
        if not found:
            print(f"  [{i:>2}/{len(UNIVERSE)}] {sym1}/{sym2}: no pair stats")
            continue
        p = found[0]
        liquidity = min(_avg_dollar_volume(bars1), _avg_dollar_volume(bars2))
        rows.append(
            {
                "symbol1": sym1,
                "symbol2": sym2,
                "pvalue": float(p.cointegration_pvalue),
                "half_life": float(p.half_life),
                "hedge_ratio": float(p.hedge_ratio),
                "spread_mean": float(p.spread_mean),
                "spread_std": float(p.spread_std),
                "avg_dollar_volume": liquidity,
                "n_bars": int(len(frame)),
                "price1": float(frame[sym1].iloc[-1]),
                "price2": float(frame[sym2].iloc[-1]),
            }
        )
        flag = "PASS" if p.cointegration_pvalue <= pvalue_gate else "    "
        print(
            f"  [{i:>2}/{len(UNIVERSE)}] {sym1}/{sym2}: p={p.cointegration_pvalue:.4f} "
            f"hl={p.half_life:6.1f}d $vol={liquidity / 1e6:8.1f}M  {flag}"
        )

    return rows


def rank(rows, pvalue_gate: float, top: int):
    """Composite score: 50% p-value, 25% half-life band, 25% liquidity."""
    eligible = [r for r in rows if r["pvalue"] <= pvalue_gate and np.isfinite(r["half_life"])]
    if not eligible:
        return []

    # Rank-normalize each component across the eligible set (0..1, higher better).
    pv = np.array([r["pvalue"] for r in eligible])
    lv = np.array([r["avg_dollar_volume"] for r in eligible])
    p_rank = _percentile_rank(-pv)  # lower p-value -> higher rank
    l_rank = _percentile_rank(lv)  # higher liquidity -> higher rank

    for idx, r in enumerate(eligible):
        h_score = _half_life_score(r["half_life"])
        r["score"] = float(0.50 * p_rank[idx] + 0.25 * h_score + 0.25 * l_rank[idx])

    eligible.sort(key=lambda r: r["score"], reverse=True)
    selected = eligible[:top]
    for rank_i, r in enumerate(selected, 1):
        r["rank"] = rank_i
    return selected


def live_quantities(
    price1: float,
    price2: float,
    hedge_ratio: float,
    leg_notional: float = LEG_NOTIONAL,
    max_leg_notional: float = MAX_LEG_NOTIONAL,
):
    """Shares the live bot would trade at baseline size, after its per-leg cap; (0, 0) if blocked.

    Mirrors AlpacaPairsPaperBot._target_quantities and _cap_leg_notional (a test keeps them equal).
    """
    beta = abs(hedge_ratio)
    q1 = max(1, int(leg_notional / max(price1, 1e-9)))
    q2 = max(1, int(round(beta * q1)))
    if q1 * price1 <= max_leg_notional and q2 * price2 <= max_leg_notional:
        return q1, q2
    for n1 in range(q1, 0, -1):
        n2 = max(1, int(round(beta * n1)))
        if n1 * price1 <= max_leg_notional and n2 * price2 <= max_leg_notional:
            return n1, n2
    return 0, 0


def untradeable_reason(
    row,
    leg_notional: float = LEG_NOTIONAL,
    max_leg_notional: float = MAX_LEG_NOTIONAL,
    max_hedge_error: float = MAX_HEDGE_ERROR,
):
    """Why the live bot could not trade this pair sensibly, or None if it can."""
    if row["half_life"] < HALF_LIFE_MIN:
        return (
            f"reverts in {row['half_life']:.1f} days, under {HALF_LIFE_MIN:.0f}: noise "
            f"(e.g. AGG/BND hold the same bonds), and costs exceed the move"
        )
    beta = row["hedge_ratio"]
    if beta <= 0:
        return f"hedge ratio {beta:+.3f} (the bot blocks entries when it is not positive)"
    q1, q2 = live_quantities(row["price1"], row["price2"], beta, leg_notional, max_leg_notional)
    if q1 == 0:
        return (
            f"one share does not fit the ${max_leg_notional:.0f} leg cap "
            f"({row['symbol1']} ${row['price1']:.0f}, {row['symbol2']} ${row['price2']:.0f})"
        )
    error = abs(q2 / q1 - beta) / beta
    if error > max_hedge_error:
        return f"whole-share hedge {q1}:{q2} is {error:.0%} off the hedge ratio {beta:.3f}"
    return None


def select(
    ranked,
    top: int,
    leg_notional: float = LEG_NOTIONAL,
    max_leg_notional: float = MAX_LEG_NOTIONAL,
    max_hedge_error: float = MAX_HEDGE_ERROR,
):
    """Best-scoring tradeable pairs, at most one pair per stock. Returns (selected, rejected)."""
    selected, rejected, owner = [], [], {}
    for r in ranked:
        if len(selected) >= top:
            break
        reason = untradeable_reason(r, leg_notional, max_leg_notional, max_hedge_error)
        if reason is None:
            clash = next((s for s in (r["symbol1"], r["symbol2"]) if s in owner), None)
            if clash:
                reason = f"shares {clash} with {owner[clash]}"
        if reason:
            rejected.append({**r, "rejected": reason})
            continue
        pair = f"{r['symbol1']}/{r['symbol2']}"
        owner[r["symbol1"]] = owner[r["symbol2"]] = pair
        r["qty1"], r["qty2"] = live_quantities(
            r["price1"], r["price2"], r["hedge_ratio"], leg_notional, max_leg_notional
        )
        selected.append(r)
    for rank_i, r in enumerate(selected, 1):
        r["rank"] = rank_i
    return selected, rejected


def _percentile_rank(values: np.ndarray) -> np.ndarray:
    """Map values to [0,1] by rank (ties share the average rank)."""
    n = len(values)
    if n <= 1:
        return np.ones(n)
    order = values.argsort()
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(n)
    return ranks / (n - 1)


def write_config(selected, lookback, pvalue_gate, scanned):
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lookback_days": lookback,
        "coint_pvalue_gate": pvalue_gate,
        "universe_size": len(UNIVERSE),
        "scanned": scanned,
        "selected_count": len(selected),
        "pairs": [
            {
                "symbol1": r["symbol1"],
                "symbol2": r["symbol2"],
                "pvalue": round(r["pvalue"], 5),
                "half_life": round(r["half_life"], 2),
                "hedge_ratio": round(r["hedge_ratio"], 4),
                "shares": [r["qty1"], r["qty2"]] if "qty1" in r else None,
                "avg_dollar_volume": round(r["avg_dollar_volume"], 2),
                "score": round(r["score"], 4),
                "rank": r["rank"],
            }
            for r in selected
        ],
    }
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


def main():
    load_env()
    parser = argparse.ArgumentParser(description="Weekend universe cointegration scan")
    parser.add_argument(
        "--lookback",
        type=int,
        default=252,
        help="Daily bars per leg for cointegration (default 252)",
    )
    parser.add_argument(
        "--pvalue",
        type=float,
        default=0.20,
        help="Cointegration p-value gate for selection (default 0.20)",
    )
    parser.add_argument(
        "--top", type=int, default=10, help="Number of pairs to select (default 10)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Score and print only; do not write selected_pairs.json",
    )
    parser.add_argument(
        "--leg-notional",
        type=float,
        default=LEG_NOTIONAL,
        help="Live per-leg target in $ (default 250, as in monday_session)",
    )
    parser.add_argument(
        "--max-leg-notional",
        type=float,
        default=MAX_LEG_NOTIONAL,
        help="Live per-leg cap in $ (default 500)",
    )
    parser.add_argument(
        "--max-hedge-error",
        type=float,
        default=MAX_HEDGE_ERROR,
        help="Largest whole-share hedge error accepted (default 0.30)",
    )
    args = parser.parse_args()

    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed="iex",
    )
    client = AlpacaRestClient(cfg)

    print("=" * 70)
    print("  UNIVERSE COINTEGRATION SCAN")
    print(f"  Universe: {len(UNIVERSE)} pairs | gate p<={args.pvalue} | select top {args.top}")
    print("=" * 70)

    t0 = time.time()
    rows = scan(client, args.lookback, args.pvalue)
    ranked = rank(rows, args.pvalue, len(rows))
    selected, rejected = select(
        ranked, args.top, args.leg_notional, args.max_leg_notional, args.max_hedge_error
    )
    elapsed = time.time() - t0

    print("\n" + "=" * 70)
    n_pass = sum(1 for r in rows if r["pvalue"] <= args.pvalue)
    print(
        f"  Scanned {len(rows)} pairs, {n_pass} cleared the gate, {len(rejected)} untradeable, "
        f"selected {len(selected)} in {elapsed:.0f}s"
    )
    print("=" * 70)
    if selected:
        print(
            f"  {'#':>2}  {'PAIR':<14} {'p-value':>8} {'half-life':>10} {'hedge':>7} {'shares':>8} "
            f"{'$vol(M)':>9} {'score':>7}"
        )
        for r in selected:
            print(
                f"  {r['rank']:>2}  {r['symbol1'] + '/' + r['symbol2']:<14} "
                f"{r['pvalue']:>8.4f} {r['half_life']:>9.1f}d {r['hedge_ratio']:>7.3f} "
                f"{str(r['qty1']) + ':' + str(r['qty2']):>8} {r['avg_dollar_volume'] / 1e6:>8.1f}M "
                f"{r['score']:>7.3f}"
            )
    else:
        print("  No tradeable pair cleared the cointegration gate — keeping previous selection.")
    for r in rejected:
        print(f"  skip {r['symbol1'] + '/' + r['symbol2']:<14} {r['rejected']}")

    if args.dry_run:
        print("\n(dry-run: selected_pairs.json not written)")
        return
    if not selected:
        print("\nNothing selected; leaving existing config untouched.")
        return

    payload = write_config(selected, args.lookback, args.pvalue, len(rows))
    print(f"\nWrote {len(payload['pairs'])} pairs -> {os.path.relpath(CONFIG_PATH)}")


if __name__ == "__main__":
    main()
