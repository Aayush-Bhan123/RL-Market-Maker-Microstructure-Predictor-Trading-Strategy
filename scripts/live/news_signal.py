#!/usr/bin/env python3
"""Generate the daily news-sentiment overlay artifact.

Fetches recent company news (Alpaca, free), scores it with Claude when
``ANTHROPIC_API_KEY`` is present (else a zero-cost lexicon fallback), and
writes ``reports/news_signal_latest.csv`` for the strategies to consume.

This is a SIGNAL/RISK overlay — it never places trades on its own. The
strategies call the overlay hooks (news_gate / gap_fade_gate / news_tilt)
to gate and size their existing trades.

Examples
--------
    python scripts/live/news_signal.py                       # default universe
    python scripts/live/news_signal.py --lookback-hours 72 --top 15
    python scripts/live/news_signal.py --symbols AAPL,MSFT,NVDA,AMD
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.signals.news_sentiment import (  # noqa: E402
    AlpacaNewsClient,
    NewsSentimentEngine,
)

# Mega/large-caps with reliable news coverage (mirrors the other sleeves).
# Superset of the default pairs' legs so the overlay covers everything traded.
DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMD", "GOOGL", "AMZN", "META", "TSLA", "NFLX",
    "AVGO", "ORCL", "CRM", "ADBE", "INTC", "QCOM", "MU", "PLTR", "COIN",
    "JPM", "BAC", "GS", "MS", "WFC", "V", "MA", "PYPL",
    "XOM", "CVX", "COP", "UNH", "JNJ", "LLY", "PFE", "MRK",
    "WMT", "COST", "HD", "DIS", "BA", "CAT", "GE",
    # default-pair legs not already covered above
    "KO", "PEP", "TGT", "XLE", "XOP", "TLT", "IEF",
]  # fmt: skip


def _load_env() -> None:
    env = REPO / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def _produce_artifact(engine, universe, args, out_path: Path, quiet: bool = False) -> int:
    """Fetch -> score -> aggregate -> write the artifact once. Returns article count."""
    results = engine.run(
        universe, lookback_hours=args.lookback_hours, max_articles=args.max_articles
    )

    # Atomic write: write to a temp file then replace, so a mid-write read by
    # the trading session never sees a half-written CSV.
    cols = [
        "symbol",
        "news_score",
        "intensity",
        "n_articles",
        "dominant_event",
        "bullish",
        "bearish",
        "has_material_event",
        "updated_at",
    ]
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for sym in universe:
            r = results[sym]
            w.writerow(
                [
                    r.symbol,
                    f"{r.news_score:.4f}",
                    f"{r.intensity:.4f}",
                    r.n_articles,
                    r.dominant_event,
                    r.bullish,
                    r.bearish,
                    int(r.has_material_event),
                    r.updated_at,
                ]
            )
    os.replace(tmp_path, out_path)

    ranked = sorted(
        [r for r in results.values() if r.n_articles > 0],
        key=lambda r: r.news_score,
        reverse=True,
    )
    total_articles = sum(r.n_articles for r in results.values())
    n_material = sum(1 for r in results.values() if r.has_material_event)
    print(
        f"  {total_articles} symbol-tagged articles across "
        f"{sum(1 for r in results.values() if r.n_articles)} names "
        f"| {n_material} material catalysts."
    )
    if ranked and not quiet:
        print("\n  Most BULLISH news:")
        for r in ranked[: args.top]:
            flag = "  [material]" if r.has_material_event else ""
            print(
                f"    {r.symbol:6s} {r.news_score:+.2f}  n={r.n_articles:<2d} "
                f"{r.dominant_event}{flag}"
            )
        print("\n  Most BEARISH news:")
        for r in ranked[::-1][: args.top]:
            if r.news_score >= 0:
                continue
            flag = "  [material]" if r.has_material_event else ""
            print(
                f"    {r.symbol:6s} {r.news_score:+.2f}  n={r.n_articles:<2d} "
                f"{r.dominant_event}{flag}"
            )
    print(f"  Wrote {out_path.relative_to(REPO)}")
    return total_articles


def main() -> int:
    p = argparse.ArgumentParser(description="Daily news-sentiment overlay")
    p.add_argument("--symbols", default="", help="comma-separated; default built-in universe")
    p.add_argument("--lookback-hours", type=int, default=48)
    p.add_argument("--max-articles", type=int, default=250)
    p.add_argument("--halflife-hours", type=float, default=24.0)
    p.add_argument("--top", type=int, default=12, help="how many names to print each side")
    p.add_argument("--out", default=str(REPO / "reports" / "news_signal_latest.csv"))
    p.add_argument("--model", default="", help="override ANTHROPIC_MODEL")
    p.add_argument(
        "--loop-minutes",
        type=float,
        default=0.0,
        help="run as a refresher daemon, regenerating the artifact every N minutes "
        "(default 0 = produce once and exit). Used for intraday catalyst detection.",
    )
    args = p.parse_args()

    _load_env()
    key = os.environ.get("ALPACA_API_KEY")
    secret = os.environ.get("ALPACA_API_SECRET")
    if not key or not secret:
        print("ERROR: ALPACA_API_KEY / ALPACA_API_SECRET not set (.env).", file=sys.stderr)
        return 2
    data_url = os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets")

    universe = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else DEFAULT_UNIVERSE
    )

    client = AlpacaNewsClient(key, secret, data_base_url=data_url)
    engine = NewsSentimentEngine(
        client,
        anthropic_key=os.environ.get("ANTHROPIC_API_KEY"),
        model=(args.model or None),
        recency_halflife_hours=args.halflife_hours,
    )

    print(
        f"News overlay | backend={engine.backend} | universe={len(universe)} | "
        f"lookback={args.lookback_hours}h"
        + (f" | refresh every {args.loop_minutes:g} min" if args.loop_minutes > 0 else "")
    )
    if engine.backend == "lexicon":
        print(
            "  (no ANTHROPIC_API_KEY found — using free lexicon scorer. "
            "Add the key to .env to enable Claude.)"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # One-shot mode.
    if args.loop_minutes <= 0:
        _produce_artifact(engine, universe, args, out_path)
        return 0

    # Daemon mode: regenerate on a fixed cadence until killed. Each iteration is
    # wrapped so a transient failure (API hiccup) doesn't kill the refresher.
    import time
    from datetime import datetime

    interval = max(60.0, args.loop_minutes * 60.0)
    iteration = 0
    try:
        while True:
            iteration += 1
            stamp = datetime.now().strftime("%H:%M:%S")
            print(f"\n[{stamp}] news refresh #{iteration}")
            try:
                _produce_artifact(engine, universe, args, out_path, quiet=(iteration > 1))
            except Exception as exc:  # keep the daemon alive across hiccups
                print(f"  [WARN] refresh #{iteration} failed: {exc}")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nnews refresher stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
