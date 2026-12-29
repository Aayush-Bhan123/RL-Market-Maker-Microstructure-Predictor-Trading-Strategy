#!/usr/bin/env python3
"""
Paper-trading runner for a single pairs stat-arb strategy on Alpaca.

Uses Alpaca Trading API for orders/account and Alpaca Market Data API for bars.
Loads credentials from .env or environment variables:
  ALPACA_BASE_URL
  ALPACA_DATA_BASE_URL
  ALPACA_API_KEY
  ALPACA_API_SECRET
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.live.alpaca_paper import AlpacaConfig, AlpacaPairsPaperBot, AlpacaRestClient
from src.live.guardrails import GuardrailConfig


def load_local_env(env_path: str = ".env") -> None:
    """Load key=value pairs from a local .env file without extra dependencies."""
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def parse_pair(value: str):
    if "/" not in value:
        raise argparse.ArgumentTypeError("pair must be in SYMBOL1/SYMBOL2 format")
    left, right = value.upper().split("/", 1)
    if not left or not right:
        raise argparse.ArgumentTypeError("pair must be in SYMBOL1/SYMBOL2 format")
    return left.strip(), right.strip()


def main():
    load_local_env()

    parser = argparse.ArgumentParser(description="Run Alpaca paper trading pairs bot")
    parser.add_argument(
        "--pair", type=parse_pair, default=("XOM", "CVX"), help="Pair in SYMBOL1/SYMBOL2 format"
    )
    parser.add_argument(
        "--lookback-bars", type=int, default=252, help="Bars used for cointegration and signal"
    )
    parser.add_argument(
        "--entry-threshold", type=float, default=1.5, help="Z-score entry threshold"
    )
    parser.add_argument("--exit-threshold", type=float, default=0.5, help="Z-score exit threshold")
    parser.add_argument(
        "--coint-threshold", type=float, default=0.20, help="Cointegration p-value gate"
    )
    parser.add_argument(
        "--target-leg-notional", type=float, default=250.0, help="Target dollar notional per leg"
    )
    parser.add_argument("--poll-seconds", type=int, default=60, help="Polling interval")
    parser.add_argument(
        "--feed",
        type=str,
        default="iex",
        choices=["iex", "sip", "boats", "overnight"],
        help="Alpaca market data feed",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print decisions only; do not submit orders"
    )
    parser.add_argument("--allow-live", action="store_true", help="Allow non-paper base URLs")
    parser.add_argument(
        "--use-rl",
        action="store_true",
        help="Use RL model for signal generation instead of fixed z-score rules",
    )
    parser.add_argument(
        "--no-guardrails",
        action="store_true",
        help="Disable risk guardrails (circuit breaker, stop-loss, daily kill switch)",
    )
    parser.add_argument(
        "--market-ref",
        type=str,
        default="SPY",
        help="Reference index for the volatility circuit breaker",
    )
    parser.add_argument(
        "--breaker-move",
        type=float,
        default=0.025,
        help="Reference-index daily move that flattens positions (e.g. 0.025 = 2.5%%)",
    )
    parser.add_argument(
        "--stop-loss", type=float, default=75.0, help="Per-position hard stop-loss in dollars"
    )
    parser.add_argument(
        "--daily-loss-limit",
        type=float,
        default=200.0,
        help="Daily book loss that trips the kill switch",
    )
    args = parser.parse_args()

    base_url = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets").rstrip("/")
    data_base_url = os.getenv("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets").rstrip("/")
    api_key = os.getenv("ALPACA_API_KEY")
    api_secret = os.getenv("ALPACA_API_SECRET")

    missing = [
        name
        for name, value in [("ALPACA_API_KEY", api_key), ("ALPACA_API_SECRET", api_secret)]
        if not value
    ]
    if missing:
        raise SystemExit(f"Missing required env vars: {', '.join(missing)}")

    if "paper" not in base_url.lower() and not args.allow_live:
        raise SystemExit(
            "Refusing to trade on a non-paper Alpaca base URL without --allow-live. "
            "Set ALPACA_BASE_URL=https://paper-api.alpaca.markets for paper trading."
        )

    config = AlpacaConfig(
        base_url=base_url,
        data_base_url=data_base_url,
        api_key=api_key,
        api_secret=api_secret,
        feed=args.feed,
    )
    client = AlpacaRestClient(config)

    use_guardrails = not args.no_guardrails
    guardrail_config = GuardrailConfig(
        market_reference=args.market_ref,
        market_halt_move=max(0.0, args.breaker_move - 0.005),
        market_flatten_move=args.breaker_move,
        stop_loss_dollars=args.stop_loss,
        daily_loss_limit=args.daily_loss_limit,
    )

    account = client.get_account()
    print("=" * 72)
    print("Alpaca Pairs Paper Bot")
    print("=" * 72)
    print(f"Base URL: {base_url}")
    print(f"Data URL:  {data_base_url}")
    print(f"Pair:      {args.pair[0]}/{args.pair[1]}")
    print(f"Equity:    ${float(account.get('equity', 0.0)):.2f}")
    print(f"Buying pow:${float(account.get('buying_power', 0.0)):.2f}")
    print(f"Blocked:   {account.get('trading_blocked', False)}")
    if use_guardrails:
        print(
            f"Guardrails: ON  (breaker {args.market_ref} +/-{args.breaker_move * 100:.1f}%, "
            f"stop -${args.stop_loss:.0f}, daily kill -${args.daily_loss_limit:.0f})"
        )
    else:
        print("Guardrails: OFF")
    print("=" * 72)

    bot = AlpacaPairsPaperBot(
        client=client,
        pair=args.pair,
        lookback_bars=args.lookback_bars,
        entry_threshold=args.entry_threshold,
        exit_threshold=args.exit_threshold,
        coint_pvalue_threshold=args.coint_threshold,
        target_leg_notional=args.target_leg_notional,
        poll_seconds=args.poll_seconds,
        use_rl=args.use_rl,
        use_guardrails=use_guardrails,
        guardrail_config=guardrail_config,
    )
    bot.run_forever(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
