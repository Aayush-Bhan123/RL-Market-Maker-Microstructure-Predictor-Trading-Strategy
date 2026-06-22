#!/usr/bin/env python3
"""
Quantify how much the risk guardrails would have softened the Friday Jun 5
anomaly-day losses.

Pipeline
--------
1. For every pair, train the RL signal model on data up to Wed Jun 3 and
   simulate Thu Jun 4 + Fri Jun 5 (same logic as the daily P&L report).
2. Cache those raw per-day numbers (P&L, position, per-leg moves) to
   reports/guardrails_baseline.csv so re-tuning the guardrails is instant.
3. Replay Thu/Fri through the TradingGuardrails layer and report the
   before/after P&L for each pair and for the whole book.

Guardrails modeled (see src/live/guardrails.py):
  - Market circuit breaker: SPY |move| >= 2.5% flattens + tightens stops and
    blocks new entries (Fri Jun 5 SPY = -2.58%, so the breaker is ON Friday).
  - Per-position stop-loss: cumulative position loss capped at -$75
    (tightened to -$40 on breaker days = fast risk-off).
  - Per-leg filter: a new entry is skipped if either leg moved >= 5% that day.
  - Daily kill switch: book P&L floor at -$200 for the session.

Usage:
  python3 scripts/simulate_guardrails_comparison.py [--retrain]
"""
import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from statsmodels.tsa.stattools import coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient
from src.live.rl_signal import train_rl_signal_model, PairsSignalEnv
from src.live.guardrails import TradingGuardrails, GuardrailConfig

BASELINE_CSV = os.path.join(os.path.dirname(__file__), "..", "reports", "guardrails_baseline.csv")
COMPARISON_CSV = os.path.join(os.path.dirname(__file__), "..", "reports", "guardrails_comparison.csv")

ALL_PAIRS = [
    ("JPM", "BAC"), ("GS", "MS"), ("C", "BAC"), ("JPM", "GS"), ("WFC", "BAC"),
    ("XOM", "CVX"), ("COP", "EOG"), ("OXY", "DVN"), ("XOM", "COP"),
    ("MSFT", "AAPL"), ("GOOGL", "META"), ("AMZN", "MSFT"), ("NVDA", "AMD"),
    ("QQQ", "SPY"), ("IWM", "SPY"), ("XLF", "KBE"), ("XLE", "XOP"),
    ("GLD", "GDX"), ("TLT", "IEF"), ("EEM", "EFA"),
    ("KO", "PEP"), ("MCD", "YUM"), ("HD", "LOW"), ("WMT", "TGT"),
    ("JNJ", "PFE"), ("UNH", "CI"), ("ABT", "MDT"),
]

ACTION_MAP = {0: "SHORT", 1: "FLAT", 2: "LONG"}


def load_env():
    with open(os.path.join(os.path.dirname(__file__), "..", ".env")) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


def make_client():
    cfg = AlpacaConfig(
        api_key=os.environ["ALPACA_API_KEY"],
        api_secret=os.environ["ALPACA_API_SECRET"],
        base_url=os.environ["ALPACA_BASE_URL"],
        data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
        feed="iex",
    )
    return AlpacaRestClient(cfg)


def build_baseline(client) -> pd.DataFrame:
    """Train RL per pair and capture Thu/Fri raw numbers."""
    rows = []
    print("Building baseline (training RL per pair)...")
    for idx, (s1, s2) in enumerate(ALL_PAIRS):
        print(f"  [{idx+1}/{len(ALL_PAIRS)}] {s1}/{s2}...", end=" ", flush=True)
        try:
            bars1 = client.fetch_recent_bars(s1, limit=252, timeframe="1Day")
            bars2 = client.fetch_recent_bars(s2, limit=252, timeframe="1Day")
            df1 = bars1[["timestamp", "close"]].rename(columns={"close": s1}).set_index("timestamp")
            df2 = bars2[["timestamp", "close"]].rename(columns={"close": s2}).set_index("timestamp")
            frame = df1.join(df2, how="inner").dropna().sort_index()
            if len(frame) < 104:
                print("too few bars, skipping")
                continue

            train_frame = frame.iloc[:-2]
            _, pval, _ = coint(train_frame[s1], train_frame[s2])
            Y = train_frame[s1].values
            X = add_constant(train_frame[s2].values)
            hr = OLS(Y, X).fit().params[1]

            spread_train = train_frame[s2] - hr * train_frame[s1]
            sp_mean, sp_std = float(spread_train.mean()), float(spread_train.std())
            if sp_std < 1e-8:
                print("zero spread std, skipping")
                continue

            model = train_rl_signal_model(
                prices1=train_frame[s1].values, prices2=train_frame[s2].values,
                hedge_ratio=hr, spread_mean=sp_mean, spread_std=sp_std,
                timesteps=30000, seed=42,
            )

            env = PairsSignalEnv(
                prices1=frame[s1].values, prices2=frame[s2].values,
                hedge_ratio=hr, spread_mean=sp_mean, spread_std=sp_std,
                episode_length=len(frame) - 61,
                initial_capital=1000.0, transaction_cost_bps=5.0, train_mode=False,
            )
            obs, _ = env.reset()
            actions, pnls = [], []
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, _, info = env.step(action)
                actions.append(int(action))
                pnls.append(info["dollar_pnl"])

            thu_action = ACTION_MAP[actions[-2]] if len(actions) >= 2 else "FLAT"
            fri_action = ACTION_MAP[actions[-1]] if len(actions) >= 1 else "FLAT"
            thu_pnl = pnls[-2] if len(pnls) >= 2 else 0.0
            fri_pnl = pnls[-1] if len(pnls) >= 1 else 0.0

            wed_p1, wed_p2 = frame[s1].iloc[-3], frame[s2].iloc[-3]
            thu_p1, thu_p2 = frame[s1].iloc[-2], frame[s2].iloc[-2]
            fri_p1, fri_p2 = frame[s1].iloc[-1], frame[s2].iloc[-1]

            rows.append({
                "pair": f"{s1}/{s2}", "s1": s1, "s2": s2, "coint_p": pval, "hedge_ratio": hr,
                "thu_action": thu_action, "fri_action": fri_action,
                "thu_pnl": thu_pnl, "fri_pnl": fri_pnl,
                "thu_leg1_move": (thu_p1 - wed_p1) / wed_p1,
                "thu_leg2_move": (thu_p2 - wed_p2) / wed_p2,
                "fri_leg1_move": (fri_p1 - thu_p1) / thu_p1,
                "fri_leg2_move": (fri_p2 - thu_p2) / thu_p2,
            })
            print(f"Thu {thu_pnl:+.1f} Fri {fri_pnl:+.1f}")
        except Exception as exc:
            print(f"ERROR {exc}")
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(BASELINE_CSV), exist_ok=True)
    df.to_csv(BASELINE_CSV, index=False)
    print(f"Cached baseline -> {BASELINE_CSV}")
    return df


def apply_guardrails(df: pd.DataFrame, spy_moves: dict, gconf: GuardrailConfig) -> pd.DataFrame:
    """Replay Thu/Fri through the guardrail layer, position by position."""
    guard = TradingGuardrails(gconf)
    out_rows = []

    # Process per pair (each pair = an independent $1000 sleeve / position).
    for _, r in df.iterrows():
        days = [
            ("Thu", r["thu_pnl"], r["thu_action"], r["thu_leg1_move"], r["thu_leg2_move"], spy_moves["Thu"]),
            ("Fri", r["fri_pnl"], r["fri_action"], r["fri_leg1_move"], r["fri_leg2_move"], spy_moves["Fri"]),
        ]
        cum = 0.0
        realized = 0.0
        closed = False
        prev_action = "FLAT"
        notes = []
        for day, day_pnl, action, lm1, lm2, mkt in days:
            if closed:
                notes.append(f"{day}:already-stopped")
                continue

            breaker = abs(mkt) >= gconf.market_flatten_move
            is_new_entry = (action != "FLAT") and (action != prev_action)

            # Layer 1+2: block NEW entries on breaker days or when a leg is ripping.
            if is_new_entry:
                decision = guard.evaluate_entry(market_move=mkt, leg_moves=[lm1, lm2])
                if not decision.allow_entry:
                    notes.append(f"{day}:entry-blocked")
                    prev_action = "FLAT"   # position never opened
                    realized = cum
                    continue

            if action == "FLAT":
                prev_action = "FLAT"
                realized = cum
                continue

            # Layer 3: stop-loss on cumulative position P&L (tighter on breaker days).
            stop = gconf.breaker_stop_dollars if breaker else gconf.stop_loss_dollars
            new_cum = cum + day_pnl
            if new_cum <= -stop:
                realized = -stop
                closed = True
                tag = "breaker-stop" if breaker else "stop"
                notes.append(f"{day}:{tag}@-{stop:.0f}")
            else:
                cum = new_cum
                realized = cum
                prev_action = action

        out_rows.append({
            "pair": r["pair"],
            "coint_p": r["coint_p"],
            "baseline_thu": r["thu_pnl"],
            "baseline_fri": r["fri_pnl"],
            "baseline_total": r["thu_pnl"] + r["fri_pnl"],
            "guardrail_total": realized,
            "saved": realized - (r["thu_pnl"] + r["fri_pnl"]),
            "notes": ";".join(notes) if notes else "held",
        })

    out = pd.DataFrame(out_rows)

    # Layer 4: daily portfolio kill switch (book-level floor on the session).
    book_total = out["guardrail_total"].sum()
    if book_total <= -abs(gconf.daily_loss_limit):
        out.attrs["kill_switch"] = True
    else:
        out.attrs["kill_switch"] = False
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="retrain RL even if cache exists")
    args = parser.parse_args()

    load_env()
    client = make_client()

    # SPY reference moves for Thu/Fri (used by the circuit breaker).
    spy_bars = client.fetch_recent_bars("SPY", limit=5, timeframe="1Day")
    spy_closes = spy_bars["close"].values
    spy_moves = {
        "Thu": (spy_closes[-2] - spy_closes[-3]) / spy_closes[-3],
        "Fri": (spy_closes[-1] - spy_closes[-2]) / spy_closes[-2],
    }
    print(f"SPY moves: Thu {spy_moves['Thu']*100:+.2f}%  Fri {spy_moves['Fri']*100:+.2f}%")

    if args.retrain or not os.path.exists(BASELINE_CSV):
        df = build_baseline(client)
    else:
        df = pd.read_csv(BASELINE_CSV)
        print(f"Loaded cached baseline ({len(df)} pairs) from {BASELINE_CSV}")

    gconf = GuardrailConfig()
    out = apply_guardrails(df, spy_moves, gconf)
    out = out.sort_values("baseline_total")

    # ---- report -----------------------------------------------------------
    print()
    print("=" * 92)
    print("GUARDRAILS BEFORE / AFTER  (Thu Jun 4 + Fri Jun 5, $1000 per pair)")
    print("=" * 92)
    print(f"{'PAIR':<12}{'coint_p':>9}{'base_Thu':>10}{'base_Fri':>10}{'BASELINE':>11}{'GUARDED':>10}{'SAVED':>9}  notes")
    print("-" * 92)
    for _, r in out.iterrows():
        print(
            f"{r['pair']:<12}{r['coint_p']:>9.3f}{r['baseline_thu']:>10.1f}{r['baseline_fri']:>10.1f}"
            f"{r['baseline_total']:>11.1f}{r['guardrail_total']:>10.1f}{r['saved']:>9.1f}  {r['notes']}"
        )
    print("-" * 92)
    base_total = out["baseline_total"].sum()
    guard_total = out["guardrail_total"].sum()
    saved = guard_total - base_total
    base_fri = out["baseline_fri"].sum()

    print(f"{'TOTAL':<12}{'':>9}{out['baseline_thu'].sum():>10.1f}{base_fri:>10.1f}"
          f"{base_total:>11.1f}{guard_total:>10.1f}{saved:>9.1f}")
    print("=" * 92)

    base_winners = (out["baseline_total"] > 0).sum()
    guard_winners = (out["guardrail_total"] > 0).sum()
    worst_base = out["baseline_total"].min()
    worst_guard = out["guardrail_total"].min()

    print()
    print("SUMMARY")
    print(f"  Baseline book P&L:        {base_total:+.2f}   ({base_winners}/{len(out)} pairs green)")
    print(f"  Guardrail book P&L:       {guard_total:+.2f}   ({guard_winners}/{len(out)} pairs green)")
    print(f"  Damage avoided:           {saved:+.2f}")
    print(f"  Worst single pair  base:  {worst_base:+.2f}   ->  guarded: {worst_guard:+.2f}")
    if base_total < 0 and guard_total != 0:
        print(f"  Drawdown reduced by:      {(1 - guard_total/base_total)*100:.0f}%" if base_total < 0 else "")
    print(f"  Daily kill switch (-${gconf.daily_loss_limit:.0f}) would trigger: "
          f"{'YES' if out.attrs.get('kill_switch') else 'no'}")

    out.to_csv(COMPARISON_CSV, index=False)
    print(f"\nSaved comparison -> {COMPARISON_CSV}")


if __name__ == "__main__":
    main()
