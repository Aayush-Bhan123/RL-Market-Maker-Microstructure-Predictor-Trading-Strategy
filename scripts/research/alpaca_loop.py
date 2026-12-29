#!/usr/bin/env python3
"""Self-improvement research loops for the Alpaca equity work (research only: no orders, no API calls).

Tasks, each with its own SIM-style ledger under reports/alpaca/<task>/:
  mm     1-minute equity market making (the Apr-May 2026 microstructure RL work)
  pairs  the pairs strategy the live bot trades
  live   the live paper account's change history, rebuilt from data/live_sessions (retrospective)

Usage:
  python scripts/research/alpaca_loop.py <task> root-cause --hypothesis "..." [--evidence "..."]
  python scripts/research/alpaca_loop.py <task> note "..." [--extra-trials N]
  python scripts/research/alpaca_loop.py <task> try --root-cause RC1 [--parent A0001] --set key=value ... \
         --rationale "..." --predict-sharpe X --predict "..."
  python scripts/research/alpaca_loop.py <task> batch proposals.json
  python scripts/research/alpaca_loop.py <task> memory | status
  python scripts/research/alpaca_loop.py <task> gate --id A000N        # the human decides when
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.research.loop import stats as S  # noqa: E402
from src.research.loop.ledger import Ledger  # noqa: E402

OUT = REPO / "reports" / "alpaca"
MARGIN = 0.10
COMPLEXITY_PENALTY = 0.10


def parse_sets(sets) -> dict:
    out = {}
    for s in sets or []:
        k, v = s.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


# ---------------------------------------------------------------- market making task
class MMTask:
    name = "mm"
    title = "Alpaca 1-minute market-making research memory"
    splits = {"evolve": ("2026-01-26", "2026-03-31"), "gate": ("2026-04-01", "2026-04-24")}
    MAX_TRAIN_DAYS = (
        10  # every evolve attempt is scored from the first day with this many before it
    )
    EVALUATOR_VERSION = 2

    def __init__(self):
        from src.research.alpaca import mm

        self.mm = mm
        self.d = mm.load()
        self.data_id = self.d.data_id

    def default_config(self):
        return self.mm.MMConfig().to_dict()

    def n_params(self, cfg) -> int:
        extra = sum(cfg.get("params", {}).get(k) is not None for k in ("max_vol", "ofi_pull"))
        return 4 if cfg["policy"] == "skew" else 3 + extra if cfg["policy"] == "symmetric" else 1

    def evaluate(self, cfg_dict, split, n_trials, trial_srs):
        mm = self.mm
        cfg = mm.MMConfig(**cfg_dict)
        if cfg.fit and cfg.train_days > self.MAX_TRAIN_DAYS:
            raise ValueError(
                f"train_days > {self.MAX_TRAIN_DAYS} could not be scored on the common days"
            )
        lo, hi = self.splits[split]
        if split == "evolve":  # same scored days for every attempt
            lo = str(self.d.days[self.MAX_TRAIN_DAYS])
        res = mm.walk_forward(self.d, cfg, lo, hi)
        obs = S.summarize_series(res["days"], res["pnl"], n_trials, trial_srs)
        obs["evaluator"] = self.EVALUATOR_VERSION
        stress = mm.walk_forward(self.d, cfg, lo, hi, fee_bps=mm.FEE_STRESS_BPS)
        touch = mm.walk_forward(self.d, mm.MMConfig(**{**cfg_dict, "fill": "touch"}), lo, hi)
        sym = res["pnl_sym"].sum(axis=1)
        obs.update(
            {
                "stress_fee_sharpe": round(S.sharpe(stress["pnl"]), 3),
                "touch_fill_sharpe": round(S.sharpe(touch["pnl"]), 3),
                "touch_fill_net_usd": round(float(touch["pnl"].sum()), 0),
                "fills_per_symbol_day": round(float(res["fills"].mean()), 1),
                "symbols_positive": int((sym > 0).sum()),
                "symbols": len(sym),
                "by_symbol": {s: round(float(v), 0) for s, v in zip(self.d.symbols, sym)},
                "chosen_params": res["chosen"][-3:] if cfg.fit else cfg.params,
                "n_params": self.n_params(cfg_dict),
            }
        )
        return obs

    def print_obs(self, aid, split, o):
        print(f"\n{aid} {split}: {o['days']} days {o['first']}..{o['last']}")
        print(
            f"  net ${o['net_usd']:+,.0f}  Sharpe {o['sharpe']:+.2f}  95% CI {o['sharpe_ci95']}  "
            f"PSR {o['psr']:.2f}  DSR {o['dsr']:.2f} ({o['n_trials']} trials)  max DD ${o['max_dd_usd']:,.0f}"
        )
        print(
            f"  stress fees (0.5 bps) Sharpe {o['stress_fee_sharpe']:+.2f};  lenient touch fills Sharpe "
            f"{o['touch_fill_sharpe']:+.2f} (${o['touch_fill_net_usd']:+,.0f});  {o['fills_per_symbol_day']} fills "
            f"per symbol-day; {o['symbols_positive']}/{o['symbols']} symbols positive"
        )
        print("  by symbol: " + "  ".join(f"{k} {v:+.0f}" for k, v in o["by_symbol"].items()))


# ---------------------------------------------------------------- pairs task
class PairsTask:
    name = "pairs"
    title = "Alpaca pairs research memory (daily replay of the live z-score rule)"
    # local daily data: 2021-04-26..2026-04-24; the first 252 days only warm up the gate
    splits = {"evolve": ("2022-04-26", "2024-12-31"), "gate": ("2025-01-01", "2026-04-24")}
    EVALUATOR_VERSION = 1

    def __init__(self):
        from src.research.alpaca import pairs

        self.P = pairs
        self.d = pairs.load()
        self.data_id = self.d.data_id
        self.default = pairs.PairsConfig().to_dict()

    def default_config(self):
        return dict(self.default)

    def n_params(self, cfg) -> int:
        """1 + the number of live settings an attempt changes (the live rule itself counts as 1)."""
        return 1 + sum(
            1
            for k, v in cfg.items()
            if k in self.default and v != self.default[k] and k not in ("cost_bps", "fill")
        )

    def evaluate(self, cfg_dict, split, n_trials, trial_srs):
        P = self.P
        lo, hi = self.splits[split]
        res = P.run(self.d, P.PairsConfig(**cfg_dict), lo, hi)
        obs = S.summarize_series(res["days"], res["pnl"], n_trials, trial_srs)
        obs["evaluator"] = self.EVALUATOR_VERSION
        alt = {
            k: P.run(self.d, P.PairsConfig(**{**cfg_dict, **v}), lo, hi)["pnl"]
            for k, v in {
                "zero": {"cost_bps": 0.0},
                "stress": {"cost_bps": 5.0},
                "close": {"fill": "close"},
            }.items()
        }
        trades = [t for r in res["per_pair"].values() for t in r["trades"]]
        done = [t for t in trades if t["reason"] != "open"]
        pnls = np.array([t["pnl"] for t in done]) if done else np.zeros(0)
        reasons, hows = {}, {}
        for t in done:
            reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
            hows[t["how"]] = hows.get(t["how"], 0) + 1
        by_pair = {k: round(float(r["pnl"].sum()), 0) for k, r in res["per_pair"].items()}
        stats = {k: r["stats"] for k, r in res["per_pair"].items()}
        days = max(1, len(res["days"]))
        in_mkt = sum(
            sum(t["held_days"] or 0 for t in r["trades"]) for r in res["per_pair"].values()
        )
        obs.update(
            {
                "zero_cost_net_usd": round(float(alt["zero"].sum()), 0),
                "stress_cost_sharpe": round(S.sharpe(alt["stress"]), 3),
                "close_fill_sharpe": round(S.sharpe(alt["close"]), 3),
                "close_fill_net_usd": round(float(alt["close"].sum()), 0),
                "trades": len(done),
                "open_at_end": len(trades) - len(done),
                "win_rate": round(float((pnls > 0).mean()), 3) if len(pnls) else None,
                "avg_trade_usd": round(float(pnls.mean()), 2) if len(pnls) else None,
                "avg_hold_days": round(float(np.mean([t["held_days"] for t in done])), 2)
                if done
                else None,
                "exit_reasons": dict(sorted(reasons.items(), key=lambda x: -x[1])),
                "entries_by": hows,
                "by_pair": by_pair,
                "pairs_positive": int(sum(v > 0 for v in by_pair.values())),
                "pairs": len(by_pair),
                "gate_open_pct": {
                    k: round(100 * s["gate_open_days"] / max(1, s["days"]), 1)
                    for k, s in stats.items()
                },
                "signal_days": int(sum(s["signal_days"] for s in stats.values())),
                "blocked": {
                    b: int(sum(s[b] for s in stats.values()))
                    for b in ("blocked_market", "blocked_leg", "blocked_momentum")
                },
                "neg_beta_entries": int(sum(1 for t in trades if t["beta"] < 0)),
                "leg2_ratio_max": round(max(s["leg2_ratio_max"] for s in stats.values()), 2),
                "calendar_days_held_per_pair_year": round(in_mkt / len(by_pair) / (days / 252), 1),
                "n_params": self.n_params(cfg_dict),
            }
        )
        return obs

    def print_obs(self, aid, split, o):
        print(f"\n{aid} {split}: {o['days']} days {o['first']}..{o['last']}")
        print(
            f"  net ${o['net_usd']:+,.0f}  Sharpe {o['sharpe']:+.2f}  95% CI {o['sharpe_ci95']}  "
            f"PSR {o['psr']:.2f}  DSR {o['dsr']:.2f} ({o['n_trials']} trials)  max DD ${o['max_dd_usd']:,.0f}"
        )
        wr = "n/a" if o["win_rate"] is None else f"{o['win_rate']:.0%}"
        print(
            f"  {o['trades']} trades ({o['open_at_end']} open at the end), win rate {wr}, avg "
            f"${o['avg_trade_usd']}, avg hold {o['avg_hold_days']} days; {o['signal_days']} gate-open signal days"
        )
        print(f"  exits {o['exit_reasons']}  entries {o['entries_by']}  blocked {o['blocked']}")
        print(
            f"  zero cost ${o['zero_cost_net_usd']:+,.0f};  5 bps Sharpe {o['stress_cost_sharpe']:+.2f};  "
            f"fill at the signal close Sharpe {o['close_fill_sharpe']:+.2f} (${o['close_fill_net_usd']:+,.0f})"
        )
        print(
            "  by pair: "
            + "  ".join(f"{k} {v:+.0f}" for k, v in o["by_pair"].items())
            + f"   gate open % {o['gate_open_pct']}"
        )
        print(
            "  by year: "
            + "  ".join(
                f"{y} "
                + ("n/a" if v["sharpe"] is None else f"{v['sharpe']:+.2f}")
                + f" (${v['net']:+,.0f})"
                for y, v in o["by_year"].items()
            )
            + f"   negative-beta entries {o['neg_beta_entries']}, max leg-2/leg-1 notional {o['leg2_ratio_max']}"
        )


# ---------------------------------------------------------------- live account (retrospective)
class LiveTask:
    """No backtests: the live paper account's own history, rebuilt from data/live_sessions.
    `rebuild` writes reports/alpaca/live/daily.csv and, on an empty ledger, the entries below."""

    name = "live"
    title = "Alpaca live paper account: what changed and what it earned (retrospective)"
    ROOT_CAUSES = [
        (
            "Inverted pairs convention: until 09-04 the hedge ratio, spread sign and RL action map were reversed, so "
            "entries bet on divergence and legs were mis-sized.",
            "commit 62fd3a2 diff; live log 'NVDA=2, AMD=12' (about $6k of AMD on a $5k account)",
        ),
        (
            "Untested sleeves: six sleeves went live on 06-26 without a backtest, and none can be backtested from the "
            "local data (it ends 2026-04-24 and covers 2 of 28 gap names, no sector ETFs, no VXX).",
            "daily_autorun.sh history; data/ inventory",
        ),
        (
            "State drift between processes: the 15:50 flatten closes gap_fade positions without updating its state "
            "file, so later 'exits' open real reverse positions.",
            "46 of 105 gap-name flatten closes mirror an earlier close of the same name; 672 'exit failed' lines",
        ),
        (
            "Clock: ET is hard-coded as UTC-4 (monday_session.py:38); since 11-02 the session starts at 09:16 EST, "
            "stops at 15:00 and flattens sleeves at 14:50.",
            "session logs since 2026-11-02",
        ),
        (
            "Unverifiable reporting: no fills or order ids are logged; the daily PDFs report end-minus-open session "
            "P&L and miss overnight moves.",
            "sum of 102 PDFs -$522 vs the equity path -$846; 32 of 134 sessions lack a session_end",
        ),
        (
            "Launch gating: sleeves start only after the synchronous RL pretrain and exit if the market is not yet "
            "open, so they silently skip days.",
            "gap_fade exited 'Market closed' on 70 of 122 days, vol_meanrev on 64 of 119",
        ),
    ]
    PERIODS = [  # (root cause, start, end, change, commit)
        (
            "RC1",
            "2026-06-08",
            "2026-06-25",
            {
                "pairs_bot": "10 default pairs at $250 a leg; hybrid signal (06-11); limit entries at mid (06-12); regime "
                "thresholds and multi-timeframe RL (06-13/15); z-score override (06-19); reversed convention"
            },
            "3718e3c, e355178",
        ),
        (
            "RC2",
            "2026-06-26",
            "2026-07-17",
            {
                "sleeves_on": "intraday scalp, order flow, gap fade, sector rotation, VXX mean reversion, factor model "
                "(signal only); selected pairs; news overlay on via .env; Friday flatten (06-30); 15:50 "
                "flatten of non-pair positions (07-13)"
            },
            "",
        ),
        (
            "RC2",
            "2026-07-20",
            "2026-09-03",
            {"sleeves_off": "intraday scalp and order flow switched off"},
            "",
        ),
        (
            "RC1",
            "2026-09-04",
            "2026-10-30",
            {"pairs_fix": "spread convention and RL action map fixed; 7-day max hold"},
            "62fd3a2",
        ),
        (
            "RC4",
            "2026-11-02",
            "2026-12-17",
            {
                "no_intended_change": "DST ends; the hard-coded UTC-4 shifts every session time by an hour"
            },
            "",
        ),
    ]

    def __init__(self):
        from src.research.alpaca import live

        self.L = live
        self.data_id = "data/live_sessions"

    def rebuild(self, led: Ledger) -> None:
        df = self.L.rebuild()
        out = OUT / "live" / "daily.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.round(2).to_csv(out)
        cols = df.attrs["sleeve_cols"]
        print(
            f"{len(df)} session days {df.index[0]}..{df.index[-1]}: equity {self.L.START_EQUITY:,.0f} -> "
            f"{df['close'].iloc[-1]:,.2f} ({df['day_pnl'].sum():+,.2f}); written to {out.relative_to(REPO)}"
        )
        m = df.groupby(df.index.str[:7])[cols + ["mtm", "day_pnl"]].sum()
        m.loc["total"] = m.sum()
        print(m.round(0).to_string())
        if led.attempts():
            print("\nledger already seeded; not adding entries again")
            return
        for h, e in self.ROOT_CAUSES:
            led.add_root_cause(h, e)
        for rc, a, b, change, commit in self.PERIODS:
            obs = self.L.window(df, a, b)
            aid = led.add_retrospective(
                rc,
                change,
                "as recorded in the session logs and git history; no "
                "prediction was written at the time",
                obs,
                self.data_id,
                a,
                b,
                commit,
            )
            print(
                f"{aid} {a}..{b} {rc}: net ${obs['net_usd']:+,.2f}, Sharpe {obs['sharpe']}, "
                f"realised by sleeve {obs['realised_by_sleeve']}"
            )


TASKS = {"mm": MMTask, "pairs": PairsTask, "live": LiveTask}


def score(o) -> float:
    return o["sharpe"] - COMPLEXITY_PENALTY * math.log10(max(o.get("n_params", 1), 1))


def ledger_for(task_name: str, title: str) -> Ledger:
    return Ledger(
        OUT / task_name / "ledger.jsonl",
        title=title,
        code_dirs=[REPO / "src" / "research" / "alpaca", REPO / "src" / "research" / "loop"],
        tracked="src/research/alpaca",
    )


def select(led: Ledger, candidates):
    atts = led.attempts()
    champ = led.champion()
    if champ is None:
        best = max(candidates, key=lambda a: score(atts[a]["observed"]))
        led.append({"event": "champion", "id": best, "reason": "first observed attempt (baseline)"})
        print(f"\n{best} is the first champion (baseline).")
        return best
    c = atts[champ]["observed"]
    passing = []
    for a in candidates:
        o = atts[a]["observed"]
        ok = score(o) >= score(c) + MARGIN
        yrs = sorted(set(o.get("by_year", {})) & set(c.get("by_year", {})))
        note = ""
        if len(yrs) >= 2:  # multi-year splits: must also lead in half the years
            ahead = sum(o["by_year"][y]["net"] > c["by_year"][y]["net"] for y in yrs) / len(yrs)
            ok = ok and ahead >= 0.5
            note = f", ahead in {ahead:.0%} of years"
        print(
            f"  {a}: score {score(o):+.3f} vs champion {champ} {score(c):+.3f}{note} -> "
            f"{'passes' if ok else 'kept as a record, not selected'}"
        )
        if ok:
            passing.append((score(o), a))
    if passing:
        best = max(passing)[1]
        led.append(
            {
                "event": "champion",
                "id": best,
                "previous": champ,
                "reason": f"complexity-penalised Sharpe beat {champ} by >= {MARGIN}",
            }
        )
        print(f"\nNew champion: {best}")
        return best
    print(f"\nChampion unchanged: {champ}")
    return champ


def do_try(task, led, cfg, root_cause, parent, edit, rationale, prediction, proposer):
    aid = led.open_attempt(
        cfg, root_cause, parent, edit, rationale, prediction, task.data_id, proposer
    )
    print(f"\n{aid}: {json.dumps(edit)}  (predicted Sharpe {prediction['sharpe']})", flush=True)
    prior = [
        a["observed"]["daily_sr"]
        for a in led.attempts().values()
        if a.get("observed") and a.get("split") == "evolve"
    ]
    try:
        obs = task.evaluate(cfg, "evolve", len(led.trials("evolve")), prior)
    except Exception as exc:
        led.append({"event": "attempt_failed", "id": aid, "error": repr(exc)[:500]})
        raise
    parent_obs = led.attempts().get(parent, {}).get("observed") if parent else None
    verdict = None
    if parent_obs and "sharpe" in parent_obs:
        dlt = obs["sharpe"] - parent_obs["sharpe"]
        verdict = "improved" if dlt > MARGIN else "regressed" if dlt < -MARGIN else "neutral"
    led.append(
        {
            "event": "attempt_observed",
            "id": aid,
            "observed": obs,
            "verdict": verdict,
            "prediction_error": round(obs["sharpe"] - prediction["sharpe"], 3),
        }
    )
    task.print_obs(aid, "evolve", obs)
    return aid


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("task", choices=sorted(TASKS))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("root-cause")
    p.add_argument("--hypothesis", required=True)
    p.add_argument("--evidence", default="")
    p = sub.add_parser("note")
    p.add_argument("text")
    p.add_argument("--extra-trials", type=int, default=0)
    p = sub.add_parser("try")
    p.add_argument("--root-cause", required=True)
    p.add_argument("--parent")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--rationale", required=True)
    p.add_argument("--predict-sharpe", type=float, required=True)
    p.add_argument("--predict", required=True)
    p.add_argument("--proposer", default="human")
    p = sub.add_parser("batch")
    p.add_argument("file")
    sub.add_parser("memory")
    sub.add_parser("status")
    p = sub.add_parser("gate")
    p.add_argument("--id", required=True)
    p = sub.add_parser("rescore")
    p.add_argument("--reason", required=True)
    p = sub.add_parser("select")
    p.add_argument("ids", nargs="+")
    p.add_argument("--reset-to")
    sub.add_parser("rebuild")  # live task only
    a = ap.parse_args()

    T = TASKS[a.task]
    led = ledger_for(T.name, T.title)
    if a.cmd == "root-cause":
        print(led.add_root_cause(a.hypothesis, a.evidence))
        return 0
    if a.cmd == "note":
        led.add_note(a.text, a.extra_trials)
        return 0
    if a.cmd == "memory":
        md = led.memory_markdown()
        (OUT / T.name / "MEMORY.md").write_text(md + "\n")
        print(md)
        return 0
    if a.cmd == "status":
        print(
            f"champion {led.champion()}; evolve trials {len(led.trials('evolve'))}; gate runs {len(led.trials('gate'))}"
        )
        for aid, at in led.attempts().items():
            o = at.get("observed") or {}
            ho = "  ".join(f"{k} Sharpe {v['sharpe']:+.2f}" for k, v in at["held_out"].items())
            sh = o.get("sharpe")
            print(
                f"  {aid} {at.get('split', 'evolve'):<6} {at['status']:<8} Sharpe "
                f"{sh if sh is None else f'{sh:+.2f}'}  {ho}  {json.dumps(at['edit'])[:90]}"
            )
        return 0

    task = T()
    if a.cmd == "rebuild" or a.task == "live":
        if a.task != "live" or a.cmd != "rebuild":
            raise SystemExit(
                "the live task only supports rebuild, note, root-cause, memory and status"
            )
        task.rebuild(led)
        return 0
    if a.cmd == "try":
        edit = parse_sets(a.set)
        base = led.attempts()[a.parent]["config"] if a.parent else task.default_config()
        aid = do_try(
            task,
            led,
            {**base, **edit},
            a.root_cause,
            a.parent,
            edit,
            a.rationale,
            {"sharpe": a.predict_sharpe, "text": a.predict},
            a.proposer,
        )
        select(led, [aid])
        return 0
    if a.cmd == "batch":
        props = json.loads(Path(a.file).read_text())
        if any("sharpe" not in pr.get("prediction", {}) for pr in props):
            raise SystemExit("each proposal needs prediction.sharpe")
        done = []
        for pr in props:
            parent = pr.get("parent") or led.champion()
            base = led.attempts()[parent]["config"] if parent else task.default_config()
            done.append(
                do_try(
                    task,
                    led,
                    {**base, **pr["edit"]},
                    pr["root_cause"],
                    parent,
                    pr["edit"],
                    pr["rationale"],
                    pr["prediction"],
                    pr.get("proposer", "human"),
                )
            )
        select(led, done)
        return 0
    if a.cmd == "rescore":
        led.append(
            {"event": "evaluator_change", "version": task.EVALUATOR_VERSION, "text": a.reason}
        )
        n = len(led.trials("evolve"))
        for aid, at in led.attempts().items():
            if at.get("split") != "evolve" or at["status"] != "observed":
                continue
            others = [
                x["observed"]["daily_sr"]
                for k, x in led.attempts().items()
                if k != aid and x.get("split") == "evolve" and x.get("observed")
            ]
            obs = task.evaluate(at["config"], "evolve", n, others)
            led.append(
                {
                    "event": "attempt_rescored",
                    "id": aid,
                    "observed": obs,
                    "verdict": None,
                    "prediction_error": round(obs["sharpe"] - at["prediction"]["sharpe"], 3),
                }
            )
            task.print_obs(aid, "evolve (rescored)", obs)
        return 0
    if a.cmd == "select":
        if a.reset_to:
            led.append(
                {"event": "champion", "id": a.reset_to, "reason": "reset before reselecting"}
            )
        select(led, a.ids)
        return 0
    if a.cmd == "gate":
        at = led.attempts()[a.id]
        prev = led.trials("gate")
        led.append({"event": "gate_opened", "id": a.id})
        obs = task.evaluate(
            at["config"], "gate", len(prev) + 1, [e["observed"]["daily_sr"] for e in prev]
        )
        led.append({"event": "gate_observed", "id": a.id, "observed": obs})
        task.print_obs(a.id, "gate", obs)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
