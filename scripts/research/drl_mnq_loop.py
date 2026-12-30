#!/usr/bin/env python3
"""Self-improving direct-RL research loop for MNQ (research only: it places no orders).

Two loops:
  inner  walk-forward retraining (src/research/drl_mnq/train.py). The weights re-learn
         on the trailing window every block of days.
  outer  edits to the training Config, proposed by a person or by Claude, written to the
         ledger with a prediction BEFORE they run, judged by a fixed evaluator, and kept
         whether they help or not (src/research/drl_mnq/ledger.py).

Usage:
  python scripts/research/drl_mnq_loop.py root-cause --hypothesis "..." [--evidence "..."]
  python scripts/research/drl_mnq_loop.py try --root-cause RC1 [--parent A0001] --set arch=mlp --set hidden=[32,32] \
         --rationale "..." --predict-sharpe 0.2 --predict "..." [--proposer claude]
  python scripts/research/drl_mnq_loop.py batch proposals.json     # k candidates, one selection
  python scripts/research/drl_mnq_loop.py note "..." [--extra-trials N]   # e.g. runs made outside the ledger
  python scripts/research/drl_mnq_loop.py rescore --reason "..."   # evaluator changed: rerun every attempt
  python scripts/research/drl_mnq_loop.py select A0002 A0003 [--reset-to A0001]
  python scripts/research/drl_mnq_loop.py memory                   # what the proposer may read
  python scripts/research/drl_mnq_loop.py status                   # what the human reads
  python scripts/research/drl_mnq_loop.py capacity --id A0016      # the same trades at larger sizes
  python scripts/research/drl_mnq_loop.py gate --id A0003          # promotion check on 2025..2026-07
  python scripts/research/drl_mnq_loop.py lockbox --id A0003 --human-ok   # the human opens it, once per day range
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.research.drl_mnq import data as D  # noqa: E402
from src.research.drl_mnq import evaluate as E  # noqa: E402
from src.research.drl_mnq.ledger import EVOLVE_SCORE_FROM, MAX_TRAIN_DAYS, RUNS, SPLITS, Ledger  # noqa: E402
from src.research.drl_mnq.train import Config, collapse_summary, walk_forward  # noqa: E402

ORB_CACHE = REPO / "reports" / "drl_mnq" / "cache" / "orb_daily.csv"

# Pre-registered selection rule (SIM's selector, written down before any result):
# a candidate replaces the champion only if its complexity-penalised evolve Sharpe
# beats the champion's by MARGIN and it is ahead in at least half the evolve years.
MARGIN = 0.10
COMPLEXITY_PENALTY = 0.10  # Sharpe per decade of parameters


def score(obs: dict, n_params: int) -> float:
    return obs["sharpe"] - COMPLEXITY_PENALTY * math.log10(max(n_params, 1))


def orb_daily() -> pd.Series:
    """Daily realistic-cost P&L of the RTH ORB (the strategy this would replace), cached."""
    if ORB_CACHE.exists():
        s = pd.read_csv(ORB_CACHE, dtype={"day": str}).set_index("day")["net"]
        return s
    spec = importlib.util.spec_from_file_location(
        "bt", REPO / "scripts" / "research" / "futures_orb_vwap_backtest.py"
    )
    bt = importlib.util.module_from_spec(spec)
    sys.modules["bt"] = bt
    spec.loader.exec_module(bt)
    old = pd.read_parquet(D.STORED)
    frames = [old]
    if D.IBKR.exists():
        new = pd.read_parquet(D.IBKR)
        frames.append(new[new["session_day"] > old["session_day"].max()].drop(columns=["contract"]))
    df = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["session_day", "sess_min"])
        .reset_index(drop=True)
    )
    trades = bt.backtest_orb(df, bt.RTH_OPEN, 15, bt.CASH_CLOSE - 15, 0.004, 1.5, "rth_orb")
    s = bt.trades_to_frame(trades, "MNQ").groupby("day")["net_usd_realistic"].sum().rename("net")
    ORB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    s.rename_axis("day").to_csv(ORB_CACHE)
    return s


def parse_sets(sets) -> dict:
    out = {}
    for s in sets or []:
        k, v = s.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def sizing(dd, cfg: Config, days) -> dict:
    """The evaluator's size arguments for these days; empty for one contract."""
    if cfg.contracts == 1:
        return {}
    i = dd.index_of(days[0])
    sl = slice(i, i + len(days))
    return {"contracts": cfg.contracts, "volume": dd.volume[sl], "sigma": dd.sigma[sl]}


def net_pnl(delta, price, slip: float, size: dict):
    pos = E.discrete(delta, size.get("contracts", 1))
    return E.day_pnl(pos, price, slip, **size)["net"].to_numpy()


def run_split(dd, cfg: Config, split: str, n_trials: int, trial_srs=None, after: str = None):
    """Walk forward from the start of the evolve split and summarise only `split` days."""
    if cfg.train_days > MAX_TRAIN_DAYS:
        raise ValueError(
            f"train_days {cfg.train_days} > {MAX_TRAIN_DAYS}: it could not be scored from {EVOLVE_SCORE_FROM}"
        )
    start = SPLITS["evolve"][0]
    end = SPLITS[split][1]
    res = walk_forward(dd, cfg, start, end)
    lo = max(EVOLVE_SCORE_FROM if split == "evolve" else SPLITS[split][0], after or "")
    keep = (res["days"] >= lo) & (res["days"] <= end)
    if split != "evolve":
        keep &= res["days"] > SPLITS["evolve"][1]
    days, delta, price = res["days"][keep], res["delta"][keep], res["price"][keep]
    if len(days) == 0:
        raise SystemExit(f"no {split} days to evaluate")
    size = sizing(dd, cfg, days)
    obs = E.summarize(days, delta, price, cfg.slip_ticks, n_trials, trial_srs, size=size)
    obs["pessimistic_sharpe"] = round(E.sharpe(net_pnl(delta, price, 2.0, size)), 3)
    i_first = dd.index_of(days[0])
    orb_pos = dd.X[i_first : i_first + len(days), :, dd.feature_names.index("orb_pos")]
    obs["benchmarks"] = E.benchmarks(days, price, cfg.slip_ticks, orb_daily(), orb_pos)
    if res.get("member_deltas") is not None:  # each seed alone: the seed noise
        keep_m = res["member_deltas"][:, keep]
        obs["member_sharpes"] = [
            round(E.sharpe(net_pnl(m, price, cfg.slip_ticks, size)), 3) for m in keep_m
        ]
    obs["n_params"] = res["n_params"]
    cs = collapse_summary(res.get("collapse"))
    if cs:
        obs["collapse"] = cs
    obs["train_seconds"] = round(res["seconds"], 1)
    return obs, res, days, delta, price


def save_run(dd, aid: str, tag: str, cfg: Config, obs: dict, days, delta, price, model=None):
    out = RUNS / aid
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    (out / f"{tag}_summary.json").write_text(json.dumps(obs, indent=2))
    size = sizing(dd, cfg, days)
    pnl = E.day_pnl(E.discrete(delta, cfg.contracts), price, cfg.slip_ticks, **size)
    pnl.insert(0, "day", days)
    pnl.to_csv(out / f"{tag}_daily.csv", index=False)
    np.savez_compressed(out / f"{tag}_positions.npz", days=days, delta=delta.astype(np.float32))
    if model is not None:
        import torch

        torch.save(model, out / "model_last.pt")  # state dicts, one per seed


def print_obs(title: str, obs: dict):
    b = obs["benchmarks"]
    print(f"\n{title}: {obs['days']} days {obs['first']}..{obs['last']}")
    print(
        f"  net ${obs['net_usd']:+,.0f} (gross ${obs['gross_usd']:+,.0f}, costs ${obs['cost_usd']:,.0f})  "
        f"Sharpe {obs['sharpe']:+.2f}  95% CI {obs['sharpe_ci95']}  pessimistic {obs['pessimistic_sharpe']:+.2f}"
    )
    print(
        f"  PSR {obs['psr']:.2f}  DSR {obs['dsr']:.2f} ({obs['n_trials']} trials)  shuffle p {obs['shuffle_p']}  "
        f"max DD ${obs['max_dd_usd']:,.0f}"
    )
    print(
        f"  {obs['contracts_per_day']} contracts/day, trades on {obs['days_traded_pct']}% of days, "
        f"in the market {obs['exposure_pct']}% of minutes; fractional-size Sharpe {obs['continuous_sharpe']:+.2f}"
    )
    print(
        "  by year: "
        + "  ".join(
            f"{y} {v['sharpe']:+.2f} (${v['net']:+,.0f})" for y, v in obs["by_year"].items()
        )
    )
    if obs.get("collapse"):
        c = obs["collapse"]
        print(
            f"  encoder effective rank by seed {c['median_erank_by_seed']}, collapsed refits "
            f"{c['collapsed_refit_share_by_seed']}, collapsed seeds {c['collapsed_seeds']}"
        )
    if obs.get("one_way_days_pct") is not None:
        print(f"  one-way days (same side all session): {obs['one_way_days_pct']}%")
    if obs.get("member_sharpes"):
        ms = obs["member_sharpes"]
        print(f"  each seed alone: {ms}  (spread {max(ms) - min(ms):.2f})")
    print(
        "  same days: "
        + "  ".join(f"{k} Sharpe {v['sharpe']:+.2f} (${v['net_usd']:+,.0f})" for k, v in b.items())
    )


def years_ahead(a: dict, b: dict) -> float:
    ys = sorted(set(a["by_year"]) & set(b["by_year"]))
    return sum(a["by_year"][y]["sharpe"] > b["by_year"][y]["sharpe"] for y in ys) / max(len(ys), 1)


def do_try(
    led: Ledger,
    dd,
    cfg_dict: dict,
    root_cause: str,
    parent,
    edit: dict,
    rationale: str,
    prediction: dict,
    proposer: str,
):
    cfg = Config.from_dict(cfg_dict)
    aid = led.open_attempt(
        cfg.to_dict(), root_cause, parent, edit, rationale, prediction, dd.data_id, proposer
    )
    print(f"\n{aid}: {json.dumps(edit)}  (predicted Sharpe {prediction['sharpe']})", flush=True)
    prior = [a["observed"]["daily_sr"] for a in led.attempts().values() if a.get("observed")]
    n_trials = len(led.trials("evolve"))
    try:
        obs, res, days, delta, price = run_split(dd, cfg, "evolve", n_trials, prior)
    except Exception as exc:  # a crash is a trial too
        led.append({"event": "attempt_failed", "id": aid, "error": repr(exc)[:500]})
        raise
    parent_obs = led.attempts().get(parent, {}).get("observed") if parent else None
    verdict = None
    if parent_obs:
        d = obs["sharpe"] - parent_obs["sharpe"]
        verdict = "improved" if d > MARGIN else "regressed" if d < -MARGIN else "neutral"
    led.append(
        {
            "event": "attempt_observed",
            "id": aid,
            "observed": obs,
            "verdict": verdict,
            "prediction_error": round(obs["sharpe"] - prediction["sharpe"], 3),
        }
    )
    save_run(dd, aid, "evolve", cfg, obs, days, delta, price, res["model"])
    print_obs(f"{aid} evolve", obs)
    return aid, obs


def select(led: Ledger, candidates):
    """Apply the pre-registered rule to the candidates; at most one becomes champion."""
    atts = led.attempts()
    champ = led.champion()
    if champ is None:
        best = max(
            candidates, key=lambda a: score(atts[a]["observed"], atts[a]["observed"]["n_params"])
        )
        led.append({"event": "champion", "id": best, "reason": "first observed attempt (baseline)"})
        print(f"\n{best} is the first champion (baseline).")
        return best
    c_obs = atts[champ]["observed"]
    c_score = score(c_obs, c_obs["n_params"])
    passing = []
    for a in candidates:
        o = atts[a]["observed"]
        s, ahead = score(o, o["n_params"]), years_ahead(o, c_obs)
        ok = s >= c_score + MARGIN and ahead >= 0.5
        print(
            f"  {a}: score {s:+.3f} vs champion {champ} {c_score:+.3f}, ahead in {ahead:.0%} of years"
            f" -> {'passes' if ok else 'kept as a record, not selected'}"
        )
        if ok:
            passing.append((s, a))
    if passing:
        best = max(passing)[1]
        led.append(
            {
                "event": "champion",
                "id": best,
                "previous": champ,
                "reason": f"score beat {champ} by >= {MARGIN} and ahead in >= half the years",
            }
        )
        print(f"\nNew champion: {best}")
        return best
    print(f"\nChampion unchanged: {champ}")
    return champ


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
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
    p.add_argument(
        "--no-select", action="store_true", help="record results only; run select afterwards"
    )
    p = sub.add_parser("rescore", help="rerun every observed attempt under the current evaluator")
    p.add_argument("--reason", required=True)
    p = sub.add_parser(
        "select", help="apply the selection rule to these attempts against the champion"
    )
    p.add_argument("ids", nargs="+")
    p.add_argument("--reset-to", help="first make this attempt champion")
    sub.add_parser("memory")
    sub.add_parser("status")
    p = sub.add_parser(
        "capacity", help="reprice an attempt's saved evolve positions at larger sizes"
    )
    p.add_argument("--id", required=True)
    p.add_argument("--sizes", default="1,2,5,10,25,50,100,250")
    p = sub.add_parser("gate")
    p.add_argument("--id", required=True)
    p = sub.add_parser("lockbox")
    p.add_argument("--id", required=True)
    p.add_argument(
        "--human-ok",
        action="store_true",
        help="the person running the loop, not the proposer, has decided to spend the lockbox",
    )
    a = ap.parse_args()

    led = Ledger()
    if a.cmd == "root-cause":
        print(led.add_root_cause(a.hypothesis, a.evidence))
        return 0
    if a.cmd == "note":
        led.add_note(a.text, a.extra_trials)
        return 0
    if a.cmd == "memory":
        md = led.memory_markdown()
        (RUNS.parent / "MEMORY.md").write_text(md + "\n")
        print(md)
        return 0
    if a.cmd == "status":
        atts = led.attempts()
        print(
            f"champion {led.champion()}; evolve trials {len(led.trials('evolve'))} (incl. runs outside the ledger); gate runs {len(led.trials('gate'))}; "
            f"lockbox used through {led.lockbox_used_through() or 'never opened'}"
        )
        for aid, at in atts.items():
            o = at.get("observed") or {}
            ho = "  ".join(f"{k} Sharpe {v['sharpe']:+.2f}" for k, v in at["held_out"].items())
            print(
                f"  {aid} {at['status']:<8} evolve Sharpe {o.get('sharpe', float('nan')):+.2f}  {ho}  {json.dumps(at['edit'])}"
            )
        return 0

    dd = D.load_days()
    print(
        f"data {dd.data_id}: {len(dd.days)} days {dd.days[0]}..{dd.days[-1]} "
        f"({len(dd.dropped_days)} short days dropped), {len(dd.feature_names)} features",
        flush=True,
    )

    if a.cmd == "capacity":  # the same trades at another size: no new trial, evolve days only
        z = np.load(RUNS / a.id / "evolve_positions.npz")
        i = dd.index_of(str(z["days"][0]))
        sl = slice(i, i + len(z["days"]))
        if not np.array_equal(dd.days[sl], z["days"]):
            raise SystemExit("the saved positions are from other days than the data")
        sizes = [int(s) for s in a.sizes.split(",")]
        t = E.capacity(z["delta"].astype(float), dd.price[sl], dd.volume[sl], dd.sigma[sl], sizes)
        print(t.round(2).to_string(index=False))
        print("Impact uses stock estimates, not our own futures fills: read it as a rough guide.")
        return 0

    if a.cmd == "try":
        edit = parse_sets(a.set)
        base = led.attempts()[a.parent]["config"] if a.parent else Config().to_dict()
        aid, _ = do_try(
            led,
            dd,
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
        for pr in props:  # every prediction is in the ledger before any run
            if "sharpe" not in pr.get("prediction", {}):
                raise SystemExit("each proposal needs prediction.sharpe")
        done = []
        for pr in props:
            parent = pr.get("parent") or led.champion()
            base = led.attempts()[parent]["config"] if parent else Config().to_dict()
            aid, _ = do_try(
                led,
                dd,
                {**base, **pr["edit"]},
                pr["root_cause"],
                parent,
                pr["edit"],
                pr["rationale"],
                pr["prediction"],
                pr.get("proposer", "human"),
            )
            done.append(aid)
        if a.no_select:
            print("\nNot selecting (--no-select): " + " ".join(done))
            return 0
        select(led, done)
        return 0

    if a.cmd == "rescore":
        led.append({"event": "evaluator_change", "version": E.EVALUATOR_VERSION, "text": a.reason})
        n_trials = len(led.trials("evolve"))
        for aid, at in led.attempts().items():
            if at["status"] != "observed":
                continue
            cfg = Config.from_dict(at["config"])
            others = [
                x["observed"]["daily_sr"]
                for k, x in led.attempts().items()
                if k != aid and x.get("observed")
            ]
            obs, res, days, delta, price = run_split(dd, cfg, "evolve", n_trials, others)
            parent = led.attempts().get(at["parent"], {}).get("observed") if at["parent"] else None
            verdict = None
            if parent and parent.get("evaluator") == E.EVALUATOR_VERSION:
                d = obs["sharpe"] - parent["sharpe"]
                verdict = "improved" if d > MARGIN else "regressed" if d < -MARGIN else "neutral"
            led.append(
                {
                    "event": "attempt_rescored",
                    "id": aid,
                    "observed": obs,
                    "verdict": verdict,
                    "prediction_error": round(obs["sharpe"] - at["prediction"]["sharpe"], 3),
                }
            )
            save_run(dd, aid, "evolve", cfg, obs, days, delta, price, res["model"])
            print_obs(f"{aid} evolve (rescored)", obs)
        return 0

    if a.cmd == "select":
        if a.reset_to:
            led.append(
                {"event": "champion", "id": a.reset_to, "reason": "reset before reselecting"}
            )
        select(led, a.ids)
        return 0

    if a.cmd in ("gate", "lockbox"):
        at = led.attempts()[a.id]
        cfg = Config.from_dict(at["config"])
        after = None
        if a.cmd == "lockbox":
            if not a.human_ok:
                raise SystemExit(
                    "The lockbox is opened by the human only: rerun with --human-ok if that is you."
                )
            after = led.lockbox_used_through()
            if after:
                print(f"Days up to {after} were used by an earlier opening; only later days count.")
        prev = led.trials(a.cmd)
        srs = [e["observed"]["daily_sr"] for e in prev]
        led.append({"event": f"{a.cmd}_opened", "id": a.id})
        if a.cmd == "lockbox":
            res = walk_forward(dd, cfg, SPLITS["evolve"][0], SPLITS["lockbox"][1])
            keep = res["days"] > max(SPLITS["gate"][1], after or "")
            days, delta, price = res["days"][keep], res["delta"][keep], res["price"][keep]
            if len(days) == 0:
                raise SystemExit("no unused lockbox days")
            size = sizing(dd, cfg, days)
            obs = E.summarize(days, delta, price, cfg.slip_ticks, len(prev) + 1, srs, size=size)
            obs["pessimistic_sharpe"] = round(E.sharpe(net_pnl(delta, price, 2.0, size)), 3)
            obs["benchmarks"] = E.benchmarks(days, price, cfg.slip_ticks, orb_daily())
        else:
            obs, res, days, delta, price = run_split(dd, cfg, "gate", len(prev) + 1, srs)
        led.append({"event": f"{a.cmd}_observed", "id": a.id, "observed": obs})
        save_run(dd, a.id, a.cmd, cfg, obs, days, delta, price)
        print_obs(f"{a.id} {a.cmd}", obs)
        print(
            "\nPre-registered bar for paper trading: gate DSR >= 0.95, gate pessimistic-cost Sharpe > 0, "
            "and better than the ORB on the same days. Live money needs a separate decision."
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
