"""Outer loop memory, after Self-Improvement Memory (Yu et al. 2026, arXiv 2611.18856).

An append-only JSONL file. Each attempt is one edit to the training Config with:

  root cause   the hypothesis about why the current champion falls short (c_i)
  edit         the Config change and the rationale for it (a_ij)
  prediction   written BEFORE the run; the evaluator then writes the observed result (o_ij)
  provenance   git commit, code hash, data hash, parent attempt, trial number (p_ij)

Attempts are grouped by root cause, and regressions are kept: SIM found that
recording failed edits is what stops the optimizer repeating them.

Splits, after the RSI survey's verification guidance (arXiv 2607.07663):

  evolve   2019 .. 2024. The only results the proposer may see.
  gate     2025-01 .. 2026-07-24. Run only to promote a champion; every run is
           counted, and the results are kept out of the proposer's view.
  lockbox  2026-07-27 onward (the IBKR data and every new day). Opened only by
           the human, and each opening uses up the days it covers.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from . import data as D

LEDGER = D.REPO / "reports" / "drl_mnq" / "ledger.jsonl"
RUNS = D.REPO / "reports" / "drl_mnq" / "runs"

SPLITS = {
    "evolve": ("2019-01-01", "2024-12-31"),
    "gate": ("2025-01-01", "2026-07-24"),
    "lockbox": ("2026-07-25", "2099-12-31"),
}
HIDDEN_FROM_PROPOSER = ("gate", "lockbox")
# Evolve results are scored from this day on, for every attempt, so attempts with
# different training windows are compared on the same days. 256 sessions precede it.
EVOLVE_SCORE_FROM = "2020-07-01"
MAX_TRAIN_DAYS = 250


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def git_state() -> Dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=D.REPO, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("rev-parse", "--short", "HEAD"),
            "module_tracked": bool(run("ls-files", "src/research/drl_mnq"))}


class Ledger:
    def __init__(self, path: Path = LEDGER):
        self.path = Path(path)

    # ---- storage -------------------------------------------------------
    def events(self) -> List[Dict]:
        if not self.path.exists():
            return []
        with self.path.open() as f:
            return [json.loads(line) for line in f if line.strip()]

    def append(self, event: Dict) -> Dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        event = {"ts": _now(), **event}
        with self.path.open("a") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")
        return event

    # ---- derived state -------------------------------------------------
    def attempts(self) -> Dict[str, Dict]:
        out: Dict[str, Dict] = {}
        for e in self.events():
            if e["event"] == "attempt_opened":
                out[e["id"]] = {**e, "observed": None, "status": "running", "held_out": {}}
            elif e["event"] in ("attempt_observed", "attempt_rescored") and e["id"] in out:
                out[e["id"]].update(observed=e["observed"], status="observed", verdict=e.get("verdict"))
            elif e["event"] == "attempt_failed" and e["id"] in out:
                out[e["id"]].update(status="failed", error=e.get("error"))
            elif e["event"] in ("gate_observed", "lockbox_observed") and e["id"] in out:
                out[e["id"]]["held_out"][e["event"].split("_")[0]] = e["observed"]
        return out

    def root_causes(self) -> Dict[str, Dict]:
        return {e["id"]: e for e in self.events() if e["event"] == "root_cause"}

    def evaluator_notes(self) -> List[Dict]:
        return [e for e in self.events() if e["event"] == "evaluator_change"]

    def champion(self) -> Optional[str]:
        champ = None
        for e in self.events():
            if e["event"] == "champion":
                champ = e["id"]
        return champ

    def trials(self, split: str) -> List[Dict]:
        """Every evaluation on a split, including failed and superseded ones (for the DSR)."""
        if split == "evolve":
            extra = [{"id": e["id"], "note": e["text"]} for e in self.events()
                     if e["event"] == "note" for _ in range(e.get("extra_trials", 0))]
            return [a for a in self.attempts().values()] + extra
        return [e for e in self.events() if e["event"] == f"{split}_observed"]

    def lockbox_used_through(self) -> Optional[str]:
        last = None
        for e in self.events():
            if e["event"] == "lockbox_observed":
                last = max(last or "", e["observed"]["last"])
        return last

    # ---- writes ----------------------------------------------------------
    def add_note(self, text: str, extra_trials: int = 0) -> None:
        """Free text for the memory; extra_trials counts evaluations made outside the ledger."""
        self.append({"event": "note", "id": f"N{sum(e['event'] == 'note' for e in self.events()) + 1}",
                     "text": text, "extra_trials": int(extra_trials)})

    def add_root_cause(self, hypothesis: str, evidence: str = "") -> str:
        rid = f"RC{len(self.root_causes()) + 1}"
        self.append({"event": "root_cause", "id": rid, "hypothesis": hypothesis, "evidence": evidence})
        return rid

    def open_attempt(self, config: Dict, root_cause: str, parent: Optional[str], edit: Dict,
                     rationale: str, prediction: Dict, data_id: str, proposer: str) -> str:
        if root_cause not in self.root_causes():
            raise ValueError(f"unknown root cause {root_cause}")
        for key in ("sharpe", "text"):
            if key not in prediction:
                raise ValueError(f"prediction needs '{key}' (it is recorded before the run)")
        aid = f"A{len(self.attempts()) + 1:04d}"
        self.append({"event": "attempt_opened", "id": aid, "root_cause": root_cause, "parent": parent,
                     "edit": edit, "config": config, "rationale": rationale, "prediction": prediction,
                     "split": "evolve",
                     "provenance": {"git": git_state(), "code": code_hash(), "data": data_id,
                                    "proposer": proposer, "trial": len(self.attempts()) + 1}})
        return aid

    # ---- views -----------------------------------------------------------
    def memory_markdown(self) -> str:
        """The proposer's view: every attempt on the evolve split, grouped by root cause.
        Gate and lockbox results are left out on purpose."""
        attempts = self.attempts()
        champ = self.champion()
        lines = ["# DRL-MNQ research memory (evolve split only)", "",
                 f"Champion: {champ or 'none'}.  Evolve trials so far: {len(self.trials('evolve'))}.", ""]
        for e in self.evaluator_notes():
            lines += [f"Evaluator change ({e['ts'][:10]}, v{e['version']}): {e['text']}", ""]
        notes = [e for e in self.events() if e["event"] == "note"]
        if notes:
            lines += ["## Notes"] + [f"- {e['id']}: {e['text']}"
                                     + (f" (counted as {e['extra_trials']} trials)" if e.get("extra_trials") else "")
                                     for e in notes] + [""]
        for rid, rc in self.root_causes().items():
            lines += [f"## {rid}: {rc['hypothesis']}"]
            if rc.get("evidence"):
                lines += [f"Evidence: {rc['evidence']}"]
            for aid, a in attempts.items():
                if a["root_cause"] != rid:
                    continue
                o = a.get("observed") or {}
                pred = a["prediction"]
                lines += ["", f"### {aid}{' (champion)' if aid == champ else ''}  parent {a['parent']}  "
                              f"[{a['status']}{', ' + a['verdict'] if a.get('verdict') else ''}]",
                          f"- edit: `{json.dumps(a['edit'])}`",
                          f"- rationale: {a['rationale']}",
                          f"- predicted: Sharpe {pred['sharpe']}; {pred['text']}"]
                if o:
                    lines += [f"- observed: Sharpe {o['sharpe']} (CI {o['sharpe_ci95']}), net ${o['net_usd']:,.0f}, "
                              f"DSR {o['dsr']} over {o['n_trials']} trials, shuffle p {o['shuffle_p']}, "
                              f"{o['contracts_per_day']} contracts/day, max DD ${o['max_dd_usd']:,.0f}",
                              *( [f"- each seed alone: {o['member_sharpes']}"] if o.get("member_sharpes") else [] ),
                              *( [f"- encoder collapse check: {o['collapse']}"] if o.get("collapse") else [] ),
                              f"- by year: " + ", ".join(f"{y} {v['sharpe']:+.2f}" for y, v in o['by_year'].items())]
                elif a["status"] == "failed":
                    lines += [f"- failed: {a.get('error')}"]
                p = a["provenance"]
                lines += [f"- provenance: code {p['code']}, data {p['data']}, git {p['git']['commit']}, "
                          f"proposer {p['proposer']}, trial {p['trial']}"]
            lines.append("")
        return "\n".join(lines)
