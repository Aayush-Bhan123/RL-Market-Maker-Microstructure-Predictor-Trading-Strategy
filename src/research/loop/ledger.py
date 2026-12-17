"""Research memory shared by every self-improvement loop in this repo.

After Self-Improvement Memory (SIM; Yu et al. 2026, arXiv 2611.18856): an append-only
JSONL file in which each attempt is one edit, recorded with

  root cause   the hypothesis about why the current champion falls short (SIM's c_i)
  edit         the change and the rationale for it (a_ij)
  prediction   written BEFORE the run; the evaluator then writes the observed result (o_ij)
  provenance   git commit, code hash, data hash, parent attempt, trial number (p_ij)

Attempts are grouped by root cause, and regressions are kept: SIM found that the record
of failed edits is what stops an optimizer repeating them.

Guard rails, after the recursive self-improvement survey (Chen, Wang & Qu 2026, arXiv
2607.07663): the proposer sees only the evolve split; gate and lockbox results are kept out
of its view; every evaluation counts as a trial (the evaluator deflates the Sharpe ratio by
the trial count); and changes to the evaluator itself are logged as events of their own.

Two kinds of attempt:
  evolve         a backtest of an edit, predicted before it runs (counts as a trial);
  retrospective  a change that already went live before this ledger existed. No prediction
                 was made at the time, and the observed result comes from live records.
                 These do not count as backtest trials.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional

REPO = Path(__file__).resolve().parents[3]


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def code_hash(dirs: Iterable[Path]) -> str:
    h = hashlib.sha256()
    for d in dirs:
        for p in sorted(Path(d).glob("*.py")):
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def git_state(repo: Path = REPO, tracked: str = "") -> Dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""
    out = {"commit": run("rev-parse", "--short", "HEAD")}
    if tracked:
        out["module_tracked"] = bool(run("ls-files", tracked))
    return out


class Ledger:
    title = "Research memory"

    def __init__(self, path: Path, title: Optional[str] = None, code_dirs: Iterable[Path] = (),
                 tracked: str = ""):
        self.path = Path(path)
        if title:
            self.title = title
        self.code_dirs = [Path(d) for d in code_dirs]
        self.tracked = tracked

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

    def code_hash(self) -> str:
        return code_hash(self.code_dirs)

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
        """Every evaluation on a split, including failed and superseded ones (for the DSR).
        Retrospective (live) entries are not backtest trials."""
        if split == "evolve":
            extra = [{"id": e["id"], "note": e["text"]} for e in self.events()
                     if e["event"] == "note" for _ in range(e.get("extra_trials", 0))]
            return [a for a in self.attempts().values() if a.get("split", "evolve") == "evolve"] + extra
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

    def _n_evolve(self) -> int:
        return sum(a.get("split", "evolve") == "evolve" for a in self.attempts().values())

    def _provenance(self, data_id: str, proposer: str, **extra) -> Dict:
        return {"git": git_state(REPO, self.tracked), "code": self.code_hash(), "data": data_id,
                "proposer": proposer, "trial": self._n_evolve() + 1, **extra}

    def open_attempt(self, config: Dict, root_cause: str, parent: Optional[str], edit: Dict,
                     rationale: str, prediction: Dict, data_id: str, proposer: str) -> str:
        if root_cause not in self.root_causes():
            raise ValueError(f"unknown root cause {root_cause}")
        for key in ("sharpe", "text"):
            if key not in prediction:
                raise ValueError(f"prediction needs '{key}' (it is recorded before the run)")
        prov = self._provenance(data_id, proposer)
        aid = f"A{self._n_evolve() + 1:04d}"
        self.append({"event": "attempt_opened", "id": aid, "root_cause": root_cause, "parent": parent,
                     "edit": edit, "config": config, "rationale": rationale, "prediction": prediction,
                     "split": "evolve", "provenance": prov})
        return aid

    def add_retrospective(self, root_cause: str, change: Dict, rationale: str, observed: Dict,
                          source: str, live_from: str, live_to: str, commit: str = "",
                          kind: str = "live") -> str:
        """Something that happened before this ledger existed: a change that went live (kind
        "live", outcome from live records) or an earlier research run (kind "past", outcome from
        its committed results). No prediction existed at the time."""
        if root_cause not in self.root_causes():
            raise ValueError(f"unknown root cause {root_cause}")
        if kind not in ("live", "past"):
            raise ValueError("kind must be live or past")
        prefix = "L" if kind == "live" else "P"
        aid = f"{prefix}{sum(a.get('split') == kind for a in self.attempts().values()) + 1:04d}"
        self.append({"event": "attempt_opened", "id": aid, "root_cause": root_cause, "parent": None,
                     "edit": change, "config": {}, "rationale": rationale, "split": kind,
                     "prediction": {"sharpe": None, "text": "none recorded at the time (retrospective entry)"},
                     "provenance": {"git": {"commit": commit}, "code": "", "data": source,
                                    "proposer": "live history" if kind == "live" else "earlier research",
                                    "trial": None, "live_from": live_from, "live_to": live_to}})
        self.append({"event": "attempt_observed", "id": aid, "observed": observed, "verdict": None})
        return aid

    # ---- views -----------------------------------------------------------
    def format_observed(self, o: Dict) -> List[str]:
        """One or two memory lines for an observed result; subclasses add their own fields."""
        parts = []
        if "sharpe" in o:
            parts.append(f"Sharpe {o['sharpe']}" + (f" (CI {o['sharpe_ci95']})" if "sharpe_ci95" in o else ""))
        for k, fmt in (("net_usd", "net ${:,.0f}"), ("net_return_pct", "net {:+.2f}%"),
                       ("shuffle_p", "shuffle p {}"),
                       ("max_dd_usd", "max DD ${:,.0f}"), ("max_dd_pct", "max DD {:.2f}%"),
                       ("days", "{} days")):
            if o.get(k) is not None:
                parts.append(fmt.format(o[k]))
        if o.get("dsr") is not None:
            parts.append(f"DSR {o['dsr']}" + (f" over {o['n_trials']} trials" if "n_trials" in o else ""))
        lines = ["- observed: " + ", ".join(parts)] if parts else []
        if o.get("note"):
            lines.append(f"- note: {o['note']}")
        if o.get("by_year"):
            lines.append("- by year: " + ", ".join(
                f"{y} " + ("n/a" if v.get("sharpe") is None or v["sharpe"] != v["sharpe"] else f"{v['sharpe']:+.2f}")
                + (f" (${v['net']:+,.0f})" if "net" in v else "") for y, v in o["by_year"].items()))
        return lines

    def memory_markdown(self) -> str:
        """The proposer's view: evolve attempts and live history, grouped by root cause.
        Gate and lockbox results are left out on purpose."""
        attempts = self.attempts()
        champ = self.champion()
        lines = [f"# {self.title} (evolve split and live history only)", "",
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
                kind = {"live": " live", "past": " past research"}.get(a.get("split"), "")
                lines += ["", f"### {aid}{kind}{' (champion)' if aid == champ else ''}  parent {a['parent']}  "
                              f"[{a['status']}{', ' + a['verdict'] if a.get('verdict') else ''}]",
                          f"- edit: `{json.dumps(a['edit'])}`",
                          f"- rationale: {a['rationale']}",
                          f"- predicted: Sharpe {pred['sharpe']}; {pred['text']}"]
                if o:
                    lines += self.format_observed(o)
                elif a["status"] == "failed":
                    lines += [f"- failed: {a.get('error')}"]
                p = a["provenance"]
                extra = (f", {'live' if a.get('split') == 'live' else 'ran'} {p['live_from']}..{p['live_to']}"
                         if p.get("live_from") else "")
                lines += [f"- provenance: code {p['code'] or '-'}, data {p['data']}, git {p['git'].get('commit') or '-'}, "
                          f"proposer {p['proposer']}, trial {p['trial']}{extra}"]
            lines.append("")
        return "\n".join(lines)
