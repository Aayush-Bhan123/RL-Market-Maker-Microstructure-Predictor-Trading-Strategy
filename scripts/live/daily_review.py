#!/usr/bin/env python3
"""Daily review of the trading bot (agent phase 1, docs/agent_automation_plan.md).

Reads the day's logs, runs checks that each come from a bug found in the logs, writes a digest
(reports/agent/digest_<date>.json) and a short brief (reports/agent/brief_<date>.md) and shows a
macOS notification. The brief is one Claude call through `claude -p` with no tools and no broker
credentials; if it fails, or agents/STOP exists, a plain summary is written instead.

Read-only: it never talks to the broker and never changes the bot's state or code.

    python3 scripts/live/daily_review.py                                    # today
    python3 scripts/live/daily_review.py --date 2026-12-21 --no-brief --no-notify
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.live import desk_book  # noqa: E402
from src.live.notify import notify  # noqa: E402

ET = ZoneInfo("America/New_York")
LOG_DIR = REPO / "data" / "live_sessions"
STATE_PATH = REPO / "data" / "strategy_state" / "gap_fade.json"
OUT_DIR = REPO / "reports" / "agent"
RUNS_PATH = REPO / "data" / "agent_runs" / "runs.jsonl"
STOP_FILE = REPO / "agents" / "STOP"
START_EQUITY = 5000.0  # paper account on 2026-06-08
MAX_GAP_MINUTES = 3  # the session polls every minute
ERROR_EVENTS = (
    "cycle_error",
    "bot_error",
    "snapshot_error",
    "flatten_error",
    "sleeve_flatten_error",
)

SYSTEM_PROMPT = (
    "You write short daily briefs about a paper-trading bot for its owner. "
    "Use only facts in the JSON you are given; never guess numbers or causes."
)
INSTRUCTION = (
    "Write the brief for the day in the JSON on stdin. Start with the day's profit or "
    "loss and whether anything needs the owner's attention. Then what traded, in a few "
    "short lines. Then every failed check and what it means for the bot. Plain English, "
    "under 200 words, no headings. Positive numbers are gains."
)


# ----------------------------------------------------------------- reading the logs
def redact(text: str) -> str:
    """Drop anything that looks like a credential, an email address or the home directory."""
    text = text.replace(str(Path.home()), "~")
    text = re.sub(r"sk-ant-[A-Za-z0-9_\-]+", "[key]", text)
    text = re.sub(r"\b(PK|AK)[A-Z0-9]{16,}\b", "[key]", text)
    text = re.sub(
        r"(?i)(api[_-]?secret|api[_-]?key|token|password)(\s*[=:]\s*)\S+", r"\1\2[hidden]", text
    )
    return re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", text)


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _events(path: Path) -> list:
    out = []
    for line in _read(path).splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _minutes(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:5])


def _pairs_of(events: list) -> list:
    start = next((e for e in events if e["event"] == "session_start"), {})
    return [tuple(p.split("/")) for p in start.get("pairs", [])]


# ----------------------------------------------------------------- digest
def build_digest(day: str, log_dir: Path = None, state_path: Path = None) -> dict:
    log_dir, state_path = log_dir or LOG_DIR, state_path or STATE_PATH
    events = _events(log_dir / f"session_{day}.jsonl")
    autorun = _read(log_dir / f"autorun_{day}.log")
    logs = {n: _read(log_dir / f"{n}_{day}.log") for n in ("gap_fade", "vol_meanrev", "rotation")}
    d = {"date": day, "weekday": date.fromisoformat(day).strftime("%A")}
    if not events and "Market closed today" in autorun:
        d["holiday"] = True
        return d

    def first(name):
        return next((e for e in events if e["event"] == name), None)

    start, opened = first("session_start") or {}, first("market_open") or {}
    end = next((e for e in reversed(events) if e["event"] == "session_end"), {})
    snaps = [e for e in events if e["event"] == "snapshot"]
    positions = end.get("positions")
    if positions is None:
        positions = [{"symbol": s} for s in (snaps[-1]["positions"] if snaps else [])]

    gaps = [
        [a["ts_et"][:5], b["ts_et"][:5]]
        for a, b in zip(snaps, snaps[1:])
        if _minutes(b["ts_et"]) - _minutes(a["ts_et"]) > MAX_GAP_MINUTES
    ]
    d["session"] = {
        "start_logged": bool(start),
        "open_logged": bool(opened),
        "end_logged": bool(end),
        "open": start.get("market_open"),
        "close": start.get("market_close"),
        "hours_source": start.get("hours_source"),
        "next_session": start.get("next_session"),
        "first_cycle": snaps[0]["ts_et"][:5] if snaps else None,
        "last_cycle": snaps[-1]["ts_et"][:5] if snaps else None,
        "cycles": len(snaps),
        "gaps": gaps,
    }

    equity_close = end.get("equity", snaps[-1].get("equity") if snaps else None)
    session_pnl = end.get("session_pnl", snaps[-1].get("session_pnl") if snaps else None)
    overnight = end.get("overnight_pnl")
    if overnight is None:
        overnight = (first("overnight_pnl") or {}).get("overnight_pnl")

    def money(v):
        return None if v is None else round(float(v), 2)

    d["pnl"] = {
        "equity_at_open": money(opened.get("equity")),
        "equity_at_close": money(equity_close),
        "session": money(session_pnl),
        "overnight": money(overnight),
        "day": money(None if session_pnl is None else session_pnl + (overnight or 0)),
        "since_start": money(None if equity_close is None else equity_close - START_EQUITY),
    }

    actions = [e for e in events if e["event"] == "bot_action"]
    gate_counts = Counter(e["pair"] for e in actions if "[GATE]" in e["message"])
    last_signal = {}
    for e in actions:
        m = re.search(r"z=([+-]?[\d.]+) signal=(\w+) state=(\w+)", e["message"])
        if m:
            last_signal[e["pair"]] = f"z={m.group(1)} {m.group(2)}, {m.group(3)}"
    trade_words = ("Opening", "Closing", "[ENTRY]", "[SIZE]", "[ORDERS]")
    d["pairs"] = {
        "traded_list": [f"{a}/{b}" for a, b in _pairs_of(events)],
        "passed_daily_test": sorted(
            {
                e["pair"]
                for e in actions
                if "[GATE]" in e["message"] and "hedge ratio" in e["message"]
            }
        ),
        "last_signal": last_signal,
        "actions": [
            f"{e['ts_et'][:5]} {e['pair']}: {e['message'].strip()}"
            for e in actions
            if any(w in e["message"] for w in trade_words)
        ][:30],
        "tests_per_pair": dict(gate_counts),
    }

    gap = logs["gap_fade"]
    d["gap_fade"] = {
        "entries": [
            {"symbol": s, "side": side, "gap_pct": float(g), "qty": int(q)}
            for s, side, g, q in re.findall(
                r"\[(\w+)\] FADE (short|long): gap=([+-][\d.]+)% .*?qty=(\d+)", gap
            )
        ],
        "exits": [
            {"symbol": s, "side": side, "why": why}
            for s, side, why in re.findall(r"\[(\w+)\] CLOSE (short|long) \((.*?)\) qty=", gap)
        ],
    }
    d["sector_rotation"] = [
        {"side": side, "symbol": s, "qty": int(q)}
        for side, s, q in re.findall(r"OPEN (LONG|SHORT)\s+(\w+) x(\d+)", logs["rotation"])
    ]
    vxx = [ln.strip() for ln in logs["vol_meanrev"].splitlines() if "SIGNAL" in ln or "SHORT" in ln]
    d["vxx"] = vxx[-1] if vxx else None
    d["flattens"] = [
        f"{e['ts_et'][:5]} {e['event']}: {e.get('symbol') or e.get('reason', '')}"
        for e in events
        if e["event"] in ("sleeve_flatten", "overnight_flatten")
    ]
    d["positions_at_close"] = [p["symbol"] for p in positions]
    d["desk"] = sorted(desk_book.symbols())

    d["loss_limit"] = next(
        (f"{e['ts_et'][:5]} {e.get('reason', '')}" for e in events if e["event"] == "kill_switch"),
        None,
    )
    errors = [
        f"{e.get('ts_et', '')[:5]} {e['event']}: {e.get('error') or e.get('reason', '')}"
        for e in events
        if e["event"] in ERROR_EVENTS
    ]
    for name, text in [("autorun", autorun)] + list(logs.items()):
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("Traceback"):
                last = next((ln for ln in lines[i + 1 :] if ln and not ln.startswith(" ")), "")
                errors.append(f"{name}: traceback ({last[:200]})")
    d["errors"] = [redact(x) for x in errors[:10]]
    # daily_autorun.sh writes which strategies are on. One that is off has no log.
    switches = next((ln for ln in autorun.splitlines() if ln.startswith("On (1) or off (0)")), "")
    off = {"gap_fade": "gap fade 0", "vol_meanrev": "VXX short 0", "rotation": "sector rotation 0"}
    d["side_logs_missing"] = [
        n for n, t in logs.items() if not t.strip() and off[n] not in switches
    ]

    state = {}
    try:
        state = json.loads(_read(state_path) or "{}")
        updated = (
            datetime.fromisoformat(state.get("updated_at", "")).astimezone(ET).date().isoformat()
        )
    except ValueError:
        updated = None
    d["gap_fade_state"] = [t["symbol"] for t in state.get("trades", [])] if updated == day else None
    return d


# ----------------------------------------------------------------- checks (each from a real bug)
def run_checks(d: dict) -> list:
    """[{name, ok (True/False/None = not applicable), detail}] for one day's digest."""
    if d.get("holiday"):
        return []
    s, results = d["session"], []
    # The trading desk holds its trades for days, and you said yes to each of them.
    pos = [x for x in d["positions_at_close"] if x not in d.get("desk", [])]

    def check(name, ok, detail=""):
        results.append({"name": name, "ok": ok, "detail": detail})

    missing = [
        w
        for w, k in (("start", "start_logged"), ("open", "open_logged"), ("end", "end_logged"))
        if not s[k]
    ]
    check(
        "Session ran start to finish",
        not missing,
        f"missing: {', '.join(missing)}" if missing else "",
    )
    if not s["start_logged"]:
        return results

    hours = bool(s["open"] and s["close"])  # not recorded in logs before 2026-12-18
    source = s["hours_source"]
    check(
        "Market hours from Alpaca's calendar",
        None if source is None else source == "calendar",
        ""
        if source in (None, "calendar")
        else f"used {source}: holidays and early closes would be missed",
    )
    check("No errors or crashes", not d["errors"], "; ".join(d["errors"][:3]))
    check("Stayed within the daily loss limit", d["loss_limit"] is None, d["loss_limit"] or "")

    gaps = list(s["gaps"])
    if hours and s["first_cycle"] and _minutes(s["first_cycle"]) - _minutes(s["open"]) > 5:
        gaps.insert(0, [s["open"], s["first_cycle"]])
    if (
        hours
        and s["last_cycle"]
        and s["end_logged"]
        and _minutes(s["close"]) - _minutes(s["last_cycle"]) > 5
    ):
        gaps.append([s["last_cycle"], s["close"]])
    lost = sum(_minutes(b) - _minutes(a) for a, b in gaps)
    check(
        "No gaps (the Mac stayed awake)",
        not gaps,
        f"about {lost} minutes without polling: " + ", ".join(f"{a}-{b}" for a, b in gaps[:5])
        if gaps
        else "",
    )
    outside = [
        t
        for t in (s["first_cycle"], s["last_cycle"])
        if hours and t and not _minutes(s["open"]) <= _minutes(t) <= _minutes(s["close"])
    ]
    check(
        "Traded only during market hours",
        (not outside) if hours else None,
        f"cycles at {', '.join(outside)}, hours {s['open']}-{s['close']}" if outside else "",
    )

    pairs = [tuple(p.split("/")) for p in d["pairs"]["traded_list"]]
    mismatch = [a for a in d["pairs"]["actions"] if "(mismatch)" in a]
    one_leg = [f"{a}/{b}" for a, b in pairs if (a in pos) != (b in pos)]
    check(
        "No pair held only one leg",
        not mismatch and not one_leg,
        "; ".join(
            ([f"{len(mismatch)} mismatch close(s)"] if mismatch else [])
            + ([f"one leg at close: {', '.join(one_leg)}"] if one_leg else [])
        ),
    )

    legs = {sym for p in pairs for sym in p}
    sleeves = [x for x in pos if x not in legs]
    check("No single-stock position left overnight", not sleeves, ", ".join(sleeves))
    before_break = (
        bool(s["next_session"])
        and (date.fromisoformat(s["next_session"]) - date.fromisoformat(d["date"])).days > 1
    )
    check(
        "Flat before the market break",
        (not pos) if before_break else None,
        ", ".join(pos) if before_break and pos else "",
    )

    repeated = [p for p, n in d["pairs"]["tests_per_pair"].items() if n > 1]
    check(
        "Each pair tested once",
        not repeated,
        f"tested more than once: {', '.join(repeated)} (restart, or the gate reran)"
        if repeated
        else "",
    )
    entries = Counter(e["symbol"] for e in d["gap_fade"]["entries"])
    again = [sym for sym, n in entries.items() if n > 1]
    check("Gap fade traded each stock at most once", not again, ", ".join(again))

    state = d["gap_fade_state"]
    if state is None:
        check("Gap fade records match the account", None, "state file is from another day")
    else:
        flattened = {f.rsplit(": ", 1)[-1] for f in d["flattens"] if "sleeve_flatten" in f}
        stale = [sym for sym in state if sym not in pos and sym not in flattened]
        check(
            "Gap fade records match the account",
            not stale,
            f"recorded but not held: {', '.join(stale)}" if stale else "",
        )
    check(
        "Side strategies wrote their logs",
        not d["side_logs_missing"],
        f"empty or missing: {', '.join(d['side_logs_missing'])}" if d["side_logs_missing"] else "",
    )
    return results


def notes_for(d: dict) -> list:
    if d.get("holiday"):
        return []
    closed = {f.rsplit(": ", 1)[-1] for f in d["flattens"] if "sleeve_flatten" in f}
    same_day = [r["symbol"] for r in d["sector_rotation"] if r["symbol"] in closed]
    if same_day:
        return [
            f"Sector rotation is meant to hold for a week, but the daily sleeve flatten closed "
            f"{', '.join(same_day)} the same day."
        ]
    return []


# ----------------------------------------------------------------- the brief
def headline(d: dict, checks: list) -> str:
    if d.get("holiday"):
        return "Market holiday: no session."
    failed = [c["name"] for c in checks if c["ok"] is False]
    p = d["pnl"]
    money = (
        f"P&L {p['day']:+.2f}, equity ${p['equity_at_close']:,.2f}"
        if p["day"] is not None and p["equity_at_close"] is not None
        else "P&L unknown"
    )
    verdict = (
        "All checks passed."
        if not failed
        else f"{len(failed)} check(s) failed: {'; '.join(failed)}."
    )
    return f"{money}. {verdict}"


def find_claude() -> str:
    for path in (
        os.environ.get("CLAUDE_BIN"),
        shutil.which("claude"),
        "/opt/homebrew/bin/claude",
        "/usr/local/bin/claude",
        str(Path.home() / ".local" / "bin" / "claude"),
    ):
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError("claude CLI not found (set CLAUDE_BIN)")


def claude_brief(digest: dict, run=subprocess.run) -> tuple:
    """One model call, no tools. The environment carries no API keys or broker credentials, so
    it uses your Claude Code sign-in. Returns (text, {"models", "cost_usd"})."""
    env = {
        k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "LANG", "TMPDIR") if k in os.environ
    }
    env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
    cmd = [
        find_claude(),
        "-p",
        INSTRUCTION,
        "--safe-mode",
        "--tools",
        "",
        "--model",
        os.environ.get("BRIEF_MODEL", "opus"),
        "--system-prompt",
        SYSTEM_PROMPT,
        "--no-session-persistence",
        "--output-format",
        "json",
        "--max-budget-usd",
        "0.50",
    ]
    with tempfile.TemporaryDirectory() as empty_dir:
        proc = run(
            cmd,
            input=redact(json.dumps(digest)),
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
            cwd=empty_dir,
        )
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude exited {proc.returncode}: {(proc.stderr or proc.stdout)[:200]}")
    if out.get("is_error") or not out.get("result"):
        raise RuntimeError(str(out.get("result"))[:200])
    return out["result"].strip(), {
        "models": list(out.get("modelUsage", {})),
        "cost_usd": out.get("total_cost_usd"),
    }


def _log_run(record: dict) -> None:
    RUNS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RUNS_PATH, "a") as fh:
        fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), **record}) + "\n")


def write_brief(d: dict, checks: list, use_model: bool) -> tuple:
    """(brief markdown, model used or None)."""
    notes = notes_for(d)
    text, model = None, None
    if d.get("holiday"):
        use_model = False
    if use_model and STOP_FILE.exists():
        print(f"  {STOP_FILE.relative_to(REPO)} exists: skipping the model call")
        use_model = False
    if use_model:
        try:
            text, meta = claude_brief({**d, "checks": checks, "notes": notes})
            model = ", ".join(meta["models"]) or "claude"
            _log_run({"job": "daily_brief", "date": d["date"], "ok": True, **meta})
        except Exception as exc:
            print(f"  brief failed ({type(exc).__name__}: {redact(str(exc))})")
            _log_run(
                {
                    "job": "daily_brief",
                    "date": d["date"],
                    "ok": False,
                    "error": redact(str(exc))[:200],
                }
            )
    day = date.fromisoformat(d["date"])
    lines = [f"# Daily review, {day:%A %b %d %Y}", "", headline(d, checks), ""]
    if text:
        lines += [text, ""]
    if checks:
        mark = {True: "OK  ", False: "FAIL", None: "n/a "}
        lines += ["## Checks", ""] + [
            f"- {mark[c['ok']]} {c['name']}" + (f": {c['detail']}" if c["detail"] else "")
            for c in checks
        ]
    if notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    source = f"the middle section was written by {model}" if text else "no model was used"
    lines += ["", f"_Checks and numbers computed by scripts/live/daily_review.py; {source}._", ""]
    return "\n".join(lines), model


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily review of the trading bot")
    parser.add_argument("--date", default=datetime.now(ET).date().isoformat())
    parser.add_argument("--no-brief", action="store_true", help="Skip the Claude call")
    parser.add_argument("--no-notify", action="store_true", help="Send no alert")
    args = parser.parse_args()
    try:
        review(args)
    except Exception:
        if not args.no_notify:  # a silent crash would look like a quiet day
            notify(
                "Trading bot: daily review crashed",
                f"No review for {args.date}; the error is in that day's autorun log.",
            )
        raise
    return 0


def review(args) -> None:
    digest = build_digest(args.date)
    checks = run_checks(digest)
    brief, _ = write_brief(digest, checks, use_model=not args.no_brief)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"digest_{args.date}.json").write_text(
        json.dumps({**digest, "checks": checks}, indent=1)
    )
    (OUT_DIR / f"brief_{args.date}.md").write_text(brief)
    summary = headline(digest, checks)
    print(
        f"Daily review {args.date}: {summary}\n  -> {OUT_DIR.relative_to(REPO)}/brief_{args.date}.md"
    )
    if not args.no_notify and not digest.get("holiday"):
        day = date.fromisoformat(args.date)
        notify(f"Trading bot, {day:%a %b %d}", summary)


if __name__ == "__main__":
    sys.exit(main())
