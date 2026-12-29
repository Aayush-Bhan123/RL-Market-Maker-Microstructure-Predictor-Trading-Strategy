#!/usr/bin/env python3
"""Pre-market check (agent phase 1, docs/agent_automation_plan.md).

The daily autorun runs it at 09:15, before anything trades. It only reads: the Alpaca account,
calendar and positions, git, the battery and disk, the test suite, and yesterday's log. A
problem shows a macOS notification; it never stops the autorun or changes anything.

    python3 scripts/live/premarket_check.py [--no-tests] [--no-notify]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.live.alpaca_paper import AlpacaConfig, AlpacaRestClient  # noqa: E402
from src.live.market_hours import trading_day  # noqa: E402
from src.live.notify import notify  # noqa: E402

ET = ZoneInfo("America/New_York")
LOG_DIR = REPO / "data" / "live_sessions"
PAIRS_FILE = REPO / "config" / "selected_pairs.json"
OUT_DIR = REPO / "reports" / "agent"
MIN_FREE_GB = 2.0


def _result(name, ok, detail=""):
    return {"name": name, "ok": ok, "detail": detail}


def account_checks(client, base_url: str, today: date, pairs_file: Path = None) -> list:
    out = [_result("Paper account (not real money)", "paper" in base_url.lower(), base_url)]
    try:
        acc = client.get_account()
        ok = str(acc.get("status", "")).upper() == "ACTIVE" and not acc.get("trading_blocked")
        out.append(
            _result(
                "Alpaca account reachable and can trade",
                ok,
                f"equity ${float(acc.get('equity', 0)):,.2f}"
                if ok
                else f"status {acc.get('status')}, blocked {acc.get('trading_blocked')}",
            )
        )
    except Exception as exc:
        out.append(
            _result("Alpaca account reachable and can trade", False, f"{type(exc).__name__}: {exc}")
        )
        return out
    try:
        data = json.loads((pairs_file or PAIRS_FILE).read_text())
        legs = {p[k] for p in data.get("pairs", []) for k in ("symbol1", "symbol2")}
        stray = [p["symbol"] for p in client.get_positions() if p.get("symbol") not in legs]
        out.append(_result("No leftover positions from yesterday", not stray, ", ".join(stray)))
    except Exception as exc:
        out.append(_result("No leftover positions from yesterday", None, f"could not check: {exc}"))
    return out


def previous_session_check(client, today: date, log_dir: Path = None) -> dict:
    """The last trading day before today must have logged session_end."""
    name = "Yesterday's session finished"
    try:
        rows = client.get_calendar(
            (today - timedelta(days=10)).isoformat(), (today - timedelta(days=1)).isoformat()
        )
        prev = max(str(r["date"])[:10] for r in rows)
    except Exception as exc:
        return _result(name, None, f"no calendar: {exc}")
    path = (log_dir or LOG_DIR) / f"session_{prev}.jsonl"
    ended = path.exists() and any('"event": "session_end"' in ln for ln in path.open())
    return _result(
        name, ended, prev if ended else f"no session_end for {prev}: it stopped early or never ran"
    )


def machine_checks(
    run=subprocess.run, repo: Path = None, tests: bool = True, trading: bool = True
) -> list:
    repo = repo or REPO
    out = []

    def output(cmd, **kw):
        return run(cmd, capture_output=True, text=True, cwd=str(repo), **kw)

    branch = output(["git", "branch", "--show-current"], timeout=30).stdout.strip()
    out.append(_result("Running the main branch", branch == "main", branch))
    dirty = output(
        ["git", "status", "--porcelain", "--", "src", "scripts", "tests"], timeout=30
    ).stdout.split("\n")
    dirty = [ln[3:] for ln in dirty if ln.strip()]
    out.append(_result("No uncommitted code", not dirty, ", ".join(dirty[:5])))
    try:
        power = output(["pmset", "-g", "batt"], timeout=20).stdout
        on_ac = "AC Power" in power
        out.append(
            _result(
                "Mac plugged in",
                on_ac if trading else None,
                "" if on_ac else "on battery: plug it in; a closed lid puts it to sleep",
            )
        )
    except Exception as exc:
        out.append(_result("Mac plugged in", None, f"could not check: {exc}"))
    free = shutil.disk_usage(repo).free / 1e9
    out.append(_result("Disk space", free >= MIN_FREE_GB, f"{free:.0f} GB free"))
    if tests:
        # A clean environment: the tests use fakes and must never see real credentials.
        env = {
            k: os.environ[k] for k in ("HOME", "USER", "PATH", "TMPDIR", "LANG") if k in os.environ
        }
        try:
            proc = output([sys.executable, "-m", "pytest", "-q", "tests"], env=env, timeout=300)
            last = (proc.stdout.strip().splitlines() or ["no output"])[-1]
            out.append(_result("Tests pass", proc.returncode == 0, last[:120]))
        except Exception as exc:
            out.append(_result("Tests pass", False, f"{type(exc).__name__}: {exc}"))
    return out


def load_env():
    env_path = REPO / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-market check")
    parser.add_argument("--no-tests", action="store_true", help="Skip the test suite")
    parser.add_argument("--no-notify", action="store_true", help="No macOS notification")
    args = parser.parse_args()

    today = datetime.now(ET).date()
    results, header, day = [], f"Pre-market check {today:%a %b %d}", True
    try:
        load_env()
        cfg = AlpacaConfig(
            api_key=os.environ["ALPACA_API_KEY"],
            api_secret=os.environ["ALPACA_API_SECRET"],
            base_url=os.environ["ALPACA_BASE_URL"],
            data_base_url=os.environ.get("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets"),
            feed="iex",
        )
        client = AlpacaRestClient(cfg)
        day = trading_day(client, today, log=print)
        header += f": {day.describe()}" if day else ": market closed today"
        results += account_checks(client, cfg.base_url, today)
        results.append(previous_session_check(client, today))
    except Exception as exc:
        results.append(_result("Alpaca settings", False, f"{type(exc).__name__}: {exc}"))
    results += machine_checks(tests=not args.no_tests, trading=day is not None)

    print(header)
    mark = {True: "OK  ", False: "FAIL", None: "n/a "}
    for r in results:
        print(f"  {mark[r['ok']]} {r['name']}" + (f": {r['detail']}" if r["detail"] else ""))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"premarket_{today.isoformat()}.json").write_text(json.dumps(results, indent=1))
    failed = [r for r in results if r["ok"] is False]
    if failed and not args.no_notify:
        notify(
            "Trading bot: check before the open",
            "; ".join(f"{r['name']} ({r['detail']})" if r["detail"] else r["name"] for r in failed),
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
