"""Agent phase 1: the daily review and the pre-market check (2026-12-24).

Fake logs, broker and command runner only: nothing calls Claude, the network, the real test
suite or the notification centre, and nothing is written outside tmp.
"""

import json
import sys
from datetime import date
from types import SimpleNamespace

import pytest

from scripts.live import daily_review, premarket_check


@pytest.fixture
def dr(tmp_path, monkeypatch):
    mod = daily_review
    for name, value in (
        ("OUT_DIR", tmp_path / "out"),
        ("RUNS_PATH", tmp_path / "runs.jsonl"),
        ("STOP_FILE", tmp_path / "STOP"),
        ("LOG_DIR", tmp_path),
        ("STATE_PATH", tmp_path / "gap_fade.json"),
        ("REPO", tmp_path),
    ):
        monkeypatch.setattr(mod, name, value)
    return mod


def _write_day(
    tmp_path,
    day,
    events,
    gap_log="Gap-fade config\nTrading day: ...\n",
    autorun="Daily Autorun\n",
    next_session="2026-12-22",
    end_positions=(),
    pairs=("AAA/BBB",),
):
    base = [
        {
            "event": "session_start",
            "ts_et": "09:15:00",
            "pairs": list(pairs),
            "market_open": "09:30",
            "market_close": "16:00",
            "hours_source": "calendar",
            "next_session": next_session,
        },
        {"event": "market_open", "ts_et": "09:30:00", "equity": 5000.0},
    ]
    end = [
        {
            "event": "session_end",
            "ts_et": "16:00:30",
            "equity": 5001.0,
            "session_pnl": 1.0,
            "overnight_pnl": 0.0,
            "positions": [{"symbol": s} for s in end_positions],
        }
    ]
    rows = base + events + end
    (tmp_path / f"session_{day}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / f"autorun_{day}.log").write_text(autorun)
    (tmp_path / f"gap_fade_{day}.log").write_text(gap_log)
    (tmp_path / f"vol_meanrev_{day}.log").write_text("NO SIGNAL\n")
    (tmp_path / f"rotation_{day}.log").write_text("Today is Monday\n")


def _snapshots(start="09:30", end="15:59", skip=()):
    def mins(t):
        return int(t[:2]) * 60 + int(t[3:])

    out = []
    for m in range(mins(start), mins(end) + 1):
        if not any(mins(a) < m < mins(b) for a, b in skip):
            out.append(
                {
                    "event": "snapshot",
                    "ts_et": f"{m // 60:02d}:{m % 60:02d}:05",
                    "equity": 5000.0,
                    "session_pnl": 0.0,
                    "positions": [],
                }
            )
    return out


def _gate(pair):
    return {
        "event": "bot_action",
        "ts_et": "09:30:10",
        "pair": pair,
        "message": f"[GATE] {pair} p=0.050 hedge ratio +1.000 on completed bars",
    }


def _failed(dr, day):
    return {c["name"] for c in dr.run_checks(dr.build_digest(day)) if c["ok"] is False}


def test_a_clean_day_passes_every_check(dr, tmp_path):
    _write_day(tmp_path, "2026-12-21", _snapshots() + [_gate("AAA/BBB")])
    checks = dr.run_checks(dr.build_digest("2026-12-21"))
    assert [c for c in checks if c["ok"] is False] == []
    d = dr.build_digest("2026-12-21")
    assert d["pnl"]["day"] == 1.0 and d["pnl"]["since_start"] == 1.0


def test_a_strategy_that_is_off_needs_no_log(dr, tmp_path):
    line = "On (1) or off (0): pairs 0, sector rotation 0, VXX short 1, gap fade 0\n"
    _write_day(tmp_path, "2026-12-21", _snapshots(), gap_log="", autorun=line, pairs=())
    (tmp_path / "rotation_2026-12-21.log").unlink()
    assert _failed(dr, "2026-12-21") == set()
    (tmp_path / "vol_meanrev_2026-12-21.log").unlink()  # this one was on
    assert _failed(dr, "2026-12-21") == {"Side strategies wrote their logs"}


def test_the_bugs_of_this_month_are_flagged(dr, tmp_path):
    events = (
        _snapshots(skip=[("09:40", "11:21")])
        + [_gate("AAA/BBB"), _gate("AAA/BBB")]
        + [
            {
                "event": "bot_action",
                "ts_et": "10:00:00",
                "pair": "AAA/BBB",
                "message": "Closing pair (mismatch): AAA=+2, BBB=+0",
            },
            {
                "event": "cycle_error",
                "ts_et": "13:41:00",
                "error": "gaierror: nodename nor servname",
            },
        ]
    )
    gap = (
        "[GM] FADE short: gap=+5.20% prev=$85.09 -> $89.52 qty=2\n"
        "[GM] CLOSE short (take-profit fill 53%) qty=2\n"
        "[GM] FADE short: gap=+5.13% prev=$85.09 -> $89.46 qty=2\n"
    )
    _write_day(
        tmp_path,
        "2026-12-23",
        events,
        gap_log=gap,
        next_session="2026-12-28",
        end_positions=("AAA", "SNAP"),
        autorun="Traceback (most recent call last):\n  File x\nOSError: boom\n",
    )
    failed = _failed(dr, "2026-12-23")
    assert failed == {
        "No errors or crashes",
        "No gaps (the Mac stayed awake)",
        "No pair held only one leg",
        "No single-stock position left overnight",
        "Flat before the market break",
        "Each pair tested once",
        "Gap fade traded each stock at most once",
    }


def test_an_unfinished_session_and_empty_log_are_flagged(dr, tmp_path):
    _write_day(tmp_path, "2026-12-21", _snapshots(), gap_log="")
    path = tmp_path / "session_2026-12-21.jsonl"
    path.write_text("".join(ln for ln in path.open() if "session_end" not in ln))
    assert _failed(dr, "2026-12-21") >= {
        "Session ran start to finish",
        "Side strategies wrote their logs",
    }


def test_a_log_without_market_hours_is_reviewed_not_crashed(dr, tmp_path):
    _write_day(tmp_path, "2026-12-17", _snapshots())
    path = tmp_path / "session_2026-12-17.jsonl"
    rows = [json.loads(ln) for ln in path.open()]
    for key in ("market_open", "market_close", "hours_source", "next_session"):
        rows[0].pop(key)  # the format before 2026-12-18
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    checks = {c["name"]: c["ok"] for c in dr.run_checks(dr.build_digest("2026-12-17"))}
    assert checks["Traded only during market hours"] is None
    assert checks["Market hours from Alpaca's calendar"] is None
    assert checks["Session ran start to finish"] is True


def test_the_daily_loss_limit_is_reported_as_what_it_is(dr, tmp_path):
    halt = {"event": "kill_switch", "ts_et": "14:30:05", "reason": "daily loss -210.00"}
    _write_day(tmp_path, "2026-12-21", _snapshots() + [halt])
    assert _failed(dr, "2026-12-21") == {"Stayed within the daily loss limit"}


def test_a_crashing_review_still_notifies(dr, monkeypatch):
    sent = []
    monkeypatch.setattr(dr, "notify", lambda title, message: sent.append(title))
    monkeypatch.setattr(dr, "build_digest", lambda day: 1 / 0)
    monkeypatch.setattr(sys, "argv", ["daily_review.py", "--date", "2026-12-21"])
    with pytest.raises(ZeroDivisionError):
        dr.main()
    assert sent == ["Trading bot: daily review crashed"]


def test_a_holiday_is_not_a_failure(dr, tmp_path):
    (tmp_path / "autorun_2026-12-25.log").write_text(
        "Market closed today (Fri Dec 25); no session.\n"
    )
    d = dr.build_digest("2026-12-25")
    assert (
        d["holiday"] and dr.run_checks(d) == [] and dr.headline(d, []).startswith("Market holiday")
    )


def test_the_brief_call_gets_no_credentials_and_no_tools(dr, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("ALPACA_API_SECRET", "broker-secret")
    monkeypatch.setattr(dr, "find_claude", lambda: "/usr/bin/claude")
    seen = {}

    def run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return SimpleNamespace(
            returncode=0,
            stderr="",
            stdout=json.dumps(
                {"result": "All fine.", "modelUsage": {"claude-opus-5": {}}, "total_cost_usd": 0.02}
            ),
        )

    text, meta = dr.claude_brief(
        {"date": "2026-12-24", "note": "ALPACA_API_KEY=PKABCDEFGHIJKLMNOP12"}, run=run
    )
    assert text == "All fine." and meta["cost_usd"] == 0.02
    assert seen["cmd"][seen["cmd"].index("--tools") + 1] == ""
    assert not any(k.startswith(("ANTHROPIC", "ALPACA", "CLAUDE")) for k in seen["env"])
    assert "PKABCDEFGHIJKLMNOP12" not in seen["input"]


def test_a_failed_or_stopped_brief_still_writes_the_checks(dr, tmp_path, monkeypatch):
    _write_day(tmp_path, "2026-12-21", _snapshots())
    d = dr.build_digest("2026-12-21")
    checks = dr.run_checks(d)

    def broken(digest):
        raise RuntimeError("not signed in")

    monkeypatch.setattr(dr, "claude_brief", broken)
    brief, model = dr.write_brief(d, checks, use_model=True)
    assert model is None and "All checks passed" in brief and "no model was used" in brief
    assert json.loads((tmp_path / "runs.jsonl").read_text())["ok"] is False
    (tmp_path / "STOP").write_text("")
    monkeypatch.setattr(
        dr, "claude_brief", lambda digest: pytest.fail("called despite agents/STOP")
    )
    dr.write_brief(d, checks, use_model=True)


# ---------------------------------------------------------------- pre-market
class Client:
    def __init__(self, positions=(), status="ACTIVE"):
        self.positions, self.status = list(positions), status

    def get_account(self):
        return {"status": self.status, "equity": "4140.65", "trading_blocked": False}

    def get_positions(self):
        return [{"symbol": s} for s in self.positions]

    def get_calendar(self, start, end):
        return [{"date": "2026-12-23"}, {"date": "2026-12-24"}]


def test_premarket_flags_leftover_positions_and_an_unfinished_yesterday(tmp_path, monkeypatch):
    pm = premarket_check
    monkeypatch.setattr(pm.desk_book, "symbols", lambda: {"NFLX"})  # held by the desk for days
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps({"pairs": [{"symbol1": "TLT", "symbol2": "IEF"}]}))
    results = pm.account_checks(
        Client(["TLT", "IEF", "LYFT", "NFLX"]),
        "https://paper-api.alpaca.markets",
        date(2026, 12, 28),
        pairs_file=pairs,
    )
    assert [r["detail"] for r in results if r["ok"] is False] == ["LYFT"]
    first_day = pm.previous_session_check(Client(), date(2026, 12, 28), log_dir=tmp_path)
    assert first_day["ok"] is None  # a new machine, not a failure
    (tmp_path / "session_2026-12-24.jsonl").write_text('{"event": "snapshot"}\n')
    prev = pm.previous_session_check(Client(), date(2026, 12, 28), log_dir=tmp_path)
    assert prev["ok"] is False and "2026-12-24" in prev["detail"]
    (tmp_path / "session_2026-12-24.jsonl").write_text('{"event": "session_end"}\n')
    assert pm.previous_session_check(Client(), date(2026, 12, 28), log_dir=tmp_path)["ok"] is True


def test_premarket_flags_battery_and_uncommitted_code(tmp_path):
    pm = premarket_check
    replies = {
        "branch": "main\n",
        "status": " M scripts/live/gap_fade.py\n",
        "batt": "Now drawing from 'Battery Power'\n",
        "pytest": "3 passed in 1s\n",
    }

    def run(cmd, **kw):
        key = next(k for k in replies if any(k in str(c) for c in cmd))
        if key == "pytest":
            assert not any(k.startswith(("ALPACA", "ANTHROPIC")) for k in kw["env"])
        return SimpleNamespace(returncode=0, stdout=replies[key], stderr="")

    results = {r["name"]: r for r in pm.machine_checks(run=run, repo=tmp_path)}
    assert (
        results["No uncommitted code"]["ok"] is False
        and "gap_fade" in results["No uncommitted code"]["detail"]
    )
    assert results["Mac plugged in"]["ok"] is False
    assert results["Running the main branch"]["ok"] is True and results["Tests pass"]["ok"] is True
    holiday = {
        r["name"]: r for r in pm.machine_checks(run=run, repo=tmp_path, tests=False, trading=False)
    }
    assert holiday["Mac plugged in"]["ok"] is None  # no session, so no alert
