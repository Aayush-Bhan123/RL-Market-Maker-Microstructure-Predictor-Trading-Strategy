"""The bot's live chart, on a day when the loss limit trips."""

import json
from datetime import datetime

import pytest

pytest.importorskip("dash")
from dashboard import live_trading


def event(utc, name, **fields):
    return {"ts": f"2026-12-29T{utc}+00:00", "ts_et": "not used", "event": name, **fields}


DAY = [
    event("14:30:00", "market_open", equity=4000.0),
    event("14:31:00", "snapshot", session_pnl=5.0, positions=["OXY"], total_unrealized=5.0),
    event("16:41:31", "bot_action", pair="SLB/HAL", message="Opening short pair: SLB=1, HAL=1"),
    event("19:29:00", "snapshot", session_pnl=57.0, positions=["OXY"], total_unrealized=57.0),
    event("19:30:00", "kill_switch", pnl=-202.0, reason="daily loss"),
]
END = event(
    "21:00:00",
    "session_end",
    session_pnl=-187.0,
    positions=[{"symbol": "VXX", "unrealized_pl": 69.0}],
)


@pytest.fixture
def show(tmp_path, monkeypatch):
    def show(events):
        log = tmp_path / "session_2026-12-29.jsonl"
        log.write_text("\n".join(json.dumps(e) for e in events))
        active = tmp_path / "active_session.json"
        active.write_text(json.dumps({"session_file": str(log)}))
        monkeypatch.setattr(live_trading, "ACTIVE_SESSION_FILE", str(active))
        _, cards, figure, _, _ = live_trading.update_dashboard(0)
        return {card.children[0].children: card.children[1].children for card in cards}, figure

    return show


def test_the_pnl_card_follows_the_day_past_the_loss_limit(show):
    # Snapshots stop at the limit, so the card used to stay at $+57.00.
    assert show(DAY)[0]["Session P&L"] == "$-202.00"
    cards, _ = show(DAY + [END])
    assert (cards["Session P&L"], cards["Equity"]) == ("$-187.00", "$3,813.00")
    assert (cards["Open Positions"], cards["Unrealized P&L"]) == ("1", "$+69.00")


def test_an_entry_is_marked_at_its_own_time_on_the_pnl_line(show):
    _, figure = show(DAY + [END])
    line, marks = (
        next(t for t in figure.data if t.name == n) for n in ("Session P&L", "Trade entries")
    )
    assert marks.x[0] == datetime(2026, 12, 29, 11, 41, 31)
    assert marks.y[0] == 5.0
    assert line.x[0] < marks.x[0] < line.x[-1]


def test_it_opens_before_the_first_session(show):
    cards, _ = show([])
    assert cards["Session P&L"] == "$+0.00"
