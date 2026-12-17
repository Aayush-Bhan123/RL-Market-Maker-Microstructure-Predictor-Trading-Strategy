"""Book-wide trading halt flag shared across all strategy sleeves.

The daily kill switch lives in the main pairs session, but the scalp,
gap-fade and order-flow sleeves run as separate processes that never saw
it — so on a bad day (e.g. the Jun 23 weekend gap) they could keep trading
after the book had already breached its daily loss limit.

This module is a tiny file-based latch in ``data/strategy_state/`` that any
process can SET (when it trips the kill switch) and every sleeve can READ at
the top of its loop. It is intentionally dependency-free and day-scoped: the
flag carries the ET date it was raised, so a stale flag from a previous day
is ignored automatically even if cleanup is skipped.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

_ET = ZoneInfo("America/New_York")
_STATE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "strategy_state")
_HALT_PATH = os.path.abspath(os.path.join(_STATE_DIR, "trading_halt.json"))


def _today_et() -> str:
    return datetime.now(_ET).strftime("%Y-%m-%d")


def set_halt(reason: str, source: str = "kill-switch") -> None:
    """Raise the book-wide halt for today. Idempotent within the day."""
    os.makedirs(_STATE_DIR, exist_ok=True)
    payload = {
        "halted": True,
        "date": _today_et(),
        "reason": reason,
        "source": source,
        "ts": datetime.now(_ET).isoformat(),
    }
    tmp = _HALT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, _HALT_PATH)


def read_halt() -> Optional[dict]:
    """Return the active halt payload for TODAY, or None if not halted/stale."""
    try:
        with open(_HALT_PATH) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not data.get("halted"):
        return None
    # Day-scoped: a flag from a prior session never blocks a new day.
    if data.get("date") != _today_et():
        return None
    return data


def is_halted() -> bool:
    return read_halt() is not None


def halt_reason() -> str:
    data = read_halt()
    return data.get("reason", "") if data else ""


def clear_halt() -> None:
    """Remove the halt flag (called at the start of each trading day)."""
    try:
        os.remove(_HALT_PATH)
    except OSError:
        pass


# --- Late-day entry cutoff ------------------------------------------------
# The Jul 7 blow-up (-$684 overnight gap) was driven by sleeves opening
# UNHEDGED single-name positions and holding them across the close. Even with
# an EOD flatten later in the loop, entries placed at 15:30 barely have time
# to work and mostly turn into overnight risk. This cutoff blocks NEW entries
# in every sleeve after a shared time (default 15:00 ET), giving the existing
# EOD flatten a full hour to unwind. Exits are unaffected.

_LATE_ENTRY_CUTOFF_HHMM = os.environ.get("SLEEVE_LATE_ENTRY_CUTOFF", "15:00")


def _parse_hhmm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def late_entry_blocked(cutoff_hhmm: Optional[str] = None, close_shift_minutes: int = 0,
                       now: Optional[datetime] = None) -> bool:
    """Return True if new sleeve entries should be blocked (near close).

    The cutoff assumes a 16:00 close; pass close_shift_minutes (-180 for a 13:00
    early close, see market_hours.TradingDay) to move it with the close.
    """
    ct = cutoff_hhmm or _LATE_ENTRY_CUTOFF_HHMM
    try:
        cutoff = _parse_hhmm(ct) + int(close_shift_minutes or 0)
    except (ValueError, AttributeError, TypeError):
        return False
    now = now or datetime.now(_ET)
    if now.weekday() >= 5:  # weekend; no market anyway
        return False
    return (now.hour * 60 + now.minute) >= cutoff
