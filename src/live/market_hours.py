"""Wait for the regular session to open, for the side strategies (gap fade, VXX, sector rotation).

The daily autorun launches them right after RL pretraining. Pretraining now takes about a
minute, so they started around 09:16 ET, saw the market closed and exited for the day:
gap fade and VXX both did that on 2026-12-17, and vol_meanrev did on about half of all days.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Callable, Optional
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
OPEN = (9, 30)
CLOSE = (16, 0)


def _now() -> datetime:
    return datetime.now(ET)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _parse_ts(ts: str) -> datetime:
    """Alpaca clock time, e.g. '2026-12-18T09:30:00-05:00' (fractions and 'Z' tolerated)."""
    ts = ts.strip().replace("Z", "+00:00")
    if "." in ts:  # Python 3.9 cannot parse nanoseconds; drop the fraction, keep the offset
        head, rest = ts.split(".", 1)
        offset = next((rest[i:] for i, ch in enumerate(rest) if ch in "+-"), "")
        ts = head + offset
    return datetime.fromisoformat(ts)


def session_open_today(client=None, now: Optional[datetime] = None,
                       log: Callable[[str], None] = print) -> Optional[datetime]:
    """Today's opening time (ET) if the market is open now or opens later today, else None.

    Uses Alpaca's clock when a client is given (it knows holidays); falls back to
    09:30-16:00 ET on weekdays if there is no client or the clock call fails.
    """
    t = now or _now()
    if client is not None:
        try:
            clock = client.get_clock()
            if clock.get("is_open"):
                return t.replace(hour=OPEN[0], minute=OPEN[1], second=0, microsecond=0)
            nxt = _parse_ts(str(clock["next_open"])).astimezone(ET)
            return nxt if nxt.date() == t.date() else None
        except Exception as exc:
            log(f"Market clock unavailable ({exc}); assuming 09:30-16:00 ET on weekdays")
    if t.weekday() >= 5:
        return None
    if (t.hour, t.minute) >= CLOSE:
        return None
    return t.replace(hour=OPEN[0], minute=OPEN[1], second=0, microsecond=0)


def wait_for_open(client=None, settle_seconds: float = 60.0, max_wait_seconds: float = 4 * 3600,
                  log: Callable[[str], None] = print) -> bool:
    """Block until the session has been open `settle_seconds`. False if it does not open today."""
    t = _now()
    opens = session_open_today(client, t, log)
    if opens is None:
        log("Market does not open again today (weekend, holiday or after the close).")
        return False
    ready = opens + timedelta(seconds=settle_seconds)
    wait = (ready - t).total_seconds()
    if wait <= 0:
        return True
    if wait > max_wait_seconds:
        log(f"Market opens at {opens:%H:%M} ET, more than {max_wait_seconds / 3600:.1f}h away; not waiting.")
        return False
    log(f"Market opens at {opens:%H:%M} ET; waiting {wait / 60:.1f} min (until {ready:%H:%M:%S} ET).")
    while True:
        remaining = (ready - _now()).total_seconds()
        if remaining <= 0:
            return True
        _sleep(min(remaining, 60.0))
