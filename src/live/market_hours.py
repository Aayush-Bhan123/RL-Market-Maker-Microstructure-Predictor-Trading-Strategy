"""Market hours for the live bots: today's session from Alpaca's calendar, and waiting for the open.

`trading_day` gives the session runner and gap fade the real open and close, so holidays
(Dec 25) are skipped and early closes (Dec 24, 13:00) end the day on time.

`wait_for_open` is for the side strategies (gap fade, VXX, sector rotation).

The daily autorun launches them right after RL pretraining. Pretraining now takes about a
minute, so they started around 09:16 ET, saw the market closed and exited for the day:
gap fade and VXX both did that on 2026-12-17, and vol_meanrev did on about half of all days.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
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


def session_open_today(
    client=None, now: Optional[datetime] = None, log: Callable[[str], None] = print
) -> Optional[datetime]:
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


@dataclass(frozen=True)
class TradingDay:
    """One regular session: its open and close in ET and the next trading date.

    From Alpaca's calendar, which knows holidays (Dec 25 is missing) and early closes
    (Dec 24 closes at 13:00). Without it: 09:30-16:00 on weekdays (`regular`).
    """

    day: date
    open: datetime
    close: datetime
    next_session: date
    source: str = "calendar"

    @classmethod
    def regular(cls, day: date) -> "TradingDay":
        nxt = day + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        return cls(day, _at(day, OPEN), _at(day, CLOSE), nxt, source="weekday hours")

    def is_open(self, t: Optional[datetime] = None) -> bool:
        t = t or _now()
        return self.open <= t < self.close

    @property
    def close_shift_minutes(self) -> int:
        """Minutes the close is moved from 16:00 (-180 on a 13:00 early close)."""
        return self.close.hour * 60 + self.close.minute - (CLOSE[0] * 60 + CLOSE[1])

    @property
    def early_close(self) -> bool:
        return self.close_shift_minutes < 0

    @property
    def days_to_next_session(self) -> int:
        return (self.next_session - self.day).days

    @property
    def before_break(self) -> bool:
        """True when the market stays shut for at least a full day after this close
        (Fridays, and e.g. Thu Dec 24 -> Mon Dec 28)."""
        return self.days_to_next_session > 1

    def shifted(self, hhmm: str) -> str:
        """A 16:00-based cutoff moved with the close: '15:45' -> '12:45' on a 13:00 close."""
        h, m = (int(x) for x in hhmm.split(":"))
        minutes = h * 60 + m + self.close_shift_minutes
        return f"{minutes // 60:02d}:{minutes % 60:02d}"

    def describe(self) -> str:
        text = (
            f"{self.day:%a %b %d}: {self.open:%H:%M}-{self.close:%H:%M} ET"
            f"{' (early close)' if self.early_close else ''}; "
            f"next session {self.next_session:%a %b %d}"
        )
        return text if self.source == "calendar" else f"{text} [{self.source}]"


def _at(day: date, hhmm) -> datetime:
    return datetime(day.year, day.month, day.day, hhmm[0], hhmm[1], tzinfo=ET)


def _parse_hhmm(text: str):
    digits = str(text).replace(":", "")[:4]
    return int(digits[:2]), int(digits[2:4])


def trading_day(
    client=None,
    day: Optional[date] = None,
    log: Callable[[str], None] = print,
    attempts: int = 1,
    retry_wait: float = 30.0,
) -> Optional[TradingDay]:
    """The regular session on `day` (default today, ET), or None if the market is closed.

    Asks Alpaca's calendar; if that fails `attempts` times, falls back to 09:30-16:00 on
    weekdays, which cannot see holidays or early closes, and says so.
    """
    d = day or _now().date()
    if client is not None:
        for attempt in range(1, attempts + 1):
            try:
                rows = client.get_calendar(d.isoformat(), (d + timedelta(days=10)).isoformat())
                dates = {str(r["date"])[:10]: r for r in rows}
                row = dates.get(d.isoformat())
                if row is None:
                    if not dates:
                        raise ValueError("empty calendar")
                    return None  # holiday or weekend
                later = sorted(k for k in dates if k > d.isoformat())
                nxt = date.fromisoformat(later[0]) if later else TradingDay.regular(d).next_session
                return TradingDay(
                    d, _at(d, _parse_hhmm(row["open"])), _at(d, _parse_hhmm(row["close"])), nxt
                )
            except Exception as exc:
                if attempt < attempts:
                    log(
                        f"Market calendar failed ({exc}); retry {attempt}/{attempts - 1} "
                        f"in {retry_wait:.0f}s"
                    )
                    _sleep(retry_wait)
                else:
                    log(
                        f"Market calendar unavailable ({exc}); assuming 09:30-16:00 ET on "
                        f"weekdays (holidays and early closes are not known)"
                    )
    if d.weekday() >= 5:
        return None
    return TradingDay.regular(d)


def is_monday_et() -> bool:
    return _now().weekday() == 0


def in_regular_hours(now: Optional[datetime] = None) -> bool:
    """09:30-16:00 ET on a weekday, by the clock alone: it does not know holidays"""
    t = now or _now()
    return t.weekday() < 5 and TradingDay.regular(t.date()).is_open(t)


def wait_for_open(
    client=None,
    settle_seconds: float = 60.0,
    max_wait_seconds: float = 4 * 3600,
    log: Callable[[str], None] = print,
) -> bool:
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
        log(
            f"Market opens at {opens:%H:%M} ET, more than {max_wait_seconds / 3600:.1f}h away; not waiting."
        )
        return False
    log(
        f"Market opens at {opens:%H:%M} ET; waiting {wait / 60:.1f} min (until {ready:%H:%M:%S} ET)."
    )
    while True:
        remaining = (ready - _now()).total_seconds()
        if remaining <= 0:
            return True
        _sleep(min(remaining, 60.0))
