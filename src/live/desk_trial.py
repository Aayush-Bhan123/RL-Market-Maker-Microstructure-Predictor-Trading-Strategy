"""The desk's trial: the fund SPY within the day, going along with moves that are unusual for the hour.

The rule met its marks (reports/futures_flows), but nearly all of its gain came from 2018 to 2024. So it is
on trial on the paper account, with money that is not in other trades and never with borrowed money. It
looks at every half hour from 10:00 to 15:30 and is out at 15:55, before the desk buys bonds. Days with an
early close are left out, as in the test.

It stops by itself when it has lost 5% of what the account had at the start. After June 30, 2027 it tells
you how it went.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.live import desk_book, halt_flag
from src.live.alpaca_client import AlpacaHTTPError
from src.live.market_hours import ET, TradingDay
from src.strategies import unusual_moves as rule

FUND = desk_book.TRIAL_FUND
OUT = timedelta(minutes=5)  # before the close
LATE = timedelta(minutes=5)  # after a half hour; from then on it waits for the next one
ARRIVES = timedelta(seconds=40)  # by then the last minute's price is there, if there was a trade
MOST_LOST = 0.05
REPORT_AFTER = "2027-06-30"


class Trial:
    def __init__(self, desk):
        self.desk, self.client = desk, desk.client
        self.past = {}

    @property
    def book(self) -> dict:
        return self.desk.book["trial"]

    # ------------------------------------------------ the day

    def tick(self, now: datetime, day: Optional[TradingDay]) -> None:
        if not day or not day.open + timedelta(minutes=1) <= now < day.close:
            return
        b, today = self.book, day.day.isoformat()
        if b["asked"] and not self.find():
            return
        if b["held"]:
            self.check(now, day)
        if b["day"] != today and not b["held"]:
            self.morning(today)
        if now >= day.close - OUT:
            self.evening()
        elif b["on"] and day.close - day.open >= timedelta(minutes=rule.MINUTES):
            self.half_hour(now, day)

    def check(self, now: datetime, day: TradingDay) -> None:
        """Is the position still there, and is it time to close it?"""
        b = self.book
        position = self.client.get_position(FUND)
        if position:
            b["price"] = float(position["current_price"] or b["price"])
        side, there = int(np.sign(b["held"])), int(float(position["qty"])) if position else 0
        gone = abs(b["held"]) - max(0, there * side)
        if gone > 0:
            limit = halt_flag.is_halted()
            why = "the daily loss limit closed it" if limit else "it was closed outside the desk"
            self.settle(gone * side, b["price"], why)
            if not b["held"]:
                return
        if b["made"] + (b["price"] - b["paid"]) * b["held"] <= -MOST_LOST * b["start"]:
            b.update(on=False, ended=f"it has lost {MOST_LOST:.0%} of the account")
            self.desk.save()
            self.leave(now, b["ended"])
            self.desk.tell(
                "The day trades have stopped",
                f"They lost {MOST_LOST:.0%} of the account, as agreed. The trial is over: "
                f"{self.desk.usd(b['made'])} in {self.trades(b['trips'])}.",
            )
        elif b["day"] != day.day.isoformat():
            made = b["made"]
            self.leave(now, "it was left from the day before")
            if not b["held"]:
                self.desk.tell(
                    "A day trade stayed open overnight",
                    f"The desk could not close it in time. It is closed now: "
                    f"{self.desk.usd(b['made'] - made)} with what it made or lost that day.",
                )
        elif now >= day.close - OUT:
            self.leave(now, "the day is over")
        elif not b["on"]:
            self.leave(now, "the trial is off")

    def morning(self, today: str) -> None:
        b = self.book
        b.update(day=today, half="", today=0.0, today_trips=0)
        if b["on"] and not b["since"]:
            b.update(since=today, start=float(self.client.get_account()["last_equity"]))
            self.desk.save()
            self.desk.tell(
                f"Day trades in {FUND} are on trial",
                "When the S&P 500 makes an unusual move, the desk goes along, and it is out at 3:55 PM. "
                f"It stops by itself if it loses {MOST_LOST:.0%}. Paper money only.",
                self.desk.button("Switch it off", "trial off"),
            )
        if b["on"] and today > REPORT_AFTER and not b["reported"]:
            b["reported"] = True
            self.desk.save()
            self.desk.tell(
                "The day trades: how it went",
                f"{self.so_far()} The price it got cost {self.desk.usd(-b['slip'])} in all.",
                self.desk.button("Switch it off", "trial off"),
            )
        self.desk.save()

    def evening(self) -> None:
        """One alert a day, if it traded"""
        b = self.book
        if b["held"] or not b["today_trips"] or b["told"] == b["day"]:
            return
        b["told"] = b["day"]
        self.desk.save()
        self.desk.tell(
            f"Day trades: {self.desk.usd(b['today'])} today",
            f"{self.trades(b['today_trips']).capitalize()} in {FUND}. {self.so_far()}",
            self.desk.button("Switch it off", "trial off"),
        )

    def half_hour(self, now: datetime, day: TradingDay) -> None:
        """Decide once after every half hour what to hold until the next."""
        b = self.book
        k = (now - day.open) // timedelta(minutes=30) - 1
        if not 0 <= k < len(rule.MARKS):
            self.history(day)  # so that it is there when the first half hour is over
            return
        at = day.open + timedelta(minutes=int(rule.MARKS[k]))
        if at.strftime("%H:%M") <= b["half"]:
            return
        if now < at + LATE:
            decided = self.decide(k, now, day)
            if not decided:
                return  # the next round looks again
            want, price, volatility = decided
            if b["held"] and np.sign(b["held"]) != want:
                self.leave(now, "the move is over")
                if b["held"]:
                    return
            if want and not b["held"] and not halt_flag.is_halted():
                self.enter(want, price, volatility, f"trial-{at:%Y%m%d-%H%M}")
        b["half"] = at.strftime("%H:%M")
        self.desk.save()

    def decide(self, k: int, now: datetime, day: TradingDay) -> Optional[Tuple[int, float, float]]:
        """What to hold after half hour k (1, -1 or 0), the price and the volatility of a day. None if the
        last minute's price has not arrived yet."""
        past, before, volatility = self.history(day)
        minute = int(rule.MARKS[k])
        days, x = rule.by_day(self.bars(day.open, now))
        if day.day.isoformat() not in days:
            return None
        x = x[days.get_loc(day.day.isoformat())]
        if np.isnan(x[minute - 1, 3]) and now < day.open + timedelta(minutes=minute) + ARRIVES:
            return None
        x = np.concatenate([past, rule.no_trade_no_change(x[None])])
        want = rule.places(x, np.full(len(x), before))[-1, k]
        return int(want), float(x[-1, minute - 1, 3]), volatility

    # ------------------------------------------------ prices

    def history(self, day: TradingDay) -> Tuple[np.ndarray, float, float]:
        """The last 14 full sessions, the last close and the volatility of a day. Asked once a day."""
        if day.day not in self.past:
            until = day.open - timedelta(minutes=1)  # Alpaca counts the last minute, too
            days, x = rule.by_day(self.bars(until - timedelta(days=40), until))
            full = x[rule.full_sessions(x)][-rule.LOOK_BACK :] if len(days) else x
            last = self.desk.calendar()[1].day.isoformat()
            if len(full) < rule.LOOK_BACK or days[-1] != last:
                raise RuntimeError(f"not enough prices of {FUND}")
            closes = pd.DataFrame(x[:, :, 3]).ffill(axis=1).iloc[:, -1]
            volatility = closes.pct_change(fill_method=None).iloc[-rule.LOOK_BACK :].std()
            full = rule.no_trade_no_change(full)
            self.past = {day.day: (full, float(closes.iloc[-1]), float(volatility))}
        return self.past[day.day]

    def bars(self, start: datetime, end: datetime) -> pd.DataFrame:
        """The fund's minutes of the sessions between the two, from IEX, the one exchange that Alpaca
        shows as it happens"""
        url = f"{self.client.config.data_base_url}/v2/stocks/{FUND}/bars"
        params = {"timeframe": "1Min", "limit": 10000, "feed": "iex", "adjustment": "all"}
        params.update(start=start.isoformat(), end=end.isoformat())
        rows = []
        while True:
            got = self.client._request("GET", url, params=dict(params))
            rows += got.get("bars") or []
            if not got.get("next_page_token"):
                break
            params["page_token"] = got["next_page_token"]
        d = pd.DataFrame(rows, columns=list("tohlcv"))
        d.columns = ["time", "open", "high", "low", "close", "volume"]
        d["time"] = pd.to_datetime(d.time, utc=True).dt.tz_convert(ET).dt.strftime("%Y-%m-%d %H:%M")
        return d[d.time.str[11:].between("09:30", "15:59")]

    # ------------------------------------------------ orders

    def enter(self, want: int, price: float, volatility: float, name: str) -> None:
        """Buy or sell short with the account's own money that is free, less when it moves a lot"""
        account = self.client.get_account()
        money = float(account["last_equity"]) * min(1.0, rule.VOLATILITY / volatility)
        shares = int(min(money, float(account["cash"])) / price)
        if shares > 0:
            self.send(want * shares, name, price, "")

    def leave(self, now: datetime, why: str) -> None:
        b = self.book
        self.send(-b["held"], f"trial-out-{now:%Y%m%d-%H%M}", b["price"], why)

    def send(self, shares: int, name: str, price: float, why: str) -> None:
        """A market order, a sale if below zero. It is noted before it is sent: if the answer gets lost,
        the next round looks for it. It does the same when Alpaca is busy."""
        self.book["asked"] = [name, shares, price, why]
        self.desk.save()
        try:
            order = self.desk.order(FUND, "buy" if shares > 0 else "sell", abs(shares), name)
        except AlpacaHTTPError as exc:
            if exc.status in self.client.RETRY_STATUS:
                raise
            print(f"  {exc}", flush=True)
            order = None
        self.answer(order)

    def find(self) -> bool:
        """What became of an order without an answer. False if it is still being filled."""
        try:
            order = self.client.get(
                "/v2/orders:by_client_order_id", client_order_id=self.book["asked"][0]
            )
        except AlpacaHTTPError as exc:
            if exc.status != 404:
                raise
            order = None  # it never arrived
        if order and order["status"] in ("new", "accepted", "pending_new", "partially_filled"):
            return False
        self.answer(order)
        return True

    def answer(self, order: Optional[dict]) -> None:
        """Write down what came of an order; None if Alpaca refused it."""
        b = self.book
        _, shares, price, why = b["asked"]
        b["asked"] = None
        filled = int(float(order["filled_qty"] or 0)) * int(np.sign(shares)) if order else 0
        if not filled:
            self.desk.save()
            return
        got = float(order["filled_avg_price"])
        if b["held"]:
            self.settle(-filled, got, why)
            return
        b.update(held=filled, paid=got, price=got, slip=b["slip"] + (got - price) * filled)
        self.desk.save()
        did = "bought" if filled > 0 else "sold short"
        self.desk.note("Trading", f"{did} {abs(filled)} {FUND} at ${got:,.2f}, a day trade")

    def settle(self, shares: int, got: float, why: str) -> None:
        """Write down that so many of the shares are gone at this price."""
        b = self.book
        made = (got - b["paid"]) * shares
        b.update(held=b["held"] - shares, made=b["made"] + made, today=b["today"] + made)
        if not b["held"]:
            b.update(trips=b["trips"] + 1, today_trips=b["today_trips"] + 1)
        self.desk.save()
        self.desk.note("Trading", f"closed {abs(shares)} {FUND}: {self.desk.usd(made)}, {why}")

    # ------------------------------------------------ you

    def switch(self, on: bool) -> None:
        if on == self.book["on"]:
            return
        if on and self.book["ended"]:
            self.desk.book["trial"] = desk_book.trial()  # it starts over
        self.book["on"] = on
        self.desk.note("Head trader", f"day trades {'on' if on else 'off'}")
        self.desk.save()
        other = "off" if on else "on"
        self.desk.tell(
            f"Day trades in {FUND} are {'on' if on else 'off'}",
            "The desk looks at every half hour from 10:00 AM to 3:30 PM and is out at 3:55 PM."
            if on
            else f"What it holds is closed within a minute. {self.so_far()}",
            self.desk.button(f"Switch it {other}", f"trial {other}"),
        )

    def so_far(self) -> str:
        b = self.book
        if not b["trips"]:
            return "No trades so far."
        since = date.fromisoformat(b["since"])
        return f"Since {since:%B} {since.day}: {self.desk.usd(b['made'])} in {self.trades(b['trips'])}."

    @staticmethod
    def trades(n: int) -> str:
        return f"{n} trade{'' if n == 1 else 's'}"
