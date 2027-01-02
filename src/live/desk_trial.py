"""The desk's trial: the funds SPY and QQQ within the day, going along with moves that are unusual for the
hour. Each gets half of the money and is decided on its own prices, so one can be held while the other is
sold short.

The rule met its marks (reports/futures_flows), but nearly all of its gain came from 2018 to 2024. So it is
on trial on the paper account, with money that is not in other trades and never with borrowed money. SPY
was the fund that had to pass; QQQ joined on January 2, 2027, before the first trade. The desk looks at
every half hour from 10:00 to 15:30 and is out at 15:55, before it buys bonds. Days with an early close are
left out, as in the test.

It stops by itself when the two together have lost 5% of what the account had at the start. After June 30,
2027 it tells you how it went.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from src.live import desk_book, halt_flag
from src.live.alpaca_client import AlpacaHTTPError
from src.live.market_hours import ET, TradingDay
from src.strategies import unusual_moves as rule

FUNDS = desk_book.TRIAL_FUNDS
SHARE = 1 / len(FUNDS)  # of the account, for each
BOTH = " and ".join(FUNDS)
OUT = timedelta(minutes=5)  # before the close
LATE = timedelta(minutes=5)  # after a half hour; from then on it waits for the next one
ARRIVES = timedelta(seconds=40)  # by then the last minute's price is there, if there was a trade
MOST_LOST = 0.05
REPORT_AFTER = "2027-06-30"


class Trial:
    def __init__(self, desk):
        self.desk, self.client = desk, desk.client
        self.past, self.said = {}, set()

    @property
    def book(self) -> dict:
        return self.desk.book["trial"]

    def held(self) -> List[str]:
        return [fund for fund in FUNDS if self.book["funds"][fund]["held"]]

    def open_gain(self) -> float:
        return sum((x["price"] - x["paid"]) * x["held"] for x in self.book["funds"].values())

    # ------------------------------------------------ the day

    def tick(self, now: datetime, day: Optional[TradingDay]) -> None:
        if not day or not day.open + timedelta(minutes=1) <= now < day.close:
            return
        b, today = self.book, day.day.isoformat()
        for fund in FUNDS:  # nothing else until every order is known
            if b["funds"][fund]["asked"] and not self.find(fund):
                return
        self.check(now, day)
        if b["day"] != today and not self.held():
            self.morning(today)
        if now >= day.close - OUT:
            self.evening()
        elif b["on"] and b["day"] == today:
            if day.close - day.open >= timedelta(minutes=rule.MINUTES):
                self.half_hours(now, day)

    def half_hours(self, now: datetime, day: TradingDay) -> None:
        """Each fund by itself: trouble with one does not stop the other."""
        trouble = None
        for fund in FUNDS:
            try:
                self.half_hour(fund, now, day)
            except Exception as exc:
                trouble = trouble or exc
        if trouble:
            raise trouble

    def check(self, now: datetime, day: TradingDay) -> None:
        """Is what the desk holds still there, has it lost too much, and is it time to get out?"""
        b = self.book
        for fund in self.held():
            self.look(fund)
        if b["on"] and b["start"] and b["made"] + self.open_gain() <= -MOST_LOST * b["start"]:
            b.update(on=False, ended=f"it has lost {MOST_LOST:.0%} of the account")
            self.desk.save()
            self.out(now, b["ended"])
            self.desk.tell(
                "The day trades have stopped",
                f"They lost {MOST_LOST:.0%} of the account, as agreed. The trial is over: "
                f"{self.desk.usd(b['made'])} in {self.trades(b['trips'])}.",
            )
        elif not self.held():
            return
        elif b["day"] != day.day.isoformat():
            made = b["made"]
            self.out(now, "it was left from the day before")
            if not self.held():
                self.desk.tell(
                    "A day trade stayed open overnight",
                    f"The desk could not close it in time. It is closed now: "
                    f"{self.desk.usd(b['made'] - made)} with what it made or lost that day.",
                )
        elif now >= day.close - OUT:
            self.out(now, "the day is over")
        elif not b["on"]:
            self.out(now, b["ended"] or "the trial is off")

    def look(self, fund: str) -> None:
        """The fund's price now, and what of the position was closed outside the desk"""
        x = self.book["funds"][fund]
        position = self.client.get_position(fund)
        if position:
            x["price"] = float(position["current_price"] or x["price"])
        side, there = int(np.sign(x["held"])), int(float(position["qty"])) if position else 0
        gone = abs(x["held"]) - max(0, there * side)
        if gone > 0:
            limit = halt_flag.is_halted()
            why = "the daily loss limit closed it" if limit else "it was closed outside the desk"
            self.settle(fund, gone * side, x["price"], why)

    def morning(self, today: str) -> None:
        b = self.book
        b.update(day=today, today=0.0, today_trips=0)
        for x in b["funds"].values():
            x["half"] = ""
        if b["on"] and not b["since"]:
            b.update(since=today, start=float(self.client.get_account()["last_equity"]))
            self.desk.save()
            self.desk.tell(
                f"Day trades in {BOTH} are on trial",
                "When the S&P 500 or the Nasdaq-100 makes an unusual move, the desk goes along with "
                "half the money each, and it is out at 3:55 PM. It stops by itself if it loses "
                f"{MOST_LOST:.0%}. Paper money only.",
                self.desk.button("Switch it off", "trial off"),
            )
        if b["on"] and today > REPORT_AFTER and not b["reported"]:
            b["reported"] = True
            self.desk.save()
            self.desk.tell(
                "The day trades: how it went",
                f"{self.so_far()} Against the prices it decided on, its entries came to "
                f"{self.desk.usd(-b['slip'])}.",
                self.desk.button("Switch it off", "trial off"),
            )
        self.desk.save()

    def evening(self) -> None:
        """One alert a day, if it traded"""
        b = self.book
        if self.held() or not b["today_trips"] or b["told"] == b["day"]:
            return
        b["told"] = b["day"]
        self.desk.save()
        self.desk.tell(
            f"Day trades: {self.desk.usd(b['today'])} today",
            f"{self.trades(b['today_trips']).capitalize()}. {self.so_far()}",
            self.desk.button("Switch it off", "trial off"),
        )

    def half_hour(self, fund: str, now: datetime, day: TradingDay) -> None:
        """Decide once after every half hour what to hold of a fund until the next."""
        x = self.book["funds"][fund]
        k = (now - day.open) // timedelta(minutes=30) - 1
        if not 0 <= k < len(rule.MARKS):
            self.history(fund, day)  # so that it is there when the first half hour is over
            return
        at = day.open + timedelta(minutes=int(rule.MARKS[k]))
        if at.strftime("%H:%M") <= x["half"]:
            return
        if now < at + LATE:
            decided = self.decide(fund, k, now, day)
            if not decided:
                return  # the next round looks again
            want, price, volatility = decided
            if x["held"] and np.sign(x["held"]) != want:
                self.leave(fund, now, "the move is over")
                if x["held"]:
                    return
            elif want and not x["held"] and self.client.get_position(fund):
                self.note_taken(fund)  # the account can only have one position in a fund
                want = 0
            if want and not x["held"] and not halt_flag.is_halted():
                self.enter(fund, want, price, volatility, f"trial-{fund}-{at:%Y%m%d-%H%M}")
        x["half"] = at.strftime("%H:%M")
        self.desk.save()

    def decide(
        self, fund: str, k: int, now: datetime, day: TradingDay
    ) -> Optional[Tuple[int, float, float]]:
        """What to hold after half hour k (1, -1 or 0), the price and the volatility of a day. None if the
        last minute's price has not arrived yet."""
        past, before, volatility = self.history(fund, day)
        minute = int(rule.MARKS[k])
        days, x = rule.by_day(self.bars(fund, day.open, now))
        if day.day.isoformat() not in days:
            return None
        x = x[days.get_loc(day.day.isoformat())]
        if np.isnan(x[minute - 1, 3]) and now < day.open + timedelta(minutes=minute) + ARRIVES:
            return None
        x = np.concatenate([past, rule.no_trade_no_change(x[None])])
        want = rule.places(x, np.full(len(x), before))[-1, k]
        return int(want), float(x[-1, minute - 1, 3]), volatility

    # ------------------------------------------------ prices

    def history(self, fund: str, day: TradingDay) -> Tuple[np.ndarray, float, float]:
        """The last 14 full sessions, the last close and the volatility of a day. Asked once a day."""
        if self.past.get(fund, (None,))[0] != day.day:
            until = day.open - timedelta(minutes=1)  # Alpaca counts the last minute, too
            days, x = rule.by_day(self.bars(fund, until - timedelta(days=40), until))
            full = x[rule.full_sessions(x)][-rule.LOOK_BACK :] if len(days) else x
            last = self.desk.calendar()[1].day.isoformat()
            if len(full) < rule.LOOK_BACK or days[-1] != last:
                raise RuntimeError(f"not enough prices of {fund}")
            closes = pd.DataFrame(x[:, :, 3]).ffill(axis=1).iloc[:, -1]
            volatility = closes.pct_change(fill_method=None).iloc[-rule.LOOK_BACK :].std()
            full = rule.no_trade_no_change(full)
            self.past[fund] = (day.day, (full, float(closes.iloc[-1]), float(volatility)))
        return self.past[fund][1]

    def bars(self, fund: str, start: datetime, end: datetime) -> pd.DataFrame:
        """A fund's minutes of the sessions between the two, from IEX, the one exchange that Alpaca
        shows as it happens"""
        url = f"{self.client.config.data_base_url}/v2/stocks/{fund}/bars"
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

    def enter(self, fund: str, want: int, price: float, volatility: float, name: str) -> None:
        """Buy or sell short with half of the account, less when the fund moves a lot. Never with borrowed
        money: what is held or sold short already, by anyone, has taken its part of the account."""
        account, positions = self.client.get_account(), self.client.get_positions()
        size = rule.VOLATILITY / max(volatility, rule.VOLATILITY)  # 1, less when it moves a lot
        money = float(account["last_equity"]) * SHARE * size
        taken = sum(
            abs(float(p["qty"]) * float(p["current_price"] or p.get("avg_entry_price") or 0))
            for p in positions
        )
        free = min(float(account["cash"]), float(account["equity"]) - taken)
        shares = int(min(money, free) / price)
        if shares > 0:
            self.send(fund, want * shares, name, price, "")

    def note_taken(self, fund: str) -> None:
        """Say once a day that a fund is left alone"""
        if (self.book["day"], fund) not in self.said:
            self.said.add((self.book["day"], fund))
            why = "while the account holds it for something else"
            self.desk.note("Trading", f"no day trades in {fund} {why}")

    def leave(self, fund: str, now: datetime, why: str) -> None:
        x = self.book["funds"][fund]
        self.send(fund, -x["held"], f"trial-out-{fund}-{now:%Y%m%d-%H%M}", x["price"], why)

    def out(self, now: datetime, why: str) -> None:
        for fund in self.held():
            self.leave(fund, now, why)

    def send(self, fund: str, shares: int, name: str, price: float, why: str) -> None:
        """A market order, a sale if below zero. It is noted before it is sent: if the answer gets lost,
        the next round looks for it. It does the same when Alpaca is busy."""
        self.book["funds"][fund]["asked"] = [name, shares, price, why]
        self.desk.save()
        try:
            order = self.desk.order(fund, "buy" if shares > 0 else "sell", abs(shares), name)
        except AlpacaHTTPError as exc:
            if exc.status in self.client.RETRY_STATUS:
                raise
            print(f"  {exc}", flush=True)
            order = None
        self.answer(fund, order)

    def find(self, fund: str) -> bool:
        """What became of an order without an answer. False if it is still being filled."""
        name = self.book["funds"][fund]["asked"][0]
        try:
            order = self.client.get("/v2/orders:by_client_order_id", client_order_id=name)
        except AlpacaHTTPError as exc:
            if exc.status != 404:
                raise
            order = None  # it never arrived
        if order and order["status"] in ("new", "accepted", "pending_new", "partially_filled"):
            return False
        self.answer(fund, order)
        return True

    def answer(self, fund: str, order: Optional[dict]) -> None:
        """Write down what came of an order; None if Alpaca refused it."""
        b, x = self.book, self.book["funds"][fund]
        _, shares, price, why = x["asked"]
        x["asked"] = None
        filled = int(float(order["filled_qty"] or 0)) * int(np.sign(shares)) if order else 0
        if not filled:
            self.desk.save()
            return
        got = float(order["filled_avg_price"])
        if x["held"]:
            self.settle(fund, -filled, got, why)
            return
        x.update(held=filled, paid=got, price=got)
        b["slip"] += (got - price) * filled
        self.desk.save()
        did = "bought" if filled > 0 else "sold short"
        self.desk.note("Trading", f"{did} {abs(filled)} {fund} at ${got:,.2f}, a day trade")

    def settle(self, fund: str, shares: int, got: float, why: str) -> None:
        """Write down that so many of the shares are gone at this price."""
        b, x = self.book, self.book["funds"][fund]
        made = (got - x["paid"]) * shares
        x.update(held=x["held"] - shares, made=x["made"] + made)
        b.update(made=b["made"] + made, today=b["today"] + made)
        if not x["held"]:
            x["trips"] += 1
            b.update(trips=b["trips"] + 1, today_trips=b["today_trips"] + 1)
        self.desk.save()
        self.desk.note("Trading", f"closed {abs(shares)} {fund}: {self.desk.usd(made)}, {why}")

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
            f"Day trades in {BOTH} are {'on' if on else 'off'}",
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
        each = ", ".join(f"{fund} {self.desk.usd(b['funds'][fund]['made'])}" for fund in FUNDS)
        return (
            f"Since {since:%B} {since.day}: {self.desk.usd(b['made'])} in "
            f"{self.trades(b['trips'])} ({each})."
        )

    @staticmethod
    def trades(n: int) -> str:
        return f"{n} trade{'' if n == 1 else 's'}"
