"""The trading desk, played through with a made-up broker, phone and clock."""

import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.live import desk as D
from src.live import desk as K
from src.live import desk_book, halt_flag
from src.live.alpaca_client import AlpacaHTTPError
from src.live.market_hours import ET
from src.strategies import desk_rules as R

HOLIDAYS = {"2027-01-01", "2027-01-18"}
SHORT = {"2027-11-26"}  # the day after Thanksgiving ends at 13:00
PHONE = "https://ntfy.sh/a-phone"
PASSED = {"says": "Bonds.", "trades": 125, "won": 60.0, "average": 0.3, "day": 9.0, "holding": 0.5}


def sessions(start, end):
    days = pd.bdate_range(start, end).strftime("%Y-%m-%d")
    return [
        {"date": d, "open": "09:30", "close": "13:00" if d in SHORT else "16:00"}
        for d in days
        if d not in HOLIDAYS
    ]


class Broker:
    """Fills market orders at once, at `price`, and takes each order name once. `trouble` is raised in
    place of the next orders of a stock."""

    RETRY_STATUS = (429, 500, 502, 503, 504)
    config = SimpleNamespace(data_base_url="https://data")

    def __init__(self):
        self.price, self.shares, self.orders, self.trouble = {}, {}, {}, {}
        self.cash = 4160.0

    def get_calendar(self, start, end):
        return sessions(start, end)

    def get_account(self):
        return {"equity": "4160.00", "last_equity": "4150.00", "cash": str(self.cash)}

    def fetch_latest_trade(self, symbol):
        return {"price": self.price[symbol]} if symbol in self.price else None

    def _request(self, method, url, params):
        assert url == "https://data/v2/stocks/snapshots" and params["feed"] == "iex"
        now = {"latestTrade": {"p": 101.0}, "prevDailyBar": {"c": 100.0}}
        return {"SPY": now, "QQQ": {**now, "prevDailyBar": None}}

    def get(self, path, **params):
        if path.endswith("history"):
            return {"equity": [None, 4100.4, 4150.0]}
        if path.startswith("/v2/assets/"):
            return {"name": f"{path[11:]} Holdings, Inc. Class A Common Stock"}
        return self.orders[params["client_order_id"]]

    def get_positions(self):
        return [
            {"symbol": s, "qty": str(q), "current_price": str(self.price[s]), "unrealized_pl": "1"}
            for s, q in self.shares.items()
            if q
        ]

    def submit_order(self, symbol, side, qty, client_order_id=None):
        if self.trouble.get(symbol):
            raise self.trouble[symbol].pop(0)
        if client_order_id in self.orders:
            raise AlpacaHTTPError("client_order_id must be unique", 422)
        self.shares[symbol] = self.shares.get(symbol, 0) + (qty if side == "buy" else -qty)
        order = {"id": client_order_id, "status": "filled", "side": side, "qty": qty}
        order.update(filled_avg_price=str(self.price[symbol]), filled_qty=str(qty))
        self.orders[client_order_id] = order
        return self.orders[client_order_id]


class Phone:
    """ntfy.sh: the alerts, the screen's messages and the answers"""

    def __init__(self, page=False):
        self.alerts, self.screens, self.answers, self.page = [], [], [], page

    def __call__(self, url, data=None, headers=None):
        if url == D.PAGE:
            if not self.page:
                raise OSError("404")
        elif url == PHONE:
            self.alerts.append((headers["Title"], data.decode(), headers.get("Actions", "")))
        elif data is not None:
            assert len(data) < 4096
            self.screens.append(K.unpack(data.decode()))
        elif "-yes/json?poll=1&since=" in url:
            since = int(url.split("since=")[1])
            assert since > 1.7e9
            return "\n".join(json.dumps(a) for a in self.answers if a["time"] >= since).encode()
        else:
            raise AssertionError(url)
        return b""


def idea(symbol="AAA", rule="breakout", price=100.0, spread=2.0, shares=8, day="2026-12-31"):
    stop, target = R.levels(R.RULES[rule], price, spread)
    results = np.linspace(-0.06, 0.09, 1000)
    return {
        "id": f"{day}-{symbol}-{rule}",
        "symbol": symbol,
        "rule": rule,
        "price": price,
        "range": spread,
        "stop": stop,
        "target": target,
        "money": 832.0,
        "shares": shares,
        "outcomes": K.summary(results, np.full(1000, 3)),
        "news": {"stories": 3, "score": 0.4, "big": True, "headline": "It's <b>up</b>"},
        "open": "2027-01-04",
    }


def evening(*ideas, day="2026-12-31", above=()):
    return {
        "day": day,
        "next": "2027-01-04",
        "markets": 142,
        "ideas": list(ideas),
        "news": {"stories": 12, "by": "counting good and bad words"},
        "above": list(above),
        "record": {},
    }


class Story:
    def __init__(self, folder, monkeypatch, *ideas):
        monkeypatch.setenv("ALERT_URL", PHONE)
        monkeypatch.setattr(halt_flag, "is_halted", lambda: self.halted)
        monkeypatch.setattr(D, "bond_record", lambda: {**PASSED, "t": 3.0, "seat": True})
        if not (
            folder / "book.json"
        ).exists():  # the first alert about the bonds has a test of its own
            # and the day trades are tested in test_desk_trial.py
            off = {**desk_book.trial(), "on": False}
            desk_book.write({**desk_book.new(), "month": "told", "trial": off}, folder)
        self.halted, self.now = False, datetime(2026, 12, 31, 16, 0, tzinfo=ET)
        self.broker, self.phone, self.found = Broker(), Phone(), evening(*ideas)
        self.folder = folder
        self.start()

    def start(self):
        self.desk = D.Desk(self.broker, self.folder, lambda: self.now, self.phone, self.scan)

    def scan(self):
        found, self.found = self.found, None
        return found or evening(day=self.desk.due())

    def at(self, when, minutes=1):
        """The clock moves to `when` (day of month and time); the desk works for some minutes."""
        day, clock = when.split()
        month = date(2026, 12, 31) if day == "31" else date(2027, 1, int(day))
        self.now = datetime.combine(month, datetime.strptime(clock, "%H:%M").time(), ET)
        for _ in range(minutes):
            self.desk.tick()
            self.now += timedelta(minutes=1)
        return self

    def say(self, text):
        n = len(self.phone.answers)
        message = {"event": "message", "id": str(n), "time": int(self.now.timestamp())}
        self.phone.answers.append({**message, "message": text})
        self.now += timedelta(minutes=1)
        self.desk.tick()
        return self

    @property
    def titles(self):
        return [title for title, *_ in self.phone.alerts]


@pytest.fixture
def story(tmp_path, monkeypatch):
    return lambda *ideas: Story(tmp_path, monkeypatch, *ideas)


def test_without_a_seat_it_only_watches(story):
    s = story(idea()).at("31 16:44")
    assert not s.titles
    s.at("31 16:45")
    title, text, buttons = s.phone.alerts[0]
    assert title == "Desk: 1 idea, nothing to buy" and "AAA (breakout)" in text
    assert "body=practice on" in buttons
    s.say("buy 2026-12-31-AAA-breakout")
    assert s.titles[-1] == "Not buying AAA"
    s.at("4 09:31", 5)
    assert not s.broker.orders
    screen = s.phone.screens[-1]
    assert screen["ideas"][0]["no"] and screen["equity"] == 4160
    assert screen["curve"] == [4100, 4150, 4160]


def practice(s, *answers):
    s.at("31 16:45").say("practice on")
    for a in answers:
        s.say(a)
    return s


def test_a_yes_buys_at_the_next_open_and_the_stop_sells(story):
    s = practice(story(idea()), "buy 2026-12-31-AAA-breakout")
    assert s.titles == [
        "Desk: 1 idea, nothing to buy",
        "Practice is on",
        "Buy 8 AAA?",
        "OK: 8 AAA at the open",
    ]
    _, text, buttons = s.phone.alerts[2]
    assert "which failed its test" in text and "News: 3 stories, good" in text
    assert "body=buy 2026-12-31-AAA-breakout" in buttons and "body=skip" in buttons
    s.broker.price["AAA"] = 101.0
    s.at("4 09:30")
    assert not s.broker.orders
    s.at("4 09:31", 3)
    assert s.broker.shares == {"AAA": 8} and s.titles[-1] == "Bought 8 AAA at $101.00"
    trade = s.desk.book["trades"][0]
    assert (trade["paid"], trade["stop"], trade["target"]) == (101, 97, 109)  # from the price paid
    assert desk_book.symbols(s.folder) == {"AAA"}
    s.broker.price["AAA"] = 97.5
    s.at("4 12:00", 3)
    assert s.broker.shares == {"AAA": 8}
    s.at("4 16:45")
    s.broker.price["AAA"] = 96.9
    s.at("5 09:31", 3)  # the next day
    assert s.broker.shares == {"AAA": 0} and s.titles[-1] == "AAA: -$33"
    assert trade["why"] == "it hit its stop" and desk_book.symbols(s.folder) == set()
    assert len(s.broker.orders) == 2


def test_practice_goes_on_and_off_from_the_phone(story):
    s = practice(story())
    title, _, button = s.phone.alerts[-1]
    assert title == "Practice is on" and "-yes, method=POST, body=practice off" in button
    s.say("practice off")
    title, _, button = s.phone.alerts[-1]
    assert title == "Practice is off" and "-yes, method=POST, body=practice on" in button
    assert not s.desk.book["practice"]


def test_the_curve_ends_with_what_the_account_is_worth_now(story):
    s = story()
    s.broker.get_account = lambda: {"equity": "4150.20", "last_equity": "4150.00"}
    assert s.desk.state()["curve"] == [4100, 4150]  # after the day is in the history: not twice


def test_target_time_and_average(story):
    ideas = [idea("AAA"), idea("BBB"), idea("CCC", "mean_reversion")]
    s = practice(story(*ideas), *(f"buy {i['id']}" for i in ideas))
    s.broker.price.update(AAA=100, BBB=100, CCC=100)
    s.at("4 09:31")
    s.broker.price.update(AAA=108.0)
    s.found = evening(day="2027-01-04", above=["CCC"])
    s.at("4 15:59").at("4 16:45")  # AAA has reached its target; CCC closed above its average
    assert s.broker.shares == {"AAA": 0, "BBB": 8, "CCC": 8}
    s.broker.price.update(CCC=103)
    s.at("5 09:30")
    assert s.broker.shares["CCC"] == 8
    s.at("5 09:31")
    assert s.broker.shares["CCC"] == 0
    # 20 trading days from January 4, with the 18th closed: the last one is February 1.
    s.now = datetime(2027, 1, 29, 15, 56, tzinfo=ET)
    s.desk.tick()
    assert s.broker.shares["BBB"] == 8
    s.now = datetime(2027, 2, 1, 15, 54, tzinfo=ET)
    s.desk.tick()
    assert s.broker.shares["BBB"] == 8
    s.now += timedelta(minutes=1)
    s.desk.tick()
    assert s.broker.shares["BBB"] == 0
    ends = {t["symbol"]: t["why"] for t in s.desk.book["trades"]}
    assert ends == {
        "AAA": "it hit its target",
        "BBB": "its time was up",
        "CCC": "it is back at its average",
    }


def test_what_it_refuses(story):
    ideas = [idea(f"S{k}") for k in range(6)] + [idea("S0", "pullback"), idea("DEAR", shares=0)]
    s = practice(story(*ideas))
    assert s.titles.count("Buy 8 S0?") == 1 and len(s.titles) == 7  # five at most
    for i in ideas[:5]:
        s.say(f"buy {i['id']}")
    s.say(f"buy {ideas[5]['id']}")
    assert s.phone.alerts[-1][:2] == ("Not buying S5", "The desk holds 5 trades at most.")
    s.say(f"skip {ideas[4]['id']}").say(f"buy {ideas[6]['id']}")
    assert s.phone.alerts[-1][1] == "The desk already has S0."
    s.say(f"buy {ideas[7]['id']}")
    assert s.phone.alerts[-1][1] == "One share costs more than the desk may spend on a trade."
    for nonsense in ("buy", "buy x", "sell everything", "practice maybe", "", "buy " + "9" * 500):
        s.say(nonsense)
    s.say("practice off")  # takes back the yes to rules without a seat
    s.broker.price.update({f"S{k}": 100 for k in range(6)})
    s.at("4 09:31", 3)
    assert not s.broker.orders


def test_too_late_and_after_the_loss_limit(story):
    s = practice(story(idea(), idea("BBB")), "buy 2026-12-31-BBB-breakout")
    s.broker.price.update(AAA=100, BBB=100)
    s.halted = True
    s.at("4 09:31")
    assert not s.broker.orders and s.titles[-1] == "Not bought: 8 BBB"
    s.halted = False
    s.at("4 09:50").say("buy 2026-12-31-AAA-breakout")
    assert s.phone.alerts[-1][1] == "This idea was for an open that has passed."


def test_a_desk_that_was_off_at_the_open_does_not_buy_later(story):
    s = practice(story(idea()), "buy 2026-12-31-AAA-breakout")
    s.broker.price["AAA"] = 100
    s.start()
    s.at("4 10:30", 2)
    assert not s.broker.orders
    assert s.phone.alerts[-1][:2] == ("Not bought: 8 AAA", "The desk was not running at the open.")


def test_a_crash_between_the_order_and_the_book(story, monkeypatch):
    s = practice(story(idea()), "buy 2026-12-31-AAA-breakout")
    s.broker.price["AAA"] = 100
    with monkeypatch.context() as m:
        m.setattr(s.desk, "save", lambda: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            s.at("4 09:31")
    s.start()  # it reads its book again, which still says to buy
    s.at("4 09:32", 2)
    assert len(s.broker.orders) == 1 and s.broker.shares == {"AAA": 8}
    assert [t["paid"] for t in s.desk.book["trades"]] == [100]


def test_a_refused_order_is_reported_and_a_busy_broker_asked_again(story):
    s = practice(
        story(idea(), idea("BBB")), *(f"buy 2026-12-31-{x}-breakout" for x in ("AAA", "BBB"))
    )
    s.broker.price.update(AAA=100, BBB=100)
    s.broker.trouble = {
        "AAA": [AlpacaHTTPError("insufficient buying power", 403)],
        "BBB": [AlpacaHTTPError("busy", 503), OSError("timed out")],
    }
    for minute in range(31, 34):
        try:
            s.at(f"4 09:{minute}")
        except (AlpacaHTTPError, OSError):
            assert minute < 33
    assert s.broker.shares == {"BBB": 8}
    assert ("Not bought: 8 AAA", "Alpaca refused the order (403).", "") in s.phone.alerts


def test_one_stuck_sale_does_not_hold_up_the_others(story):
    s = practice(
        story(idea(), idea("BBB")), *(f"buy 2026-12-31-{x}-breakout" for x in ("AAA", "BBB"))
    )
    s.broker.price.update(AAA=100, BBB=100)
    s.at("4 09:31")
    s.broker.price.update(AAA=90, BBB=90)
    s.broker.trouble = {"AAA": [AlpacaHTTPError("insufficient qty available", 403)] * 2}
    s.at("4 10:00")
    assert s.broker.shares == {"AAA": 8, "BBB": 0}
    s.at("4 10:01", 2)
    assert s.broker.shares == {"AAA": 0, "BBB": 0}


def test_trouble_in_one_room_does_not_stop_the_others(story):
    s = practice(story(idea()), "buy 2026-12-31-AAA-breakout")
    s.broker.price["AAA"] = 100
    s.at("4 09:31")
    s.broker.price["AAA"] = 90

    def no_answers(url, *rest):
        if "-yes/json" in url:
            raise OSError("ntfy is down")
        return s.phone(url, *rest)

    s.desk.ask = no_answers
    with pytest.raises(OSError):
        s.at("4 10:00")
    assert s.broker.shares == {"AAA": 0} and s.titles[-1] == "AAA: -$80"


@pytest.mark.parametrize("filled", [0, 5, 8])
def test_an_order_that_fills_late_or_in_part(story, monkeypatch, filled):
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    s = practice(story(idea()), "buy 2026-12-31-AAA-breakout")
    s.broker.price["AAA"] = 100
    slow = {"id": "x", "status": "new", "filled_qty": "0", "filled_avg_price": None}
    late = {**slow, "status": "canceled", "filled_qty": str(filled), "filled_avg_price": "100"}
    cancelled = []

    def cancel(name):
        cancelled.append(name)
        s.broker.shares["AAA"] = filled
        if filled == 8:
            raise AlpacaHTTPError("order is already filled", 422)

    monkeypatch.setattr(s.broker, "submit_order", lambda *a, **k: slow)
    monkeypatch.setattr(s.broker, "get_order", lambda x: late if cancelled else slow, raising=False)
    monkeypatch.setattr(s.broker, "cancel_order", cancel, raising=False)
    s.at("4 09:31", 2)
    assert cancelled == ["x"]
    assert [t["shares"] for t in s.desk.book["trades"]] == ([filled] if filled else [])
    assert s.titles[-1] == (f"Bought {filled} AAA at $100.00" if filled else "Not bought: 8 AAA")


def test_a_holiday_it_did_not_know_of_brings_no_second_round_of_alerts(story):
    s = story(idea()).at("31 16:45")
    s.broker.get_calendar = lambda *a: 1 / 0  # so it takes January 1 for a trading day
    scans = []

    def scan():  # by then Alpaca answers again: the last day is still the 31st
        scans.append(s.now)
        return evening(idea())

    s.desk.scan = scan
    s.at("1 16:45", 30)
    assert len(scans) == 3 and len(s.titles) == 1


def test_the_bots_session_finds_the_book_where_the_desk_keeps_it():
    assert desk_book.symbols() == set()
    trades = [{"symbol": "AAA", "got": None}, {"symbol": "BBB", "got": 10.0}]
    desk_book.write({**desk_book.new(), "trades": trades})
    assert desk_book.symbols() == {"AAA"} and D.Desk(Broker()).book["trades"] == trades
    (desk_book.FOLDER / "book.json").write_text("{ broken")
    assert desk_book.symbols() == set()


def test_a_position_that_is_gone_is_closed_in_the_book(story):
    s = practice(story(idea()), "buy 2026-12-31-AAA-breakout")
    s.broker.price["AAA"] = 100
    s.at("4 09:31")
    s.broker.shares.clear()  # the daily loss limit, or you
    s.at("4 11:00", 2)
    assert s.desk.book["trades"][0]["why"] == "it was sold outside the desk"
    assert len(s.broker.orders) == 1


def test_an_answer_counts_once_and_a_dead_network_only_waits(story):
    s = practice(story(idea()))
    s.say("practice off").say("practice on")
    n = len(s.titles)
    s.at("31 18:00", 5)
    assert len(s.titles) == n

    def dead(*_):
        raise OSError("no network")

    s.desk.ask = dead
    with pytest.raises(OSError):
        s.at("31 20:05")
    s.desk.ask = s.phone
    s.at("31 20:10").say("buy 2026-12-31-AAA-breakout")
    assert s.titles[-1] == "OK: 8 AAA at the open"


def test_an_evening_it_missed_is_caught_up(story):
    s = story(idea()).at("31 16:20", 3)
    assert not s.titles  # a new desk does not look at the days before
    s.at("31 16:45")
    s.found = evening(idea("BBB", day="2027-01-04"), day="2027-01-04")
    s.start()
    s.at("5 10:00", 3)  # it was off on the evening of the 4th
    assert [i["symbol"] for i in s.desk.book["ideas"]] == ["BBB"] and len(s.titles) == 2
    s.at("9 10:00", 3)  # a Saturday: Friday's evening
    assert s.desk.book["scanned"] == "2027-01-08" and len(s.titles) == 3


def test_a_failed_scan_is_tried_again_ten_minutes_later(story):
    s, tries = story(), []

    def broken():
        tries.append(s.now)
        raise RuntimeError("no prices")

    s.desk.scan = broken
    s.now = datetime(2026, 12, 31, 16, 45, tzinfo=ET)
    for _ in range(25):
        try:
            s.desk.tick()
        except RuntimeError:
            pass
        s.now += timedelta(minutes=1)
    assert [t.minute for t in tries] == [45, 55, 5]


def test_an_answer_that_shows_up_late_still_counts(story):
    s = practice(story(idea(), idea("BBB")))
    s.say("buy 2026-12-31-AAA-breakout")
    late = {"event": "message", "id": "late", "time": s.phone.answers[-1]["time"] - 20}
    s.phone.answers.append({**late, "message": "buy 2026-12-31-BBB-breakout"})
    s.at("31 18:00")
    assert [i["answer"] for i in s.desk.book["ideas"]] == ["buy", "buy"]


def test_the_message_to_the_screen_fits(story):
    ideas = [idea(f"LONG{k}", "liquidity_sweep") for k in range(30)]
    for i in ideas:
        i["news"]["headline"] = "".join(chr(97 + (7 * k * len(i["id"])) % 26) for k in range(110))
    s = practice(story(*ideas), *(f"buy {i['id']}" for i in ideas[:5]))
    s.broker.price.update({i["symbol"]: 100 for i in ideas})
    s.at("4 09:31", 3)  # the phone checks every message's length
    screen = s.phone.screens[-1]
    assert len(screen["ideas"]) == D.ON_SCREEN and len(screen["rest"]) == 24
    assert len(screen["trades"]) == 5 and screen["found"] == 30


def test_the_screen_is_linked_once_it_is_there(story):
    s = story(idea())
    s.phone.page = True
    s.at("31 16:45")
    assert f"view, See the desk, {D.PAGE}#desk-" in s.phone.alerts[0][2]


# ---------------------------------------------------------------- bonds at the end of the month


def with_bonds(s, price=85.0):
    s.broker.price["TLT"] = price
    return s


def test_bonds_are_held_for_the_last_three_days_of_the_month(story):
    s = with_bonds(story()).at("25 15:55", 5)
    assert not s.titles
    s.at("26 10:00", 3)
    title, text, buttons = s.phone.alerts[0]
    assert title == "Buying bonds at today's close" and "Friday, January 29" in text
    assert "-yes, method=POST, body=bonds off" in buttons and len(s.titles) == 1
    s.at("26 15:56")
    assert not s.broker.orders
    s.at("26 15:57", 3)
    assert s.broker.shares == {"TLT": 44}  # 90% of 4,160 dollars
    assert s.titles[1:] == ["Bought 44 TLT at $85.00"] and desk_book.symbols(s.folder) == {"TLT"}
    s.broker.price["TLT"] = 70.0  # no stop: the rule was tested without one
    s.at("27 09:31").at("28 15:55", 5).at("29 15:56")
    assert s.broker.shares == {"TLT": 44}
    s.broker.price["TLT"] = 86.0
    s.at("29 15:57", 3)
    assert s.broker.shares == {"TLT": 0} and s.titles[2:] == ["TLT: +$44"]
    assert s.desk.book["trades"][0]["why"] == "the month is over"
    assert desk_book.symbols(s.folder) == set() and len(s.broker.orders) == 2
    s.now = datetime(2027, 2, 23, 15, 57, tzinfo=ET)  # before the last three days of February
    s.desk.tick()
    assert s.broker.shares == {"TLT": 43}


def test_the_first_alert_about_the_bonds_comes_once(story, tmp_path):
    off = {**desk_book.trial(), "on": False}
    desk_book.write({**desk_book.new(), "trial": off}, tmp_path)
    s = story().at("31 15:50").at("2 12:00")  # a Saturday
    title, text, buttons = s.phone.alerts[0]
    assert title == "Month-end bonds are on" and "body=bonds off" in buttons
    assert "buys them on Tuesday, January 26 and sells them on Friday, January 29" in text
    s.start()
    s.at("4 09:31", 3)
    assert len(s.titles) == 1


def test_bonds_go_off_and_on_from_the_phone(story):
    s = with_bonds(story()).at("26 10:00").say("bonds off").say("bonds off")
    assert s.titles == ["Buying bonds at today's close", "Month-end bonds are off"]
    s.at("26 15:57", 3)
    assert not s.broker.orders and s.desk.state()["bonds"]["on"] is False
    s.at("27 10:00").say("bonds on")
    assert "Tuesday, February 23" in s.phone.alerts[-1][1]
    s.at("27 15:57", 3)
    assert not s.broker.orders and len(s.titles) == 3


def test_bonds_switched_on_again_before_the_close_are_bought(story):
    s = with_bonds(story()).at("26 10:00").say("bonds off").say("bonds on").at("26 15:58")
    assert s.broker.shares == {"TLT": 44}


@pytest.mark.parametrize(
    "what, why",
    [
        ("halted", "The bot's daily loss limit stopped trading today."),
        ("no cash", "There is not enough cash in the account."),
        ("refused", "Alpaca refused the order (403)."),
    ],
)
def test_why_bonds_are_not_bought(story, what, why):
    s = with_bonds(story()).at("26 10:00")
    s.halted = what == "halted"
    s.broker.cash = 80.0 if what == "no cash" else 4160.0
    if what == "refused":
        s.broker.trouble["TLT"] = [AlpacaHTTPError("no", 403)]
    s.at("26 15:57", 3)
    assert s.phone.alerts[1:] == [("Not bought: TLT", why, "")] and not s.broker.orders
    s.halted = False
    s.at("27 15:57", 3)
    assert not s.broker.orders


def test_bonds_use_only_the_accounts_own_money(story):
    s = with_bonds(story())
    s.broker.cash = 1000.0
    s.at("26 15:57")
    assert s.broker.shares == {"TLT": 11}


def test_a_broker_that_is_busy_until_the_close(story):
    s = with_bonds(story())
    s.broker.trouble["TLT"] = [AlpacaHTTPError("busy", 503)] * 2
    for minute in (57, 58):
        with pytest.raises(AlpacaHTTPError):
            s.at(f"26 15:{minute}")
    s.at("26 15:59")
    assert s.broker.shares == {"TLT": 44} and len(s.titles) == 2

    s.now = datetime(2027, 2, 23, 15, 57, tzinfo=ET)
    s.broker.shares["TLT"], s.broker.trouble["TLT"] = 0, [OSError("timed out")] * 9
    s.desk.book["trades"][0]["got"] = 85.0
    for _ in range(3):
        with pytest.raises(OSError):
            s.desk.tick()
        s.now += timedelta(minutes=1)
    s.broker.trouble.clear()
    s.now = datetime(2027, 2, 24, 9, 31, tzinfo=ET)
    for _ in range(3):
        s.desk.tick()
        s.now += timedelta(minutes=1)
    assert s.phone.alerts[3:] == [
        ("Not bought: TLT", "Alpaca did not answer before the close.", "")
    ]
    assert s.broker.shares == {"TLT": 0}


def test_a_crash_between_the_bond_order_and_the_book(story, monkeypatch):
    s = with_bonds(story()).at("26 15:56")
    with monkeypatch.context() as m:
        m.setattr(s.desk, "note", lambda *a: 1 / 0)
        m.setattr(desk_book, "write", lambda book, folder: None)
        with pytest.raises(ZeroDivisionError):
            s.at("26 15:57")
    assert s.broker.shares == {"TLT": 44}
    s.start()
    s.at("26 15:58", 2)
    assert s.broker.shares == {"TLT": 44} and len(s.desk.open_trades()) == 1


def test_bonds_that_could_not_be_sold_go_the_next_morning(story):
    s = with_bonds(story()).at("26 15:57").at("29 15:50")
    s.now = datetime(2027, 2, 1, 9, 30, tzinfo=ET)
    s.desk.tick()
    assert s.broker.shares == {"TLT": 44}
    s.now = datetime(2027, 2, 1, 9, 31, tzinfo=ET)
    s.desk.tick()
    assert s.broker.shares == {"TLT": 0}


def test_bonds_on_a_short_day(story):
    s = with_bonds(story())  # November 2027: the last three days are the 26th, 29th and 30th
    s.now = datetime(2027, 11, 24, 15, 57, tzinfo=ET)
    s.desk.tick()
    assert not s.broker.orders
    s.now = datetime(2027, 11, 25, 15, 57, tzinfo=ET)
    s.desk.tick()
    assert s.broker.shares == {"TLT": 44}
    s.desk.book["trades"][0]["until"] = "2027-11-26"  # if the month ended on the short day
    for clock, left in (((12, 56), 44), ((12, 57), 0)):
        s.now = datetime(2027, 11, 26, *clock, tzinfo=ET)
        s.desk.tick()
        assert s.broker.shares == {"TLT": left}


def test_bonds_take_no_slot_and_stay_out_of_the_other_rules(story):
    s = with_bonds(story()).at("26 15:57")
    assert s.desk.slots_used() == 0 and len(s.desk.open_trades()) == 1
    s.found = evening(idea("TLT", day="2027-01-26"), day="2027-01-26", above=["TLT"])
    s.found["ideas"][0]["open"] = "2027-01-27"
    s.at("26 16:45").say("practice on")
    assert s.desk.book["trades"][0]["leave"] is False
    assert s.desk.state()["ideas"][0]["no"] == "The desk already has TLT."


def test_the_bond_rules_record_is_the_one_of_its_test():
    record = D.bond_record()
    assert record["seat"] and record["t"] >= 1.65 and record["trades"] == 125
    assert record["day"] > 0 > record["holding"]


def test_the_screen_shows_the_bonds_and_live_prices(story):
    s = with_bonds(story())
    s.now = datetime(2027, 1, 4, 10, 0, tzinfo=ET)
    s.desk.tick()
    screen = s.phone.screens[-1]
    assert screen["bonds"] == {"buy": "2027-01-26", "sell": "2027-01-29", "on": True, "fund": "TLT"}
    assert screen["tape"] == [["SPY", 101.0, 1.0]]
    assert list(screen["rules"])[0] == "month_end" and screen["rules"]["month_end"]["seat"]
    n = len(s.phone.screens)
    for _ in range(6):
        s.now += timedelta(minutes=1)
        s.desk.tick()
    assert len(s.phone.screens) == n + 2  # every three minutes
    s.at("26 15:57")
    trade = s.desk.state()["trades"][0]
    assert trade["until"] == "2027-01-29" and trade["stop"] is None
    s.broker._request = lambda *a, **k: 1 / 0
    with pytest.raises(ZeroDivisionError):
        s.desk.tape()
    s.broker._request = lambda *a, **k: (_ for _ in ()).throw(OSError("no answer"))
    assert s.desk.state()["tape"] == []


# ---------------------------------------------------------------- the rooms' work


def prices(seed, days, end="2026-12-31", move=0.02):
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(0.0003, move, days)))
    o = np.r_[50, c[:-1]] * np.exp(rng.normal(0, move / 3, days))
    up, down = np.exp(np.abs(rng.normal(0, move / 2, (2, days))))
    index = pd.bdate_range(end=end, periods=days).strftime("%Y-%m-%d")
    bars = {"open": o, "high": np.maximum(o, c) * up, "low": np.minimum(o, c) / down, "close": c}
    return pd.DataFrame({**bars, "volume": 1e6 * np.exp(rng.normal(0, 0.5, days))}, index=index)


def test_ideas_are_what_the_rules_say_on_the_last_day():
    bars = {f"S{k}": prices(k, 600) for k in range(40)}
    ideas = skipped = 0
    for day in bars["S0"].index[-4:]:
        until = {s: b.loc[:day] for s, b in bars.items()}
        said = {(s, r) for s, b in until.items() for r, x in R.signals(b).iloc[-1].items() if x}
        mine = {(i["symbol"], i["rule"]) for i in K.ideas(until, day)}
        assert mine <= said
        for symbol, rule in said:  # left out if the rule is still in an earlier trade
            earlier = R.trades(until[symbol], rule)
            busy = bool(earlier) and earlier[-1].why == "end of prices"
            assert ((symbol, rule) in mine) != busy
            skipped += busy
        ideas += len(mine)
    assert ideas and skipped
    assert K.ideas(bars, "2027-01-04") == []


@pytest.mark.parametrize("name", list(R.RULES))
def test_the_outcomes_follow_the_rule(name):
    """The same futures, but each played one by one with the rule's own code"""
    b, rule, n = prices(1, 600), R.RULES[name], 60
    got, how = K.outcomes(b, rule, 0.0005, paths=n, seed=3)
    days = min(rule.days, 60)
    rng = np.random.default_rng(3)
    last = b.iloc[-505:]
    steps = np.log(last[["open", "high", "low", "close"]].div(last["close"].shift(1), axis=0))
    steps = steps.iloc[1:].to_numpy()
    size = R.measures(b)["range20"].iat[-1]
    spans = np.maximum(steps[:, 1], 0) - np.minimum(steps[:, 2], 0)
    steps = steps * size / b["close"].iat[-1] / spans.mean()
    steps -= np.log(np.exp(steps[:, 3]).mean())
    assert np.exp(steps[:, 3]).mean() == pytest.approx(1)  # it rises and falls alike
    starts = [rng.integers(0, len(steps), n) for _ in range(0, rule.days, 5)]
    for p in range(n):
        c, rows = b["close"].iat[-1], []
        for d in range(rule.days):
            o, h, low, c = c * np.exp(steps[(starts[d // 5][p] + d % 5) % len(steps)])
            rows.append((o, h, low, c, 1e6))
        future = pd.DataFrame(rows, columns=b.columns, index=range(len(rows)))
        whole = pd.concat([b, future])
        t = R.play(whole, R.measures(whole), len(b) - 1, rule)
        assert got[p] == pytest.approx(t.got / t.paid - 1.001), (p, days)
        assert how[p] == {"stop": 0, "target": 1, "back to average": 2}.get(t.why, 3)


def test_the_size_risks_one_percent_and_a_fifth_at_most():
    assert K.size(100, 90, 4160) == {"money": 416.0, "shares": 4}  # 4 x $10 is 1% of the account
    assert K.size(100, 98, 4160) == {"money": 832.0, "shares": 8}
    assert K.size(900, 880, 4160)["shares"] == 0


def test_the_new_record_counts_from_the_first_day():
    bars = {f"S{k}": prices(k, 420, end="2027-02-26") for k in range(12)}
    groups, cost = {"stocks": bars}, {"stocks": 0.0005}
    since = "2027-01-04"
    out = K.record(groups, cost, since)
    held = K.holding(bars)
    for name in R.RULES:
        rows = []
        for b in bars.values():
            for t in R.trades(b, name):
                if b.index[t.entry] >= since:
                    first, last = held.loc[b.index[t.entry]], held.loc[b.index[t.exit]]
                    end = last["open"] if t.at_open else last["close"]
                    rows.append((t.got / t.paid - 1.001, end / first["open"] - 1, t.why))
        assert out[name]["done"] + out[name]["open"] == len(rows)
        if rows:
            assert out[name]["average"] == pytest.approx(
                100 * np.mean([r[0] for r in rows]), abs=0.01
            )
            assert out[name]["holding"] == pytest.approx(
                100 * np.mean([r[1] for r in rows]), abs=0.01
            )
    assert sum(r["done"] for r in out.values())
    whole = (
        1 + pd.concat([b["close"].pct_change() for b in bars.values()], axis=1).mean(axis=1)
    ).prod()
    assert held["close"].iat[-1] == pytest.approx(whole)


def test_the_scan_puts_it_together(monkeypatch):
    names = [f"S{k}" for k in range(40)]
    bars = {s: prices(k, 520) for k, s in enumerate(names)}
    asked = []

    class Source(Broker):
        config = type("C", (), {"data_base_url": "data"})

        def _request(self, method, url, params):
            """Two pages, and a day that is not over yet"""
            asked.append(params["symbols"])
            first = "page_token" not in params
            out = {}
            for s, b in bars.items():
                rows = b.iloc[:300] if first else b.iloc[300:]
                out[s] = [
                    {"t": f"{d}T05:00:00Z", **dict(zip("ohlcv", r))}
                    for d, r in zip(rows.index, rows.to_numpy().tolist())
                ]
                if not first:
                    out[s].append({"t": "2027-01-04T05:00:00Z", **dict(zip("ohlcv", [1] * 5))})
            return {"bars": out, "next_page_token": "x" if first else None}

    monkeypatch.setattr(D.test, "groups", lambda: {"stocks": names[:30], "funds": names[30:]})

    def news(symbols, hours):
        assert hours == 25  # since the close of the day before
        story = {"stories": 1, "score": 0.0, "big": False, "headline": "x"}
        return {"stories": 1, "by": "nobody", "stocks": {s: story for s in symbols}}

    found = D.scan(Source(), datetime(2026, 12, 31, 16, 45, tzinfo=ET), news)
    assert (found["day"], found["next"], found["markets"]) == ("2026-12-31", "2027-01-04", 40)
    assert len(asked) == 2 and set(asked[0].split(",")) == set(names)
    plain = {i["id"] for i in K.ideas(bars, "2026-12-31")}
    assert {i["id"] for i in found["ideas"]} == plain and plain
    t = [D.rule_book()[i["rule"]]["t"] for i in found["ideas"]]
    assert t == sorted(t, reverse=True)
    for i in found["ideas"]:
        assert i["open"] == "2027-01-04" and i["news"]["stories"] == 1
        assert i["name"] == f"{i['symbol']} Holdings" and len(i["outcomes"]["bars"]) == 24
    json.dumps(found)


def test_the_last_session_knows_weekends_and_waits_for_the_prices():
    b = Broker()

    def day(*when):
        return D.last_session(b, datetime(*when, tzinfo=ET)).day.isoformat()

    assert day(2026, 12, 31, 16, 44) == "2026-12-30"
    assert day(2026, 12, 31, 16, 45) == "2026-12-31"
    assert day(2027, 1, 3, 12, 0) == "2026-12-31"


@pytest.mark.parametrize(
    "asset, name",
    [
        ("Netflix, Inc. Common Stock", "Netflix"),
        ("VISA Inc.", "VISA"),
        ("Alphabet Inc. Class A Common Stock", "Alphabet"),
        ("Accenture plc Class A Ordinary Shares (Ireland)", "Accenture"),
        (
            "State Street SPDR S&P Regional Banking ETF",
            "State Street SPDR S&P Regional Banking ETF",
        ),
        ("Morgan Stanley Common Stock", "Morgan Stanley"),
    ],
)
def test_company_names_are_short(asset, name):
    broker = Broker()
    broker.get = lambda path: {"name": asset}
    assert D.company(broker, "X") == name


def test_the_rule_book_matches_the_ten_year_test():
    book = D.rule_book()
    assert set(book) == set(R.RULES) == set(D.NAMES)
    assert not any(r["seat"] for r in book.values())
