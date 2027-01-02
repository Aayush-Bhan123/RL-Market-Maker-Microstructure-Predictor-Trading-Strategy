"""The desk's day trades, played through minute by minute with a made-up market."""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from test_desk import Broker, Story, idea, sessions

from scripts.live import desk as D
from src.live import desk_book, desk_trial
from src.live.alpaca_client import AlpacaHTTPError
from src.live.market_hours import ET
from src.strategies import unusual_moves as U


class Market(Broker):
    """SPY's minutes on IEX since November, and a broker that fills at the price of the minute"""

    def __init__(self, now, seed=7, page=4000):
        super().__init__()
        self.now, self.page, self.late = now, page, 0
        self.price.update(TLT=80.0)
        rng, self.days = np.random.default_rng(seed), {}
        for row in sessions("2026-11-16", "2027-01-29"):
            price = 700 * (1 + rng.normal(0, 0.003))
            self.days[row["date"]] = self.day(price, rng.normal(0, 0.00004), rng)

    @staticmethod
    def day(price, drift, rng, noise=0.0002):
        x = np.empty((390, 5))
        for m in range(390):
            start, price = price, price * (1 + drift + rng.normal(0, noise))
            x[m] = start, max(start, price), min(start, price), price, rng.integers(100, 9000)
        return x

    def path(self, day, *points):
        """A day that runs from point to point: (minute, price)"""
        m, p = zip(*points)
        c = np.interp(np.arange(390), m, p)
        o = np.r_[c[0], c[:-1]]
        self.days[day] = np.column_stack([o, np.maximum(o, c), np.minimum(o, c), c, np.ones(390)])

    def minute(self):
        """Today's minute, or the last one of the day before"""
        now = self.now()
        m = (now.hour * 60 + now.minute) - 570
        return self.days[now.date().isoformat()][max(0, min(389, m))]

    def get_account(self):
        self.price["SPY"] = self.minute()[0]
        value = sum(q * self.price[s] for s, q in self.shares.items())
        return {"equity": self.cash + value, "last_equity": 4150.0, "cash": self.cash}

    def get(self, path, **params):
        if path == "/v2/orders:by_client_order_id" and params["client_order_id"] not in self.orders:
            raise AlpacaHTTPError("order not found", 404)
        return super().get(path, **params)

    def get_position(self, symbol):
        self.price["SPY"] = self.minute()[0]
        return next((p for p in self.get_positions() if p["symbol"] == symbol), None)

    def submit_order(self, symbol, side, qty, client_order_id=None):
        self.price["SPY"] = self.minute()[0]
        order = super().submit_order(symbol, side, qty, client_order_id)
        self.cash -= (qty if side == "buy" else -qty) * self.price[symbol]
        return {**order, "at": self.now()}

    def _request(self, method, url, params):
        if not url.endswith("/v2/stocks/SPY/bars"):
            return super()._request(method, url, params)
        assert params["feed"] == "iex" and params["timeframe"] == "1Min"
        start, end = (datetime.fromisoformat(params[k]) for k in ("start", "end"))
        end = min(
            end, self.now() - timedelta(minutes=1 + self.late)
        )  # a minute shows up when it is over
        rows = []
        for d, x in self.days.items():
            first = datetime.combine(date.fromisoformat(d), datetime.min.time(), ET)
            first += timedelta(
                minutes=565
            )  # Alpaca shows minutes before the open and after the close
            a = max(0, -((first - start) // timedelta(minutes=1)))
            b = min(397, (end - first) // timedelta(minutes=1) + 1)
            if a < b:
                utc = first.astimezone(timezone.utc)
                for m in range(a, b):
                    t = (utc + timedelta(minutes=m)).isoformat()
                    o, h, lo, c, v = x[min(389, max(0, m - 5))].tolist()
                    rows.append({"t": t, "o": o, "h": h, "l": lo, "c": c, "v": v})
        at = int(params.get("page_token", 0))
        more = str(at + self.page) if at + self.page < len(rows) else None
        return {"bars": rows[at : at + self.page] or None, "next_page_token": more}


@pytest.fixture
def play(tmp_path, monkeypatch):
    def start(seed=7, **trial):
        desk_book.write(
            {
                **desk_book.new(),
                "month": "told",
                "scanned": "2027-01-29",
                "trial": {**desk_book.trial(), **trial},
            },
            tmp_path,
        )
        s = Story(tmp_path, monkeypatch)
        s.broker = Market(lambda: s.now, seed)
        s.start()
        s.trial = lambda: s.desk.book["trial"]
        s.spy = lambda: [o for name, o in s.broker.orders.items() if name.startswith("trial-")]
        return s

    return start


def wanted(market, day):
    """What the tested rule holds after each half hour, from the whole history at once"""
    names = [d for d in market.days if d <= day]
    x = np.array([market.days[d] for d in names])
    before = np.r_[np.nan, x[:-1, -1, 3]]
    return U.places(x, before)[-1]


@pytest.mark.parametrize("seed", [1, 2])
def test_live_it_does_what_the_tested_rule_does(play, seed):
    s, seen = play(seed), set()
    for d in (4, 5, 6, 7):
        day = f"2027-01-0{d}"
        want = wanted(s.broker, day)
        for k, mark in enumerate(U.MARKS):
            clock = (datetime(2027, 1, d, 9, 30) + timedelta(minutes=int(mark))).strftime("%H:%M")
            s.at(f"{d} {clock}", 2)
            assert np.sign(s.broker.shares.get("SPY", 0)) == want[k], (day, clock)
            assert s.trial()["held"] == s.broker.shares.get("SPY", 0)
            seen.add(want[k])
        s.at(f"{d} 15:55", 3)
        assert not s.broker.shares.get("SPY") and not s.trial()["held"]
    assert len(seen) > 1
    orders = s.spy()
    made = -sum(
        float(o["filled_avg_price"]) * o["qty"] * (1 if o["side"] == "buy" else -1) for o in orders
    )
    b = s.trial()
    assert b["made"] == pytest.approx(made) and b["made"] == pytest.approx(s.broker.cash - 4160)
    assert b["trips"] == len(orders) / 2 > 1
    assert (
        4 <= max(o["qty"] for o in orders) <= 5
    )  # one share costs about 700, the account has 4,150
    # one alert at the start and one a day with trades
    days = {o["id"].replace("out-", "")[6:14] for o in orders}
    assert len(s.titles) == 1 + len(days) and s.titles[0] == "Day trades in SPY are on trial"
    assert s.titles[1].startswith("Day trades: ") and "trial off" in s.phone.alerts[1][2]


def test_from_long_to_short_takes_two_orders(play):
    s = play()
    first = s.broker.days["2026-12-31"][-1, 3]
    turn = [(0, first), (90, first * 1.03), (119, first * 0.96), (389, first * 0.95)]
    s.broker.path("2027-01-04", *turn)
    s.at("4 09:31", 119)
    assert s.trial()["held"] > 0
    s.at("4 11:30")
    assert s.trial()["held"] == s.broker.shares["SPY"] < 0
    assert list(s.broker.orders)[-2:] == ["trial-out-20270104-1130", "trial-20270104-1130"]
    assert [o["side"] for o in s.spy()] == ["buy", "sell", "sell"]
    s.at("4 15:55")
    b = s.trial()
    assert not b["held"] and b["trips"] == 2 and b["made"] == pytest.approx(s.broker.cash - 4160)


def up(s, day="2027-01-04", top=720.0):
    """A day that opens where the last one closed, rises by 11:00 and stays there"""
    first = s.broker.days["2026-12-31"][-1, 3]
    s.broker.path(day, (0, first), (90, top), (389, top + 2))
    return first


def test_it_goes_along_and_gets_out(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    b = s.trial()
    assert b["held"] == int(4150 / 750) == 5 and b["since"] == "2027-01-04" and b["start"] == 4150
    assert b["paid"] > 710 and b["slip"] == pytest.approx(0)  # bought at the price it decided on
    assert desk_book.symbols(s.folder) == {"SPY"}  # so the bot's close at 15:50 leaves it alone
    screen = s.phone.screens[-1]
    assert screen["trial"]["held"] == 5 and screen["rules"][D.DAY_TRADES]["seat"]
    s.at("4 15:54")
    assert s.trial()["held"] == 5
    s.at("4 15:55")
    assert not s.trial()["held"] and not s.broker.shares["SPY"]
    title, text, _ = s.phone.alerts[-1]
    assert title == f"Day trades: +${s.trial()['made']:.0f} today"
    assert text.startswith("1 trade in SPY. Since January 4: +$")
    assert desk_book.symbols(s.folder) == set()
    n = len(s.phone.alerts)
    s.at("4 15:56", 4)
    assert len(s.phone.alerts) == n and len(s.spy()) == 2


def test_it_never_borrows_and_trades_less_when_it_is_wild(play):
    s = play()
    up(s, top=750.0)
    s.broker.cash = 1600.0  # the rest is in other trades
    s.at("4 09:31", 90)
    assert s.trial()["held"] == 2
    s = play()
    up(s, top=750.0)
    s.broker.cash = 415.0  # the money is in bonds
    s.at("4 09:31", 90)
    assert not s.spy() and not s.trial()["held"]
    s = play()
    s.desk.day_trades.history = lambda day: (s_past(s), 700.0, 0.05)
    up(s, top=750.0)
    s.at("4 09:31", 90)
    assert s.trial()["held"] == int(4150 * 0.02 / 0.05 / 750) == 2


def s_past(s):
    days = [d for d in s.broker.days if d < "2027-01-04"][-U.LOOK_BACK :]
    return np.array([s.broker.days[d] for d in days])


def test_the_switch(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 120).say("trial off")
    assert s.titles[-1] == "Day trades in SPY are off"
    s.at("4 11:35")
    assert not s.trial()["held"] and not s.broker.shares["SPY"]
    s.at("4 11:36", 120)
    assert len(s.spy()) == 2
    s.say("trial on").at("4 13:59", 5)
    assert s.titles[-1] == "Day trades in SPY are on" and s.trial()["held"] == 5
    assert (
        s.trial()["since"] == "2027-01-04" and s.titles.count("Day trades in SPY are on trial") == 1
    )


def test_it_stops_by_itself_at_a_loss_of_five_percent(play):
    s = play()
    first = s.broker.days["2026-12-31"][-1, 3]
    s.broker.path("2027-01-04", (0, first), (90, 750.0), (100, 750.0), (110, 650.0), (389, 650.0))
    s.at("4 09:31", 111)  # before the next half hour
    b = s.trial()
    assert not b["on"] and not b["held"] and -260 < b["made"] <= -0.05 * 4150
    assert s.titles[-1] == "The day trades have stopped" and "in 1 trade." in s.phone.alerts[-1][1]
    up(s, "2027-01-05", top=780.0)
    s.at("5 09:31", 120)
    assert len(s.spy()) == 2
    s.say("trial on")  # it may start over
    b = s.trial()
    assert b["on"] and not b["ended"] and b["made"] == 0


def test_the_daily_loss_limit(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.halted, s.broker.shares["SPY"] = True, 0  # the bot's session closed everything
    s.broker.cash = 4000.0
    s.at("4 11:01")
    b = s.trial()
    assert (
        not b["held"]
        and b["trips"] == 1
        and "the daily loss limit closed it" in str(s.desk.book["log"])
    )
    s.at("4 11:02", 200)
    assert len(s.spy()) == 1  # nothing new today


def test_a_position_left_by_a_crash_is_closed_in_the_morning(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.at("5 09:30")
    assert s.trial()["held"] == 5
    s.start()  # the server starts the desk again
    s.at("5 09:31")
    b = s.trial()
    assert not b["held"] and b["day"] == "2027-01-05" and b["trips"] == 1 and b["today_trips"] == 0
    assert "it was left from the day before" in str(s.desk.book["log"])
    assert s.titles.count("A day trade stayed open overnight") == 1


def test_it_goes_on_trying_to_close_what_was_left(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.broker.trouble["SPY"] = [AlpacaHTTPError("not now", 403), AlpacaHTTPError("not now", 403)]
    s.at("5 09:31", 2)
    assert s.trial()["held"] == 5
    s.at("5 09:33")
    assert not s.trial()["held"] and not s.broker.shares["SPY"] and s.trial()["day"] == "2027-01-05"


def test_an_idea_in_the_same_fund_has_to_wait(play):
    s = play()
    s.desk.book["practice"] = True
    found = idea("SPY", price=700.0, shares=1)
    assert s.desk.why_not(found) == "The day trades use SPY."
    s.trial()["on"] = False
    assert s.desk.why_not(found) == ""


def test_it_never_sells_more_than_is_there(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.broker.shares["SPY"] = 2  # three were sold by hand
    s.at("4 11:01")
    assert s.trial()["held"] == 2 and s.trial()["trips"] == 0
    s.at("4 15:55", 2)
    assert s.broker.shares["SPY"] == 0 == s.trial()["held"] and s.trial()["trips"] == 1
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.broker.shares["SPY"] = -3  # someone turned it around: that is not the desk's
    s.at("4 11:01", 300)
    assert s.broker.shares["SPY"] == -3 and not s.trial()["held"]


def test_the_days_before_are_asked_once_and_early(play):
    s, asked = play(), []
    request = s.broker._request
    s.broker._request = lambda method, url, params: (
        asked.append(params.get("start", "")) or request(method, url, params)
    )
    s.at("4 09:31", 2)
    days_before = [a for a in asked if a and a < "2027-01-01"]
    assert len(days_before) == 3  # three pages
    s.at("4 09:59", 90)
    assert [a for a in asked if a and a < "2027-01-01"] == days_before


def test_late_prices_and_missed_half_hours(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31")
    s.broker.late = 1  # the last minute has not arrived
    s.now = datetime(2027, 1, 4, 10, 30, 10, tzinfo=ET)
    s.desk.tick()
    assert not s.spy() and s.trial()["half"] < "10:30"
    s.now += timedelta(seconds=35)  # there may have been no trade in it
    s.desk.tick()
    assert s.trial()["held"] == 5 and s.trial()["half"] == "10:30"

    s = play()
    up(s, top=750.0)
    s.at("4 11:36", 20)  # the desk was not running at 11:30
    assert not s.spy() and s.trial()["half"] == "11:30"
    s.at("4 12:00")
    assert s.trial()["held"] == 5


def test_a_busy_or_unwilling_broker(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 29)
    s.broker.trouble["SPY"] = [AlpacaHTTPError("too many requests", 429)]
    s.now = datetime(2027, 1, 4, 10, 0, tzinfo=ET)
    with pytest.raises(AlpacaHTTPError):
        s.desk.tick()
    assert not s.trial()["held"]
    s.at("4 10:01")
    assert s.trial()["held"] == 5 and list(s.broker.orders) == ["trial-20270104-1000"]

    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 29)
    s.broker.trouble["SPY"] = [AlpacaHTTPError("not allowed", 403)]
    s.at("4 10:00", 25)
    assert not s.spy() and not s.trial()["held"]  # it does not ask again until the next half hour
    s.at("4 10:30")
    assert s.trial()["held"] == 5


@pytest.mark.parametrize("crash", [False, True])
def test_the_order_was_sent_but_the_desk_did_not_hear_back(play, crash):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 29)
    submit = s.broker.submit_order

    def lost(*a, **k):
        submit(*a, **k)
        raise OSError("timed out")

    s.broker.submit_order = lost
    s.now = datetime(2027, 1, 4, 10, 0, tzinfo=ET)
    with pytest.raises(OSError):
        s.desk.tick()
    s.broker.submit_order = submit
    if crash:
        s.start()  # it only knows what it wrote down
    s.at("4 10:01")
    assert s.trial()["held"] == 5 == s.broker.shares["SPY"]  # once, not twice
    assert s.trial()["half"] == "10:00" and not s.trial()["asked"]

    s.broker.submit_order = lost  # the same when it gets out
    s.now = datetime(2027, 1, 4, 15, 55, tzinfo=ET)
    with pytest.raises(OSError):
        s.desk.tick()
    got = float(s.spy()[-1]["filled_avg_price"])
    s.broker.submit_order = submit
    s.at("4 15:56", 3)
    b = s.trial()
    assert not b["held"] and not s.broker.shares["SPY"] and len(s.spy()) == 2
    assert b["made"] == pytest.approx(s.broker.cash - 4160) and got > 750


def test_an_order_that_never_arrived_or_is_not_filled_yet(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 29)
    s.trial()["asked"] = ["trial-20270104-1000", 5, 716.0, ""]  # a crash just before it was sent
    s.at("4 10:03")
    assert s.trial()["held"] == 5 and len(s.spy()) == 1  # so it decides again
    s.at("4 15:54")
    order = s.broker.orders["trial-20270104-1000"]
    order["status"], s.trial()["asked"] = "accepted", ["trial-20270104-1000", 5, 716.0, ""]
    s.at("4 15:55", 2)
    assert s.trial()["held"] == 5  # nothing else until it is known
    order["status"], s.trial()["held"] = "filled", 0
    s.at("4 15:57")
    assert not s.trial()["held"] and not s.broker.shares["SPY"]


def test_no_trades_when_the_exchange_closes_early(play, monkeypatch):
    monkeypatch.setattr("test_desk.SHORT", {"2027-01-04"})
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 205)
    assert not s.spy() and s.trial()["day"] == "2027-01-04"


def test_it_is_out_before_the_bonds_are_bought(play):
    s = play(since="2027-01-04", start=4150.0)
    last = s.broker.days["2027-01-25"][-1, 3]
    s.broker.path("2027-01-26", (0, last), (90, last * 1.06), (389, last * 1.063))
    s.at("26 09:31", 90)
    assert s.trial()["held"] >= 4 and s.broker.cash < 1400
    s.at("26 15:55", 4)
    assert not s.trial()["held"] and s.broker.shares["TLT"] * 80 > 0.85 * 4160
    last = s.broker.days["2027-01-26"][-1, 3]
    s.broker.path("2027-01-27", (0, last), (90, last * 1.06), (389, last * 1.063))
    s.at("27 09:31", 180)
    assert not s.trial()["held"]  # the money is in bonds


def test_the_report_after_half_a_year(play, monkeypatch):
    monkeypatch.setattr(desk_trial, "REPORT_AFTER", "2027-01-04")
    s = play(since="2026-12-01", start=4150.0, made=61.0, trips=80, slip=7.5)
    s.at("4 09:31", 3)
    assert "The day trades: how it went" not in s.titles
    s.at("5 09:31", 3)
    title, text, _ = next(a for a in s.phone.alerts if a[0] == "The day trades: how it went")
    assert text == "Since December 1: +$61 in 80 trades. The price it got cost -$7.50 in all."
    s.at("6 09:31", 3)
    assert s.titles.count("The day trades: how it went") == 1


def test_an_older_book_gets_the_trial(tmp_path):
    (tmp_path / "book.json").write_text('{"practice": true}')
    book = desk_book.read(tmp_path)
    assert book["practice"] and book["trial"] == desk_book.trial()
    (tmp_path / "book.json").write_text('{"trial": {"held": 3}}')
    book = desk_book.read(tmp_path)
    assert book["trial"]["held"] == 3 and book["trial"]["on"]
    assert desk_book.symbols(tmp_path) == {"SPY"}


def test_the_record_is_the_one_of_its_test():
    r = D.day_record()
    assert r["seat"] and r["t"] >= 1.65 and r["trades"] == 1573
    assert r["day"] > r["holding"] > 0 and r["average"] == pytest.approx(r["day"] / 100, abs=0.005)
