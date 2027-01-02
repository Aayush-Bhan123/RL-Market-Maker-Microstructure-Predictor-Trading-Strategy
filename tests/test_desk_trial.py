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
    """The funds' minutes on IEX since November, and a broker that fills at the price of the minute. QQQ
    stands still at 500, so that it does not trade, unless a test moves it or asks for `second`."""

    def __init__(self, now, seed=7, page=4000, second=False):
        super().__init__()
        self.now, self.page, self.late = now, page, 0
        self.price.update(TLT=80.0)
        self.funds = {}
        for fund, level, own in (("SPY", 700, seed), ("QQQ", 500, seed + 600)):
            rng, days = np.random.default_rng(own), {}
            for row in sessions("2026-11-16", "2027-01-29"):
                price = level * (1 + rng.normal(0, 0.003))
                days[row["date"]] = self.day(price, rng.normal(0, 0.00004), rng)
                if fund == "QQQ" and not second:
                    days[row["date"]] = np.column_stack([np.full((390, 4), 500.0), np.ones(390)])
            self.funds[fund] = days
        self.days = self.funds["SPY"]

    @staticmethod
    def day(price, drift, rng, noise=0.0002):
        x = np.empty((390, 5))
        for m in range(390):
            start, price = price, price * (1 + drift + rng.normal(0, noise))
            x[m] = start, max(start, price), min(start, price), price, rng.integers(100, 9000)
        return x

    def path(self, day, *points, fund="SPY"):
        """A day that runs from point to point: (minute, price)"""
        m, p = zip(*points)
        c = np.interp(np.arange(390), m, p)
        o = np.r_[c[0], c[:-1]]
        x = np.column_stack([o, np.maximum(o, c), np.minimum(o, c), c, np.ones(390)])
        self.funds[fund][day] = x

    def prices(self):
        """Today's minute, or the last one of the day before"""
        now = self.now()
        m = max(0, min(389, (now.hour * 60 + now.minute) - 570))
        for fund, days in self.funds.items():
            self.price[fund] = days[now.date().isoformat()][m][0]

    def get_account(self):
        self.prices()
        value = sum(q * self.price[s] for s, q in self.shares.items())
        return {"equity": self.cash + value, "last_equity": 4150.0, "cash": self.cash}

    def get(self, path, **params):
        if path == "/v2/orders:by_client_order_id" and params["client_order_id"] not in self.orders:
            raise AlpacaHTTPError("order not found", 404)
        return super().get(path, **params)

    def get_position(self, symbol):
        self.prices()
        return next((p for p in self.get_positions() if p["symbol"] == symbol), None)

    def submit_order(self, symbol, side, qty, client_order_id=None):
        self.prices()
        order = super().submit_order(symbol, side, qty, client_order_id)
        self.cash -= (qty if side == "buy" else -qty) * self.price[symbol]
        return {**order, "at": self.now()}

    def _request(self, method, url, params):
        if not url.endswith("/bars"):
            return super()._request(method, url, params)
        days = self.funds[url.split("/")[-2]]
        assert params["feed"] == "iex" and params["timeframe"] == "1Min"
        start, end = (datetime.fromisoformat(params[k]) for k in ("start", "end"))
        end = min(
            end, self.now() - timedelta(minutes=1 + self.late)
        )  # a minute shows up when it is over
        rows = []
        for d, x in days.items():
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
    def start(seed=7, second=False, **trial):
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
        s.broker = Market(lambda: s.now, seed, second=second)
        s.start()
        s.trial = lambda: s.desk.book["trial"]
        s.fund = lambda fund="SPY": s.trial()["funds"][fund]
        s.held = lambda fund="SPY": s.fund(fund)["held"]
        s.orders = lambda: [o for name, o in s.broker.orders.items() if name.startswith("trial-")]
        return s

    return start


def wanted(market, day, fund):
    """What the tested rule holds after each half hour, from the whole history at once"""
    names = [d for d in market.funds[fund] if d <= day]
    x = np.array([market.funds[fund][d] for d in names])
    before = np.r_[np.nan, x[:-1, -1, 3]]
    return U.places(x, before)[-1]


@pytest.mark.parametrize("seed", [1, 2])
def test_live_it_does_what_the_tested_rule_does(play, seed):
    s, seen = play(seed, second=True), {"SPY": set(), "QQQ": set()}
    for d in (4, 5, 6, 7):
        day = f"2027-01-0{d}"
        want = {fund: wanted(s.broker, day, fund) for fund in seen}
        for k, mark in enumerate(U.MARKS):
            clock = (datetime(2027, 1, d, 9, 30) + timedelta(minutes=int(mark))).strftime("%H:%M")
            s.at(f"{d} {clock}", 2)
            for fund in seen:
                shares = s.broker.shares.get(fund, 0)
                assert np.sign(shares) == want[fund][k], (fund, day, clock)
                assert s.held(fund) == shares
                seen[fund].add(want[fund][k])
        s.at(f"{d} 15:55", 3)
        assert not any(s.broker.shares.values()) and not s.held("SPY") and not s.held("QQQ")
    assert all(len(x) > 1 for x in seen.values())
    orders = s.orders()
    made = -sum(
        float(o["filled_avg_price"]) * o["qty"] * (1 if o["side"] == "buy" else -1) for o in orders
    )
    b = s.trial()
    assert b["made"] == pytest.approx(made) and b["made"] == pytest.approx(s.broker.cash - 4160)
    assert sum(s.fund(f)["made"] for f in seen) == pytest.approx(made)
    assert sum(s.fund(f)["trips"] for f in seen) == b["trips"] == len(orders) / 2 > 2
    # half of 4,150 for each: a share of SPY costs about 700, one of QQQ about 500
    sizes = {f: {o["qty"] for o in orders if o["id"].split("-")[-3] == f} for f in seen}
    assert sizes["SPY"] <= {2, 3} and sizes["QQQ"] <= {3, 4}
    # one alert at the start and one a day with trades
    days = {o["id"].split("-")[-2] for o in orders}
    assert len(s.titles) == 1 + len(days)
    assert s.titles[0] == "Day trades in SPY and QQQ are on trial"
    assert s.titles[1].startswith("Day trades: ") and "trial off" in s.phone.alerts[1][2]


def test_from_long_to_short_takes_two_orders(play):
    s = play()
    first = s.broker.days["2026-12-31"][-1, 3]
    turn = [(0, first), (90, first * 1.03), (119, first * 0.96), (389, first * 0.95)]
    s.broker.path("2027-01-04", *turn)
    s.at("4 09:31", 119)
    assert s.held() > 0
    s.at("4 11:30")
    assert s.held() == s.broker.shares["SPY"] < 0
    assert list(s.broker.orders)[-2:] == ["trial-out-SPY-20270104-1130", "trial-SPY-20270104-1130"]
    assert [o["side"] for o in s.orders()] == ["buy", "sell", "sell"]
    s.at("4 15:55")
    b = s.trial()
    assert not s.held() and b["trips"] == 2 and b["made"] == pytest.approx(s.broker.cash - 4160)


def up(s, day="2027-01-04", top=720.0, fund="SPY"):
    """A day that opens where the last one closed, rises by 11:00 and stays there"""
    first = s.broker.funds[fund]["2026-12-31"][-1, 3]
    s.broker.path(day, (0, first), (90, top), (389, top + 2), fund=fund)


def down(s, day="2027-01-04", bottom=460.0, fund="QQQ"):
    first = s.broker.funds[fund]["2026-12-31"][-1, 3]
    s.broker.path(day, (0, first), (90, bottom), (389, bottom - 2), fund=fund)


def test_it_goes_along_and_gets_out(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    b, x = s.trial(), s.fund()
    assert s.held() == int(4150 / 2 / 750) == 2
    assert b["since"] == "2027-01-04" and b["start"] == 4150
    assert x["paid"] > 710 and b["slip"] == pytest.approx(0)  # bought at the price it decided on
    assert not s.held("QQQ")  # it stood still
    assert desk_book.symbols(s.folder) == {"SPY"}  # so the bot's close at 15:50 leaves it alone
    screen = s.phone.screens[-1]
    assert screen["trial"]["fund"] == "SPY and QQQ" and screen["rules"][D.DAY_TRADES]["seat"]
    assert [f[:2] for f in screen["trial"]["funds"]] == [["SPY", 2], ["QQQ", 0]]
    assert screen["trial"]["funds"][0][2] == pytest.approx(x["paid"], abs=0.01)
    s.at("4 15:54")
    assert s.held() == 2
    s.at("4 15:55")
    assert not s.held() and not s.broker.shares["SPY"]
    title, text, _ = s.phone.alerts[-1]
    assert title == f"Day trades: +${s.trial()['made']:.0f} today"
    assert text.startswith("1 trade. Since January 4: +$") and "(SPY +$" in text
    assert desk_book.symbols(s.folder) == set()
    n = len(s.phone.alerts)
    s.at("4 15:56", 4)
    assert len(s.phone.alerts) == n and len(s.orders()) == 2


def test_each_fund_goes_its_own_way_with_half_of_the_money(play):
    s = play()
    up(s, top=750.0)
    down(s)
    s.at("4 09:31", 90)
    assert s.held("SPY") == 2 and s.held("QQQ") == -4 == -int(4150 / 2 / s.fund("QQQ")["paid"])
    assert desk_book.symbols(s.folder) == {"SPY", "QQQ"}
    s.at("4 15:55", 2)
    assert not any(s.broker.shares.values()) and desk_book.symbols(s.folder) == set()
    b = s.trial()
    assert s.fund("SPY")["made"] > 0 < s.fund("QQQ")["made"]
    assert b["made"] == pytest.approx(s.broker.cash - 4160) and b["trips"] == b["today_trips"] == 2
    title, text, _ = s.phone.alerts[-1]
    assert text.startswith("2 trades. ") and "(SPY +$" in text and ", QQQ +$" in text


def test_it_never_borrows_and_trades_less_when_it_is_wild(play):
    s = play()
    up(s, top=750.0)
    s.broker.cash = 1600.0  # the rest is in other trades
    s.at("4 09:31", 90)
    assert s.held() == 2
    s = play()
    up(s, top=750.0)
    s.broker.cash = 415.0  # the money is in bonds
    s.at("4 09:31", 90)
    assert not s.orders() and not s.held()
    s = play()
    real, wild = s.desk.day_trades.history, (s_past(s), 700.0, 0.05)
    s.desk.day_trades.history = lambda fund, day: wild if fund == "SPY" else real(fund, day)
    up(s, top=750.0)
    s.at("4 09:31", 90)
    assert s.held() == int(4150 / 2 * 0.02 / 0.05 / 750) == 1


def s_past(s):
    days = [d for d in s.broker.days if d < "2027-01-04"][-U.LOOK_BACK :]
    return np.array([s.broker.days[d] for d in days])


def test_money_from_a_short_sale_is_not_free(play):
    s = play()
    up(s, top=750.0)
    down(s)
    s.broker.price["VXX"] = 100.0
    s.broker.shares["VXX"] = -30  # the bot sold 3,000 short and has that money in cash
    s.broker.cash += 3000.0
    s.at("4 09:31", 90)
    assert s.held("SPY") == 1 and not s.held("QQQ")  # 1,160 were free, then about 440


def test_the_switch(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 120).say("trial off")
    assert s.titles[-1] == "Day trades in SPY and QQQ are off"
    s.at("4 11:35")
    assert not s.held() and not s.broker.shares["SPY"]
    s.at("4 11:36", 120)
    assert len(s.orders()) == 2
    s.say("trial on").at("4 13:59", 5)
    assert s.titles[-1] == "Day trades in SPY and QQQ are on" and s.held() == 2
    assert s.trial()["since"] == "2027-01-04"
    assert s.titles.count("Day trades in SPY and QQQ are on trial") == 1


def test_it_stops_by_itself_when_the_two_have_lost_five_percent(play):
    s = play()
    first = s.broker.days["2026-12-31"][-1, 3]
    s.broker.path("2027-01-04", (0, first), (90, 750.0), (100, 750.0), (110, 650.0), (389, 650.0))
    qqq = [(0, 500.0), (90, 470.0), (100, 470.0), (110, 530.0), (389, 530.0)]
    s.broker.path("2027-01-04", *qqq, fund="QQQ")  # sold short, and then it rises
    s.at("4 09:31", 111)  # before the next half hour
    b = s.trial()
    assert not b["on"] and not s.held("SPY") and not s.held("QQQ")
    # neither has lost that much by itself
    assert b["made"] <= -0.05 * 4150 < min(s.fund("SPY")["made"], s.fund("QQQ")["made"])
    assert s.titles[-1] == "The day trades have stopped" and "in 2 trades." in s.phone.alerts[-1][1]
    up(s, "2027-01-05", top=780.0)
    s.at("5 09:31", 120)
    assert len(s.orders()) == 4 and s.titles.count("The day trades have stopped") == 1
    s.say("trial on")  # it may start over
    b = s.trial()
    assert b["on"] and not b["ended"] and b["made"] == 0 == s.fund("QQQ")["made"]


def test_losses_that_are_over_count_too(play):
    s = play(since="2027-01-04", start=4150.0, made=-210.0, trips=4)
    up(s, top=750.0)
    s.at("4 09:31", 90)
    assert not s.orders() and not s.trial()["on"]
    assert s.titles == ["The day trades have stopped"]


def test_the_daily_loss_limit(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.halted, s.broker.shares["SPY"] = True, 0  # the bot's session closed everything
    s.broker.cash = 4000.0
    s.at("4 11:01")
    assert not s.held() and s.trial()["trips"] == 1
    assert "the daily loss limit closed it" in str(s.desk.book["log"])
    s.at("4 11:02", 200)
    assert len(s.orders()) == 1  # nothing new today


def test_a_position_left_by_a_crash_is_closed_in_the_morning(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.at("5 09:30")
    assert s.held() == 2
    s.start()  # the server starts the desk again
    s.at("5 09:31")
    b = s.trial()
    assert not s.held() and b["day"] == "2027-01-05" and b["trips"] == 1 and b["today_trips"] == 0
    assert "it was left from the day before" in str(s.desk.book["log"])
    assert s.titles.count("A day trade stayed open overnight") == 1


def test_it_goes_on_trying_to_close_what_was_left(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.broker.trouble["SPY"] = [AlpacaHTTPError("not now", 403), AlpacaHTTPError("not now", 403)]
    s.at("5 09:31", 2)
    assert s.held() == 2
    s.at("5 09:33")
    assert not s.held() and not s.broker.shares["SPY"] and s.trial()["day"] == "2027-01-05"


def test_nothing_new_while_yesterdays_trade_is_still_open(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    up(s, "2027-01-05", top=530.0, fund="QQQ")
    s.broker.trouble["SPY"] = [AlpacaHTTPError("not now", 403)] * 500
    s.at("5 09:31", 140)
    assert s.held() == 2 and not [name for name in s.broker.orders if "QQQ" in name]


def test_the_days_result_waits_until_everything_is_out(play):
    s = play()
    up(s, top=750.0)
    down(s)
    s.at("4 09:31", 90)
    s.broker.trouble["QQQ"] = [AlpacaHTTPError("not now", 403)]
    s.at("4 15:55")
    assert not s.held() and s.held("QQQ")
    assert not [t for t in s.titles if t.startswith("Day trades: ")]
    s.at("4 15:56")
    assert not s.held("QQQ") and s.titles[-1].startswith("Day trades: ")


def test_it_keeps_count_of_the_prices_it_got(play):
    s = play()
    up(s, top=750.0)
    down(s)
    submit = s.broker.submit_order

    def worse(symbol, side, qty, client_order_id=None):
        order = submit(symbol, side, qty, client_order_id)
        got = float(order["filled_avg_price"]) + (1 if side == "buy" else -1)  # a dollar worse
        return {**order, "filled_avg_price": str(got)}

    s.broker.submit_order = worse
    s.at("4 09:31", 90)
    assert s.trial()["slip"] == pytest.approx(2 + 4)  # two shares bought, four sold short


def test_an_idea_in_one_of_the_funds_has_to_wait(play):
    s = play()
    s.desk.book["practice"] = True
    for fund in ("SPY", "QQQ"):
        found = idea(fund, price=500.0, shares=1)
        assert s.desk.why_not(found) == f"The day trades use {fund}."
    s.trial()["on"] = False
    assert s.desk.why_not(found) == ""


def test_a_fund_that_someone_else_holds_is_left_alone(play):
    s = play()
    up(s, top=750.0)
    up(s, top=530.0, fund="QQQ")
    s.broker.shares["QQQ"] = 1  # bought by hand
    s.at("4 09:31", 120)
    assert s.held("SPY") == 2 and not s.held("QQQ") and s.broker.shares["QQQ"] == 1
    assert len([row for row in s.desk.book["log"] if "no day trades in QQQ" in row[2]]) == 1


def test_trouble_with_one_fund_does_not_stop_the_other(play):
    s = play()
    up(s, top=530.0, fund="QQQ")
    request = s.broker._request

    def no_spy(method, url, params):
        if url.endswith("SPY/bars"):
            return {"bars": None, "next_page_token": None}
        return request(method, url, params)

    s.broker._request = no_spy
    s.now = datetime(2027, 1, 4, 10, 0, tzinfo=ET)
    with pytest.raises(RuntimeError, match="not enough prices of SPY"):
        s.desk.tick()
    assert s.held("QQQ") == 4 and not s.held("SPY")


def test_it_never_sells_more_than_is_there(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.broker.shares["SPY"] = 1  # one was sold by hand
    s.at("4 11:01")
    assert s.held() == 1 and s.trial()["trips"] == 0
    s.at("4 15:55", 2)
    assert s.broker.shares["SPY"] == 0 == s.held() and s.trial()["trips"] == 1
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 90)
    s.broker.shares["SPY"] = -3  # someone turned it around: that is not the desk's
    s.at("4 11:01", 300)
    assert s.broker.shares["SPY"] == -3 and not s.held()


def test_the_days_before_are_asked_once_and_early(play):
    s, asked = play(), []
    request = s.broker._request
    s.broker._request = lambda method, url, params: (
        asked.append(params.get("start", "")) or request(method, url, params)
    )
    s.at("4 09:31", 2)
    days_before = [a for a in asked if a and a < "2027-01-01"]
    assert len(days_before) == 6  # three pages for each fund
    s.at("4 09:59", 90)
    assert [a for a in asked if a and a < "2027-01-01"] == days_before


def test_late_prices_and_missed_half_hours(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31")
    s.broker.late = 1  # the last minute has not arrived
    s.now = datetime(2027, 1, 4, 10, 30, 10, tzinfo=ET)
    s.desk.tick()
    assert not s.orders() and s.fund()["half"] < "10:30"
    s.now += timedelta(seconds=35)  # there may have been no trade in it
    s.desk.tick()
    assert s.held() == 2 and s.fund()["half"] == "10:30"

    s = play()
    up(s, top=750.0)
    s.at("4 11:36", 20)  # the desk was not running at 11:30
    assert not s.orders() and s.fund()["half"] == "11:30"
    s.at("4 12:00")
    assert s.held() == 2


def test_a_busy_or_unwilling_broker(play):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 29)
    s.broker.trouble["SPY"] = [AlpacaHTTPError("too many requests", 429)]
    s.now = datetime(2027, 1, 4, 10, 0, tzinfo=ET)
    with pytest.raises(AlpacaHTTPError):
        s.desk.tick()
    assert not s.held()
    s.at("4 10:01")
    assert s.held() == 2 and list(s.broker.orders) == ["trial-SPY-20270104-1000"]

    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 29)
    s.broker.trouble["SPY"] = [AlpacaHTTPError("not allowed", 403)]
    s.at("4 10:00", 25)
    assert not s.orders() and not s.held()  # it does not ask again until the next half hour
    s.at("4 10:30")
    assert s.held() == 2


@pytest.mark.parametrize("crash", [False, True])
def test_the_order_was_sent_but_the_desk_did_not_hear_back(play, crash):
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 29)
    submit, written = s.broker.submit_order, []

    def lost(*a, **k):
        written.append(desk_book.read(s.folder)["trial"]["funds"]["SPY"]["asked"])
        submit(*a, **k)
        raise OSError("timed out")

    s.broker.submit_order = lost
    s.now = datetime(2027, 1, 4, 10, 0, tzinfo=ET)
    with pytest.raises(OSError):
        s.desk.tick()
    assert written[0][0] == "trial-SPY-20270104-1000"  # noted before it was sent
    s.broker.submit_order = submit
    if crash:
        s.start()  # it only knows what it wrote down
    s.at("4 10:01")
    assert s.held() == 2 == s.broker.shares["SPY"]  # once, not twice
    assert s.fund()["half"] == "10:00" and not s.fund()["asked"]

    s.broker.submit_order = lost  # the same when it gets out
    s.now = datetime(2027, 1, 4, 15, 55, tzinfo=ET)
    with pytest.raises(OSError):
        s.desk.tick()
    got = float(s.orders()[-1]["filled_avg_price"])
    s.broker.submit_order = submit
    s.at("4 15:56", 3)
    assert not s.held() and not s.broker.shares["SPY"] and len(s.orders()) == 2
    assert s.trial()["made"] == pytest.approx(s.broker.cash - 4160) and got > 750


@pytest.mark.parametrize("fund, top, n", [("SPY", 750.0, 2), ("QQQ", 530.0, 4)])
def test_an_order_that_never_arrived_or_is_not_filled_yet(play, fund, top, n):
    s = play()
    up(s, top=top, fund=fund)
    s.at("4 09:31", 29)
    name = f"trial-{fund}-20270104-1000"
    s.fund(fund)["asked"] = [name, n, top - 25, ""]  # a crash just before it was sent
    s.at("4 10:03")
    assert s.held(fund) == n and len(s.orders()) == 1  # so it decides again
    s.at("4 15:54")
    order = s.broker.orders[name]
    order["status"], s.fund(fund)["asked"] = "accepted", [name, n, top - 25, ""]
    s.at("4 15:55", 2)
    assert s.held(fund) == n  # nothing else until it is known
    order["status"], s.fund(fund)["held"] = "filled", 0
    s.at("4 15:57")
    assert not s.held(fund) and not s.broker.shares[fund]


def test_no_trades_when_the_exchange_closes_early(play, monkeypatch):
    monkeypatch.setattr("test_desk.SHORT", {"2027-01-04"})
    s = play()
    up(s, top=750.0)
    s.at("4 09:31", 205)
    assert not s.orders() and s.trial()["day"] == "2027-01-04"


def test_it_is_out_before_the_bonds_are_bought(play):
    s = play(since="2027-01-04", start=4150.0)

    def jump(day, before):
        for fund in ("SPY", "QQQ"):
            last = s.broker.funds[fund][before][-1, 3]
            s.broker.path(day, (0, last), (90, last * 1.06), (389, last * 1.063), fund=fund)

    jump("2027-01-26", "2027-01-25")
    s.at("26 09:31", 90)
    assert s.held("SPY") >= 2 and s.held("QQQ") >= 3 and s.broker.cash < 1400
    s.at("26 15:55", 4)
    assert not s.held("SPY") and not s.held("QQQ") and s.broker.shares["TLT"] * 80 > 0.85 * 4160
    jump("2027-01-27", "2027-01-26")
    s.at("27 09:31", 180)
    assert not s.held("SPY") and not s.held("QQQ")  # the money is in bonds


def test_the_report_after_half_a_year(play, monkeypatch):
    monkeypatch.setattr(desk_trial, "REPORT_AFTER", "2027-01-04")
    funds = {f: {**desk_book.position(), "made": m} for f, m in (("SPY", 40.0), ("QQQ", 21.0))}
    s = play(since="2026-12-01", start=4150.0, made=61.0, trips=80, slip=7.5, funds=funds)
    s.at("4 09:31", 3)
    assert "The day trades: how it went" not in s.titles
    s.at("5 09:31", 3)
    title, text, _ = next(a for a in s.phone.alerts if a[0] == "The day trades: how it went")
    assert text == (
        "Since December 1: +$61 in 80 trades (SPY +$40, QQQ +$21). Against the prices it decided on, "
        "its entries came to -$7.50."
    )
    s.at("6 09:31", 3)
    assert s.titles.count("The day trades: how it went") == 1


def test_an_older_book_gets_the_trial(tmp_path):
    def read(text):
        (tmp_path / "book.json").write_text(text)
        return desk_book.read(tmp_path)

    book = read('{"practice": true}')
    assert book["practice"] and book["trial"] == desk_book.trial()
    # from before QQQ joined: what it knew of the trial stays, what it kept for the one fund goes
    book = read('{"trial": {"on": false, "since": "2027-01-04", "held": 0, "half": "10:30"}}')
    assert not book["trial"]["on"] and book["trial"]["since"] == "2027-01-04"
    assert set(book["trial"]) == set(desk_book.trial())
    book = read('{"trial": {"funds": {"QQQ": {"held": 3}}}}')
    assert book["trial"]["funds"]["QQQ"]["held"] == 3 and book["trial"]["funds"]["SPY"]["held"] == 0
    assert desk_book.symbols(tmp_path) == {"QQQ"}
    read('{"trial": {"funds": {"SPY": {"asked": ["trial-SPY-20270104-1000", 2, 716.0, ""]}}}}')
    assert desk_book.symbols(tmp_path) == {"SPY"}  # it may just have been bought


def test_the_record_is_the_one_of_half_in_each():
    r = D.day_record()
    assert r["seat"] and r["t"] >= 1.65 and r["trades"] == 1847
    assert r["day"] > r["holding"] > 0 and r["average"] == pytest.approx(r["day"] / 100, abs=0.005)
    assert "Nasdaq-100" in r["says"]
