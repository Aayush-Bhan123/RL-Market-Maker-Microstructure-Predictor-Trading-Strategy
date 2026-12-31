#!/usr/bin/env python3
"""The trading desk. After every close it looks for ideas, reads the news on them, works out how each could
end and how much to buy, and asks you. You are the head trader: nothing is bought without your yes.

    python scripts/live/desk.py run     # all day, on the server
    python scripts/live/desk.py scan    # only look for ideas, on the last close

A rule may trade if it has a seat, which takes a pass in the ten-year test (reports/desk_rules). None has
one, so the desk watches and keeps score. If you switch practice on, you may say yes to their ideas too.
All of it is paper money.

It reaches you through ntfy.sh, like the bot's alerts, and you answer with the buttons in them. Two more
topics with secret names carry your answers and what the screen (docs/desk/index.html) shows. Nothing on
the server is open to the internet.

A trade is bought at the next open and sold by the rule's own stop, target or time limit, looked at once a
minute. It is held overnight, so the bot's 15:50 close leaves it alone. The daily loss limit does not.
"""

from __future__ import annotations

import csv
import html
import json
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.research import desk_rules as test  # noqa: E402
from src.live import desk, desk_book, halt_flag  # noqa: E402
from src.live.alpaca_client import AlpacaHTTPError, load_env, paper_client  # noqa: E402
from src.live.market_hours import ET, TradingDay, trading_day  # noqa: E402
from src.signals.news_sentiment import AlpacaNewsClient, NewsSentimentEngine  # noqa: E402
from src.strategies import desk_rules as rules  # noqa: E402

NTFY = "https://ntfy.sh"
PAGE = "https://aayush-bhan123.github.io/RL-Market-Maker-Microstructure-Predictor-Trading-Strategy/desk/"
RECORD = REPO / "reports" / "desk_rules" / "summary.csv"
HISTORY = "2025-01-02"  # daily prices from here on
OPENED = "2027-01-04"  # the desk's first day: the rules' new record counts trades from here on
SCAN_AFTER = timedelta(minutes=45)  # after the close, when the prices of all exchanges are free
BUYING = timedelta(minutes=15)  # after the open; later, an idea is out of date
ON_SCREEN = 6  # ideas shown in full; the rest are listed
LOSS_LIMIT = 200  # dollars a day, kept by the bot's session
NAMES = {
    "breakout": "breakout",
    "pullback": "pullback",
    "mean_reversion": "dip",
    "liquidity_sweep": "sweep",
    "long_term": "long-term",
}


def now_et() -> datetime:
    return datetime.now(ET)


def count(n: int, one: str, more: str = "") -> str:
    return f"{n} {one if n == 1 else more or one + 's'}"


def web(url: str, data: Optional[bytes] = None, headers: Optional[dict] = None) -> bytes:
    request = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(request, timeout=20) as answer:
        return answer.read()


# ---------------------------------------------------------------- the scan, after the close


def daily_prices(client, symbols: List[str], day: str) -> desk.Bars:
    """Daily prices up to `day`, adjusted for splits and dividends, from all exchanges."""
    end = datetime.now(timezone.utc) - timedelta(minutes=20)
    params = {"symbols": ",".join(symbols), "timeframe": "1Day", "start": HISTORY, "limit": 10000}
    params.update(end=end.strftime("%Y-%m-%dT%H:%M:%SZ"), feed="sip", adjustment="all")
    found: Dict[str, list] = {}
    while True:
        got = client._request("GET", f"{client.config.data_base_url}/v2/stocks/bars", params=params)
        for symbol, bars in (got.get("bars") or {}).items():
            found.setdefault(symbol, []).extend(bars)
        if not got.get("next_page_token"):
            break
        params["page_token"] = got["next_page_token"]
    out = {}
    for symbol, bars in found.items():
        d = pd.DataFrame(bars)
        d.index = pd.to_datetime(d["t"], utc=True).dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
        d = d.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        out[symbol] = d.loc[:day, ["open", "high", "low", "close", "volume"]].astype(float)
    return out


def last_session(client, now: datetime) -> TradingDay:
    """The last trading day whose prices are complete and free."""
    for back in range(12):
        day = trading_day(client, now.date() - timedelta(days=back))
        if day and now >= day.close + SCAN_AFTER:
            return day
    raise RuntimeError("no trading day in the last 12 days")


def read_news(symbols: List[str], hours: int) -> dict:
    """What was written about these stocks: how many stories, how good or bad, and one headline each."""
    if not symbols:
        return {"stories": 0, "by": "nobody", "stocks": {}}
    source = AlpacaNewsClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_API_SECRET"])
    engine = NewsSentimentEngine(source)
    articles = source.fetch(symbols, lookback_hours=hours, max_articles=400)
    scored = engine._score_articles(articles)
    stocks = {}
    for symbol, s in engine.aggregate(scored, symbols).items():
        mine = [a for a in scored if a.symbol == symbol]
        top = max(mine, key=lambda a: (a.materiality * a.confidence, a.created_at), default=None)
        stocks[symbol] = {
            "stories": s.n_articles,
            "score": round(s.news_score, 2),
            "big": s.has_material_event,
            "headline": html.unescape(top.headline)[:110] if top else "",
        }
    by = "Claude" if engine.backend == "claude" else "counting good and bad words"
    return {"stories": len(articles), "by": by, "stocks": stocks}


def company(client, symbol: str) -> str:
    """'Netflix, Inc. Common Stock' -> 'Netflix'"""
    try:
        name = client.get(f"/v2/assets/{symbol}")["name"]
    except (AlpacaHTTPError, OSError, KeyError):
        return ""
    name = re.split(r" (?:Common|Ordinary|Class|Capital|American Dep|Depositary)\b", name)[0]
    return re.sub(r",? (?:Inc|Incorporated|Corp|Corporation|Co|Company|plc|Ltd)\.?$", "", name)[:60]


def rule_book() -> Dict[str, dict]:
    """Each rule in words, its ten-year record and whether it has a seat."""
    with open(RECORD) as f:
        rows = {r["rule"]: r for r in csv.DictReader(f)}
    book = {}
    for name, rule in rules.RULES.items():
        r = rows[name]
        book[name] = {
            "says": rule.says,
            "trades": int(float(r["trades"])),
            "won": float(r["wins, percent"]),
            "average": float(r["average trade, percent"]),
            "day": float(r["bps a day"]),
            "holding": float(r["holding them all"]),
            "t": float(r["money t"]),
            "seat": r["seat"] == "1",
        }
    return book


def scan(client, now: Optional[datetime] = None, news=read_news) -> dict:
    """The rooms' work of one evening."""
    now = now or now_et()
    day = last_session(client, now)
    today = day.day.isoformat()
    groups = test.groups()
    prices = daily_prices(client, groups["stocks"] + groups["funds"], today)
    by_group = {g: {s: prices[s] for s in names if s in prices} for g, names in groups.items()}
    book = rule_book()
    found = desk.ideas(prices, today)
    found.sort(key=lambda i: (-book[i["rule"]]["t"], -i["traded"]))
    equity = float(client.get_account()["equity"])
    before = last_session(client, day.open)
    stories = news(
        sorted({i["symbol"] for i in found}), int((now - before.close).total_seconds() / 3600) + 1
    )
    for idea in found:
        cost = test.COST["funds" if idea["symbol"] in by_group["funds"] else "stocks"]
        results, how = desk.outcomes(prices[idea["symbol"]], rules.RULES[idea["rule"]], cost)
        idea.update(
            desk.size(idea["price"], idea["stop"], equity),
            outcomes=desk.summary(results, how),
            news=stories["stocks"].get(idea["symbol"]),
            open=day.next_session.isoformat(),
            name=company(client, idea["symbol"]),
        )
    return {
        "day": today,
        "next": day.next_session.isoformat(),
        "markets": sum(b.index[-1] == today for b in prices.values()),
        "ideas": found,
        "news": {k: stories[k] for k in ("stories", "by")},
        "above": [
            s
            for s, b in prices.items()
            if b.index[-1] == today and b["close"].iat[-1] >= b["close"].iloc[-20:].mean()
        ],
        "record": desk.record(by_group, test.COST, OPENED),
    }


# ---------------------------------------------------------------- the desk, all day


class Desk:
    def __init__(self, client, folder: Optional[Path] = None, clock=now_et, ask=web, scan=None):
        self.client, self.clock, self.ask = client, clock, ask
        self.folder = folder or desk_book.FOLDER
        self.scan = scan or self.scan_apart
        self.book = desk_book.read(self.folder)
        self.book["since"] = self.book["since"] or int(clock().timestamp())
        self.rules = rule_book()
        self.days: Dict[str, tuple] = {}
        self.shown = self.heard = self.rest_until = 0.0

    # ------------------------------------------------ small things

    def save(self) -> None:
        desk_book.write(self.book, self.folder)

    def note(self, room: str, text: str) -> None:
        """A line in the log of the rooms, which the screen shows"""
        stamp = self.clock().strftime("%Y-%m-%d %H:%M")
        print(f"[{stamp}] {room}: {text}", flush=True)
        self.book["log"] = [*self.book["log"], [stamp, room, text]][-14:]
        self.shown = 0  # the screen is out of date

    def topic(self) -> str:
        """The secret name the screen reads. Answers come in under the same name with -yes behind it."""
        path = self.folder / "topic"
        if not path.exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o600)
            path.write_text(f"desk-{secrets.token_hex(16)}")
        return path.read_text().strip()

    def link(self) -> Optional[str]:
        """The screen's address, once it is switched on"""
        try:
            self.ask(PAGE)
        except OSError:
            return None
        return f"{PAGE}#{self.topic()}"

    def button(self, label: str, answer: str) -> str:
        return f"http, {label}, {NTFY}/{self.topic()}-yes, method=POST, body={answer}, clear=true"

    def tell(self, title: str, text: str, *buttons: str) -> None:
        """An alert on your phone"""
        url = os.environ.get("ALERT_URL", "").strip()
        if not url:
            return
        headers = {"Title": title}
        link = self.link()
        if link:
            headers["Click"] = link
            buttons = (*buttons, f"view, See the desk, {link}")
        if buttons:
            headers["Actions"] = "; ".join(buttons[:3])
        try:
            self.ask(url, text.encode(), headers)
        except OSError as exc:
            print(f"  no alert: {exc}", flush=True)

    def calendar(self) -> tuple:
        """Today's session, or None, and the last one before today. Asked again every hour, because without
        an answer from Alpaca it can only guess from the weekday."""
        now = self.clock()
        hour = now.strftime("%Y-%m-%d %H")
        if hour not in self.days:
            midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
            before = last_session(self.client, midnight)
            self.days = {hour: (trading_day(self.client, now.date()), before)}
        return self.days[hour]

    def today(self) -> Optional[TradingDay]:
        return self.calendar()[0]

    def due(self) -> str:
        """The last day that should have been scanned by now. It catches up on an evening it missed, but a
        new desk starts with today."""
        today, before = self.calendar()
        if today and self.clock() >= today.close + SCAN_AFTER:
            return today.day.isoformat()
        return before.day.isoformat() if self.book["scanned"] else ""

    def may_trade(self, idea: dict) -> bool:
        return self.rules[idea["rule"]]["seat"] or self.book["practice"]

    def open_trades(self) -> List[dict]:
        return [t for t in self.book["trades"] if t["got"] is None]

    # ------------------------------------------------ your answers

    def listen(self) -> None:
        # A message can show up some seconds late, so it looks back a minute further than it needs to.
        url = f"{NTFY}/{self.topic()}-yes/json?poll=1&since={self.book['since'] - 60}"
        for line in self.ask(url).decode().splitlines():
            m = json.loads(line)
            if m.get("event") != "message" or m["id"] in self.book["seen"]:
                continue
            self.book["since"] = max(self.book["since"], int(m["time"]))
            self.book["seen"] = [*self.book["seen"], m["id"]][-50:]
            self.answer(str(m.get("message", ""))[:200].strip())
            self.save()

    def answer(self, text: str) -> None:
        found = re.fullmatch(r"(buy|skip) (\S+)|practice (on|off)", text)
        if not found:
            return
        verb, name, practice = found.groups()
        if practice:
            self.practice(practice == "on")
            return
        idea = next((i for i in self.book["ideas"] if i["id"] == name), None)
        if not idea or idea["answer"] in (verb, "done"):
            return
        what = f"{idea['shares']} {idea['symbol']}"
        if verb == "buy":
            why_not = self.why_not(idea)
            if why_not:
                self.tell(f"Not buying {idea['symbol']}", why_not)
                return
        idea["answer"] = verb
        self.note("Head trader", f"{'yes' if verb == 'buy' else 'no'} to {what}")
        if verb == "buy":
            self.tell(
                f"OK: {what} at the open",
                f"{self.when(idea['open'])}, for about {self.cost(idea)}.",
            )

    def why_not(self, idea: dict) -> str:
        """Why an idea can't be bought, or nothing"""
        day = self.today()
        if self.clock().date().isoformat() > idea["open"] or (
            day and day.day.isoformat() == idea["open"] and self.clock() >= day.open + BUYING
        ):
            return "This idea was for an open that has passed."
        if not self.may_trade(idea):
            return "Its rule has not passed the test. Switch practice on to buy it anyway."
        if not idea["shares"]:
            return "One share costs more than the desk may spend on a trade."
        waiting = [i for i in self.book["ideas"] if i["answer"] == "buy" and i is not idea]
        if len(self.open_trades()) + len(waiting) >= desk.SLOTS:
            return f"The desk holds {desk.SLOTS} trades at most."
        if any(x["symbol"] == idea["symbol"] for x in [*self.open_trades(), *waiting]):
            return f"The desk already has {idea['symbol']}."
        return ""

    def practice(self, on: bool) -> None:
        if on == self.book["practice"]:
            return
        self.book["practice"] = on
        self.note("Head trader", f"practice {'on' if on else 'off'}")
        if on:
            self.tell(
                "Practice is on",
                "The ideas come with a Buy button now. Paper money only.",
                self.button("Switch it off", "practice off"),
            )
            self.offer()
            return
        for idea in self.book["ideas"]:
            if idea["answer"] == "buy" and not self.may_trade(idea):
                idea["answer"] = ""
        self.tell(
            "Practice is off",
            "The desk only watches again. Open trades run to their end.",
            self.button("Switch it on", "practice on"),
        )

    # ------------------------------------------------ the day

    def tick(self) -> None:
        """Whatever is due now. Trouble in one room does not stop the others."""
        trouble = None
        for job in (self.hear, self.trade, self.look, self.publish):
            try:
                job(self.clock(), self.today())
            except Exception as exc:
                trouble = trouble or exc
        if trouble:
            raise trouble

    def hear(self, now: datetime, day: Optional[TradingDay]) -> None:
        waiting = any(i["answer"] == "" and not self.why_not(i) for i in self.book["ideas"])
        if now.timestamp() - self.heard >= (15 if waiting else 55):
            self.heard = now.timestamp()
            self.listen()

    def trade(self, now: datetime, day: Optional[TradingDay]) -> None:
        if day and day.open + timedelta(minutes=1) <= now < day.close:
            self.buy(day)
            self.watch(day)

    def look(self, now: datetime, day: Optional[TradingDay]) -> None:
        if self.book["scanned"] < self.due() and now.timestamp() >= self.rest_until:
            self.rest_until = now.timestamp() + 600  # if it fails, not again right away
            found = self.scan()
            if found["day"] > self.book["scanned"]:
                self.evening(found)

    def publish(self, now: datetime, day: Optional[TradingDay]) -> None:
        every = 600 if day and day.open <= now < day.close + SCAN_AFTER else 7200
        if now.timestamp() - self.shown >= every:
            self.ask(
                f"{NTFY}/{self.topic()}", desk.pack(self.state()).encode(), {"Priority": "min"}
            )
            self.shown = now.timestamp()

    def scan_apart(self) -> dict:
        """In a process of its own, so that its memory is free again afterwards"""
        done = subprocess.run(
            [sys.executable, __file__, "scan"], stdout=subprocess.PIPE, check=True, timeout=900
        )
        return json.loads(done.stdout.splitlines()[-1])

    def evening(self, found: dict) -> None:
        """New ideas are in: write them down and ask you."""
        book = self.book
        for idea in found["ideas"]:
            idea["answer"] = ""
        book.update(ideas=found["ideas"], record=found["record"], scanned=found["day"])
        book["news"], book["markets"], book["next"] = found["news"], found["markets"], found["next"]
        self.leave_on_average(found)
        n, news = len(found["ideas"]), found["news"]
        self.note("Scanning", f"looked at {found['markets']} markets, found {count(n, 'idea')}")
        if n:
            stories = count(news["stories"], "story", "stories")
            self.note("News", f"read {stories}, scored by {news['by']}")
            self.note(
                "Testing", f"played out 10,000 outcomes for {'it' if n == 1 else 'each of them'}"
            )
        self.save()
        if self.offer():
            return
        names = ", ".join(f"{i['symbol']} ({NAMES[i['rule']]})" for i in found["ideas"][:5])
        more = f" and {n - 5} more" if n > 5 else ""
        if not n:
            self.tell("Desk: no ideas today", "None of the rules says buy.")
        elif book["practice"]:
            self.tell(
                f"Desk: {count(n, 'idea')}, nothing to buy",
                f"{names}{more}. None of them fits right now.",
            )
        else:
            self.tell(
                f"Desk: {count(n, 'idea')}, nothing to buy",
                f"{names}{more}. No rule has passed its test, so the desk only watches.",
                self.button("Practice", "practice on"),
            )

    def offer(self) -> int:
        """Ask you about the ideas that may trade. Returns how many."""
        asked = 0
        for idea in self.book["ideas"]:
            if asked + len(self.open_trades()) >= desk.SLOTS:
                break
            if idea["answer"] or self.why_not(idea):
                continue
            asked += 1
            o, news = idea["outcomes"], idea["news"]
            spend = idea["shares"] * idea["price"] / 100
            seat = "" if self.rules[idea["rule"]]["seat"] else ", which failed its test"
            text = (
                f"The {NAMES[idea['rule']]} rule{seat}. About {self.cost(idea)}. In 10,000 outcomes it wins "
                f"{o['wins']:.0f}%; a bad one {self.usd(o['bad'] * spend)}, a good one {self.usd(o['good'] * spend)}."
            )
            if news and news["stories"]:
                mood = (
                    "good" if news["score"] > 0.15 else "bad" if news["score"] < -0.15 else "mixed"
                )
                text += f" News: {count(news['stories'], 'story', 'stories')}, {mood}."
            self.tell(
                f"Buy {idea['shares']} {idea['symbol']}?",
                text,
                self.button("Buy", f"buy {idea['id']}"),
                self.button("Skip", f"skip {idea['id']}"),
            )
        if asked:
            self.note("Risk", f"sized {count(asked, 'trade')}, each risking 1% of the account")
        return asked

    # ------------------------------------------------ the paper orders

    def order(self, symbol: str, side: str, qty: int, name: str) -> Optional[dict]:
        """Send a market order once, whatever happens, and wait for its fill. None if nothing filled."""
        try:
            order = self.client.submit_order(symbol, side, qty, client_order_id=name)
        except AlpacaHTTPError as exc:
            if exc.status != 422 or "client_order_id" not in str(exc):
                raise
            # it was sent before, just before a crash
            order = self.client.get("/v2/orders:by_client_order_id", client_order_id=name)
        for _ in range(20):
            if order["status"] == "filled":
                return order
            time.sleep(1)
            order = self.client.get_order(order["id"])
        try:
            self.client.cancel_order(order["id"])
        except AlpacaHTTPError:
            pass  # it filled just now
        order = self.client.get_order(order["id"])
        return order if float(order["filled_qty"] or 0) else None

    def buy(self, day: TradingDay) -> None:
        for idea in self.book["ideas"]:
            if idea["answer"] != "buy" or idea["open"] != day.day.isoformat():
                continue
            what, order = f"{idea['shares']} {idea['symbol']}", None
            if halt_flag.is_halted():
                why = "The bot's daily loss limit stopped trading today."
            elif self.clock() >= day.open + BUYING:
                why = "The desk was not running at the open."
            else:
                why = "The order did not fill, so it was cancelled."
                try:
                    order = self.order(idea["symbol"], "buy", idea["shares"], f"desk-{idea['id']}")
                except AlpacaHTTPError as exc:
                    if exc.status in self.client.RETRY_STATUS:
                        raise  # busy; the next minute tries again
                    why = f"Alpaca refused the order ({exc.status})."
                    print(f"  {exc}", flush=True)
            idea["answer"] = "done"
            if not order:
                self.save()
                self.note("Trading", f"did not buy {what}")
                self.tell(f"Not bought: {what}", why)
                continue
            shares, paid = int(float(order["filled_qty"])), float(order["filled_avg_price"])
            stop, target = rules.levels(rules.RULES[idea["rule"]], paid, idea["range"])
            trade = {k: idea[k] for k in ("id", "symbol", "rule")}
            trade.update(
                shares=shares, day=day.day.isoformat(), paid=paid, stop=stop, target=target
            )
            trade.update(price=paid, got=None, why="", leave=False)
            self.book["trades"].append(trade)
            self.save()
            self.note("Trading", f"bought {shares} {idea['symbol']} at ${paid:,.2f}")
            goal = f", target ${target:,.2f}" if target else ""
            self.tell(
                f"Bought {shares} {idea['symbol']} at ${paid:,.2f}",
                f"It sells at the stop, ${stop:,.2f}{goal}, or when its time is up.",
            )

    def watch(self, day: TradingDay) -> None:
        """Sell what has reached its stop, its target or its time."""
        mine = self.open_trades()
        if not mine:
            return
        held = {p["symbol"]: p for p in self.client.get_positions()}
        for t in mine:
            position = held.get(t["symbol"])
            if not position:
                limit = halt_flag.is_halted()
                why = "the daily loss limit closed it" if limit else "it was sold outside the desk"
                self.close(t, t["price"], why)
                continue
            t["price"] = float(position["current_price"] or t["price"])
            why = self.time_to_sell(t, day)
            if why:
                qty = min(t["shares"], int(float(position["qty"])))
                name = f"desk-sell-{t['id']}-{self.clock():%m%d%H%M}"
                try:
                    order = self.order(t["symbol"], "sell", qty, name)
                except AlpacaHTTPError as exc:
                    print(f"  could not sell {t['symbol']}: {exc}", flush=True)
                    continue  # the next minute tries again
                if order:
                    self.close(t, float(order["filled_avg_price"]), why)

    def time_to_sell(self, t: dict, day: TradingDay) -> str:
        """Why a trade is over, or nothing"""
        if t["leave"]:
            return "it is back at its average"
        if t["price"] <= t["stop"]:
            return "it hit its stop"
        if t["target"] and t["price"] >= t["target"]:
            return "it hit its target"
        if self.clock() >= day.close - timedelta(minutes=5):
            if self.age(t, day) >= rules.RULES[t["rule"]].days:
                return "its time was up"
        return ""

    def age(self, trade: dict, day: TradingDay) -> int:
        """Trading days since it was bought, both ends counted"""
        return len(self.client.get_calendar(trade["day"], day.day.isoformat()))

    def close(self, trade: dict, got: float, why: str) -> None:
        trade.update(got=got, why=why, price=got, end=self.clock().date().isoformat())
        made = (got - trade["paid"]) * trade["shares"]
        self.save()
        self.note("Trading", f"sold {trade['shares']} {trade['symbol']}: {self.usd(made)}, {why}")
        self.tell(f"{trade['symbol']}: {self.usd(made)}", f"Sold at ${got:,.2f}, because {why}.")

    def leave_on_average(self, found: dict) -> None:
        """A dip trade is over once the stock closes above its 20-day average; it is sold at the next open."""
        for t in self.open_trades():
            if rules.RULES[t["rule"]].back_to_average and t["symbol"] in found["above"]:
                t["leave"] = True

    # ------------------------------------------------ the screen

    def when(self, day: str) -> str:
        return f"{date.fromisoformat(day):%A, %B} {int(day[-2:])}"

    @staticmethod
    def usd(x: float) -> str:
        return (
            f"{'-' if x < 0 else '+'}${abs(x):,.0f}"
            if abs(x) >= 10
            else f"{'-' if x < 0 else '+'}${abs(x):,.2f}"
        )

    @staticmethod
    def cost(idea: dict) -> str:
        return f"${idea['shares'] * idea['price']:,.0f}"

    def state(self) -> dict:
        account = self.client.get_account()
        history = self.client.get("/v2/account/portfolio/history", period="3M", timeframe="1D")
        equity, last = float(account["equity"]), float(account["last_equity"])
        curve = [round(float(x)) for x in history.get("equity") or [] if x]
        if curve[-1:] != [round(equity)]:
            curve.append(round(equity))  # during the day, the history ends with the day before
        ideas = []
        for i in self.book["ideas"][:ON_SCREEN]:
            keep = ("id", "symbol", "name", "rule", "shares", "answer", "open", "outcomes", "news")
            ideas.append({k: i.get(k) for k in keep})
            ideas[-1].update({k: desk.rounded(i[k]) for k in ("price", "stop", "target", "money")})
            ideas[-1]["no"] = self.why_not(i)
        trades = self.open_trades() + [t for t in self.book["trades"] if t["got"] is not None][-5:]
        keep = ("symbol", "rule", "shares", "day", "why")
        return {
            "at": self.clock().strftime("%Y-%m-%d %H:%M"),
            "scanned": self.book["scanned"],
            "next": self.book.get("next", ""),
            "markets": self.book.get("markets", 0),
            "found": len(self.book["ideas"]),
            "rest": [
                [i["symbol"], i["rule"]] for i in self.book["ideas"][ON_SCREEN : ON_SCREEN + 24]
            ],
            "ideas": ideas,
            "news": self.book.get("news", {}),
            "rules": self.rules,
            "record": self.book.get("record", {}),
            "since": OPENED,
            "practice": self.book["practice"],
            "trades": [
                {
                    **{k: t[k] for k in keep},
                    **{k: desk.rounded(t[k]) for k in ("paid", "stop", "target", "price", "got")},
                }
                for t in trades
            ],
            "equity": round(equity, 2),
            "today": round(equity - last, 2),
            "limit": LOSS_LIMIT,
            "halted": halt_flag.is_halted(),
            "curve": curve[-60:],
            "positions": [
                [p["symbol"], float(p["qty"]), round(float(p["unrealized_pl"]), 2)]
                for p in self.client.get_positions()
            ][:12],
            "log": self.book["log"],
        }

    def run(self) -> int:
        """Until the code changes; then the server starts it again. An update is tested for some minutes
        before it is kept, so the desk waits for that."""
        moved = REPO / ".git" / "logs" / "HEAD"
        version = moved.stat().st_mtime if moved.exists() else 0
        self.note("Head trader", "the desk is open")
        while True:
            try:
                self.tick()
            except Exception as exc:  # the network, mostly; the next round tries again
                print(f"[{self.clock():%Y-%m-%d %H:%M}] {type(exc).__name__}: {exc}", flush=True)
                time.sleep(40)
            time.sleep(5)
            if moved.exists() and version != moved.stat().st_mtime < time.time() - 900:
                return 0


def main() -> int:
    load_env()
    client = paper_client("the desk")
    if sys.argv[1:] == ["run"]:
        return Desk(client).run()
    if sys.argv[1:] == ["scan"]:
        print(json.dumps(scan(client)))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
