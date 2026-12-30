#!/usr/bin/env python3
"""Ten years of the strategies the bot trades: would any of them have made money?

Gap fade, sector rotation, the VXX short and the pairs went live without a backtest, because there
were no prices for one. alpaca_history.py has them now, from January 2016. This replays the four
rules on them with the settings of scripts/daily_autorun.sh. It stops at 2026-07-24; the days after
that stay sealed. It places no orders.

Registered 2026-12-30, before any result:

  as it runs
    gap      28 stocks, every 15 minutes from 9:35 to 14:50. A stock 5 to 30% above its last close is
             sold, one as far below it is bought: $200 each, five at most, each stock once a day. Out
             at a 3% loss, when half the gap has closed, or at 15:50.
    sectors  Mondays at 9:35. Buys the two sector funds with the best 20 days and sells the two with
             the worst, $300 each. Out at 15:50.
    vxx      At 9:35, sells $300 of VXX when it is 30% above its 20-day average. Out at 15:50.
    pairs    Up to ten of 55 pairs, picked every week the way scan_universe.py does. Every 5 minutes:
             in at 2 standard deviations, out below 0.5, with the bot's own stops and limits. It
             leaves out the RL model, whose past versions were never saved, and the account-wide
             loss limits.
  as meant   The same without what seems to be in the way: no close at 15:50 (gap: up to 3 days;
             sectors: until they drop out on a later Monday; vxx: until it is back at its average or
             10% against, looked at once a day). For pairs: each pair remembers its own best profit
             and last scores. In the bot, all pairs share one memory of them.
  prices     Decides on the last price before each 5-minute mark, trades at the first one after it.
  costs      A side: 5 basis points for gap and vxx, 2 for sectors and for each leg of a pair.
  marks      On the t of the weekly net result, a trade counting in the week it was opened. 2.5 or
             more: keep it (eight rules are tested at once, and that is 5% divided by eight). Zero or
             less: switch it off. Between them: not proven.

The stocks are the ones on the bot's list today. The ones that failed since 2016 are not on it, which
flatters buying after a fall.

    python scripts/research/alpaca_history.py
    python scripts/research/bot_ten_years.py            # or: gap, sectors, vxx, pairs
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.live import gap_fade, scan_universe, sector_rotation  # noqa: E402
from src.live.alpaca_paper import AlpacaPairsPaperBot  # noqa: E402
from src.live.guardrails import GuardrailConfig, TradingGuardrails  # noqa: E402
from src.live.regime import RegimeDetector  # noqa: E402

PRICES = REPO / "data" / "alpaca_history"
END = "2026-07-24"
MARKS = 78  # 9:30, 9:35, ... 15:55
HALF_DAYS = """2016-11-25 2017-07-03 2017-11-24 2018-07-03 2018-11-23 2018-12-24 2019-07-03 2019-11-29
2019-12-24 2020-11-27 2020-12-24 2021-11-26 2022-11-25 2023-07-03 2023-11-24 2024-07-03 2024-11-29
2024-12-24 2025-07-03 2025-11-28 2025-12-24""".split()
COST = {"gap": 5, "sectors": 2, "vxx": 5, "pairs": 2}  # basis points a side
KEEP = 2.5
COLUMNS = ["day", "name", "side", "gross", "net", "usd", "why"]


def mark(hhmm: str) -> int:
    return (int(hhmm[:2]) * 60 + int(hhmm[3:]) - 570) // 5


class Prices:
    """Daily and five-minute prices on one calendar, up to END."""

    def __init__(self, folder: Path = PRICES):
        self.folder = folder
        self.close: Dict[str, np.ndarray] = {}
        self.volume: Dict[str, np.ndarray] = {}
        self.fits: Dict[tuple, object] = {}  # cointegration tests, shared by both pairs runs
        self.days = self._read("SPY", "1Day").index.to_numpy()
        for path in sorted((folder / "1Day").glob("*.csv.gz")):
            symbol = path.name.split(".")[0]
            d = self._read(symbol, "1Day").reindex(self.days)
            self.close[symbol], self.volume[symbol] = d["close"].to_numpy(), d["volume"].to_numpy()
        dates = pd.to_datetime(pd.Series(self.days))
        self.monday = (dates.dt.weekday == 0).to_numpy()
        self.week = dates.dt.to_period("W-SUN")
        self.new_week = (self.week != self.week.shift()).to_numpy()
        # Friday, or the day before a holiday. The last day of all is a Friday.
        self.before_break = ((dates.shift(-1) - dates).dt.days.fillna(3) > 1).to_numpy()
        # A 13:00 close moves the bot's time limits three hours forward.
        self.short = np.isin(self.days, HALF_DAYS)
        self.shift = np.where(self.short, mark("12:30"), 0)

    def _read(self, symbol: str, timeframe: str) -> pd.DataFrame:
        d = pd.read_csv(self.folder / timeframe / f"{symbol}.csv.gz", index_col="time")
        return d[d.index.str[:10] <= END]

    def five(self, symbol: str) -> Tuple[np.ndarray, np.ndarray]:
        """The last price before each mark of each day, and the first one at or after it."""
        d = self._read(symbol, "5Min")
        opens, closes = (np.full((len(self.days), MARKS), np.nan, np.float32) for _ in range(2))
        day = pd.Index(self.days).get_indexer(d.index.str[:10])
        at = (
            d.index.str[11:13].astype(int) * 60 + d.index.str[14:16].astype(int) - 570
        ).to_numpy() // 5
        on = day >= 0
        opens[day[on], at[on]] = d["open"].to_numpy()[on]
        closes[day[on], at[on]] = d["close"].to_numpy()[on]
        for a in (opens, closes):  # what was traded after a 13:00 close
            a[self.short, mark("13:00") :] = np.nan
        before = np.full_like(closes, np.nan)
        before[:, 1:] = pd.DataFrame(closes).ffill(axis=1).to_numpy()[:, :-1]
        return before, np.where(np.isnan(opens), before, opens)

    def stack(self, symbols: List[str]):
        """before[symbol, day, mark], after[...] and the daily closes[symbol, day]."""
        before, after = zip(*(self.five(s) for s in symbols))
        return np.stack(before), np.stack(after), np.stack([self.close[s] for s in symbols])


def trade(
    what: str, day: str, name: str, side: int, start: float, end: float, usd: float, why="", costs=2
):
    """One finished trade. costs: how many times the cost of one side was paid."""
    gross = side * (end / start - 1) * 1e4
    net = gross - costs * COST[what]
    return dict(day=day, name=name, side=side, gross=gross, net=net, usd=usd * net / 1e4, why=why)


# ---------------------------------------------------------------- gap fade
@dataclass
class Fade:
    day: int
    side: int
    price: float
    seen: float  # the price it was decided on; the bot measures its stop from there
    close: float  # the close it gapped from
    gap: float


def gap(p: Prices, as_meant: bool = False) -> pd.DataFrame:
    names = [s for s in gap_fade.DEFAULT_WATCHLIST if s in p.close]
    before, after, closes = p.stack(names)
    closes = pd.DataFrame(closes).ffill(axis=1).to_numpy()
    book: Dict[int, Fade] = {}
    out = []

    def leave(i: int, price: float, why: str) -> None:
        f = book.pop(i)
        out.append(trade("gap", p.days[f.day], names[i], f.side, f.price, price, 200, why))

    for d in range(1, len(p.days)):
        last, no_entry = mark("15:50") - p.shift[d], mark("15:00") - p.shift[d]
        done = set()
        for i in [i for i in book if np.isnan(after[i, d]).all()]:
            leave(i, closes[i, d - 1], "gone")
        for k in range(1, last + 1, 3):
            now = before[:, d, k]
            for i, f in list(book.items()):
                if np.isnan(now[i]):
                    continue
                against = f.side * (f.seen - now[i]) / f.seen
                closed = 1 - abs(now[i] / f.close - 1) / abs(f.gap)
                why = "stop" if against >= 0.03 else "target" if closed >= 0.5 else ""
                if not why and np.busday_count(p.days[f.day], p.days[d]) >= 3:
                    why = "3 days"
                if not why and k == last and not as_meant:
                    why = "15:50"
                if why:
                    leave(i, after[i, d, k], why)
                    done.add(i)
            if k >= no_entry:
                continue
            gaps = now / closes[:, d - 1] - 1
            size = np.abs(gaps)
            found = np.flatnonzero((size >= 0.05) & (size <= 0.30))
            for i in found[np.argsort(-size[found])]:
                if len(book) >= 5:
                    break
                if i not in book and i not in done:
                    side = -1 if gaps[i] > 0 else 1
                    book[i] = Fade(d, side, after[i, d, k], now[i], closes[i, d - 1], gaps[i])
                    done.add(i)
    for i in list(book):
        leave(i, closes[i, -1], "end")
    return pd.DataFrame(out, columns=COLUMNS)


# ---------------------------------------------------------------- sector rotation
def sectors(p: Prices, as_meant: bool = False) -> pd.DataFrame:
    names = [s for s in sector_rotation.SECTORS if s in p.close]
    before, after, closes = p.stack(names)
    want = {}
    for d in np.flatnonzero(p.monday):
        if d < 20:
            continue
        past = before[:, d, 1] / closes[:, d - 20] - 1
        rank = [i for i in np.argsort(-past) if np.isfinite(past[i])]
        want[d] = {**{i: 1 for i in rank[:2]}, **{i: -1 for i in rank[-2:]}}
    out = []
    mondays = list(want)
    for j, d in enumerate(mondays):
        for i, side in want[d].items():
            start = after[i, d, 1]
            if not as_meant:
                end = after[i, d, mark("15:50") - p.shift[d]]
                out.append(trade("sectors", p.days[d], names[i], side, start, end, 300, "15:50"))
            elif j + 1 < len(mondays):  # one row a week; only a leg that comes or goes pays
                nxt = mondays[j + 1]
                comes = j == 0 or want[mondays[j - 1]].get(i) != side
                goes = want[nxt].get(i) != side
                end = after[i, nxt, 1]
                row = trade("sectors", p.days[d], names[i], side, start, end, 300, "", comes + goes)
                out.append(row)
    return pd.DataFrame(out, columns=COLUMNS)


# ---------------------------------------------------------------- VXX after a jump
def vxx(p: Prices, as_meant: bool = False) -> pd.DataFrame:
    before, after = p.five("VXX")
    average = pd.Series(p.close["VXX"]).rolling(20).mean().shift(1).to_numpy()
    out = []
    entry = None  # (day, price) while it is held overnight
    for d in range(len(p.days)):
        now, price = before[d, 1], after[d, 1]
        if np.isnan(now) or np.isnan(average[d]):
            continue
        if entry is not None:
            why = "stop" if now / entry[1] - 1 >= 0.10 else "average" if now <= average[d] else ""
            if why:
                out.append(trade("vxx", p.days[entry[0]], "VXX", -1, entry[1], price, 300, why))
                entry = None
        elif now / average[d] - 1 >= 0.30:
            if as_meant:
                entry = (d, price)
            else:
                end = after[d, mark("15:50") - p.shift[d]]
                out.append(trade("vxx", p.days[d], "VXX", -1, price, end, 300, "15:50"))
    if entry is not None:
        end = p.close["VXX"][-1]
        out.append(trade("vxx", p.days[entry[0]], "VXX", -1, entry[1], end, 300, "end"))
    return pd.DataFrame(out, columns=COLUMNS)


# ---------------------------------------------------------------- pairs
class History:
    """Stands in for the bot's Alpaca client on a past day: the closes before it, and today's last
    price once `now` has one."""

    def __init__(self, p: Prices):
        self.p, self.day = p, 0
        self.now: Dict[str, float] = {}

    def fetch_recent_bars(self, symbol: str, limit: int = 252, timeframe: str = "1Day"):
        cut = slice(max(0, self.day - limit), self.day)
        bars = pd.DataFrame(
            {
                "timestamp": self.p.days[cut],
                "close": self.p.close[symbol][cut],
                "volume": self.p.volume[symbol][cut],
            }
        )
        if symbol in self.now:
            bars.loc[len(bars)] = [self.p.days[self.day], self.now[symbol], 0.0]
        return bars.dropna().tail(limit).reset_index(drop=True)


LIMITS = GuardrailConfig(  # as monday_session.py sets them
    profit_lock_arm_dollars=50.0,
    profit_lock_giveback_pct=0.35,
    profit_lock_min_lock_dollars=25.0,
)


@dataclass
class Spread:
    day: int
    side: int  # 1: long leg 1, short leg 2
    shares: Tuple[int, int]
    price: Tuple[float, float]

    def profit(self, a: float, b: float) -> float:
        (n1, n2), (p1, p2) = self.shares, self.price
        return self.side * (n1 * (a - p1) - n2 * (b - p2))

    def value(self, a: float, b: float) -> float:
        return self.shares[0] * a + self.shares[1] * b


def pick_pairs(client: History) -> List[Tuple[str, str]]:
    """The weekly scan, on the closes the client has."""
    fits = client.p.fits
    if client.day not in fits:
        with contextlib.redirect_stdout(io.StringIO()):
            rows = scan_universe.scan(client, 252, 0.20)
        chosen, _ = scan_universe.select(scan_universe.rank(rows, 0.20, len(rows)), 10)
        fits[client.day] = [(r["symbol1"], r["symbol2"]) for r in chosen]
    return fits[client.day]


def fit_pair(bot: AlpacaPairsPaperBot, p: Prices, d: int):
    """The bot's cointegration test on the 252 closes before day d; None if the pair fails it."""
    pair = (bot.symbol1, bot.symbol2)
    if (pair, d) not in p.fits:
        frame = pd.DataFrame({s: p.close[s][d - 252 : d] for s in pair}).dropna()
        found = bot.strategy.find_cointegrated_pairs(frame, pvalue_threshold=0.20)
        p.fits[pair, d] = found[0] if found else None
    return p.fits[pair, d]


def pairs(p: Prices, as_meant: bool = False, first: int = 252) -> pd.DataFrame:
    five: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for s in {"SPY", "QQQ", "VXX"} | {s for pair in scan_universe.UNIVERSE for s in pair}:
        if s in p.close:
            five[s] = p.five(s)
    client = History(p)
    bots: Dict[Tuple[str, str], AlpacaPairsPaperBot] = {}
    book: Dict[Tuple[str, str], Spread] = {}
    chosen: List[Tuple[str, str]] = []
    out = []

    def leave(pair, d: int, k: int, why: str) -> None:
        s = book.pop(pair)
        a, b = (float(five[x][1][d, k]) for x in pair)
        start, gross = s.value(*s.price), s.profit(a, b)
        cost = (start + s.value(a, b)) * COST["pairs"] / 1e4
        row = dict(day=p.days[s.day], name="/".join(pair), side=s.side, why=why, usd=gross - cost)
        out.append({**row, "gross": gross / start * 1e4, "net": (gross - cost) / start * 1e4})

    for d in range(first, len(p.days)):
        client.day, client.now = d, {}
        if p.new_week[d] or not chosen:
            chosen = pick_pairs(client) or chosen
        gate = {}
        for pair in chosen:
            if pair not in bots:
                bots[pair] = AlpacaPairsPaperBot(client, pair, guardrail_config=LIMITS)
            gate[pair] = fit_pair(bots[pair], p, d)
        # The session shares one guard between all pairs; it is a new one every morning.
        shared = TradingGuardrails(LIMITS)
        guards = {pair: TradingGuardrails(LIMITS) if as_meant else shared for pair in chosen}
        index = {s: five[s][0][d] / p.close[s][d - 1] - 1 for s in ("SPY", "QQQ")}
        market = np.fmax(np.abs(index["SPY"]), np.abs(index["QQQ"])).tolist()
        week = (five["SPY"][0][d] / p.close["SPY"][d - 5] - 1).tolist()
        seen = {s: five[s][0][d].tolist() for pair in chosen for s in pair}
        late, friday = mark("15:45") - p.shift[d], mark("15:55") - p.shift[d]
        regime = RegimeDetector(client)
        stress = None
        blocked = False
        for k in range(1, MARKS - p.shift[d]):
            if k in (1, late) or (k > late and not blocked):
                client.now = {s: float(five[s][0][d, k]) for s in ("SPY", "VXX") if s in five}
                client.now = {s: x for s, x in client.now.items() if np.isfinite(x)}
                state = regime.current(force=True)
                stress = state.stress if stress is None else stress
                if k >= late and (state.regime == "high" or state.stress - stress >= 0.25):
                    blocked = True
            if k >= friday and p.before_break[d]:
                blocked = True
            if blocked:  # the bot closes every pair and opens no more today
                for pair in list(book):
                    leave(pair, d, k, "overnight risk")
                break
            for pair in chosen:
                a, b = seen[pair[0]][k], seen[pair[1]][k]
                if a != a or b != b:
                    continue
                spread, fit, guard = book.get(pair), gate[pair], guards[pair]
                if (
                    spread
                    and (np.datetime64(p.days[d]) - np.datetime64(p.days[spread.day])).astype(int)
                    >= LIMITS.max_holding_days
                ):
                    leave(pair, d, k, "7 days")
                    continue
                if fit is None:
                    if spread:
                        leave(pair, d, k, "gate")
                    continue
                z = (a - fit.hedge_ratio * b - fit.spread_mean) / fit.spread_std
                side = spread.side if spread else 0
                state = {1: "long", -1: "short", 0: "flat"}[side]
                trend = guard.check_trend_exit(z, state)
                breaker = market[k] >= LIMITS.market_flatten_move
                if spread:
                    profit = spread.profit(a, b)
                    why = ""
                    if guard.position_stop_hit(profit, spread.value(a, b), breaker):
                        why = "stop"
                    elif guard.check_profit_lock(profit, state):
                        why = "profit lock"
                    elif trend:
                        why = "trend"
                    elif breaker:
                        why = "market"
                    if why:
                        leave(pair, d, k, why)
                        if as_meant:
                            guards[pair] = TradingGuardrails(LIMITS)
                        continue
                want = (1 if z < 0 else -1) if abs(z) >= 2 else 0 if abs(z) < 0.5 else side
                if spread and want != side:
                    leave(pair, d, k, "flip" if want else "back")
                    if as_meant:
                        guards[pair] = TradingGuardrails(LIMITS)
                    side = 0
                if not want or side:
                    continue
                legs = [x / p.close[s][d - 1] - 1 for s, x in zip(pair, (a, b))]
                five_days = [x / p.close[s][d - 5] - 1 for s, x in zip(pair, (a, b))]
                if (
                    fit.hedge_ratio <= 0
                    or market[k] >= LIMITS.market_halt_move
                    or max(map(abs, legs)) >= LIMITS.max_leg_daily_move
                    or want * week[k] < -0.02
                    or want * (five_days[0] - five_days[1]) < -0.05
                ):
                    continue
                bot = bots[pair]
                shares = bot._cap_leg_notional(*bot._sized_quantities(a, b, fit, z), a, b, fit)
                if min(shares) >= 1:
                    price = tuple(float(five[s][1][d, k]) for s in pair)
                    book[pair] = Spread(d, want, shares, price)
    for pair in list(book):
        leave(pair, len(p.days) - 1, mark("15:55"), "end")
    return pd.DataFrame(out, columns=COLUMNS)


# ---------------------------------------------------------------- results
RULES = {"gap": gap, "sectors": sectors, "vxx": vxx, "pairs": pairs}


def weekly(p: Prices, trades: pd.DataFrame, start: str) -> pd.Series:
    """Net dollars by the week a trade was opened in, zero for a week without one."""
    weeks = pd.Series(p.week.to_numpy(), index=p.days)
    all_weeks = weeks[weeks.index >= start].unique()
    return (
        trades.groupby(weeks.reindex(trades["day"]).to_numpy())["usd"]
        .sum()
        .reindex(all_weeks, fill_value=0.0)
    )


def verdict(mean: float, t: float) -> str:
    return "KEEP" if t >= KEEP else "SWITCH OFF" if mean <= 0 else "NOT PROVEN"


def score(p: Prices, trades: pd.DataFrame, start: str) -> dict:
    x = weekly(p, trades, start)
    t = float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))
    return {
        "trades": len(trades),
        "won_pct": (trades["net"] > 0).mean() * 100,
        "gross_bps": trades["gross"].mean(),
        "net_bps": trades["net"].mean(),
        "net_usd": trades["usd"].sum(),
        "t": t,
        "verdict": verdict(x.mean(), t),
    }


def first_day(p: Prices, what: str) -> str:
    """The first day the rule has what it needs."""
    if what == "vxx":
        return p.days[int(np.flatnonzero(np.isfinite(p.close["VXX"]))[0]) + 20]
    return p.days[{"gap": 1, "sectors": 20, "pairs": 252}[what]]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", nargs="*", choices=[*RULES, []], help="default: all four")
    ap.add_argument("--save", type=Path, help="folder for the trades")
    a = ap.parse_args(argv)
    p = Prices()
    rows, years, why = {}, {}, {}
    for what in a.what or RULES:
        for name, as_meant in ((f"{what}, as it runs", False), (f"{what}, as meant", True)):
            t = RULES[what](p, as_meant)
            rows[name] = score(p, t, first_day(p, what))
            years[name] = t.groupby(t["day"].str[:4])["usd"].sum()
            why[name] = t.groupby(["side", "why"])["net"].agg(["size", "mean"])
            print(f"{name}: {rows[name]['trades']} trades from {first_day(p, what)}", flush=True)
            if a.save:
                a.save.mkdir(parents=True, exist_ok=True)
                t.to_csv(a.save / f"{what}_{'meant' if as_meant else 'runs'}.csv", index=False)
    print(f"\n{pd.DataFrame(rows).T.to_string(float_format='{:.2f}'.format)}")
    print(f"\nNet dollars by year\n{pd.DataFrame(years).T.round(0).to_string(na_rep='')}")
    for name, table in why.items():
        print(f"\n{name}: trades and net basis points, by side and way out")
        print(table.round(1).unstack(0).to_string(na_rep=""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
