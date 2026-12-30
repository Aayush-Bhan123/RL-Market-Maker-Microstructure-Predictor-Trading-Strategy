"""Tests for the ten-year replay of the bot's strategies, on made-up prices."""

import numpy as np
import pandas as pd
import pytest

from scripts.research import bot_ten_years as B

K = B.mark


def prices(folder, **symbols):
    """Writes the downloader's files. A symbol is a (days, 79) table: its price at 9:30, 9:35, ... 16:00."""
    n = len(next(iter(symbols.values())))
    days = pd.bdate_range("2016-01-04", periods=n).strftime("%Y-%m-%d")
    clock = [f"{(570 + 5 * k) // 60:02d}:{(570 + 5 * k) % 60:02d}" for k in range(78)]
    for name in ("1Day", "5Min"):
        (folder / name).mkdir(exist_ok=True)
    symbols.setdefault("SPY", np.full((n, 79), 100.0))
    for s, x in symbols.items():
        d = pd.DataFrame({"time": days, "close": x[:, 78], "volume": 1e6}).dropna()
        d.to_csv(folder / "1Day" / f"{s}.csv.gz", index=False)
        times = [f"{day} {t}" for day in days for t in clock]
        d = pd.DataFrame({"time": times, "open": x[:, :78].ravel(), "close": x[:, 1:].ravel()})
        d.dropna().to_csv(folder / "5Min" / f"{s}.csv.gz", index=False)
    return B.Prices(folder)


def flat(days=30, price=100.0):
    return np.full((days, 79), price)


def test_prices_around_a_mark(tmp_path):
    x = flat(3)
    x[1] = np.arange(79)
    p = prices(tmp_path, AAPL=x)
    before, after = p.five("AAPL")
    assert np.isnan(before[1, 0]) and before[1, 1] == after[1, 1] == 1 and after[1, 77] == 77
    # no trade from 9:35 to 9:45: the last price stands
    f = tmp_path / "5Min" / "AAPL.csv.gz"
    d = pd.read_csv(f)
    d[~d["time"].isin(["2016-01-05 09:35", "2016-01-05 09:40"])].to_csv(f, index=False)
    before, after = B.Prices(tmp_path).five("AAPL")
    assert before[1, 1:4].tolist() == [1, 1, 1] and after[1, 1:4].tolist() == [1, 1, 3]


def test_sealed_days_and_the_hours_after_an_early_close_are_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "END", "2016-01-07")
    monkeypatch.setattr(B, "HALF_DAYS", ["2016-01-05"])
    p = prices(tmp_path, AAPL=flat(10))
    assert p.days[-1] == "2016-01-07" and len(p.close["AAPL"]) == 4
    before, _ = p.five("AAPL")
    assert np.isfinite(before[1, K("12:55")]) and p.shift.tolist() == [0, 36, 0, 0]
    assert K("15:50") - p.shift[1] == K("12:50")
    assert p.before_break.tolist() == [False, False, False, True]


def test_gap_fade(tmp_path):
    up, down, big, runs = flat(10), flat(10), flat(10), flat(10)
    up[3] = 106.0
    up[3, K("10:20") :] = 102.9  # half the gap has closed at the 10:20 look
    down[3] = 94.0
    down[3, K("11:00") :] = 91.0  # 3.2% lower: out at the next look, 11:05
    down[4:] = 91.0
    big[3:] = 131.0
    runs[3] = 106.0  # nothing happens until 15:50
    runs[4:] = 108.0
    p = prices(tmp_path, AAPL=up, MSFT=down, AMZN=big, TSLA=runs)
    t = B.gap(p).set_index("name")
    assert sorted(t.index) == ["AAPL", "MSFT", "TSLA"]  # a gap of 31% is a split, not a gap
    assert t["why"].to_dict() == {"AAPL": "target", "MSFT": "stop", "TSLA": "15:50"}
    assert t.loc["AAPL", "gross"] == pytest.approx((106 - 102.9) / 106 * 1e4, abs=0.01)
    assert t.loc["MSFT", "gross"] == pytest.approx((91 - 94) / 94 * 1e4, abs=0.01)
    assert t.loc["TSLA", "net"] == -10 and t.loc["TSLA", "usd"] == pytest.approx(-0.2)
    t = B.gap(p, as_meant=True).set_index("name")
    assert t.loc["TSLA", "why"] == "3 days"
    assert t.loc["TSLA", "gross"] == pytest.approx((106 - 108) / 106 * 1e4, abs=0.01)


def test_gap_fade_takes_the_five_largest(tmp_path):
    names = ["AAPL", "MSFT", "AMZN", "TSLA", "NFLX", "DIS"]
    x = {s: flat(5) for s in names}
    for i, s in enumerate(names):
        x[s][3:] = 106.0 + i
    assert set(B.gap(prices(tmp_path, **x))["name"]) == set(names[1:])


def test_sector_rotation(tmp_path):
    x = {s: flat(32) for s in ("XLF", "XLK", "XLE", "XLV", "XLI")}
    monday = 25  # 2016-02-08; day 20 is a Monday as well, with nothing to choose by
    for s, now in zip(x, (110, 108, 100, 95, 90)):
        x[s][21:] = now
    x["XLF"][monday, K("15:50") :] = 121.0
    p = prices(tmp_path, **x)
    t = B.sectors(p)
    t = t[t["day"] == p.days[monday]].set_index("name")
    assert t["side"].to_dict() == {"XLF": 1, "XLK": 1, "XLV": -1, "XLI": -1}
    assert t.loc["XLF", "gross"] == pytest.approx(1000) and t.loc["XLF", "net"] == pytest.approx(
        996
    )
    t = B.sectors(p, as_meant=True)
    t = t[t["day"] == p.days[monday]].set_index("name")
    held = t.loc["XLF"]  # bought a week earlier or now, still held on the 15th
    assert held["gross"] == pytest.approx(0) and len(p.days) > monday + 5


def test_vxx(tmp_path):
    x = flat(40, 20.0)
    x[25] = 27.0  # 35% above its average
    x[25, K("15:50") :] = 24.3
    x[26:] = 24.0
    x[30:] = 20.0
    p = prices(tmp_path, VXX=x)
    t = B.vxx(p)
    assert len(t) == 1 and t["gross"][0] == pytest.approx(1000)
    t = B.vxx(p, as_meant=True)
    assert t["why"].tolist() == ["average"] and t["gross"][0] == pytest.approx(7 / 27 * 1e4)


@pytest.fixture
def one_pair(tmp_path, monkeypatch):
    """KO and PEP move together around twice the price; on one Tuesday KO jumps, then comes back."""
    monkeypatch.setattr(B.scan_universe, "UNIVERSE", [("KO", "PEP")])
    rng = np.random.default_rng(3)
    n, day = 262, 256
    pep = 100 + np.cumsum(rng.normal(0, 0.5, n))
    wobble = np.zeros(n)
    for i in range(1, n):
        wobble[i] = 0.8 * wobble[i - 1] + rng.normal(0, 0.3)
    wobble[day - 1 :] = 0
    pep[day - 1 :] = pep[day - 1]
    ko = np.repeat((0.5 * pep + wobble)[:, None], 79, axis=1)
    ko[day, K("10:00") : K("11:00")] += 1.5
    calm = flat(n) + np.where(np.arange(n) % 2, 0.05, 0)[:, None]
    p = prices(tmp_path, KO=ko, PEP=np.repeat(pep[:, None], 79, axis=1), QQQ=calm, SPY=calm)
    return p, day


def test_a_pair_opens_when_it_is_far_apart_and_closes_when_it_is_back(one_pair):
    p, day = one_pair
    assert pd.Timestamp(p.days[day]).weekday() < 3
    t = B.pairs(p)
    t = t[t["day"] == p.days[day]]
    assert len(t) == 1 and t["side"].iloc[0] == -1 and t["why"].iloc[0] == "back"
    # Beyond 2.5 standard deviations the bot doubles its 4 KO ($250 at about $52): 8 x $1.50, less costs
    assert t["usd"].iloc[0] == pytest.approx(8 * 1.5 - 0.33, abs=0.02)


def test_the_replay_uses_the_bots_settings():
    text = (B.REPO / "scripts" / "daily_autorun.sh").read_text()
    for setting in (
        "GAP_NOTIONAL:-200", "GAP_THRESHOLD:-0.05", "GAP_STOP_LOSS_PCT:-0.03", "GAP_MAX_CONCURRENT:-5",
        "GAP_TAKE_PROFIT_FILL:-0.50", "GAP_MAX_HOLD_DAYS:-3", "GAP_POLL_SECONDS:-900",
        "SLEEVE_LATE_ENTRY_CUTOFF:-15:00", "WEEKNIGHT_SLEEVE_FLATTEN_AFTER:-15:50",
        "ROTATION_NOTIONAL:-300", "ROTATION_TOP:-2", "ROTATION_BOTTOM:-2", "ROTATION_LOOKBACK:-20",
        "VOL_NOTIONAL:-300", "VOL_SPIKE_PCT:-0.30", "VOL_STOP_LOSS_PCT:-0.10",
        "ZSCORE_OVERRIDE:-2.0", "MAX_HOLDING_DAYS:-7", "PROFIT_LOCK_ARM:-50",
        "PROFIT_LOCK_GIVEBACK:-0.35", "PROFIT_LOCK_MIN_LOCK:-25", "MOMENTUM_LOOKBACK_DAYS:-5",
        "MOMENTUM_SPY_THRESHOLD:-0.02", "OVERNIGHT_CHECK_AFTER:-15:45", "WEEKEND_FLATTEN_AFTER:-15:55",
    ):  # fmt: skip
        assert setting in text, setting


def test_scores_and_marks(tmp_path):
    p = prices(tmp_path, AAPL=flat(30))
    trades = pd.DataFrame(
        {"day": [p.days[2], p.days[3], p.days[12]], "usd": [1.0, 2.0, -1.0], "gross": 1, "net": 1}
    )
    w = B.weekly(p, trades, p.days[1])
    assert w.tolist() == [3.0, 0.0, -1.0, 0.0, 0.0, 0.0]
    s = B.score(p, trades, p.days[1])
    assert s["t"] == pytest.approx(np.mean(w) / np.std(w, ddof=1) * np.sqrt(6))
    assert [B.verdict(1, 2.5), B.verdict(1, 2.4), B.verdict(-1, -1)] == [
        "KEEP",
        "NOT PROVEN",
        "SWITCH OFF",
    ]
