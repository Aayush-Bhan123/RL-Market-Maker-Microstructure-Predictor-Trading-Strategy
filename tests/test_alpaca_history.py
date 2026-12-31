"""Tests for the price download, with a made-up Alpaca."""

import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.research import alpaca_history as H
from src.live.alpaca_client import AlpacaHTTPError


def bar(t, c):
    return {"t": t, "o": c, "h": c, "l": c, "c": c, "v": 10, "n": 1, "vw": c}


class Alpaca:
    config = SimpleNamespace(data_base_url="https://data")

    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def _request(self, method, url, params):
        self.calls.append((method, url, dict(params)))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def slept(tmp_path, monkeypatch):
    """No waiting, and one request after the other. What it would have waited is in the list."""
    waits = []
    monkeypatch.setattr(H, "OUT", tmp_path)
    monkeypatch.setattr(H, "WORKERS", 1)
    monkeypatch.setattr(H.time, "sleep", waits.append)
    return waits


def save(a, symbol, timeframe):
    return H.save(a, H.Queue(), symbol, timeframe, "end")


def test_five_minute_bars_are_paged_and_cut_to_the_session(tmp_path):
    pages = [
        {  # 13:25 UTC in summer is before the open; 14:30 UTC in winter is the open
            "bars": [bar("2016-01-04T14:30:00Z", 1), bar("2016-07-05T13:25:00Z", 2)],
            "next_page_token": "more",
        },
        {"bars": [bar("2016-07-05T19:55:00Z", 3), bar("2016-07-05T20:00:00Z", 4)]},
    ]
    a = Alpaca(pages)
    assert save(a, "SPY", "5Min") == "2 bars, 2016-01-04 to 2016-07-05"
    d = pd.read_csv(tmp_path / "5Min" / "SPY.csv.gz")
    assert d["time"].tolist() == ["2016-01-04 09:30", "2016-07-05 15:55"]
    assert d["close"].tolist() == [1, 3]
    assert list(d) == ["time", "open", "high", "low", "close", "volume"]
    assert a.calls[0][1] == "https://data/v2/stocks/SPY/bars"
    assert "page_token" not in a.calls[0][2] and a.calls[1][2]["page_token"] == "more"
    assert a.calls[0][2]["feed"] == "sip" and a.calls[0][2]["adjustment"] == "all"


def test_a_file_that_is_there_is_not_fetched_again():
    a = Alpaca([{"bars": [bar("2016-01-04T05:00:00Z", 1)]}])
    assert save(a, "SPY", "1Day") == "1 bars, 2016-01-04 to 2016-01-04"
    assert save(a, "SPY", "1Day") == "already there" and len(a.calls) == 1


def test_it_waits_when_there_were_too_many_requests(slept):
    good = {"bars": [bar("2016-01-04T05:00:00Z", 1)]}
    a = Alpaca([AlpacaHTTPError("too many requests", 429), good])
    assert save(a, "SPY", "1Day").startswith("1 bars") and 30 in slept
    a = Alpaca([AlpacaHTTPError("too many requests", 429)] * 6)
    assert save(a, "QQQ", "1Day") == "FAILED: too many requests" and not a.answers


def test_requests_are_spaced_out(slept, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(H.time, "monotonic", lambda: clock[0])
    queue = H.Queue()
    for _ in range(3):
        queue.wait()
    clock[0] = 200.0
    queue.wait()
    assert slept == pytest.approx([0, H.PAUSE, 2 * H.PAUSE, 0])
    assert 60 / H.PAUSE < 200


def test_one_bad_symbol_does_not_stop_the_rest(monkeypatch, capsys):
    good = {"bars": [bar("2016-01-04T05:00:00Z", 1)]}
    a = Alpaca([AlpacaHTTPError("invalid symbol", 400), {"bars": None}, good])
    monkeypatch.setattr(H, "paper_client", lambda what: a)
    monkeypatch.setattr(H, "load_env", lambda: None)
    monkeypatch.setattr(H, "MIN_FREE_GB", 0)
    monkeypatch.setattr(sys, "argv", ["x", "--symbols", "bad,old,spy", "--timeframes", "1Day"])
    assert H.main() == 1  # worth running again
    assert "Without prices: BAD 1Day, OLD 1Day" in capsys.readouterr().out
    assert (H.OUT / "1Day" / "SPY.csv.gz").exists()


def test_a_full_disk_stops_it(monkeypatch, capsys):
    a = Alpaca([])
    monkeypatch.setattr(H, "paper_client", lambda what: a)
    monkeypatch.setattr(H, "load_env", lambda: None)
    monkeypatch.setattr(H, "MIN_FREE_GB", 1e9)
    monkeypatch.setattr(sys, "argv", ["x", "--symbols", "SPY"])
    assert H.main() == 1 and not a.calls


def test_the_list_covers_every_strategy():
    names = H.bot_symbols()
    assert {"SPY", "QQQ", "VXX", "XLK", "TLT", "SNAP", "NVDA"} <= set(names)
    assert len(names) == len(set(names)) > 100


def test_the_one_exchange_the_bot_sees_goes_to_its_own_folder(tmp_path):
    a = Alpaca(
        [{"bars": [bar("2020-07-27T13:31:00Z", 1)]}, {"bars": [bar("2020-07-27T13:30:00Z", 2)]}]
    )
    queue = H.Queue()
    for feed in ("iex", "sip"):
        H.save(a, queue, "QQQ", "1Min", "end", feed)
    assert [call[2]["feed"] for call in a.calls] == ["iex", "sip"]
    assert pd.read_csv(tmp_path / "1Min_iex" / "QQQ.csv.gz")["close"].tolist() == [1]
    assert pd.read_csv(tmp_path / "1Min" / "QQQ.csv.gz")["close"].tolist() == [2]
