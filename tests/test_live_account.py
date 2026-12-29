"""What every bot script shares: the .env file, the paper-only client, the pair list, the prices."""

import importlib
import json
import runpy

import pandas as pd
import pytest

from src.live import alpaca_client as ac
from src.live import pair_list


@pytest.fixture
def account(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_API_SECRET", "s")
    monkeypatch.setenv("ALPACA_BASE_URL", "https://paper-api.example")
    return monkeypatch


def test_load_env_reads_the_file_but_never_overrides_the_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        '# a comment\nBOT_A="quoted"\nBOT_B = plain\nBOT_C=a=b\n\nnot a setting\nBOT_D=file\n'
    )
    monkeypatch.setattr(ac, "ENV_FILE", env)
    for name in ("BOT_A", "BOT_B", "BOT_C"):
        monkeypatch.setenv(name, "")  # so that monkeypatch restores it afterwards
        monkeypatch.delenv(name)
    monkeypatch.setenv("BOT_D", "already set")

    ac.load_env()

    assert [ac.os.environ[f"BOT_{x}"] for x in "ABCD"] == ["quoted", "plain", "a=b", "already set"]


def test_a_real_money_account_is_refused(account):
    assert ac.paper_client("the test").config.base_url == "https://paper-api.example"
    account.setenv("ALPACA_BASE_URL", "https://api.example")
    with pytest.raises(SystemExit, match="REFUSING to run the test"):
        ac.paper_client("the test")


def test_a_missing_key_is_named(account):
    account.delenv("ALPACA_API_SECRET")
    with pytest.raises(RuntimeError, match="Set ALPACA_API_SECRET in"):
        ac.config_from_env()


def test_todays_pnl_says_in_one_line_that_alpaca_cannot_be_reached(account):
    def refuse(*_, **__):
        raise OSError("no network")

    account.setattr(ac, "load_env", lambda: None)
    account.setattr(ac.AlpacaRestClient, "_request", refuse)
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("scripts.live.today_pnl", run_name="__main__")
    assert stop.value.code == "Could not read the account from Alpaca: no network"


def test_the_pair_list_falls_back_step_by_step(tmp_path, monkeypatch, capsys):
    selected = tmp_path / "selected_pairs.json"
    monkeypatch.setattr(pair_list, "SELECTED_PAIRS", selected)
    assert pair_list.choose_pairs() == pair_list.DEFAULT_PAIRS  # no file
    selected.write_text("{not json")
    assert pair_list.choose_pairs() == pair_list.DEFAULT_PAIRS  # unreadable
    selected.write_text(json.dumps({"pairs": [{"symbol1": "tlt", "symbol2": "IEF"}]}))
    assert pair_list.choose_pairs() == [("TLT", "IEF")]
    assert pair_list.choose_pairs("jpm/bac, gs/ms,junk") == [("JPM", "BAC"), ("GS", "MS")]
    assert "Pair source: --pairs (2 pairs)" in capsys.readouterr().out


class Quotes:
    def __init__(self, quote=None, bars=None):
        self.quote, self.bars = quote, bars

    def fetch_latest_quote(self, symbol):
        return self.quote

    def fetch_recent_bars(self, symbol, limit, timeframe):
        return self.bars[symbol]


@pytest.mark.parametrize(
    "quote, price",
    [({"bid": 99.0, "ask": 101.0}, 100.0), ({"bid": 0.0, "ask": 101.0}, None), (None, None)],
)
def test_a_one_sided_quote_has_no_mid(quote, price):
    assert ac.mid_price(Quotes(quote), "XLE") == price  # half the ask doubled a sector position


def test_pair_closes_keeps_only_the_times_both_symbols_have():
    def bars(*rows):
        return pd.DataFrame(rows, columns=["timestamp", "close"])

    client = Quotes(
        bars={"A": bars((3, 30.0), (1, 10.0), (2, 20.0)), "B": bars((2, 2.0), (3, 3.0))}
    )
    closes = ac.pair_closes(client, "A", "B", 10, "15Min")
    assert closes.to_dict() == {"A": {2: 20.0, 3: 30.0}, "B": {2: 2.0, 3: 3.0}}


@pytest.mark.parametrize(
    "name",
    ["gap_fade", "sector_rotation", "vol_meanrev", "intraday_scalp", "order_flow", "factor_model"],
)
def test_a_script_started_by_hand_finds_its_keys_in_the_env_file(name, tmp_path, monkeypatch):
    if name == "order_flow":
        pytest.importorskip("websockets")
    script = importlib.import_module(f"scripts.live.{name}")
    keys = {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "s", "ALPACA_BASE_URL": "https://paper.x"}
    for key in keys:
        monkeypatch.setenv(key, "")  # so that monkeypatch restores it afterwards
        monkeypatch.delenv(key)
    env = tmp_path / ".env"
    env.write_text("".join(f"{key}={value}\n" for key, value in keys.items()))
    monkeypatch.setattr(ac, "ENV_FILE", env)
    found = []

    def stop_there(config):
        found.append(config.base_url)
        raise SystemExit

    monkeypatch.setattr(ac, "AlpacaRestClient", stop_there)
    monkeypatch.setattr("sys.argv", [name, "--trade"] if name == "factor_model" else [name])
    for check in ("is_monday_et", "in_regular_hours"):
        monkeypatch.setattr(script, check, lambda: True, raising=False)
    with pytest.raises(SystemExit):
        script.main()
    assert found == ["https://paper.x"]
