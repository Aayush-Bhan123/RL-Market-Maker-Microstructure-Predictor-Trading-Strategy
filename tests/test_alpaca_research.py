"""Tests for the Alpaca research loops (src/research/alpaca, src/research/loop). Synthetic data only."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from src.research.alpaca import mm as M
from src.research.alpaca import pairs as P
from src.research.loop import stats as S
from src.research.loop.ledger import Ledger


# ---------------------------------------------------------------- pairs
def _pairs_data(n=520, beta=0.5, seed=0, intercept=30.0, kappa=0.8):
    """A, B cointegrated (A = intercept + beta * B + OU noise); SPY and QQQ quiet random walks."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-06", periods=n)              # a Monday
    b = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = kappa * s[t - 1] + rng.normal(0, 1.0)
    a = intercept + beta * b + s
    spy = 400 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    qqq = 350 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    c = {"A": a, "B": b, "SPY": spy, "QQQ": qqq}
    o = {k: np.r_[v[0], v[:-1]] * (1 + rng.normal(0, 0.001, n)) for k, v in c.items()}
    return _mk(dates, o, c)


def _mk(dates, o, c):
    h = hashlib.sha256(b"".join(np.round(v, 6).tobytes() for v in list(o.values()) + list(c.values())))
    return P.PairsData(np.array([str(x.date()) for x in dates]), dates.weekday.to_numpy(), o, c, h.hexdigest()[:12])


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "CACHE", tmp_path / "cache")


CFG = dict(lookback=120, momentum_filter=False)


def test_pairs_no_lookahead():
    d = _pairs_data()
    cfg = P.PairsConfig(**CFG)
    k = 350                                                      # change everything after day k
    rng = np.random.default_rng(9)
    o2 = {s: np.r_[v[:k + 1], v[k + 1:] * rng.uniform(0.8, 1.2, len(v) - k - 1)] for s, v in d.o.items()}
    c2 = {s: np.r_[v[:k + 1], v[k + 1:] * rng.uniform(0.8, 1.2, len(v) - k - 1)] for s, v in d.c.items()}
    d2 = _mk(pd.DatetimeIndex(d.dates), o2, c2)
    r1 = P.simulate_pair(d, cfg, "A", "B", d.dates[0], d.dates[-1])
    r2 = P.simulate_pair(d2, cfg, "A", "B", d.dates[0], d.dates[-1])
    upto = k - cfg.lookback + 1                                  # pnl index of day k is k - lookback
    assert len(r1["trades"]) > 5
    np.testing.assert_allclose(r1["pnl"][:upto], r2["pnl"][:upto])
    assert not np.allclose(r1["pnl"], r2["pnl"])


@pytest.mark.parametrize("fill", ["next_open", "close"])
def test_pairs_daily_pnl_adds_up_to_trades(fill):
    d = _pairs_data(seed=1)
    r = P.simulate_pair(d, P.PairsConfig(**CFG, fill=fill), "A", "B", d.dates[0], d.dates[-1])
    assert len(r["trades"]) > 5
    assert r["pnl"].sum() == pytest.approx(sum(t["pnl"] for t in r["trades"]), abs=0.05)


def test_pairs_flat_every_weekend():
    d = _pairs_data(seed=2)
    r = P.simulate_pair(d, P.PairsConfig(**CFG), "A", "B", d.dates[0], d.dates[-1])
    done = [t for t in r["trades"] if t["exit"]]
    assert done
    for t in done:
        assert pd.Timestamp(t["entry"]).isocalendar()[1] == pd.Timestamp(t["exit"]).isocalendar()[1]
    r2 = P.simulate_pair(d, P.PairsConfig(**CFG, friday_flatten=False, max_hold_days=30), "A", "B",
                         d.dates[0], d.dates[-1])
    assert any(t["held_days"] and t["held_days"] > 4 for t in r2["trades"])


def test_pairs_live_sign_convention_and_beta_fix():
    d = _pairs_data(seed=3, beta=-1.0, intercept=150.0)
    live = P.simulate_pair(d, P.PairsConfig(**CFG), "A", "B", d.dates[0], d.dates[-1])["trades"]
    fixed = P.simulate_pair(d, P.PairsConfig(**CFG, beta_sign_fix=True), "A", "B", d.dates[0], d.dates[-1])["trades"]
    assert live and fixed
    for t in live:                       # live: long = buy A, sell B, whatever beta's sign
        assert t["beta"] < 0
        assert np.sign(t["q1"]) == (1 if t["side"] == "long" else -1)
        assert np.sign(t["q2"]) == -np.sign(t["q1"])
    for t in fixed:                      # fixed: with beta < 0, both legs on the same side
        assert np.sign(t["q2"]) == np.sign(t["q1"])


def test_pairs_entry_follows_z_and_sizing():
    d = _pairs_data(seed=4)
    r = P.simulate_pair(d, P.PairsConfig(**CFG), "A", "B", d.dates[0], d.dates[-1])
    for t in r["trades"]:
        assert abs(t["z"]) >= 2.0 or t["how"] == "flip"
        assert (t["side"] == "long") == (t["z"] < 0)
    assert P.size_mult(P.PairsConfig(), 2.7) == 2.0
    assert P.size_mult(P.PairsConfig(), -2.2) == 1.5
    assert P.size_mult(P.PairsConfig(), 1.7) == 1.0
    assert P.size_mult(P.PairsConfig(), 0.9) == 0.5
    assert P.size_mult(P.PairsConfig(dynamic_sizing=False), 3.0) == 1.0


def test_pairs_market_breaker_blocks_entries():
    d = _pairs_data(seed=5)
    base = P.simulate_pair(d, P.PairsConfig(**CFG), "A", "B", d.dates[0], d.dates[-1])
    calm = P.simulate_pair(d, P.PairsConfig(**{**CFG, "market_halt": 0.0}), "A", "B", d.dates[0], d.dates[-1])
    assert base["trades"] and not calm["trades"]           # a 0% halt threshold blocks every entry


# ---------------------------------------------------------------- market making
def _mm_data(S_=2, D=24, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 4e-4, (S_, D, M.T)), axis=2))
    o = np.concatenate([c[:, :, :1], c[:, :, :-1]], axis=2)
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.01, c.shape))
    l = np.minimum(o, c) - np.abs(rng.normal(0, 0.01, c.shape))
    v = rng.integers(100, 1000, c.shape).astype(float)
    days = np.array([str(x.date()) for x in pd.bdate_range("2026-01-05", periods=D)])
    return M.MMData([f"S{i}" for i in range(S_)], days, o, h, l, c, v, "synthetic")


def test_mm_trade_through_is_stricter_than_touch():
    d = _mm_data()
    p = {"min_bps": 1.0}
    thr = M.simulate(d, M.symmetric_policy, p, fill="through")
    tch = M.simulate(d, M.symmetric_policy, p, fill="touch")
    assert thr["fills"].sum() < tch["fills"].sum()
    flat = M.simulate(d, M.flat_policy, {})
    assert flat["fills"].sum() == 0 and np.allclose(flat["pnl"], 0)


def test_mm_walk_forward_no_lookahead():
    d = _mm_data(D=24)
    cfg = M.MMConfig(policy="skew", fit=True, train_days=5, test_days=5)
    k = 14                                                      # perturb days after k
    d2 = _mm_data(D=24)
    rng = np.random.default_rng(3)
    for arr in (d2.o, d2.h, d2.l, d2.c):
        arr[:, k + 1:, :] *= rng.uniform(0.98, 1.02, arr[:, k + 1:, :].shape)
    r1 = M.walk_forward(d, cfg, d.days[0], d.days[-1])
    r2 = M.walk_forward(d2, cfg, d.days[0], d.days[-1])
    upto = k + 1 - cfg.train_days
    np.testing.assert_allclose(r1["pnl"][:upto], r2["pnl"][:upto])


# ---------------------------------------------------------------- shared loop pieces
def test_ledger_ids_trials_and_retrospectives(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", title="t")
    rc = led.add_root_cause("h", "e")
    a1 = led.open_attempt({}, rc, None, {}, "r", {"sharpe": 0.0, "text": "x"}, "data", "human")
    l1 = led.add_retrospective(rc, {"x": 1}, "r", {"net_usd": -1.0}, "logs", "2026-06-01", "2026-06-30")
    p1 = led.add_retrospective(rc, {"y": 1}, "r", {"sharpe": -1.0}, "pdf", "2026-04-01", "2026-04-30", kind="past")
    a2 = led.open_attempt({}, rc, a1, {}, "r", {"sharpe": 0.0, "text": "x"}, "data", "human")
    assert (a1, a2, l1, p1) == ("A0001", "A0002", "L0001", "P0001")
    assert len(led.trials("evolve")) == 2                        # retrospectives are not trials
    led.add_note("smoke", extra_trials=3)
    assert len(led.trials("evolve")) == 5
    with pytest.raises(ValueError):
        led.add_retrospective("RC99", {}, "", {}, "", "", "")


def test_stats_deflation_and_bootstrap():
    rng = np.random.default_rng(0)
    x = rng.normal(0.001, 0.01, 500)
    assert S.deflated_sharpe(x, 1) >= S.deflated_sharpe(x, 50)
    lo, hi = S.stationary_bootstrap_ci(x)
    assert lo < S.sharpe(x) < hi
    assert S.max_drawdown(np.array([1.0, -2.0, -1.0, 3.0])) == pytest.approx(-3.0)


def test_pairs_formation_freezes_the_fit_and_default_is_daily():
    d = _pairs_data(seed=6)
    daily = P.simulate_pair(d, P.PairsConfig(**CFG), "A", "B", d.dates[0], d.dates[-1])
    again = P.simulate_pair(d, P.PairsConfig(**CFG, formation=0), "A", "B", d.dates[0], d.dates[-1])
    np.testing.assert_allclose(daily["pnl"], again["pnl"])
    frozen = P.simulate_pair(d, P.PairsConfig(**CFG, formation=60), "A", "B", d.dates[0], d.dates[-1])
    assert not np.allclose(daily["pnl"], frozen["pnl"])
    assert frozen["pnl"].sum() == pytest.approx(sum(t["pnl"] for t in frozen["trades"]), abs=0.05)


def test_mm_symmetric_options_default_off_and_pull_quotes():
    d = _mm_data(seed=7)
    base = M.simulate(d, M.symmetric_policy, {})
    same = M.simulate(d, M.symmetric_policy, {"max_vol": None, "ofi_pull": None})
    np.testing.assert_allclose(base["pnl"], same["pnl"])
    off = M.simulate(d, M.symmetric_policy, {"max_vol": -1.0})       # never calm: no quotes, no fills
    assert off["fills"].sum() == 0
    pulled = M.simulate(d, M.symmetric_policy, {"ofi_pull": 0.0})
    assert pulled["fills"].sum() < base["fills"].sum()
