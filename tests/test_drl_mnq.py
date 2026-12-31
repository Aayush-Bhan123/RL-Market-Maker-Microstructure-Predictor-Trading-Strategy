"""Tests for the MNQ direct-RL research loop: no lookahead, honest P&L, honest ledger."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.research.drl_mnq import data as D  # noqa: E402
from src.research.drl_mnq import evaluate as E  # noqa: E402
from src.research.drl_mnq import train as TR  # noqa: E402
from src.research.drl_mnq.ledger import Ledger  # noqa: E402
from src.research.drl_mnq.model import DirectPolicy, day_rewards, shift_right  # noqa: E402


def synthetic_prices(n_days=40, seed=0):
    rng = np.random.default_rng(seed)
    open_px = 15000 + rng.normal(0, 50, n_days)
    steps = rng.normal(0, 4, (n_days, D.T))
    price = open_px[:, None] + np.cumsum(steps, axis=1)
    return price, open_px


def synthetic_daydata(n_days=60, seed=0):
    price, open_px = synthetic_prices(n_days, seed)
    ret, sig, X, names, ok = D.build_features(price, open_px)
    days = np.array([f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(n_days)])
    return D.DayData(
        days=days,
        price=price,
        open_px=open_px,
        ret_bps=ret,
        sigma=sig,
        X=X,
        feature_names=names,
        source=np.array(["stored"] * n_days),
    )


# ---------------------------------------------------------------- features
def test_features_do_not_look_ahead_within_the_day():
    price, open_px = synthetic_prices()
    _, _, X, _, _ = D.build_features(price, open_px)
    d, t = 30, 100
    bumped = price.copy()
    bumped[d, t + 1 :] += 500.0  # change only the future of day d
    _, _, X2, _, _ = D.build_features(bumped, open_px)
    np.testing.assert_array_equal(X[d, : t + 1], X2[d, : t + 1])
    np.testing.assert_array_equal(X[:d], X2[:d])  # and nothing on earlier days


def test_features_of_a_day_ignore_later_days():
    price, open_px = synthetic_prices()
    _, sig, X, _, _ = D.build_features(price, open_px)
    bumped = price.copy()
    bumped[31:] *= 1.05
    _, sig2, X2, _, _ = D.build_features(bumped, open_px)
    np.testing.assert_array_equal(X[:31], X2[:31])
    np.testing.assert_array_equal(sig[:31], sig2[:31])


def test_trailing_volatility_uses_only_earlier_days():
    price, open_px = synthetic_prices()
    ret, sig, _, _, ok = D.build_features(price, open_px)
    d = 25
    assert ok[d] and not ok[D.VOL_LOOKBACK - 1]
    expected = np.sqrt(ret[d - D.VOL_LOOKBACK : d].var(axis=1).mean())
    assert sig[d] == pytest.approx(expected)


# ---------------------------------------------------------------- policy
@pytest.mark.parametrize("arch,cell", [("linear", "ms"), ("mlp", "aimspeed"), ("fuzzy", "ms")])
def test_truncated_bptt_path_equals_exact_rollout(arch, cell):
    torch.manual_seed(0)
    m = DirectPolicy(8, arch=arch, cell=cell, hidden=[8])
    with torch.no_grad():
        m.u.fill_(0.7)
    X = torch.randn(3, 50, 8)
    exact = m.act(X)
    for tau in (1, 2, 4):
        np.testing.assert_allclose(m.positions(X, tau).detach().numpy(), exact.numpy(), atol=1e-6)
    assert torch.all(exact[:, -1] == 0)


def test_gradient_reaches_through_tau_steps():
    torch.manual_seed(0)
    m = DirectPolicy(4)
    with torch.no_grad():
        m.u.fill_(0.5)  # delta_t must depend on delta_{t-1}
    X = torch.randn(2, 20, 4, requires_grad=True)
    m.positions(X, tau=2)[:, 10].sum().backward()
    g = X.grad.abs().sum(dim=(0, 2))
    assert g[10] > 0 and g[9] > 0 and g[8] == 0 and g[11] == 0


def test_day_rewards_by_hand():
    delta = torch.tensor([[1.0, 1.0, -1.0, 0.0]])
    ret = torch.tensor([[5.0, 2.0, 3.0, -4.0]])
    cost = torch.tensor([0.5])
    # earn delta_{t-1} r_t: 0*5 + 1*2 + 1*3 + (-1)*(-4) = 9; trade 1 + 0 + 2 + 1 = 4 units
    assert day_rewards(delta, ret, cost).item() == pytest.approx(9 - 0.5 * 4)
    assert torch.equal(shift_right(delta, 1), torch.tensor([[0.0, 1.0, 1.0, -1.0]]))


# ---------------------------------------------------------------- evaluator
def test_day_pnl_dollars_and_costs():
    price = np.array([[100.0, 101.0, 103.0, 102.0, 102.0]])
    pos = np.array([[0.0, 1.0, 1.0, -1.0, 0.0]])
    out = E.day_pnl(pos, price, slip_ticks=1.0)
    # long 101->103 = +2, long 103->102 = -1, short 102->102 = 0: +1 point = $2
    assert out["gross"].item() == pytest.approx(2.0)
    # contracts: 1 (buy) + 2 (flip) + 1 (close) = 4, each $0.62 + 1 tick ($0.50)
    assert out["cost"].item() == pytest.approx(4 * 1.12)


def test_day_pnl_refuses_overnight_position():
    with pytest.raises(AssertionError):
        E.day_pnl(np.array([[0.0, 1.0]]), np.array([[1.0, 2.0]]))


def test_discrete_rounds_to_three_states_and_flattens():
    d = np.array([[0.2, 0.6, -0.9, 0.49, 0.8]])
    np.testing.assert_array_equal(E.discrete(d), [[0.0, 1.0, -1.0, 0.0, 0.0]])


def test_shuffle_test_separates_foresight_from_noise():
    price, _ = synthetic_prices(80)
    moves = np.diff(price, axis=1)
    oracle = np.zeros_like(price)
    oracle[:, :-1] = np.sign(moves)
    rng = np.random.default_rng(1)
    noise = np.zeros_like(price)
    noise[:, :-1] = rng.choice([-1.0, 0.0, 1.0], size=moves.shape)
    assert E.shuffle_pvalue(oracle, price, 500) < 0.01
    assert E.shuffle_pvalue(noise, price, 500) > 0.01


def test_deflated_sharpe_falls_with_more_trials():
    rng = np.random.default_rng(0)
    x = rng.normal(0.08, 1.0, 1000)
    one, many = E.deflated_sharpe(x, 1), E.deflated_sharpe(x, 200)
    assert one == pytest.approx(E.psr(x))
    assert many < one


# ---------------------------------------------------------------- walk-forward
def test_walk_forward_never_trains_on_the_days_it_trades(monkeypatch):
    dd = synthetic_daydata(70)
    dd.X[:, :, 0] = np.arange(len(dd.days))[:, None]  # tag every row with its day index
    seen = []
    real_fit = TR._fit

    def spy(model, X, R, C, cfg, epochs, opt=None, **kw):
        seen.append(int(X[:, :, 0].max()))
        return real_fit(model, X, R, C, cfg, 1, opt, **kw)

    monkeypatch.setattr(TR, "_fit", spy)
    cfg = TR.Config(train_days=30, test_days=7, epochs_first=1, epochs=1, restarts=2, hidden=[4])
    res = TR.walk_forward(dd, cfg, dd.days[0], dd.days[-1], verbose=False)
    starts = list(range(30, 70, 7))
    # restarts on the first block, then one fit per block
    assert seen == [starts[0] - 1] * 2 + [s - 1 for s in starts[1:]]
    assert len(res["days"]) == 40 and res["days"][0] == dd.days[30]
    assert np.all(res["delta"][:, -1] == 0)


# ---------------------------------------------------------------- ledger
def test_gaps_of_one_exchange_repeat_the_last_price():
    def bar(day, clock, price):
        return {"session_day": day, "sess_min": 360 + clock, "open": price, "high": price + 2.0,
                "low": price - 2.0, "close": price + 1.0, "volume": 5.0, "source": "x"}  # fmt: skip

    full, short, noon = "2026-01-05", "2026-01-06", 720
    raw = pd.DataFrame(
        [
            bar(full, 572, 100.0),  # first trade at 09:32
            bar(full, 575, 110.0),
            bar(full, 945, 120.0),
            bar(full, 946, 999.0),  # after 15:45
            bar(short, 570, 100.0),  # an early close
            bar(short, noon, 100.0),
        ]
    )
    d = D.fill_gaps(raw).set_index("sess_min")
    assert set(d["session_day"]) == {full} and len(d) == D.T and set(d["first"]) == {932}
    assert d.loc[930, ["open", "high", "low", "close"]].tolist() == [100.0] * 4  # before any trade
    assert d.loc[932, ["open", "high", "low", "close"]].tolist() == [100.0, 102.0, 98.0, 101.0]
    assert d.loc[934, ["open", "high", "low", "close", "volume"]].tolist() == [101.0] * 4 + [0.0]
    assert d.loc[1304, "close"] == 111.0 and d.loc[1305, "close"] == 121.0


def test_every_block_hands_over_the_policy_that_traded_it():
    dd = synthetic_daydata(40)
    cfg = TR.Config(train_days=10, test_days=8, epochs_first=3, epochs=2, restarts=1)
    X, seen = torch.from_numpy(dd.subset_features()), []
    delta = TR._walk_member(
        dd, cfg, 0, 20, 40, False, lambda model, _, days: seen.append((days, model.act(X[days])))
    )[0]
    assert [(days.start, days.stop) for days, _ in seen] == [(20, 28), (28, 36), (36, 40)]
    np.testing.assert_array_equal(np.concatenate([p for _, p in seen]).astype(float), delta)


def test_ledger_needs_a_prediction_before_the_run(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    rc = led.add_root_cause("baseline")
    with pytest.raises(ValueError):
        led.open_attempt({}, rc, None, {}, "r", {"text": "no number"}, "d", "human")
    aid = led.open_attempt({}, rc, None, {}, "r", {"sharpe": 0.1, "text": "t"}, "d", "human")
    assert led.attempts()[aid]["status"] == "running"
    assert len(led.trials("evolve")) == 1  # a run that never finishes still counts


def test_memory_hides_held_out_results(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    rc = led.add_root_cause("baseline")
    aid = led.open_attempt(
        {}, rc, None, {"arch": "linear"}, "r", {"sharpe": 0.1, "text": "t"}, "d", "claude"
    )
    obs = {
        "sharpe": 0.4,
        "sharpe_ci95": [0, 1],
        "net_usd": 100,
        "dsr": 0.5,
        "n_trials": 1,
        "shuffle_p": 0.2,
        "contracts_per_day": 1,
        "max_dd_usd": -10,
        "by_year": {"2020": {"sharpe": 0.4, "net": 100}},
        "daily_sr": 0.02,
        "last": "2026-12-11",
    }
    led.append({"event": "attempt_observed", "id": aid, "observed": obs})
    led.append({"event": "gate_observed", "id": aid, "observed": {**obs, "sharpe": -9.87}})
    led.append({"event": "lockbox_observed", "id": aid, "observed": {**obs, "sharpe": 7.65}})
    md = led.memory_markdown()
    assert "0.4" in md and "-9.87" not in md and "7.65" not in md
    assert led.attempts()[aid]["held_out"]["gate"]["sharpe"] == -9.87
    assert led.lockbox_used_through() == "2026-12-11"
    lines = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text().splitlines()]
    assert [e["event"] for e in lines][:2] == ["root_cause", "attempt_opened"]


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        TR.Config.from_dict({"archh": "mlp"})


def test_runs_outside_the_ledger_still_count_as_trials(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    led.add_note("two smoke runs on 2020", extra_trials=2)
    rc = led.add_root_cause("baseline")
    led.open_attempt({}, rc, None, {}, "r", {"sharpe": 0.0, "text": "t"}, "d", "human")
    assert len(led.trials("evolve")) == 3
    assert "counted as 2 trials" in led.memory_markdown()


def test_rescored_result_replaces_the_original(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    rc = led.add_root_cause("baseline")
    aid = led.open_attempt({}, rc, None, {}, "r", {"sharpe": 0.0, "text": "t"}, "d", "human")
    led.append({"event": "attempt_observed", "id": aid, "observed": {"sharpe": 0.6}})
    led.append({"event": "evaluator_change", "version": 2, "text": "same days for everyone"})
    led.append(
        {"event": "attempt_rescored", "id": aid, "observed": {"sharpe": 0.1, "evaluator": 2}}
    )
    assert led.attempts()[aid]["observed"]["sharpe"] == 0.1
    assert len(led.trials("evolve")) == 1  # rescoring is not a new trial


def test_ensemble_averages_seeds_and_keeps_member_zero_reproducible():
    dd = synthetic_daydata(50)
    cfg = TR.Config(train_days=30, test_days=10, epochs_first=3, epochs=2, restarts=1, ensemble=3)
    res = TR.walk_forward(dd, cfg, dd.days[0], dd.days[-1], verbose=False, workers=1)
    single = TR.walk_forward(
        dd,
        TR.Config(**{**cfg.to_dict(), "ensemble": 1}),
        dd.days[0],
        dd.days[-1],
        verbose=False,
        workers=1,
    )
    assert res["member_deltas"].shape == (3, 20, D.T)
    np.testing.assert_allclose(res["delta"], res["member_deltas"].mean(axis=0))
    np.testing.assert_allclose(res["member_deltas"][0], single["delta"], atol=1e-6)
    assert not np.allclose(res["member_deltas"][0], res["member_deltas"][1])
    assert single["member_deltas"] is None


def test_orb_features_do_not_look_ahead():
    price, open_px = synthetic_prices()
    rng = np.random.default_rng(3)
    high = price + rng.uniform(0, 3, price.shape)
    low = price - rng.uniform(0, 3, price.shape)
    _, _, X, names, _ = D.build_features(price, open_px, high, low)
    d, t = 30, 120
    for arr in (price, high, low):
        arr[d, t + 1 :] += 400.0
    high[d, t + 1 :] += 50.0
    _, _, X2, _, _ = D.build_features(price, open_px, high, low)
    idx = [names.index(n) for n in D.ORB_FEATURES]
    np.testing.assert_array_equal(X[d, : t + 1][:, idx], X2[d, : t + 1][:, idx])


def test_orb_position_follows_the_backtest_rules():
    T = D.T
    high = np.full((1, T), 100.5)
    low = np.full((1, T), 99.5)
    high[0, 3] = 101.0
    low[0, 5] = 99.0  # opening range 99.0 .. 101.0
    high[0, 20] = 101.2  # first break up at bar 20: long at 101.0
    high[0, 21:] = 101.3
    low[0, 21:] = 100.9  # then trades above the stop (100.596)
    high[0, 60] = 101.0 * 1.0061  # target 1.5 x 0.4% above entry, hit at bar 60
    orh, orl, side, pos = D.orb_state(high, low)
    assert orh[0, -1] == 101.0 and orl[0, -1] == 99.0
    assert orh[0, 2] == 100.5  # the range so far, not the final one
    assert np.all(pos[0, :20] == 0) and np.all(pos[0, 20:60] == 1) and np.all(pos[0, 60:] == 0)
    assert np.all(side[0, 20:] == 1)
    low2 = low.copy()
    low2[0, 40] = 100.5  # stop (100.596) first instead
    _, _, _, pos2 = D.orb_state(high, low2)
    assert np.all(pos2[0, 20:40] == 1) and np.all(pos2[0, 40:] == 0)


def test_base_features_exclude_orb_state_unless_asked():
    dd = synthetic_daydata(30)
    assert dd.subset_features().shape[2] == len(dd.feature_names) - len(D.ORB_FEATURES)
    assert (
        dd.subset_features(None, ["orb_pos"]).shape[2]
        == len(dd.feature_names) - len(D.ORB_FEATURES) + 1
    )


# ---------------------------------------------------------------- Engram and SADL adaptations
def test_engram_indices_are_causal_and_hash_identical_ngrams_alike():
    rng = np.random.default_rng(5)
    ret = rng.normal(0, 5, (6, D.T))
    sig = np.full(6, 5.0)
    idx = D.engram_indices(ret, sig, (2, 3), heads=2, table=64)
    assert idx.shape == (6, D.T, 4)
    for s in range(4):  # each slot stays inside its own table
        assert idx[:, :, s].min() >= s * 64 and idx[:, :, s].max() < (s + 1) * 64
    bumped = ret.copy()
    bumped[2, 101:] *= -3
    idx2 = D.engram_indices(bumped, sig, (2, 3), heads=2, table=64)
    np.testing.assert_array_equal(idx[2, :101], idx2[2, :101])
    ret2 = np.zeros((1, D.T))
    ret2[0, 50:53] = [10, -10, 0]
    ret2[0, 200:203] = [10, -10, 0]
    i3 = D.engram_indices(ret2, np.array([5.0]), (3,), heads=1, table=64)
    assert i3[0, 52, 0] == i3[0, 202, 0]  # same 3-gram, same row
    assert i3[0, 0, 0] != i3[0, 10, 0]  # padded start differs from a flat run


def test_engram_policy_starts_as_a_no_op_and_keeps_bptt_exact():
    torch.manual_seed(0)
    X = torch.randn(2, 40, 6)
    idx = torch.randint(0, 3 * 16, (2, 40, 3))
    idx = idx % 16 + torch.arange(3) * 16
    torch.manual_seed(1)
    plain = DirectPolicy(6, hidden=[4])
    torch.manual_seed(1)  # same draws: the base layers match
    with_mem = DirectPolicy(6, hidden=[4], engram=dict(n_slots=3, table=16, dim=2))
    with torch.no_grad():
        plain.u.fill_(0.5)
        with_mem.u.fill_(0.5)
    np.testing.assert_allclose(plain.act(X).numpy(), with_mem.act(X, idx).numpy(), atol=1e-6)
    with torch.no_grad():
        with_mem.engram.v.weight.normal_()
    np.testing.assert_allclose(
        with_mem.positions(X, 2, idx).detach().numpy(), with_mem.act(X, idx).numpy(), atol=1e-6
    )


def test_effective_rank_and_sadl_penalty():
    from src.research.drl_mnq.model import effective_rank, sadl_penalty, shared_share

    torch.manual_seed(0)
    full = torch.randn(2000, 8)
    rank1 = torch.randn(2000, 1) @ torch.randn(1, 8)
    assert effective_rank(full).item() > 7.5
    assert effective_rank(rank1).item() < 1.1
    assert sadl_penalty(full, demand=4.0).item() == 0.0  # supply meets demand: no constraint
    h = rank1.clone().requires_grad_(True)
    pen = sadl_penalty(h, demand=4.0)
    pen.backward()
    assert pen.item() > 0.5 and h.grad.abs().sum() > 0
    assert shared_share(full + 100.0) > 0.99 and shared_share(full) < 0.01


def test_old_configs_load_with_the_new_options_off():
    old = {k: v for k, v in TR.Config().to_dict().items() if not k.startswith(("engram", "sadl"))}
    cfg = TR.Config.from_dict(old)
    assert cfg.engram is False and cfg.sadl == 0.0


def test_walk_forward_with_engram_and_sadl_runs_and_reports_collapse():
    dd = synthetic_daydata(45)
    cfg = TR.Config(
        arch="mlp",
        hidden=[8],
        train_days=30,
        test_days=8,
        epochs_first=3,
        epochs=2,
        restarts=1,
        engram=True,
        engram_orders=[2],
        engram_heads=2,
        engram_table=16,
        sadl=0.5,
        sadl_rows=256,
    )
    res = TR.walk_forward(dd, cfg, dd.days[0], dd.days[-1], verbose=False, workers=1)
    assert res["delta"].shape == (15, D.T) and np.all(res["delta"][:, -1] == 0)
    summ = TR.collapse_summary(res["collapse"])
    assert len(summ["median_erank_by_seed"]) == 1 and summ["collapsed_seeds"] in (0, 1)


def test_one_way_days_diagnostic():
    pos = np.zeros((3, 11))
    pos[0, :-1] = 1  # long all session
    pos[1, :5] = 1
    pos[1, 5:-1] = -1  # both sides
    assert E.one_way_days_pct(pos) == pytest.approx(33.3)


# ---------------------------------------------------------------- Assignment 5: size, impact, liquidity
def with_volume(dd, seed=2, level=3000):
    rng = np.random.default_rng(seed)
    dd.volume = rng.integers(level // 2, level * 2, dd.price.shape).astype(float)
    high, low = dd.price + 2.0, dd.price - 2.0
    dd.vol_fcst, dd.L = D.liquidity_features(dd.price, dd.open_px, high, low, dd.volume, dd.sigma)
    dd.vol_fcst[0] = level  # the first day has no history
    dd.L[0] = 0.0
    return dd


def test_liquidity_inputs_do_not_look_ahead():
    price, open_px = synthetic_prices()
    rng = np.random.default_rng(4)
    vol = rng.integers(100, 5000, price.shape).astype(float)
    sig = np.full(len(price), 5.0)
    fc, L = D.liquidity_features(price, open_px, price + 1, price - 1, vol, sig)
    p2, v2 = price.copy(), vol.copy()
    p2[30, 101:] += 300
    v2[30, 101:] *= 50
    p2[31:] *= 1.1
    v2[31:] *= 9
    fc2, L2 = D.liquidity_features(p2, open_px, p2 + 1, p2 - 1, v2, sig)
    np.testing.assert_array_equal(L[30, :101], L2[30, :101])
    np.testing.assert_array_equal(L[:30], L2[:30])
    np.testing.assert_array_equal(fc[1:31], fc2[1:31])  # usual volume: earlier days only
    assert L.shape[2] == len(D.LIQ_FEATURES)


def test_impact_reward_by_hand_and_splitting_is_cheaper():
    delta = torch.tensor([[1.0, 0.5, 0.0]])
    zero, c = torch.zeros(1, 3), torch.tensor([0.5])
    eta = torch.tensor([[2.0, 4.0, 8.0]])
    expected = -(0.5 * 2) - (2 * 1 + 4 * 0.5**1.6 + 8 * 0.5**1.6)
    assert day_rewards(delta, zero, c, eta, 0.6).item() == pytest.approx(expected)
    flat = torch.ones(1, 3)
    one = day_rewards(torch.tensor([[1.0, 1.0, 1.0]]), zero, c * 0, flat, 0.6)
    two = day_rewards(torch.tensor([[0.5, 1.0, 1.0]]), zero, c * 0, flat, 0.6)
    assert two.item() / one.item() == pytest.approx(2**-0.6)


def test_evaluator_charges_impact_only_above_one_contract():
    price = np.array([[100.0, 101.0, 103.0, 103.0]])
    pos = np.array([[1.0, 0.5, 0.5, 0.0]])
    vol, sig = np.full((1, 4), 1000.0), np.array([5.0])
    one = E.day_pnl(np.round(pos + 0.1), price)
    assert "impact" not in one
    ten = E.day_pnl(pos, price, 1.0, 10, vol, sig)
    n = np.array([10.0, 5.0, 0.0, 5.0])
    pts = E.IMPACT_ETA0 * 5.0 / 1e4 * price[0] * (n / 1000) ** 0.6
    assert ten["impact"].item() == pytest.approx((n * pts).sum() * 2)
    assert ten["gross"].item() == pytest.approx((1 * 1 + 0.5 * 2) * 2 * 10)
    assert ten["cost"].item() == pytest.approx(20 * 1.12 + ten["impact"].item())
    with pytest.raises(ValueError):
        E.day_pnl(pos, price, 1.0, 10)
    np.testing.assert_allclose(E.discrete(np.array([[0.26, -0.34, 0.9]]), 10), [[0.3, -0.3, 0.0]])


def test_capacity_shrinks_the_sharpe():
    dd = with_volume(synthetic_daydata(40))
    delta = np.zeros_like(dd.price)
    delta[:, :-1] = np.sign(np.diff(dd.price, axis=1))  # foresight, so there is a profit to lose
    t = E.capacity(delta, dd.price, dd.volume, dd.sigma, [1, 10, 100])
    assert t["impact"][0] == 0 and t["sharpe"].is_monotonic_decreasing


def test_participation_cap_and_bptt_with_every_option():
    torch.manual_seed(0)
    m = DirectPolicy(8, "mlp", "aimspeed", [8], n_liq=3, speed_feedback=True)
    with torch.no_grad():
        m.u.fill_(0.7)
        m.u2.fill_(-0.4)
        m.liq.weight.normal_()
    X, L = torch.randn(3, 50, 8), torch.randn(3, 50, 3)
    cap = torch.rand(3, 50) * 0.2
    exact = m.act(X, None, L, cap)
    got = m.positions(X, 2, None, L, cap).detach()
    np.testing.assert_allclose(got.numpy(), exact.numpy(), atol=1e-6)
    step = (exact - shift_right(exact, 1)).abs()[:, :-1]  # the forced close is exempt
    assert torch.all(step <= 2 * cap[:, :-1] + 1e-6)


def test_impact_aware_walk_forward_runs_and_needs_volume():
    cfg = TR.Config(
        cell="aimspeed",
        train_days=30,
        test_days=8,
        epochs_first=3,
        epochs=2,
        restarts=1,
        contracts=25,
        impact_eta0=2.8,
        impact_range=0.5,
        impact_theta={"rel_volume": -0.1},
        liquidity=True,
        speed_feedback=True,
        max_participation=0.02,
    )
    with pytest.raises(ValueError):
        TR.walk_forward(synthetic_daydata(45), cfg, "2020-01-01", "2020-12-31", False, 1)
    dd = with_volume(synthetic_daydata(45))
    res = TR.walk_forward(dd, cfg, dd.days[0], dd.days[-1], verbose=False, workers=1)
    size = {"contracts": 25, "volume": dd.volume[30:], "sigma": dd.sigma[30:]}
    obs = E.summarize(res["days"], np.sign(res["delta"]) * 0.5, res["price"], n_perm=20, size=size)
    assert obs["contracts"] == 25 and obs["impact_usd"] > 0


# ---------------------------------------------------------------- Deng et al.'s full network
def test_pretraining_improves_every_layer_and_task_aware_reaches_the_first():
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    X = torch.randn(4000, 3) @ torch.randn(3, 10) + 0.1 * torch.randn(4000, 10)
    m = DirectPolicy(10, "fuzzy", hidden=[32, 32, 32, 20], activation="sigmoid", task_aware=True)
    errors = m.pretrain(X, gen)
    assert len(errors) == 4 and all(after < before for before, after in errors)
    B = X[:400].reshape(4, 100, 10)
    outs = m.preact_all(B)
    assert len(outs) == 4
    np.testing.assert_allclose(outs[0].detach().numpy(), m.preact(B).detach().numpy(), atol=1e-6)
    m.positions_from(outs[1], 2).sum().backward()
    layers = m._layers()
    assert layers[0].weight.grad.abs().sum() > 0 and layers[2].weight.grad is None
    aux = sum(p.numel() for p in m.aux.parameters())
    assert m.n_params() == sum(p.numel() for p in m.parameters()) - aux


def test_restart_is_chosen_on_days_the_fit_never_saw(monkeypatch):
    dd = synthetic_daydata(60)
    dd.X[:, :, 0] = np.arange(60)[:, None]
    fits, scores = [], []
    real_fit, real_score = TR._fit, TR._score
    monkeypatch.setattr(
        TR, "_fit", lambda m, X, *a, **k: (fits.append(X[:, 0, 0]), real_fit(m, X, *a, **k))[1]
    )
    monkeypatch.setattr(
        TR, "_score", lambda m, X, *a: (scores.append(X[:, 0, 0]), real_score(m, X, *a))[1]
    )
    cfg = TR.Config(
        arch="fuzzy", hidden=[8, 4], activation="sigmoid", pretrain=True, pretrain_steps=3,
        task_aware=1.0, val_days=8, train_days=40, test_days=20, epochs_first=2, restarts=2,
    )  # fmt: skip
    TR.walk_forward(dd, cfg, dd.days[0], dd.days[-1], verbose=False, workers=1)
    assert [int(f.max()) for f in fits] == [31, 31]
    assert [(int(s.min()), int(s.max())) for s in scores] == [(0, 31), (32, 39)] * 2


def test_the_breakout_backtest_the_loop_loads_exists():
    from scripts.research import drl_mnq_loop as loop

    src = (loop.REPO / "scripts" / "research" / "drl_mnq_loop.py").read_text()
    assert 'REPO / "scripts" / "research" / "futures_orb_vwap_backtest.py"' in src
    assert (loop.REPO / "scripts" / "research" / "futures_orb_vwap_backtest.py").exists()
