"""Tests for the liquidation design (Assignment 5, Question 3)."""

import numpy as np
import pytest
import torch

from src.research import liquidation as Q


def orders(n=300, T=20, urgency=2.0, shape=None, beta=0.6, drift=0.0, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    usual = np.tile(np.full(T, 1000.0) if shape is None else shape, (n, 1))
    z = rng.normal(drift, noise, (n, T)) * 4.0
    h = rng.normal(size=(n, T, 3))
    urg = np.full(n, urgency) if np.isscalar(urgency) else urgency
    return Q.make_orders(
        z, h, usual, usual, np.full(n, 4.0), np.full(n, 0.1), urg, np.arange(n) // 10, beta
    )


def test_closed_form_matches_the_direct_solution():
    T, sigma, eta = 30, 5.0, 70.0
    for urgency in (0.0, 2.0, 4.0):
        lam = float(Q.lambda_from_theta(urgency / T, sigma, eta))
        n = Q.solve_schedule(np.full(T, eta), np.full(T, sigma), lam)
        np.testing.assert_allclose(1 - np.cumsum(n), Q.ac_inventory(T, urgency / T)[1:], atol=1e-5)
        assert Q.theta_from_lambda(lam, sigma, eta) == pytest.approx(urgency / T, abs=1e-7)


def test_known_liquidity_shock_is_avoided():
    eta = np.full(30, 70.0)
    base = Q.solve_schedule(eta, np.full(30, 5.0), 0.02)
    eta[10:16] *= 5
    n = Q.solve_schedule(eta, np.full(30, 5.0), 0.02)
    assert np.all(n[10:16] < 0.5 * base[10:16]) and n[9] > base[9] and n[16] > base[16]


def test_untrained_policy_is_the_reference_and_zero_urgency_is_twap():
    o = orders(urgency=np.linspace(0, 4, 300))
    a = Q.LiquidationPolicy(3).path(o)
    np.testing.assert_allclose(a.detach().numpy(), o.a_ref.numpy(), atol=1e-4)
    np.testing.assert_allclose(Q.evaluate(o.a_ref, o)["n"][0].numpy(), 1 / 20, atol=1e-5)


def test_every_order_finishes_and_rewards_add_up_by_hand():
    o = orders(n=2, T=3)
    o.fee = 0.5
    a = torch.tensor([[0.5, 0.5, 1.0], [1.0, 0.3, 1.0]])
    e = Q.evaluate(a, o)
    np.testing.assert_allclose(e["n"].numpy(), [[0.5, 0.25, 0.25], [1, 0, 0]])
    held, n = np.array([1, 0.5, 0.25]), np.array([0.5, 0.25, 0.25])
    z, eta = o.z[0].numpy(), o.eta[0].numpy()
    want = (
        (held * z).sum() - (eta * n**1.6).sum() - 0.5 - 0.5 * o.lam[0].item() * 16 * (held**2).sum()
    )
    assert e["reward"][0].item() == pytest.approx(want, rel=1e-5)
    assert (e["shortfall"] + e["risk"] + e["reward"]).abs().max() < 1e-4


def test_best_fixed_schedule_agrees_with_the_solver_and_with_vwap():
    shape = 1000.0 + 800 * np.cos(np.linspace(0, 2 * np.pi, 20))
    o = orders(n=2, urgency=2.0, shape=shape)
    n = Q.evaluate(Q.best_fixed(o, 1500), o)["n"][0].numpy()
    want = Q.solve_schedule(o.eta_usual[0].numpy(), np.full(20, 4.0), o.lam[0].item(), 0.6)
    np.testing.assert_allclose(n, want, atol=2e-3)
    calm = orders(n=2, urgency=0.0, shape=shape)  # no risk charge: sell in proportion to volume
    n0 = Q.evaluate(Q.best_fixed(calm, 1500), calm)["n"][0].numpy()
    np.testing.assert_allclose(n0, shape / shape.sum(), atol=2e-3)


def test_participation_cap_holds_until_the_last_bar():
    o = orders(urgency=4.0)
    pol = Q.LiquidationPolicy(3, max_participation=0.05)
    n = Q.evaluate(pol.path(o), o)["n"]
    assert torch.all((n * o.pace)[:, :-1] <= 0.05 + 1e-5)
    np.testing.assert_allclose(n.sum(dim=1).detach().numpy(), 1.0, atol=1e-5)


def test_policy_learns_a_signal_that_is_really_there():
    """Prices that keep moving the way input 0 says: the policy should use it, and lose it when shuffled."""

    def make(seed):
        rng = np.random.default_rng(seed)
        o = orders(n=1500, urgency=1.0, seed=seed)
        s = torch.tensor(rng.choice([-1.0, 1.0], 1500), dtype=torch.float32)
        o.h[:, :, 0] = s[:, None]
        o.z = o.z + 1.5 * s[:, None]
        return o

    fit, val, test = make(0), make(1), make(2)
    torch.manual_seed(0)
    pol = Q.LiquidationPolicy(3)
    info = Q.train(pol, fit, val, steps=300, lr=0.01)
    assert info["val_best"] > info["val_reference"]
    with torch.no_grad():
        t = Q.compare(
            {"ref": test.a_ref, "learned": pol.path(test), "shuffled": pol.path(Q.shuffled(test, [0]))},
            test, "ref", n_boot=200,
        )  # fmt: skip
    assert t.loc["learned", "gain_lo"] > 0 and t.loc["shuffled", "gain"] < t.loc["learned", "gain"]
