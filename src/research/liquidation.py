"""Optimal liquidation with holding risk (Assignment 5, Question 3). Research only, places no orders.

Sell an order over T bars. x_t is the fraction still held after bar t, a_t the share of the rest
sold in bar t, n_t = a_t x_{t-1}. Per bar, in basis points of the order's value at arrival:

  R_t = x_{t-1} z_t - c n_t - eta_t n_t^(1+beta) - (lambda / 2) sigma_t^2 x_{t-1}^2          (Eq. 11)
  eta_t = eta0 sigma_t (M / V_t)^beta

The policy corrects an Almgren-Chriss schedule instead of starting from nothing (Eq. 14):

  a_t = sigmoid(logit(a_ref_t) + w . [h_t; x_{t-1}; time left; pace; log lambda] + b),  a_T = 1

w and b start at zero, so an untrained policy sells exactly the reference schedule. The gradient is
pathwise: prices are exogenous, and the reward is differentiable in the policy's parameters.

A buy order is the same problem with the sign of the price moves and the signals flipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn

ETA0 = 0.142 * math.sqrt(390)  # Almgren et al. (2005), restated in one-minute volatilities
BETA = 0.6
N_STATE = 4
TENSORS = ("z", "h", "eta", "eta_usual", "sigma", "pace", "lam", "a_ref", "a_vwap")


# ---------------------------------------------------------------- classical schedules
def theta_from_lambda(lam, sigma, eta):
    """Eq. 13: cosh(theta) = 1 + lambda sigma^2 / (4 eta), for beta = 1."""
    return np.arccosh(1.0 + np.asarray(lam, dtype=float) * np.square(sigma) / (4.0 * eta))


def lambda_from_theta(theta, sigma, eta):
    return 4.0 * eta * (np.cosh(theta) - 1.0) / np.square(sigma)


def ac_inventory(T: int, theta: float) -> np.ndarray:
    """x_0..x_T of the Almgren-Chriss schedule; a straight line (TWAP) at theta = 0."""
    t = np.arange(T + 1)
    if theta < 1e-8:
        return 1.0 - t / T
    return np.sinh(theta * (T - t)) / np.sinh(theta * T)


def ac_fractions(T: int, theta: np.ndarray) -> np.ndarray:
    """a_ref (N, T): the share of what is left sold in each bar."""
    x = np.stack([ac_inventory(T, float(th)) for th in np.atleast_1d(theta)])
    return 1.0 - x[:, 1:] / x[:, :-1]


def quadratic_eta(eta, T: int, beta: float):
    """The beta = 1 coefficient that costs the same as eta at the even pace n = 1 / T."""
    return eta * (1.0 / T) ** (beta - 1.0)


def solve_schedule(eta: np.ndarray, sigma: np.ndarray, lam: float, beta: float = 1.0) -> np.ndarray:
    """Best n_1..n_T when eta_t and sigma_t are known in advance and the price has no drift."""
    eta, sigma = np.asarray(eta, float), np.asarray(sigma, float)
    T = len(eta)

    def held(n):
        return 1.0 - np.concatenate([[0.0], np.cumsum(n)[:-1]])

    def cost(n):
        n = np.maximum(n, 0.0)
        x = held(n)
        g = lam * sigma**2 * x
        tail = np.concatenate([np.cumsum(g[::-1])[::-1][1:], [0.0]])
        f = (eta * n ** (1 + beta)).sum() + 0.5 * (g * x).sum()
        return f, (1 + beta) * eta * n**beta - tail

    scale = cost(np.full(T, 1.0 / T))[0]
    r = minimize(
        lambda n: tuple(v / scale for v in cost(n)),
        np.full(T, 1.0 / T),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * T,
        constraints={"type": "eq", "fun": lambda n: n.sum() - 1.0, "jac": lambda n: np.ones(T)},
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    if not r.success:
        raise RuntimeError(r.message)
    return r.x


# ---------------------------------------------------------------- orders
@dataclass
class Orders:
    """N orders of T bars. z and the signals are already signed so that every order is a sale."""

    z: torch.Tensor  # (N, T) price change of the bar, bps
    h: torch.Tensor  # (N, T, F) inputs known when the bar starts
    eta: torch.Tensor  # (N, T) impact on the volume that really traded, bps
    eta_usual: torch.Tensor  # (N, T) impact on usual volume, known in advance
    sigma: torch.Tensor  # (N,) one-minute volatility known before the day, bps
    pace: torch.Tensor  # (N, T) order size / usual volume of the bar
    lam: torch.Tensor  # (N,) risk aversion
    a_ref: torch.Tensor  # (N, T) reference schedule at that risk aversion
    a_vwap: torch.Tensor  # (N, T) schedule in proportion to usual volume
    day: np.ndarray  # (N,) for clustering
    beta: float = BETA
    fee: float = 0.0

    def __len__(self) -> int:
        return len(self.z)

    def take(self, i) -> "Orders":
        ti = torch.as_tensor(i)
        kw = {k: getattr(self, k)[ti] for k in TENSORS}
        return replace(self, day=self.day[np.asarray(i)], **kw)


def make_orders(
    z, h, volume, usual, sigma, size, urgency, day, beta=BETA, eta0=ETA0, fee=0.0
) -> Orders:
    """Numpy in. size (N,) is the order as a share of the window's usual volume; urgency (N,) is
    theta * T of the reference schedule (0 = TWAP), from which lambda follows."""
    N, T = z.shape
    M = size * usual.sum(axis=1)
    eta_usual = eta0 * sigma[:, None] * (M[:, None] / usual) ** beta
    real = np.maximum(
        volume, 0.05 * usual
    )  # a minute with almost no trades is not infinitely costly
    eta = eta0 * sigma[:, None] * (M[:, None] / real) ** beta
    q = quadratic_eta(eta_usual.mean(axis=1), T, beta)
    theta = urgency / T
    v = usual / usual.sum(axis=1, keepdims=True)
    left = np.cumsum(v[:, ::-1], axis=1)[:, ::-1]

    def f(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)

    return Orders(
        z=f(z), h=f(h), eta=f(eta), eta_usual=f(eta_usual), sigma=f(sigma), pace=f(M[:, None] / usual),
        lam=f(lambda_from_theta(theta, sigma, q)), a_ref=f(ac_fractions(T, theta)), a_vwap=f(v / left),
        day=np.asarray(day), beta=beta, fee=fee,
    )  # fmt: skip


# ---------------------------------------------------------------- policy and reward
class LiquidationPolicy(nn.Module):
    def __init__(self, n_in: int, hidden: int = 0, max_participation: float = 0.0):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh()) if hidden else None
        self.head = nn.Linear((hidden or n_in) + N_STATE, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.max_participation = max_participation

    def path(self, o: Orders) -> torch.Tensor:
        """Shares of the remaining inventory sold, (N, T)."""
        N, T = o.z.shape
        f = o.h if self.enc is None else self.enc(o.h)
        ref = torch.logit(o.a_ref.clamp(1e-6, 1 - 1e-6))
        loglam = (torch.log(o.lam + 1e-4) + 4.0) / 2.0
        x, out = torch.ones(N), []
        for t in range(T - 1):
            left = T - t
            phi = (
                torch.log(o.pace[:, t] * x / left + 1e-6) + 3.0
            )  # participation needed at an even pace
            state = torch.stack([x, torch.full((N,), left / T), phi, loglam], dim=1)
            a = torch.sigmoid(ref[:, t] + self.head(torch.cat([f[:, t], state], dim=1))[:, 0])
            if self.max_participation > 0:
                a = a * (self.max_participation / (o.pace[:, t] * x + 1e-9)).clamp(max=1.0)
            out.append(a)
            x = x * (1 - a)
        out.append(torch.ones(N))  # whatever is left goes in the last bar
        return torch.stack(out, dim=1)


def evaluate(a: torch.Tensor, o: Orders) -> Dict[str, torch.Tensor]:
    """Per order, bps: shortfall against the arrival price, its parts, and Eq. 11 summed."""
    keep = torch.cumprod(1 - a, dim=1)
    held = torch.cat([torch.ones(len(a), 1), keep[:, :-1]], dim=1)
    n = a * held
    price = (held * o.z).sum(dim=1)
    impact = (o.eta * n ** (1 + o.beta)).sum(dim=1)
    risk = 0.5 * o.lam * o.sigma**2 * (held**2).sum(dim=1)
    return {
        "shortfall": impact + o.fee - price,
        "impact": impact,
        "risk": risk,
        "reward": price - impact - o.fee - risk,
        "peak_participation": (n * o.pace).max(dim=1).values,
        "n": n,
    }


def best_fixed(o: Orders, steps: int = 600, lr: float = 0.03) -> torch.Tensor:
    """The best schedule that ignores prices: each order's own optimum given usual volume, the real
    impact exponent and its risk aversion. No learning, so a policy has to beat this one."""
    w = torch.logit(o.a_ref[:, :-1].clamp(1e-4, 1 - 1e-4)).clone().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=lr)
    calm = replace(o, z=torch.zeros_like(o.z), eta=o.eta_usual)
    last = torch.ones(len(o), 1)
    for s in range(steps):
        opt.param_groups[0]["lr"] = lr * (1 - 0.9 * s / steps)
        opt.zero_grad()
        a = torch.cat([torch.sigmoid(w), last], dim=1)
        (-(evaluate(a, calm)["reward"] / o.sigma).sum()).backward()
        opt.step()
    return torch.cat([torch.sigmoid(w.detach()), last], dim=1)


def train(
    policy: LiquidationPolicy,
    fit: Orders,
    val: Orders,
    steps: int = 400,
    batch: int = 2048,
    lr: float = 3e-3,
    seed: int = 0,
    every: int = 20,
) -> Dict[str, float]:
    """Maximise the mean reward in units of each order's volatility. Keeps the weights that did
    best on `val`; the untrained reference schedule is one of the candidates."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=lr, weight_decay=1e-4)

    def value(o):
        return (evaluate(policy.path(o), o)["reward"] / o.sigma).mean()

    def snap():
        return {k: v.detach().clone() for k, v in policy.state_dict().items()}

    with torch.no_grad():
        start = best = float(value(val))
    keep, at = snap(), 0
    for s in range(1, steps + 1):
        o = fit.take(torch.randint(len(fit), (min(batch, len(fit)),), generator=gen))
        opt.zero_grad()
        (-value(o)).backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if s % every == 0:
            with torch.no_grad():
                v = float(value(val))
            if v > best:
                best, keep, at = v, snap(), s
    policy.load_state_dict(keep)
    return {"val_reference": start, "val_best": best, "best_step": at}


# ---------------------------------------------------------------- comparison
def compare(
    paths: Dict[str, torch.Tensor], o: Orders, against: str, n_boot: int = 2000, seed: int = 0
):
    """One row per schedule. `gain` is the reward above `against`, with a 95% interval from
    resampling whole days, because orders on one day share the same prices."""
    import pandas as pd

    ev = {k: {m: v.detach().numpy() for m, v in evaluate(a, o).items()} for k, a in paths.items()}
    days, code = np.unique(o.day, return_inverse=True)
    cnt = np.bincount(code)
    pick = np.random.default_rng(seed).integers(len(days), size=(n_boot, len(days)))
    rows = []
    for k, e in ev.items():
        s = np.sort(e["shortfall"])
        d = e["reward"] - ev[against]["reward"]
        tot = np.bincount(code, weights=d)
        boot = tot[pick].sum(axis=1) / cnt[pick].sum(axis=1)
        rows.append(
            {
                "schedule": k,
                "shortfall": s.mean(),
                "impact": e["impact"].mean(),
                "std": s.std(ddof=1),
                "cvar95": s[int(0.95 * len(s)) :].mean(),
                "reward": e["reward"].mean(),
                "gain": d.mean(),
                "gain_lo": np.quantile(boot, 0.025),
                "gain_hi": np.quantile(boot, 0.975),
                "peak_part": e["peak_participation"].mean(),
            }
        )
    return pd.DataFrame(rows).set_index("schedule")


def shuffled(o: Orders, cols: Sequence[int], seed: int = 0, zero: Optional[bool] = False) -> Orders:
    """The same orders with some inputs taken from other orders (or set to zero)."""
    h = o.h.clone()
    if zero:
        h[:, :, list(cols)] = 0.0
    else:
        i = torch.randperm(len(o), generator=torch.Generator().manual_seed(seed))
        h[:, :, list(cols)] = o.h[i][:, :, list(cols)]
    return replace(o, h=h)
