"""Direct-RL trading policies (Moody & Saffell 2001; Deng et al. 2016; Assignment 5).

A policy maps features f_t and its own last position delta_{t-1} to a position
delta_t in [-1, 1] (1 = long one contract). Two recurrent cells:

  ms        delta_t = tanh(a_t + u * delta_{t-1})                     (Moody-Saffell / FDDR)
  aimspeed  aim_t   = tanh(a_t + u * delta_{t-1})                     (Assignment 5 extension)
            g_t     = gbar * sigmoid(s_t)
            delta_t = delta_{t-1} + g_t * (aim_t - delta_{t-1})

and three feature extractors producing a_t (and s_t):

  linear    a_t = w . f_t + b
  mlp       a_t = MLP(f_t)
  fuzzy     a_t = MLP(fuzzy memberships of f_t)    (FDDR's fuzzy layer, 3 Gaussians per input)

Options from the rest of Deng et al. and Assignment 5, all off by default:

  activation="sigmoid"  the paper's hidden units (tanh otherwise)
  pretrain()            k-means start for the fuzzy layer, autoencoder start for each deep layer
  task_aware            a readout on every hidden layer that is trained on the same objective. The
                        paper adds virtual gradient links from the objective to each layer; this
                        deep-supervision form is the closest that has a well-defined loss.
                        The readouts are not used to trade.
  n_liq                 liquidity inputs that skip the deep layers and feed the heads directly
  speed_feedback        the speed head also sees delta_{t-1}
  cap (B, T)            largest fraction of the gap closed in each minute, from a participation limit
  eta (B, T), beta      temporary impact eta_t |delta_t - delta_{t-1}|^(1+beta) in the reward

Two optional modules adapted from papers outside finance (tested in the loop like any edit):

  Engram    (Cheng et al. 2026, arXiv 2601.07372) conditional memory: the last 2..4
            one-minute moves, discretised into 5 tokens, are hashed by several heads into
            small embedding tables; the looked-up vector is fused into a_t through a
            context gate sigma(rms(q) . rms(k) / sqrt(d)), q from the features.
  SADL      (Sun et al. 2026, arXiv 2611.21596) supply-and-demand anti-collapse: for the
            neural extractors, the encoder's effective rank after removing the component
            shared by all inputs is the "supply"; a penalty applies only when it falls
            short of a "demand" target. This is an adaptation: the paper defines supply
            and demand for JEPA encoder/projector pairs, which this policy does not have.

Training uses truncated BPTT: a cheap no-grad pass gives the whole path, then
the gradient flows through the last `tau` recurrent steps only (tau=2 in the
assignment). Because every step is unrolled from the no-grad path, the tau
steps run in parallel over all minutes.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import math

import torch
from torch import nn


def shift_right(x: torch.Tensor, k: int) -> torch.Tensor:
    """x[:, t-k] along dim 1, zero where t-k < 0."""
    if k == 0:
        return x
    pad = torch.zeros_like(x[:, :k])
    return torch.cat([pad, x[:, :-k]], dim=1)


class Fuzzy(nn.Module):
    def __init__(self, n_in: int, n_member: int = 3):
        super().__init__()
        centers = torch.linspace(-1.0, 1.0, n_member).repeat(n_in, 1)
        self.c = nn.Parameter(centers)                       # (F, M)
        self.log_w = nn.Parameter(torch.zeros(n_in, n_member))
        self.out_dim = n_in * n_member

    def forward(self, x):                                    # (..., F) -> (..., F*M)
        z = (x.unsqueeze(-1) - self.c) / torch.exp(self.log_w)
        return torch.exp(-z * z).flatten(-2)


def _mlp(n_in: int, hidden: Sequence[int], n_out: int, activation: str = "tanh") -> nn.Sequential:
    act = {"tanh": nn.Tanh, "sigmoid": nn.Sigmoid}[activation]
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)


class Engram(nn.Module):
    """Hashed N-gram memory with a context gate. idx (..., S) holds row numbers already offset
    into one shared table (S = orders x heads slots of `table` rows each)."""

    def __init__(self, n_feat: int, n_out: int, n_slots: int, table: int, dim: int):
        super().__init__()
        self.n_slots, self.dim = n_slots, dim
        self.memory = nn.Embedding(n_slots * table, dim)
        nn.init.normal_(self.memory.weight, std=0.1)
        d = n_slots * dim
        self.q = nn.Linear(n_feat, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, n_out)
        nn.init.zeros_(self.v.weight); nn.init.zeros_(self.v.bias)     # starts as a no-op

    def forward(self, X: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        m = self.memory(idx).flatten(-2)                                # (..., S*dim), concatenated heads
        gate = torch.sigmoid((_rms(self.q(X)) * _rms(self.k(m))).sum(-1, keepdim=True)
                             / math.sqrt(m.shape[-1]))
        return gate * self.v(m)


def effective_rank(h: torch.Tensor) -> torch.Tensor:
    """Roy & Vetterli (2007): exp of the entropy of the normalised singular values of centred h."""
    s = torch.linalg.svdvals(h - h.mean(dim=0, keepdim=True))
    p = s / (s.sum() + 1e-12)
    return torch.exp(-(p * torch.log(p + 1e-12)).sum())


def shared_share(h: torch.Tensor) -> float:
    """Fraction of the representation's energy in the component shared by every input."""
    mu = h.mean(dim=0)
    shared = float((mu * mu).sum())
    spread = float(((h - mu) ** 2).sum(dim=1).mean())
    return shared / (shared + spread + 1e-12)


class DirectPolicy(nn.Module):
    def __init__(self, n_feat: int, arch: str = "linear", cell: str = "ms",
                 hidden: Sequence[int] = (64, 64), n_member: int = 3, gbar: float = 1.0,
                 engram: Optional[dict] = None, activation: str = "tanh", n_liq: int = 0,
                 speed_feedback: bool = False, task_aware: bool = False):
        super().__init__()
        if cell not in ("ms", "aimspeed"):
            raise ValueError(f"unknown cell {cell}")
        self.cell_kind, self.arch, self.gbar = cell, arch, gbar
        n_out = 1 if cell == "ms" else 2
        if arch == "linear":
            self.body = nn.Linear(n_feat, n_out)
            nn.init.normal_(self.body.weight, std=0.01); nn.init.zeros_(self.body.bias)
        elif arch == "mlp":
            self.body = _mlp(n_feat, hidden, n_out, activation)
        elif arch == "fuzzy":
            fz = Fuzzy(n_feat, n_member)
            self.body = nn.Sequential(fz, _mlp(fz.out_dim, hidden, n_out, activation))
        else:
            raise ValueError(f"unknown arch {arch}")
        self.u = nn.Parameter(torch.tensor(0.0))             # weight on delta_{t-1}
        # Created after everything else so that policies without it initialise exactly as before.
        self.engram = Engram(n_feat, n_out, **engram) if engram else None
        self.liq = self.aux = None
        if n_liq:                                            # starts as a no-op
            self.liq = nn.Linear(n_liq, n_out, bias=False)
            nn.init.zeros_(self.liq.weight)
        self.u2 = nn.Parameter(torch.tensor(0.0)) if speed_feedback and cell == "aimspeed" else None
        if task_aware and arch != "linear":
            self.aux = nn.ModuleList(nn.Linear(h, n_out) for h in hidden[:-1])

    def n_params(self) -> int:
        """Parameters used to trade (the training-only readouts are left out)."""
        aux = sum(p.numel() for p in self.aux.parameters()) if self.aux is not None else 0
        return sum(p.numel() for p in self.parameters()) - aux

    def _layers(self) -> nn.Sequential:
        return self.body[1] if self.arch == "fuzzy" else self.body

    @torch.no_grad()
    def init_fuzzy(self, X: torch.Tensor, gen: torch.Generator, iters: int = 20) -> None:
        """Deng et al. IV-A: k-means on the inputs; each cluster's mean and spread per input."""
        fz = self.body[0]
        k = fz.c.shape[1]
        mid = X[torch.randperm(len(X), generator=gen)[:k]].clone()
        for _ in range(iters):
            lab = torch.cdist(X, mid).argmin(dim=1)
            for j in range(k):
                if (lab == j).any():
                    mid[j] = X[lab == j].mean(dim=0)
        for j in range(k):
            rows = X[lab == j]
            sd = rows.std(dim=0) if len(rows) > 1 else X.std(dim=0)
            fz.c[:, j] = mid[j]
            fz.log_w[:, j] = torch.log(sd.clamp_min(0.1))

    def pretrain(self, X: torch.Tensor, gen: torch.Generator, steps: int = 200, batch: int = 1024,
                 lr: float = 3e-3, ridge: float = 1e-4) -> List[tuple]:
        """Layer-by-layer start (Deng et al. IV-A, Eq. 9). X (N, F). Returns each layer's
        reconstruction error before and after."""
        if self.arch == "linear":
            return []
        if self.arch == "fuzzy":
            self.init_fuzzy(X, gen)
        with torch.no_grad():
            h = self.body[0](X) if self.arch == "fuzzy" else X
        layers, errors = self._layers(), []
        for i in range(0, len(layers) - 1, 2):
            lin, act = layers[i], layers[i + 1]
            dec = nn.Linear(lin.out_features, lin.in_features)
            with torch.no_grad():
                dec.weight.copy_(torch.randn(dec.weight.shape, generator=gen) * 0.01)
                dec.bias.copy_(h.mean(dim=0))
            opt = torch.optim.Adam([*lin.parameters(), *dec.parameters()], lr=lr)
            err = lambda z: ((dec(act(lin(z))) - z) ** 2).mean()
            with torch.no_grad():
                before = float(err(h))
            for _ in range(steps):
                z = h[torch.randint(len(h), (min(batch, len(h)),), generator=gen)]
                opt.zero_grad()
                (err(z) + ridge * (lin.weight ** 2).sum()).backward()
                opt.step()
            with torch.no_grad():
                errors.append((before, float(err(h))))
                h = act(lin(h))
            lin.zero_grad()
        return errors

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        """The neural extractor's last hidden layer (what SADL constrains)."""
        if self.arch == "mlp":
            return self.body[:-1](X)
        if self.arch == "fuzzy":
            return self.body[1][:-1](self.body[0](X))
        raise ValueError("a linear policy has no encoder")

    def _extras(self, pre, X, idx, liq):
        if self.engram is not None:
            pre = pre + self.engram(X, idx)
        if self.liq is not None:
            pre = pre + self.liq(liq)
        return pre

    def preact(self, X: torch.Tensor, idx: Optional[torch.Tensor] = None,
               liq: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B, T, F) -> (B, T, C); idx (B, T, S) is needed when the policy has an Engram,
        liq (B, T, n_liq) when it has liquidity inputs."""
        return self._extras(self.body(X), X, idx, liq)

    def preact_all(self, X, idx=None, liq=None) -> List[torch.Tensor]:
        """The trading output first, then one output per extra readout (task-aware training)."""
        h, outs, k = (self.body[0](X) if self.arch == "fuzzy" else X), [], 0
        layers = self._layers()
        for i in range(0, len(layers) - 1, 2):
            h = layers[i + 1](layers[i](h))
            if k < len(self.aux):
                outs.append(self._extras(self.aux[k](h), X, idx, liq))
                k += 1
        return [self._extras(layers[-1](h), X, idx, liq)] + outs

    def cell(self, pre: torch.Tensor, prev: torch.Tensor,
             cap: Optional[torch.Tensor] = None) -> torch.Tensor:
        aim = torch.tanh(pre[..., 0] + self.u * prev)
        if self.cell_kind == "ms":
            return aim
        s = pre[..., 1] if self.u2 is None else pre[..., 1] + self.u2 * prev
        g = (self.gbar if cap is None else cap) * torch.sigmoid(s)
        return prev + g * (aim - prev)

    @torch.no_grad()
    def rollout(self, pre: torch.Tensor, cap: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exact sequential path. pre (B, T, C) -> delta (B, T); flat before the open and at the last step."""
        B, T = pre.shape[:2]
        out = torch.empty(B, T, dtype=pre.dtype)
        prev = torch.zeros(B, dtype=pre.dtype)
        for t in range(T):
            prev = self.cell(pre[:, t], prev, None if cap is None else cap[:, t])
            out[:, t] = prev
        out[:, -1] = 0.0
        return out

    def positions(self, X: torch.Tensor, tau: int = 2, idx: Optional[torch.Tensor] = None,
                  liq: Optional[torch.Tensor] = None, cap: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Positions with gradient through the last `tau` recurrent steps."""
        return self.positions_from(self.preact(X, idx, liq), tau, cap)

    def positions_from(self, pre: torch.Tensor, tau: int, cap: Optional[torch.Tensor] = None) -> torch.Tensor:
        path = self.rollout(pre.detach(), cap)
        T = path.shape[1]
        t_idx = torch.arange(T)
        D = shift_right(path, tau)                           # delta_{t-tau}, no gradient
        for j in range(tau - 1, -1, -1):                     # D holds delta_{t-j} after this step
            D_new = self.cell(shift_right(pre, j), D, None if cap is None else shift_right(cap, j))
            D = torch.where(t_idx >= j, D_new, torch.zeros_like(D_new))
        flat = torch.ones(T); flat[-1] = 0.0
        return D * flat

    @torch.no_grad()
    def act(self, X: torch.Tensor, idx: Optional[torch.Tensor] = None,
            liq: Optional[torch.Tensor] = None, cap: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.rollout(self.preact(X, idx, liq), cap)


def sadl_penalty(h: torch.Tensor, demand: float) -> torch.Tensor:
    """Zero while the encoder's effective rank (supply) meets the demand; grows as it falls short."""
    supply = effective_rank(h)
    return torch.relu(demand - supply) / demand


def day_rewards(delta: torch.Tensor, ret: torch.Tensor, cost: torch.Tensor,
                eta: Optional[torch.Tensor] = None, beta: float = 0.6) -> torch.Tensor:
    """Sum over the day of delta_{t-1} r_t - c |delta_t - delta_{t-1}|. Shapes (B,T),(B,T),(B,) -> (B,).
    With eta (B,T) it also charges temporary impact, eta_t |delta_t - delta_{t-1}|^(1+beta)."""
    prev = shift_right(delta, 1)
    step = (delta - prev).abs()
    r = prev * ret - cost[:, None] * step
    if eta is not None:
        r = r - eta * step ** (1.0 + beta)
    return r.sum(dim=1)


def objective(daily: torch.Tensor, kind: str, lam: float = 0.0) -> torch.Tensor:
    """Quantity to maximise over a batch of days."""
    if kind == "tp":
        return daily.mean()
    if kind == "sharpe":
        return daily.mean() / (daily.std() + 1e-6)
    if kind == "mv":
        return daily.mean() - lam * daily.var()
    raise ValueError(f"unknown objective {kind}")
