"""Inner loop: walk-forward training. The policy re-learns its weights on a trailing
window of days, trades the next block of days out of sample, then moves forward.

This is the part that learns by itself on new data. The outer loop (ledger.py,
scripts/research/drl_mnq_loop.py) changes this file's Config, never the evaluator.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from . import data as D
from .model import DirectPolicy, day_rewards, effective_rank, objective, sadl_penalty, shared_share


@dataclass
class Config:
    arch: str = "linear"            # linear | mlp | fuzzy
    cell: str = "ms"                # ms | aimspeed
    hidden: List[int] = field(default_factory=lambda: [32, 32])
    gbar: float = 1.0               # aimspeed: largest fraction of the gap closed per minute
    features: Optional[List[str]] = None    # None = the 56 base inputs
    extra_features: Optional[List[str]] = None   # appended, e.g. data.ORB_FEATURES
    objective: str = "sharpe"       # sharpe | tp | mv
    lam: float = 0.0                # mv only
    train_days: int = 60            # trailing window the weights are fitted on
    test_days: int = 10             # days traded before refitting
    epochs_first: int = 300
    epochs: int = 40                # later rounds start from the previous weights
    warm_start: bool = True
    restarts: int = 3               # first round: keep the best in-sample of N seeds
    lr: float = 3e-3
    weight_decay: float = 1e-4
    tau: int = 2                    # truncated BPTT depth
    cost_mult: float = 1.0          # training cost / real cost (Deng trained with a higher fee)
    slip_ticks: float = 1.0         # real cost model: commission + this many ticks per side
    seed: int = 0
    ensemble: int = 1               # seeds whose positions are averaged
    engram: bool = False            # Engram conditional memory (model.Engram)
    engram_orders: List[int] = field(default_factory=lambda: [2, 3, 4])
    engram_heads: int = 2
    engram_table: int = 256
    engram_dim: int = 4
    sadl: float = 0.0               # weight of the SADL anti-collapse term (neural archs only)
    sadl_demand: float = 0.25       # demanded effective rank, as a fraction of the last hidden width
    sadl_rows: int = 4096           # minutes sampled per epoch to measure the encoder

    # Deng et al.'s full network. All off here; reports/drl_mnq/proposals/round7.json switches them on.
    activation: str = "tanh"        # hidden units: tanh | sigmoid
    pretrain: bool = False          # k-means and autoencoder start before the first fit
    pretrain_steps: int = 200
    task_aware: float = 0.0         # weight of the extra readouts, one per hidden layer
    val_days: int = 0               # first round: pick the restart on the window's last N days
    # Assignment 5, Q2: size, temporary impact and liquidity.
    contracts: int = 1              # delta = 1 means this many contracts
    impact_eta0: float = 0.0        # training impact, in one-minute volatilities at 100% participation
    impact_beta: float = 0.6
    impact_range: float = 0.0       # each epoch: eta0 x exp(U(-r, r)), beta + U(-0.2 r, 0.2 r)
    impact_theta: Dict[str, float] = field(default_factory=dict)   # psi_t = exp(theta . liquidity inputs)
    liquidity: bool = False         # feed the liquidity inputs to the heads
    speed_feedback: bool = False    # aimspeed: the speed head also sees the last position
    max_participation: float = 0.0  # aimspeed: cap on trade / usual minute volume (0 = no cap)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "Config":
        known = set(cls.__dataclass_fields__)
        bad = set(d) - known
        if bad:
            raise ValueError(f"unknown config keys: {sorted(bad)}")
        return cls(**d)


def _make(cfg: Config, n_feat: int, seed: int) -> DirectPolicy:
    torch.manual_seed(seed)
    eng = None
    if cfg.engram:
        eng = dict(n_slots=len(cfg.engram_orders) * cfg.engram_heads, table=cfg.engram_table,
                   dim=cfg.engram_dim)
    return DirectPolicy(n_feat, arch=cfg.arch, cell=cfg.cell, hidden=cfg.hidden, gbar=cfg.gbar,
                        engram=eng, activation=cfg.activation,
                        n_liq=len(D.LIQ_FEATURES) if cfg.liquidity else 0,
                        speed_feedback=cfg.speed_feedback, task_aware=cfg.task_aware > 0)


def _liquidity_inputs(dd: D.DayData, cfg: Config) -> Dict[str, np.ndarray]:
    """What the Q2 options need, one array per day and minute. Empty when they are all off."""
    if cfg.contracts < 1:
        raise ValueError("contracts must be at least 1")
    if cfg.max_participation > 0 and cfg.cell != "aimspeed":
        raise ValueError("max_participation needs cell=aimspeed")
    if not (cfg.liquidity or cfg.impact_eta0 > 0 or cfg.max_participation > 0):
        return {}
    if dd.volume is None or np.isnan(dd.vol_fcst).any():
        raise ValueError("the liquidity options need bars with volume")
    out = {}
    if cfg.liquidity:
        out["liq"] = dd.L
    if cfg.impact_eta0 > 0:
        # eta_t = eta0 sigma_t (M / V_t)^beta psi_t, split so that eta0 and beta can be redrawn
        bad = set(cfg.impact_theta) - set(D.LIQ_FEATURES)
        if bad:
            raise ValueError(f"unknown liquidity inputs in impact_theta: {sorted(bad)}")
        theta = np.array([cfg.impact_theta.get(n, 0.0) for n in D.LIQ_FEATURES], dtype=np.float32)
        out["eta_base"] = (dd.sigma[:, None] * np.exp(dd.L @ theta)).astype(np.float32)
        out["part"] = (cfg.contracts / dd.vol_fcst).astype(np.float32)
    if cfg.max_participation > 0:
        out["cap"] = np.minimum(cfg.gbar, cfg.max_participation * dd.vol_fcst / (2 * cfg.contracts)
                                ).astype(np.float32)
    return out


def _slice(inputs: Dict[str, np.ndarray], sl: slice) -> Dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v[sl]) for k, v in inputs.items()}


def _impact(q: Dict[str, torch.Tensor], cfg: Config, gen: Optional[torch.Generator] = None) -> Dict:
    """Impact terms for day_rewards; with a generator, one random scenario around the settings."""
    if "eta_base" not in q:
        return {}
    eta0, beta = cfg.impact_eta0, cfg.impact_beta
    if gen is not None and cfg.impact_range > 0:
        a, b = (torch.rand(2, generator=gen) * 2 - 1).tolist()
        eta0 *= float(np.exp(a * cfg.impact_range))
        beta = float(np.clip(beta + 0.2 * b * cfg.impact_range, 0.05, 1.0))
    return {"eta": eta0 * q["eta_base"] * q["part"] ** beta, "beta": beta}


def _score(model: DirectPolicy, X, R, C, cfg: Config, idx, q) -> float:
    with torch.no_grad():
        pos = model.act(X, idx, q.get("liq"), q.get("cap"))
        return float(objective(day_rewards(pos, R, C, **_impact(q, cfg)), cfg.objective, cfg.lam))


def _engram_idx(dd: D.DayData, cfg: Config) -> Optional[np.ndarray]:
    if not cfg.engram:
        return None
    return D.engram_indices(dd.ret_bps, dd.sigma, tuple(cfg.engram_orders), cfg.engram_heads,
                            cfg.engram_table)


def _sample_rows(X: torch.Tensor, n: int, gen: torch.Generator) -> torch.Tensor:
    flat = X.reshape(-1, X.shape[-1])
    return flat[torch.randint(flat.shape[0], (min(n, flat.shape[0]),), generator=gen)]


def _fit(model: DirectPolicy, X: torch.Tensor, R: torch.Tensor, C: torch.Tensor, cfg: Config,
         epochs: int, opt: Optional[torch.optim.Optimizer] = None, idx: Optional[torch.Tensor] = None,
         gen: Optional[torch.Generator] = None, q: Optional[Dict[str, torch.Tensor]] = None):
    q = q or {}
    opt = opt or torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_sadl = cfg.sadl > 0 and cfg.arch != "linear"
    if use_sadl:
        demand = cfg.sadl_demand * cfg.hidden[-1]
        gen = gen or torch.Generator().manual_seed(0)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        imp = _impact(q, cfg, gen)
        if cfg.task_aware > 0 and model.aux is not None:
            outs = [objective(day_rewards(model.positions_from(p, cfg.tau, q.get("cap")), R, C, **imp),
                              cfg.objective, cfg.lam) for p in model.preact_all(X, idx, q.get("liq"))]
            loss = -outs[0] - cfg.task_aware * sum(outs[1:]) / max(1, len(outs) - 1)
        else:
            pos = model.positions(X, cfg.tau, idx, q.get("liq"), q.get("cap"))
            loss = -objective(day_rewards(pos, R, C, **imp), cfg.objective, cfg.lam)
        if use_sadl:
            loss = loss + cfg.sadl * sadl_penalty(model.encode(_sample_rows(X, cfg.sadl_rows, gen)), demand)
        loss.backward()
        opt.step()
    model.eval()
    return opt, _score(model, X, R, C, cfg, idx, q)


@torch.no_grad()
def _collapse(model: DirectPolicy, X: torch.Tensor, cfg: Config) -> Optional[Dict]:
    """SADL-style check on the training rows: effective rank and shared-component share of the encoder."""
    if cfg.arch == "linear":
        return None
    h = model.encode(_sample_rows(X, 4096, torch.Generator().manual_seed(1)))
    return {"erank": round(float(effective_rank(h)), 2), "shared": round(shared_share(h), 3)}


def _walk_member(dd: D.DayData, cfg: Config, member: int, i0: int, i1: int, verbose: bool, each=None):
    """One seed's walk-forward: positions for days i0..i1-1, refit before every block.
    each(model, optimizer, slice of days), if given, gets every block's policy and its days."""
    Xall = dd.subset_features(cfg.features, cfg.extra_features)
    Iall = _engram_idx(dd, cfg)
    Qall = _liquidity_inputs(dd, cfg)
    if not 0 <= cfg.val_days < cfg.train_days:
        raise ValueError("val_days must be smaller than train_days")
    cost_bps = D.cost_points(cfg.slip_ticks) / dd.open_px * 1e4 * cfg.cost_mult
    model = opt = None
    deltas: List[np.ndarray] = []
    in_sample: List[float] = []
    diag: List[Optional[Dict]] = []
    gen = torch.Generator().manual_seed(cfg.seed * 1000 + member * 100 + 99)
    t0 = time.time()
    blocks = list(range(i0, i1, cfg.test_days))
    for b, s in enumerate(blocks):
        tr = slice(s - cfg.train_days, s)
        X = torch.from_numpy(Xall[tr]); R = torch.from_numpy(dd.ret_bps[tr].astype(np.float32))
        C = torch.from_numpy(cost_bps[tr].astype(np.float32))
        I = torch.from_numpy(Iall[tr]) if Iall is not None else None
        Q = _slice(Qall, tr)
        if model is None or not cfg.warm_start:
            best = None
            n_fit = cfg.train_days - cfg.val_days
            cut = lambda v, sl: None if v is None else v[sl]
            for k in range(max(1, cfg.restarts)):
                m = _make(cfg, Xall.shape[2], cfg.seed * 1000 + member * 100 + k)
                fit, val = slice(0, n_fit), slice(n_fit, None)
                if cfg.pretrain:
                    m.pretrain(_sample_rows(X[fit], 20000, gen), gen, cfg.pretrain_steps)
                o, score = _fit(m, X[fit], R[fit], C[fit], cfg, cfg.epochs_first, idx=cut(I, fit), gen=gen,
                                q={k: v[fit] for k, v in Q.items()})
                if cfg.val_days:
                    score = _score(m, X[val], R[val], C[val], cfg, cut(I, val),
                                   {k: v[val] for k, v in Q.items()})
                if best is None or score > best[2]:
                    best = (m, o, score)
            model, opt, score = best
        else:
            opt, score = _fit(model, X, R, C, cfg, cfg.epochs, opt, idx=I, gen=gen, q=Q)
        in_sample.append(score)
        diag.append(_collapse(model, X, cfg))
        te = slice(s, min(s + cfg.test_days, i1))
        It = torch.from_numpy(Iall[te]) if Iall is not None else None
        Qt = _slice(Qall, te)
        deltas.append(model.act(torch.from_numpy(Xall[te]), It, Qt.get("liq"), Qt.get("cap")).numpy().astype(np.float64))
        if each is not None:
            each(model, opt, te)
        if verbose and (b % 20 == 0 or b == len(blocks) - 1):
            print(f"  block {b + 1}/{len(blocks)}  trading {dd.days[te.start]}  "
                  f"in-sample {cfg.objective} {score:+.3f}  {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(deltas), in_sample, model, diag


def _member_job(args):
    """Worker process: reload the data (cheaper than pickling 150 MB), check it matches, run one seed."""
    cfg_dict, member, i0, i1, data_id, include_ibkr, threads, verbose = args
    torch.set_num_threads(threads)
    dd = D.load_days(include_ibkr)
    if dd.data_id != data_id:
        raise RuntimeError(f"worker data {dd.data_id} != parent data {data_id}")
    delta, in_sample, model, diag = _walk_member(dd, Config.from_dict(cfg_dict), member, i0, i1, verbose)
    return delta.astype(np.float32), in_sample, model.n_params(), model.state_dict(), diag


def walk_forward(dd: D.DayData, cfg: Config, start: str, end: str, verbose: bool = True,
                 workers: Optional[int] = None) -> Dict:
    """Out-of-sample positions for every usable day in [start, end].

    Training for a block uses only the cfg.train_days days before it. With
    cfg.ensemble > 1 the position is the mean of that many seeds' positions;
    seeds run in parallel processes unless workers == 1."""
    i0 = max(dd.index_of(start), cfg.train_days)
    i1 = dd.index_of(end, side="right")
    if i1 <= i0:
        raise ValueError(f"no tradable days in {start}..{end}")
    n = max(1, cfg.ensemble)
    workers = min(n, workers if workers is not None else max(1, (os.cpu_count() or 1) - 2))
    t0 = time.time()
    if workers <= 1:
        torch.set_num_threads(4)
        runs = []
        for m in range(n):
            delta, in_sample, model, diag = _walk_member(dd, cfg, m, i0, i1, verbose and m == 0)
            runs.append((delta, in_sample, model.n_params(), model.state_dict(), diag))
    else:
        include_ibkr = bool(np.any(dd.source == "ibkr"))
        threads = max(1, (os.cpu_count() or 1) // workers)
        jobs = [(cfg.to_dict(), m, i0, i1, dd.data_id, include_ibkr, threads, verbose and m == 0)
                for m in range(n)]
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            runs = list(ex.map(_member_job, jobs))
    members = np.stack([r[0].astype(np.float64) for r in runs])
    return {"days": dd.days[i0:i1], "delta": members.mean(axis=0), "price": dd.price[i0:i1],
            "member_deltas": members if n > 1 else None,
            "in_sample": runs[0][1], "n_params": runs[0][2] * n, "seconds": time.time() - t0,
            "model": [r[3] for r in runs], "collapse": [r[4] for r in runs]}


def collapse_summary(per_member: List[List[Optional[Dict]]], erank_floor: float = 2.0) -> Optional[Dict]:
    """Per seed: median effective rank over refits, and the share of refits that collapsed
    (effective rank under erank_floor, or more than 95% of the energy shared by all inputs)."""
    if not per_member or per_member[0][0] is None:
        return None
    med, frac = [], []
    for blocks in per_member:
        er = np.array([b["erank"] for b in blocks]); sh = np.array([b["shared"] for b in blocks])
        med.append(round(float(np.median(er)), 2))
        frac.append(round(float(np.mean((er < erank_floor) | (sh > 0.95))), 3))
    return {"median_erank_by_seed": med, "collapsed_refit_share_by_seed": frac,
            "collapsed_seeds": int(sum(f > 0.5 for f in frac))}
