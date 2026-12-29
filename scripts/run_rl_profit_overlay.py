#!/usr/bin/env python3
"""
Profit overlay on top of monthly retrained RL:
- Train RL each month on data before test month.
- Evaluate by symbol on test month.
- Build gated portfolio that only trades symbols that were profitable
  in the previous month's out-of-sample RL results (top-k by Sharpe).

This is a practical deployment overlay to improve profitability.
"""

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.rl.microstructure_dataset_env import MicrostructureDatasetMMEnv


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "reports")
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_CSV = os.path.join(OUT_DIR, "microstructure_features_1min.csv")

OUT_FOLDS = os.path.join(OUT_DIR, "microstructure_rl_profit_overlay_folds.csv")
OUT_BY_SYMBOL = os.path.join(OUT_DIR, "microstructure_rl_profit_overlay_by_symbol.csv")
OUT_SUMMARY = os.path.join(OUT_DIR, "microstructure_rl_profit_overlay_summary.csv")
OUT_CHART = os.path.join(OUT_DIR, "microstructure_rl_profit_overlay.png")

FEATURE_COLS = [
    "ret_1m",
    "mom_3",
    "mom_10",
    "vol_15",
    "vol_60",
    "volume_imbalance_20",
    "ofi_1",
    "ofi_20",
    "spread_proxy",
    "mid_change_1m",
    "vwap_dist",
]


@dataclass
class RLConfig:
    timesteps: int = 500_000
    ent_coef: float = 0.006
    inv_penalty: float = 0.00012
    adverse_penalty: float = 0.80
    transaction_cost_bps: float = 1.0
    width_bps_min: float = 1.5
    width_bps_max: float = 24.0
    size_min: float = 0.05
    size_max: float = 1.0
    inventory_max: float = 8.0
    toxic_ofi_threshold: float = 0.18
    toxic_vol_threshold: float = 0.0016
    toxic_width_mult: float = 2.2


def annualized_sharpe(ret: pd.Series, bars_per_year: int = 98_280) -> float:
    ret = ret.dropna()
    if len(ret) < 2:
        return 0.0
    s = ret.std(ddof=1)
    if s == 0:
        return 0.0
    return float(np.sqrt(bars_per_year) * ret.mean() / s)


def load_features() -> pd.DataFrame:
    if not os.path.exists(FEATURE_CSV):
        raise FileNotFoundError(
            f"Missing {FEATURE_CSV}; run scripts/run_microstructure_pivot.py first"
        )
    df = pd.read_csv(FEATURE_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    miss = [c for c in FEATURE_COLS if c not in df.columns]
    if miss:
        raise ValueError(f"Missing feature cols: {miss}")
    return df


def build_frames(df: pd.DataFrame, min_rows: int) -> Dict[str, pd.DataFrame]:
    out = {}
    for sym, g in df.groupby("symbol"):
        gg = g.sort_values("date").reset_index(drop=True)
        if len(gg) >= min_rows:
            out[sym] = gg
    return out


def run_symmetric_mm(
    df_test: pd.DataFrame,
    transaction_cost_bps: float,
    extra_slippage_bps: float,
) -> pd.Series:
    inv = 0.0
    cash = 0.0
    MM_INV_MAX = 8.0
    MM_BASE_HALF_WIDTH_BPS = 3.0
    MM_VOL_MULT = 0.60

    pnl = []
    for i in range(1, len(df_test)):
        prev = df_test.iloc[i - 1]
        cur = df_test.iloc[i]

        mid_prev = float(prev["mid"])
        mid_cur = float(cur["mid"])

        base_half = mid_prev * (MM_BASE_HALF_WIDTH_BPS / 10000.0)
        dyn_half = mid_prev * (
            0.50 * float(prev["spread_proxy"]) + MM_VOL_MULT * float(prev["vol_15"])
        )
        half_width = max(base_half, dyn_half)

        bid = mid_prev - half_width
        ask = mid_prev + half_width
        size = max(0.2, 1.0 - abs(inv) / MM_INV_MAX)

        buy_fill = float(cur["low"]) <= bid
        sell_fill = float(cur["high"]) >= ask

        if buy_fill:
            buy_px = bid * (1.0 + extra_slippage_bps / 10000.0)
            fee = buy_px * size * (transaction_cost_bps / 10000.0)
            inv += size
            cash -= buy_px * size + fee
        if sell_fill:
            sell_px = ask * (1.0 - extra_slippage_bps / 10000.0)
            fee = sell_px * size * (transaction_cost_bps / 10000.0)
            inv -= size
            cash += sell_px * size - fee

        equity_prev = cash + inv * mid_prev
        equity_cur = cash + inv * mid_cur
        d = (equity_cur - equity_prev) / max(mid_prev, 1e-9)
        pnl.append(d)

    return pd.Series(pnl)


def train_model(
    cfg: RLConfig,
    train_frames: Dict[str, pd.DataFrame],
    n_envs: int,
    episode_length: int,
    path_len: int,
    seed: int,
) -> PPO:
    env_kwargs = dict(
        symbol_frames=train_frames,
        feature_cols=FEATURE_COLS,
        path_len=path_len,
        episode_length=episode_length,
        train_mode=True,
        width_bps_min=cfg.width_bps_min,
        width_bps_max=cfg.width_bps_max,
        size_min=cfg.size_min,
        size_max=cfg.size_max,
        transaction_cost_bps=cfg.transaction_cost_bps,
        inv_penalty=cfg.inv_penalty,
        adverse_penalty=cfg.adverse_penalty,
        inventory_max=cfg.inventory_max,
        toxic_ofi_threshold=cfg.toxic_ofi_threshold,
        toxic_vol_threshold=cfg.toxic_vol_threshold,
        toxic_width_mult=cfg.toxic_width_mult,
        seed=seed,
    )

    def make_env():
        return MicrostructureDatasetMMEnv(**env_kwargs)

    vec = DummyVecEnv([make_env for _ in range(max(1, n_envs))])
    model = PPO(
        "MlpPolicy",
        vec,
        verbose=0,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=cfg.ent_coef,
        seed=seed,
    )
    model.learn(total_timesteps=cfg.timesteps)
    return model


def eval_symbol(
    model: PPO,
    cfg: RLConfig,
    sym: str,
    df: pd.DataFrame,
    path_len: int,
    extra_slippage_bps: float,
    kill_window: int = 180,
    kill_pnl: float = -0.10,
    kill_sharpe: float = -8.0,
) -> Tuple[pd.Series, Dict]:
    env = MicrostructureDatasetMMEnv(
        symbol_frames={sym: df},
        feature_cols=FEATURE_COLS,
        path_len=path_len,
        episode_length=max(50, len(df) - 2),
        train_mode=False,
        fixed_symbol=sym,
        width_bps_min=cfg.width_bps_min,
        width_bps_max=cfg.width_bps_max,
        size_min=cfg.size_min,
        size_max=cfg.size_max,
        transaction_cost_bps=cfg.transaction_cost_bps,
        inv_penalty=cfg.inv_penalty,
        adverse_penalty=cfg.adverse_penalty,
        inventory_max=cfg.inventory_max,
        toxic_ofi_threshold=cfg.toxic_ofi_threshold,
        toxic_vol_threshold=cfg.toxic_vol_threshold,
        toxic_width_mult=cfg.toxic_width_mult,
    )
    obs, _ = env.reset()
    done = False
    pnl = []
    kill_triggered = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        fills = float(info.get("fills", 0.0))
        size = float(info.get("size", 0.0))
        slip_cost = fills * size * (extra_slippage_bps / 10000.0)
        pnl.append(float(info["delta_pnl"]) - slip_cost)
        # Intra-month kill switch
        if len(pnl) >= max(10, kill_window):
            w = pd.Series(pnl[-kill_window:])
            if float(w.sum()) <= kill_pnl or float(annualized_sharpe(w)) <= kill_sharpe:
                kill_triggered = True
                break
    pnl_s = pd.Series(pnl)
    row = {
        "symbol": sym,
        "n_bars": int(len(pnl_s)),
        "total_pnl": float(pnl_s.sum()),
        "sharpe": float(annualized_sharpe(pnl_s)),
        "win_rate": float((pnl_s > 0).mean()) if len(pnl_s) else 0.0,
        "kill_triggered": kill_triggered,
    }
    return pnl_s, row


def main():
    parser = argparse.ArgumentParser(description="RL profitability overlay with symbol gating")
    parser.add_argument("--n-envs", type=int, default=2)
    parser.add_argument("--episode-length", type=int, default=390)
    parser.add_argument("--path-len", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-train-months", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--transaction-cost-bps", type=float, default=1.0)
    parser.add_argument("--extra-slippage-bps", type=float, default=1.0)
    parser.add_argument("--strict-risk-off", action="store_true")
    parser.add_argument("--cold-start-risk-off", action="store_true")
    parser.add_argument("--warmup-folds", type=int, default=1)
    parser.add_argument("--warmup-updates-gate", action="store_true")
    parser.add_argument("--min-prev-mean-sharpe", type=float, default=0.0)
    parser.add_argument("--min-prev-mean-pnl", type=float, default=0.0)
    parser.add_argument("--min-prev-positive-frac", type=float, default=0.5)
    parser.add_argument(
        "--min-prev-win-rate",
        type=float,
        default=0.50,
        help="Gate: min win rate in prev month to allow trading",
    )
    parser.add_argument(
        "--symbol-allowlist",
        type=str,
        default="",
        help="Comma-separated symbols to restrict universe, e.g. XOM,CVX",
    )
    parser.add_argument("--kill-window", type=int, default=180)
    parser.add_argument("--kill-pnl", type=float, default=-0.10)
    parser.add_argument("--kill-sharpe", type=float, default=-8.0)
    args = parser.parse_args()

    cfg = RLConfig(timesteps=args.timesteps, transaction_cost_bps=args.transaction_cost_bps)

    df = load_features()

    # Apply symbol allowlist if provided
    allowlist = (
        {s.strip().upper() for s in args.symbol_allowlist.split(",") if s.strip()}
        if args.symbol_allowlist
        else None
    )
    if allowlist:
        df = df[df["symbol"].str.upper().isin(allowlist)].copy()
        print(f"Symbol allowlist: {sorted(allowlist)}")

    months = sorted(df["date"].dt.to_period("M").unique())

    prev_month_rl: pd.DataFrame = pd.DataFrame()
    fold_rows = []
    by_symbol_rows = []
    equity_curves: Dict[str, List[float]] = {}

    for i in range(args.min_train_months, len(months)):
        test_month = months[i]
        train_months = months[:i]

        tr = df[df["date"].dt.to_period("M").isin(train_months)].copy()
        te = df[df["date"].dt.to_period("M") == test_month].copy()

        train_frames = build_frames(tr, min_rows=128)
        test_frames = build_frames(te, min_rows=64)
        if not train_frames or not test_frames:
            continue

        print(f"Training for test month {test_month}...")
        model = train_model(
            cfg, train_frames, args.n_envs, args.episode_length, args.path_len, args.seed
        )

        # Ungated RL by symbol
        rl_rows_month = []
        rl_pnls = {}
        for sym, sdf in sorted(test_frames.items()):
            pnl, row = eval_symbol(
                model,
                cfg,
                sym,
                sdf,
                args.path_len,
                args.extra_slippage_bps,
                kill_window=args.kill_window,
                kill_pnl=args.kill_pnl,
                kill_sharpe=args.kill_sharpe,
            )
            row["test_month"] = str(test_month)
            rl_rows_month.append(row)
            rl_pnls[sym] = pnl
            key = f"{sym}_{test_month}"
            equity_curves[key] = list(pnl.cumsum().values)

        rl_df = pd.DataFrame(rl_rows_month)
        by_symbol_rows.append(rl_df)

        # Symmetric baseline on same month
        sym_rows = []
        sym_pnls = {}
        for sym, sdf in sorted(test_frames.items()):
            p = run_symmetric_mm(
                sdf.reset_index(drop=True),
                transaction_cost_bps=args.transaction_cost_bps,
                extra_slippage_bps=args.extra_slippage_bps,
            )
            sym_rows.append(
                {
                    "symbol": sym,
                    "test_month": str(test_month),
                    "total_pnl": float(p.sum()),
                    "sharpe": float(annualized_sharpe(p)),
                }
            )
            sym_pnls[sym] = p
        sym_df = pd.DataFrame(sym_rows)

        # Symbol gate from previous out-of-sample month + optional cold-start risk-off.
        fold_idx = i - args.min_train_months
        in_warmup = args.cold_start_risk_off and (fold_idx < max(0, args.warmup_folds))

        if in_warmup:
            active = []
            gate_src = "cold_start_risk_off"
            risk_off = True
            prev_mean_sh = np.nan
            prev_mean_pnl = np.nan
            prev_pos_frac = np.nan
        elif prev_month_rl.empty:
            active = sorted(rl_df["symbol"].tolist())
            gate_src = "all_symbols_first_fold"
            risk_off = False
            prev_mean_sh = np.nan
            prev_mean_pnl = np.nan
            prev_pos_frac = np.nan
        else:
            prev_mean_sh = float(prev_month_rl["sharpe"].mean())
            prev_mean_pnl = float(prev_month_rl["total_pnl"].mean())
            prev_pos_frac = float((prev_month_rl["total_pnl"] > 0).mean())

            risk_off = args.strict_risk_off and (
                prev_mean_sh < args.min_prev_mean_sharpe
                or prev_mean_pnl < args.min_prev_mean_pnl
                or prev_pos_frac < args.min_prev_positive_frac
            )

            # Strict triple gate: need positive PnL + positive Sharpe + win_rate >= threshold
            min_wr = args.min_prev_win_rate
            cands = prev_month_rl[
                (prev_month_rl["total_pnl"] > 0)
                & (prev_month_rl["sharpe"] > 0)
                & (prev_month_rl["win_rate"] >= min_wr)
            ].copy()
            if risk_off:
                active = []
                gate_src = "risk_off_prev_month_fail"
            elif cands.empty and args.strict_risk_off:
                active = []
                gate_src = "risk_off_no_qualifying_symbol"
            elif cands.empty:
                # Relaxed fallback: best single symbol by PnL if nothing qualifies
                best = prev_month_rl.sort_values("total_pnl", ascending=False).head(1)
                if float(best.iloc[0]["total_pnl"]) > 0:
                    active = sorted(best["symbol"].tolist())
                    gate_src = "relaxed_best_pnl_prev_month"
                else:
                    active = []
                    gate_src = "risk_off_all_negative_prev_month"
            else:
                cands = cands.sort_values("sharpe", ascending=False).head(max(1, args.top_k))
                active = sorted(cands["symbol"].tolist())
                gate_src = "strict_gate_passed"

        # Aggregate monthly portfolio metrics
        rl_mean_sh = float(rl_df["sharpe"].mean())
        rl_mean_pnl = float(rl_df["total_pnl"].mean())
        sym_mean_sh = float(sym_df["sharpe"].mean())
        sym_mean_pnl = float(sym_df["total_pnl"].mean())

        gate_df = rl_df[rl_df["symbol"].isin(active)].copy()
        if gate_df.empty:
            gated_mean_sh = 0.0
            gated_mean_pnl = 0.0
        else:
            gated_mean_sh = float(gate_df["sharpe"].mean())
            gated_mean_pnl = float(gate_df["total_pnl"].mean())

        fold_rows.append(
            {
                "test_month": str(test_month),
                "rl_mean_sharpe": rl_mean_sh,
                "sym_mean_sharpe": sym_mean_sh,
                "gated_rl_mean_sharpe": gated_mean_sh,
                "rl_mean_total_pnl": rl_mean_pnl,
                "sym_mean_total_pnl": sym_mean_pnl,
                "gated_rl_mean_total_pnl": gated_mean_pnl,
                "active_symbols": ",".join(active),
                "n_active": int(len(active)),
                "gate_source": gate_src,
                "risk_off": bool(risk_off),
                "prev_month_mean_sharpe": prev_mean_sh,
                "prev_month_mean_pnl": prev_mean_pnl,
                "prev_month_positive_frac": prev_pos_frac,
                "gated_beats_sym_sharpe": bool(gated_mean_sh > sym_mean_sh),
                "gated_profitable": bool(gated_mean_pnl > 0),
            }
        )

        print(
            f"  test={test_month} active={active} gate={gate_src} "
            f"gated_sh={gated_mean_sh:+.3f} sym_sh={sym_mean_sh:+.3f} "
            f"gated_pnl={gated_mean_pnl:+.4f}"
        )

        if (not in_warmup) or args.warmup_updates_gate:
            prev_month_rl = rl_df.copy()

    folds = pd.DataFrame(fold_rows)
    by_symbol = pd.concat(by_symbol_rows, ignore_index=True) if by_symbol_rows else pd.DataFrame()

    folds.to_csv(OUT_FOLDS, index=False)
    by_symbol.to_csv(OUT_BY_SYMBOL, index=False)

    if folds.empty:
        summary = pd.DataFrame(
            [
                {
                    "n_folds": 0,
                    "mean_rl_sharpe": np.nan,
                    "mean_sym_sharpe": np.nan,
                    "mean_gated_rl_sharpe": np.nan,
                    "mean_rl_total_pnl": np.nan,
                    "mean_sym_total_pnl": np.nan,
                    "mean_gated_rl_total_pnl": np.nan,
                    "gated_fold_win_rate_vs_sym_sharpe": np.nan,
                    "gated_profitable_fold_rate": np.nan,
                }
            ]
        )
    else:
        summary = pd.DataFrame(
            [
                {
                    "n_folds": int(len(folds)),
                    "mean_rl_sharpe": float(folds["rl_mean_sharpe"].mean()),
                    "mean_sym_sharpe": float(folds["sym_mean_sharpe"].mean()),
                    "mean_gated_rl_sharpe": float(folds["gated_rl_mean_sharpe"].mean()),
                    "mean_rl_total_pnl": float(folds["rl_mean_total_pnl"].mean()),
                    "mean_sym_total_pnl": float(folds["sym_mean_total_pnl"].mean()),
                    "mean_gated_rl_total_pnl": float(folds["gated_rl_mean_total_pnl"].mean()),
                    "gated_fold_win_rate_vs_sym_sharpe": float(
                        folds["gated_beats_sym_sharpe"].mean()
                    ),
                    "gated_profitable_fold_rate": float(folds["gated_profitable"].mean()),
                }
            ]
        )

    summary.to_csv(OUT_SUMMARY, index=False)

    # plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "Profit Overlay: Gated RL (500k steps) vs Symmetric MM\n"
        "Strict gate: positive PnL + positive Sharpe + win_rate ≥ 50% in prior month",
        fontsize=11,
        fontweight="bold",
    )
    if not folds.empty:
        ax = axes[0, 0]
        ax.plot(folds["test_month"], folds["rl_mean_sharpe"], marker="o", label="RL (ungated)")
        ax.plot(folds["test_month"], folds["sym_mean_sharpe"], marker="o", label="Symmetric MM")
        ax.plot(
            folds["test_month"],
            folds["gated_rl_mean_sharpe"],
            marker="o",
            lw=2.2,
            color="green",
            label="Gated RL",
        )
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_title("Monthly Mean Sharpe")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=8)

        ax = axes[0, 1]
        ax.bar(
            folds["test_month"],
            folds["gated_rl_mean_total_pnl"],
            color=["#2196F3" if v >= 0 else "#F44336" for v in folds["gated_rl_mean_total_pnl"]],
            label="Gated RL PnL",
        )
        ax.plot(
            folds["test_month"],
            folds["sym_mean_total_pnl"],
            marker="o",
            color="grey",
            lw=1.5,
            label="Sym MM",
        )
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_title("Monthly Mean Total PnL")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=8)

        ax = axes[1, 0]
        # Portfolio cumulative PnL (gated)
        cum = folds["gated_rl_mean_total_pnl"].cumsum()
        ax.fill_between(folds["test_month"], cum, where=cum >= 0, alpha=0.4, color="#2196F3")
        ax.fill_between(folds["test_month"], cum, where=cum < 0, alpha=0.4, color="#F44336")
        ax.plot(folds["test_month"], cum, color="navy", lw=2)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_title("Gated RL: Cumulative Portfolio PnL")
        ax.tick_params(axis="x", rotation=25)

        ax = axes[1, 1]
        ax.axis("off")
        tbl_data = [["Month", "Gate", "Active Syms", "Gated PnL", "Gated Profitable"]]
        for _, r in folds.iterrows():
            tbl_data.append(
                [
                    str(r["test_month"]),
                    str(r["gate_source"])[:22],
                    str(int(r["n_active"])),
                    f"{r['gated_rl_mean_total_pnl']:+.4f}",
                    "YES" if r["gated_profitable"] else "NO",
                ]
            )
        t = ax.table(cellText=tbl_data[1:], colLabels=tbl_data[0], loc="center", cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        t.scale(1, 1.6)
        for (row, col), cell in t.get_celld().items():
            if row == 0:
                cell.set_facecolor("#1f2937")
                cell.set_text_props(color="white", fontweight="bold")
        ax.set_title("Fold Details", pad=14)
    else:
        for ax in axes.flat:
            ax.axis("off")

    plt.tight_layout()
    fig.savefig(OUT_CHART, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved outputs:")
    print(f"  - {OUT_FOLDS}")
    print(f"  - {OUT_BY_SYMBOL}")
    print(f"  - {OUT_SUMMARY}")
    print(f"  - {OUT_CHART}")

    print("\n=== Overlay Summary ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
