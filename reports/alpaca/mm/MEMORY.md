# Alpaca 1-minute market-making research memory (evolve split and live history only)

Champion: A0001.  Evolve trials so far: 16.

Evaluator change (2026-12-17, v1): Evaluator defined (src/research/alpaca/mm.py): one episode per symbol-day, flat at 15:59; quotes on the cent grid; a quote fills only if the next bar trades through it by a tick; ~$10,000 per quote, inventory capped at 5 quotes; fees 0.15 bps per fill (Alpaca: no commission, SEC fee + FINRA TAF on sells), with 0.5 bps (the original environment) as a stress case. The primary fee was chosen from Alpaca's fee schedule AFTER the first evaluator run showed that 0.5 bps fees were about the whole loss of the symmetric baseline; both figures are reported for every attempt.

Evaluator change (2026-12-17, v2): Round 0 scored A0002 (10 training days needed) from 2026-02-13 and A0001 from 2026-01-26: different days, the same comparability error the MNQ loop had in round 1. Every evolve attempt is now scored from the first day with 10 days before it (2026-02-13); train_days capped at 10.

## Notes
- N1: Earlier looks at this data count as trials: the 60/40 train script (1), the May 7 sweep (5 configs), its walk-forward (1) and the profit overlay (1), plus my two first evaluator runs of the symmetric baseline on all 49 days, April included (touch and through fills). (counted as 10 trials)
- N2: Gate opened 2026-12-17 at the user's explicit request (reply 'yes all do this' to 'whether to run any gate'), for the current champion only. The proposer sees the result, so any later round must treat this gate period as used; a fresh holdout would be needed to test a new champion.

## RC1: Leakage: symbols and configuration were chosen on data later reported as out of sample.
Evidence: CVX/XOM allowlist picked from the 60/40 test results, which include April; cfg_04 selected on the April holdout and reported as the holdout result; April reused as a walk-forward fold (sweep:558-642, 646-709)

### P0002 past research  parent None  [observed]
- edit: `{"configs": 5, "run": "run_microstructure_rl_sweep_walkforward.py", "symbols": ["CVX", "XOM"]}`
- rationale: Hyperparameter sweep on the two symbols that looked best in the 60/40 test, April as holdout, then a 2-fold monthly walk-forward of the chosen config.
- predicted: Sharpe None; none recorded at the time (retrospective entry)
- note: All 5 configs hit the kill switch after 180 April bars (Sharpe -30 to -34); cfg_04 chosen. Walk-forward RL Sharpe vs symmetric MM: March -11.6 vs -7.6, April -33.55 vs -7.25 (RL won 0 of 2).
- provenance: code -, data git show e355178:reports/microstructure_*.csv (deleted in 62fd3a2), git e355178, proposer earlier research, trial None, ran 2026-02-01..2026-04-24

## RC2: Optimistic simulator: a touch counted as a full fill at the limit price, prices off the tick grid, overnight gaps inside episodes, reward in dollars (high-priced names dominate).
Evidence: microstructure_dataset_env.py:211-216, 203-209, 116-129, 245-250; 43-73% of the symmetric MM's per-bar P&L variance was overnight steps

### P0001 past research  parent None  [observed]
- edit: `{"agent": "PPO MlpPolicy 64-64, 120k steps", "run": "train_microstructure_rl.py, 60/40 split"}`
- rationale: First PPO market maker vs rule baselines on 11 symbols; test from 2026-03-23 12:03 (20 days).
- predicted: Sharpe None; none recorded at the time (retrospective entry)
- note: RL mean P&L -9.10 vs symmetric MM -0.47 (units of one share's notional); RL positive only on CVX (+12.75) and XOM (+11.74); mean RL Sharpe -2.90. Average |inventory| 128-260 against a cap of 12, so these numbers came from an earlier environment version than the committed one.
- provenance: code -, data git show e355178:reports/microstructure_*.csv (deleted in 62fd3a2), git e355178, proposer earlier research, trial None, ran 2026-01-26..2026-04-24

### A0003  parent A0001  [observed, regressed]
- edit: `{"params": {"ofi_pull": 0.3}}`
- rationale: Under trade-through fills a fill means the price ran through the quote, i.e. adverse selection. Pull the bid when the 20-bar order-flow imbalance is below -0.3 and the ask when it is above +0.3 (about the 10th/90th percentiles on evolve days; chosen from feature levels, not P&L).
- predicted: Sharpe -0.4; Fills fall about 20%, mostly adverse ones; still negative but better than A0001 (-0.86); the gap to touch fills narrows.
- observed: Sharpe -5.027 (CI [-11.34, 0.12]), net $-9,475, max DD $-11,284, 24 days, DSR 0.001 over 13 trials
- by year: 2026 -5.03 ($-9,475)
- provenance: code 0ee050e2b815, data c89be615fffa, git 62fd3a2, proposer claude, trial 3

### A0004  parent A0001  [observed, regressed]
- edit: `{"params": {"max_vol": 9.0}}`
- rationale: Stand aside while 15-bar volatility is above 9 bps (about the 90th percentile): fast markets are where quotes get run over.
- predicted: Sharpe -0.7; About 10% fewer quoting minutes, a small improvement on A0001; still negative.
- observed: Sharpe -1.882 (CI [-8.16, 5.61]), net $-3,858, max DD $-6,748, 24 days, DSR 0.01 over 14 trials
- by year: 2026 -1.88 ($-3,858)
- provenance: code 0ee050e2b815, data c89be615fffa, git 62fd3a2, proposer claude, trial 4

### A0006  parent A0001  [observed, regressed]
- edit: `{"params": {"max_vol": 9.0, "ofi_pull": 0.3}}`
- rationale: Both adverse-selection filters together.
- predicted: Sharpe -0.3; The best of the round if the two filters remove different fills; still below zero.
- observed: Sharpe -5.593 (CI [-15.68, 1.5]), net $-8,937, max DD $-10,154, 24 days, DSR 0.001 over 16 trials
- by year: 2026 -5.59 ($-8,937)
- provenance: code 0ee050e2b815, data c89be615fffa, git 62fd3a2, proposer claude, trial 6

## RC3: Unverifiable reporting: the progress-report PDFs carried hard-coded results that the committed CSVs contradict.
Evidence: generate_progress_pdf_report.py:57,61 (RL-MM Sharpe +1.713, gated P&L +1.65) vs committed CSVs at e355178

### P0003 past research  parent None  [observed]
- edit: `{"run": "run_rl_profit_overlay.py + progress PDF"}`
- rationale: Gated overlay meant to switch the RL on only after a profitable month; summarised in the April progress report.
- predicted: Sharpe None; none recorded at the time (retrospective entry)
- note: Overlay P&L 0: flat in March (cold start) and gated off in April. The PDF's +1.65 gated P&L averaged a flat March with an ungated April because prev_month_rl is never updated during warm-up (overlay:438); its +1.713 Sharpe gap came from cfg_03_tight_quotes_60k, a config no longer in the code.
- provenance: code -, data git show e355178:reports/microstructure_*.csv (deleted in 62fd3a2), git e355178, proposer earlier research, trial None, ran 2026-03-01..2026-04-24

## RC4: Baseline: what does a rule-based market maker earn under the strict evaluator (through fills, cent grid, flat each night)?
Evidence: The original simulator flattered every policy (RC2); the symmetric MM lost money even there

### A0001 (champion)  parent None  [observed]
- edit: `{"policy": "symmetric"}`
- rationale: The original pivot baseline (half-width max(3 bps, 0.5 x range + 0.6 x vol)), unchanged, as the reference.
- predicted: Sharpe -1.5; Negative: fills that trade through the quote are adverse-selected. Informed by my first full-sample run (-$27k at 0.5 bps fees); at 0.15 bps fees I expect roughly -$4k to -$6k over the evolve days.
- observed: Sharpe -0.863 (CI [-6.53, 5.08]), net $-2,426, max DD $-10,136, 24 days, DSR 0.03 over 12 trials
- by year: 2026 -0.86 ($-2,426)
- provenance: code bdf06e94bd53, data c89be615fffa, git 62fd3a2, proposer claude, trial 1

### A0002  parent None  [observed]
- edit: `{"fit": true, "policy": "skew", "test_days": 5, "train_days": 10}`
- rationale: Avellaneda-Stoikov-style quotes (width from volatility, centre leaning against inventory and toward order flow), with the 4 parameters re-fitted by grid search on the 10 days before each 5-day block: the inner loop.
- predicted: Sharpe -0.5; Less negative than the symmetric quotes because the fit can widen quotes, but still below zero: through fills are adverse by construction and 10 days is little to fit on.
- observed: Sharpe -5.861 (CI [-10.23, -1.1]), net $-11,321, max DD $-11,321, 24 days, DSR 0.0 over 12 trials
- by year: 2026 -5.86 ($-11,321)
- provenance: code bdf06e94bd53, data c89be615fffa, git 62fd3a2, proposer claude, trial 2

### A0005  parent A0001  [observed, regressed]
- edit: `{"params": {"a": 1.0, "b": 1.2}}`
- rationale: Double the width: fewer fills, each with twice the edge. Tests whether the loss is too-tight quoting or adverse selection that scales with width.
- predicted: Sharpe -0.5; Fills fall by more than half; per-fill edge doubles but the moves that trade through a wider quote are larger, so it stays negative.
- observed: Sharpe -3.792 (CI [-7.85, 0.28]), net $-5,532, max DD $-5,532, 24 days, DSR 0.001 over 15 trials
- by year: 2026 -3.79 ($-5,532)
- provenance: code 0ee050e2b815, data c89be615fffa, git 62fd3a2, proposer claude, trial 5

## RC5: Reversal, not adverse selection: at 1-minute resolution the trade-through fills that come during one-sided flow or fast markets are the profitable ones (liquidity provision earns the short-term reversal, larger when volatility is high, as in Nagel 2012). Filters that pull quotes in those minutes remove the edge rather than the losses; the loss of the symmetric quoter must come from elsewhere (intraday trends against inventory, end-of-day flattening).
Evidence: Round 1: order-flow pull A0003 -5.03 (touch fills also fell from +2.22 to -0.90), volatility stand-aside A0004 -1.88, double width A0005 -3.79, both filters A0006 -5.59, all against A0001 -0.86 on the same 24 days.

