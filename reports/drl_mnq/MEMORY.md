# DRL-MNQ research memory (evolve split only)

Champion: A0016.  Evolve trials so far: 27.

Evaluator change (2026-12-14, v2): Round 1 compared A0003 (250 training days, scored from 2020-06-23) with attempts scored from 2019-08-29, which include the COVID crash. Every attempt is now scored from 2020-07-01 on the same days; train_days is capped at 250. Found after seeing round-1 results; the fix is about comparability, not about any attempt's number.

## Notes
- N1: Pre-ledger smoke runs on 2020 only, to time the trainer: linear Sharpe +0.57 (21.5 contracts/day), mlp -0.65 (42.8 contracts/day). Seen by the proposer before the baseline prediction. (counted as 2 trials)
- N2: Round 3 protocol, fixed before any round-3 result: every attempt uses ensemble=5 (positions averaged over 5 seeds; each seed's Sharpe is recorded too). The champion A0003 was one seed, so it is re-measured with ensemble=5 as the first candidate (A0012), and the other round-3 candidates are selected against that re-measurement, not against A0003's single-seed +0.62.
- N3: Calibration, fixed rule, not a trial: the ORB's own position filled at bar closes (the policy's execution model) scores Sharpe +0.65 ($+6,321) on 2020-07..2024 at 1 tick, +0.53 at 2 ticks; with stop-order fills at the range edge it scores +0.88. Copying the ORB therefore lands near +0.65 here. New inputs (data.ORB_FEATURES) match the backtest's trades on all 745 days of 2022-2024; base inputs unchanged (hash 504ddf3f8d562721).
- N4: Reproducibility check (2026-12-17): re-running A0003 after the ensemble and ORB-feature changes gave positions up to 0.016 away from the saved run, because the base inputs became a strided view of a wider array (same values, different floating-point summation order). subset_features now always returns contiguous arrays; A0003 then reproduces exactly (max diff 0). Rounds 1-4 all ran on contiguous inputs, so their results stand. Not a trial.
- N5: Gate opened 2026-12-17 at the user's explicit request (reply 'yes all do this' to 'whether to run any gate'), for the current champion only. The proposer sees the result, so any later round must treat this gate period as used; a fresh holdout would be needed to test a new champion.
- N6: Round 7 (A0023-A0025) ran on another machine (Linux, one thread per seed) without the IBKR bars, so the data hash differs; evolve prices are the same (the ORB benchmarks match to the dollar). Rounding alone moves results: A0016 with identical settings scored +0.58 originally, +0.51 here with four threads and +0.91 with one, although the code gives bit-identical positions to the December version on the same machine. Compare round 7 with the parents rerun here: A0016 +0.91, A0020 -0.76. Differences under about 0.4 are within this noise. Reruns of a recorded config, not trials.
- N7: A0025 (Deng et al.'s full network) collapsed in all five seeds: effective rank 1.1-1.5 of 20, so it ignores its inputs and holds one side all day on 66% of days. A0024 (Assignment 5 Q2 in full) lost money before costs, so it lost the signal, not just the impact bill; it changed six settings at once, so the cause is not isolated. No selection was run: the champion stays A0016.
- N8: A0016 rerun on Databento's minute bars (2026-12-30, data 2a820519faa2, one thread per seed): eight runs with config seeds 0-7 scored +0.13 to +0.37 on 2020-07..2024, mean +0.28, against +0.58 on record and +0.51 and +0.91 in earlier reruns. The new file is complete on 13 more days in this period, so every refit block moves. The mark written down before the runs (mean at least +0.4) was missed, and no run reached the recorded score: part of it was probably luck. At real one-second quotes from 2025-12-29 on, its trades cost 1.0 tick a side at the minute's end and 1.3 one second later, against 1 assumed. Reruns of a recorded config, not trials; nothing was selected. Per run: reports/drl_mnq/databento_rerun.csv, which also holds the gate period.
- N9: A0016 on years nothing here had used (2026-12-30; rule and marks committed first, 84a612f): NQ from 2011-07 to 2017-03, prices times 4.316 so that costs are the same share of the price as in the search years. Eight runs with config seeds 0-7: Sharpe +0.14 to +0.46, average of the runs +0.36 (95% -0.30 to +1.10), t 0.86, where 1.65 was needed: open. The ORB rule itself made +0.3 basis points a trade before costs in those years (t 0.28), so the policy's result does not come from copying it. Not a trial of a new config; these years are now used. Details: reports/futures_older_years/README.md.
- N10: Start dependence (2026-12-31). With warm_start, a policy keeps the character of its first 250 days for years. All attempts so far began on the same day and differ only in settings and seeds, so their scores share the luck of that day. Same recipe as A0016, begun 17 months later: the same position in about half of the minutes. Averaged over 31 starts on NQ since 2011 (reports/futures_ai_starts) the recipe is much weaker than its score here. New attempts should be scored over several starting days, and more seeds of one start are not independent evidence.

## RC1: Baseline: does a Moody-Saffell / Deng direct-RL policy (linear, recurrent, Sharpe objective, 45 one-minute lags plus momentum) have any edge on MNQ regular hours after commission and 1 tick of slippage?
Evidence: Deng et al. 2016 report gains on IF/silver/sugar futures with thin out-of-sample evidence (Assignment 5 review); the ORB on this contract earned Sharpe 0.73 to Jul 2026 and is now decaying

### A0001  parent None  [observed]
- edit: `{}`
- rationale: Round 0: the plain Moody-Saffell recurrent policy from the Assignment 5 review, trained on the trailing 60 days and refit every 10 days.
- predicted: Sharpe 0.0; Near zero, range -0.6 to +0.5. The 2020 smoke run (+0.57) is one high-volatility year; turnover near 20 contracts/day costs about $24/day, which should eat the gross in quieter years.
- observed: Sharpe -1.094 (CI [-1.99, -0.18]), net $-22,954, DSR 0.0 over 8 trials, shuffle p 0.7241, 13.55 contracts/day, max DD $-26,433
- by year: 2020 +0.73, 2021 -0.32, 2022 -1.45, 2023 -1.22, 2024 -1.92
- provenance: code 5efdab98c3b2, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 1

## RC2: Turnover: the policy trades about 12.5 contracts a day, so costs ($18.3k) swamp a gross that is near zero ($1.1k).
Evidence: A0001 evolve: gross +1,129, costs 18,301, in the market 94% of minutes

### A0002  parent A0001  [observed, neutral]
- edit: `{"cost_mult": 5.0}`
- rationale: Deng et al. trained with an inflated fee to stop churn. Five times the real cost in training should cut turnover sharply.
- predicted: Sharpe -0.35; Turnover falls by more than half, so the loss shrinks, but the gross is near zero so the net stays negative.
- observed: Sharpe -1.078 (CI [-1.92, -0.25]), net $-23,695, DSR 0.0 over 8 trials, shuffle p 0.981, 2.09 contracts/day, max DD $-26,975
- by year: 2020 -0.35, 2021 +0.22, 2022 -1.00, 2023 -2.73, 2024 -1.17
- provenance: code 5efdab98c3b2, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 2

### A0005  parent A0001  [observed, improved]
- edit: `{"cell": "aimspeed", "gbar": 0.1}`
- rationale: Assignment 5's aim and speed heads: closing at most 10% of the gap per minute should smooth the path and trade less.
- predicted: Sharpe -0.4; Fewer contracts per day, but rounding to whole contracts limits the smoothing; still negative.
- observed: Sharpe -0.423 (CI [-1.19, 0.37]), net $-6,611, DSR 0.0 over 8 trials, shuffle p 0.3668, 5.64 contracts/day, max DD $-11,814
- by year: 2020 -1.01, 2021 -0.14, 2022 -0.96, 2023 -1.54, 2024 +1.19
- provenance: code 5efdab98c3b2, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 5

### A0010  parent A0003  [observed, regressed]
- edit: `{"cell": "aimspeed", "gbar": 0.1}`
- rationale: The aim and speed heads cut contracts by 60% on the 60-day policy (A0005 vs A0001); apply them to the champion.
- predicted: Sharpe 0.5; Fewer contracts (from 4.4 to about 2.5 a day) and similar gross.
- observed: Sharpe -1.175 (CI [-1.95, -0.33]), net $-18,378, DSR 0.0 over 12 trials, shuffle p 0.954, 4.9 contracts/day, max DD $-21,445
- by year: 2020 -0.17, 2021 +0.79, 2022 -2.11, 2023 -2.49, 2024 -1.01
- provenance: code 3d3b6c92f664, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 10

### A0014  parent A0011  [observed, regressed]
- edit: `{"cost_mult": 2.0, "ensemble": 5}`
- rationale: A0011 paid $13.4k in costs on $27.2k gross at 10.8 contracts a day; twice the cost in training should trim the churn without the all-day bias that 5x caused (A0002).
- predicted: Sharpe 0.45; Fewer contracts (about 6 a day), similar gross, slightly better net than the ensemble of A0011.
- observed: Sharpe 0.409 (CI [-0.43, 1.24]), net $8,041, DSR 0.005 over 16 trials, shuffle p 0.025, 4.15 contracts/day, max DD $-4,112
- each seed alone: [0.535, 0.108, 0.031, 0.747, 0.421]
- by year: 2020 +1.62, 2021 +1.31, 2022 -0.18, 2023 +0.63, 2024 -0.17
- provenance: code 5769930e1563, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 14

## RC3: Overfitting: 60 training days and 56 inputs let the policy fit noise; in-sample daily Sharpe 0.05-0.6 (1-9 annualised) against negative out-of-sample.
Evidence: A0001 in-sample log vs evolve Sharpe -0.74, shuffle p 0.46

### A0003  parent A0001  [observed, improved]
- edit: `{"test_days": 20, "train_days": 250}`
- rationale: A year of training days averages over more regimes and leaves less room to fit noise.
- predicted: Sharpe -0.3; Smoother, smaller positions; still negative because turnover is unchanged.
- observed: Sharpe 0.617 (CI [-0.24, 1.47]), net $9,488, DSR 0.158 over 8 trials, shuffle p 0.035, 4.41 contracts/day, max DD $-4,741
- by year: 2020 +1.43, 2021 +1.02, 2022 +1.52, 2023 -0.43, 2024 +1.18
- provenance: code 5efdab98c3b2, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 3

### A0004  parent A0001  [observed, improved]
- edit: `{"features": ["mom15m", "mom60m", "mom180m", "since_open", "prior1d", "prior3d", "prior10d", "rv_today", "tod", "tod2", "first30"]}`
- rationale: Drop the 45 raw one-minute lags, which are mostly noise, and keep the 11 slower momentum and context inputs.
- predicted: Sharpe -0.3; Fewer, slower inputs mean fewer flips; net still negative.
- observed: Sharpe -0.786 (CI [-1.58, -0.02]), net $-16,726, DSR 0.0 over 8 trials, shuffle p 0.928, 2.58 contracts/day, max DD $-21,874
- by year: 2020 +0.31, 2021 -0.48, 2022 -0.45, 2023 -2.17, 2024 -0.75
- provenance: code 5efdab98c3b2, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 4

### A0009  parent A0003  [observed, regressed]
- edit: `{"train_days": 120}`
- rationale: A dose check on the window: halfway between A0001 (60) and A0003 (250).
- predicted: Sharpe 0.1; Between A0001 and A0003, if the window length is the cause.
- observed: Sharpe 0.216 (CI [-0.72, 1.12]), net $3,877, DSR 0.003 over 11 trials, shuffle p 0.0125, 13.13 contracts/day, max DD $-8,054
- by year: 2020 -0.85, 2021 -1.40, 2022 +0.81, 2023 -0.51, 2024 +1.25
- provenance: code 3d3b6c92f664, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 9

## RC4: Representation: a linear map of raw lags cannot express the nonlinear rules (breakouts, regime) that the ORB exploits.
Evidence: ORB Sharpe +0.91 on the same days, so there is structure the linear policy misses

### A0006  parent A0001  [observed, regressed]
- edit: `{"arch": "fuzzy", "hidden": [32, 32]}`
- rationale: FDDR's fuzzy layer plus a small deep network, as in Deng et al., to test whether more capacity finds structure.
- predicted: Sharpe -0.9; Worse: more capacity on 60 days fits more noise and trades more (the 2020 MLP smoke run did).
- observed: Sharpe -2.44 (CI [-3.37, -1.47]), net $-52,489, DSR 0.0 over 8 trials, shuffle p 0.1819, 43.11 contracts/day, max DD $-56,431
- by year: 2020 -1.61, 2021 -3.89, 2022 -3.10, 2023 -4.28, 2024 +0.28
- provenance: code 5efdab98c3b2, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 6

### A0011  parent A0003  [observed, neutral]
- edit: `{"objective": "tp"}`
- rationale: The Sharpe objective may be what keeps the policy flat in quiet years; total profit, as in Deng et al., trades in more of them.
- predicted: Sharpe 0.2; More days traded, more noise; lower Sharpe than A0003.
- observed: Sharpe 0.673 (CI [-0.13, 1.5]), net $13,740, DSR 0.036 over 13 trials, shuffle p 0.0015, 10.79 contracts/day, max DD $-5,952
- by year: 2020 +2.58, 2021 +0.84, 2022 -0.41, 2023 +0.58, 2024 +1.40
- provenance: code 3d3b6c92f664, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 11

## RC5: Fragility: the champion's evolve profit may be luck. 92% of its net comes from its 10 best days; it sat flat on 98% of days in 2020-21 and only traded in 2022-24.
Evidence: A0003 evolve daily: top-10-day share 0.92, net without them +755; days traded 1% (2020), 2% (2021), 69% (2022), 100% (2023-24)

### A0007  parent A0003  [observed, regressed]
- edit: `{"seed": 1}`
- rationale: Regression-risk check: the same config with different initial weights. If the result is seed luck, this will not reproduce it.
- predicted: Sharpe 0.25; Regression toward zero; a result below 0 would mean A0003 was seed luck.
- observed: Sharpe -0.045 (CI [-0.89, 0.8]), net $-927, DSR 0.001 over 9 trials, shuffle p 0.1844, 7.78 contracts/day, max DD $-10,499
- by year: 2020 +0.75, 2021 +0.03, 2022 -1.09, 2023 +0.73, 2024 +0.37
- provenance: code 3d3b6c92f664, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 7

### A0008  parent A0003  [observed, regressed]
- edit: `{"test_days": 10}`
- rationale: Ablation: A0003 changed two things. Keep the 250-day window and refit every 10 days, as A0001 did, to isolate the window length.
- predicted: Sharpe 0.5; Refitting more often should change little; if so, the window length carries the effect.
- observed: Sharpe 0.142 (CI [-0.75, 1.02]), net $2,292, DSR 0.002 over 10 trials, shuffle p 0.2259, 3.65 contracts/day, max DD $-6,929
- by year: 2020 +1.43, 2021 -0.94, 2022 +1.12, 2023 -1.13, 2024 +0.44
- provenance: code 3d3b6c92f664, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 8

## RC6: Seed noise: the same config scores 0.66 Sharpe apart on two seeds (A0003 +0.62, A0007 -0.04), as large as any edit's effect, so single-seed rankings are mostly noise.
Evidence: A0003 vs A0007 (identical but for seed); A0011 vs A0003 differ by 0.05

### A0012  parent A0003  [observed, regressed]
- edit: `{"ensemble": 5}`
- rationale: Re-measure the champion: average 5 seeds, so the result reflects the config rather than one draw.
- predicted: Sharpe 0.25; Near the mean of its two single seeds (+0.62, -0.04); seed spread about 0.6.
- observed: Sharpe 0.233 (CI [-0.62, 1.07]), net $3,282, DSR 0.002 over 14 trials, shuffle p 0.082, 6.5 contracts/day, max DD $-5,531
- each seed alone: [0.691, -0.551, 0.581, 0.707, 0.523]
- by year: 2020 -0.44, 2021 +0.18, 2022 +0.24, 2023 -0.91, 2024 +1.38
- provenance: code 5769930e1563, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 12

### A0013  parent A0011  [observed, regressed]
- edit: `{"ensemble": 5}`
- rationale: The best single-seed result (total-profit objective) re-measured over 5 seeds; it had the lowest shuffle p (0.0015) of any attempt.
- predicted: Sharpe 0.4; Lower than +0.67 (selection luck) but positive; averaging also cuts contracts per day.
- observed: Sharpe 0.314 (CI [-0.56, 1.16]), net $6,116, DSR 0.003 over 15 trials, shuffle p 0.0105, 11.5 contracts/day, max DD $-5,904
- each seed alone: [0.386, 0.036, 0.308, 0.041, 0.475]
- by year: 2020 +2.01, 2021 +0.33, 2022 +0.01, 2023 +0.57, 2024 -0.13
- provenance: code 5769930e1563, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 13

### A0015  parent A0001  [observed, improved]
- edit: `{"ensemble": 5}`
- rationale: Does averaging seeds rescue the 60-day window, or is the short window bad whatever the seed?
- predicted: Sharpe -0.7; Still clearly negative: the 60-day policy overfits, and averaging overfit seeds mostly averages noise.
- observed: Sharpe -0.356 (CI [-1.17, 0.4]), net $-5,954, DSR 0.0 over 17 trials, shuffle p 0.085, 12.14 contracts/day, max DD $-12,982
- each seed alone: [-1.094, -0.855, 0.114, 0.612, -0.208]
- by year: 2020 -0.11, 2021 +0.11, 2022 -1.17, 2023 -1.03, 2024 +0.86
- provenance: code 5769930e1563, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 15

## RC7: Missing structure: the only robust edge on this contract is the opening-range breakout (ORB, Sharpe +0.88, best 10 days 29% of net), but the policy cannot see the opening range, so it has to rediscover it from raw lags.
Evidence: A0014 +0.41 with 111% of net from its best 10 days; its daily P&L correlates 0.11 with the ORB

### A0016 (champion)  parent A0014  [observed, improved]
- edit: `{"extra_features": ["or_formed", "or_width", "dist_orh", "dist_orl", "orb_side", "orb_pos"]}`
- rationale: Give the champion the opening-range state and the ORB's live position, so it can learn when to follow, skip or size the breakout instead of rediscovering it.
- predicted: Sharpe 0.55; Leans on orb_pos; lands between A0014 (+0.41) and the ORB filled at closes (+0.65); best-10-day share falls well below 100%.
- observed: Sharpe 0.579 (CI [-0.32, 1.43]), net $11,369, DSR 0.017 over 18 trials, shuffle p 0.0285, 4.02 contracts/day, max DD $-5,189
- each seed alone: [1.05, 0.826, 0.219, 0.774, 0.253]
- by year: 2020 +2.21, 2021 +1.24, 2022 +0.58, 2023 -0.01, 2024 -0.03
- provenance: code f58cdfd7944d, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 16

### A0017  parent A0014  [observed, neutral]
- edit: `{"extra_features": ["or_formed", "or_width", "dist_orh", "dist_orl", "orb_side", "orb_pos"], "features": ["mom15m", "mom60m", "mom180m", "since_open", "prior1d", "prior3d", "prior10d", "rv_today", "tod", "tod2", "first30"]}`
- rationale: Same, but drop the 45 one-minute lags so the slower context and the ORB state carry the decision.
- predicted: Sharpe 0.6; Fewer noisy inputs, fewer contracts; closest to the ORB filled at closes.
- observed: Sharpe 0.362 (CI [-0.48, 1.17]), net $7,272, DSR 0.004 over 19 trials, shuffle p 0.0835, 3.01 contracts/day, max DD $-6,715
- each seed alone: [0.588, 0.238, 0.21, 0.161, -0.135]
- by year: 2020 +1.56, 2021 -0.15, 2022 +0.21, 2023 +1.58, 2024 -0.42
- provenance: code f58cdfd7944d, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 17

### A0018  parent A0014  [observed, neutral]
- edit: `{"cost_mult": 4.0, "extra_features": ["or_formed", "or_width", "dist_orh", "dist_orl", "orb_side", "orb_pos"]}`
- rationale: With the ORB state available, a higher training cost should push the policy toward the ORB's low turnover (about 2 contracts a day) rather than into an all-day bias.
- predicted: Sharpe 0.5; Contracts per day near 2-3; Sharpe similar to the first candidate, lower costs.
- observed: Sharpe 0.358 (CI [-0.52, 1.22]), net $7,218, DSR 0.004 over 20 trials, shuffle p 0.1134, 2.54 contracts/day, max DD $-7,499
- each seed alone: [0.381, 0.08, -0.313, 0.594, 0.057]
- by year: 2020 +0.98, 2021 +0.23, 2022 -0.24, 2023 +1.37, 2024 +0.24
- provenance: code f58cdfd7944d, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 18

## RC8: Memory: each refit re-derives short minute-level price patterns from 45 raw lags; an explicit pattern memory (Engram-style hashed N-gram lookup, arXiv 2601.07372) might store pattern-to-position biases with less fitting.
Evidence: A0001's lag-based policy showed no day-specific skill (shuffle p 0.72); Engram reports LLM gains from O(1) N-gram lookup

### A0019  parent A0016  [observed, regressed]
- edit: `{"engram": true}`
- rationale: Add Engram conditional memory to the champion: 2-, 3- and 4-grams of 5-level minute moves, 2 hash heads each, 256-row tables, 4-dim embeddings, context-gated into the position signal.
- predicted: Sharpe 0.45; Slightly worse than A0016 (+0.58): minute-move patterns carry little beyond the lags already present, and the memory adds ~8k parameters per seed to fit.
- observed: Sharpe -4.176 (CI [-5.08, -3.28]), net $-78,260, DSR 0.0 over 21 trials, shuffle p 0.0075, 80.17 contracts/day, max DD $-78,528
- each seed alone: [-4.58, -4.567, -4.257, -4.265, -4.658]
- by year: 2020 -4.47, 2021 -3.68, 2022 -3.55, 2023 -5.95, 2024 -4.13
- provenance: code 2278205e21ff, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 19

### A0022  parent A0019  [observed, improved]
- edit: `{"cost_mult": 5.0}`
- rationale: A0019 (Engram) had day-specific skill before costs (gross +$21.5k, shuffle p 0.0075) but traded 80 contracts a day. Five times the real cost in training (Deng et al.'s device, here on top of the champion's 2x) targets the churn without removing the memory.
- predicted: Sharpe 0.1; Turnover falls to roughly 10 contracts a day and most of the gross goes with it: near zero, below the champion A0016 (+0.58).
- observed: Sharpe -0.878 (CI [-1.72, -0.03]), net $-17,396, DSR 0.0 over 24 trials, shuffle p 0.007, 30.19 contracts/day, max DD $-22,206
- each seed alone: [-0.701, -0.714, -0.811, -0.988, -1.396]
- by year: 2020 +0.40, 2021 -1.95, 2022 +0.27, 2023 -1.82, 2024 -1.35
- provenance: code 2278205e21ff, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 22

## RC9: Collapse: neural policies may collapse to a near-constant representation or a one-way position (SADL, arXiv 2611.21596, reports collapse in half of seeds for JEPA encoders).
Evidence: A0002 sat in the market 99.8% of minutes; the fuzzy network A0006 was the worst attempt (-2.44)

### A0020  parent A0016  [observed, regressed]
- edit: `{"arch": "mlp", "hidden": [32, 32]}`
- rationale: Control for the SADL test: the champion's setup with a two-layer neural extractor instead of a linear one, with the collapse check recorded.
- predicted: Sharpe 0.25; Worse than the linear champion, as every neural variant so far; some refits may show a low-rank encoder.
- observed: Sharpe -0.906 (CI [-1.75, -0.11]), net $-18,103, DSR 0.0 over 22 trials, shuffle p 0.005, 32.91 contracts/day, max DD $-20,778
- each seed alone: [-0.909, -1.391, -1.367, -1.301, -1.012]
- encoder collapse check: {'collapsed_refit_share_by_seed': [0.0, 0.0, 0.0, 0.0, 0.0], 'collapsed_seeds': 0, 'median_erank_by_seed': [5.7, 5.54, 6.68, 6.44, 5.26]}
- by year: 2020 +0.19, 2021 -1.03, 2022 -0.48, 2023 -1.71, 2024 -1.19
- provenance: code 2278205e21ff, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 20

### A0021  parent A0016  [observed, regressed]
- edit: `{"arch": "mlp", "hidden": [32, 32], "sadl": 0.1}`
- rationale: The control plus the SADL-style conditional constraint: penalise the encoder only when its effective rank falls under 8 of 32 dimensions.
- predicted: Sharpe 0.3; Fewer collapsed refits than the control and a similar or slightly better Sharpe. If the control never collapses, the constraint never fires and the result equals the control exactly.
- observed: Sharpe -0.921 (CI [-1.75, -0.1]), net $-18,472, DSR 0.0 over 23 trials, shuffle p 0.0045, 33.04 contracts/day, max DD $-20,576
- each seed alone: [-0.964, -1.306, -1.627, -1.353, -0.982]
- encoder collapse check: {'collapsed_refit_share_by_seed': [0.0, 0.0, 0.0, 0.0, 0.0], 'collapsed_seeds': 0, 'median_erank_by_seed': [7.06, 6.93, 8.0, 7.76, 7.04]}
- by year: 2020 +0.19, 2021 -1.17, 2022 -0.46, 2023 -1.82, 2024 -1.06
- provenance: code 2278205e21ff, data 0a4a7f0c2bff, git 62fd3a2, proposer claude, trial 21

## RC10: Untested network: the full network of Deng et al. was never tried. A0006 used two layers of 32 on 60 days, without pre-training, task-aware training or a validation pick.
Evidence: A0006 -2.44 (one seed); A0020, a two-layer network on the champion's setup, -0.91 over five seeds

### A0025  parent A0020  [observed, improved]
- edit: `{"activation": "sigmoid", "arch": "fuzzy", "hidden": [128, 128, 128, 20], "pretrain": true, "restarts": 5, "task_aware": 1.0, "val_days": 50}`
- rationale: The full network of Deng et al.: k-means fuzzy layer, four sigmoid layers started as autoencoders, task-aware training, and the best of five restarts on a validation block. A0020 is the same setup with a small network.
- predicted: Sharpe -0.6; Pre-training and the validation pick help a little, but every neural variant so far overfit and overtraded; still below the linear champion.
- observed: Sharpe -0.693 (CI [-1.52, 0.14]), net $-12,728, DSR 0.0 over 27 trials, shuffle p 0.9365, 1.32 contracts/day, max DD $-17,782
- each seed alone: [-0.278, -0.367, -0.698, -0.485, -0.528]
- encoder collapse check: {'collapsed_refit_share_by_seed': [1.0, 1.0, 1.0, 1.0, 1.0], 'collapsed_seeds': 5, 'median_erank_by_seed': [1.15, 1.46, 1.08, 1.3, 1.24]}
- by year: 2020 +0.10, 2021 +1.04, 2022 -0.96, 2023 -2.35, 2024 -1.38
- provenance: code 251cbc7f8d05, data f9a00c1d76e8, git cd73eed, proposer claude, trial 25

## RC11: Size: every attempt trades one contract, so nothing shows whether the policy survives temporary impact or learns to trade more slowly when liquidity is thin (Assignment 5, Q2).
Evidence: The evaluator charged only commission and slippage; A0016 grosses $3.67 per contract traded

### A0023  parent A0016  [observed, neutral]
- edit: `{"contracts": 25}`
- rationale: Control: the champion at 25 contracts, trained without knowing about impact but charged for it.
- predicted: Sharpe 0.0; At about 3,000 contracts a minute the formula charges roughly $2.50 a contract, which eats most of the $3.67 gross per contract.
- observed: Sharpe 0.541 (CI [-0.29, 1.34]), net $247,361, DSR 0.0 over 25 trials, shuffle p 0.0045, 106.62 contracts/day, max DD $-121,933
- each seed alone: [0.33, 0.276, 0.294, 0.379, -0.008]
- by year: 2020 +1.83, 2021 +1.06, 2022 +0.73, 2023 +0.14, 2024 -0.28
- provenance: code 251cbc7f8d05, data f9a00c1d76e8, git cd73eed, proposer claude, trial 23

### A0024  parent A0016  [observed, regressed]
- edit: `{"cell": "aimspeed", "contracts": 25, "impact_eta0": 2.8, "impact_range": 0.5, "liquidity": true, "max_participation": 0.02, "speed_feedback": true}`
- rationale: Assignment 5, Q2 in full: impact in the reward, random impact scenarios, liquidity inputs, aim and speed heads and a participation cap, at the same 25 contracts.
- predicted: Sharpe 0.2; Beats the control by trading less and more slowly; below the one-contract champion because the aim and speed heads hurt it in A0010.
- observed: Sharpe -1.118 (CI [-1.88, -0.3]), net $-344,337, DSR 0.0 over 26 trials, shuffle p 0.7296, 110.98 contracts/day, max DD $-398,120
- each seed alone: [-1.78, -0.612, -1.789, -0.963, -0.987]
- by year: 2020 +1.20, 2021 -1.14, 2022 -1.46, 2023 -1.69, 2024 -1.45
- provenance: code 251cbc7f8d05, data f9a00c1d76e8, git cd73eed, proposer claude, trial 24

