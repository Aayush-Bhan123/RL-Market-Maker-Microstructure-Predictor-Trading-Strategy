# Self-improving direct-RL loop for MNQ (research only)

This loop places no orders. It combines three sources:

| Source | What it supplies | Where |
|---|---|---|
| Assignment 5 (Deng et al. 2016 FDDR review, aim/speed extension) | The trader: recurrent direct-RL policy, reward `delta_{t-1} r_t - c abs(delta_t - delta_{t-1})`, truncated BPTT with tau = 2, walk-forward retraining, fuzzy layer, aim and speed heads | `model.py`, `train.py` |
| Self-Improvement Memory (Yu et al. 2026, arXiv 2611.18856) | The research memory: edits grouped by root cause, each with its rationale, a prediction written before the run, the observed result and its provenance. Regressions are kept. Proposers see the whole memory. | `ledger.py`, `reports/drl_mnq/ledger.jsonl` |
| Recursive self-improvement survey (arXiv 2607.07663) | The guard rails: an executable evaluator the optimizer cannot edit; held-out splits; every trial counted; a human on the loop for promotion. Each rail targets a failure mode the survey names (self-confirming loops, Goodhart, scientific amnesia). | `evaluate.py`, splits in `ledger.py`, `scripts/research/drl_mnq_loop.py` |

## The two loops

- **Inner loop (learns on its own).** The policy's weights are refit on the last
  `train_days` sessions, it trades the next `test_days` out of sample, and it
  rolls forward. That is how it would run live: refit each weekend on the newest bars.
- **Outer loop (research, human on the loop).** A proposer changes the training
  `Config`: architecture, inputs, objective, training cost or window. Claude
  in a session, you, or a script can act as proposer. Each change runs on the
  evolve split only and is judged by a fixed rule, and the result goes in the
  ledger even when it makes things worse. `memory` prints what the proposer is
  allowed to read.

## Options added during the loop

- **`ensemble: 5`**: the position is the average of 5 independently trained seeds, which run in parallel processes. Each seed's own Sharpe is recorded as `member_sharpes`. This was added after A0003 and A0007, identical except for the seed, scored 0.66 apart.
- **`extra_features: data.ORB_FEATURES`**: six inputs from the opening-range breakout state (range formed, width, distance to the range high and low, first-break side, the ORB's live position). They match the backtest's trades exactly on 2022-2024. The base 56 inputs are unchanged.
- **`orb_at_close` benchmark**: the ORB's own position filled at bar closes, like the policy. It scores +0.65 on evolve, against +0.88 with stop orders at the range edge.

## Assignment 5 in full (round 7, run 2026-12-30)

| Attempt | Sharpe, Jul 2020 to Dec 2024 | Parent rerun on the same machine |
|---|---|---|
| A0025, Deng et al.'s full network | -0.69; collapsed in all five seeds | A0020, small network: -0.76 |
| A0023, champion at 25 contracts, charged for impact | +0.54 | A0016 at one contract: +0.91 |
| A0024, the full Q2 design at 25 contracts | -1.12; loses before costs too | A0023: +0.54 |

None replaces the champion. Rounding differences between machines and thread counts moved the
champion's own score between +0.51 and +0.91, so differences under about 0.4 mean little.

All of it is off by default, and settings without it give the same results as before.

| Piece | Settings | Notes |
|---|---|---|
| Deng et al.'s full network | `arch: fuzzy`, `hidden: [128,128,128,20]`, `activation: sigmoid`, `pretrain`, `task_aware`, `val_days` | k-means start for the fuzzy layer, autoencoder start for each deep layer, best restart picked on a validation block. Task-aware training is done as deep supervision: an extra readout on each hidden layer, trained on the same objective |
| Temporary impact (Q2) | `contracts`, `impact_eta0`, `impact_beta`, `impact_range`, `impact_theta` | In the training reward, with a random scenario each epoch if asked |
| Liquidity (Q2) | `liquidity`, `speed_feedback`, `max_participation` | Six inputs from volume, range and volatility that skip the deep layers. No spread, depth or imbalance: the bars come from trades only |
| Liquidation (Q3) | `src/research/liquidation.py` | Separate module; tested on stock bars by `scripts/research/liquidation_test.py` |

Above one contract the **evaluator** charges impact too, with fixed constants that a setting cannot
change. They restate the stock estimates of Almgren et al. (2005) and are not calibrated to MNQ, so
treat results at size as a rough guide. One contract is scored exactly as before.

`reports/drl_mnq/proposals/round7.json` holds the three attempts with the predictions made before the run.

## Splits

| Split | Days | Who sees results |
|---|---|---|
| evolve | 2019-06 to 2024-12 | the proposer |
| gate | 2025-01 to 2026-07-24 | the human only; run to promote a champion; every run counted |
| lockbox | 2026-07-27 onward (IBKR data and every new day) | the human, who opens it with `--human-ok`; each opening uses up its days |

## The evaluator (fixed)

- **Positions:** rounded to {-1, 0, +1} contracts, flat at 15:45.
- **Costs:** $0.62 commission plus 1 tick per side; a pessimistic run uses 2 ticks.
- **Statistics:** Sharpe with a stationary-bootstrap CI, PSR, deflated Sharpe over all trials on the split, and a day-shuffle test.
- **Comparisons on the same days:** the ORB, and a long-only position from 09:30 to 15:45.

## Selection and promotion rules (fixed before any result)

- **Champion.** A candidate becomes champion if its complexity-penalised evolve Sharpe beats the current champion's by 0.10, and it is ahead in at least half the evolve years.
- **Paper trading.** Needs:
  - a gate DSR of 0.95 or more;
  - a gate Sharpe above 0 at pessimistic cost;
  - a beat over the ORB on the same days;
  - your decision.

  Live money is a separate decision.

## Status (2026-12-31): A0016 is finished

A warm-started policy keeps the character of its first 250 days for years, and every attempt here began on
the same day. Begun on 31 days since 2011, A0016 makes 2.3% a year on average with a t of 1.07
([reports/futures_ai_starts](../../../reports/futures_ai_starts/README.md)); on three other index futures
it loses money ([reports/futures_ai_other_markets](../../../reports/futures_ai_other_markets/README.md)).
Score new attempts over several starting days.

## Status before that (2026-12-17)

- **Evolve:** 27 trials (three added on 2026-12-30). The champion is A0016 (linear, ORB features, five seeds), Sharpe +0.58. The ORB on the same days scores +0.88.
- **Gate:** opened once for A0016, at the user's request, after the last round. On 382 sessions it scored Sharpe +0.88 (+$10,244), against +0.34 for the ORB, with a pessimistic Sharpe of +0.79.
  - It fails the paper-trading bar: DSR 0.87 < 0.95.
  - 2025 was +1.79 and 2026 to July was -0.60.
  - Not promoted.
- **Lockbox:** closed; it is reserved for a candidate that passes the gate.
- **Engram and SADL:** tested in rounds 5–6 (A0019–A0022). See `reports/drl_mnq/MEMORY.md`.

## Commands

```
python scripts/research/drl_mnq_loop.py status
python scripts/research/drl_mnq_loop.py memory
python scripts/research/drl_mnq_loop.py root-cause --hypothesis "..." --evidence "..."
python scripts/research/drl_mnq_loop.py try --root-cause RC2 --parent A0001 --set cost_mult=5 \
    --rationale "..." --predict-sharpe -0.3 --predict "..."
python scripts/research/drl_mnq_loop.py batch reports/drl_mnq/proposals/round1.json
python scripts/research/drl_mnq_loop.py batch reports/drl_mnq/proposals/round7.json --no-select
python scripts/research/drl_mnq_loop.py capacity --id A0016   # the same trades at larger sizes
python scripts/research/drl_mnq_loop.py gate --id A000N
python scripts/research/drl_mnq_loop.py lockbox --id A000N --human-ok
```

Tests: `pytest tests/test_drl_mnq.py`. They cover:
- no lookahead in features;
- no training on traded days;
- P&L arithmetic;
- the BPTT shortcut matching the exact path;
- the ledger's rules.
