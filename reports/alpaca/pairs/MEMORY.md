# Alpaca pairs research memory (daily replay of the live z-score rule) (evolve split and live history only)

Champion: A0001.  Evolve trials so far: 8.

Evaluator change (2026-12-17, v1): Definition, fixed before any run on real prices. Daily replay of the live z-score core (src/research/alpaca/pairs.py) on the 5 pairs with local data (JPM/BAC, AAPL/MSFT, XOM/CVX, KO/PEP, SPY/QQQ; 2021-04-26..2026-04-24; only JPM/BAC is also a live pair). Decisions on each close, fills at the next open, 2 bps per leg per trade (chosen before seeing any result; 0 and 5 bps and same-close fills reported alongside). Evolve 2022-04-26..2024-12-31, gate 2025-01-01..2026-04-24, no lockbox (the live period Jun-Dec 2026 has no local data). Score = Sharpe - 0.1 log10(1 + settings changed from live); a candidate must beat the champion by 0.10 and lead in at least half the years. Not modelled: the RL policy, minute polling, the trend exit, news overlay, account kill switch, volatility regime.

## Notes
- N1: A0001 baseline: 0 negative-beta entries and a maximum leg-2/leg-1 notional of 2.09 over 8 trades, so RC2 (beta sign) and RC3 (leg-2 cap) cannot move this replay on these 5 positively related pairs; not run as trials. They stay live-code fixes, argued from the code, not from backtest evidence.
- N2: Live selection file config/selected_pairs.json (generated 2026-06-26, before the 09-04 convention fix): estimated spread half-lives 32-19,879 days (JPM/BAC 1,137; NVDA/AMD 813; BA/LMT 3,928; IEF/SHY 19,879; only AMGN/GILD 32 and ADBE/CRM 70 under 100). With a Friday flatten, positions last at most 4 days, so the selected spreads cannot revert within a holding period (supports RC5). GOOGL/META was selected with beta -0.725, so the beta-sign bug (RC2) did apply to a live pair even though this replay's pairs never had a negative beta at entry.
- N3: Gate opened 2026-12-17 at the user's explicit request (reply 'yes all do this' to 'whether to run any gate'), for the current champion only. The proposer sees the result, so any later round must treat this gate period as used; a fresh holdout would be needed to test a new champion.

## RC1: The live rule's edge is unmeasured: no backtest of the rule as traded exists (run_pairs_backtest.py still uses the reversed convention fixed in 62fd3a2), and the live record mixes at least five rule versions.
Evidence: Live pairs P&L -$404 (Jun 8 - Dec 17, rebuilt from session logs) plus -$181 in the scalp period; the book has been flat since Nov 5.

### A0001 (champion)  parent None  [observed]
- edit: `{}`
- rationale: Baseline: the live z-score core as it trades since 09-04 (override entries at |z| >= 2, exit at 0.5, guardrails, Friday flatten), without the RL.
- predicted: Sharpe 0.0; Few trades (roughly 30-80 over 2.7 years, since the gate is open 8-23% of days), most closed by the Friday flatten before the spread reverts; net within +-$150 and a CI that spans zero by a wide margin.
- observed: Sharpe -0.486 (CI [-1.41, 0.7]), net $-16, max DD $-32, 675 days, DSR 0.2 over 1 trials
- by year: 2022 n/a ($+0), 2023 -0.08 ($-1), 2024 -1.78 ($-15)
- provenance: code 2a017d624359, data debab54fab3f, git 62fd3a2, proposer claude, trial 1

## RC2: Negative-beta sign: on a long the bot sells leg 2 whatever beta's sign, so a negative-beta window doubles the bet instead of hedging it.
Evidence: alpaca_paper.py _open_pair and _target_quantities use abs(hedge_ratio); audit 2026-12.

## RC3: Uncapped leg 2: qty2 = round(|beta| x qty1) has no notional cap, so a poorly fitted beta can make leg 2 many times leg 1.
Evidence: Before the 09-04 fix the log shows NVDA=2 / AMD=12, about $6k of AMD on a $5k account.

## RC4: Gate instability: the 252-day coint test decides entries and forces exits; it is open on only 8-23% of days per pair here and live reruns it every minute on a window that includes the live price.
Evidence: Daily p-value history for the 5 pairs (computed for the evaluator); alpaca_paper.py:870-889.

### A0004  parent A0001  [observed, regressed]
- edit: `{"gate_p": 1.0}`
- rationale: Does the cointegration gate add value? With it, gate-open and |z| >= 2 coincided on only 28 days, so the gate mostly blocks. Without it the rule trades every 2-sigma spread.
- predicted: Sharpe -0.4; Several times more trades (40-120); the extra ones are on spreads that are not cointegrated at the time and trend rather than revert; net -$40 to -$150.
- observed: Sharpe -0.93 (CI [-2.14, 0.33]), net $-153, max DD $-217, 675 days, DSR 0.005 over 4 trials
- by year: 2022 -1.50 ($-24), 2023 -0.22 ($-9), 2024 -1.34 ($-120)
- provenance: code 893994361d94, data debab54fab3f, git 62fd3a2, proposer claude, trial 4

### A0006  parent A0001  [observed, regressed]
- edit: `{"formation": 63}`
- rationale: Round 1 showed the daily refit makes 'gate open' and '|z| >= 2' nearly exclusive (28 days in 2.7 years): a stretched last point both raises |z| and weakens the coint test. Gatev et al. fit on a formation window and trade it with frozen statistics; here beta, mean, std and the gate are refit every 63 days.
- predicted: Sharpe -0.3; Several times more entries (30-80) because spreads can now drift to 2 sigma while the gate stays open; most still closed by the Friday flatten; diverging spreads keep the gross near zero or negative, net -$20 to -$100.
- observed: Sharpe -0.995 (CI [-2.36, 0.16]), net $-86, max DD $-110, 675 days, DSR 0.003 over 6 trials
- by year: 2022 -1.95 ($-25), 2023 -0.03 ($-1), 2024 -1.54 ($-60)
- provenance: code c683225dd3be, data debab54fab3f, git 62fd3a2, proposer claude, trial 6

### A0007  parent A0001  [observed, regressed]
- edit: `{"formation": 21}`
- rationale: The same split with monthly refits: closer to the live daily refit, so fewer stale fits but fewer entries.
- predicted: Sharpe -0.4; Between A0001 and the 63-day version in trades (15-50); net -$20 to -$80.
- observed: Sharpe -1.2 (CI [-2.37, -0.03]), net $-69, max DD $-88, 675 days, DSR 0.0 over 7 trials
- by year: 2022 +1.76 ($+2), 2023 -0.27 ($-8), 2024 -3.16 ($-63)
- provenance: code c683225dd3be, data debab54fab3f, git 62fd3a2, proposer claude, trial 7

## RC5: Exits cut trades short: the Friday flatten and the 7-day hold close positions before a spread with a multi-week half-life can revert.
Evidence: Friday 15:55 flatten since 06-30 and 7-day hold since 09-04 (live change list).

### A0003  parent A0001  [observed, regressed]
- edit: `{"friday_flatten": false, "max_hold_days": 30}`
- rationale: A0001 never exited on reversion: 5 of 8 trades were closed by the Friday flatten after 1.4 days on average. Holding up to 30 days lets the thesis play out.
- predicted: Sharpe 0.0; About the same 8-10 entries, held for weeks; some exits on reversion, others on the gate or the stop; net within +-$60 with a CI spanning zero.
- observed: Sharpe -1.023 (CI [-2.5, 0.94]), net $-61, max DD $-103, 675 days, DSR 0.004 over 3 trials
- by year: 2022 n/a ($+0), 2023 +0.67 ($+16), 2024 -2.86 ($-77)
- provenance: code 893994361d94, data debab54fab3f, git 62fd3a2, proposer claude, trial 3

### A0005  parent A0001  [observed, regressed]
- edit: `{"entry_z": 1.0, "friday_flatten": false, "max_hold_days": 30}`
- rationale: The textbook daily version: RL-band entries and enough holding time to revert. Tests whether the two edits interact.
- predicted: Sharpe -0.1; More trades than A0001 and longer holds; some reversion exits; net -$100 to +$50.
- observed: Sharpe -0.772 (CI [-2.17, 0.86]), net $-52, max DD $-103, 675 days, DSR 0.007 over 5 trials
- by year: 2022 +0.02 ($+0), 2023 +0.17 ($+5), 2024 -2.18 ($-57)
- provenance: code 893994361d94, data debab54fab3f, git 62fd3a2, proposer claude, trial 5

### A0008  parent A0001  [observed, regressed]
- edit: `{"formation": 63, "friday_flatten": false, "max_hold_days": 30}`
- rationale: Closest to Gatev et al.: frozen formation statistics and positions held until reversion (or 30 days), not cut every Friday.
- predicted: Sharpe -0.2; Fewer, longer trades than the 63-day version with the flatten, more reversion exits; large-cap pairs returns have decayed since the 2000s (Do and Faff), so still about zero before costs: net -$80 to +$40.
- observed: Sharpe -0.73 (CI [-2.14, 0.67]), net $-72, max DD $-130, 675 days, DSR 0.005 over 8 trials
- by year: 2022 -1.80 ($-23), 2023 +0.15 ($+6), 2024 -1.19 ($-54)
- provenance: code c683225dd3be, data debab54fab3f, git 62fd3a2, proposer claude, trial 8

## RC6: RL band: the RL may add entries for min_z <= |z| < 2 and veto exits; whether that band has value is unknown because the daily models were never archived.
Evidence: alpaca_paper.py _get_hybrid_signal; models/rl/*.meta.json hold metadata only.

### A0002  parent A0001  [observed, regressed]
- edit: `{"entry_z": 1.0}`
- rationale: The RL band: let every |z| >= 1 entry through (the RL's middle-regime min_z), as if the RL always said yes. A0001 traded 8 times, so the live book's activity must come from this band.
- predicted: Sharpe -0.3; Many more trades (roughly 60-150), still mostly closed by the Friday flatten or the gate before |z| < 0.5; costs of 2 bps per leg turn a near-zero gross negative, net -$50 to -$150.
- observed: Sharpe -0.681 (CI [-1.88, 0.55]), net $-34, max DD $-68, 675 days, DSR 0.047 over 2 trials
- by year: 2022 -0.25 ($-1), 2023 +0.20 ($+5), 2024 -2.63 ($-38)
- provenance: code 893994361d94, data debab54fab3f, git 62fd3a2, proposer claude, trial 2

