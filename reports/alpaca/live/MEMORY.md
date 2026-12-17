# Alpaca live paper account: what changed and what it earned (retrospective) (evolve split and live history only)

Champion: none.  Evolve trials so far: 0.

## RC1: Inverted pairs convention: until 09-04 the hedge ratio, spread sign and RL action map were reversed, so entries bet on divergence and legs were mis-sized.
Evidence: commit 62fd3a2 diff; live log 'NVDA=2, AMD=12' (about $6k of AMD on a $5k account)

### L0001 live  parent None  [observed]
- edit: `{"pairs_bot": "10 default pairs at $250 a leg; hybrid signal (06-11); limit entries at mid (06-12); regime thresholds and multi-timeframe RL (06-13/15); z-score override (06-19); reversed convention"}`
- rationale: as recorded in the session logs and git history; no prediction was written at the time
- predicted: Sharpe None; none recorded at the time (retrospective entry)
- observed: Sharpe -2.15, net $-221, max DD $-382, 15 days
- provenance: code -, data data/live_sessions, git 3718e3c, e355178, proposer live history, trial None, live 2026-06-08..2026-06-25

### L0004 live  parent None  [observed]
- edit: `{"pairs_fix": "spread convention and RL action map fixed; 7-day max hold"}`
- rationale: as recorded in the session logs and git history; no prediction was written at the time
- predicted: Sharpe None; none recorded at the time (retrospective entry)
- observed: Sharpe -2.83, net $-47, max DD $-60, 38 days
- provenance: code -, data data/live_sessions, git 62fd3a2, proposer live history, trial None, live 2026-09-04..2026-10-30

## RC2: Untested sleeves: six sleeves went live on 06-26 without a backtest, and none can be backtested from the local data (it ends 2026-04-24 and covers 2 of 28 gap names, no sector ETFs, no VXX).
Evidence: daily_autorun.sh history; data/ inventory

### L0002 live  parent None  [observed]
- edit: `{"sleeves_on": "intraday scalp, order flow, gap fade, sector rotation, VXX mean reversion, factor model (signal only); selected pairs; news overlay on via .env; Friday flatten (06-30); 15:50 flatten of non-pair positions (07-13)"}`
- rationale: as recorded in the session logs and git history; no prediction was written at the time
- predicted: Sharpe None; none recorded at the time (retrospective entry)
- observed: Sharpe -1.49, net $-345, max DD $-787, 16 days
- provenance: code -, data data/live_sessions, git -, proposer live history, trial None, live 2026-06-26..2026-07-17

### L0003 live  parent None  [observed]
- edit: `{"sleeves_off": "intraday scalp and order flow switched off"}`
- rationale: as recorded in the session logs and git history; no prediction was written at the time
- predicted: Sharpe None; none recorded at the time (retrospective entry)
- observed: Sharpe -8.43, net $-212, max DD $-212, 31 days
- provenance: code -, data data/live_sessions, git -, proposer live history, trial None, live 2026-07-20..2026-09-03

## RC3: State drift between processes: the 15:50 flatten closes gap_fade positions without updating its state file, so later 'exits' open real reverse positions.
Evidence: 46 of 105 gap-name flatten closes mirror an earlier close of the same name; 672 'exit failed' lines

## RC4: Clock: ET is hard-coded as UTC-4 (monday_session.py:38); since 11-02 the session starts at 09:16 EST, stops at 15:00 and flattens sleeves at 14:50.
Evidence: session logs since 2026-11-02

### L0005 live  parent None  [observed]
- edit: `{"no_intended_change": "DST ends; the hard-coded UTC-4 shifts every session time by an hour"}`
- rationale: as recorded in the session logs and git history; no prediction was written at the time
- predicted: Sharpe None; none recorded at the time (retrospective entry)
- observed: Sharpe -0.5, net $-21, max DD $-131, 33 days
- provenance: code -, data data/live_sessions, git -, proposer live history, trial None, live 2026-11-02..2026-12-17

## RC5: Unverifiable reporting: no fills or order ids are logged; the daily PDFs report end-minus-open session P&L and miss overnight moves.
Evidence: sum of 102 PDFs -$522 vs the equity path -$846; 32 of 134 sessions lack a session_end

## RC6: Launch gating: sleeves start only after the synchronous RL pretrain and exit if the market is not yet open, so they silently skip days.
Evidence: gap_fade exited 'Market closed' on 70 of 122 days, vol_meanrev on 64 of 119

