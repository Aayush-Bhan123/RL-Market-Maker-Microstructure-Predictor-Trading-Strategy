# Plan: automating the bot's operations and research with agents

Draft of 2026-12-20. Phase 1 was built on 2026-12-24; phases 2-4 are not built. The open
decisions are listed at the end.

## Principle

- **Trading stays deterministic.** No language model places orders or sits in the order path. The
  autorun, the pairs bot and the side strategies keep running as plain code under launchd.
- **Agents watch, investigate, research and propose.** You approve anything that changes what
  trades: code merged into main, the pair list, promotions, real money.
- **Use the simplest tool for each job.** Use a script where fixed rules are enough, and one model
  call to turn a digest into a readable brief. Use an agent only for open-ended work, such as
  investigating an incident, writing a fix with tests, or running research.

## What gets automated

| # | Job | Done by hand until now | Automation | Kind | When | Your gate |
|---|-----|------------------------|-----------|------|------|-----------|
| 1 | Pre-market check | checked logs by hand | Script: Alpaca clock and calendar, account reachable, main checked out and clean, tests pass, disk space | script | 09:05 ET weekdays | none; alert on failure |
| 2 | Daily review | read logs, worked out P&L | Script digests the day's logs into a short JSON summary (P&L, trades, errors, gate results, flattens, invariant checks); one model call writes the brief | script + 1 call | 16:15 ET | none |
| 3 | Incident investigation and fix | log forensics, then fix and tests (9 fixes in Dec) | Agent works in a separate git worktree on an `agent/` branch: reproduces from logs, writes a failing test, fixes, runs the full suite, writes a summary | agent | when job 2 flags an anomaly | merge to main |
| 4 | Weekly pair refresh | done by hand on 2026-12-20 | `scan_universe.py --dry-run` (now filters out untradeable pairs) writes a proposal diffed against the current list; one command applies it | script (+1 call for a note) | Sat 10:00 ET | approve the write |
| 5 | Research loops | MNQ and Alpaca loops run by hand | Agent runs the existing loops within a budget, updates the ledger, proposes the next trials | agent | weekends | gate runs and promotion |
| 6 | Monthly report | by hand | Agent drafts the month's P&L summary and research notes | agent | 1st of the month | you edit |

**Not automated, by design:** real-money trading, pushing to GitHub, installing launchd jobs, IBKR
or CME data decisions, opening the MNQ lockbox, and running promotion gates.

## Checks for the daily review (each one comes from a bug found this month)

- The session logs a `Trading day:` line from the calendar, not the weekday-hours fallback.
- The log has session_start, market_open and session_end, with no Python traceback and no run of
  cycle errors.
- The session ran within that day's open and close. Before dd8437b it started early and stopped an
  hour early.
- No pair holds only one leg, and leg sizes match the hedge ratio. Before e8ebc27 the bot made 306
  mismatch closes against 123 entries.
- The book is flat before every weekend and holiday, and no sleeve position survives the close.
- The gap-fade state file matches broker positions.
- Each pair's cointegration test is logged exactly once a day.
- Every side-strategy log is non-empty and shows the strategy waited for the open.
- The change in equity matches realised trade P&L, within fees.

## Platform

**Recommended: Claude Managed Agents with a self-hosted sandbox on the Mac.**

- Anthropic runs the agent loop and the schedules (cron in America/New_York).
- The agent's tools (shell, files) run on your Mac. A worker process on the Mac polls Anthropic for
  work; nothing connects into the Mac. The repo, logs and state stay on disk there.
- The model still has to read what the tools return. Log excerpts and P&L numbers therefore pass
  through Anthropic.
- It is in beta, and bills session runtime on top of tokens. Session history is kept until you
  delete it.
- It needs a Claude Console account: `ant auth login`, or an API key.
- In return you get stored, versioned agent definitions, a session viewer in the Console, and an
  optional grader that checks a report against a rubric before it is done.

**Alternative: Claude Code in headless mode (`claude -p`) started by launchd.**

- It uses your existing Claude Code sign-in and needs nothing new installed.
- You schedule the jobs yourself, and there are no stored agent definitions, grader or session
  viewer.

Either way, the scripts (job 1, the digest in job 2, the scan in job 4) run under launchd with no
agent platform. Everything also depends on the Mac being awake:

- The autorun now keeps it awake while it runs (`caffeinate`).
- A scheduled wake would cover a Mac asleep at 09:00: `sudo pmset repeat wakeorpoweron MTWRF 09:00:00`.
  That is yours to run.

## Guardrails for every agent

- **Never edit the live checkout.** The autorun runs whatever is in main's working tree. Agents work
  in a separate worktree on `agent/` branches, and only you merge.
- **No trading access.** Agents get no Alpaca or IBKR credentials. `.env` is denied to them. The
  paper-only refusal stays in the bots' code. The pair scan, the one job that needs market data,
  runs as a script, not as an agent.
- **Read-only live state.** `data/live_sessions`, `data/strategy_state` and `models/rl` are
  read-only. Agents write only to `reports/agent/` and their own worktree.
- **Tests before proposals.** The full suite must pass before any proposal, and tests never touch
  live state (existing rule).
- **Budgets and an off switch.** Each run has a spending cap, and there is a monthly cap. Every
  run checks for a `agents/STOP` file first.
- **Audit log.** Every run's model, cost and outcome is written to `data/agent_runs/`.

## Rough costs (estimates)

The default model is Claude Opus 5.5 ($4 per million input tokens, $20 per million output).

| Job | Estimate | Notes |
|-----|----------|-------|
| Scripts | free | |
| Daily brief | about $0.10 a day | One call on a 5–10k-token digest. Raw logs would cost far more: Friday's session log alone is 200 KB. |
| Incident agent | a few dollars per investigation | Runs only when something breaks. |
| Research agent | whatever cap you set | e.g. $20 a week |
| Managed Agents | session runtime on top of the above | |

Cheaper models (Sonnet 5.5, Haiku 5.5) are an option for the brief if cost matters more than
quality.

## Phases

1. **Built 2026-12-24:** `scripts/live/premarket_check.py` and `scripts/live/daily_review.py`, run by the
   autorun (first step at 09:15, last step after the close). The brief is `claude -p` on the current
   Claude Code sign-in; alerts are macOS notifications. Not built yet from the check list above: leg
   sizes against the hedge ratio, the equity change against realised P&L, and whether each side
   strategy waited for the open.
2. **Next week:** weekly pair-refresh job (proposal plus apply command). You install its launchd job.
3. **Incident agent** (worktree, branch, tests), triggered by the daily review.
4. **Research agent:** weekend loops under a budget.

## Open decisions

1. Platform: Managed Agents with a self-hosted worker (recommended) or Claude Code headless.
2. Where alerts go: macOS notification (default), email, or Slack.
3. Pair refresh: approve each week (recommended at first), or apply automatically when every check
   passes.
4. Monthly spending cap for agents.
