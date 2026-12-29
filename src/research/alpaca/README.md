# Alpaca research loops (research only)

The self-improving loop from `src/research/drl_mnq/`, applied to the Alpaca equity work. It places
no orders, makes no broker calls and does not touch the live bot. The shared ledger and statistics
code is in `src/research/loop/`. The CLI is `scripts/research/alpaca_loop.py <task> <command>`.

| Task | What it evaluates | Evaluator | Ledger |
|---|---|---|---|
| `mm` | 1-minute market making on 11 symbols (the Jan–Apr 2026 microstructure RL work) | `mm.py`: a fill needs the next bar to trade through the quote by a tick; cent grid; flat every night; 0.15 bps per fill (0.5 bps stress) | `reports/alpaca/mm/` |
| `pairs` | the live pairs rule's z-score core, replayed daily on JPM/BAC, AAPL/MSFT, XOM/CVX, KO/PEP, SPY/QQQ | `pairs.py`: live gate, z-score, guardrails and sizing; decide at the close, fill at the next open, 2 bps per leg | `reports/alpaca/pairs/` |
| `live` | the live paper account's own history (retrospective) | `live.py`: realised P&L from the session logs (equity minus unrealised P&L), attributed by sleeve | `reports/alpaca/live/` |

```bash
python scripts/research/alpaca_loop.py pairs status
python scripts/research/alpaca_loop.py pairs batch reports/alpaca/pairs/round2.json   # each proposal needs prediction.sharpe
python scripts/research/alpaca_loop.py mm memory                                       # writes reports/alpaca/mm/MEMORY.md
python scripts/research/alpaca_loop.py live rebuild                                    # writes reports/alpaca/live/daily.csv
python scripts/research/paper_tables.py                                                # LaTeX tables for docs/paper/
```

## Results so far

- **mm:** 16 trials, counting earlier looks at the data. The symmetric quoter is the champion at
  Sharpe −0.86. The same quoter scores +2.22 with lenient touch fills, so the fill rule alone flips
  the sign. A refitted skew quoter and every adverse-selection filter scored worse. The working
  hypothesis (RC5) is that the profitable fills are the ones in one-sided, fast minutes (reversal).
- **pairs:** 8 trials. The live rule traded 8 times in 675 days and never exited on reversion. Every
  variant lost before costs: entries in the RL band, holding to reversion, removing the gate, and
  frozen formation windows. The gate is the one component with evidence for it.
- **live:** $5,000 → $4,153.76 (−$846.24) between 2026-06-08 and 2026-12-17. The pairs book lost
  −$404, −$262 of it before the 09-04 convention fix; the scalp period −$181; gap fade −$89.

Gates, each opened once on 2026-12-17 at the user's request, for the champion only:
- **mm A0001:** Sharpe -3.08 (-$3,275 over Apr 1–24); touch fills +1.38.
- **pairs A0001:** +$14 from 5 trades between Jan 2025 and Apr 2026, Sharpe +0.67; too few trades to mean anything.

Any further round would be informed by these results, so a new champion would need fresh held-out data.

Limits: the pairs replay omits the RL policy (its models were never archived), minute polling and
the news overlay. Local daily data ends 2026-04-24, so it cannot cover the live period. Live
attribution is by symbol membership.
