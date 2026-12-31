# Does the futures AI make money whatever day it began to learn?

**On average a little, but not clearly more than luck. It does not trade.**

The AI (attempt A0016 of [the futures loop](../../src/research/drl_mnq/README.md)) learns on 250 days
and then goes on from its last weights, every 20 days. Getting it ready for the paper account showed
what that does: it keeps the character of its first 250 days for years. Eight runs that began in June
2020 hold the same position in 86% of the minutes. One that began in November 2021 agrees with them in
about half, and takes the other side in a quarter.

Everything known about it came from two starts, July 2011 and June 2020. So this test begins a run every
120 trading days, 31 of them, on Nasdaq-100 futures. Each has one vote. The marks were committed
(f70bd94) before any result. Script: `scripts/research/futures_ai_starts.py`.

| Average run | Days | Basis points a day, before costs | After costs | Percent a year | t |
|---|---|---|---|---|---|
| July 2011 to March 2017 | 1,428 | 1.32 | -0.29 | -0.7 | -0.20 |
| **April 2017 to June 2020, never scored before** | 805 | 3.43 | **1.71** | 4.3 | 1.11 |
| July 2020 to 2024, where A0016 was chosen | 1,124 | 3.45 | 1.24 | 3.1 | 0.82 |
| 2025 to July 2026, where it was checked | 387 | 4.92 | 2.69 | 6.8 | 0.93 |
| **All** | 3,744 | 2.78 | 0.91 | 2.3 | **1.07** |

| Mark | Needed | Found | |
|---|---|---|---|
| 1. The new years make money | above 0 | 1.71 basis points a day | Pass |
| 2. All years together | t of 1.65 | 1.07 | **Fail** |

## What it says about the earlier results

- **The start matters more than anything else.** 20 of the 31 starts made money and 11 lost. The best
  made 8.3 basis points a day, the worst lost 3.6 ([by_start.csv](by_start.csv)).
- **The two starts used so far were good ones.** July 2011 made 2.84 a day; the average run made 0.91 on
  the same days. The runs from June 2020 made 3.7; the average run made 1.61.
- **Eight runs were not eight witnesses.** They differed in their random numbers only, and began on the
  same day. That is why they agreed.

Runs in their first three years did better (t 1.84 in the first year, 1.93 in the next two) than older
ones (0.93). That was seen after the fact, so it proved nothing here. Tested on three other markets, it
[failed on all of them](../futures_ai_other_markets/README.md).
