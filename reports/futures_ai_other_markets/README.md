# A last chance for the futures AI: three markets it had never seen

**It lost money on all three. This AI is finished.**

[The test of 31 starting days](../futures_ai_starts/README.md) had failed on the Nasdaq. One thing stood
out there: runs in their first three years did better than older ones. That was seen after the fact, so
it was tested on the S&P 500 (ES), the Dow (YM) and the Russell 2000 (RTY), with runs that stop after 750
days. The marks were committed (76f73f1) before any result. Script:
`scripts/research/futures_ai_other_markets.py`.

| Market | Days | Basis points a day, before costs | After costs | Percent a year | t |
|---|---|---|---|---|---|
| S&P 500 | 3,744 | 1.75 | -0.20 | -0.5 | -0.28 |
| Dow | 3,742 | 1.13 | -0.31 | -0.8 | -0.44 |
| Russell 2000, from August 2018 | 1,965 | 0.37 | -2.70 | -6.8 | -1.89 |
| **The three together** | 3,750 | | **-0.72** | -1.8 | **-1.15** |
| Nasdaq with the same limit, where the idea came from | 3,744 | 3.96 | 1.97 | 5.0 | 1.98 |

| Mark | Needed | Found | |
|---|---|---|---|
| 1. Together | t of 1.65 | -1.15 | **Fail** |
| 2. No fluke | two of three markets make money | none | **Fail** |

The Nasdaq's line looks good only because the age limit was picked there, after seeing the result. On
markets that had no part in picking it, nothing is left. Before costs the AI has a little (0.4 to 1.8
basis points a day), and trading four to eight times a day costs more than that.

A second version of the training and the scoring, written separately, loses on the Russell as well: 2.32
basis points a day (t -1.63). Small rounding differences grow over the years of training and move the
numbers a little, not the verdict.
