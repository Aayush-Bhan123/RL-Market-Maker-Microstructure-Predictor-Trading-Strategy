# Can the futures AI trade QQQ on the paper account?

**No. On QQQ it loses 4.2% a year.**

QQQ is a fund on the same index as the futures that the AI (attempt A0016) learned on, and the paper
account can trade it. The marks were committed before any result, and all four were needed. Eight runs of
five seeds, all begun on April 3, 2017, to July 24, 2026. Costs: one cent a share each time it trades.
Script: `scripts/research/futures_ai_on_qqq.py`.

| Average run | Days | Basis points a day, before costs | After costs | Percent a year | t |
|---|---|---|---|---|---|
| April 2017 to June 2020, never scored before | 805 | 2.08 | 0.89 | 2.2 | 0.33 |
| July 2020 to 2024 | 1,124 | -2.62 | -3.22 | -8.1 | -1.22 |
| 2025 to July 2026 | 387 | -2.13 | -2.52 | -6.4 | -0.61 |
| **All** | 2,316 | -0.90 | **-1.68** | **-4.2** | -0.97 |

| Mark | Needed | Found | |
|---|---|---|---|
| 1. Same choices as on the futures, begun the same day | 75% of the minutes | 64.8% | **Fail** |
| 2. Makes money in both known periods | above 0 | -3.22 and -2.52 | **Fail** |
| 3. Makes money in the new years | above 0 | 0.89 | Pass |
| 4. Same choices on the prices the bot sees live, and money | 90%, above 0 | 94.5%, but -2.78 | **Fail** |

The years from July 2020 on are the ones where it had looked good, in runs that began in June 2020. Begun
in April 2017, all eight runs lose money there. That is what
[the test of 31 starting days](../futures_ai_starts/README.md) found as well: the starting day decides.

Worth keeping for a later strategy: the prices of the one exchange that the bot sees live lead to the same
choice in 94.5% of the minutes, so they are good enough. Holding QQQ day and night made 20.4% a year.
