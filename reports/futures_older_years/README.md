# Do they work in years they were not found in?

**The breakout does not. The futures policy does, but not clearly enough to rule out luck.**

July's work on the breakout used prices from April 2017 on, and the policy (A0016) was searched and
tested on 2019 to July 2026. Databento's prices go back to June 2010, so 2010 to March 2017 is new to
both. The rules and the marks were committed (84a612f) before any result. Script:
`scripts/research/futures_older_years.py`.

## The breakout: contradicted

Basis points of the price per trade, before costs and at what a trade costs today (0.95 a round trip):

| Market | Period | Trades | Before costs | t | At today's cost | t |
|---|---|---|---|---|---|---|
| **NQ, decides** | 2010 to March 2017 | 1,695 | +0.30 | 0.28 | **-0.65** | **-0.61** |
| ES | 2010 to March 2017 | 1,697 | -1.15 | -1.16 | -2.09 | -2.13 |
| YM | 2010 to March 2017 | 1,701 | -0.64 | -0.68 | -1.59 | -1.68 |
| YM, never used before | April 2017 to July 2026 | 2,312 | +1.30 | 1.55 | +0.36 | 0.42 |
| RTY, never used before | July 2017 to July 2026 | 2,249 | +2.76 | 2.78 | +1.81 | 1.83 |
| NQ, used in July | April 2017 to July 2026 | 2,319 | +2.34 | 2.49 | +1.40 | 1.49 |

Zero or less on NQ's new years was the mark for "contradicted". Whatever the rule caught since 2017
was not there before. At the costs of the time it would have done worse still. Year by year:
[breakout_by_year.csv](breakout_by_year.csv).

## The futures policy: open

**Update, December 31, 2026.** These eight runs all began in July 2011, and the policy turned out to
keep the character of the days it first learned on. July 2011 was a good day to begin. Averaged over
all the starts tested since, it lost 0.3 basis points a day in these years
([that test](../futures_ai_starts/README.md)). What follows stands as it was measured, for that start.

The settings of A0016, refit every 20 days as on record, over 1,428 days from July 2011 to March
2017. All eight runs made money: Sharpe +0.14 to +0.46. Their average has Sharpe +0.36 (95% interval
-0.30 to +1.10) and t = 0.86, where 1.65 was needed. Five of the seven calendar years were positive.

Costs are the same share of the price as in the policy's search years, because the question is
whether the pattern was there. Trading it at the time would have cost about three times as much.

Together with July 2020 to July 2026, the same recipe has now been scored on 2,939 days: Sharpe
+0.43, t = 1.48. Part of the later years was used to choose it.
