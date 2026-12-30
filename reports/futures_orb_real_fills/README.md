# The MNQ opening-range breakout with real bid and ask prices

**A program that checks the price once a second loses the edge.** It pays about 9 ticks a side, and
the rule breaks even at about 8. The repo's bot does not work that way: it leaves stop orders at the
broker, which pay less than half as much ([that test](../futures_orb_stop_orders/README.md)).

The rule, the two speeds and the pass marks were committed (5da9544) before any result. Script:
`scripts/research/futures_orb_real_fills.py`. Quotes: Databento, one per second, 29 December 2025 to
24 July 2026. One contract, one trade on each of 143 days, $0.62 a side in fees. A tick is $0.50.

| Fill | Cost a side, ticks (95% interval) | Entry | Stops | End of day | Net |
|---|---|---|---|---|---|
| Quote at the end of the same second | 7.82 (5.72 to 9.92) | 12.22 | 6.79 | 0.70 | -$190 |
| Quote one second later | 8.94 (6.16 to 11.72) | 12.97 | 9.13 | 2.48 | -$349 |

The slower case decides: 4 ticks or less holds, 8 or more is dead. **Verdict: dead.** With July's
assumption of one tick a side, the same days made -$35: the rule earned nothing here even before
these costs.

## Where the cost comes from

Speed, not the gap between bid and ask. The gap is usually 2 ticks, and buying at the ask added 0.7
to an entry. But by the end of the second in which the price broke out of the range, it was already
11.6 ticks past the edge on average.

## What this does not cover

`scripts/run_orb_live_paper.py` does not watch the price. It leaves stop orders at the broker, which
trigger on the first trade at the edge. One quote a second cannot show those fills, so this test
should have been registered for that trader. The verdict here covers only a program that checks once
a second. [The next test](../futures_orb_stop_orders/README.md) follows the bot's orders trade by
trade.

## Over all the years

Worked out after the result, so it decides nothing. July's rule on 1,800 full days since May 2019:

| Cost a side | Net | t |
|---|---|---|
| 1 tick (July's assumption) | +$11,753 | 1.80 |
| 8.94 ticks in every year | -$2,527 | -0.39 |
| The same share of the price as measured here (0.83 basis points) | +$4,170 | 0.64 |

The minute bars behind this table are Databento's too. On the 1,808 days that July's file had, 98.45%
of the trades have the same side, entry and kind of exit.
