# Would the bot's strategies have made money since 2016?

**No. Three of the four lose, and the fourth traded too rarely to tell.**

The rules, the costs and the marks were committed (60ecf68) before any result. Script:
`scripts/research/bot_ten_years.py`, on Alpaca's prices up to July 24, 2026. A basis point is 0.01%.

| As the bot runs it | From | Trades | Won | Basis points a trade, before costs | After costs | Net at the bot's size | t | Verdict |
|---|---|---|---|---|---|---|---|---|
| Gap fade | Jan 2016 | 6,557 | 48% | -0.3 | -10.3 | -$1,347 | -2.68 | Switch off |
| Sector rotation | Feb 2016 | 1,964 | 48% | -0.4 | -4.4 | -$257 | -2.31 | Switch off |
| Pairs | Jan 2017 | 836 | 43% | -3.6 | -7.6 | -$325 | -1.84 | Switch off |
| VXX short | Feb 2018 | 26 | 50% | +165.5 | +155.5 | +$121 | 0.85 | Not proven |

A t of 2.5 was the mark to keep one, zero or less to switch it off. The first three make nothing even
before costs, so cheaper trading would not save them. Year by year: [by_year.csv](by_year.csv).

## Without what seemed to be in the way

The bot closes everything but the pairs at 15:50, so three of the strategies never run the way they
were designed. Letting them hold on does not help:

| As it was meant | Trades | After costs | Net | t |
|---|---|---|---|---|
| Gap fade, for up to 3 days | 5,442 | -19.3 | -$2,101 | -2.78 |
| Sector rotation, from Monday to Monday | 1,960 | -6.4 | -$379 | -1.08 |
| VXX short, until it is back at its average | 12 | +278.3 | +$100 | 0.40 |
| Pairs, each with its own memory | 4,709 | -4.6 | -$1,317 | -7.28 |

**The pairs share one memory.** The session gives all of them the same guard, so the best profit and
the latest scores of one pair decide about another. It is a bug, but fixing it alone makes the pairs
worse. The rule that closes a pair after three moves in a row against it then works as written: it
fires 4,048 times, and the bot goes straight back in.

**Why the pairs lose.** Only 19 of the 836 trades ended with the two prices back together. Weekends,
nervous evenings, big market days and a failed cointegration test closed nearly all the others first.

**The VXX short** came up on 26 days, 18 of them in four weeks of 2020. The prices start too late for
the crash of February 2018, the kind of day it has most to fear.

## How far to trust this

- On made-up prices the replay made the same 1,880 trades as the bot's own code. The one difference
  was a day with a missing price.
- The bot first looks at 9:31 and the replay at 9:35. With every look five minutes earlier the
  verdicts are the same: gap fade -$1,123, sector rotation -$346, VXX short +$94.
- The largest wins and losses are real events, except perhaps PLTR on January 24, 2023, which looks
  like a wrong opening price. Without it the gap fade loses $40 more.
- It leaves out the RL model, which can open a pair earlier, and the account-wide loss limits. It
  looks at the pairs every 5 minutes, not every minute, and charges no fee for borrowing stock.
- The stocks are the ones on the bot's list today, which flatters buying after a fall.
