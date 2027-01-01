# Does trend following make money on futures?

**No. From June 2011 to July 24, 2026 it lost 0.65% a year against cash, after costs.**

The rule is the one written down on December 30, 2026 for [16 funds](../trend_funds/README.md) and for
futures. The list of futures, the costs and the marks were committed (a53ddc2) before any result on them.
Script: `scripts/research/trend_futures.py`. It buys what has gone up and sells short what has gone down
over the last month, quarter and year, in 41 futures: stocks, bonds, currencies, energy, metals, crops,
animals and crypto. All figures are above cash.

| | % a year | Volatility | Sharpe | t | Worst fall |
|---|---|---|---|---|---|
| **Trend, decides** | **-0.65** | 11.1 | -0.06 | **-0.24** | -34% |
| Trend, before costs | +1.8 | 11.1 | +0.16 | 0.68 | -24% |
| Trend, buying only | +1.0 | 9.7 | +0.10 | 0.41 | -26% |
| The same futures, always held | 0.0 | 10.3 | 0.00 | 0.00 | -44% |
| S&P 500 future, always held | +12.75 | 16.3 | +0.78 | 3.11 | -34% |

Zero or less was the mark for "contradicted". Even before costs it is not clearly more than luck. Its
best years were 2014 (+20%) and 2022 (+14%, while stocks fell), and it lost in eight of the sixteen
([by_year.csv](by_year.csv)). No group of futures added 1% a year ([by_market.csv](by_market.csv)).

Costs took 2.5% a year. They are on the high side: each trade paid the whole usual gap between bid and
ask ([gaps.csv](gaps.csv)), twice what it takes to cross it.

What this leaves out: futures from other countries, such as German and Japanese bonds, which funds that
follow trends do hold, and futures that no longer trade. The 41 come from a list of the busiest today.

A second version, written with plain loops, gave the same result on these prices, day by day.
