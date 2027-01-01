# Does trend following make money on funds?

**No. From January 2017 to July 24, 2026 it lost 2.5% a year against cash.**

The rule and the marks were committed (4909b5d) before any result. Script: `scripts/research/trend.py`.
It buys what has gone up and sells short what has gone down over the last month, quarter and year, in
16 funds: stocks, bonds, commodities and currencies. All figures are above cash, which made 2.3% a year.

| | % a year | Volatility | Sharpe | t | Worst fall |
|---|---|---|---|---|---|
| **Trend, decides** | **-2.5** | 9.5 | -0.26 | **-0.84** | -34% |
| Trend, buying only, no borrowing | +1.0 | 7.5 | +0.13 | 0.43 | -22% |
| The same funds, always held | +1.7 | 6.6 | +0.25 | 0.72 | -20% |
| SPY | +13.3 | 18.0 | +0.74 | 2.36 | -34% |

Zero or less was the mark for "contradicted". Before costs the rule made 1.2% a year. Trading cost
1.4% and selling short 2.3%, because a small account pays a fee and earns no interest on what it
sells short. It did well in 2022 and lost in seven of the ten years ([by_year.csv](by_year.csv)).

Buying only did no better than holding the same funds all the time, and none of them came near SPY.

This says less about futures, where selling short costs nothing extra and there are more markets. The
same rule was then run on 41 futures since 2010. It loses there too
([that test](../trend_futures/README.md)).

A second version, written with plain loops, gave the same result on made-up prices.
