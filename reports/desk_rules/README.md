# Do the trading desk's five buy rules beat simply holding the same stocks?

**No. None of the five passes, so none of them trades.**

The rules follow the descriptions in [quant-os](https://github.com/Jakeschincariol/quant-os), a free AI
trading desk that shows no results of its own. The marks were committed before any result. 113 stocks and 31
funds, daily prices, trades from January 2017 to July 24, 2026, after costs. Script:
`scripts/research/desk_rules.py`; the rules: `src/strategies/desk_rules.py`.

| Rule | Trades | Won | Average trade | A day, in basis points | Holding them all, same hours | Beats holding, after beta | t (2.5 needed) | Skill t (1.65 needed) | Skill on funds alone |
|---|---|---|---|---|---|---|---|---|---|
| Breakout | 4,110 | 46% | +0.67% | 4.3 | 6.2 | +0.2 | 0.10 | -1.30 | +0.2 |
| Pullback | 3,870 | 45% | +0.43% | 2.4 | 5.2 | -1.1 | -0.71 | -1.87 | -1.7 |
| Mean reversion | 3,399 | 59% | +0.61% | 6.3 | 4.9 | +2.2 | 1.07 | 0.74 | +1.2 |
| Liquidity sweep | 5,003 | 48% | +0.80% | 4.1 | 6.7 | -1.9 | -1.61 | -1.84 | -3.0 |
| Long term | 698 | 60% | +22.51% | 7.2 | 7.2 | +0.2 | 0.23 | -0.59 | -0.5 |

Every rule made money, because the stocks went up. That is the trap: the long-term rule won 60% of its
trades and made 22.5% on an average one, and simply holding the same stocks made as much. A fund on the
S&P 500 (SPY) made 15.0% a year over these years.

Mean reversion, which buys a deep dip in an uptrend, came closest. Its lead of 2.2 basis points a day is
well within luck: it lost to the others in 2018, 2023 and 2026.

Before the test, the same script ran on 40 made-up markets with nothing to find. No rule got a seat in any
of them. A second version of the calculation, written separately, gives the same trades and the same score
on made-up prices (`tests/test_desk_rules.py`).
