# Three well-known patterns in futures

**One of the three still works: bonds at the end of the month.** It is the first rule in this repo to
pass marks set in advance. Its gain is small.

The rules, the costs and the marks were committed (313c3d1) before any result. Script:
`scripts/research/futures_classics.py`. Prices from June 2010 to July 24, 2026. The gains are a share of
what the position is worth, above cash and after costs. Three tries need a higher bar than one, so the
best t had to reach 2.13, the second 1.96 and the third 1.65.

| Rule | % a year | Sharpe | t | After the paper's own years | Verdict |
|---|---|---|---|---|---|
| **Hold the 10-year note for the last three trading days of every month** | **+1.69** | **0.98** | **3.97** | +1.59% a year since 2019, t = 2.79 | **CONFIRMED** |
| Carry: buy what is cheaper for later delivery, sell what is dearer | +2.14 | 0.20 | 0.76 | +1.86% a year since 2013 | OPEN |
| Hold the S&P 500 from the last trading day of a month to the third of the next | +2.75 | 0.41 | 0.09 | all years are new | OPEN |

For the first and the last rule, t asks whether the days held were better than the month's other days.

## Bonds

Hartley and Schwarz found in 2019 that Treasuries earn most of their extra return in the last days of the
month, when funds have to buy. So this is a check, not a discovery. Of 192 months 61% made money. A typical
one made 0.15%, the best 1.31%, and the worst lost 1.82%. By year: [by_year.csv](by_year.csv).

These checks came after the result and decide nothing:

- It made money in each of four periods: 2.1% a year in 2010-2014, 1.4% in 2015-2018, 2.0% in 2019-2022
  and 1.1% since 2023.
- Without its ten best months, t is still 2.5.
- With doubled costs it makes 1.3% a year (t = 3.2), and with prices of 14:00 instead of 16:00 1.6%
  (t = 3.7).
- Holding for 2, 4, 5 or 7 days works as well. Only the last day alone is not clearly enough (t = 1.4).
- The five other bond futures agree. Longer bonds make more: 2.9% a year (ZB) and 3.7% (UB)
  ([summary.csv](summary.csv)).
- It moves slightly against the S&P 500 in the same days (-0.16).

What it is worth: about $170 a year on $10,000 of 10-year notes, for 36 days in the market.

## The same rule on bond funds

The paper account has no futures, so the rule was written down for two funds as well, before any result on
them (0b359d9): TLT, which holds bonds of 20 years and more, and IEF, with 7 to 10 years. TLT decides, because
the account buys with its own money and longer bonds make more of the same move. Alpaca's daily prices from
January 2016 to July 24, 2026, 3 basis points a side, above cash. Script:
`scripts/research/month_end_funds.py`, numbers: [funds.csv](funds.csv).

| Fund | % a year | Sharpe | t | Months up | Worst month |
|---|---|---|---|---|---|
| **TLT, decides** | **+3.07** | 0.73 | **2.66** | 61% | -3.0% |
| IEF | +1.84 | 0.87 | 3.26 | 60% | -1.3% |

1.65 was enough, so it passed. TLT made money this way in ten of eleven years; 2026 stood at -0.7% in July.
On the other days of the month both funds lost against cash.

Since January 1, 2027 the trading desk trades it on the paper account
([how](../../docs/TRADING_BOT.md#month-end-bonds)).

## The other two

The S&P 500 went up in the days around the turn of the month, but per day no more than on other days.

Carry made money, but not clearly more than luck would. It lost 15% in 2020.

A second version of each rule, written with plain loops, gave the same on made-up prices, and a third
program got the same 1.69% a year for the bonds on these prices. The same was done for the funds.
