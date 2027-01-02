# Three rules that go ahead of forced trades

**One of the three passed, and it is shaky: going along with unusual moves during the day.** It made its
money from 2018 to 2024, and has lost since. It is not traded yet.

The rules, the costs and the marks were committed (19cf54a) before any result. Script:
`scripts/research/futures_flows.py`. Prices from June 2010 to July 24, 2026. The gains are a share of the
account, above cash and after costs. These are tries five to seven on the same prices, so the best t had to
reach 2.39, the second 2.33 and the third 2.24.

| Rule | % a year | Sharpe | t | Worst fall | After the paper's own years | Verdict |
|---|---|---|---|---|---|---|
| **S&P 500 within the day: go along with a move that is unusual for the hour, out at 16:00** | **+11.12** | **0.76** | **3.20** | -31% | +2.19% a year since May 2024, t = 0.20 | **CONFIRMED** |
| Stocks against bonds: go ahead of funds that go back to 60/40 | +5.80 | 0.77 | 2.65 | -14% | -1.14% a year since April 2023 | OPEN |
| S&P 500: stand against the last four days | +1.61 | 0.15 | 0.70 | -23% | +2.09% a year since 2017 | OPEN |

CONFIRMED only means that it met the marks. The next step is the same test on the fund SPY.

## The rule within the day

It trades on 61% of the days and wins on 42% of those; the wins are larger. As in the paper it borrows up to
four times the account. With the account's own money only, it made 4.67% a year (t = 3.39), and its worst
fall was 11%. By year: [by_year.csv](by_year.csv).

These checks came after the result and decide nothing. What speaks for the rule:

- A second program, written from the raw prices, got 11.7% a year. It picks the contract a little
  differently.
- It does not hang on its settings: with 7 to 90 days for the usual move, t is between 2.95 and 3.93, and
  with checks every hour 3.49.
- On the Nasdaq-100 it made as much (+10.92% a year, t = 3.12), and there it went on after April 2024
  (+12.6% a year).
- On 37 other futures the pattern is there as well, before costs: 26 made money, and all together have a t
  of 4.27.
- It does not move with the S&P 500 (-0.09) or with the month-end bonds (0.01).

What speaks against it:

- All the money came from 2018 to 2024, about 26% a year. From 2010 to 2017 it made nothing (+3.6% and
  -2.7% a year in the two halves), and it lost 1.9% in 2025 and 7.5% in 2026 to July.
- It only works where trading is almost free, as in SPY. With doubled costs t is 1.74, and with the cost of
  the small S&P future 0.37. Of the 37 other futures, 35 lose after costs.
- Traded one minute later, it makes 8.1% a year (t = 2.34). Checked at a quarter past and a quarter to
  instead, t is 2.08.
- On the Dow (+0.8% a year) and the Russell 2000 (-1.4%) it does not work.
- Without its ten best weeks, t is 1.99.

## The other two

Going ahead of the funds that rebalance made money in every year but one until March 2023 (+7.7% a year,
t = 2.86), and has lost since. The paper came out in 2025.

The S&P 500 hardly turned back after a move, too little to live on.

Plain loops gave the same as each of the three rules on made-up prices.
