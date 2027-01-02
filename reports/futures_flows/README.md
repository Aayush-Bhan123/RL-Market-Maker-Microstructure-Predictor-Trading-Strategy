# Three rules that go ahead of forced trades

**One of the three passed, and it is shaky: going along with unusual moves during the day.** It made its
money from 2018 to 2024, and has lost since. From January 4, 2027 it is on trial on the paper account, with the
fund SPY.

The rules, the costs and the marks were committed (19cf54a) before any result. Script:
`scripts/research/futures_flows.py`. Prices from June 2010 to July 24, 2026. The gains are a share of the
account, above cash and after costs. These are tries five to seven on the same prices, so the best t had to
reach 2.39, the second 2.33 and the third 2.24.

| Rule | % a year | Sharpe | t | Worst fall | After the paper's own years | Verdict |
|---|---|---|---|---|---|---|
| **S&P 500 within the day: go along with a move that is unusual for the hour, out at 16:00** | **+11.12** | **0.76** | **3.20** | -31% | +2.19% a year since May 2024, t = 0.20 | **CONFIRMED** |
| Stocks against bonds: go ahead of funds that go back to 60/40 | +5.80 | 0.77 | 2.65 | -14% | -1.14% a year since April 2023 | OPEN |
| S&P 500: stand against the last four days | +1.61 | 0.15 | 0.70 | -23% | +2.09% a year since 2017 | OPEN |

CONFIRMED only means that it met the marks. The next step was the same test on the fund SPY, further down.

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

## The same rule on SPY

The paper account has no futures. So the rule was written down for the fund SPY as well, before any result on
it (d29df4e), and with the account's own money only. Alpaca's one-minute prices from 2016 to July 24, 2026, one
cent a share for a side. 1.65 was enough. Script: `scripts/research/intraday_funds.py`, numbers:
[funds.csv](funds.csv).

| Fund | % a year | Sharpe | t | Worst fall | Days won | Since May 2024 |
|---|---|---|---|---|---|---|
| **SPY, decides** | **+5.41** | 0.87 | **3.12** | -9.6% | 43% | -1.0% a year |
| QQQ (Nasdaq-100) | +10.21 | 1.30 | 4.81 | -9.9% | 44% | +8.4% a year |
| Half the money in each | +7.73 | 1.19 | 4.41 | -8.6% | 40% | +3.7% a year |

It passed. SPY follows the index of the future in the same years, so this says that its prices and costs are
good enough, and nothing new about the rule. Only the trial does that. It stops by itself when it has lost 5%
of the account, and is judged after June 30, 2027
([how](../../docs/TRADING_BOT.md#day-trades-in-spy-and-qqq-on-trial)).

Live, the desk sees only the trades of one exchange, IEX, and it has to be out at 15:55. With that it would
have decided the same in 98.2% of the half hours since September 2020, and made 6.8% a year instead of 7.5%.

QQQ joined the trial on January 2, 2027, before the first trade: half of the money goes to each. That was
chosen after seeing that QQQ did better on these old days, so its numbers count for less than SPY's, which
alone had to pass. Its mark for the one exchange was written down before the check (b372626): the same
decision in 95% of the half hours, still a gain, and half of the gain kept. It decided the same in 96.4% since
October 2020, and made 15.3% a year instead of 17.7%.

## Together with the month-end bonds

From February 2016 to July 2026, above cash and after costs. The day trades wait while the money is in bonds.
Script: `scripts/research/together.py`.

| | % a year | Sharpe | Worst fall | Sharpe since 2025 |
|---|---|---|---|---|
| Month-end bonds, 90% of the account | +2.76 | 0.63 | -7.4% | 0.33 |
| Day trades in SPY | +4.17 | 0.74 | -8.1% | -0.26 |
| Both | +6.94 | 0.97 | -10.2% | -0.06 |
| **Both, with half of the day trades in QQQ** | **+9.11** | **1.24** | **-7.3%** | 0.61 |
| S&P 500, just held | +14.17 | 0.81 | -34.0% | 0.78 |

The bold row is what trades since January 2, 2027. The bonds and the day trades in SPY do not move together
(0.00), nor with the S&P 500 (-0.05). The rules were chosen on these years, and QQQ after seeing its results,
so the future should be expected to be worse.

Hedge funds have been counted to the end of June 2026 by Goldman Sachs
([Hedgeweek](https://hedgeweek.com/news/multistrategy-hedge-continue-to-see-strong-allocation)). These are
the Sharpe ratios of the same months, with what cash made taken off:

| | Five years | Last twelve months |
|---|---|---|
| Both | 0.87 | -1.24 |
| **Both, with half of the day trades in QQQ** | **1.17** | **-0.53** |
| Funds with many strategies | 0.65 | 1.33 |
| All hedge funds | 0.37 | 0.28 |
| S&P 500, just held | 0.62 | 1.36 |

So over five years the rules did as well as the good funds or better, but in a test, and on years they were
chosen on. In the last twelve months they lost, 3.4% with QQQ and 7.4% without, while the funds made money.

## The other two

Going ahead of the funds that rebalance made money in every year but one until March 2023 (+7.7% a year,
t = 2.86), and has lost since. The paper came out in 2025.

The S&P 500 hardly turned back after a move, too little to live on.

Plain loops gave the same as each of the three rules on made-up prices.
