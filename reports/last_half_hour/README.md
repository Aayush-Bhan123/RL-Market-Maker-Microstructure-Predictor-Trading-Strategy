# Last-half-hour momentum on MNQ: failed

The rule, its three variants and the pass marks were committed (d02c928) before any result. Script:
`scripts/research/last_half_hour.py`. One contract, $4 a round trip.

| Period | Variant | Trades | Net per trade | t | Net |
|---|---|---|---|---|---|
| Fit, 2019-2023 | every day | 1,058 | +$0.14 | 0.05 | +$148 |
| Fit, 2019-2023 | big moves only | 524 | +$0.90 | 0.22 | +$474 |
| Fit, 2019-2023 | high volatility only (chosen) | 516 | +$4.71 | 0.98 | +$2,432 |
| Held out, 2024 to July 2026 | high volatility only | 314 | -$18.43 | -2.34 | -$5,788 |
| Held out, 2024 to July 2026 | every day | 621 | -$15.57 | -3.34 | -$9,667 |

It missed three of the four marks: t, every year positive, and the deflated Sharpe. Every held-out
year lost money. Since 2024 the last half hour has tended to go against the day's move, but trading
that reversal is an idea found in the held-out data: it would have lost money in 2019-2023, and it
needs new days to be tested.
