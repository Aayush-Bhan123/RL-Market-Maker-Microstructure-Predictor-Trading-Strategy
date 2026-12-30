# The MNQ breakout with the bot's own stop orders

**It holds, narrowly: 3.9 ticks a side, against a limit of 4.** At that cost the rule still earns
money over seven years, but too little to tell from luck. In the months tested here it lost money.

`scripts/run_orb_live_paper.py` leaves stop orders at the broker. This follows them through every
Micro Nasdaq trade from 30 December 2025 to 24 July 2026 (Databento, 142 days). The rule and the
pass marks were committed (17cb40d) before any result. Script:
`scripts/research/futures_orb_stop_orders.py`. One contract, $0.62 a side in fees; a tick is $0.50.

| Orders live from | Delay | Trades | Cost a side, ticks (95% interval) | Entry | Stops | End of day | Net |
|---|---|---|---|---|---|---|---|
| 09:45:06, like the bot | none | 112 | 0.19 (0.11 to 0.27) | 0.25 | 0.19 | 0.21 | -$641 |
| | **0.1 s, decides** | 112 | **3.87 (2.52 to 5.22)** | 7.84 | -0.48 | 1.36 | -$1,053 |
| | 0.5 s | 112 | 3.38 (1.52 to 5.23) | 7.42 | -1.29 | 0.36 | -$997 |
| 09:45:00, no day skipped | none | 142 | 0.18 (0.08 to 0.28) | 0.22 | 0.21 | 0.20 | +$272 |
| | 0.1 s | 142 | 3.13 (1.87 to 4.39) | 6.60 | -1.01 | 1.40 | -$147 |
| | 0.5 s | 142 | 2.71 (1.04 to 4.38) | 6.13 | -1.69 | 1.30 | -$87 |

## What it shows

- **The first tenth of a second is most of the cost.** An order already at the exchange when the
  price breaks out pays a quarter of a tick. A tenth of a second later, the entry costs 8 ticks.
  After a stop-loss the price tends to come back, so arriving late there costs nothing.
- **The bot's orders are not at the exchange.** IBKR
  [keeps stop orders on US futures itself](https://interactivebrokers.ca/en/trading/us-futures-stop-order.php)
  and sends a market order once the price triggers them. How long that takes is not measured here;
  0.1 seconds is an assumption. By the same page, stop-limit orders that may trigger outside regular
  hours do rest at the exchange. They could save most of the entry cost, and are worth testing.
- **The bot skips a day when the price breaks out before its orders are in.** That was 30 of the 142
  days. They would have made $906, which on 30 trades means little.

## Over all the years

Worked out after the result, so it decides nothing. July's rule on 1,800 full days since May 2019:

| Cost a side | Net | t |
|---|---|---|
| 1 tick (July's assumption) | +$11,753 | 1.80 |
| 3.87 ticks in every year | +$6,590 | 1.01 |
| The same share of the price as measured here (0.36 basis points) | +$9,491 | 1.46 |
