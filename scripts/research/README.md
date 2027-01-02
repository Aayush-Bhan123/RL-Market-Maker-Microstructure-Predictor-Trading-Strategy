# Research scripts

Nothing here places orders. Most scripts write tables and charts to `reports/`; `--help` lists the
options of those that have any.

## The research loops

| Script | What it does |
|---|---|
| `drl_mnq_loop.py` | Runs and scores attempts at a Micro Nasdaq-100 futures policy |
| `alpaca_loop.py` | The same for equity market making (`mm`) and the bot's pairs rule (`pairs`), and the paper account's history (`live`) |
| `paper_tables.py` | Writes the tables of the [paper draft](../../docs/paper/) from the ledgers |

How they work is in the [README](../../README.md#how-the-research-loop-works).

## Last-half-hour momentum

`last_half_hour.py` tests whether MNQ's move up to 15:30 carries into the close. It does not: the
rule failed its pre-set marks, losing $18 a trade on held-out days. See
[the results](../../reports/last_half_hour/README.md).

## Selling a large order

`liquidation_test.py` compares a learned schedule with TWAP, VWAP, Almgren-Chriss and the best fixed
schedule, on 30-minute orders in 11 US stocks and ETFs. The learned schedule beats Almgren-Chriss by
0.13 basis points, but not the best fixed schedule (+0.04, 95% interval -0.02 to +0.08), and the
price signals add nothing. Impact is a formula, not real fills. The code is in
`src/research/liquidation.py`; the table is in `reports/liquidation_test.csv`.

## The trading desk's rules

`desk_rules.py` tests five buy rules (breakout, pullback, mean reversion, liquidity sweep and long term) on
ten years of daily prices. None of them beats holding the same stocks by more than luck, so none of them
trades ([results](../../reports/desk_rules/README.md)).

## Opening-range breakout on futures

These need minute bars, which are not included. `futures_from_databento.py` makes them from a
[Databento](https://databento.com) download, and `futures_build_bars.py` from CME trade files. Then
run these in order:

| Script | Question |
|---|---|
| `futures_orb_vwap_backtest.py` | Does the breakout, or a cross of the average price, make money after costs? |
| `futures_orb_parameter_sweep.py` | Does it depend on the exact settings? |
| `futures_orb_fillcheck.py` | How much worse are the fills when the price jumps the entry? |
| `futures_orb_regime.py` | Can volatility tell the good days from the bad ones in advance? |
| `futures_orb_risk.py` | How deep and how long are the losing stretches? |
| `futures_make_report.py` | Puts the findings in a PDF |
| `futures_orb_real_fills.py` | What does a program that checks the price once a second pay? About 9 ticks a side, more than the rule earns ([results](../../reports/futures_orb_real_fills/README.md)). |
| `futures_orb_stop_orders.py` | And the stop orders the bot leaves at the broker? About 4 ticks a side, half of what the rule can bear ([results](../../reports/futures_orb_stop_orders/README.md)). |
| `futures_older_years.py` | Do the breakout and the futures policy work before 2017, in years they were not found in? The breakout does not; the policy makes money, but not clearly more than luck ([results](../../reports/futures_older_years/README.md)). |

`orb_vwap_backtest.py` was the first test of the idea, on SPY and QQQ.

## Slower rules on futures

`futures_daily.py` turns Databento's minute prices into one price a day for every contract of 41 futures.
`trend_futures.py` tests trend following on them: it loses 0.65% a year after costs
([results](../../reports/trend_futures/README.md)).

`futures_classics.py` tests three patterns from well-known papers. Holding 10-year notes for the last three
trading days of the month passes, with 1.7% a year after costs. Holding stocks around the turn of the month
and carry do not ([results](../../reports/futures_classics/README.md)). `month_end_funds.py` repeats the bond
rule on the funds TLT and IEF. It passes there as well, so the trading desk trades it on the paper account.

`futures_flows.py` tests three rules that go ahead of people who have to trade. Going along with unusual moves
of the S&P 500 during the day meets its marks, but lives from the years 2018 to 2024. Going ahead of funds that
rebalance, and standing against the last days of the S&P 500, do not pass
([results](../../reports/futures_flows/README.md)). `intraday_funds.py` repeats the first on SPY. It passes, so
the trading desk has it on trial. `together.py` adds up the two rules that passed.

Three tests asked whether the futures policy should trade on the paper account. It should not:

- `futures_ai_starts.py`: does it make money whatever day it began to learn? A little, but not clearly
  more than luck: its earlier results came from two good starting days
  ([results](../../reports/futures_ai_starts/README.md)). So it does not trade.
- `futures_ai_other_markets.py`: does it work on the S&P 500, the Dow and the Russell 2000, which it had
  never seen, if a run stops after three years? No: it loses money on all three
  ([results](../../reports/futures_ai_other_markets/README.md)).
- `futures_ai_on_qqq.py`: can it trade QQQ, which the Alpaca account has? No: begun in April 2017, it loses
  4.2% a year there ([results](../../reports/futures_ai_qqq/README.md)).

## Stock prices

`alpaca_history.py` downloads daily and 5-minute prices since 2016 for the 138 stocks and ETFs the bot
looks at. They are free with the bot's own Alpaca keys. It takes about an hour and a half; run it after
the close.

`bot_ten_years.py` replays the four strategies the bot trades on those prices. The pairs, the gap fade
and the sector rotation lose money, and the VXX short came up on only 26 days
([results](../../reports/bot_ten_years/README.md)).

`trend.py` tests trend following on 16 funds with the daily prices: buy what has gone up, sell what has
gone down. It loses 2.5% a year against cash ([results](../../reports/trend_funds/README.md)).

## Pairs

| Script | Question |
|---|---|
| `run_universe_filter.py` | Which pairs are cointegrated, liquid and stable? |
| `run_pairs_diagnostic.py` | Why do most of them fail the cointegration test? |
| `run_pairs_backtest.py` | What does the spread rule make on daily prices? |
| `run_intraday_backtest.py` | And on 1-minute and 5-minute prices? |
| `run_pairs_statarb_rl.py` | Can an RL agent quote the spread? |
| `check_pairs_fill_model.py` | Was that agent's $845 profit real? No: the way its simulator fills orders is worth $565 to $3,425 to quotes with no signal at all. |

## Market making on 1-minute bars

`run_microstructure_pivot.py` turns the bars into features (returns, volatility, order flow, spread,
distance from the average price) and scores four rules that need no training. The other three train
agents on those features, so run it first:

| Script | What it does |
|---|---|
| `train_microstructure_rl.py` | One agent, trained on the first 60% of the data |
| `run_microstructure_rl_sweep_walkforward.py` | Tries several settings, then tests the best on the last month and month by month |
| `run_rl_profit_overlay.py` | Retrains every month and trades only what worked the month before |

They all assume a quote fills when the price touches it, which flatters a market maker. The research
loop measured by how much: the same quotes score +2.22 with that rule and −0.86 when the price has to
trade through them.

The features, the rules and the scores are in `src/research/microstructure.py`; the training
environment is `src/rl/microstructure_dataset_env.py`.

## Rates

| Script | What it does |
|---|---|
| `rates_demo.py` | Treasury futures: cheapest-to-deliver, hedging a swap book, and fair-value quotes, on made-up data |
| `rates_futures_backtest.py` | Market making on futures minute bars |
| `rates_walkforward.py` | The same, with settings chosen on earlier data only |
