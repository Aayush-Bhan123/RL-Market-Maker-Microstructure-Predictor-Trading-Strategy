# Trading strategy research and paper trading

This repo has two main parts: a research loop that tests short-horizon trading strategies, and a
bot that paper-trades a few of them.

In the research loop, every change to a strategy is written down with a predicted result before it
runs. A fixed evaluator scores it, and the failures stay on the record.

**Two simple rules have passed, and their gains are small.** Holding the 10-year Treasury note future for
the last three trading days of every month made 1.7% a year after costs since 2010
([the test](reports/futures_classics/README.md)). Since January 1, 2027 it trades on the paper account, with
the bond fund TLT.

The second is shaky. Going along with unusual moves of the S&P 500 during the day made 5.4% a year with the
fund SPY since 2016, but nearly all of it from 2018 to 2024 ([the test](reports/futures_flows/README.md)). From
January 4, 2027 it is on trial on the paper account, and it stops by itself at a loss of 5%.

Nothing from the research loop has passed. Its best result, a futures policy, made money on data it had
never seen. But that leaned on the day it happened to begin learning: begun on 31 different days, it is not
clearly better than luck, and it loses money on three other markets. The paper account has lost 17%.

## Held-out results

For each strategy, the search used older data only. The best version was then run once on a later
period.

| Strategy | Held-out period | Sharpe (95% interval) | Net P&L | Outcome |
|---|---|---|---|---|
| Micro Nasdaq-100 futures policy, one contract | Jan 2025 to Jul 2026, 382 days | +0.88 (−0.91 to +2.61) | +$10,244 | Not promoted: deflated Sharpe 0.87, needed 0.95 |
| Market maker on 11 US stocks and ETFs | Apr 2026, 15 days | −3.08 (−9.94 to +2.00) | −$3,275 | Loses money |
| The bot's pairs rule, replayed on daily prices | Jan 2025 to Apr 2026, 328 days | +0.67 (−0.88 to +1.78) | +$14 | Five trades, too few to judge |

The futures policy takes the state of a simple opening-range breakout as an input, and beat that
rule on the same days (+0.34). But its profit came from 2025 (Sharpe +1.79). The first seven
months of 2026 lost money (−0.60).

It was then retrained eight times with the same settings on Databento's minute bars, which are
complete on 18 more days than the first file. The held-out period came out the same: +0.85 on average
(+0.48 to +1.37). The search period, 2020 to 2024, averaged +0.28 against +0.58 on record, so part of
that score was probably luck ([all eight runs](reports/drl_mnq/databento_rerun.csv)). At real
one-second quotes its trades cost 1.0 to 1.3 ticks a side, close to the 1 assumed.

**The futures policy is finished.** It keeps the character of the first days it learned on for years, and
every run so far had begun on one of two days. Begun on 31 days since 2011, it made 2.3% a year on
average (t = 1.07, needed 1.65), and 11 of the 31 lost money
([the test](reports/futures_ai_starts/README.md)). On S&P 500, Dow and Russell 2000 futures, which it had
never seen, it lost money on all three ([that test](reports/futures_ai_other_markets/README.md)). The
breakout rule it builds on fails before 2017 ([that one](reports/futures_older_years/README.md)).

The deflated Sharpe ratio is the probability that the true Sharpe ratio beats what luck alone would
produce after that many tries.

Read more: the [paper draft](docs/paper/self_improving_loop.tex), and every attempt for
[futures](reports/drl_mnq/MEMORY.md), [market making](reports/alpaca/mm/MEMORY.md) and
[pairs](reports/alpaca/pairs/MEMORY.md).

## How the research loop works

1. **Predict.** Each attempt names the weakness it targets, the change, and the Sharpe ratio it
   should reach. That goes into an append-only ledger before anything runs.
2. **Run.** The strategy is refit on a trailing window and trades the next block of days, on the
   search period only.
3. **Score.** The evaluator charges costs and slippage, puts an interval around the Sharpe ratio,
   and raises the bar with every trial.
4. **Keep.** The next proposal starts from the whole record, including what failed.

A held-out period is opened once, for one strategy, when a person decides to. The futures loop has
a second one that is still closed.

A language model (Claude) proposed the changes and also wrote the evaluators, so the two can share
blind spots. People decide what gets promoted.

Some things it has caught:

- **The fill rule decides a market-making backtest.** On the same 24 days, the same quotes score
  +2.22 if a touch counts as a fill and −0.86 if the price has to trade through them.
- **One random seed proves little.** Two identical futures set-ups with different seeds scored 0.66
  apart, more than most changes were worth. Later attempts average five seeds,
  and even then rounding differences between machines moved the best policy from +0.51 to +0.91.
- **Many seeds of one start prove little either.** Eight reruns of the best futures policy agreed,
  because they all began to learn on the same day. Other days gave other answers.
- **The pairs rule gets in its own way.** Its cointegration test and its entry signal agreed on
  only 28 days in 2.7 years.
- **Predictions run hot.** Results came in below the prediction in 77% of the futures attempts.

```bash
python scripts/research/drl_mnq_loop.py status            # futures attempts
python scripts/research/alpaca_loop.py mm status          # market making; also: pairs, live
```

The equity loops run on the price data in `data/`. The futures loop also needs MNQ minute bars,
which are not included: `scripts/research/futures_from_databento.py` makes them from a Databento
download.

## Paper account

| Period (2026) | What changed | Days | Net |
|---|---|---|---|
| Jun 8 to Jun 25 | Pairs bot, with the spread direction reversed by a bug | 15 | −$221 |
| Jun 26 to Jul 17 | Six more strategies added | 16 | −$345 |
| Jul 20 to Sep 3 | Scalping and order-flow strategies switched off | 31 | −$212 |
| Sep 4 to Oct 30 | Spread direction fixed, 7-day maximum hold | 38 | −$47 |
| Nov 2 to Dec 17 | Nothing intended; a clock bug after daylight saving ended | 33 | −$21 |
| **Total** | **$5,000.00 to $4,153.76** | **133** | **−$846** |

These come from the account equity in the session logs, day by day in
[reports/alpaca/live/daily.csv](reports/alpaca/live/daily.csv).

## The bot

`scripts/daily_autorun.sh` runs each weekday morning on an Alpaca paper account. Every trading
script stops if the account is not a paper one (`run_alpaca_paper_pairs.py` has an explicit
`--allow-live` override).

The pairs, the sector rotation and the gap fade are **off since December 31, 2026**. Replayed on
prices since 2016 they lose money, and make nothing even before costs
([the test](reports/bot_ten_years/README.md)). `PAIRS=1` and the like switch them back on.

**Pairs (off).** It trades the pairs in `config/selected_pairs.json`, refreshed by a weekly scan.

- **Eligible:** once a day, the pair must pass a cointegration test (Engle-Granger, p < 0.20) on
  its last 252 daily closes.
- **Enter:** the spread is at least 0.8, 1.0 or 1.5 standard deviations from its mean (in calm,
  normal or volatile markets) and a small reinforcement-learning model agrees on the direction.
  From 2 standard deviations it enters without the model. That override is a design choice, not a
  tested edge: in daily replays it lost $16 over 8 trades, then made $14 over 5.
- **Exit:** the spread is back within 0.5, the pair is down $75 or 8%, it has been held for 7 days,
  or a weekend or holiday is next. Trend and profit-lock rules can close it earlier.
- **Limits:** $250 a leg, scaled by 0.5 to 2 with the size of the move and capped at $500. New
  entries pause when SPY or QQQ moves 2% and positions close at 2.5%. At −$200 for the day,
  everything closes and trading stops until the next day.

**Other strategies.** A volatility trade on VXX is on. It came up on 26 days since 2018, too few to
tell whether it works. Sector rotation, an overnight gap fade, scalping and order flow are off. A
factor model and a news score publish signals only. Trend following was a candidate to replace them. It
lost money as well, on [16 funds](reports/trend_funds/README.md) and on
[41 futures](reports/trend_futures/README.md).

**The trading desk.** After every close, five fixed rules look for trades that last days in 144 stocks
and funds. The desk reads the news on them, plays out 10,000 outcomes for each, works out the size, and
asks you on your phone; nothing is bought without your yes. None of the five rules beat simply holding
the same stocks over ten years ([the test](reports/desk_rules/README.md)), so for now it only watches
and keeps score. It does trade the month-end bonds and, on trial, SPY within the day.
[How it works](docs/TRADING_BOT.md#the-trading-desk).

**Futures.** `scripts/run_orb_live_paper.py` paper-trades the opening-range breakout on Micro
Nasdaq futures through Interactive Brokers. The rule did not work before 2017, so treat it as an
exercise.

The schedule, the settings and how to install it: [docs/TRADING_BOT.md](docs/TRADING_BOT.md).

## Order book simulator

A limit order book with price-time priority, in Python and in C++, behind a REST and WebSocket API
with position and loss limits per client. Market-making strategies connect to it as clients. Prices
are simulated, so results here say nothing about real markets.

The reinforcement-learning agent trained on it does about as well as a one-line rule that leans its
quotes against its inventory ([details](docs/RL_AGENT_GUIDE.md)).

The C++ book matches the Python one on random order flow. It is 2 to 17 times faster when called
directly, but slower at adding orders through its Python wrapper, so the Python book is the default
([benchmark](core/cpp/README.md#performance)).

```bash
python scripts/simulator/run_interface.py                        # the exchange, on port 8000
python scripts/simulator/run_strategy.py --strategy symmetric    # a market maker, in another terminal
python scripts/simulator/train_rl.py --episodes 1000             # train the RL agent
```

The API, the strategies and the dashboard are described in [docs/SIMULATOR.md](docs/SIMULATOR.md).

## Setup

Python 3.11 or 3.12.

```bash
git clone https://github.com/Aayush-Bhan123/RL-Market-Maker-Microstructure-Predictor-Trading-Strategy.git
cd RL-Market-Maker-Microstructure-Predictor-Trading-Strategy
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
```

The bot needs Alpaca paper keys in a `.env` file:

```bash
ALPACA_API_KEY=your_key
ALPACA_API_SECRET=your_secret
ALPACA_BASE_URL=https://paper-api.alpaca.markets
ALPACA_DATA_BASE_URL=https://data.alpaca.markets
```

Then train the pair models and try a session that places no orders:

```bash
python scripts/live/pretrain_rl.py --multi-timeframe
python scripts/live/monday_session.py --signal-mode hybrid --multi-timeframe --dry-run --no-wait
```

## Where things are

| Path | What it holds |
|---|---|
| `scripts/live/`, `src/live/`, `deploy/` | The paper-trading bot and its scheduled jobs |
| `scripts/research/`, `src/research/` | The research loops and the backtests ([list](scripts/research/README.md)) |
| `scripts/simulator/`, `src/lob/`, `src/interface/`, `src/strategies/`, `core/cpp/` | The order book simulator |
| `src/rates/`, `src/options/`, `src/portfolio/`, `src/analysis/` | Smaller studies: Treasury futures, options, portfolio weights, pairs and regimes |
| `dashboard/` | One dashboard for the simulator (`app.py`), one for the bot (`live_trading.py`) |
| `data/`, `reports/` | Price data, and the results and ledgers of the research |
| `docs/` | The guides and the [paper draft](docs/paper/) |
| `tests/` | The test suite |

Three launchers stay at the top of `scripts/` because scheduled jobs start them there.

For research and education only; nothing here is investment advice. MIT licence.
