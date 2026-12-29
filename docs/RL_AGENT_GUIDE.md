# RL market-making agent

A PPO agent that quotes on the [simulated order book](SIMULATOR.md): how good it is, how to train it
and how to run it.

| Piece | File |
|---|---|
| Simulated market | `src/lob/simulated_market.py` |
| Training environment | `src/rl/lob_env.py` |
| Training | `scripts/simulator/train_rl.py` |
| Optional predictor | `src/predictor/short_term_predictor.py` |
| Strategy that quotes with a trained agent | `src/strategies/rl_mm.py` |

## How good is it?

About as good as a one-line rule. After 1,000 training episodes, on 20 episodes it had not seen:

| Per episode | P&L | Average inventory | Reward |
|---|---|---|---|
| Trained agent | $11.04 | 2.6 shares | 997 |
| Trained agent, with the predictor | $9.50 | 2.2 shares | 875 |
| Rule: quote 2.5 ticks out, lean 0.2 ticks per share held | $12.54 | 4.3 shares | 969 |
| Rule: quote 2 ticks out, ignore inventory | $18.13 | 33.4 shares | -17,415 |

These are single training runs, and they vary. Over 200 episodes the agent's reward was 52 points above
the leaning rule's (standard error 10), and its P&L $1.40 below.

## Train it

```bash
python scripts/simulator/train_rl.py --episodes 1000 --save-path models/rl_mm_agent
```

On a 2-core cloud machine, 1,000 episodes took about 12 minutes, or 20 with the predictor.
`--episodes 100` takes a minute and a half and is only enough to see it work.

The script ends by comparing the agent with rules that need no training, on episodes it has not seen.
That comparison is the number to look at, not the reward during training. If the agent does not beat
them, it is not worth using.

`--use-predictor` first trains a small network to forecast the next move of the mid, saves it as
`models/rl_mm_agent.predictor.pt`, and adds its forecast to what the agent sees. On this market the
forecast is worthless by construction, because the price is a random walk: its R-squared on unseen
steps is about zero. It needs real order book data to be useful.

## Run it

```bash
python scripts/simulator/run_interface.py                                                      # terminal 1
python scripts/simulator/run_strategy.py --strategy rl --model-path models/rl_mm_agent.zip     # terminal 2
```

If the agent was trained with the predictor, it is loaded too, from the file saved next to the model.

By default the interface runs the market the agent was trained in. In 200 seconds there, one agent
quoted 392 times, got 62 fills and made about $3.

## The simulated market

Each step:

1. The agent posts a bid and an ask around the other participants' mid.
2. The fair price takes a random step (standard deviation: 1 tick), and the others move their quotes
   to it: five levels a side, starting 3 ticks away. If the price has run through one of the agent's
   quotes, that quote is filled at its old price.
3. With 30% probability, a market order for 1 to 5 shares arrives on a random side.
4. What is left of the agent's quotes is cancelled.

The agent cannot move the fair price. In an earlier version it could: the book never refilled, so
after about 100 steps the agent was alone in it and set the price its own inventory was valued at.

**Observation** (12 numbers, 13 with the predictor): spread, depth, depth imbalance, recent returns,
volatility and similar, in ticks and fractions, plus the inventory. Two of them, order flow imbalance
and average volume, are always zero here, because neither the simulator nor the interface passes on
who initiated a trade.

**Action:** three numbers from -1 to 1, scaled to a bid 0 to 10 ticks below mid, an ask 0 to 10 ticks
above it, and a size of 1 to 10 shares.

**Reward:** the change in P&L over the step, in ticks, minus 0.01 times the inventory squared.

## Limits

- The price has no trend, no signal and no news, and the other participants never react to the agent.
  A good score here says nothing about a real market.
- There are no fees.
- The agent was trained on this market only. With real quotes (`--data-source yahoo`) or other
  strategies in the book, it is outside what it has seen.
