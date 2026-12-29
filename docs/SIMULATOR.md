# Order book simulator

A simulated exchange, and market makers that trade on it as clients. Its prices are made up, so
results here say nothing about real markets. For the bot that trades on Alpaca, see
[TRADING_BOT.md](TRADING_BOT.md).

## Run it

Each command needs its own terminal:

```bash
python scripts/simulator/run_interface.py                        # the exchange
python scripts/simulator/run_strategy.py --strategy symmetric    # a market maker
streamlit run dashboard/app.py                                   # the dashboard
```

The exchange listens on port 8000, with interactive API docs at http://127.0.0.1:8000/docs. The
dashboard opens at http://localhost:8501. `docker compose up` runs the exchange in a container.

To see the order book without a server, run `python examples/quick_start.py`.

## Parts

| Part | Where |
|---|---|
| Limit order book: price-time priority, partial fills, limit and market orders | `src/lob/order_book.py` |
| The same book in C++, optional | [`core/cpp/`](../core/cpp/README.md) |
| Simulated prices and order flow | `src/lob/simulated_market.py` |
| REST and WebSocket API | `src/interface/trading_interface.py` |
| Position, loss, rate and size limits | `src/risk/risk_manager.py` |
| Market makers, and the client that connects them | `src/strategies/` |
| Features from the order book | `src/features/microstructure.py` |
| Training environment for the RL agent | `src/rl/lob_env.py` |
| Tick replay and P&L metrics | `src/backtest/replay.py`, `src/metrics/performance.py` |

## Market makers

| `--strategy` | How it quotes |
|---|---|
| `symmetric` | A fixed distance either side of mid |
| `inventory_skew` | The same, with both quotes shifted to work off its position |
| `adaptive` | Wider when recent prices have moved more |
| `rl` | With an agent you trained: add `--model-path models/rl_mm_agent.zip` ([guide](RL_AGENT_GUIDE.md)) |

`--half-spread` (dollars from mid, default 0.02), `--quote-size` (default 1) and `--quote-interval`
(seconds, default 0.5) change the quotes. The simulated market quotes 0.03 from its fair price, so
wider quotes rarely trade. To run several at once, give each its own `--client-id`.

## API

| Request | What it does |
|---|---|
| `GET /book` | Bids, asks, mid and spread |
| `POST /order` | Send a limit or market order |
| `GET /order/{order_id}` | Status of an order |
| `POST /cancel/{order_id}` | Cancel an order |
| `GET /fills/{client_id}` | A client's fills |
| `GET /risk/{client_id}` | A client's position, P&L, and whether it is blocked |
| `GET /health` | Is the exchange up? |
| `ws://127.0.0.1:8000/ws/md` | The book, 10 times a second |
| `ws://127.0.0.1:8000/ws/fills/{client_id}` | A client's fills as they happen |

```bash
curl -X POST http://127.0.0.1:8000/order -H "Content-Type: application/json" \
  -d '{"client_id": "me", "side": "buy", "type": "limit", "price": 100.0, "size": 5}'
curl http://127.0.0.1:8000/risk/me
```

## Limits

Set in `scripts/simulator/run_interface.py`, for each client:

- 100 shares long or short. Resting orders are not counted, so several filling at once can go past
  it.
- 50 shares an order, 100 orders a second, and a limit price within 5% of mid.
- A $1,000 loss, realized and unrealized together. After that, the client's orders are refused.

## Real prices

```bash
python scripts/simulator/run_interface.py --data-source yahoo --symbol AAPL
```

The mid is then the last price from Yahoo Finance, fetched every second. The spread (0.1%) and the
depth are still made up, because Yahoo gives neither. `--data-source alphavantage --api-key …` does
the same with Alpha Vantage, but asking every second soon uses up a free key.

## Dashboard

| Page | What it does |
|---|---|
| Order book | Shows the book, sends orders, and shows any client's position and P&L |
| Market makers | Gives the command that starts one |
| Options | Black-Scholes price and Greeks |
| Value at risk | VaR and expected shortfall |
| Pairs | Cointegration test and spread between two series |
| Portfolio | Mean-variance, minimum-variance and risk-parity weights |
| Regimes | Labels a price series by volatility, trend and direction |

Only the first needs the exchange running. Value at risk, Pairs and Regimes run on simulated data.

## Port 8000 is in use

```bash
lsof -ti:8000 | xargs kill
```
