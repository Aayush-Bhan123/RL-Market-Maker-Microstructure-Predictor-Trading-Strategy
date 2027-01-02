# Paper-trading bot: how it runs

What it trades and when is in the [README](../README.md#the-bot). This page covers running it.
Everything here uses paper accounts.

## Schedule

Three launchd jobs start everything, on a Mac set to Eastern time (a [server](#run-it-on-a-server-instead)
can do it too):

| When | Job | Runs |
|---|---|---|
| Weekdays 09:15 | `com.aayush.pairs-trading-bot` | `scripts/daily_autorun.sh` |
| Weekdays 09:25 | `com.aayush.futures-orb-paper` | `scripts/run_orb_live_paper.py` |
| Sunday 17:00 | `com.aayush.pairs-universe-scan` | `scripts/weekend_scan.sh`, which picks the week's pairs |

These jobs use the paths of those three files, so leave them where they are.

`daily_autorun.sh` runs the scripts in `scripts/live/` in this order:

| Step | Script | What it does |
|---|---|---|
| 1 | `premarket_check.py` | Checks the account, the market calendar, git, disk and battery, and runs the tests. It warns, and never stops the day. |
| 2 | `pretrain_rl.py` | Off with the pairs. Trains the models for every pair that passes the cointegration test |
| 3 | `sector_rotation.py` | Off. Mondays: buys the two strongest sector ETFs and shorts the two weakest |
| | `vol_meanrev.py` | Shorts VXX when it is 30% above its 20-day average |
| | `gap_fade.py` | Off. Bets against overnight gaps of 5% or more; checks every 15 minutes until the close |
| | `factor_model.py` | Ranks stocks by predicted return; retrains on Mondays. Places no orders. |
| | `news_signal.py` | Scores the news on each stock. Places no orders. |
| 4 | `monday_session.py` | Watches the daily loss limit and closes positions at the end of the day. Trades the pairs when they are on. Despite its name, it runs every day. |
| 5 | `generate_daily_report.py` | Writes the day's PDF report |
| 6 | `daily_review.py` | Checks the logs for known problems, writes a short brief, and shows a notification |

The pairs, the sector rotation and the gap fade are off since December 31, 2026, because they
[lose money on ten years of prices](../reports/bot_ten_years/README.md).

If the day's loss reaches $200, every position closes within a minute or two, and nothing new opens
until the next day. On other days, positions outside the pairs close at 15:50, except those of the
[trading desk](#the-trading-desk).

## The trading desk

`scripts/live/desk.py` looks for trades that last days. Except for the [month-end bonds](#month-end-bonds)
and the [day trades in SPY and QQQ](#day-trades-in-spy-and-qqq-on-trial), it buys nothing without your yes. You are the
head trader; the rooms do the rest, 45 minutes after every close:

| Room | What it does |
|---|---|
| Scanning | Which of 113 stocks and 31 funds do five fixed rules want to buy at the next open? |
| News | What was written about them since the day before, and is it good or bad? |
| Testing | 10,000 ways each trade could end, made of the stock's own days of the last two years. And how the rules do since January 4, 2027, against simply holding the same stocks |
| Risk | The size: a trade that hits its stop costs 1% of the account, five trades at most, a fifth of the money each |
| Trading | Buys at the next open what you said yes to, and sells it at the rule's stop, target or time limit |

A rule may trade once it has passed [the ten-year test](../reports/desk_rules/README.md). None of the five
has, so the desk watches and keeps score. Switch **practice** on to say yes to their ideas anyway, with paper
money.

You answer with the buttons in the alerts on your phone: buy, skip, or switch practice on or off. On an
iPhone, hold an alert down to see its buttons.

The screen, one page with all the rooms, is `docs/desk/index.html`. GitHub Pages puts it online (Settings,
Pages, branch `main`, folder `/docs`), and every alert has a link to it. It only shows: ntfy.sh takes no
messages from pages on github.io. The page itself holds no data. The link ends in a secret name, under which
the desk sends what the page shows and reads your answers. Anyone with the link can see the desk, and could
answer it, so keep it to yourself. The live prices at the top come with your Alpaca key, from one exchange
(IEX), every three minutes while the market is open.

Its trades stay open overnight: the 15:50 close leaves them alone. The daily loss limit closes them too.

The desk runs on the server, all day. On a Mac, `python scripts/live/desk.py run` does the same.

### Month-end bonds

The one rule that passed its tests, [on futures and on funds](../reports/futures_classics/README.md). It
buys TLT, a fund of US government bonds of 20 years and more. Three minutes before the close that comes
before the last three trading days of a month, the desk buys it with 90% of the account, but never with
borrowed money. Three minutes before the month's last close it sells. There is no stop, because the rule was
tested without one; the daily loss limit still applies.

You said yes to the rule on January 1, 2027, so the desk does not ask every month. On the day it buys, an
alert comes in the morning with a button that switches the rule off. It can be switched on again the same way.

### Day trades in SPY and QQQ, on trial

The second rule that passed its tests, [on futures and on the fund SPY](../reports/futures_flows/README.md).
Nearly all of its gain came from 2018 to 2024, so it is on trial. Half of the money is for SPY and half for
QQQ, which joined on January 2, 2027, before the first trade. Every half hour from 10:00 to 15:30 the desk
looks at each of the two: has it moved more than is usual for the hour? If so, the desk goes along: it buys,
or sells short when the move is down. Otherwise it is out. At 15:55 it is always out, and days with an early
close are skipped.

It only uses money that is not in other trades and never borrows, so it waits while the money is in bonds. It
buys whole shares, so a small account holds a bit less than half in each. There is one alert on days when it
traded, with a button that switches it off. The daily loss limit applies, too. It stops by itself when the two
together have lost 5% of what the account had at the start, and after June 30, 2027 it tells you how it went.
`src/live/desk_trial.py` has the code, and decides with the same function as the test.

An account has one position in a fund, so SPY, QQQ and TLT have to stay out of the pairs if those are switched
on again.

## Change a setting

The settings are at the top of `daily_autorun.sh`, with a comment on each. The scheduled run uses the
defaults written there. To change one for a single run, set it on the command line:

```bash
VOL_MEANREV=0 bash scripts/daily_autorun.sh
```

| Setting | Default | |
|---|---|---|
| `SIGNAL_MODE` | `hybrid` | `zscore` uses no model, `rl` only the model |
| `ZSCORE_OVERRIDE` | 2.0 | Enter without the model from this many standard deviations; 0 turns it off |
| `MAX_HOLDING_DAYS` | 7 | Close older pairs |
| `PAIRS`, `SECTOR_ROTATION`, `GAP_FADE` | 0 | Off since December 31, 2026; 1 turns the strategy on |
| `VOL_MEANREV` | 1 | 0 turns the VXX trade off |
| `INTRADAY_SCALP`, `ORDER_FLOW` | 0 | Off since July 18 |
| `FACTOR_TRADE`, `NEWS_OVERLAY` | 0 | 1 lets the factor ranking, or the news score, affect trades |
| `WEEKEND_FLATTEN` | 1 | Close everything before a weekend or holiday |

## Run something by hand

```bash
python scripts/live/today_pnl.py                               # today's P&L and fills
python dashboard/live_trading.py                               # live chart, at http://127.0.0.1:8050
python scripts/live/monday_session.py --dry-run --no-wait      # a session that places no orders
python scripts/live/scan_universe.py --dry-run                 # the pairs a new scan would pick
python scripts/run_orb_live_paper.py --check                   # test the Interactive Brokers connection
python scripts/run_orb_live_paper.py --flatten-now             # close the futures position
```

`scripts/live/start_monday.sh` starts a session and the live chart together.
`scripts/live/run_alpaca_paper_pairs.py` trades a single pair.

## Files it writes

None of these are in git.

| Where | What |
|---|---|
| `data/live_sessions/` | Logs: `autorun_<date>.log` for the whole day, `session_<date>.jsonl` for the pairs bot, and one for each other strategy |
| `data/strategy_state/` | What has to survive a restart, such as open gap trades |
| `data/desk/` | The trading desk's book, with its ideas and trades, and the secret name of its screen |
| `models/rl/`, `models/factor_model.json` | The trained models |
| `reports/session_report_<day>.pdf`, `reports/agent/` | The daily report and brief |
| `reports/factor_signal_latest.csv`, `reports/news_signal_latest.csv` | The latest rankings |

`config/selected_pairs.json`, the week's pairs, is in git.

## Set it up on another Mac

1. Set up the repo and `.env` as in the [README](../README.md#setup), and set the clock to Eastern
   time.
2. Run `brew install libomp`, which the factor model needs. It trains itself on the first run.
3. Put your own path in the three files in `deploy/`, then install each one:

   ```bash
   mkdir -p data/live_sessions
   cp deploy/com.aayush.pairs-trading-bot.plist ~/Library/LaunchAgents/
   launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.aayush.pairs-trading-bot.plist
   ```

   `launchctl bootout gui/$(id -u)/com.aayush.pairs-trading-bot` turns it off again.
4. For the futures job, log in to TWS or IB Gateway with a paper account that has real-time CME data.
   It waits up to two hours for the login.

Optional: with `ANTHROPIC_API_KEY` in `.env`, Claude scores the news; without it, a word list does.
The daily brief is written with Claude Code if it is installed, and is a plain summary if not.

## Run it on a server instead

Then nothing depends on a Mac being awake. These steps use Google Cloud in the browser, but any
Ubuntu 24.04 server with 2 GB of memory and 20 GB of disk will do.

1. In Google Cloud, [create an instance](https://console.cloud.google.com/compute/instancesAdd) with
   these settings. A project of its own keeps it apart from your other work.

   | Page | Choose |
   |---|---|
   | Machine configuration | Name `trading-bot`, series E2, machine type `e2-small` (2 GB) |
   | OS and storage | Ubuntu 24.04 LTS (x86/64), a 20 GB balanced disk |
   | Data protection | No backups |
   | Observability | No Ops Agent; the bot needs the memory |
   | Security | No service account; the bot uses nothing else in the project |
   | Advanced, Automation | This startup script |

   ```bash
   #!/bin/bash
   # Google runs this at every start: the first time to set the bot up, then to get its latest version.
   if [ -e /usr/local/bin/bot ]; then
       /usr/local/bin/bot update
   else
       curl -fsSL https://raw.githubusercontent.com/Aayush-Bhan123/RL-Market-Maker-Microstructure-Predictor-Trading-Strategy/main/deploy/server/setup.sh | bash
   fi
   ```

2. Create it and give it 15 minutes; a new server can be slow. Then press **SSH** next to it in the
   list and type `bot keys`. Paste the key and secret of your paper account, or all the `ALPACA_`
   lines of a `.env` at once. It checks them and turns the bot on.
3. Type `bot alerts` to get the pre-market check and the daily review on your phone.
4. Turn the bot off everywhere else. Two machines on one account would both trade. On the Mac,
   delete `com.aayush.pairs-trading-bot.plist` and `com.aayush.pairs-universe-scan.plist` from
   `~/Library/LaunchAgents` and restart it.

Generate new keys for the server and give them to nothing else. Alpaca drops the old pair at that
moment, so the Mac can no longer trade even before step 4.

Switch over before 07:30 or after the close; keys entered in between start the bot the next morning.
The server takes over the pairs that are open and on its list, and closes anything else at 15:50.

| Command | |
|---|---|
| `bot status` | Is it on, when does it run next, and how is today going |
| `bot log` | Watch the latest log |
| `bot update` | Get the latest version now. It runs the tests first, which takes about six minutes. |
| `bot off`, `bot on` | Stop trading, and start again. `off` leaves open positions open. |

The server differs from the Mac in three ways:

- It starts at 07:30, because the tests and the training take about an hour on a small server.
- At 07:15 it gets the latest code from GitHub, and keeps it only if its tests pass. A change to these
  times arrives with `bot update`, or when you restart the server.
- It does not run the futures job, which needs TWS or IB Gateway with a login.

The setup is in `deploy/server/`. If `bot` is not found, the setup is still running or stopped on an
error; `tail /var/log/trading-bot-setup.log` shows which. On Google Cloud, restarting the server tries
again.

On AWS Lightsail, choose Linux, **OS Only**, **Ubuntu 24.04**, **Dual-stack** and the 2 GB plan, and
paste the same script under **Add launch script**.
