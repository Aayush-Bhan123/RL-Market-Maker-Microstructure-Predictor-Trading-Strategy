#!/bin/bash
# ─────────────────────────────────────────────────────────────────
# daily_autorun.sh — Automated daily trading session + PDF report
# Scheduled via launchd to run at 9:15 AM ET every weekday
#
# Flow each morning:
#   1. Pre-train RL signal models on each pair's recent bars (only
#      cointegrated pairs get a model; rest are skipped by the gate).
#   2. Run the full-day session in HYBRID mode
#      (cointegration gate + z-score confirmation + RL timing).
#   3. Generate the daily PDF report after close.
# Around that: a pre-market check first and a daily review last (macOS alerts).
# ─────────────────────────────────────────────────────────────────
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJ_DIR"
source .venv/bin/activate

# Keep the Mac awake until this script exits. The Mac sleeps after 1 minute idle, which
# froze the session mid-day (Dec 9 and Dec 11 stopped with no error). A closed lid on
# battery still puts it to sleep. A server has no caffeinate, and does not sleep.
if command -v caffeinate > /dev/null; then
    caffeinate -is -w $$ &
fi

# Write the background strategies' output as it happens. Python buffered it, so when the
# autorun stopped them at the close their logs were lost (gap fade on Dec 18 was empty).
export PYTHONUNBUFFERED=1

# One thread for PyTorch and XGBoost. The bot's networks are tiny, so more threads mostly wait for
# each other. On a small shared server that made the training up to three times slower.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

# Export every var in .env so background strategy scripts inherit the
# Alpaca credentials (monday_session.py reads .env on its own, but the
# Tier-1/2/3 scripts launched in the background only read os.environ).
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

LOG_DIR="$PROJ_DIR/data/live_sessions"
DATE=$(TZ="America/New_York" date +%Y-%m-%d)
RUN_LOG="$LOG_DIR/autorun_${DATE}.log"

# ─── What trades ───
# Off since Dec 31, 2026: on ten years of prices these three lose money, even before costs
# (reports/bot_ten_years/README.md). 1 switches one back on.
PAIRS="${PAIRS:-0}"
SECTOR_ROTATION="${SECTOR_ROTATION:-0}"
GAP_FADE="${GAP_FADE:-0}"

# ─── Tunables (override via environment when launching manually) ───
SIGNAL_MODE="${SIGNAL_MODE:-hybrid}"   # zscore | rl | hybrid
RL_TIMESTEPS="${RL_TIMESTEPS:-50000}"  # PPO timesteps per pair during pretrain
RL_TIMEFRAME="${RL_TIMEFRAME:-5Min}"   # 1Day | 1Min | 5Min | 15Min | 30Min | 1Hour
RL_INTRADAY_DAYS="${RL_INTRADAY_DAYS:-30}"  # days of intraday history for RL training

# ─── Multi-timeframe RL (roadmap #6): daily direction + intraday timing ───
MULTI_TIMEFRAME="${MULTI_TIMEFRAME:-1}"            # 1 = train & use daily+intraday slot models
INTRADAY_TIMEFRAME="${INTRADAY_TIMEFRAME:-15Min}" # intraday timing-slot bar size

# ─── Overnight risk management (roadmap #7) ───
OVERNIGHT_FLATTEN_PNL="${OVERNIGHT_FLATTEN_PNL:--100}"   # flatten if session P&L < this after the cutoff
OVERNIGHT_CHECK_AFTER="${OVERNIGHT_CHECK_AFTER:-15:45}"  # ET time to begin end-of-day risk checks
HARD_FLATTEN="${HARD_FLATTEN:-0}"                 # 1 = always flatten into the close (unconditional)
WEEKEND_FLATTEN="${WEEKEND_FLATTEN:-1}"           # 1 = always flatten into Friday's close (weekend gap risk)
WEEKEND_FLATTEN_AFTER="${WEEKEND_FLATTEN_AFTER:-15:55}"  # ET time for the Friday-only weekend flatten
# Jul 7 fix: Mon-Thu flatten of NON-PAIR sleeve positions to kill unhedged
# single-name overnight gap risk. Pairs are preserved.
WEEKNIGHT_SLEEVE_FLATTEN="${WEEKNIGHT_SLEEVE_FLATTEN:-1}"
WEEKNIGHT_SLEEVE_FLATTEN_AFTER="${WEEKNIGHT_SLEEVE_FLATTEN_AFTER:-15:50}"
# Shared late-day entry cutoff for ALL sleeves (scalp, gap-fade, order-flow).
# Read by src/live/halt_flag.late_entry_blocked() as env SLEEVE_LATE_ENTRY_CUTOFF.
export SLEEVE_LATE_ENTRY_CUTOFF="${SLEEVE_LATE_ENTRY_CUTOFF:-15:00}"
ZSCORE_OVERRIDE="${ZSCORE_OVERRIDE:-2.0}"           # |z| to override RL and enter on z-score alone (0 = off)
MAX_HOLDING_DAYS="${MAX_HOLDING_DAYS:-7}"           # stale-pair calendar-day exit (0 = disabled)

# ─── Profit-lock / trailing high-water stop (closes a winner that's giving back too much) ───
# Today's NVDA/AMD ran to +$460 unrealized then closed at +$159. With these
# settings the pair would have exited around +$300 (gave back 35% of the
# $460 peak), banking the lion's share of the move instead of watching it
# fade. Set PROFIT_LOCK_ARM=0 to disable.
PROFIT_LOCK_ARM="${PROFIT_LOCK_ARM:-50}"             # arm once a pair is up this many $
PROFIT_LOCK_GIVEBACK="${PROFIT_LOCK_GIVEBACK:-0.35}" # exit after giving back 35% of peak gain
PROFIT_LOCK_MIN_LOCK="${PROFIT_LOCK_MIN_LOCK:-25}"   # don't lock unless >=$25 of profit is preserved

# ─── Momentum overlay (Tier-1 profit-maxing) ───
MOMENTUM_FILTER="${MOMENTUM_FILTER:-1}"             # 1 = block entries that fight SPY trend / leg-momentum
MOMENTUM_LOOKBACK_DAYS="${MOMENTUM_LOOKBACK_DAYS:-5}"
MOMENTUM_SPY_THRESHOLD="${MOMENTUM_SPY_THRESHOLD:-0.02}"  # |SPY return| above which to enforce trend alignment

# ─── Intraday 5-min scalp loop (Tier-1) ───
INTRADAY_SCALP="${INTRADAY_SCALP:-0}"               # 1 = run scalp loop in parallel with main session (DISABLED Jul 18: fights the pairs bot on the same legs)
SCALP_NOTIONAL="${SCALP_NOTIONAL:-100}"             # $ per leg per scalp
SCALP_ZSCORE="${SCALP_ZSCORE:-2.0}"                 # entry |z| threshold on 5-min spread
SCALP_EXIT_Z="${SCALP_EXIT_Z:-0.5}"                 # exit when |z| reverts below this
SCALP_MAX_HOLD_MIN="${SCALP_MAX_HOLD_MIN:-60}"      # max minutes to hold any scalp

# ─── Tier-2: Sector ETF rotation (weekly) ───
ROTATION_NOTIONAL="${ROTATION_NOTIONAL:-300}"       # $ per leg
ROTATION_TOP="${ROTATION_TOP:-2}"                   # # of top-momentum ETFs to long
ROTATION_BOTTOM="${ROTATION_BOTTOM:-2}"             # # of bottom-momentum ETFs to short
ROTATION_LOOKBACK="${ROTATION_LOOKBACK:-20}"        # momentum lookback (days)

# ─── Tier-2: VXX vol mean-reversion (daily) ───
VOL_MEANREV="${VOL_MEANREV:-1}"                     # 1 = enable VXX vol-selling
VOL_NOTIONAL="${VOL_NOTIONAL:-300}"                 # $ short notional
VOL_SPIKE_PCT="${VOL_SPIKE_PCT:-0.30}"              # VXX must be this % above its 20d MA to enter
VOL_STOP_LOSS_PCT="${VOL_STOP_LOSS_PCT:-0.10}"      # cover if VXX rises this % from entry

# ─── Tier-2: Overnight gap fade (continuous) ───
GAP_NOTIONAL="${GAP_NOTIONAL:-200}"                 # $ per fade trade
GAP_THRESHOLD="${GAP_THRESHOLD:-0.05}"              # min |overnight gap| to fade
GAP_STOP_LOSS_PCT="${GAP_STOP_LOSS_PCT:-0.03}"      # adverse stop
GAP_TAKE_PROFIT_FILL="${GAP_TAKE_PROFIT_FILL:-0.50}" # exit on this fraction of gap fill
GAP_MAX_HOLD_DAYS="${GAP_MAX_HOLD_DAYS:-3}"
GAP_MAX_CONCURRENT="${GAP_MAX_CONCURRENT:-5}"
GAP_POLL_SECONDS="${GAP_POLL_SECONDS:-900}"         # 15-min poll interval

# ─── Tier-3: Order-flow / tape reading (WebSocket, background) ───
ORDER_FLOW="${ORDER_FLOW:-0}"                       # 1 = stream the tape & follow block trades (DISABLED Jul 18: 121 trades/wk, structurally toxic on IEX-only latency)
FLOW_NOTIONAL="${FLOW_NOTIONAL:-150}"               # $ per follow trade
FLOW_HOLD_SECONDS="${FLOW_HOLD_SECONDS:-120}"       # hold window after following a block (1-5 min)
FLOW_MIN_BLOCK_NOTIONAL="${FLOW_MIN_BLOCK_NOTIONAL:-25000}"  # $ size for a print to count as a block
FLOW_SIZE_MULT="${FLOW_SIZE_MULT:-3.0}"             # print must be >= this x the recent 90th-pct size
FLOW_MAX_CONCURRENT="${FLOW_MAX_CONCURRENT:-4}"     # max simultaneous follow positions
FLOW_MAX_TRADES_DAY="${FLOW_MAX_TRADES_DAY:-40}"    # daily follow-trade cap
FLOW_STOP_LOSS_PCT="${FLOW_STOP_LOSS_PCT:-0.01}"    # adverse stop (1%)
FLOW_TAKE_PROFIT_PCT="${FLOW_TAKE_PROFIT_PCT:-0.015}" # quick profit target (1.5%)

# ─── Tier-3: ML factor model (cross-sectional, signal-only by default) ───
# NOTE: technical-only factors show a weak/unstable holdout edge, so live
# trading defaults OFF — the model still publishes a daily long/short
# ranking artifact (reports/factor_signal_latest.csv) for review. Flip
# FACTOR_TRADE=1 once a fundamental data source is wired into
# src/features/factor_features.py:fundamental_features().
FACTOR_MODEL="${FACTOR_MODEL:-1}"                   # 1 = produce the daily factor ranking
FACTOR_TRADE="${FACTOR_TRADE:-0}"                   # 1 = also trade the long/short book (default OFF)
FACTOR_RETRAIN_MONDAY="${FACTOR_RETRAIN_MONDAY:-1}" # 1 = retrain the model each Monday
FACTOR_HISTORY_DAYS="${FACTOR_HISTORY_DAYS:-600}"   # daily bars of history for training
FACTOR_TOP_N="${FACTOR_TOP_N:-6}"                   # names to long (top decile)
FACTOR_BOTTOM_N="${FACTOR_BOTTOM_N:-6}"             # names to short (bottom decile)
FACTOR_NOTIONAL="${FACTOR_NOTIONAL:-200}"           # $ per name (only used when FACTOR_TRADE=1)

# ─── Tier-4: News structural-break overlay (Claude / lexicon) ───
# Publishes a daily per-symbol news score (reports/news_signal_latest.csv)
# from Alpaca's free news feed, scored by Claude when ANTHROPIC_API_KEY is
# set (else a free lexicon fallback). The OVERLAY — gating live pair trades
# on material catalysts — defaults OFF (gate-only, opt-in). Flip
# NEWS_OVERLAY=1 to let a live earnings/guidance/M&A/legal catalyst on a
# leg block opening (and exit) that pair, since cointegration may break.
NEWS_SIGNAL="${NEWS_SIGNAL:-1}"                     # 1 = publish the daily news ranking artifact
NEWS_OVERLAY="${NEWS_OVERLAY:-0}"                   # 1 = gate/exit live pairs on material catalysts (default OFF)
NEWS_EXIT_ON_CATALYST="${NEWS_EXIT_ON_CATALYST:-1}" # 1 = also exit an OPEN pair on a catalyst (else entry-only)
NEWS_MIN_INTENSITY="${NEWS_MIN_INTENSITY:-0.5}"     # min news-flow intensity on a leg before the gate fires
NEWS_LOOKBACK_HOURS="${NEWS_LOOKBACK_HOURS:-48}"    # how far back to pull headlines
NEWS_REFRESH_MINUTES="${NEWS_REFRESH_MINUTES:-30}"  # intraday re-score cadence when overlay is ON (0 = pre-session only)

mkdir -p "$LOG_DIR"

echo "═══════════════════════════════════════════════" >> "$RUN_LOG"
echo "Daily Autorun — $DATE" >> "$RUN_LOG"
echo "On (1) or off (0): pairs $PAIRS, sector rotation $SECTOR_ROTATION, VXX short $VOL_MEANREV, gap fade $GAP_FADE" >> "$RUN_LOG"
echo "Signal mode: $SIGNAL_MODE | RL timesteps: $RL_TIMESTEPS | RL tf: $RL_TIMEFRAME" >> "$RUN_LOG"
echo "Multi-tf: $MULTI_TIMEFRAME (intraday $INTRADAY_TIMEFRAME) | Overnight: flatten if P&L below $OVERNIGHT_FLATTEN_PNL after $OVERNIGHT_CHECK_AFTER ET (hard=$HARD_FLATTEN, weekend=$WEEKEND_FLATTEN@$WEEKEND_FLATTEN_AFTER, sleeve=$WEEKNIGHT_SLEEVE_FLATTEN@$WEEKNIGHT_SLEEVE_FLATTEN_AFTER, late-entry-cutoff=$SLEEVE_LATE_ENTRY_CUTOFF)" >> "$RUN_LOG"
echo "Started: $(TZ='America/New_York' date '+%H:%M:%S ET')" >> "$RUN_LOG"
echo "═══════════════════════════════════════════════" >> "$RUN_LOG"

# ─── Step 0: pre-market checks (alerts only; never stops the session) ───
if [ "${PREMARKET_CHECK:-1}" = "1" ]; then
    python3 scripts/live/premarket_check.py >> "$RUN_LOG" 2>&1 || \
        echo "  [WARN] pre-market check found problems; see above." >> "$RUN_LOG"
fi

# ─── Step 1: Pre-train RL models (only for pairs, and not in pure z-score mode) ───
if [ "$PAIRS" = "1" ] && [ "$SIGNAL_MODE" != "zscore" ]; then
    if [ "$MULTI_TIMEFRAME" = "1" ]; then
        echo "[1/3] Pre-training MULTI-TIMEFRAME RL models ($RL_TIMESTEPS steps/pair; daily + $INTRADAY_TIMEFRAME)..." >> "$RUN_LOG"
        # Don't abort the whole day if a single pair fails to train.
        python3 scripts/live/pretrain_rl.py \
            --timesteps "$RL_TIMESTEPS" \
            --multi-timeframe \
            --intraday-timeframe "$INTRADAY_TIMEFRAME" \
            --intraday-days "$RL_INTRADAY_DAYS" \
            >> "$RUN_LOG" 2>&1 || \
            echo "  [WARN] pretrain step had errors; continuing with any cached models." >> "$RUN_LOG"
    else
        echo "[1/3] Pre-training RL models ($RL_TIMESTEPS steps/pair, tf=$RL_TIMEFRAME)..." >> "$RUN_LOG"
        # Don't abort the whole day if a single pair fails to train.
        python3 scripts/live/pretrain_rl.py \
            --timesteps "$RL_TIMESTEPS" \
            --timeframe "$RL_TIMEFRAME" \
            --intraday-days "$RL_INTRADAY_DAYS" \
            >> "$RUN_LOG" 2>&1 || \
            echo "  [WARN] pretrain step had errors; continuing with any cached models." >> "$RUN_LOG"
    fi
else
    echo "[1/3] Skipping RL pretrain (pairs off, or zscore mode)." >> "$RUN_LOG"
fi

# ─── Step 2: Run the session (waits for market open, runs until close) ───
echo "[2/3] Starting $SIGNAL_MODE session..." >> "$RUN_LOG"
# Assemble optional feature flags (empty string => flag omitted).
MTF_FLAG=""
if [ "$MULTI_TIMEFRAME" = "1" ]; then MTF_FLAG="--multi-timeframe"; fi
HARD_FLAG=""
if [ "$HARD_FLATTEN" = "1" ]; then HARD_FLAG="--hard-flatten"; fi
# Friday-only weekend flatten is ON by default; only pass the disable flag when
# explicitly turned off. monday_session enforces the Friday-only condition.
WEEKEND_FLAG=""
if [ "$WEEKEND_FLATTEN" = "0" ]; then
    WEEKEND_FLAG="--no-weekend-flatten"
fi
# Weeknight sleeve flatten is ON by default (Jul 7 fix); only pass disable flag
# when explicitly turned off.
SLEEVE_FLATTEN_FLAG=""
if [ "$WEEKNIGHT_SLEEVE_FLATTEN" = "0" ]; then
    SLEEVE_FLATTEN_FLAG="--no-weeknight-sleeve-flatten"
fi
MOM_FLAG=""
if [ "$MOMENTUM_FILTER" = "1" ]; then MOM_FLAG="--momentum-filter"; fi
# The session runs without pairs too: it enforces the daily loss limit and the 15:50 close.
PAIRS_FLAG=""
if [ "$PAIRS" != "1" ]; then PAIRS_FLAG="--no-pairs"; fi

# ─── Step 2a: Launch intraday scalp loop in background ALONGSIDE main session ───
SCALP_PID=""
SCALP_LOG="$LOG_DIR/scalp_$DATE.log"
if [ "$INTRADAY_SCALP" = "1" ]; then
    echo "[2a/3] Launching intraday 5-min scalp loop in background -> $SCALP_LOG" >> "$RUN_LOG"
    python3 scripts/live/intraday_scalp.py \
        --notional "$SCALP_NOTIONAL" \
        --zscore "$SCALP_ZSCORE" \
        --exit-z "$SCALP_EXIT_Z" \
        --max-hold-min "$SCALP_MAX_HOLD_MIN" \
        --poll-seconds 300 \
        > "$SCALP_LOG" 2>&1 &
    SCALP_PID=$!
    echo "  Scalp PID: $SCALP_PID" >> "$RUN_LOG"
fi

# ─── Step 2b: Sector ETF rotation (one-shot, Mondays only) ───
ROTATION_LOG="$LOG_DIR/rotation_$DATE.log"
if [ "$SECTOR_ROTATION" = "1" ]; then
    echo "[2b/3] Sector rotation rebalance check -> $ROTATION_LOG" >> "$RUN_LOG"
    # Wait briefly for market open before running (rotation needs live quotes).
    (
        # In background so the main session can start immediately; rotation
        # will quietly exit if it's not Monday.
        sleep 60  # let market open settle
        python3 scripts/live/sector_rotation.py \
            --notional "$ROTATION_NOTIONAL" \
            --top "$ROTATION_TOP" \
            --bottom "$ROTATION_BOTTOM" \
            --lookback "$ROTATION_LOOKBACK" \
            > "$ROTATION_LOG" 2>&1 || \
            echo "  [WARN] sector rotation exited non-zero" >> "$RUN_LOG"
    ) &
fi

# ─── Step 2c: VXX vol mean-reversion (one-shot daily) ───
VOL_LOG="$LOG_DIR/vol_meanrev_$DATE.log"
if [ "$VOL_MEANREV" = "1" ]; then
    echo "[2c/3] VXX vol-meanrev daily check -> $VOL_LOG" >> "$RUN_LOG"
    (
        sleep 90  # let market open settle
        python3 scripts/live/vol_meanrev.py \
            --notional "$VOL_NOTIONAL" \
            --spike-pct "$VOL_SPIKE_PCT" \
            --stop-loss-pct "$VOL_STOP_LOSS_PCT" \
            > "$VOL_LOG" 2>&1 || \
            echo "  [WARN] vol_meanrev exited non-zero" >> "$RUN_LOG"
    ) &
fi

# ─── Step 2d: Gap-fade loop (background, runs all session) ───
GAP_PID=""
GAP_LOG="$LOG_DIR/gap_fade_$DATE.log"
if [ "$GAP_FADE" = "1" ]; then
    echo "[2d/3] Launching gap-fade loop in background -> $GAP_LOG" >> "$RUN_LOG"
    python3 scripts/live/gap_fade.py \
        --notional "$GAP_NOTIONAL" \
        --gap-threshold "$GAP_THRESHOLD" \
        --stop-loss-pct "$GAP_STOP_LOSS_PCT" \
        --take-profit-fill "$GAP_TAKE_PROFIT_FILL" \
        --max-hold-days "$GAP_MAX_HOLD_DAYS" \
        --max-concurrent "$GAP_MAX_CONCURRENT" \
        --poll-seconds "$GAP_POLL_SECONDS" \
        > "$GAP_LOG" 2>&1 &
    GAP_PID=$!
    echo "  Gap-fade PID: $GAP_PID" >> "$RUN_LOG"
fi

# ─── Step 2e: Order-flow tape reader (WebSocket, background all session) ───
FLOW_PID=""
FLOW_LOG="$LOG_DIR/order_flow_$DATE.log"
if [ "$ORDER_FLOW" = "1" ]; then
    echo "[2e/3] Launching order-flow tape reader in background -> $FLOW_LOG" >> "$RUN_LOG"
    python3 scripts/live/order_flow.py \
        --notional "$FLOW_NOTIONAL" \
        --hold-seconds "$FLOW_HOLD_SECONDS" \
        --min-block-notional "$FLOW_MIN_BLOCK_NOTIONAL" \
        --size-mult "$FLOW_SIZE_MULT" \
        --max-concurrent "$FLOW_MAX_CONCURRENT" \
        --max-trades-per-day "$FLOW_MAX_TRADES_DAY" \
        --stop-loss-pct "$FLOW_STOP_LOSS_PCT" \
        --take-profit-pct "$FLOW_TAKE_PROFIT_PCT" \
        > "$FLOW_LOG" 2>&1 &
    FLOW_PID=$!
    echo "  Order-flow PID: $FLOW_PID" >> "$RUN_LOG"
fi

# ─── Step 2f: ML factor model — retrain (Mon) + daily long/short ranking ───
FACTOR_LOG="$LOG_DIR/factor_$DATE.log"
if [ "$FACTOR_MODEL" = "1" ]; then
    echo "[2f/3] Factor model (trade=$FACTOR_TRADE) -> $FACTOR_LOG" >> "$RUN_LOG"
    (
        # xgboost needs the OpenMP runtime (Homebrew libomp) on macOS.
        export DYLD_LIBRARY_PATH="/opt/homebrew/opt/libomp/lib:${DYLD_LIBRARY_PATH:-}"
        DOW=$(TZ="America/New_York" date +%u)   # 1 = Monday
        if [ ! -f models/factor_model.json ] ||
            { [ "$FACTOR_RETRAIN_MONDAY" = "1" ] && [ "$DOW" = "1" ]; }; then
            echo "  Training the factor model (Mondays, and when there is none yet)..." >> "$FACTOR_LOG"
            python3 scripts/live/factor_model.py --mode train \
                --history-days "$FACTOR_HISTORY_DAYS" >> "$FACTOR_LOG" 2>&1 || \
                echo "  [WARN] factor model training failed; using the last one, if any." >> "$RUN_LOG"
        fi
        sleep 120  # let the market open so signal prices are fresh
        FACTOR_TRADE_FLAG=""
        if [ "$FACTOR_TRADE" = "1" ]; then FACTOR_TRADE_FLAG="--trade"; fi
        python3 scripts/live/factor_model.py --mode signal \
            --top-n "$FACTOR_TOP_N" \
            --bottom-n "$FACTOR_BOTTOM_N" \
            --notional "$FACTOR_NOTIONAL" \
            $FACTOR_TRADE_FLAG \
            >> "$FACTOR_LOG" 2>&1 || \
            echo "  [WARN] factor signal exited non-zero" >> "$RUN_LOG"
    ) &
fi

# ─── Step 2g: News structural-break overlay — publish daily artifact ───
NEWS_LOG="$LOG_DIR/news_$DATE.log"
if [ "$NEWS_SIGNAL" = "1" ] || [ "$NEWS_OVERLAY" = "1" ]; then
    echo "[2g/3] News overlay (overlay=$NEWS_OVERLAY) -> $NEWS_LOG" >> "$RUN_LOG"
    # Run synchronously so the artifact exists before the session loads it.
    python3 scripts/live/news_signal.py \
        --lookback-hours "$NEWS_LOOKBACK_HOURS" \
        >> "$NEWS_LOG" 2>&1 || \
        echo "  [WARN] news signal exited non-zero; overlay will be inert." >> "$RUN_LOG"
fi

# Intraday refresher: only worthwhile when the overlay actually consumes the
# artifact (NEWS_OVERLAY=1). Re-scores every NEWS_REFRESH_MINUTES so a catalyst
# breaking mid-session is caught by the in-place artifact reload in the bots.
NEWS_PID=""
if [ "$NEWS_OVERLAY" = "1" ] && [ "$NEWS_REFRESH_MINUTES" != "0" ]; then
    echo "[2g/3] Launching news refresher (every ${NEWS_REFRESH_MINUTES}min) -> $NEWS_LOG" >> "$RUN_LOG"
    python3 scripts/live/news_signal.py \
        --lookback-hours "$NEWS_LOOKBACK_HOURS" \
        --loop-minutes "$NEWS_REFRESH_MINUTES" \
        >> "$NEWS_LOG" 2>&1 &
    NEWS_PID=$!
    echo "  News refresher PID: $NEWS_PID" >> "$RUN_LOG"
fi

# Build the optional news-overlay flags for the session.
NEWS_FLAG=""
if [ "$NEWS_OVERLAY" = "1" ]; then
    NEWS_FLAG="--news-overlay --news-min-intensity=$NEWS_MIN_INTENSITY"
    if [ "$NEWS_EXIT_ON_CATALYST" != "1" ]; then
        NEWS_FLAG="$NEWS_FLAG --no-news-exit"
    fi
fi

# Don't let a session crash skip the end-of-day report.
python3 scripts/live/monday_session.py \
    $PAIRS_FLAG \
    --signal-mode "$SIGNAL_MODE" \
    $MTF_FLAG \
    --zscore-override="$ZSCORE_OVERRIDE" \
    --max-holding-days="$MAX_HOLDING_DAYS" \
    $MOM_FLAG \
    --momentum-lookback-days="$MOMENTUM_LOOKBACK_DAYS" \
    --momentum-spy-threshold="$MOMENTUM_SPY_THRESHOLD" \
    --overnight-flatten-pnl="$OVERNIGHT_FLATTEN_PNL" \
    --overnight-check-after="$OVERNIGHT_CHECK_AFTER" \
    --profit-lock-arm="$PROFIT_LOCK_ARM" \
    --profit-lock-giveback="$PROFIT_LOCK_GIVEBACK" \
    --profit-lock-min-lock="$PROFIT_LOCK_MIN_LOCK" \
    $NEWS_FLAG \
    $HARD_FLAG \
    $WEEKEND_FLAG \
    --weekend-flatten-after="$WEEKEND_FLATTEN_AFTER" \
    $SLEEVE_FLATTEN_FLAG \
    --weeknight-sleeve-flatten-after="$WEEKNIGHT_SLEEVE_FLATTEN_AFTER" \
    2>&1 | tee -a "$RUN_LOG" || \
    echo "  [WARN] session exited non-zero; generating report from whatever was logged." >> "$RUN_LOG"

# Ensure background loops are stopped after main session finishes
for PID_VAR in SCALP_PID GAP_PID FLOW_PID NEWS_PID; do
    PID_VAL=$(eval "echo \$$PID_VAR")
    if [ -n "$PID_VAL" ] && kill -0 "$PID_VAL" 2>/dev/null; then
        echo "Stopping $PID_VAR (PID $PID_VAL)..." >> "$RUN_LOG"
        kill "$PID_VAL" 2>/dev/null || true
        sleep 2
        kill -9 "$PID_VAL" 2>/dev/null || true
    fi
done

echo "" >> "$RUN_LOG"
echo "Session ended: $(TZ='America/New_York' date '+%H:%M:%S ET')" >> "$RUN_LOG"

# ─── Step 3: Generate daily PDF report ───
echo "[3/3] Generating PDF report..." >> "$RUN_LOG"
python3 scripts/live/generate_daily_report.py --date "$DATE" 2>&1 | tee -a "$RUN_LOG" || \
    echo "  [WARN] PDF report failed (no or incomplete session log)." >> "$RUN_LOG"

# ─── Step 4: daily review: checks, brief and a macOS notification ───
if [ "${DAILY_REVIEW:-1}" = "1" ]; then
    python3 scripts/live/daily_review.py --date "$DATE" >> "$RUN_LOG" 2>&1 || \
        echo "  [WARN] daily review failed." >> "$RUN_LOG"
fi

echo "Autorun complete." >> "$RUN_LOG"
