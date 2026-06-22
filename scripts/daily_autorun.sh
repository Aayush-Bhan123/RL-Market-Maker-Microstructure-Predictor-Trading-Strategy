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
# ─────────────────────────────────────────────────────────────────
set -euo pipefail

PROJ_DIR="/Users/aayushbhan/RL-Market-Maker-Microstructure-Predictor-Trading-Strategy"
cd "$PROJ_DIR"
source .venv/bin/activate

LOG_DIR="$PROJ_DIR/data/live_sessions"
DATE=$(TZ="America/New_York" date +%Y-%m-%d)
RUN_LOG="$LOG_DIR/autorun_${DATE}.log"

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
ZSCORE_OVERRIDE="${ZSCORE_OVERRIDE:-2.0}"           # |z| to override RL and enter on z-score alone (0 = off)

mkdir -p "$LOG_DIR"

echo "═══════════════════════════════════════════════" >> "$RUN_LOG"
echo "Daily Autorun — $DATE" >> "$RUN_LOG"
echo "Signal mode: $SIGNAL_MODE | RL timesteps: $RL_TIMESTEPS | RL tf: $RL_TIMEFRAME" >> "$RUN_LOG"
echo "Multi-tf: $MULTI_TIMEFRAME (intraday $INTRADAY_TIMEFRAME) | Overnight: flatten if P&L below $OVERNIGHT_FLATTEN_PNL after $OVERNIGHT_CHECK_AFTER ET (hard=$HARD_FLATTEN)" >> "$RUN_LOG"
echo "Started: $(TZ='America/New_York' date '+%H:%M:%S ET')" >> "$RUN_LOG"
echo "═══════════════════════════════════════════════" >> "$RUN_LOG"

# ─── Step 1: Pre-train RL models (skip for pure z-score mode) ───
if [ "$SIGNAL_MODE" != "zscore" ]; then
    if [ "$MULTI_TIMEFRAME" = "1" ]; then
        echo "[1/3] Pre-training MULTI-TIMEFRAME RL models ($RL_TIMESTEPS steps/pair; daily + $INTRADAY_TIMEFRAME)..." >> "$RUN_LOG"
        # Don't abort the whole day if a single pair fails to train.
        python3 scripts/pretrain_rl.py \
            --timesteps "$RL_TIMESTEPS" \
            --multi-timeframe \
            --intraday-timeframe "$INTRADAY_TIMEFRAME" \
            --intraday-days "$RL_INTRADAY_DAYS" \
            >> "$RUN_LOG" 2>&1 || \
            echo "  [WARN] pretrain step had errors; continuing with any cached models." >> "$RUN_LOG"
    else
        echo "[1/3] Pre-training RL models ($RL_TIMESTEPS steps/pair, tf=$RL_TIMEFRAME)..." >> "$RUN_LOG"
        # Don't abort the whole day if a single pair fails to train.
        python3 scripts/pretrain_rl.py \
            --timesteps "$RL_TIMESTEPS" \
            --timeframe "$RL_TIMEFRAME" \
            --intraday-days "$RL_INTRADAY_DAYS" \
            >> "$RUN_LOG" 2>&1 || \
            echo "  [WARN] pretrain step had errors; continuing with any cached models." >> "$RUN_LOG"
    fi
else
    echo "[1/3] Skipping RL pretrain (zscore mode)." >> "$RUN_LOG"
fi

# ─── Step 2: Run the session (waits for market open, runs until close) ───
echo "[2/3] Starting $SIGNAL_MODE session..." >> "$RUN_LOG"
# Assemble optional feature flags (empty string => flag omitted).
MTF_FLAG=""
if [ "$MULTI_TIMEFRAME" = "1" ]; then MTF_FLAG="--multi-timeframe"; fi
HARD_FLAG=""
if [ "$HARD_FLATTEN" = "1" ]; then HARD_FLAG="--hard-flatten"; fi
# Don't let a session crash skip the end-of-day report.
python3 scripts/monday_session.py \
    --signal-mode "$SIGNAL_MODE" \
    $MTF_FLAG \
    --zscore-override="$ZSCORE_OVERRIDE" \
    --overnight-flatten-pnl="$OVERNIGHT_FLATTEN_PNL" \
    --overnight-check-after="$OVERNIGHT_CHECK_AFTER" \
    $HARD_FLAG \
    2>&1 | tee -a "$RUN_LOG" || \
    echo "  [WARN] session exited non-zero; generating report from whatever was logged." >> "$RUN_LOG"

echo "" >> "$RUN_LOG"
echo "Session ended: $(TZ='America/New_York' date '+%H:%M:%S ET')" >> "$RUN_LOG"

# ─── Step 3: Generate daily PDF report ───
echo "[3/3] Generating PDF report..." >> "$RUN_LOG"
python3 scripts/generate_daily_report.py --date "$DATE" 2>&1 | tee -a "$RUN_LOG"

echo "Autorun complete." >> "$RUN_LOG"
