#!/bin/bash
# ─────────────────────────────────────────────────────────────────
# weekend_scan.sh — Weekly universe rotation (run Sunday via launchd)
#
# Scans the curated ~50-pair universe for the freshest cointegrated
# relationships and writes the top picks to config/selected_pairs.json.
# The weekday autorun (pretrain + session) then trades that selection.
# ─────────────────────────────────────────────────────────────────
set -euo pipefail

PROJ_DIR="/Users/aayushbhan/RL-Market-Maker-Microstructure-Predictor-Trading-Strategy"
cd "$PROJ_DIR"
source .venv/bin/activate

LOG_DIR="$PROJ_DIR/data/live_sessions"
DATE=$(TZ="America/New_York" date +%Y-%m-%d)
RUN_LOG="$LOG_DIR/universe_scan_${DATE}.log"

# ─── Tunables (override via environment when launching manually) ───
SCAN_TOP="${SCAN_TOP:-10}"          # how many pairs to select
SCAN_PVALUE="${SCAN_PVALUE:-0.20}"  # cointegration p-value gate
SCAN_LOOKBACK="${SCAN_LOOKBACK:-252}"  # daily bars per leg

mkdir -p "$LOG_DIR"

echo "═══════════════════════════════════════════════" >> "$RUN_LOG"
echo "Weekend Universe Scan — $DATE" >> "$RUN_LOG"
echo "Top: $SCAN_TOP | gate p<=$SCAN_PVALUE | lookback: $SCAN_LOOKBACK" >> "$RUN_LOG"
echo "Started: $(TZ='America/New_York' date '+%H:%M:%S ET')" >> "$RUN_LOG"
echo "═══════════════════════════════════════════════" >> "$RUN_LOG"

python3 scripts/live/scan_universe.py \
    --top "$SCAN_TOP" \
    --pvalue "$SCAN_PVALUE" \
    --lookback "$SCAN_LOOKBACK" >> "$RUN_LOG" 2>&1 \
    && echo "Scan OK: $(TZ='America/New_York' date '+%H:%M:%S ET')" >> "$RUN_LOG" \
    || echo "WARN: scan failed — keeping previous selection" >> "$RUN_LOG"
