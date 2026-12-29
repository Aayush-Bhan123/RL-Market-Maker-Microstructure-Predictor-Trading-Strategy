#!/bin/bash
# Launch Monday's full-day trading session + live dashboard.
# Usage: ./scripts/live/start_monday.sh [--dry-run] [--use-rl]
#
# This starts two processes:
#   1. The dashboard (background) at http://127.0.0.1:8050
#   2. The trading session (foreground) — Ctrl+C to stop
#
# PREREQUISITES:
#   source .venv/bin/activate   (or the packages must be in your python path)

set -e
cd "$(dirname "$0")/../.."

# Activate venv if available
if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
fi

echo "=============================================="
echo "  MONDAY TRADING SESSION LAUNCHER"
echo "=============================================="

# Start dashboard in background
echo "Starting live dashboard on http://127.0.0.1:8050 ..."
python3 dashboard/live_trading.py &
DASH_PID=$!
echo "  Dashboard PID: $DASH_PID"

# Trap to kill dashboard when session ends
trap "echo 'Stopping dashboard...'; kill $DASH_PID 2>/dev/null; exit" INT TERM EXIT

sleep 2
echo ""
echo "Dashboard running. Opening browser..."
open http://127.0.0.1:8050 2>/dev/null || true
echo ""

# Start trading session (foreground)
python3 scripts/live/monday_session.py "$@"
