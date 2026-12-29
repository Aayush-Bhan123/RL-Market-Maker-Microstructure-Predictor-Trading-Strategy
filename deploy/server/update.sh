#!/bin/bash
# Gets the latest code from GitHub, and keeps it only if its tests pass. A timer runs it before
# each session; `bot update` runs it by hand.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TMPDIR=/var/tmp # pip needs more room than some /tmp have

PAIRS=config/selected_pairs.json # the weekly scan on this server writes it, so it is not GitHub's
REQUIREMENTS=deploy/server/requirements.txt

switch_to() { # COMMIT
    local pairs before
    pairs=$(mktemp)
    before=$(cat "$REQUIREMENTS")
    cp "$PAIRS" "$pairs"
    git reset -q --hard "$1"
    cp "$pairs" "$PAIRS"
    rm "$pairs"
    if [ "$before" != "$(cat "$REQUIREMENTS")" ]; then
        .venv/bin/pip install -q --disable-pip-version-check --no-cache-dir -r "$REQUIREMENTS"
    fi
}

old=$(git rev-parse HEAD)
git fetch -q origin main
new=$(git rev-parse origin/main)
if [ "$old" = "$new" ]; then
    echo "Already up to date."
    exit 0
fi

echo "Testing the new code. This takes about six minutes on a small server."
mkdir -p data/live_sessions
if switch_to "$new" && .venv/bin/python -m pytest -q --disable-warnings > data/live_sessions/update.log 2>&1; then
    echo "Updated to: $(git log -1 --format='%h %s')"
else
    switch_to "$old"
    echo "The new code failed its tests, so the bot stays on: $(git log -1 --format='%h %s')"
    echo "What failed is in data/live_sessions/update.log"
    exit 1
fi
