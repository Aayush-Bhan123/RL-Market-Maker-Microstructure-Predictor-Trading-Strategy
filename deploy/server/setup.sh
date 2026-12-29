#!/bin/bash
# Sets up the paper-trading bot on a new Ubuntu 24.04 server. Run it as root. Running it again is
# safe: it keeps your keys and logs. How to use it: docs/TRADING_BOT.md, "Run it on a server".
set -euo pipefail

REPO="${BOT_REPO:-https://github.com/Aayush-Bhan123/RL-Market-Maker-Microstructure-Predictor-Trading-Strategy.git}"
DIR=/home/bot/trading-bot
LOG=/var/log/trading-bot-setup.log

as_bot() { (cd "$DIR" && runuser -u bot -- env HOME=/home/bot "$@"); }

main() {
    echo "Setting up the trading bot, $(date)"
    export DEBIAN_FRONTEND=noninteractive TMPDIR=/var/tmp # pip needs more room than some /tmp have
    # A new server may still be installing its own updates; wait for those to finish.
    for _ in {1..90}; do
        apt-get -q update --error-on=any && break
        sleep 10
    done
    apt-get -o DPkg::Lock::Timeout=900 -q -y install git curl python3-venv libgomp1

    timedatectl set-timezone America/New_York

    # Room for the odd peak on a 2 GB server. The bot also runs without it.
    if [ ! -e /swapfile ]; then
        if fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile > /dev/null &&
            swapon /swapfile; then
            echo "/swapfile none swap sw 0 0" >> /etc/fstab
        else
            echo "No swap space added; carrying on without it."
        fi
    fi

    # The bot runs as its own user, which has no other rights on the server.
    id bot > /dev/null 2>&1 || useradd --create-home --shell /bin/bash bot
    if [ ! -d "$DIR/.git" ]; then
        (cd /home/bot && runuser -u bot -- env HOME=/home/bot git clone -q "$REPO" "$DIR")
    elif [ ! -e /usr/local/bin/bot ]; then # an earlier setup stopped halfway; use the latest code
        as_bot git pull -q --ff-only
    fi
    echo "Installing Python packages. This is the slow part."
    as_bot python3 -m venv .venv
    as_bot .venv/bin/pip install -q --disable-pip-version-check --no-cache-dir \
        -r deploy/server/requirements.txt

    if [ ! -f "$DIR/.env" ]; then
        install -o bot -g bot -m 600 /dev/null "$DIR/.env"
        printf '%s\n' "ALPACA_BASE_URL=https://paper-api.alpaca.markets" \
            "ALPACA_DATA_BASE_URL=https://data.alpaca.markets" > "$DIR/.env"
    fi

    install -m 755 "$DIR/deploy/server/bot" /usr/local/bin/bot
    install -m 644 "$DIR"/deploy/server/systemd/* /etc/systemd/system/
    systemctl daemon-reload
    # Ubuntu may restart services after an update. It must leave a trading day alone.
    mkdir -p /etc/needrestart/conf.d
    echo '$nrconf{override_rc}{qr(^trading-bot)} = 0;' > /etc/needrestart/conf.d/trading-bot.conf

    echo "Running the tests"
    as_bot .venv/bin/python -m pytest -q --disable-warnings | tail -1
    echo "Ready. To start trading, type: bot keys"
}

if [ "$(id -u)" != 0 ]; then
    echo "Run this as root, with sudo."
    exit 1
fi
main 2>&1 | tee -a "$LOG"
